"""Lower SpookyNet's local orbital moments and nonlocal update as one interaction."""

from dataclasses import replace

import torch

from ...spookynet.interaction import edge_orbitals
from ..nn.activation import ACTIVATION_REGISTER
from ..nn.md_kernels import md_cuda_enabled
from ..nonlocal_.performer import molecule_mask
from ..ops import batch_size_from_counts
from .bind import _fn, _instrumented, _radial_cache, _sender_indices, _template, bind_interactions, residual_template
from .bind_spherical import _nonlocal
from .lower import lower


def _interaction(body, block):
    paths = dict(pre="residual_pre", post="residual_post", tap="resblock", local="local_interaction.resblock")
    for name in ("radial_s", "radial_p", "radial_d", "projection_p", "projection_d"):
        paths[name] = f"local_interaction.{name}"
    for orbital in "xspd":
        paths["x" + orbital] = f"local_interaction.resblock_{orbital}"
    if block.use_efa:
        efa = _template("efa")["blocks"]["nonlocal0"]
        paths.update(_nonlocal(efa, block.efa_nonlocal, prefix="efa_nonlocal."))
    else:
        paths.update(
            q="nonlocal_interaction.resblock_q",
            k="nonlocal_interaction.resblock_k",
            val="nonlocal_interaction.resblock_v",
            nl="nonlocal_interaction.attention",
        )

    layer = block.resblock.activation_fn
    activation = next((name for name, cls in ACTIVATION_REGISTER.items() if cls is type(layer)), None)
    if activation is None and layer is not None:
        raise ValueError(f"unsupported SpookyNet recipe activation {type(layer).__name__}")
    ops = []
    for line in body["ops"]:
        key, kind = line[:2]
        if block.use_efa and key in ("q", "k", "val", "nl"):
            if key == "nl":
                # The EFA preset returns a residual update added to x. Here
                # only the delta is added, alongside Spooky's local update.
                for instruction in efa["ops"]:
                    if instruction[0] != efa["returns"]["x"]:
                        ops.append(["pre" if arg == "x" else arg for arg in instruction])
            continue
        if block.use_efa and key == "combined":
            line[-1] = "delta"
        elif kind in ("residual_stack", "residual_mlp"):
            # YAML aliases share the default options, but the native layer
            # depths are independently configurable.
            depth = block.get_submodule(paths[key]).num_residual
            line[-1] = dict(line[-1], activation=activation, depth=depth)
            if activation in (None, "silu"):
                line[-1].pop("learnable")
        elif not block.use_irreps and key == "d_basis":
            line = [key, "cartesian_dyad", "direction", 2]
        elif not block.use_irreps and key == "d":
            line[1] = "cartesian_contract"
        ops.append(line)
    body["ops"] = ops
    return paths


def bind(core, cutoff, name):
    first = core.blocks[0]
    spec = residual_template(core, name, cutoff, first.local_interaction.radial_s.in_features, feature_mode="sum")
    keys = spec["blocks"].keys()
    paths = _interaction(spec["blocks"]["layer0"], first)
    head = {"readout": "readout"} if "readout" in spec else {}
    if head and core.module_keep_prob != 1:
        spec["readout"]["block_keep_prob"] = core.module_keep_prob
    # Both orbital bases are computed once per graph by the named preset.
    # The standalone program builds them directly from its edge directions.
    ports = {key: (("d_basis",), ("post", "tap")) for key in keys}
    bind_interactions(core, name, spec, ports, {key: paths for key in keys}, seed={}, head=head)
    core._match_training_dropout = core.output_mode == "direct" and core.module_keep_prob < 1
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True


def lower_block(program, inputs, paths):
    # Native reducible d orbitals store only six symmetric coefficients,
    # scaling off-diagonals by sqrt(2). Their dot equals the full dyad contraction.
    ops = [replace(op, kind="dot") if op.kind == "cartesian_contract" and op.name == "d" else op for op in program.ops]
    return lower(replace(program, ops=ops), inputs, True, bindings=paths)


def step(block, state, ctx):
    x = state.scalar
    remote = block.efa_nonlocal if block.use_efa else block.nonlocal_interaction
    if (
        _instrumented(block.local_interaction, remote)
        or (block.use_efa and _instrumented(remote.efa))
        or torch.is_autocast_enabled(x.device.type)
        or (not torch.compiler.is_compiling() and not block.training and block.use_irreps and md_cuda_enabled(x))
    ):
        return None
    p, d = edge_orbitals(ctx, block.use_irreps)
    if block.use_efa:
        positions = ctx.inputs.get("Ra")
        if positions is None:
            raise ValueError("Ra (absolute positions) is required when use_efa=True")
        batch = ctx.batch if ctx.batch is not None else torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        molecules = dict(positions=positions, batch=batch, num_graphs=batch_size_from_counts(ctx.inputs.get("N")))
    else:
        count, mask = molecule_mask(ctx, x.dtype)
        molecules = dict(batch=ctx.batch, num_graphs=count, molecule_mask=mask)
    post, tap = _fn(block, ctx)(
        block,
        x=x,
        i=ctx.receiver,
        j=_sender_indices(ctx) if x.device.type == "cpu" else ctx.sender,
        n=ctx.num_nodes,
        rbf=ctx.rbf,
        unit=p,
        extra=(d.unsqueeze(-1),),
        radial_cache=_radial_cache(ctx),
        **molecules,
    )
    return state._replace(scalar=post).with_aux(y=tap)
