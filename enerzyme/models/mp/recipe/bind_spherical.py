"""Bind the So3krates family to shared local and optional EFA programs."""

from copy import deepcopy

import torch

from ..block import BlockState
from ..nn.md_kernels import md_edge_limit
from .bind import _check_paths, _fn, _instrumented, _radial_cache, _sender_indices, _template, register_stage
from .ir import check_recipe
from .lower import lower
from .optimize import plan


def _refine(ops, paths, block, stage, source):
    """The first norm precedes the residual MLP, the second follows it."""
    norm = getattr(block, f"layer_norm_inv_{stage}", None)
    mlp = getattr(block, f"mlp_{stage}", None)
    if norm is not None:
        paths[f"norm{stage}"] = f"layer_norm_inv_{stage}"
    if stage == 1 and norm is not None:
        ops.append(["norm1", "layer_norm", source, norm.eps])
        source = "norm1"
    if mlp is not None:
        hidden = source
        names = ("act1", "mlp1", "act2", "mlp2") if stage == 1 else ("act3", "mlp3", "act4", "mlp4")
        for index, (key, layer) in enumerate(zip(names, mlp, strict=True)):
            if isinstance(layer, torch.nn.Linear):
                ops.append([key, "linear", hidden, "C"])
            elif isinstance(layer, torch.nn.SiLU):
                ops.append([key, "silu", hidden])
            else:
                raise ValueError(f"unsupported spherical residual layer {layer}")
            paths[key] = f"mlp_{stage}.{index}"
            hidden = key
        output = "refined" if stage == 1 else "refined2"
        ops.append([output, "add", source, hidden])
        source = output
    if stage == 2 and norm is not None:
        ops.append(["norm2", "layer_norm", source, norm.eps])
        source = "norm2"
    return source


def _local(body, block):
    attention = block.euclidean_attention_block
    prefix = "euclidean_attention_block"
    paths = {
        "inv": f"{prefix}.so3_conv_invariants",
        "ev_msg": f"{prefix}.degree_repeats",
        "ev_invariants": "interaction_block.so3_conv_invariants",
        "transformed": "interaction_block.linear_layer",
        "dchi": "interaction_block.degree_repeats",
    }
    for stream in ("inv", "ev"):
        for label, bank in (("radial", "mlp_rbf"), ("diff", "mlp_ev")):
            key = f"{stream}_{label}"
            # The filter alias on the block can differ from the live module
            # after replacement. Always follow the attention's own path.
            path = f"{prefix}.filter_net_{stream}.{bank}"
            paths[key + "_in"] = path + ".0"
            paths[key + "_act"] = path + ".1"
            paths[key] = f"{path}.{bank}_layer_1.0"

    channels = attention.num_features
    scalar = "att_inv"
    ops = []
    for line in body["ops"]:
        key, kind = line[:2]
        if key in ("inv_diff_in", "ev_diff_in"):
            line[-1] = channels // 4
        elif kind == "head_linear":
            line[-1] = attention.ev_heads if key.endswith("_ev") else attention.inv_heads
            if key != "v_inv" and isinstance(attention.qk_non_linearity, torch.nn.SiLU):
                line[0] = key + "_raw"
                ops.append(line)
                paths[line[0]] = f"{prefix}.W_{key}"
                paths[key] = f"{prefix}.qk_non_linearity"
                line = [key, "silu", line[0]]
            else:
                paths[key] = f"{prefix}.W_{key}"
        elif kind == "head_dot":
            line[-1] = attention.ev_heads if key == "ev_score" else attention.inv_heads
        elif kind == "divide":
            line[-1] = attention.att_norm_ev if key == "ev_alpha" else attention.att_norm_inv
        elif key == "ev_invariants":
            scalar = _refine(ops, paths, block, 1, scalar)
        elif key in ("features", "updated"):
            line[2] = scalar
        elif key == "transformed":
            line[1] = "linear" if block.interaction_block.linear_layer.bias is not None else "linear_no_bias"
            line[-1] = channels + attention.ev_heads
        elif kind == "split_widths":
            line[-1] = ["C", attention.ev_heads]
        ops.append(line)
    body["returns"]["x"] = _refine(ops, paths, block, 2, "updated")
    body["ops"] = ops
    return paths


def _nonlocal(body, update, prefix="nonlocal_update."):
    efa = update.efa
    for line in body["ops"]:
        if line[0] in ("proj_q", "proj_k", "proj_v"):
            line[-1] = getattr(efa, line[0]).out_features
        elif line[1] == "euclidean_attention":
            line[-1] = dict(lebedev_num=efa.lebedev_num, max_frequency=efa.max_frequency, max_length=efa.max_length)
            if efa.integration != "lebedev":
                line[-1]["integration"] = efa.integration
    paths = {key: "efa." + key for key in ("proj_q", "proj_k", "proj_v")}
    paths.update(nl="efa", project_in="project_in", mlp_in="mlp_1", hidden="act", delta="mlp_2")
    return {key: prefix + path for key, path in paths.items()}


def _extra(program):
    return ("chi", *program.fixed_inputs)


def _lower(program, paths):
    program, edits = plan(program, True)
    return lower(program, _extra(program), True, bindings=paths), edits


def bind_spherical_blocks(core, preset):
    # EFA supplies both templates. SO3LR's optional normalization and MLP
    # stages are selected from the live configuration, independently of EFA.
    spec = _template("efa")
    if spec["edge_convention"] != core.requires.edge_convention:
        raise ValueError("recipe and preset disagree on the edge convention")
    spec.update(channels=core.num_features, num_rbf=core.num_rbf, cutoff=core.cutoff_sr,
                window_kind=core.cutoff_fn_name)
    spec["sphc"].update(degrees=list(core.degrees), init="zeros" if core.initialize_ev_to_zeros else "weighted_sum")
    local, remote = (spec["blocks"][key] for key in ("local0", "nonlocal0"))
    active = [i for i, block in enumerate(core.blocks) if block.nonlocal_update is not None]
    paths = _local(local, core.blocks[0])
    efa_paths = _nonlocal(remote, core.blocks[active[0]].nonlocal_update) if active else {}
    # Each named layer owns distinct parameters. A local step and its
    # optional EFA step are one native block, including in the head's taps.
    spec["blocks"] = {f"local{i}": local for i in range(len(core.blocks))}
    spec["blocks"].update({f"nonlocal{i}": remote for i in active})
    spec["schedule"] = [key for i in core.schedule for key in (f"local{i}", f"nonlocal{i}") if key in spec["blocks"]]
    _, programs = check_recipe(spec)
    fn, edits = _lower(programs["local0"], paths)
    if active:
        efa_fn, efa_edits = _lower(programs[f"nonlocal{active[0]}"], efa_paths)
        edits.extend(efa_edits)
    core.block_recipe = dict(preset=preset, template=spec, schedule=core.schedule.copy(),
                             bound_blocks=list(range(len(core.blocks))), nonlocal_blocks=active,
                             bindings={**paths, **efa_paths}, rewrites=edits)
    for i, block in enumerate(core.blocks):
        bindings = {**paths, **efa_paths} if i in active else paths
        _check_paths(block, bindings, f"{preset} block {i}")
        # Both programs share a native parameter tree. Register in execution
        # order so the EFA stage sees the scalar stream after the local step.
        owner, key = f"blocks.{i}", f"local{i}"
        block.fn = deepcopy(fn) if i else fn
        register_stage(core, key, owner, key, _extra(programs[key]), paths)
        block.nonlocal_fn = None
        if i in active:
            key = f"nonlocal{i}"
            block.nonlocal_fn = efa_fn if i == active[0] else deepcopy(efa_fn)
            register_stage(core, key, owner, key, _extra(programs[key]), efa_paths, attr="nonlocal_fn", layout="node")


def spherical_step(block, state, ctx):
    # Preserve observations of containers bypassed by the generated graph
    # and the native receiver-tiled MD path for large structures.
    if md_edge_limit(ctx.sender.numel()) or _instrumented(
        *(m for m in block.modules() if m is not block and m is not block.fn and m is not block.nonlocal_fn)
    ):
        return block.native_step(state, ctx)
    aux = state.aux
    local = _fn(block, ctx)
    x, chi = local(block, x=state.scalar, extra=(state.equi, aux["harmonics"]), rbf=ctx.rbf,
                   window=aux["cutoff"].reshape(-1, 1), i=ctx.receiver, j=_sender_indices(ctx),
                   n=ctx.num_nodes, radial_cache=_radial_cache(ctx))
    if block.nonlocal_fn is not None:
        remote = _fn(block, ctx, attr="nonlocal_fn")
        x, chi = remote(block, x=x, extra=(chi,), positions=aux["positions"],
                        batch=aux["batch"], num_graphs=aux["num_graphs"])
    return BlockState(scalar=x, equi=chi, aux=aux)
