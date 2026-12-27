"""Bind recursive density updates to the coefficient networks and orbital bank."""

import torch

from ..basis.envelope import CUTOFF_REGISTER, Envelope
from ..nn.element_experts import numbered_groups
from .bind import _check_paths, _fn, _instrumented, _sender_indices, _template, bind_interactions
from .experts import apply_experts, expert_program
from .lower import lower


def _coefficients(ops, step, network):
    """Record native residual sublayers in activation, norm, dropout, linear order."""
    paths = {}

    def emit(name, kind, *args, path):
        ops.append([name, kind, *args])
        paths[name] = "shared." + path
        return name

    def activate(tag, value, fan, path):
        return emit(f"act{tag}", "tempered", value, dict(kind=network.activation_name, fan=fan), path=path)

    width = network.proj.out_features
    value = emit(f"proj{step}", "linear", f"density{step - 1}", width, path="proj")
    for b, block in enumerate(network.blocks):
        residual, fan = value, network.n_in
        for idx, layer in enumerate(block):
            path = f"blocks.{b}.{idx}."
            tag = f"{step}{'ab'[idx]}" if b == 0 and idx < 2 else f"{step}_{b}_{idx}"
            value = activate(tag, value, fan, path + "activation")
            if layer.norm is not None:
                value = emit(f"norm{tag}", "layer_norm", value, path=path + "norm")
            if layer.dropout is not None:
                value = emit(f"drop{tag}", "dropout", value, layer.dropout.p, path=path + "dropout")
            kind = "zero_linear" if idx + 1 == len(block) else "linear"
            value = emit(f"linear{tag}", kind, value, layer.linear.out_features, path=path + "linear")
            fan = layer.linear.in_features
        total = f"residual{step}" if b == 0 else f"residual{step}_{b}"
        ops.append([total, "add", residual, value])
        value = total
    value = activate(f"{step}out", value, width, "out_act")
    emit(f"out{step}", "zero_linear", value, network.n_out, path="out")
    return paths


def bind(core, cutoff, name):
    embed = core.embed
    if core.elemental and core.blocks:
        # Partition once before the coordinate VJP. No element sorting or
        # data-dependent expert selection belongs in a differentiable graph.
        embed.topology_fields = ("Za",)
        embed.prepare_force_topology = numbered_groups
    spec = _template(name)
    spec.update(channels=embed.dim_embedding, num_rbf=embed.nwave, cutoff=core.cutoff_sr)
    # The pipeline supplies the window explicitly. Also match its distance
    # fallback for direct recipe callers when the kind is expressible.
    layer = core.pre_sequence[core._direct_inputs["edge_envelope_weight"]]
    window = getattr(layer, "window", None)
    if isinstance(window, Envelope) and window.cuton == 0:
        if window.kind in CUTOFF_REGISTER:
            spec["window_kind"] = window.kind
        elif window.kind == "polynomial_p":
            del spec["window_kind"]
            spec["window_exponent"] = window.exponent
    spec["state"]["features"]["width"] = embed.n_orbit
    body = spec["blocks"]["orbital"]
    ops = body["ops"]
    # Keep the initial lift and aggregation as one embedding. The shared
    # REANN bank has a single slot across all updates, including this lift.
    del ops[next(i for i, op in enumerate(ops) if op[0] == "density0") + 1:]
    initial = {op[0]: op for op in ops}
    initial["powers"][-1] = embed.lmax
    initial["coeff"][-1].update(width=embed.nwave, bias=embed.coeff_init)
    initial["bank"][-1].update(width=embed.n_orbit, count=embed.hyper.shape[0] if embed.hyper.ndim == 4 else 1)

    ports, bindings = {}, {}
    density, coeff, pair, psi = "density0", "coeff", "pair", "psi0"
    for step, block in enumerate(core.blocks, 1):
        key = f"step{step}"
        if block.shared is None:
            local = []
            owner = next(iter(block.by_species.values()))
            paths = _coefficients(local, step, owner)
            local[0][2] = "x"
            options = dict(atomic_numbers=list(block.atomic_numbers), ops=local)
            ops.append([f"out{step}", "species_mlp", density, options])
            bindings[key] = {f"out{step}": "by_species"}
            block.expert_paths = {k: path.removeprefix("shared.") for k, path in paths.items()}
        else:
            bindings[key] = _coefficients(ops, step, block.shared)
        inputs = [density, coeff, pair, "bank"]
        next_coeff = f"coeff{step}"
        ops.append([next_coeff, "add", coeff, f"out{step}"])
        if block.orbital_step is not None:
            inputs.append(psi)
            ops.extend([
                [f"source{step}", "sender", psi],
                [f"message{step}", "mul", "window", f"source{step}"],
                [f"pair{step}", "add", pair, f"message{step}"],
            ])
            pair = f"pair{step}"
        density, coeff, psi = f"density{step}", next_coeff, f"psi{step}"
        ops.extend([
            [f"neighbor{step}", "sender", coeff],
            [f"weighted{step}", "mul", f"neighbor{step}", pair],
            [psi, "sum_receiver", f"weighted{step}"],
            [f"mixed{step}", "power_mix", psi, "bank", block.orbital_step or 0],
            [density, "power_norm", f"mixed{step}"],
        ])
        ports[key] = (inputs, [density, coeff, pair, psi])
    body["returns"]["features"] = density
    bind_interactions(core, name, spec, ports, bindings, seed=dict(coeff="coeff", bank="hyper"),
                      interaction_program="orbital", prepare=_prepare if core.elemental else None)
    core._match_training_dropout = core.dropout > 0 and core.nblock > 0 and core.num_iterations > 0
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True


def _prepare(block, program, paths):
    options = next(op.literal for op in program.ops if op.kind == "species_mlp")
    for key, expert in block.by_species.items():
        _check_paths(expert, block.expert_paths, "element " + key)
    block.expert_fn = lower(expert_program(options), (), True, bindings=block.expert_paths)
    return block


def _emit(graph, op, layer, nodes, owner):
    if op.kind == "species_mlp":
        fn = graph.call_function(getattr, (owner, "expert_fn"))
        return graph.call_function(apply_experts, (layer, *nodes, op.literal["width"], fn))
    return None


def lower_block(program, inputs, paths):
    if any(op.kind == "species_mlp" for op in program.ops):
        inputs = (*inputs, "_element_groups")
    return lower(program, inputs, True, bindings=paths, emit_bound_module=_emit)


def step(block, state, ctx):
    network = block.by_species if block.shared is None else block.shared
    if state.edge is None or torch.is_autocast_enabled(state.scalar.device.type) or _instrumented(*network.modules()):
        return None
    coeff, species, psi = state.equi
    pair, window, hyper, shell, packed = state.edge
    bank = hyper.unsqueeze(0) if block.orbital_step is None else hyper
    extra = (state.scalar, coeff, pair, (bank, shell) if packed else bank)
    options = {}
    if block.orbital_step is not None:
        extra += (psi,)
        options["window"] = window[:, None]
    if block.shared is None:
        extra += (ctx.cached("element_groups", lambda: numbered_groups(species)),)
    density, coeff, pair, psi = _fn(block, ctx)(
        block, extra=extra, i=ctx.receiver, j=_sender_indices(ctx), n=ctx.num_nodes, **options
    )
    return state.with_updates(scalar=density, equi=(coeff, species, psi), edge=(pair, window, hyper, shell, packed))
