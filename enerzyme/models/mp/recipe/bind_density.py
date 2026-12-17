"""Split a checked Cartesian density program at the native CACE taps."""

from copy import deepcopy

from torch import nn

from ..block import BlockState
from .bind import _check_paths, _fn, _instrumented, _template, register_stage
from .ir import check_recipe
from .lower import lower
from .optimize import plan, subprogram


def _gate(core, ops, paths):
    """Expand shared gates into the degree-major layout used by shell_gate."""
    gate = core.blocks[0].gate
    source = "initial"
    for i in range(core.bchi_layers - 1):
        width = gate.h[2 * i].out_features
        hidden, act = f"hidden{i}", f"act{i}"
        ops.extend([[hidden, "linear", source, {"width": width, "init": "torch"}], [act, "silu", hidden]])
        paths[hidden], paths[act] = f"gate.h.{2*i}", f"gate.h.{2*i+1}"
        source = act
    paths["gates"] = "gate.h" if core.bchi_layers == 1 else f"gate.h.{len(gate.h)-1}"
    ops.append(["gates", "linear", source, {"width": gate.n_l * gate.n_c, "init": "torch"}])
    if gate.shared_l:
        ops.append(["expanded", "repeat_channels", "gates", (core.lmax + 1) * core.n_channels // gate.n_c])
        return "expanded"
    if not gate.shared_channels:
        return "gates"
    # One distinct scalar per shell. Repeat within each shell, never across it.
    parts = [f"shell{i}" for i in range(gate.n_l)]
    if len(parts) > 1:
        ops.append([parts, "split", "gates"])
    else:
        parts = ["gates"]
    result = "weight0"
    ops.append([result, "repeat_channels", parts[0], core.n_channels])
    for i, part in enumerate(parts[1:], 1):
        ops.append([f"weight{i}", "repeat_channels", part, core.n_channels])
        ops.append([f"joined{i}", "concat", result, f"weight{i}"])
        result = f"joined{i}"
    return result


def _update(core, template):
    paths = {"final": "symmetrizer"}
    ops = []
    if "a" in core.messages:
        template["filtered"][-1] = core.cutoff_sr
        ops.extend([template["source"], template["filtered"], template["a"]])
        paths.update(filtered="prefactor", inv_r0="inv_r0", shells="shells")
    if "b" in core.messages:
        gates = _gate(core, ops, paths)
        ops.extend([["weights", "sender", gates], template["message"], template["pooled"], template["b"]])
        paths["message"] = "gate.l_index"
    if {"a", "b"} <= core.messages:
        ops.append(template["total"])
    if ops and core.avg_num_neighbors != 1:
        ops.append(["neighbors", "scale", ops[-1][0], core.avg_num_neighbors ** -0.5])
    if "memory" in core.messages:
        previous = ops[-1][0] if ops else None
        ops.append(template["memory"])
        paths.update(shells="shells", memory="memory_coef")
        if previous:
            ops.append(["updated", "add", previous, "memory"])
    last = ops[-1][0]
    if last in paths:
        paths["updated"] = paths.pop(last)
    ops[-1][0] = "updated"
    ops.append(["final", "density_invariants", "updated", core.max_nu])
    return ops, paths


def _append_step(ops, step, index):
    # The YAML has one flat program, the native head concatenates the
    # initial invariants and one tap per update. Keep parameters distinct.
    suffix = f"_{index}" if index else ""
    previous = f"_{index-1}" if index > 1 else ""
    names = {"initial": "final" + previous, "mixed": "updated" + previous} if index else {}
    for output, kind, *args in step:
        args = [names.get(arg, arg) if isinstance(arg, str) else arg for arg in args]
        keys = output if isinstance(output, list) else [output]
        names.update({key: key + suffix for key in keys})
        ops.append([[names[key] for key in keys] if isinstance(output, list) else names[output], kind, *args])
    prior = "out" + previous if index else "initial"
    ops.append(["out" + suffix, "concat", prior, names["final"]])
    return "out" + suffix


def _specialize(core):
    spec = _template("cace_ethanol")
    spec.update(channels=core.dim_embedding, num_rbf=core.num_rbf, cutoff=core.cutoff_sr,
                window_exponent=core.envelope_p)
    spec["state"]["features"]["width"] = core.dim_feature_out
    body = spec["blocks"]["density"]
    template = {op[0]: op for op in body["ops"]}
    template["angular"][-1] = core.lmax
    template["bank"][-1] = core.n_radial
    template["initial"][-1] = core.max_nu
    ops = body["ops"][:body["ops"].index(template["initial"]) + 1]
    embed_paths = dict(angular="angular", bank="mix", initial="symmetrizer")
    if core.separate_receiver:
        embed_paths["projected"] = "receiver_proj"
    else:
        ops.remove(template["projected"])
        template["left"][2] = "x"
    paths = {}
    output = "initial"
    if core.blocks:
        step, paths = _update(core, template)
        for index in range(len(core.blocks)):
            output = _append_step(ops, step, index)
    body["ops"] = ops
    body["returns"]["features"] = output
    return spec, embed_paths, paths


def bind_density(core):
    spec, embed_paths, paths = _specialize(core)
    if spec["edge_convention"] != core.requires.edge_convention:
        raise ValueError("recipe and preset disagree on the edge convention")
    _, programs = check_recipe(spec)
    program = programs["density"]
    seed_outputs = ("initial", "mixed", "edge")
    embed = subprogram(program, seed_outputs)
    embed, edits = plan(embed, True)
    _check_paths(core.embed, embed_paths, "CACE embedding")
    core.embed.fn = lower(embed, embed.fixed_inputs, True, bindings=embed_paths)
    if core.blocks:
        boundary = ("initial", "mixed", "edge", "bank")
        outputs = ("final", "updated")
        step = subprogram(program, outputs, inputs=boundary)
        step, changes = plan(step, True)
        edits.extend(changes)
        fn = lower(step, (*boundary, *step.fixed_inputs), True, bindings=paths)
        for i, block in enumerate(core.blocks):
            _check_paths(block, paths, f"CACE block {i}")
            if block.mix is not core.embed.mix or block.symmetrizer is not core.embed.symmetrizer:
                raise ValueError("CACE requires a shared shell mixer and symmetrizer")
            block.fn = deepcopy(fn) if i else fn
    core.block_recipe = dict(preset="cace", template=spec, schedule=core.schedule.copy(),
                             bound_blocks=list(range(len(core.blocks))), embedding_bindings=embed_paths,
                             bindings=paths, rewrites=edits)
    # Keep the initial density searchable even without a message block.
    register_stage(core, "density", "embed", "density", embed.fixed_inputs, embed_paths, outputs=seed_outputs)
    # Every step consumes the same state boundary. Reuse the first step's
    # port names, resolving independent gates and shared shell maps on each owner.
    for index in range(len(core.blocks)):
        register_stage(core, f"update{index}", f"blocks.{index}", "density", (*boundary, *step.fixed_inputs),
                       paths, outputs=outputs, inputs=boundary)


def initial_density(embed, ctx, x, window):
    # Direct Core calls may supply distances independently of the vectors.
    unit = ctx.vec / ctx.dist.clamp_min(embed.eps).unsqueeze(-1)
    scalar, mixed, edge = _fn(embed, ctx)(
        embed, x=x, extra=(unit.unsqueeze(-1),), rbf=ctx.rbf,
        window=window[:, None], i=ctx.receiver, j=ctx.sender, n=ctx.num_nodes
    )
    mixed = mixed.unflatten(1, (embed.n_radial, embed.n_angular))
    edge = edge.unflatten(1, (embed.num_rbf, embed.n_angular))
    return BlockState(scalar=scalar, equi=mixed, edge=(edge, window))


def density_step(block, state, ctx):
    if "b" in block.kinds and isinstance(block.gate.h, nn.Sequential) and _instrumented(block.gate.h):
        return block.native_step(state, ctx)
    edge, window = state.edge
    extra = (state.scalar, state.equi.flatten(1, 2), edge.flatten(1, 2), block.mix)
    kwargs = {}
    if "a" in block.kinds or "b" in block.kinds:
        kwargs.update(i=ctx.receiver, j=ctx.sender, n=ctx.num_nodes)
    if "a" in block.kinds:
        extra += (ctx.dist[:, None],)
        kwargs["window"] = window[:, None]
    scalar, mixed = _fn(block, ctx)(block, extra=extra, **kwargs)
    return BlockState(scalar=scalar, equi=mixed.unflatten(1, (block.n_radial, block.n_angular)), edge=state.edge)
