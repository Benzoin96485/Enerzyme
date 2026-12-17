"""Specialize directed path programs for DimeNet and DimeNet++."""

from .bind import _fn, _instrumented, _radial_cache, _template, activation_op, install_stages
from .ir import check_recipe
from .optimize import subprogram


def _skips(before, after):
    """Expand the two residual stacks on either side of the long skip."""
    ops = []
    for prefix, count, source in (("before", before, "hidden"), ("after", after, "skip")):
        for i in range(count):
            a, b = f"{prefix}{2*i+1}", f"{prefix}{2*i+2}"
            out = "next_bond" if prefix == "after" and i == count - 1 else b + "_sum"
            ops.extend([
                [a, "linear", source, "C"], [a + "_act", "silu", a],
                [b, "linear", a + "_act", "C"], [b + "_act", "silu", b],
                [out, "add", source, b + "_act"],
            ])
            source = out
        if prefix == "before":
            ops.extend([
                ["final_before_skip", "linear", source, "C"],
                ["update", "silu", "final_before_skip"],
                ["skip" if after else "next_bond", "add", "update", "bond"],
            ])
    return ops


def _specialize(core, pp, layer):
    spec = _template("dimenetpp" if pp else "dimenet")
    spec.update(channels=core.dim_embedding, num_rbf=core.num_rbf, cutoff=core.cutoff_sr)
    spec["triplets"]["basis"].update(degrees=core.num_spherical, exponent=core.embed.basis.envelope.exponent)
    init, step = (spec["blocks"][key] for key in ("init", "layer0"))
    before, after = len(layer.layers_before_skip), len(layer.layers_after_skip)
    if (before, after) != (1, 2):
        ops = step["ops"]
        start = next(i for i, op in enumerate(ops) if op[0] == "before1")
        stop = next(i for i, op in enumerate(ops) if op[0] == "read_rbf")
        ops[start:stop] = _skips(before, after)
    if pp:
        spec["state"]["read"]["width"] = core.out_emb_size
        widths = dict(dense_rbf1=core.basis_emb_size, dense_sbf1=core.basis_emb_size,
                      dense_sbf2=core.int_emb_size, down=core.int_emb_size, read_up=core.out_emb_size)
    else:
        widths = dict(dense_sbf=core.num_bilinear)
    activation = layer.dense_ji.activation_fn
    kind, params = core._path_activation
    for op in init["ops"] + step["ops"]:
        if op[0] in widths:
            op[-1] = widths[op[0]]
        if op[1] == "silu":
            op[:] = activation_op(op, activation, kind, params)
    spec["blocks"] = {"init": init, **{f"layer{i}": step for i in range(core.num_blocks)}}
    spec["schedule"] = list(spec["blocks"])
    if not core.head.needs_taps:
        spec["output_mode"] = "feature"
    return spec


def bind_path(core):
    pp = core.architecture == "dimenet++"
    first = core.blocks[0].interaction
    spec = _specialize(core, pp, first)
    _, programs = check_recipe(spec)
    if spec["edge_convention"] != core.requires.edge_convention:
        raise ValueError("recipe and preset disagree on the edge convention")
    core.block_recipe = dict(preset=core.architecture, template=spec, schedule=core.schedule.copy(),
                             bound_blocks=list(range(core.num_blocks)), bindings={}, rewrites=[])
    init, step = programs["init"], programs["layer0"]
    paths = dict(dense_rbf="embedding.dense_rbf", dense="embedding.dense")
    boundary = ("next_bond",)
    install_stages(core, "seed", [("init", "embed", "init")], init, paths, (), boundary, activated=True)

    paths = {k: "interaction." + k for k in ("dense_ji", "dense_kj", "final_before_skip")}
    if pp:
        paths.update({k: "interaction." + k for k in ("dense_rbf1", "dense_rbf2", "dense_sbf1", "dense_sbf2", "down", "up")})
    else:
        paths.update(dense_rbf="interaction.dense_rbf", dense_sbf="interaction.dense_sbf", paths="interaction.W")
    for prefix in ("before", "after"):
        for i in range(len(getattr(first, f"layers_{prefix}_skip"))):
            for j in (1, 2):
                paths[f"{prefix}{2*i+j}"] = f"interaction.layers_{prefix}_skip.{i}.dense{j}"
    stages = [(f"layer{i}", f"blocks.{i}", f"layer{i}") for i in range(core.num_blocks)]
    install_stages(core, "update", stages, step, paths, ("bond", "angular"), boundary, activated=True, layout="path")

    # The initializer and every interaction use the same output program, but
    # the preset keeps a separate gate and optional up-projection at each tap.
    output = spec["blocks"]["init"]["returns"]["read"]
    read = subprogram(init, (output,), inputs=boundary)
    if read.ops != subprogram(step, (output,), inputs=boundary).ops:
        raise ValueError("DimeNet output programs must agree at every tap")
    paths = dict(read_rbf="dense_rbf")
    if pp:
        paths["read_up"] = "up"
    # Last-only heads still own all checkpoint weights. Time and group
    # projections only for the taps the live head will actually read.
    taps = [(f"read{i}", f"head.readouts.{i}", key) for i, key in enumerate(spec["schedule"])
            if core.head.needs_taps or i == core.num_blocks]
    install_stages(core, "readout", taps, init, paths, boundary, (output,), inputs=boundary)


def path_update(block, state, ctx):
    layer = block.interaction
    angular, incoming, outgoing = state.aux["triplets"]
    # Keep skipped projections disconnected for graphs without any paths.
    if not incoming.numel() or _instrumented(layer, *layer.layers_before_skip, *layer.layers_after_skip):
        return None
    edge, = _fn(block, ctx)(
        block, rbf=ctx.rbf, extra=(state.edge, angular), incoming=incoming,
        outgoing=outgoing, ne=ctx.num_edges, radial_cache=_radial_cache(ctx)
    )
    return edge
