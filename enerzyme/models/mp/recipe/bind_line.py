"""Bind directed path and undirected bond programs to the original module trees."""

from copy import deepcopy

from torch import nn

from ..block import BlockState
from .bind import _fn, _instrumented, _template, install_stages, register_stage
from .ir import check_recipe


def _width(width, core):
    return "C" if width == core.dim_embedding else width


def _install(core, family, stages, programs, paths, extra, outputs, *, layout=None):
    targets = [(key, path, key) for key, path in stages]
    install_stages(core, family, targets, programs[stages[0][0]], paths, extra, outputs,
                   functional_activations=core.architecture == "alignn", layout=layout)


def bind_line(core):
    alignn = core.architecture == "alignn"
    spec = _template(core.architecture)
    spec.update(channels=core.dim_embedding, num_rbf=core.num_rbf, cutoff=core.cutoff_sr)
    if alignn:
        _specialize_alignn(core, spec)
    else:
        _specialize_chgnet(core, spec)
    _, programs = check_recipe(spec)
    if spec["edge_convention"] != core.requires.edge_convention:
        raise ValueError("recipe and preset disagree on the edge convention")
    core.block_recipe = dict(preset=core.architecture, template=spec, schedule=core.schedule.copy(),
                             bound_blocks=list(range(len(core.blocks))), bindings={}, rewrites=[])
    if alignn:
        _bind_alignn(core, programs)
    else:
        _bind_chgnet(core, programs)


def _alignn_ops(lines, core, conv=None):
    """Adapt widths, optional norms and residuals without changing the SSA outputs."""
    result, aliases = [], {}
    for line in lines:
        name, kind = line[:2]
        if kind == "feature_norm":
            if core.norm is None:
                aliases[name] = line[2]
                continue
            line[-1] = core.norm
        elif kind == "linear":
            width = core.embed.edge_mlp[0].linear.out_features if name in ("bond1_linear", "angle1_linear") else core.hidden_features
            line[-1] = dict(line[-1], width=_width(width, core))
        elif kind == "divide_offset":
            line[-1] = conv.gate_eps
        elif kind == "add" and conv is not None and not conv.residual and name in (
            "next_atom", "mid_bond", "next_bond", "next_angle"
        ):
            # Emit the activation under the residual's public output name.
            producer = next(op for op in result if op[0] == line[-1])
            producer[0] = name
            continue
        for i, key in enumerate(line[2:], 2):
            if isinstance(key, str):
                line[i] = aliases.get(key, key)
        result.append(line)
    return result


def _specialize_alignn(core, spec):
    embed = core.embed
    seed, layer, gcn = (spec["blocks"][k] for k in ("seed", "layer0", "gcn0"))
    width = _width(core.hidden_features, core)
    for state in spec["state"].values():
        state["width"] = width
    if core.alignn_layers:
        spec["triplets"]["backtracking"] = embed.backtracking
        spec["triplets"]["basis"]["width"] = embed.angle_centers.numel()
    else:
        del spec["triplets"], spec["state"]["angle"]
        del seed["returns"]["angle"], gcn["returns"]["angle"]
        seed["ops"] = [op for op in seed["ops"] if not op[0].startswith("angle")]
    seed["ops"] = _alignn_ops(seed["ops"], core)
    if embed.multiply_envelope:
        spec["window_exponent"] = embed.envelope_exponent
        seed["ops"].append(["initial_bonds", "mul", "bond2", "window"])
        seed["returns"]["bond"] = "initial_bonds"

    if core.blocks:
        conv = core.blocks[0].module
        atom = _alignn_ops(gcn["ops"][0]["sequence"], core, conv.node_update if core.alignn_layers else conv)
        gcn["ops"] = [{"sequence": atom}]
    if core.alignn_layers:
        line = _alignn_ops(layer["ops"][1:], core, conv.edge_update)
        if core.update_order == "paper":
            # The line graph reads the old bonds and supplies the atom convolution.
            for op in line:
                op[2:] = ["bond" if k == "mid_bond" else k for k in op[2:]]
            after = deepcopy(atom)
            for op in after:
                op[2:] = ["next_bond" if k == "bond" else k for k in op[2:]]
            layer["ops"] = [*line, {"sequence": after}]
            layer["returns"]["bond"] = "mid_bond"
        else:
            layer["ops"] = [{"sequence": atom}, *line]
    if core.hidden_features != core.dim_embedding:
        # Keep the input embedding port at its original width.
        spec["state"]["sites"] = dict(domain="node", irrep="0e", width=width)
        spec["output_state"] = "sites"
        for body in (seed, layer, gcn):
            body["returns"]["sites"] = body["returns"]["x"]
            body["returns"]["x"] = "x"
        for seq in (layer, gcn):
            for op in seq["ops"]:
                if isinstance(op, dict):
                    for item in op["sequence"]:
                        item[2:] = ["sites" if k == "x" else k for k in item[2:]]
    spec["blocks"] = {
        "seed": seed,
        **{f"layer{i}": layer for i in range(core.alignn_layers)},
        **{f"gcn{i}": gcn for i in range(core.gcn_layers)},
    }
    spec["schedule"] = list(spec["blocks"])


def _bind_alignn(core, programs):
    seed = core.block_recipe["template"]["blocks"]["seed"]["returns"]
    sites = "x" if core.dim_embedding == core.hidden_features else "sites"
    seed_paths = {}
    for key, path in (("atom", "atom_mlp"), ("bond1", "edge_mlp.0"), ("bond2", "edge_mlp.1"),
                      ("angle1", "angle_mlp.0"), ("angle2", "angle_mlp.1")):
        if key.startswith("angle") and not core.alignn_layers:
            continue
        seed_paths[key + "_linear"] = path + ".linear"
        if core.norm:
            seed_paths[key + "_norm"] = path + ".norm"
    _install(core, "seed", [("seed", "embed")], programs, seed_paths, programs["seed"].fixed_inputs,
             [seed[sites], seed["bond"]] + ([seed["angle"]] if core.alignn_layers else []),
             layout="line_graph" if core.alignn_layers else None)
    keys = ["src_gate", "dst_gate", "edge_gate", "src_update", "dst_update"]
    if core.norm:
        keys.extend(("norm_nodes", "norm_edges"))
    if core.alignn_layers:
        paths = {k: "node_update." + k for k in keys}
        paths.update({"line_" + k: "edge_update." + k for k in keys})
        stages = [(f"layer{i}", f"blocks.{i}.module") for i in range(core.alignn_layers)]
        bond = "next_bond" if core.update_order == "code" else "mid_bond"
        _install(core, "layer", stages, programs, paths, (sites, "bond", "angle"),
                 ("next_atom", bond, "next_angle"), layout="line_graph")
    if core.gcn_layers:
        stages = [(f"gcn{i}", f"blocks.{i + core.alignn_layers}.module") for i in range(core.gcn_layers)]
        _install(core, "gcn", stages, programs, {k: k for k in keys}, (sites, "bond"),
                 ("next_atom", "mid_bond"))


def alignn_initial(embed, node, ctx):
    from ..basis.envelope import polynomial_envelope

    groups = (embed.atom_mlp, embed.edge_mlp, *embed.edge_mlp)
    if embed.angle_mlp is not None:
        groups += (embed.angle_mlp, *embed.angle_mlp)
    if _instrumented(*groups):
        return None
    args = {}
    if embed.multiply_envelope:
        args["window"] = polynomial_envelope(ctx.dist, embed.cutoff_sr, embed.envelope_exponent)[:, None]
    if embed.alignn_layers:
        src, dst, basis = embed.angular_basis(ctx)
        ctx.cache["line_graph"] = src, dst, embed.update_order
        args["extra"] = (basis,)
    atom, bond, *angle = _fn(embed, ctx)(embed, x=node, rbf=ctx.rbf, **args)
    return BlockState(scalar=atom, edge=bond, equi=angle[0] if angle else None)


def alignn_update(layer, state, ctx, line=None):
    from ...alignn.interaction import checkpoint_inference

    # The split CUDA convolution recomputes gate projections in backward.
    # Keep this memory optimization when binding a preset to an FX program.
    if not ctx.num_edges or _instrumented(layer) or checkpoint_inference(layer, state.scalar):
        return None
    extra = (state.scalar, state.edge)
    args = {}
    if line is not None:
        src, dst, _ = line
        if not src.numel() or _instrumented(layer.node_update, layer.edge_update):
            return None
        extra += (state.equi,)
        args.update(incoming=src, outgoing=dst, ne=ctx.num_edges)
    atom, bond, *angle = _fn(layer, ctx)(layer, extra=extra, i=ctx.receiver, j=ctx.sender, n=ctx.num_nodes, **args)
    return BlockState(scalar=atom, edge=bond, equi=angle[0] if angle else None)


def _norm(layer):
    if layer is not None:
        return "batch" if isinstance(layer, nn.BatchNorm1d) else "layer"


def _gated_options(core, layer):
    widths = [_width(m.out_features, core) for m in layer.value_net if isinstance(m, nn.Linear)]
    opts = dict(widths=widths, bias=True, activate_last=True, norm=_norm(layer.value_norm))
    for m in layer.value_net:
        if isinstance(m, nn.Dropout):
            opts["dropout"] = m.p
    return opts


def _chg_ops(core, ops, block):
    result = []
    for op in ops:
        name, kind = op[:2]
        if kind == "gated_mlp":
            op[-1] = _gated_options(core, getattr(block, name.split("_")[0]).message)
        if name in ("atom_delta", "bond_delta"):
            linear = getattr(block, name.split("_")[0]).mlp_out
            op[1] = "linear" if linear.bias is not None else "linear_no_bias"
            op[-1] = dict(op[-1], width=_width(linear.out_features, core))
        result.append(op)
        if name in ("atoms", "bonds", "angles"):
            norm = _norm(getattr(block, name[:-1]).norm)
            if norm:
                op[0] = name + "_residual"
                # Bonds may exist even when there are no angle rows. In that
                # case BondConv, including its normalization, is skipped.
                guard = ["angle"] if name == "bonds" else []
                result.append([name, "feature_norm", op[0], *guard, norm])
    return result


def _specialize_chgnet(core, spec):
    seed, step, final = (spec["blocks"][name] for name in ("seed", "update1", "final"))
    spec["radial_inputs"][0]["width"] = core.num_rbf
    spec["bond_graph"]["cutoff"] = core.bond_cutoff
    bond = _width(core.embed.bond_embed.out_features, core)
    angle = _width(core.embed.angle_embed.out_features, core)
    spec["state"]["bond"]["width"] = spec["state"]["bond_gate"]["width"] = bond
    spec["state"]["angle"]["width"] = angle
    for op in seed["ops"]:
        if op[0] in ("bond_embed", "bond_weight", "angle_embed"):
            op[-1] = dict(op[-1], width=angle if op[0] == "angle_embed" else bond)
        elif op[0] == "fourier":
            op[-1].update(order=core.embed.fourier.order, learnable=core.embed.fourier.learnable)
    first = core.blocks[0]
    atom = {"sequence": _chg_ops(core, step["ops"][0]["sequence"], first)}
    rest = step["ops"][1:]
    if first.bond is None:
        rest = []
        step["returns"]["bond"] = "bond"
    if first.angle is None:
        rest = rest[:next((i for i, op in enumerate(rest) if op[0] == "new_left"), len(rest))]
        step["returns"]["angle"] = "angle"
    step["ops"] = [atom, *_chg_ops(core, rest, first)]
    final["ops"] = [atom]
    if core.head.norm is None:
        final["returns"]["x"] = "atoms"
    elif _norm(core.head.norm) == "layer":
        final["ops"].append(["normalized", "layer_norm", "atoms"])
    else:
        final["ops"].append(["normalized", "feature_norm", "atoms", "batch"])
    spec["blocks"] = {"seed": seed, **{f"update{i}": step for i in range(1, core.num_blocks)}, "final": final}
    spec["schedule"] = list(spec["blocks"])


def _bind_chgnet(core, programs):
    paths = {key: key for key in ("bond_embed", "atom_weight", "bond_weight", "fourier", "angle_embed")}
    seed_inputs = ("bond_rbf", "bond_representative", "edge_bond", "angle_left", "angle_right", "angle_radians")
    # Keep the unexpanded projections for calls through instrumented native
    # convolutions. The two expanded filters are shared across all other steps.
    _install(core, "seed", [("seed", "embed")], programs, paths, seed_inputs,
             ("bond_embed", "atom_weight", "bond_weight", "angle_embed", "atom_filter", "pair_filter"), layout="chgnet")
    paths = dict(atom_message="atom.message", atom_delta="atom.mlp_out")
    first = core.blocks[0]
    if first.atom.norm is not None:
        paths["atoms"] = "atom.norm"
    atom_inputs = ("bond", "atom_gate", "edge_bond")
    updates = [(f"update{i + 1}", f"blocks.{i}") for i in range(len(core.blocks) - 1)]
    final = [("final", f"blocks.{len(core.blocks) - 1}")]
    # The preset's charge tap is the input of the last atom convolution.
    # Its feature head applies the final norm after the last block's hooks.
    core.block_recipe.update(radial_sources={"recipe_bond_rbf": "rbf_bg"},
                             head_bindings={"normalized": "norm"} if core.head.norm is not None else {})
    if first.bond is None:
        _install(core, "atom", updates + final, programs, paths, atom_inputs, ("atoms",))
        return
    atom_paths = paths
    paths = dict(paths, bond_message="bond.message", bond_delta="bond.mlp_out")
    if first.bond.norm is not None:
        paths["bonds"] = "bond.norm"
    if first.angle is not None:
        paths["angle_delta"] = "angle.message"
        if first.angle.norm is not None:
            paths["angles"] = "angle.norm"
    inputs = (*atom_inputs, "angle", "bond_gate", "angle_center", "angle_left", "angle_right")
    _install(core, "update", updates, programs, paths, inputs,
             ("atoms", "bonds", "angles" if first.angle is not None else "angle"), layout="chgnet")
    _install(core, "atom", final, programs, atom_paths, atom_inputs, ("atoms",))
    # No angle rows means the bond and angle convolutions do not run.
    # Each intermediate block still uses its own atom weights on this path.
    for i, (source, owner) in enumerate(updates):
        block = core.blocks[i]
        block.atom_fn = deepcopy(core.blocks[-1].fn)
        register_stage(core, f"atom{i + 1}", owner, source, atom_inputs, atom_paths, outputs=("atoms",), attr="atom_fn")


def chgnet_initial(embed, ctx, rbf_bg, bonds, rows, theta):
    _, left, right = rows
    extra = (rbf_bg, bonds.representative, bonds.directed_to_undirected, left, right, theta[:, None])
    bond, atom_weight, bond_weight, angle, atom_gate, bond_gate = _fn(embed, ctx)(embed, rbf=ctx.rbf, extra=extra)
    ctx.cache["chgnet_filters"] = atom_gate, bond_gate
    return bond, atom_weight, bond_weight, angle


def chgnet_update(block, state, ctx):
    if not ctx.num_edges or _instrumented(block.atom):
        return None
    atom_weight, directed = ctx.cache["atom_graph"]
    bond, angle = state.edge, state.equi
    if "chgnet_filters" in ctx.cache:
        atom_gate, bond_gate = ctx.cache["chgnet_filters"]
    elif angle.shape[0]:
        return None
    else:
        atom_gate = ctx.cached("chgnet_atom_gate", lambda: atom_weight[directed])
    args = dict(x=state.scalar, i=ctx.receiver, j=ctx.sender, n=ctx.num_nodes)
    extra = (bond, atom_gate, directed)
    if block.bond is not None and angle.shape[0]:
        if _instrumented(block.bond) or (block.angle is not None and _instrumented(block.angle)):
            return None
        _, center, left, right = ctx.cache["bond_graph"]
        atom, bond, angle = _fn(block, ctx)(block, extra=(*extra, angle, bond_gate, center, left, right), **args)
    else:
        fn = _fn(block, ctx, attr="fn" if block.bond is None else "atom_fn")
        atom, = fn(block, extra=extra, **args)
    return BlockState(scalar=atom, edge=bond, equi=angle, aux={"charge": state.scalar} if block.last else None)
