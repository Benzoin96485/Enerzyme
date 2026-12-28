"""Specialize spherical recipes to the widths, quadratures and orders of live presets."""

from copy import deepcopy
import math

from torch import nn

from .bind import _template, drop_path
from .ir import _instructions


def _grid(grid, *, local=False):
    options = dict(normalization=grid.normalization, resolution=[grid.lat_resolution, grid.long_resolution])
    if local and grid.rescale_by_mmax:
        options["rescale_by_mmax"] = True
    return options


def _linear(width):
    return dict(width=width, init="torch")


def _widths(radial):
    return [m.out_features for m in radial.net if isinstance(m, nn.Linear)]


def _endpoints(ops, paths, table, prefix, *, concat=True):
    for name, endpoint in (("source", "sender"), ("target", "receiver")):
        paths[name] = prefix + name + "_embedding"
        ops.append([name, "species", dict(endpoint=endpoint, elements=table.num_embeddings, width=table.embedding_dim)])
    if concat:
        ops.extend([["elements", "concat", "source", "target"], ["features", "concat", "rbf", "elements"]])


def _seed(core, spec):
    """Export the embedding without adding an extra interaction to the native schedule."""
    embed, c = core.embed, core.sphere_channels
    paths = {"projection": "sphere_proj" if hasattr(embed, "sphere_proj") else "projection"}
    ops = [["projection", "linear", "x", _linear(c)], ["initial", "sphere_seed", "projection"]]
    result = dict(x="x", s="initial", **{key: key for key in spec["state"]})
    if core.architecture != "escn":
        degree = embed.degree
        smooth = core.architecture == "esen"
        table = embed.source if smooth else degree.source_embedding
        if table is not None:
            _endpoints(ops, paths, table, "degree.")
            if smooth:
                paths.update(source="source", target="target")
                result["edge"] = "features"
                width = core.num_rbf + 2 * table.embedding_dim
                spec["state"]["edge"] = dict(domain="edge", irrep="0e", width=width)
        paths["radial"] = "degree.rad_func"
        ops.append(["radial", "radial_mlp", "features" if table is not None else "rbf", _widths(degree.rad_func)])
        radial, value = "radial", "global_value"
        if core.architecture == "equiformer_v3" and embed.envelope is not None:
            ops.append(["gated", "mul", radial, "window"])
            radial = "gated"
        ops.extend([["local", "zonal_seed", radial, c], [value, _inverse(core), "local"]])
        if smooth and degree.use_envelope:
            ops.append(["tapered", "mul", "window", value])
            value = "tapered"
        ops.extend(
            [
                ["aggregate", "sum_receiver", value],
                ["scaled", "divide", "aggregate", degree.rescale_factor],
                ["seeded", "add", "initial", "scaled"],
            ]
        )
        result["s"] = "seeded"
    spec["blocks"]["seed"] = dict(ops=ops, returns=result)
    return paths


def _inverse(core):
    # The degree-major presets do not rescale the inverse after truncating m.
    if core.architecture == "esen" and core.mmax_list[0] < core.lmax_list[0]:
        return "rotate_transpose"
    return "rotate_inv"


def _orders(ops, paths, branch, key, endpoint):
    """Each nonzero order has two real branches sharing an invariant gate projection."""
    prefix = "message_block.so2_block_" + ("source" if endpoint == "sender" else "target")

    def name(suffix):
        return f"{key}_{suffix}"

    def linear(label, source, layer, path):
        kind = "linear" if layer.bias is not None else "linear_no_bias"
        ops.append([name(label), kind, name(source) if source != "edge" else source, _linear(layer.out_features)])
        paths[name(label)] = prefix + "." + path

    orders = [name(f"m{m}") for m in range(len(branch.so2_conv) + 1)]
    ops.extend(
        [
            [name("features"), endpoint, "s"],
            [name("local"), "rotate", name("features")],
            [orders, "so2_split", name("local")],
        ]
    )
    linear("fc1_dist0", "edge", branch.fc1_dist0, "fc1_dist0")
    ops.append([name("gate0"), "silu", name("fc1_dist0")])
    linear("fc1_m0", "m0", branch.fc1_m0, "fc1_m0")
    ops.append([name("gated0"), "mul", name("gate0"), name("fc1_m0")])
    linear("fc2_m0", "gated0", branch.fc2_m0, "fc2_m0")
    outputs = [name("fc2_m0")]
    for i, conv in enumerate(branch.so2_conv):
        m, path = f"m{i+1}", f"so2_conv.{i}."
        linear(m + "_fc1_dist", "edge", conv.fc1_dist, path + "fc1_dist")
        ops.extend(
            [
                [name(m + "_gates"), "silu", name(m + "_fc1_dist")],
                [[name(m + "_gate_r"), name(m + "_gate_i")], "split", name(m + "_gates")],
            ]
        )
        for sign in ("r", "i"):
            first, second = "fc1_" + sign, "fc2_" + sign
            linear(m + "_" + first, m, getattr(conv, first), path + first)
            ops.append([name(m + "_gated_" + sign), "mul", name(m + "_gate_" + sign), name(m + "_" + first)])
            linear(m + "_" + second, m + "_gated_" + sign, getattr(conv, second), path + second)
        outputs.append(name(m + "_out"))
        ops.append([outputs[-1], "so2_complex", name(m + "_fc2_r"), name(m + "_fc2_i")])
    ops.append([name("out"), "so2_merge", *outputs])


def _escn(core, layer):
    lmax, m = core.lmax_list[0], core.mmax_list[0]
    message = layer.message_block
    edge = message.edge_block
    local = f"SO3_grid.{lmax}.{m}"
    grid = f"SO3_grid.{lmax}.{lmax}"
    paths = dict(
        dist="message_block.edge_block.fc1_dist",
        edge_proj="message_block.edge_block.fc1_edge_attr",
        local_grid=local,
        local_update=local,
        current=grid,
        incoming=grid,
        update=grid,
    )
    ops = [["dist", "linear", "rbf", _linear(edge.edge_channels)]]
    _endpoints(ops, paths, edge.source_embedding, "message_block.edge_block.", concat=False)
    ops.extend(
        [
            ["pair", "add", "source", "target"],
            ["attr", "add", "pair", "dist"],
            ["act", "silu", "attr"],
            ["edge_proj", "linear", "act", _linear(edge.edge_channels)],
            ["edge", "silu", "edge_proj"],
        ]
    )
    _orders(ops, paths, message.so2_block_source, "src", "sender")
    _orders(ops, paths, message.so2_block_target, "dst", "receiver")
    ops.extend(
        [
            ["message", "add", "src_out", "dst_out"],
            ["local_grid", "s2_grid", "message", _grid(layer.SO3_grid[lmax][m], local=True)],
            ["local_act", "silu", "local_grid"],
            ["local_update", "s2_project", "local_act"],
            ["global_update", "rotate_transpose", "local_update"],
            ["aggregate", "index_add_receiver", "global_update"],
            ["current", "s2_grid", "s", _grid(layer.SO3_grid[lmax][lmax])],
            ["incoming", "s2_grid", "aggregate", _grid(layer.SO3_grid[lmax][lmax])],
            ["joined", "concat", "current", "incoming"],
        ]
    )
    value = "joined"
    for k in range(1, 4):
        target = f"fc{k}_sphere"
        paths[target] = target
        ops.append([target, "linear_no_bias", value, _linear(core.sphere_channels)])
        value = target
        if k < 3:
            value = f"act{k}"
            ops.append([value, "silu", target])
    ops.append(["update", "s2_project", value])
    return ops, paths, "update"


def _esen(core, layer):
    edge, atom = layer.edge_wise, layer.atom_wise
    first = edge.so2_conv_1
    hidden = edge.hidden_channels
    paths = dict(
        normalized="norm_1",
        radial="edge_wise.so2_conv_1.rad_func",
        so2_conv_1="edge_wise.so2_conv_1",
        so2_conv_2="edge_wise.so2_conv_2",
        pre="norm_2",
    )
    ops = [
        ["normalized", "sphere_norm", "s", core.norm_type],
        ["src", "sender", "normalized"],
        ["dst", "receiver", "normalized"],
        ["pair", "concat", "src", "dst"],
        ["local", "rotate", "pair"],
        ["radial", "radial_mlp", "edge", _widths(first.rad_func)],
        ["modulated", "so2_modulate", "local", "radial"],
        [
            ["so2_conv_1", "gates"],
            "so2_linear",
            "modulated",
            dict(width=hidden, extra=[first.extra_m0_output_channels]),
        ],
    ]
    if edge.act_type == "gate":
        paths["activated"] = "edge_wise.act"
        ops.append(["activated", "sphere_gate", "so2_conv_1", "gates"])
    else:
        lmax, m = core.lmax_list[0], core.mmax_list[0]
        paths["grid"] = paths["edge_out"] = f"edge_wise.SO3_grid.{lmax}.{m}"
        ops.extend(
            [
                ["scalars", "silu", "gates"],
                ["grid", "s2_grid", "so2_conv_1", _grid(edge.SO3_grid[lmax][m], local=True)],
                ["edge_act", "silu", "grid"],
                ["edge_out", "s2_project", "edge_act"],
                ["activated", "replace_scalar", "edge_out", "scalars"],
            ]
        )
    ops.append(["so2_conv_2", "so2_linear", "activated", dict(width=core.sphere_channels)])
    value = "so2_conv_2"
    if edge.use_envelope:
        ops.append(["tapered", "head_mul", "window", value])
        value = "tapered"
    ops.extend(
        [
            ["global_value", _inverse(core), value],
            ["aggregate", "sum_receiver", "global_value"],
            ["residual", "add", "s", "aggregate"],
            ["pre", "sphere_norm", "residual", core.norm_type],
        ]
    )
    if hasattr(atom, "mlp"):
        paths.update(
            node_grid="atom_wise.grid",
            node_out="atom_wise.grid",
            up="atom_wise.mlp.0",
            hidden="atom_wise.mlp.2",
            down="atom_wise.mlp.4",
        )
        ops.extend(
            [
                ["node_grid", "s2_grid", "pre", _grid(atom.grid)],
                ["up", "linear_no_bias", "node_grid", _linear(hidden)],
                ["act", "silu", "up"],
                ["hidden", "linear_no_bias", "act", _linear(hidden)],
                ["activated_node", "silu", "hidden"],
                ["down", "linear_no_bias", "activated_node", _linear(core.sphere_channels)],
                ["node_out", "s2_project", "down"],
            ]
        )
        value = "node_out"
    else:
        paths.update(
            projected="atom_wise.scalar_mlp.0",
            up="atom_wise.linear_1",
            gated="atom_wise.act",
            down="atom_wise.linear_2",
        )
        ops.extend(
            [
                ["scalar", "degree", "pre", 0],
                ["projected", "linear", "scalar", _linear(atom.scalar_mlp[0].out_features)],
                ["activation", "silu", "projected"],
                ["up", "so3_linear", "pre", hidden],
                ["gated", "sphere_gate", "up", "activation"],
                ["down", "so3_linear", "gated", core.sphere_channels],
            ]
        )
        value = "down"
    ops.append(["updated", "add", "residual", value])
    return ops, paths, "updated"


def _v2_values(ops, paths, ga):
    """Expose both convolutions and the intervening S² or scalar gate."""
    paths.update(so2_conv_1="ga.so2_conv_1", so2_conv_2="ga.so2_conv_2")
    alpha = ga.num_heads * ga.attn_alpha_channels
    gate = ga.so2_conv_1.extra_m0_output_channels - alpha
    extra = [alpha, gate] if gate else [alpha]
    labels = ["so2_conv_1", "alpha"] + (["gates"] if gate else [])
    ops.append([labels, "so2_linear", "local", dict(width=ga.hidden_channels, extra=extra)])
    if ga.use_gate_act:
        paths["act"] = "ga.gate_act"
        ops.append(["act", "sphere_gate", "so2_conv_1", "gates"])
        value = "act"
    else:
        lmax, m = ga.lmax_list[0], ga.mmax_list[0]
        paths["local_grid"] = paths["edge_out"] = f"ga.SO3_grid.{lmax}.{m}"
        ops.extend(
            [
                ["local_grid", "s2_grid", "so2_conv_1", _grid(ga.SO3_grid[lmax][m], local=True)],
                ["local_act", "silu", "local_grid"],
                ["edge_out", "s2_project", "local_act"],
            ]
        )
        value = "edge_out"
        if ga.use_sep_s2_act:
            ops.extend([["scalars", "silu", "gates"], ["act", "replace_scalar", value, "scalars"]])
            value = "act"
    ops.append(["so2_conv_2", "so2_linear", value, dict(width=ga.num_heads * ga.attn_value_channels)])
    return "so2_conv_2"


def s2_feed_forward(ops, paths, norm_type, ffn, stochastic_depth=None):
    """Expand the pre-norm residual shared by Equiformer V2 and the E2Former towers."""
    lmax, h = ffn.max_lmax, ffn.hidden_channels
    paths.update(up="ffn.so3_linear_1", down="ffn.so3_linear_2")
    ops.append(["norm_2", "sphere_norm", "residual", norm_type])
    gated = not ffn.use_grid_mlp and ffn.use_gate_act
    if gated or ffn.use_sep_s2_act:
        paths["gate"] = "ffn.scalar_mlp.0" if ffn.use_grid_mlp else "ffn.gating_linear"
        ops.extend([["f0", "degree", "norm_2", 0], ["gate", "linear", "f0", _linear(lmax * h if gated else h)]])
    ops.append(["up", "so3_linear", "norm_2", h])
    if gated:
        paths["ffn"] = "ffn.gate_act"
        ops.append(["ffn", "sphere_gate", "up", "gate"])
        value = "ffn"
    else:
        paths["grid"] = paths["coeff"] = f"ffn.SO3_grid.{lmax}.{lmax}"
        ops.append(["grid", "s2_grid", "up", _grid(ffn.SO3_grid[lmax][lmax])])
        value = "grid"
        if ffn.use_grid_mlp:
            for i, module in enumerate(ffn.grid_mlp):
                label = f"mlp_{i}"
                if isinstance(module, nn.Linear):
                    paths[label] = f"ffn.grid_mlp.{i}"
                    ops.append([label, "linear_no_bias", value, _linear(module.out_features)])
                else:
                    ops.append([label, "silu", value])
                value = label
        else:
            ops.append(["node_act", "silu", value])
            value = "node_act"
        ops.append(["coeff", "s2_project", value])
        value = "coeff"
        if ffn.use_sep_s2_act:
            ops.extend([["scalar", "silu", "gate"], ["ffn", "replace_scalar", value, "scalar"]])
            value = "ffn"
    ops.append(["down", "so3_linear", value, ffn.output_channels])
    branch = drop_path(ops, paths, "down", stochastic_depth, "drop_path")
    ops.append(["updated", "add", "residual", branch])


def _v3_values(ops, paths, ga):
    paths.update(so2_linear_1="ga.so2_linear_1", so2_linear_2="ga.so2_linear_2", act="ga.act")
    # V3 scales the leading m=0 rows by the input width of the value map.
    projection = dict(width=ga.num_heads * ga.attn_value_channels, scalar_gain=1 / math.sqrt(2))
    if ga.so2_linear_2.num_in_channels != projection["width"]:
        projection["m0_gain_rows"] = min(ga.so2_linear_2.num_in_channels, ga.so2_linear_2.fc_m0.out_features)
    ops.extend(
        [
            [
                ["so2_linear_1", "alpha", "gates"],
                "so2_linear",
                "local",
                dict(width=ga.num_hidden_channels, extra=list(ga.split_m0_channels_list)),
            ],
            ["act", "s2_swiglu", "so2_linear_1", "gates", list(ga.grid_resolution_list)],
            ["so2_linear_2", "so2_linear", "act", projection],
        ]
    )
    return "so2_linear_2"


def _attention(core, layer):
    ga, ffn = layer.ga, layer.ffn
    v3 = core.architecture == "equiformer_v3"
    # Both attention schedules borrow ga.act. The checkpointed variant
    # recomputes the same gated product in backward and owns the same tables.
    gate = "sep-merge_gates2_swiglu"
    if v3 and (ga.activation not in (gate, gate + "_mem") or ffn.activation != gate or not ffn.use_grid_mlp):
        raise ValueError("EquiformerV3 recipe requires sep-merge_gates2_swiglu attention and grid FFN")
    if (
        layer.proj_drop is not None
        or any(isinstance(m, nn.Dropout) and m.p for m in layer.modules())
    ):
        raise ValueError(f"{core.architecture} recipe requires zero attention and projection dropout")

    paths = dict(norm_1="norm_1", norm_2="norm_2", activated="ga.alpha_act", alpha_dot="ga.alpha_dot", proj="ga.proj")
    ops = []
    if ga.use_atom_edge_embedding:
        _endpoints(ops, paths, ga.source_embedding, "ga.")
    c, h = core.sphere_channels, core.ffn_hidden_channels
    gain = 1 / math.sqrt(2)
    by_degree = ga.use_rad_l_parametrization if v3 else ga.use_m_share_rad
    additive = v3 and ga.use_add_merge
    if v3:
        paths["rad_func"] = "ga.rad_func.net"
    else:
        paths["rad_func"] = "ga.rad_func" if by_degree else "ga.so2_conv_1.rad_func"
    widths = _widths(ga.rad_func if v3 or by_degree else ga.so2_conv_1.rad_func)
    if additive:
        widths = dict(widths=widths, output_gain=gain)
    ops.extend(
        [
            ["norm_1", "sphere_norm", "s", core.norm_type],
            ["rad_func", "radial_mlp", "features" if ga.use_atom_edge_embedding else "rbf", widths],
            ["src", "sender", "norm_1"],
            ["dst", "receiver", "norm_1"],
            ["pair", "concat", "src", "dst"],
        ]
    )
    if by_degree:
        paths["gated"] = "ga.rad_func.expand_index" if v3 else "ga.expand_index"
        ops.append(["gated", "degree_gate", "pair", "rad_func"])
        if additive:
            ops.extend(
                [
                    [["left_endpoint", "right_endpoint"], "split", "gated"],
                    ["combined", "add", "left_endpoint", "right_endpoint"],
                ]
            )
        ops.append(["local", "rotate", "combined" if additive else "gated"])
    else:
        ops.extend([["rotated", "rotate", "pair"], ["local", "so2_modulate", "rotated", "rad_func"]])
    values = (_v3_values if v3 else _v2_values)(ops, paths, ga)
    normalize = not isinstance(ga.alpha_norm, nn.Identity)
    if normalize:
        paths["alpha_norm"] = "ga.alpha_norm"
        norm = ga.num_heads if isinstance(ga.alpha_norm, nn.LayerNorm) else dict(heads=ga.num_heads, norm="rms")
        ops.append(["alpha_norm", "head_norm", "alpha", norm])
    ops.extend(
        [
            ["activated", "smooth_leaky_relu", "alpha_norm" if normalize else "alpha"],
            ["alpha_dot", "head_score", "activated", ga.num_heads],
        ]
    )
    if v3:
        options = dict(normalization="graph_softmax", eps=ga.eps)
        if ga.softcap is not None:
            options["softcap"] = ga.softcap
        if core.embed.envelope is None:
            ops.append(["ones", "ones", "rbf"])
        ops.append(
            ["weights", "attention", "alpha_dot", "window" if core.embed.envelope is not None else "ones", options]
        )
    else:
        ops.append(["weights", "softmax_receiver", "alpha_dot", dict(eps=1.0e-16, detach_max=True)])
    ops.extend(
        [
            ["weighted", "head_mul", "weights", values],
            ["global_value", "rotate_inv", "weighted"],
            ["aggregate", "sum_receiver" if v3 else "index_add_receiver", "global_value"],
            ["proj", "so3_linear", "aggregate", c],
        ]
    )
    projected = drop_path(ops, paths, "proj", layer.drop_path, "drop_path")
    ops.append(["residual", "add", projected, "s"])
    if not v3:
        s2_feed_forward(ops, paths, core.norm_type, ffn, layer.drop_path)
        return ops, paths, "updated"
    paths.update(
        scalar_mlp="ffn.scalar_mlp.0.linear",
        up="ffn.so3_linear_1",
        grid="ffn.so3_grid",
        gate="ffn.grid_mlp.gating_linear",
        grid_linear_1="ffn.grid_mlp.grid_linear_1",
        grid_linear_2="ffn.grid_mlp.grid_linear_2",
        coefficients="ffn.so3_grid",
        down="ffn.so3_linear_2",
    )
    # Retain the editable scalar/grid branches in the shipped FFN. Specialize
    # its channel maps and quadrature independently of the attention grid.
    ffn_ops = _template("equiformer_v3")["blocks"]["first"]["ops"][-1]
    for _, line in _instructions([ffn_ops], 2):
        name = line[0]
        if name == "norm_2":
            line[-1] = core.norm_type
        elif name in ("scalar_mlp", "grid_linear_1"):
            line[-1] = _linear(2 * h)
        elif name in ("gate", "grid_linear_2"):
            line[-1] = _linear(h)
        elif name == "up":
            line[-1] = h
        elif name == "grid":
            line[-1] = _grid(ffn.so3_grid)
        elif name == "down":
            line[-1] = dict(width=c, scalar_gain=gain)
        elif name == "updated":
            line[2] = drop_path(ops, paths, "down", layer.drop_path, "drop_path")
        ops.append(line)
    return ops, paths, "updated"


def make_template(core, cutoff):
    v3 = core.architecture == "equiformer_v3"
    smooth = core.architecture == "esen"
    if cutoff is None:
        from ...presets import default_params

        cutoff = default_params(core.architecture)[0]["cutoff_sr"]
    sphere = dict(
        lmax=core.lmax if v3 else core.lmax_list[0],
        mmax=core.mmax if v3 else core.mmax_list[0],
        edge_sign=core.requires.rotations[0].edge_sign,
    )
    spec = dict(
        schema=2,
        channels=core.dim_embedding,
        num_rbf=core.num_rbf,
        cutoff=cutoff,
        vectors=False,
        sphere=sphere,
        edge_convention=core.requires.edge_convention,
        blocks={},
        state={},
    )
    if smooth and core.embed.degree.use_envelope:
        spec.update(window_exponent=5, window_cutoff=core.embed.degree.cutoff)
    if v3 and core.embed.envelope is not None:
        spec.update(
            window_input="edge_envelope_weight",
            window_exponent=core.embed.envelope.exponent,
            window_cutoff=core.embed.envelope.cutoff,
        )
    if core.dim_embedding != core.sphere_channels:
        spec["sphere_channels"] = core.sphere_channels
        spec["state"]["scalar_out"] = dict(domain="node", irrep="0e", width=core.sphere_channels)
        spec["output_state"] = "scalar_out"
    seed = _seed(core, spec)
    first = core.blocks[0].module
    if v3 or core.architecture == "equiformer_v2":
        ops, paths, value = _attention(core, first)
    elif smooth:
        ops, paths, value = _esen(core, first)
    else:
        ops, paths, value = _escn(core, first)
    ports = {}
    for i, block in enumerate(core.blocks):
        name = f"layer{i}"
        # Make layer options independently editable in the exported template.
        body, output = deepcopy(ops), value
        if getattr(block, "residual", False):
            body.append(["result", "add", "s", output])
            output = "result"
        inputs = ["s", "edge"] if smooth else ["s"]
        ports[name] = (inputs, [output])
        result = {key: key for key in ("x", *spec["state"])}
        if i == len(core.blocks) - 1:
            if core.head.norm is not None:
                body.append(["norm", "sphere_norm", output, core.norm_type])
                output = "norm"
            body.append(["out", "degree", output, 0])
            result[spec.get("output_state", "x")] = "out"
        result["s"] = output
        spec["blocks"][name] = dict(ops=body, returns=result)
    spec["schedule"] = ["seed", *(f"layer{i}" for i in core.schedule)]
    return spec, seed, paths, ports
