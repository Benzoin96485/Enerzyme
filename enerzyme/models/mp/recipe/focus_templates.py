"""Export the focus stack and Cartesian descriptor using live preset dimensions."""

from copy import deepcopy

from torch import nn

from .bind import _template


def _linear(width):
    return dict(width=width, init="torch")


def _joined(ops, stem, fields):
    left, *others = fields
    for index, right in enumerate(others):
        name = f"{stem}{index}"
        ops.append([name, "concat", left, right])
        left = name
    return left


def _gated(ops, paths, stem, source, path, focus, glu):
    value, gate, result = f"{stem}_value", f"{stem}_gate", f"{stem}_delta"
    if glu:
        if focus == 1:
            ops.append([[value, gate], "split", source])
        else:
            ops.append([[value, gate], "head_split", source, focus])
    else:
        # gate(x) is gate([1, x_non_scalar], x) with the same degree maps.
        scalar, one = f"{stem}_scalar", f"{stem}_one"
        ops.extend([[scalar, "degree", source, 0], [one, "ones_like", scalar], [value, "replace_scalar", source, one]])
        gate = source
    ops.append([result, "focus_gate", value, gate, dict(focus=focus)])
    paths[result] = path
    return result


def _norm(ops, paths, name, value, path, layer):
    if isinstance(layer, nn.Identity):
        return value
    paths[name] = path
    ops.append([name, "degree_rms", value, dict(eps=layer.eps)])
    return name


def _focus_feedforward(ops, paths, index, layer, x):
    ffn = layer.ffns[index]
    stem = f"ffn{index}"
    prefix = f"ffns.{index}."
    pre = _norm(ops, paths, stem + "_pre", x, f"pre_ffn_norms.{index}", layer.pre_ffn_norms[index])
    up, down = stem + "_up", stem + "_down"
    paths.update({up: prefix + "so3_linear_1", down: prefix + "so3_linear_2"})
    ops.append([up, "focus_so3_linear", pre, dict(width=ffn.so3_linear_1.out_channels)])
    if ffn.use_grid:
        from ..equivariant.s2.lebedev import resolve_lebedev_precision
        from ..nn.activation import SwiGLU

        grid, value, gate = stem + "_grid", stem + "_value", stem + "_gate"
        activated, product, hidden = stem + "_act", stem + "_product", stem + "_coefficients"
        paths[grid] = paths[hidden] = prefix + "grid_proj"
        options = dict(quadrature="lebedev")
        if ffn.grid_proj.precision != resolve_lebedev_precision(ffn.grid_proj.lmax):
            options["precision"] = ffn.grid_proj.precision
        if ffn.grid_proj.normalization == "norm":
            options["normalization"] = "norm"
        ops.extend([[grid, "s2_grid", up, options], [[value, gate], "split", grid]])
        if ffn.grid_act is not None:
            if type(ffn.grid_act) is not SwiGLU or ffn.grid_act.gate_first:
                raise ValueError("Unknown DPA4 grid activation or channel order.")
            ops.append([activated, "silu", gate])
            gate = activated
        ops.extend([[product, "mul", gate, value], [hidden, "s2_project", product]])
    else:
        hidden = _gated(ops, paths, stem, up, prefix + "act", 1, ffn.glu_activation)
    ops.append([down, "focus_so3_linear", hidden, dict(width=layer.channels, zero=True)])
    post = _norm(ops, paths, stem + "_post", down, f"post_ffn_norms.{index}", layer.post_ffn_norms[index])
    result = stem + "_result"
    ops.append([result, "add", x, post])
    return result


def _focus_step(layer):
    conv = layer.so2_conv
    width, focus = conv.hidden_channels, conv.n_focus
    ops = []
    paths = {"pre": "so2_conv.pre_mix", "radial": "so2_conv.radial_hidden_proj", "post": "so2_conv.post_mix"}
    x = _norm(ops, paths, "normalized", "s", "pre_so2_norm", layer.pre_so2_norm)
    ops.extend(
        [
            ["pre", "linear_no_bias", x, _linear(width)],
            ["source", "sender", "pre"],
            ["local", "rotate", "source"],
            ["zonal", "zonal_seed", "edge_radial_features", layer.channels],
            ["radial", "linear_no_bias", "zonal", _linear(width)],
        ]
    )
    mixer = conv.radial_mixer
    if mixer is None:
        # No dynamic kernel. Repeat each degree's weight for orders 0..l.
        orders = [f"radial_m{i}" for i in range(conv.mmax + 1)]
        ops.append([orders if len(orders) > 1 else orders[0], "so2_split", "radial"])
        degree = [f"weight_l{i}" for i in range(conv.lmax + 1)]
        ops.append([degree, "split", orders[0]])
        channels = [d for m in range(conv.mmax + 1) for d in degree[m:]]
        weights = _joined(ops, "order_weights", channels)
        ops.append(["mixed", "so2_modulate", "local", weights])
    else:
        paths["mixed"] = "so2_conv.radial_mixer"
        ops.append(["mixed", "dynamic_degree_mix", "local", "radial", dict(mode=mixer.mode, rank=mixer.rank)])
    local = "mixed"
    for k, linear in enumerate(conv.so2_layers):
        stem = f"mix{k}"
        name = stem + "_linear"
        paths[name] = f"so2_conv.so2_layers.{k}"
        ops.append([name, "focus_so2_linear", local, dict(width=linear.out_channels * focus, focus=focus)])
        delta = _gated(ops, paths, stem, name, f"so2_conv.so2_acts.{k}", focus, linear.out_channels == 2 * conv.Cf)
        ops.append([stem, "add", local, delta])
        local = stem
    weights = "window"
    if conv.attn_radial_bias is not None:
        paths.update(logits="so2_conv.attn_radial_bias", alpha="so2_conv.z_bias")
        ops.extend(
            [
                ["radial0", "degree", "radial", 0],
                ["logits", "linear_no_bias", "radial0", _linear(conv.attn_radial_bias.out_features)],
                ["alpha", "attention", "logits", "window", dict(normalization="dpa4", focus=focus, eps=conv.eps)],
                ["weights", "mul", "alpha", "window"],
            ]
        )
        weights = "weights"
    ops.extend(
        [
            ["weighted", "head_mul", weights, local],
            ["message", "rotate_inv", "weighted"],
            ["aggregate", "sum_receiver", "message"],
            ["post", "zero_linear_no_bias", "aggregate", layer.channels],
        ]
    )
    update = _norm(ops, paths, "update", "post", "post_so2_norm", layer.post_so2_norm)
    ops.append(["residual", "add", "s", update])
    value = "residual"
    for k in range(len(layer.ffns)):
        value = _focus_feedforward(ops, paths, k, layer, value)
    return ops, paths, value


def _focus(core, spec):
    spec["sphere"].update(lmax=core.lmax, mmax=core.mmax)
    # A legacy Core can differ from the current shipped example.
    spec["inverse_rescale"] = core.inverse_rescale
    spec["embedding_inputs"]["edge_radial_features"] = core.channels
    blocks = spec["blocks"]
    seed, head = blocks["seed"], blocks["output"]
    seed_paths = dict(projection="sphere_proj")
    ops = seed["ops"]
    named = {line[0]: line for line in ops if isinstance(line[0], str)}
    named["zonal"][-1] = core.channels
    named["projection"][-1] = _linear(core.channels)
    env = core.embed.env_embed
    if env is None:
        seed["ops"] = ops[: ops.index(named["initial"]) + 1] + [
            named["projection"],
            ["seeded", "replace_scalar", "initial", "projection"],
        ]
    else:
        seed_paths.update(
            types="env_embed.env_type_embed",
            rbf_in="env_embed.rbf_proj.0",
            rbf_out="env_embed.rbf_proj.2",
            env_in="env_embed.g_net.0",
            env_out="env_embed.g_net.2",
            film="env_embed.output_proj",
        )
        named["types"][-1].update(elements=env.env_type_embed.num_embeddings, width=env.env_type_embed.embedding_dim)
        named["film"][-1] = 2 * core.channels
    spec["blocks"] = {"seed": seed}
    if core.channels != core.dim_embedding:
        spec.update(
            sphere_channels=core.channels,
            state=dict(scalar_out=dict(domain="node", irrep="0e", width=core.channels)),
            output_state="scalar_out",
        )
        seed["returns"]["scalar_out"] = "scalar_out"
        head["returns"].update(x="x", scalar_out="scalar")
    ops, paths, value = _focus_step(core.blocks[0].module)
    paths = {k: "module." + v for k, v in paths.items()}
    ports = {}
    for i in range(len(core.blocks)):
        label = f"layer{i}"
        spec["blocks"][label] = dict(ops=deepcopy(ops), returns=dict(seed["returns"], s=value))
        # The embedding already supplies the compact m=0 degree rows.
        ports[label] = (["s", "zonal"], [value])
    spec["blocks"]["output"] = head
    spec["schedule"] = ["seed", *(f"layer{i}" for i in core.schedule), "output"]
    return seed_paths, paths, {"normalized": "norm"}, ports


def _descriptor(core, spec):
    block = core.blocks[0]
    readout = block.readout
    body = spec["blocks"]["moments"]
    spec["state"]["descriptor"]["width"] = core.dim_feature_out
    lines = body["ops"]
    named = {line[0]: line for line in lines if isinstance(line[0], str)}
    named["pre"][-1] = _linear(block.pair_film.in_proj.out_features)
    named["logits"][-1] = _linear(block.pair_film.out_proj.out_features)
    paths = dict(pre="pair_film.in_proj", logits="pair_film.out_proj")
    c, modes = block.channels, block.radial_modes
    if modes:
        start = lines.index(named["bounded"]) + 1
        lines[start] = [["delta", "offset", "mix"], "split_widths", "bounded", [c, c, c * modes]]
        start = lines.index(named["scaled"])
        lines[start : start + 2] = [
            [["shared", "modes"], "split_widths", "rbf", [c, modes]],
            ["scaled", "mul", "gain", "shared"],
            ["base", "add", "scaled", "shift"],
            ["adjust", "mix_modes", "mix", "modes"],
            ["amplitude", "add", "base", "adjust"],
        ]
    ops = lines[: lines.index(named["moment0"]) + 1]
    first = block.degree_channels[1]
    rows = [f"y{d}" for d in range(1, block.lmax + 1)]
    ops.extend(
        [
            [["prefix", "unused"], "split_widths", "weighted", [first, c - first]],
            ["angular", "mul", "prefix", "window"],
            [rows, "cartesian_harmonics", "bond_vector", dict(lmax=block.lmax, epsilon=1.0e-7)],
        ]
    )
    amplitudes = {first: "angular"}
    grams = []
    for d, width in enumerate(block.degree_channels[1:], 1):
        if width not in amplitudes:
            amplitude = amplitudes[width] = f"angular{d}"
            ops.append([[amplitude, f"unused{d}"], "split_widths", "angular", [width, first - width]])
        msg, total, moment = f"msg{d}", f"sum{d}", f"moment{d}"
        ops.extend(
            [
                [msg, "mul", amplitudes[width], rows[d - 1]],
                [total, "sum_receiver", msg],
                [moment, "normalize_moment", total, "massL"],
            ]
        )
        if d <= 2:
            mix, aligned = f"mix{d}", f"aligned{d}"
            ops.extend([[mix, "zero_linear_no_bias", moment, width], [aligned, "add", moment, mix]])
            paths[mix] = f"readout.alignment.{d-1}"
            moment = aligned
        gram, probe = f"gram{d}", f"probe{d}"
        grams.append(gram)
        ops.extend([[gram, "channel_gram", moment], [probe, "orthonormal_probe", moment, readout.ranks[d - 1]]])
        paths[gram] = "readout"
        paths[probe] = f"readout.probes.{d-1}"
    cubics = []
    for triple in readout.triples:
        name = "cubic" + "".join(map(str, triple))
        cubics.append(name)
        paths[name] = "readout"
        if triple == (1, 1, 2):
            ops.append([[name, "quartic"], "vector_tensor_invariants", "probe1", "probe2"])
        else:
            ops.append([name, "gaunt_bispectrum", *(f"probe{k}" for k in triple)])
    gram_values = _joined(ops, "grams", grams)
    cubic_values = _joined(ops, "cubics", cubics)
    ops.extend(
        [
            ["low", "concat", "moment0", gram_values],
            ["high", "concat", cubic_values, "quartic"],
            named["invariants"],
            named["tail"],
            named["raw"],
            named["calibrated"],
        ]
    )
    body["ops"] = ops
    return {}, paths, dict(calib_mean="calib_mean", calib_scale="calib_scale"), dict(moments=(["bond_vector"], ["raw"]))


def make_template(core, name):
    spec = _template(name)
    spec.update(channels=core.dim_embedding, num_rbf=core.num_rbf, cutoff=core.cutoff_sr)
    return spec, *(_focus(core, spec) if name == "dpa4" else _descriptor(core, spec))
