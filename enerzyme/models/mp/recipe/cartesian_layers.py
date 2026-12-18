"""Declarative frame projections, graph-level allocation and Cartesian shells."""

import math


def subgraph(ops, view):
    """Move a transport to a named subset without changing its node domain."""
    for line in ops:
        label, kind = line[:2]
        if label in ("u", "q", "env"):
            # Form geometry before gathering the independent radial rows.
            line[0] = label + "_all"
            if label == "q":
                line[2:] = ["u_all", "u_all"]
        elif kind in ("sender", "receiver"):
            line[1:] = ["row_gather", line[2], view + "_" + kind]
        elif kind == "sum_receiver":
            line[1:] = ["node_sum", line[2], view + "_receiver"]
        elif line[2] == "rbf":
            line[2] = view + "_rbf"
    for key in ("u", "q", "env"):
        idx = next(i for i, op in enumerate(ops) if op[0] == key + "_all")
        ops.insert(idx + 1, [key, "row_gather", key + "_all", view + "_rows"])


def frame_mixing(frame, paths, view, main_view):
    """Expand the longitudinal, transverse and traceless edge-frame channels."""
    ops = []
    c = frame.s.out_features

    def op(name, kind, *args):
        key = "frame_" + name
        ops.append([key, kind, *args])
        return key

    def linear(name, path, source):
        layer = frame.get_submodule(path)
        kind = "linear_no_bias" if layer.bias is None else "linear"
        key = op(name, kind, source, dict(width=layer.out_features, init="torch"))
        paths[key] = "efm." + path
        return key

    def project(name, source):
        x = linear("proj_" + name, name, source)
        if view:
            return op(name, "row_gather", x, view + "_sender")
        return op(name, "sender", x)

    def split(key, source, sizes):
        names = [f"frame_{key}_{i}" for i in range(len(sizes))]
        ops.append([names, "split_widths", source, sizes])
        return names

    def radial(name, vector, coefficient):
        return op(name, "mul", coefficient, vector)

    if view:
        u, q = (op(key, "row_gather", key + ("_all" if main_view else ""), view + "_rows") for key in ("u", "q"))
        rbf = view + "_rbf"
    else:
        u, q, rbf = "u", "q", "rbf"
    env = op("window", "switch_window", "bond_length", dict(cutoff=frame.radius, width=1.0, order=2))
    if view:
        env = op("env", "row_gather", env, view + "_rows")
    r = linear("r0", "radial.0", rbf)
    r = op("active", "silu", r)
    paths[r] = "efm.radial.1"
    r = linear("r2", "radial.2", r)
    s = project("s", "scalar_norm")
    if frame.first:
        axial = op("axial", "concat", s, r)
    else:
        r0, r1, r2 = split("radial", r, [c, 2 * c, c])
        v, t = project("v", "vector"), project("t", "tensor")
        vu = op("vu", "dot", v, u)
        tu = op("tu", "stf_apply", u, t)
        utu = op("utu", "dot", tu, u)
        pair = op("axial_pair", "concat", s, r0)
        tensor = op("axial_t", "scale", utu, math.sqrt(1.5))
        axial = op("axial", "concat", pair, op("axial_vt", "concat", vu, tensor))
        w = op("w", "scale", op("orthogonal", "sub", tu, radial("parallel", u, utu)), math.sqrt(2))
        p = op("p", "sub", v, radial("parallel_v", u, vu))
        plane = radial("plane", op("vw", "concat", p, w), r1)
        aligned = radial("parallel_t", op("q_scaled", "scale", q, 1.5), utu)
        remaining = op("remaining", "sub", t, aligned)
        shear = op("shear", "scale", op("uw", "stf_outer", u, w), math.sqrt(2))
        traceless = radial("traceless", op("orthogonal_t", "sub", remaining, shear), r2)
    for j, layer in enumerate(frame.layers):
        name, path = f"step{j}_", f"layers.{j}."
        mixed = linear(name + "m0", path + "m0", axial)
        s, a, b = split(name + "components", mixed, [c] * 3)
        gates = linear(name + "gate", path + "gate", s)
        gains = op(name + "gains", "sigmoid", gates)
        az, bz, *rest = split(name + "gain", gains, [c, c] if frame.first else [c, c, 2 * c, c])
        ca = op(name + "a", "mul", az, a)
        cb = op(name + "b", "mul", bz, b)
        va = op(name + "sa", "concat", op(name + "act", "silu", s), ca)
        out = op(name + "sab", "concat", va, cb)
        axial = out if layer.initial else op(name + "axial", "add", out, axial)
        if not frame.first:
            m1 = linear(name + "m1", path + "m1", plane)
            m2 = linear(name + "m2", path + "m2", traceless)
            v, t = radial(name + "v", m1, rest[0]), radial(name + "t", m2, rest[1])
            plane = v if layer.initial else op(name + "plane", "add", plane, v)
            traceless = t if layer.initial else op(name + "tensor", "add", traceless, t)
    s, a, d = split("final", axial, [c] * 3)
    v = radial("axial_vector", u, a)
    t = radial("axial_tensor", op("axial_basis", "scale", q, math.sqrt(1.5)), d)
    if not frame.first:
        p, w = split("transverse", plane, [c, c])
        v = op("vector", "add", v, p)
        shear = op("out_shear", "scale", op("out_uw", "stf_outer", u, w), math.sqrt(2))
        t = op("tensor", "add", op("expanded", "add", t, shear), traceless)
    weight = op("weight", "scale", env, 0.25)
    for j, (key, field) in enumerate(zip(("s", "v_current", "t_current"), (s, v, t))):
        weighted = radial(key + "_weighted", field, weight)
        total = (op(key + "_sum", "node_sum", weighted, view + "_receiver") if view
                 else op(key + "_sum", "sum_receiver", weighted))
        delta = linear(key + "_out", f"exit.{j}", total)
        ops.append([key, "add", key + "_local", delta])
    return ops


def electronic_attention(block, paths, source, output):
    """Allocate total molecular charge and spin separately across all atoms."""
    film = block.attention.film
    score = block.attention.score[0]
    ops = [
        ["charge_norm", "layer_norm", source, dict(affine=film)],
        [["totals", "size"], "split_widths", "graph_state", [2, 1]],
    ]
    features = "charge_norm"
    if film:
        ops.append(["chemical", "concat", features, "element_embedding"])
        features = "chemical"
    ops.extend([
        ["context", "concat", features, "graph_state"],
        ["charge_up", "linear", "context", dict(width=score.out_features, init="torch")],
        ["charge_act", "silu", "charge_up"],
        ["charge_down", "linear", "charge_act", dict(width=2, init="torch")],
        ["fractions", "graph_softmax", "charge_down"],
        ["allocation", "mul", "fractions", "totals"],
        ["inject", "linear_no_bias", "allocation", dict(width=block.attention.inject.out_features, init="torch")],
    ])
    paths.update(charge_norm="attention.norm", charge_up="attention.score.0",
                 charge_act="attention.score.1", charge_down="attention.score.2", inject="attention.inject")
    if film:
        ops.extend([
            [["scale", "shift"], "split", "inject"],
            ["bounded", "tanh", "scale"],
            ["fractional", "scale", "bounded", 0.25],
            ["unit", "ones_like", "fractional"],
            ["multiplier", "add", "unit", "fractional"],
            ["modulated", "mul", source, "multiplier"],
            [output, "add", "modulated", "shift"],
            ["condition", "concat", "element_embedding", "allocation"],
        ])
    else:
        ops.append([output, "add", source, "inject"])
    return ops


def efm_shell(block, spec, i, body, paths, inputs):
    ops = body["ops"]
    if block.prune:
        del body["cutoff"]
        view = f"shell{i}"
        spec.setdefault("edge_views", {})[view] = dict(cutoff=block.cutoff)
        subgraph(ops, view)
        inputs.extend(view + "_" + part for part in ("rbf", "sender", "receiver"))
    if block.efm is not None:
        frame = block.efm
        view = None
        if frame.prune:
            view = "inner"
            spec.setdefault("edge_views", {})[view] = dict(cutoff=frame.radius)
        local = ("s", "v_current", "t_current")
        for line in ops:
            if line[0] in local:
                line[0] += "_local"
        pos = next(k for k, line in enumerate(ops) if line[0] == "v_mix")
        ops[pos:pos] = frame_mixing(frame, paths, view, block.prune)
        if block.first:
            for key in ("v_current", "t_current"):
                if key in paths:
                    paths[key + "_local"] = paths.pop(key)
        if view:
            inputs.extend(("frame_u", "frame_q", "frame_env", "inner_rbf", "inner_sender", "inner_receiver"))
        else:
            inputs.append("frame_window")
    pos = next(k for k, op in enumerate(ops) if op[0] == "norms")
    ops[pos][0] = "root_norms"
    ops.insert(pos + 1, ["norms", "asinh", "root_norms"])
    pos = next(k for k, op in enumerate(ops) if op[0] == "expert")
    ops[pos][0] = "raw_update"
    paths["raw_update"] = paths.pop("expert")
    paths["expert"] = "output_gate"
    ops.insert(pos + 1, ["expert", "channel_scale", "raw_update", 1.0])
    if block.attention is not None:
        spec["embedding_inputs"] = dict(graph_state=3)
        inputs.append("graph_state")
        ops.extend(electronic_attention(block, paths, "updated", "allocated"))
        body["returns"]["x"] = "allocated"
