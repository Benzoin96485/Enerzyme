"""Specialize the two-bank recipes to the native widths, schedules and projections."""

from copy import deepcopy

from .bind import _template
from .ir import _instructions


def _seed(body, stream, degree, paths):
    for _, op in _instructions(body["ops"], 2):
        if op[1] == "pair_radial_mlp":
            index = int(op[0][1:])
            paths[f"seed_{stream}.{op[0]}"] = f"{stream}.radial.{index}"
            op[-1] = [degree.radial[index].radial.out_features, degree.width]


def _paths(block):
    paths = dict(
        radial="attention.radial",
        value="attention.value",
        out="attention.out",
        pre="ffn_norm",
        scalar_map="ffn.scalar_mlp.0",
        up="ffn.so3_linear_1",
        grid="ffn.so3_grid",
        coeff="ffn.so3_grid",
        down="ffn.so3_linear_2",
    )
    paths["target" if block.role == "H2A" else "normalized"] = "norm"
    if block.attention.flash:
        paths["lift"] = "cross"
    else:
        paths.update(directional="attention.dot", direction_gate="attention.direction")
    for name in ("query", "key"):
        projection = f"attention.{name}"
        paths[name[0] + "0"] = projection
        paths[name[0] + "1"] = projection + ".final_linear.0"
        paths[name[0] + "n"] = projection + ".final_linear.1"
        paths[name] = projection + ".final_linear.3"
    paths.update({f"g{k}": f"ffn.grid_mlp.{3 * k}" for k in range(3)})
    return paths


def _interaction(body, block):
    attention = block.attention
    paths = _paths(block)
    for _, op in _instructions(body["ops"], 2):
        name, kind = op[:2]
        if kind in ("linear", "linear_no_bias", "so3_linear"):
            width = block.get_submodule(paths[name]).out_features
            op[-1] = {**op[-1], "width": width} if isinstance(op[-1], dict) else width
        elif kind == "degree_bilinear":
            op[-1] = block.get_submodule(paths[name]).out_features // 2
        elif kind == "head_dot":
            op[-1] = attention.heads
        elif kind == "pair_radial_mlp":
            op[-1] = [attention.radial.radial.out_features, (2 if attention.flash else 1) * attention.heads]
        elif kind == "scale":
            op[-1] = attention.scale
        elif kind == "s2_grid":
            op[-1]["resolution"] = list(block.ffn.grid_resolution_list)
    # The native graph already supplies the full tower for the directional gate.
    inputs = ("s", "source_x", "source_rows")
    if block.role != "H2A":
        inputs += ("partner", "query_rows")
    if not attention.flash:
        inputs += ("harmonics",)
    return paths, (inputs, (body["returns"]["s"],))


def make_template(core, cutoff):
    spec = _template(core.architecture)
    high, low = core.role_widths
    spec.update(
        channels=core.dim_embedding,
        sphere_channels=high,
        num_rbf=core.embed.high.radial[0].radial.in_features,
        cutoff=cutoff,
    )
    spec["roles"].update(low_width=low, source_union_ratio=core.embed.union_ratio)
    base = spec["blocks"]
    blocks, seed, bindings, ports = {}, {}, {}, {}
    for stream in ("high", "low"):
        key = f"seed_{stream}"
        blocks[key] = deepcopy(base[key])
        _seed(blocks[key], stream, getattr(core.embed, stream), seed)
    cycle = spec["schedule"][2:]
    for index, block in enumerate(core.blocks):
        n, step = divmod(index, len(cycle))
        key = cycle[step] if not n else f"{cycle[step]}_{n + 1}"
        body = deepcopy(base[cycle[step]])
        if body["route"] != block.role:
            raise ValueError("role schedule disagrees with the E2Former-V3 template")
        blocks[key] = body
        bindings[key], ports[key] = _interaction(body, block)
    spec.update(blocks=blocks, schedule=list(blocks))
    return spec, seed, bindings, ports
