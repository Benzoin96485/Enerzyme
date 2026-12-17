"""Typed bipartite programs over two persistent, compact atom banks.

A block's node axis is the query bank. Its sender indices address a separate
source bank. Only the query rows of the persistent spherical state are written.
"""

from dataclasses import replace

import torch

from ..block import BlockState
from ..core import FieldEmbed
from ..ops import scatter_sum
from .ir import Port, _positive, _require, _width

PLAIN = {"bank_join": 2, "degree_dot": 2}
LITERAL = {"pair_radial_mlp": 3, "normalize_receiver": 1}


def infer(kind, args, opt, channels, sphere):
    a = args[0]
    if kind == "bank_join":
        _require(
            a.domain == "node"
            and args[1].domain in ("high", "low")
            and a == replace(args[1], domain="node")
            and a.irrep == "sphere",
            "bank_join needs a target sphere and matching projected partner",
        )
        return [replace(a, domain="joint")], args[1].domain == "high"
    if kind == "pair_radial_mlp":
        target, source = args[1:]
        _require(
            a == Port("edge", "0e", a.width)
            and target == Port("node", "0e", target.width)
            and source.domain in ("node", "source")
            and replace(source, domain="node") == target
            and isinstance(opt, list)
            and len(opt) == 2,
            "pair_radial_mlp needs scalar edges, matching target/source scalars and [hidden, out]",
        )
        hidden, out = (_width(v, channels) for v in opt)
        return [replace(a, width=out)], (a.width, target.width, hidden, out)
    if kind == "normalize_receiver":
        _require(
            a == Port("edge", "0e", a.width) and _positive(opt),
            "normalize_receiver needs scalar edges and a positive denominator floor",
        )
        return [a], opt
    if kind == "degree_dot":
        _require(
            sphere is not None and a.irrep == "sphere" and replace(args[1], width=a.width) == a
            and (a.width == args[1].width or 1 in (a.width, args[1].width)),
            "degree_dot needs two matching global spheres or a single harmonic channel",
        )
        return [Port(a.domain, "0e", max(a.width, args[1].width) * (sphere.lmax + 1))], tuple(
            2 * degree + 1 for degree in range(sphere.lmax + 1)
        )
    raise AssertionError(kind)


def _normalize_receiver(values, receiver, n, eps):
    total = scatter_sum(values, receiver, n).clamp_min(eps)
    return values / total.index_select(0, receiver)


def _degree_dot(left, right, sizes):
    return torch.cat([part.sum(1) for part in (left * right).split(sizes, dim=1)], dim=-1)


def emit(graph, module, op, inputs, i, j, n):
    if op.kind == "bank_join":
        return graph.call_function(torch.cat, (inputs[::-1] if op.literal else inputs, 0))
    if op.kind == "pair_radial_mlp":
        from ..nn.radial_mlp import PairRadialMLP

        return module(lambda: PairRadialMLP(*op.literal), *inputs, i, j)
    if op.kind == "normalize_receiver":
        return graph.call_function(_normalize_receiver, (*inputs, i, n, op.literal))
    if op.kind == "degree_dot":
        return graph.call_function(_degree_dot, (*inputs, op.literal))
    raise AssertionError(op.kind)


def bank_force_options():
    # Inductor can reuse a still-live activation across a concatenation of the
    # projected and original banks. This affects even retained energy gradients.
    return {f"_{device}_force_{stage}_option": {"force_pointwise_cat": True}
            for device in ("cpu", "cuda") for stage in ("training", "inference")}


def widths(spec):
    return spec.get("sphere_channels", spec["channels"]), _width(spec["roles"]["low_width"], spec["channels"])


def program(body, state, spec, sphere, fixed):
    from .ir import _program

    options = spec["roles"]
    _require(
        sphere is not None
        and not spec["vectors"]
        and set(state) == {"x", "s"}
        and spec.get("output_mode", "feature") == "feature"
        and not set(spec).intersection(
            {
                "output_state",
                "readout",
                "output_features",
                "embedding_inputs",
                "isolated_references",
                "neighbors",
                "fragments",
                "triplets",
                "multipoles",
                "edge_views",
                "local_frame",
                "radial_inputs",
                "element_types",
            }
        )
        and spec.get("window_input") == "cutoff_values_sr",
        "roles need scalar x, sphere s, cutoff_values_sr and a role feature head",
    )
    _require(
        isinstance(options, dict)
        and set(options) - {"source_union_ratio"} == {"low_width", "water"}
        and type(options["water"]) is bool
        and type(options.get("source_union_ratio", 0)) in (float, int)
        and 0 <= options.get("source_union_ratio", 0) <= 1,
        "roles need low_width, boolean water and optional source_union_ratio in [0, 1]",
    )
    high, low = widths(spec)
    _require(low <= high, "low_width cannot exceed the high bank width")
    _require(
        isinstance(body, dict) and set(body) == {"route", "ops", "returns"},
        "roles need route, ops and returns per block",
    )
    route = body["route"]
    _require(route in ("A2H", "A2L", "H2A"), "route must be A2H, A2L or H2A")
    _require(route != "H2A" or high == low, "H2A requires equal bank widths")
    s = replace(state["s"], width=low if route == "A2L" else high)
    index = "rows:node" if route == "H2A" else "rows:joint"
    fixed = {
        **fixed,
        "source_x": replace(state["x"], domain="source"),
        "source_rows": Port("source", index, 1),
    }
    if route != "H2A":
        fixed["query_rows"] = Port("node", index, 1)
        fixed["partner"] = replace(
            s, domain="low" if route == "A2H" else "high", width=low if route == "A2H" else high
        )
    p = _program({k: body[k] for k in ("ops", "returns")}, {**state, "s": s}, spec, sphere, fixed)
    _require(p.returns[0] == "x", "the original atom embedding x is read-only in routed programs")
    _require(
        set(p.fixed_inputs)
        <= {
            "source_x",
            "query_rows",
            "source_rows",
            "partner",
            "bond_direction",
            "bond_length",
            "bond_vector",
        },
        "unsupported role-graph geometry",
    )
    for op in p.ops:
        _require(
            op.kind
            not in (
                "sum_sender",
                "transport_sum",
                "performer",
                "euclidean_attention",
                "species",
                "species_select",
                "species_mlp",
                "frame_pair",
            ),
            f"{op.kind} requires a common node axis",
        )
        if op.kind in ("sender", "pair_radial_mlp"):
            _require(p.ports[op.inputs[-1]].domain == "source", f"{op.kind} needs the source bank")
    return p


class BankEmbedding(FieldEmbed):
    """Prepare compact zeros. The learned seed is an ordinary recipe block."""

    edge_only = False
    isolated_references = False

    def __init__(self, spec, fixed):
        from .geometry import Geometry

        super().__init__(width=spec["channels"], add_fields=spec.get("add_embeddings", ()))
        self.geometry = Geometry(spec, fixed)
        self.widths = widths(spec)
        self.coefficients = (spec["sphere"]["lmax"] + 1) ** 2

    def forward(self, inputs, ctx):
        nodes = super().forward(inputs, ctx).scalar
        self.geometry(ctx)
        high, low, restore, graphs = ctx.cache["atom_banks"]
        banks = tuple(
            nodes.new_zeros((ids.size(0), self.coefficients, width))
            for ids, width in zip((high, low), self.widths)
        )
        return BlockState(nodes, banks, graphs, {"restore": restore})


def routed(block, run, state, ctx):
    """Bind the query and source axes without expanding the low-width bank."""
    route = block.route
    graph = state.edge[route]
    if not graph.query_atoms.numel():
        return state
    high, low = state.equi
    target = torch.cat((high, low)) if route == "H2A" else (high if route == "A2H" else low)
    key = ("bank", route)
    view = replace(
        ctx.subset(graph.edges, key), receiver=graph.i, sender=graph.j, num_nodes=graph.query_atoms.numel()
    )
    if "query_x" not in view.cache:
        view.cache["query_x"] = state.scalar.index_select(0, graph.query_atoms)
        view.cache["recipe_input", "source_x"] = state.scalar.index_select(0, graph.source_atoms)
        for name, ids in (("query_rows", graph.query_atoms), ("source_rows", graph.source_atoms)):
            view.cache["recipe_input", name] = state.aux["restore"].index_select(0, ids)
    view.cache["recipe_input", "partner"] = low if route == "A2H" else high
    for field in block.fixed_inputs:
        if field in ("bond_direction", "bond_length", "bond_vector"):
            key = ("recipe_input", field)
            if key not in view.cache:
                view.cache[key] = ctx.cache[key].index_select(0, graph.edges)
    if block.harmonics:
        key = ("sh", block.harmonics, "component", block.normalize_harmonics, "e3nn", block.harmonics_sign)
        if key not in view.cache:
            view.cache[key] = ctx.spherical_harmonics(
                block.harmonics, normalize=block.normalize_harmonics, edge_sign=block.harmonics_sign
            ).index_select(0, graph.edges)
    if not torch.compiler.is_compiling():
        execution = ctx.cache.get(("recipe_execution", block))
        if execution is not None:
            view.cache["recipe_execution", block] = execution
    local = BlockState(scalar=view.cache["query_x"], aux={"s": target})
    result = run(local, view).aux["s"]
    if route == "H2A":
        banks = result.split((high.size(0), low.size(0)))
    else:
        banks = (result, low) if route == "A2H" else (high, result)
    return state._replace(equi=banks)
