"""Sparse sphere interpolation, circular convolution and expert mixing."""

import torch

from .ir import Port, _require, _width


PLAIN = {"expert_sum": 2}
LITERAL = {"spin_convolution": 2, "species_gates": 1}
REWRITES = {"factor_species_gates", "spin_fft"}


def _count(n):
    return type(n) is int and n > 0


def frame(spec):
    from ...spinconv.geometry import validate_smoothing

    grid = spec["spin_grid"]
    sizes = {"latitude", "longitude", "max_neighbors"}
    _require(isinstance(grid, dict) and set(grid) - {"angular_smoothing"} == sizes
             and all(_count(grid[k]) for k in sizes) and min(grid["latitude"], grid["longitude"]) >= 2,
             "spin_grid needs latitude and longitude >= 2 and positive max_neighbors")
    validate_smoothing(grid.get("angular_smoothing", 0.))
    # This view becomes the primary edge domain. Independently indexed
    # embedding fields and secondary graph tables need an explicit join.
    _require(spec.get("edge_set", "sr") == "sr" and not any(
        key in spec for key in ("biknn", "roles", "fragments", "neighbors", "embedding_inputs",
                                "radial_inputs", "edge_views", "bond_graph", "triplets", "local_frame",
                                "sphere", "sphc", "multipoles")
    ) and spec.get("window_input") != "edge_envelope_weight", "spin_grid requires one short-range graph")
    return Port("operator", "spin", grid["latitude"], grid["longitude"])


def request(spec, steps):
    from ...spinconv.geometry import SpinProjectionRequest

    grid = spec["spin_grid"]
    return SpinProjectionRequest(grid["max_neighbors"], spec["cutoff"], grid["latitude"],
                                 grid["longitude"], steps, grid.get("angular_smoothing", 0.))


def infer(kind, args, opt, channels):
    p = args[0]
    if kind == "species_gates":
        _require(p == Port("node", "0e", p.width) and isinstance(opt, dict)
                 and set(opt) == {"domain", "hidden", "experts"} and opt["domain"] in ("node", "edge")
                 and _count(opt["experts"]), "species_gates needs node scalars, domain, hidden and experts")
        return [Port(opt["domain"], "0e", opt["experts"])], dict(opt, hidden=_width(opt["hidden"], channels))
    if kind == "expert_sum":
        weights = args[1]
        _require(p.domain in ("edge", "node") and p.irrep == "0e"
                 and weights == Port(p.domain, "0e", weights.width) and p.width % weights.width == 0,
                 "expert_sum needs aligned scalars with a whole number of channels per expert")
        return [Port(p.domain, "0e", p.width // weights.width)], None
    grid = args[1]
    _require(p == Port("edge", "0e", p.width) and grid.domain == "operator" and grid.irrep == "spin"
             and isinstance(opt, dict) and set(opt) == {"width", "group_channels"}
             and _count(opt["group_channels"]) and p.width % opt["group_channels"] == 0,
             "spin_convolution needs edge scalars, spin_frame, width and group_channels dividing input width")
    width = _width(opt["width"], channels)
    _require(width % (p.width // opt["group_channels"]) == 0, "spin_convolution groups must divide output width")
    return [Port("edge", "0e", width)], dict(opt, width=width)


def _node_indices(x):
    return torch.arange(x.shape[0], device=x.device)


def emit(graph, module, op, inputs, args, i, j):
    from ..nn.pair import SpeciesMixture, expert_sum, factor_species_gates

    opt = op.literal
    if op.kind in ("species_gates", "factor_species_gates"):
        def gates():
            return SpeciesMixture(args[0].width, opt["hidden"], opt["experts"])

        if op.kind == "factor_species_gates":
            return graph.call_function(factor_species_gates, (module(gates, attribute=True), *inputs, j, i))
        if opt["domain"] == "node":
            i = j = graph.call_function(_node_indices, inputs)
        return module(gates, *inputs, j, i)
    if op.kind == "expert_sum":
        return graph.call_function(expert_sum, inputs)
    from ...spinconv.interaction import ProjectedSpinConvolution, spin_fft

    def convolution():
        return ProjectedSpinConvolution(
            args[0].width, opt["width"], args[1].width, args[1].coefficients, opt["group_channels"]
        )

    if op.kind == "spin_fft":
        return graph.call_function(spin_fft, (module(convolution, attribute=True), *inputs))
    return module(convolution, *inputs)
