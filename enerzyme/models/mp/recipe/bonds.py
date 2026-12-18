"""One state per undirected bond, with ordered pairs at a shared atom."""

from ...chgnet.geometry import BondGraphRequest, directed_bond_angle
from .ir import Port, _positive, _require


def add_ports(spec, ports):
    graph = spec["bond_graph"]
    _require(
        isinstance(graph, dict) and set(graph) == {"cutoff"}
        and _positive(graph["cutoff"]) and graph["cutoff"] <= spec["cutoff"],
        "bond_graph requires a positive cutoff within the main graph",
    )
    fields = {
        "bond_representative": Port("bond", "rows:edge", 1),
        "edge_bond": Port("edge", "rows:bond", 1),
        "angle_left": Port("bond_angle", "rows:bond", 1),
        "angle_right": Port("bond_angle", "rows:bond", 1),
        "angle_center": Port("bond_angle", "rows:node", 1),
        "angle_radians": Port("bond_angle", "0e", 1),
    }
    _require(not ports.keys() & fields.keys(), "duplicate bond_graph field")
    ports.update(fields)


def request(spec):
    return BondGraphRequest(spec["bond_graph"]["cutoff"])


def publish(ctx, graph, need_radians):
    # Reuse the native reverse-image matching and asymmetric cutoff. Only
    # integer indices cross the topology boundary. Angles still depend on R.
    bonds, pairs = graph.prepare(ctx)
    directed = bonds.directed_to_undirected
    left, right = pairs.idx_ij, pairs.idx_ik
    ctx.cache["recipe_input", "bond_representative"] = bonds.representative
    ctx.cache["recipe_input", "edge_bond"] = directed
    ctx.cache["recipe_input", "angle_left"] = directed[left]
    ctx.cache["recipe_input", "angle_right"] = directed[right]
    ctx.cache["recipe_input", "angle_center"] = ctx.receiver[left]
    if need_radians:
        ctx.cache["recipe_input", "angle_radians"] = directed_bond_angle(ctx.vec, left, right).unsqueeze(-1)
