"""Type and range checks for mobile sites on an atom graph."""

import operator

from ..ops.sites import site_neighbors, site_step, site_vectors
from .ir import Port, _positive, _require


PLAIN = {"site_vectors": 2}
LITERAL = {"site_step": 2, "site_neighbors": 3}


def check_memory(value):
    _require(
        type(value) in (int, float) and 0 <= value <= 1,
        "site_step requires memory in [0, 1]",
    )
    return value


def infer(kind, args, opt):
    a = args[0]
    _require(a.domain == "node" and a.irrep == "1o", f"{kind} needs polar node offsets")
    if kind == "site_step":
        _require(
            args[1] == a
            and isinstance(opt, dict)
            and set(opt) == {"radius", "memory"}
            and _positive(opt["radius"]),
            "site_step requires matching offset and update channels, a positive radius and memory",
        )
        return [a], dict(radius=opt["radius"], memory=check_memory(opt["memory"]))
    _require(args[-1] == Port("edge", "1o", 1), f"{kind} needs the parent bond vector")
    if kind == "site_vectors":
        return [Port("edge", "1o", a.width), Port("edge", "0e", a.width)], None
    b = args[1]
    _require(
        b.domain == "node" and b.irrep == "1o" and _positive(opt),
        "site_neighbors requires two site banks and a positive cutoff",
    )
    size = a.width * b.width
    return [
        Port("edge", "1o", size),
        Port("edge", "0e", size),
        Port("edge", "0e", size),
    ], opt


def check_bounds(spec, state, ops, fixed, returns, cutoff):
    """Prove coverage by induction on the schedule, including shared blocks.

    Auxiliary vector states start at zero. Every block must return a bounded
    value for each declared state. Only a saturating update proves a new bound.
    """
    declared = spec.get("site_bounds", {})
    _require(isinstance(declared, dict), "site_bounds must map offset states to radii")
    for key, radius in declared.items():
        _require(
            key in spec.get("state", {})
            and state[key].domain == "node"
            and state[key].irrep == "1o"
            and _positive(radius),
            f"site_bounds needs a polar auxiliary node state and positive radius for {key}",
        )
    bounds = dict(declared)
    for op in ops:
        if op.kind == "site_step":
            bounds[op.name] = op.literal["radius"]
        if op.kind in ("site_vectors", "site_neighbors"):
            _require(
                op.inputs[-1] == "bond_vector"
                and "bond_vector" in fixed
                and spec["edge_convention"] == "receiver_i",
                f"{op.kind} requires the original receiver_i bond_vector",
            )
        if op.kind == "site_neighbors":
            a, b, _ = op.inputs
            _require(
                a in bounds and b in bounds,
                "site_neighbors requires proven bounds on both offsets",
            )
            required = op.literal + bounds[a] + bounds[b]
            _require(
                required <= cutoff,
                f"site_neighbors needs parent cutoff >= {required:g}, got {cutoff:g}",
            )
    for name, value in zip(state, returns):
        if name in declared:
            _require(
                value in bounds and bounds[value] <= declared[name],
                f"return {name} exceeds its declared site bound",
            )


def emit(graph, op, inputs, i, j):
    call = graph.call_function
    if op.kind == "site_step":
        return call(site_step, (*inputs, op.literal["radius"], op.literal["memory"]))
    if op.kind == "site_vectors":
        value = call(site_vectors, (*inputs, i))
    else:
        value = call(site_neighbors, (*inputs, i, j, op.literal))
    return tuple(call(operator.getitem, (value, k)) for k in range(len(op.outputs)))
