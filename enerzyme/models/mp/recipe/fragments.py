"""Typed pooling and bipartite messages from fragments to atoms."""

from dataclasses import replace

from ..nn.guards import statically_known_true

from ..basis.radial import ExpNormalBasis
from ..ops import scatter_mean, scatter_sum
from .ir import Port, _positive, _require


# The index tensors are supplied by the graph, never by user instructions.
INDEX = {
    "fragment_mean": "_membership",
    "fragment_receiver": "_atoms",
    "fragment_sender": "_fragments",
    "sum_fragment_edges": "_atoms",
    "fragment_residual": "_atoms",
}
_ROUTES = {
    "fragment_mean": ("node", "fragment"),
    "fragment_receiver": ("node", "fragment_edge"),
    "fragment_sender": ("fragment", "fragment_edge"),
    "sum_fragment_edges": ("fragment_edge", "node"),
}


def ports(options):
    _require(
        isinstance(options, dict)
        and set(options) == {"mode", "center", "cutoff", "min_nodes", "seed"}
        and options["mode"] in ("kmeans", "spectral", "single_linkage", "precomputed")
        and options["center"] in ("geometric", "atomic_number")
        and _positive(options["cutoff"])
        and type(options["min_nodes"]) is int
        and options["min_nodes"] > 0
        and type(options["seed"]) is int
        and 0 <= options["seed"] < 2**32,
        "fragments needs mode, center, positive cutoff, min_nodes and a nonnegative 32-bit seed",
    )
    return {
        "fragment_distance": Port("fragment_edge", "0e", 1),
        "fragment_direction": Port("fragment_edge", "1o", 1),
    }


def infer(kind, args, opt):
    a = args[0]
    if kind == "exp_normal":
        _require(
            a == Port(a.domain, "0e", 1)
            and a.domain in ("edge", "fragment_edge")
            and isinstance(opt, dict)
            and set(opt) == {"width", "cutoff", "trainable"}
            and type(opt["width"]) is int
            and opt["width"] >= 2
            and _positive(opt["cutoff"])
            and type(opt["trainable"]) is bool,
            "exp_normal needs one scalar distance per edge, width >= 2, positive cutoff and boolean trainable",
        )
        return [replace(a, width=opt["width"])], dict(
            num_rbf=opt["width"], cutoff_sr=opt["cutoff"], trainable=opt["trainable"]
        )
    if kind == "fragment_residual":
        _require(a.domain == "node" and a == args[1], "fragment_residual needs matching node features")
        return [a], None
    source, dest = _ROUTES[kind]
    _require(a.domain == source, f"{kind} needs {source} features")
    return [replace(a, domain=dest)], None


class ExpNormal(ExpNormalBasis):
    def forward(self, distance):
        return self.get_rbf(distance.squeeze(-1))


def _residual(base, update, atoms):
    # Prepared topologies specialize the empty case. Keep gradients absent
    # even after the scatter, without guarding on a data-dependent edge count
    # when the topology itself is traced.
    if statically_known_true(atoms.numel() == 0):
        return base
    return base + update


def emit(graph, kind, inputs, index, n, centers=None, count=None):
    if kind == "fragment_mean":
        if centers is not None:
            count = graph.call_method("size", (centers, 0))
        return graph.call_function(scatter_mean, (*inputs, index, count))
    if kind == "sum_fragment_edges":
        return graph.call_function(scatter_sum, (*inputs, index, n))
    if kind == "fragment_residual":
        return graph.call_function(_residual, (*inputs, index))
    return graph.call_method("index_select", (*inputs, 0, index))


def _args(options, Ra, Za, batch, labels):
    from ..nonlocal_.fragment_graph import batch_index

    numbers = None if Za is None else Za.reshape(-1)
    batch = batch_index(batch, Ra.shape[0], Ra.device)
    return (
        Ra,
        batch,
        options["mode"],
        options["center"],
        numbers,
        labels,
        options["min_nodes"],
        options["seed"],
        options["cutoff"],
    )


def topology(options, Ra, Za, batch, labels):
    from ..nonlocal_.fragment_graph import select_fragment_topology

    return select_fragment_topology(*_args(options, Ra, Za, batch, labels))


def prepare(ctx, options):
    from ..nonlocal_.fragment_graph import fragment_geometry

    positions = ctx.inputs["Ra"].to(ctx.rbf.dtype)
    args = _args(options, positions, ctx.inputs.get("Za"), ctx.batch, ctx.inputs.get("cluster_ids"))
    if ctx.num_nodes:
        ids, atoms, groups, distance, direction = fragment_geometry(
            *args, ctx.cache.get("lsrm_fragment_indices"), ctx.cache.get("lsrm_fragment_count"),
        )
    else:
        ids = atoms = groups = ctx.receiver.new_empty(0)
        distance = positions.new_empty(0)
        direction = positions.new_empty((0, 3))
    for key, value in (
        ("_membership", ids),
        ("_atoms", atoms),
        ("_fragments", groups),
        ("fragment_distance", distance[:, None]),
        ("fragment_direction", direction[:, :, None]),
    ):
        ctx.cache["recipe_input", key] = value
