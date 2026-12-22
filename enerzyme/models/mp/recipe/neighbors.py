"""Typed top-k neighborhoods for atom and fragment source banks.

Rows have a shared flattened [N*K, ...] layout within a domain. The mask
retains both dimensions, so no operator has to infer K from an edge count.
"""

from dataclasses import replace
import operator

import torch

from ..basis.angular import spherical_harmonics
from ..basis.radial import GaussianSmearing
from .ir import Port, _require, _positive

DOMAINS = ("neighbor", "fragment_neighbor")
PLAIN = {
    "neighbor_sender": 2,
    "neighbor_receiver": 2,
    "neighbor_softmax": 2,
    "mask_neighbors": 2,
    "sum_neighbors": 2,
    "neighbor_harmonics": 1,
}
LITERAL = {"distance_divide": 2, "gaussian_grid": 1}


def fragment_force_backends():
    # PyTorch 2.13 CPU Inductor can preserve E and F but change weight
    # gradients through the two attention towers. AOTAutograd with ATen
    # operators keeps the mixed derivatives in both precisions.
    return {("cpu", dtype): "aot_eager" for dtype in (torch.float32, torch.float64)}


def bounded(spec):
    return isinstance(spec.get("fragments"), dict) and "max_neighbors" in spec["fragments"]


def ports(spec, radial_width):
    fixed = {"node_position": Port("node", "1o", 1)}
    if "neighbors" in spec:
        options = spec["neighbors"]
        _require(
            isinstance(options, dict)
            and set(options) == {"max_neighbors"}
            and type(options["max_neighbors"]) is int
            and options["max_neighbors"] > 0,
            "neighbors needs a positive integer max_neighbors",
        )
        fixed["neighbor_rbf"] = Port("neighbor", "0e", radial_width)
    if bounded(spec):
        opts = spec["fragments"]
        _require(
            set(opts) == {"mode", "center", "min_nodes", "cutoff", "seed", "max_neighbors", "exclude_self"}
            and opts["mode"] in ("kmeans", "single_linkage", "precomputed")
            and opts["center"] == "geometric"
            and _positive(opts["cutoff"])
            and type(opts["seed"]) is int
            and 0 <= opts["seed"] < 2**32
            and all(type(opts[k]) is int and opts[k] > 0 for k in ("min_nodes", "max_neighbors"))
            and type(opts["exclude_self"]) is bool,
            "bounded fragments need geometric centers, kmeans, single_linkage or precomputed, "
            "positive limits and boolean exclude_self",
        )
        fixed["fragment_position"] = Port("fragment", "1o", 1)
    for domain in DOMAINS:
        if (domain == "neighbor" and "neighbors" in spec) or (domain == "fragment_neighbor" and bounded(spec)):
            fixed[domain + "_source"] = Port(domain, "index", 1)
            fixed[domain + "_mask"] = Port(domain, "mask", 1)
            fixed[domain + "_distance"] = Port(domain, "0e", 1)
            fixed[domain + "_vector"] = Port(domain, "1o", 1)
    return fixed


def infer(kind, args, opt, sphere):
    a = args[0]
    if kind in ("neighbor_sender", "neighbor_receiver"):
        index = args[1]
        source = "fragment" if kind == "neighbor_sender" and index.domain == "fragment_neighbor" else "node"
        _require(
            index.domain in DOMAINS
            and index.irrep == "index"
            and a.domain == source
            and a.irrep != "frame"
            and not a.edge_local,
            f"{kind} needs {source} features and neighbor source indices",
        )
        return [replace(a, domain=index.domain)], None
    if kind == "gaussian_grid":
        _require(
            a == Port(a.domain, "0e", 1)
            and isinstance(opt, dict)
            and set(opt) == {"cutoff", "width"}
            and _positive(opt["cutoff"])
            and type(opt["width"]) is int
            and opt["width"] >= 2,
            "gaussian_grid requires scalar distances, a positive cutoff and width >= 2",
        )
        return [replace(a, width=opt["width"])], dict(start=0.0, stop=opt["cutoff"], num_gaussians=opt["width"])
    if kind == "distance_divide":
        _require(
            a.irrep == "0e" and args[1] == Port(a.domain, "0e", 1) and _positive(opt),
            "distance_divide requires matching scalar features, distance and a positive epsilon",
        )
        return [a], opt
    if kind == "mask_neighbors" and a.domain == "slot":
        _require(a.irrep == "0e" and args[1] == Port("slot", "mask", 1),
                 "mask_neighbors requires a mask for the same neighborhood")
        return [a], "slot"
    _require(
        a.domain in DOMAINS and a.irrep not in ("index", "mask"), f"{kind} requires padded neighborhood features"
    )
    if kind == "neighbor_harmonics":
        _require(
            sphere is not None and a == Port(a.domain, "1o", 1),
            "neighbor_harmonics requires sphere and bond vectors",
        )
        # Preserve the existing program signature for norm-normalized harmonics.
        literal = sphere.lmax if opt in (None, "norm") else (sphere.lmax, opt)
        return [Port(a.domain, "sphere", 1, sphere.global_size)], literal
    _require(args[1] == Port(a.domain, "mask", 1), f"{kind} requires a mask for the same neighborhood")
    if kind == "neighbor_softmax":
        _require(a.irrep == "0e", "neighbor_softmax requires scalar logits")
    return [replace(a, domain="node") if kind == "sum_neighbors" else a], None


def _repeat(x, index):
    return x.repeat_interleave(index.numel() // max(x.shape[0], 1), dim=0)


def _normalize(logits, present):
    scores = logits.reshape(*present.shape, logits.shape[1])
    absent = ~present.unsqueeze(-1)
    scores = scores.masked_fill(absent, max(-1e6, torch.finfo(scores.dtype).min))
    return scores.softmax(dim=1).masked_fill(absent, 0).flatten(0, 1)


def _mask(values, present):
    scale = present.reshape(-1, *([1] * (values.ndim - 1)))
    return torch.where(scale, values, 0)


def _sum(values, present):
    return _mask(values, present).reshape(*present.shape, *values.shape[1:]).sum(dim=1)


def _harmonics(vectors, options):
    lmax, normalization = options if isinstance(options, tuple) else (options, "norm")
    return spherical_harmonics(vectors.squeeze(-1), lmax=lmax, layout="e3nn", normalization=normalization).unsqueeze(-1)


def _divide(x, distance, eps):
    return x / (distance + eps)


def degree_gate(features, gates, lmax):
    return torch.cat(
        [
            features[:, degree**2 : (degree + 1) ** 2] * profile.unsqueeze(1)
            for degree, profile in enumerate(gates.chunk(lmax + 1, -1))
        ],
        dim=1,
    )


def _degree_sum(harmonics, gates, present, lmax):
    # Contract one contiguous degree at a time, avoiding the
    # [atoms, neighbors, (lmax+1)^2, channels] expanded messages.
    values = harmonics.squeeze(-1).unflatten(0, present.shape)
    profiles = _mask(gates, present).unflatten(0, present.shape).chunk(lmax + 1, -1)
    return torch.cat(
        [
            torch.einsum("nkm,nkc->nmc", values[:, :, degree**2 : (degree + 1) ** 2], profile)
            for degree, profile in enumerate(profiles)
        ],
        dim=1,
    )


def _qk(query, key, index, gate, heads):
    from ..equivariant.kernels import sparse_qk

    rows = (query.shape[0], index.numel() // max(query.shape[0], 1))
    layout = (heads, query.shape[1] // heads)
    scores = sparse_qk(
        query.unflatten(-1, layout), key.unflatten(-1, layout), index.unflatten(0, rows), gate.unflatten(0, rows)
    )
    return scores.flatten(0, 1)


def emit(graph, module, op, inputs):
    kind = op.kind
    if kind == "gaussian_grid":
        return module(lambda: GaussianSmearing(**op.literal), *inputs)
    if kind == "mask_neighbors" and op.literal == "slot":
        # The slot mask already has shape [N, K, 1]. Preserve the native
        # multiplication without flattening its two neighborhood axes.
        return graph.call_function(operator.mul, (inputs[1], inputs[0]))
    literal_ops = {
        "neighbor_harmonics": _harmonics,
        "distance_divide": _divide,
        "neighbor_degree_sum": _degree_sum,
        "neighbor_qk": _qk,
    }
    if kind in literal_ops:
        return graph.call_function(literal_ops[kind], (*inputs, op.literal))
    if kind == "neighbor_sender":
        return graph.call_method("index_select", (inputs[0], 0, inputs[1]))
    return graph.call_function(
        {
            "neighbor_receiver": _repeat,
            "neighbor_softmax": _normalize,
            "mask_neighbors": _mask,
            "sum_neighbors": _sum,
        }[kind],
        inputs,
    )


def _batch(pos, batch):
    return batch if batch is not None else pos.new_zeros(pos.shape[0], dtype=torch.long)


def topology(options, positions, batch, labels):
    from ..nonlocal_.fragment_neighbors import FragmentTopology, resolve_fragments, select_fragment_neighbors
    from ..nonlocal_.neighbors import center_positions_by_batch

    batch = _batch(positions, batch)
    pos = center_positions_by_batch(positions.detach(), batch)
    ids, centers, groups, _ = resolve_fragments(
        pos,
        batch,
        fragment_mode=options["mode"],
        cluster_ids=labels,
        min_nodes_per_group=options["min_nodes"],
        random_state=options["seed"],
    )
    selected = select_fragment_neighbors(
        pos, centers, ids, batch, groups, options["cutoff"], options["max_neighbors"], options["exclude_self"]
    )
    return FragmentTopology(ids, torch.bincount(ids, minlength=len(centers)), selected)


def _publish(ctx, domain, graph):
    for field, value in (
        ("mask", graph["present"]),
        ("source", graph["f_sparse_idx_node"].flatten()),
        ("vector", graph["edge_vec"].reshape(-1, 3, 1)),
        ("distance", graph["edge_dis"].reshape(-1, 1)),
    ):
        ctx.cache["recipe_input", domain + "_" + field] = value


def prepare(ctx, limit, fragments):
    from ..nonlocal_.neighbors import TopKRequest, build_topk_neighborhood, center_positions_by_batch

    coords = ctx.inputs["Ra"].to(ctx.rbf.dtype)
    batch = _batch(coords, ctx.batch)
    if limit:
        graph = build_topk_neighborhood(coords, ctx.receiver, ctx.sender, ctx.vec, ctx.rbf, limit, batch,
                                        prepared=ctx.cache.get(TopKRequest(limit).force_cache_key))
        _publish(ctx, "neighbor", graph)
        ctx.cache["recipe_input", "neighbor_rbf"] = graph["attn_weight"].flatten(0, 1)
        pos = graph["f_node_pos_wigner"]
    else:
        pos = center_positions_by_batch(coords, batch)
    ctx.cache["recipe_input", "node_position"] = pos.unsqueeze(-1)
    if fragments is not None:
        chosen = ctx.cache.get("lsr_fragments")
        if chosen is None:
            chosen = topology(fragments, coords, batch, ctx.inputs.get("cluster_ids"))
        centers, graph = chosen.geometry(pos)
        _publish(ctx, "fragment_neighbor", graph)
        ctx.cache["recipe_input", "fragment_position"] = centers.unsqueeze(-1)
        ctx.cache["recipe_input", "_membership"] = chosen.ids
