"""Typed, bidirectionally ordered neighbor slots for local and global attention."""

from dataclasses import replace
import operator

import torch

from .ir import Port, _instructions, _positive, _require, _width


LITERAL = {"slot_invariants": 2}
PLAIN = {"slot_gather": 2, "slot_reverse": 2, "slot_attention": 2, "sinc_attention": 2,
         "slot_split": 1, "slot_join": 2, "slot_mean": 2}
GRAPH_OPS = {"slot_gather", "slot_reverse", "slot_attention", "sinc_attention", "slot_invariants"}

# The preset and the independent graph use the same geometry provider.
_FLAGS = {"pbc", "knn_soft", "knn_use_low_mem", "use_envelope", "use_freq_mask", "use_sincx_mask",
          "preprocess_on_cpu", "single_system_no_padding"}
_SCALES = {"knn_sigmoid_scale", "knn_lse_scale"}
_GEOMETRY = _FLAGS | _SCALES | {"distance_function", "knn_pad_size"}


def options_from_geometry(params):
    from ...allscaip.graph_preprocess import AllScAIPGraphHParams, _default_freequency_list

    options = dict(max_neighbors=params.knn_k, heads=params.atten_num_heads, frequencies=params.attn_num_freq,
                   edge_lmax=params.edge_direction_expansion_size - 1,
                   node_lmax=params.node_direction_expansion_size - 1)
    for key in sorted(_GEOMETRY):
        if getattr(params, key) != getattr(AllScAIPGraphHParams, key):
            options[key] = getattr(params, key)
    width = params.hidden_size // params.atten_num_heads
    if (params.use_freq_mask and params.freequency_list is not None
            and params.freequency_list != _default_freequency_list(width, options["edge_lmax"])):
        options["frequency_repeats"] = list(params.freequency_list)
    if params.use_padding:
        options.update(max_atoms=params.max_atoms, max_batch_size=params.max_batch_size)
    return options


def ports(spec):
    options = spec["biknn"]
    counts = {"max_neighbors", "heads", "frequencies"}
    degrees = {"edge_lmax", "node_lmax"}
    _require(
        isinstance(options, dict)
        and counts | degrees <= set(options) <= counts | degrees | _GEOMETRY | {
            "frequency_repeats", "attention_dropout", "radial_width", "max_atoms", "max_batch_size",
        }
        and all(type(options[key]) is int and options[key] > 0 for key in counts)
        and all(type(options[key]) is int and 0 <= options[key] <= 5 for key in degrees)
        and all(type(options[k]) is bool for k in _FLAGS & options.keys())
        and all(_positive(options[k]) for k in _SCALES & options.keys())
        and type(options.get("knn_pad_size", 1)) is int and options.get("knn_pad_size", 1) > 0
        and options.get("distance_function", "gaussian") in ("gaussian", "sigmoid", "linear_sigmoid", "silu")
        and type(options.get("attention_dropout", 0.0)) in (int, float) and 0 <= options.get("attention_dropout", 0) < 1,
        "biknn requires max_neighbors, heads, frequencies, edge_lmax and node_lmax",
    )
    _require(spec["channels"] % options["heads"] == 0, "biknn heads must divide channels")
    limits = ("max_atoms", "max_batch_size")
    if any(key in options for key in limits):
        _require(all(type(options.get(k)) is int and options[k] > 0 for k in limits)
                 and not options.get("single_system_no_padding"),
                 "biknn padding needs max_atoms and max_batch_size for a batched graph")
        state = spec.get("state", {})
        _require(not spec.get("vectors") and not spec.get("output_features") and not spec.get("readout")
                 and isinstance(state, dict)
                 and all(isinstance(p, dict) and p.get("domain") == "slot" for p in state.values()),
                 "biknn padding supports slot state with a scalar feature head")
    if "frequency_repeats" in options:
        repeats = options["frequency_repeats"]
        _require(options.get("use_freq_mask", True) and isinstance(repeats, list) and 1 <= len(repeats) <= 6
                 and all(type(r) is int and r >= 0 for r in repeats)
                 and sum(repeats) * options["heads"] == spec["channels"],
                 "frequency_repeats must partition each attention head across degrees 0..5")
    width = options.get("radial_width", spec["num_rbf"])
    _require(type(width) is int and width >= (1 if options.get("distance_function") == "silu" else 2),
             "biknn smearing needs a positive width and at least two functions for a fixed grid")
    others = {"roles", "neighbors", "fragments", "triplets", "bond_graph", "edge_views", "spin_grid"}
    _require(others.isdisjoint(spec), "biknn requires a single discrete topology")
    lmax = options["edge_lmax"]
    return {
        "slot_graph": Port("operator", f"biknn:{lmax}", options["heads"], options["frequencies"]),
        "slot_rbf": Port("slot", "0e", width),
        "slot_harmonics": Port("slot", "0e", (lmax + 1) ** 2),
        "slot_valid": Port("slot", "mask", 1),
        "node_direction": Port("node", "0e", options["node_lmax"] + 1),
    }


def graph_params(spec):
    from ...allscaip.graph_preprocess import AllScAIPGraphHParams

    options = spec["biknn"]
    # Preprocessing and source checks must agree on which optional
    # paths exist. A local-only recipe omits the all-pairs radial bias.
    kinds = {line[1] for block in spec["blocks"].values()
             for _, line in _instructions(block["ops"], spec["schema"])}
    params = AllScAIPGraphHParams(
        hidden_size=spec["channels"], max_radius=spec["cutoff"], knn_k=options["max_neighbors"],
        atten_num_heads=options["heads"], attn_num_freq=options["frequencies"],
        edge_distance_expansion_size=options.get("radial_width", spec["num_rbf"]),
        edge_direction_expansion_size=options["edge_lmax"] + 1,
        node_direction_expansion_size=options["node_lmax"] + 1, freequency_list=options.get("frequency_repeats"),
        use_padding="max_atoms" in options, max_atoms=options.get("max_atoms"), max_batch_size=options.get("max_batch_size"),
        **{key: options[key] for key in _GEOMETRY & options.keys()},
    )
    params.use_node_path = "sinc_attention" in kinds
    params.use_freq_mask &= "slot_attention" in kinds
    return params


def prepare(ctx, graph):
    ctx.cache["recipe_input", "slot_graph"] = graph
    ctx.cache["recipe_input", "slot_rbf"] = graph.edge_distance_expansion
    ctx.cache["recipe_input", "slot_harmonics"] = graph.edge_direction_expansion
    ctx.cache["recipe_input", "slot_valid"] = (graph.neighbor_index[0] >= 0).unsqueeze(-1)
    ctx.cache["recipe_input", "node_direction"] = graph.node_direction_expansion


def infer(kind, args, opt, channels):
    source = args[0]
    _require(source.irrep == "0e", f"{kind} requires scalar channels")
    if kind == "slot_split":
        _require(source.domain == "slot", "slot_split needs source-ordered slots")
        return [replace(source, domain="node"), replace(source, domain="slot_tail")], None
    if kind == "slot_join":
        _require(source.domain == "node" and args[1] == replace(source, domain="slot_tail"),
                 "slot_join needs matching nodes and neighbor channels")
        return [replace(source, domain="slot")], None
    if kind == "slot_mean":
        _require(source.domain == "slot" and args[1] == Port("slot", "mask", 1),
                 "slot_mean needs source-ordered slots and a matching validity mask")
        return [replace(source, domain="node")], None
    graph = args[1]
    _require(graph.domain == "operator" and graph.irrep.startswith("biknn:"), f"{kind} requires slot_graph")
    if kind == "slot_gather":
        _require(source.domain == "node", "slot_gather needs nodes")
        return [replace(source, domain="slot")], None
    if kind == "slot_invariants":
        _require(source.domain == "slot", "slot_invariants needs source-ordered slots")
        lmax = int(graph.irrep.split(":")[1])
        copies = _width(opt, channels)
        return [replace(source, width=copies * (lmax + 1))], (source.width, lmax, copies)
    if kind == "sinc_attention":
        _require(source.domain == "node" and source.width % graph.width == 0,
                 "sinc_attention needs node channels divisible by heads")
        return [source], dict(hidden_size=source.width, attn_num_heads=graph.width, attn_num_freq=graph.coefficients,
                              use_sincx_mask=opt.get("use_sincx_mask", True),
                              atten_dropout=opt.get("attention_dropout", 0.0))
    _require(source.domain in ("slot", "reverse_slot"), f"{kind} requires all slots including the node")
    reverse = source.domain == "reverse_slot"
    if kind == "slot_reverse":
        return [replace(source, domain="slot" if reverse else "reverse_slot")], reverse
    _require(source.width == channels, "slot_attention needs C channels for angular modulation")
    from ...allscaip.graph_preprocess import _default_freequency_list

    repeats = opt.get("frequency_repeats") or _default_freequency_list(channels // graph.width,
                                                                       int(graph.irrep.split(":")[1]))
    return [source], dict(hidden_size=channels, attn_num_heads=graph.width, reverse=reverse,
                          atten_dropout=opt.get("attention_dropout", 0.0),
                          freequency_list=repeats if opt.get("use_freq_mask", True) else [])


def source_indices(graph):
    return graph.neighbor_index[0].clamp(min=0)


def _gather(x, graph):
    return x[source_indices(graph)]


def _reverse(x, graph, reverse):
    index = graph.src_index if reverse else graph.dst_index
    return x[index[0], index[1]]


def _join(nodes, neighbors):
    return torch.cat((nodes.unsqueeze(1), neighbors), dim=1)


def _mean(slots, valid):
    mask = valid.to(slots.dtype)
    return (slots * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def _invariants(tp, slots, graph, layout):
    from ...allscaip.equivariant_input import _scalarize_blocks

    sh = graph.edge_direction_expansion.flatten(0, 1).to(slots)
    products = tp(slots.flatten(0, 1), sh)
    return _scalarize_blocks(products, layout).unflatten(0, slots.shape[:2])


def emit(graph, module, op, inputs):
    call = graph.call_function
    if op.kind == "slot_split":
        return tuple(call(operator.getitem, (*inputs, (slice(None), i))) for i in (0, slice(1, None)))
    if op.kind == "slot_join":
        return call(_join, inputs)
    if op.kind == "slot_mean":
        return call(_mean, inputs)
    if op.kind == "slot_invariants":
        from ...allscaip.equivariant_input import angular_product

        width, lmax, copies = op.literal
        layout = tuple((copies, 2 * degree + 1) for degree in range(lmax + 1))
        tp = module(lambda: angular_product(width, lmax, copies), attribute=True)
        return call(_invariants, (tp, *inputs, layout))
    if op.kind == "slot_gather":
        return call(_gather, inputs)
    if op.kind == "slot_reverse":
        return call(_reverse, (*inputs, op.literal))
    if op.kind == "sinc_attention":
        from ...allscaip.node_attention import RadialAttention

        return module(lambda: RadialAttention(**op.literal), *inputs)
    if op.kind == "slot_attention":
        from ...allscaip.neighborhood_attention import DirectionalAttention

        return module(lambda: DirectionalAttention(**op.literal), *inputs)
    raise AssertionError(op.kind)
