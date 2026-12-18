"""Ordered Cartesian cluster products, expressed as individual rank paths."""

from collections import defaultdict

from .cartesian_moments import _port
from .cluster_templates import _Stage


def _rank_map(stage, label, value, path):
    layer = stage.owner.get_submodule(path)
    options = dict(width=layer.weight.shape[-2], bias=layer.bias is not None)
    if layer.weight.ndim == 3:
        return stage.emit(label, "cartesian_conditioned", value, "attributes", options, path=path)
    return stage.emit(label, "cartesian_linear", value, options, path=path)


def _project(stage, value, path, rank, prefix):
    if not rank:
        return value
    return stage.emit(f"{prefix}{rank}", "cartesian_project", value, path=f"{path}.D_{rank}")


def _combine(stage, values, kind, prefix):
    result = values[0]
    for i, value in enumerate(values[1:], 1):
        result = stage.emit(f"{prefix}_{i}", kind, result, value)
    return result


def _message(stage, features, harmonics, edge):
    """Weight each sender before coupling it to the harmonic of the selected rank."""
    op = stage.emit
    block = stage.owner
    contraction = block.contraction
    weights = stage.radial(edge, "radial_net", "radial_weights")
    weights = op("weights", "mul", weights, "window")
    if len(contraction.combs) > 1:
        parts = op([f"w{i}" for i in range(len(contraction.combs))], "split", weights)
    else:
        parts = [weights]

    senders = {}
    buckets = defaultdict(list)
    for i, (left, right, rank, _) in enumerate(contraction.combs):
        if left not in senders:
            up = _rank_map(stage, f"up{left}", features[left], f"linear_up.layers.{left}")
            senders[left] = op(f"neighbor{left}", "sender", up)
        weighted = op(f"weighted{i}", "mul", parts[i], senders[left])
        product = op(f"edge_path{i}", "cartesian_couple", weighted, harmonics[right], rank, path=f"contraction.tcs.{i}")
        buckets[rank].append(product)

    if hasattr(block, "edge_density"):
        density = stage.density(edge, "edge_density", block.apply_density_cutoff)
        one = op("one", "ones_like", density)
        init = dict(alpha=block.avg_num_neighbors, beta=0.0)
        inverse = op("inverse_density", "density_normalize", one, density, init, path="density_alpha")
    base = {}
    for rank, paths in buckets.items():
        joined = _combine(stage, paths, "concat", f"cat{rank}")
        summed = op(f"sum{rank}", "sum_receiver", joined)
        value = _rank_map(stage, f"down{rank}", summed, f"contraction.linear_downs.{rank}")
        value = _project(stage, value, "contraction", rank, "projected")
        if hasattr(block, "edge_density"):
            value = op(f"normalized{rank}", "mul", inverse, value)
        else:
            value = op(f"normalized{rank}", "divide", value, block.avg_num_neighbors, path="_avg")
        base[rank] = value
    return base


def _powers(stage, base, current, order):
    """Retain the native path order and apply one traceless projection after the sum."""
    buckets = defaultdict(list)
    for i, (left, right, rank, _) in enumerate(stage.owner.product._pair_combs[order]):
        if left not in current or right not in base:
            continue
        path = f"product.pair_ctrs.{order}.{i}"
        name = f"term{order}_{i}"
        buckets[rank].append(stage.emit(name, "cartesian_couple", current[left], base[right], rank, path=path))
    result = {}
    for rank, terms in buckets.items():
        value = _combine(stage, terms, "add", f"power{order}_{rank}")
        result[rank] = _project(stage, value, "product", rank, f"project{order}_")
    return result


def _update(stage, features, base):
    block = stage.owner
    product = block.product
    if product.correlation < 1:
        raise ValueError("cluster recipe requires positive correlation")
    op = stage.emit
    reference = features[0]
    for rank in range(max(max(base), max(product.ls_out)) + 1):
        if rank not in base:
            base[rank] = op(f"missing{rank}", "cartesian_zeros", reference, rank)
    current = base
    mixed = {}
    for order in range(product.correlation):
        if order:
            current = _powers(stage, base, current, order - 1)
        for rank in product.ls_out:
            source = current.get(rank)
            if source is None:
                source = op(f"zero{order}_{rank}", "cartesian_zeros", reference, rank)
            path = f"product.coefs.{order}.layers.{rank}"
            value = _rank_map(stage, f"coef{order}_{rank}", source, path)
            if order:
                value = op(f"mixed{order}_{rank}", "add", mixed[rank], value)
            mixed[rank] = value

    for rank, summed in mixed.items():
        value = _rank_map(stage, f"out{rank}", summed, f"product.out_linear.layers.{rank}")
        if block.resnet is not None:
            skip = features.get(rank)
            if skip is None:
                skip = op(f"pad{rank}", "cartesian_zeros", reference, rank)
            if hasattr(block.resnet, "layers"):
                skip = _rank_map(stage, f"skip{rank}", skip, f"resnet.layers.{rank}")
            value = op(f"result{rank}", "add", value, skip)
        mixed[rank] = value
    return mixed


def _active(stage, roots):
    """Discard ranks with no path to a returned feature, especially in the scalar final layer."""
    needed = set(roots)
    ops = []
    for line in reversed(stage.ops):
        names = line[0] if isinstance(line[0], list) else [line[0]]
        if not needed.isdisjoint(names):
            ops.append(line)
            needed.update(x for x in line[2:] if isinstance(x, str))
    paths = {name: path for name, path in stage.paths.items() if name in needed}
    return ops[::-1], paths


def _harmonics(core, spec, seed):
    from ...tace.cartnn._cartesian_harmonics import _norm

    # The recipe reverses the edges. Undo its sign on the shared unit vector,
    # then extend each unprojected power once, as in CartesianHarmonics.
    body = spec["blocks"]["seed"]
    ops = body["ops"]
    axes = []
    for rank in range(core.lmax + 1):
        name = f"axis{rank}"
        spec["state"][name] = dict(domain="edge", irrep=_port("edge", rank, 1).irrep, width=1)
        value = f"dyad{rank}"
        if not rank:
            ops.append([value, "ones_like", "window"])
        elif rank == 1:
            ops.append([value, "scale", "direction", -1])
        else:
            ops.append([value, "cartesian_couple", f"dyad{rank - 1}", "dyad1", rank])
            scaled = f"scaled{rank}"
            ops.append([scaled, "scale", value, _norm(rank)])
            value = scaled
        if rank:
            harmonic = f"harmonic{rank}"
            ops.append([harmonic, "cartesian_project", value])
            value = harmonic
            seed[value] = f"cartesian_harmonics.harmonics.D{rank}"
        body["returns"][name] = value
        axes.append(name)
    return axes


def expand(core, spec, source, seed):
    spec.pop("harmonics_sign")
    axes = _harmonics(core, spec, seed)
    ports, paths = {}, {}
    features = {0: source}
    for index, block in enumerate(core.blocks):
        stage = _Stage(block)
        edge = stage.endpoints("edge", "edge_update")
        base = _message(stage, features, axes, edge)
        updated = _update(stage, features, base)
        key = f"layer{index}"
        ports[key] = ([*features.values(), "attributes", "edge", *axes], list(updated.values()))
        ops, paths[key] = _active(stage, updated.values())
        features = {rank: f"rank{rank}" for rank in updated}
        returns = {}
        for rank, slot in features.items():
            port = _port("node", rank, core.num_channel)
            spec["state"][slot] = dict(domain="node", irrep=port.irrep, width=port.width)
            returns[slot] = updated[rank]
        spec["blocks"][key] = dict(ops=ops, returns=returns)
    for body in spec["blocks"].values():
        for field in ("x", *spec["state"]):
            body["returns"].setdefault(field, field)
    spec["output_state"] = features[0]
    spec["schedule"] = list(spec["blocks"])
    return spec, seed, ports, paths
