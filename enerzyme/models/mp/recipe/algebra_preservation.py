"""Proof obligations for tensor schedules, compressed moments and joint reductions."""

from dataclasses import is_dataclass, replace
from math import comb

from .contractions import REDUCTIONS
from .ir import Port


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _same(left, right):
    # Python equality identifies True with 1 and 1.0. Compiler literals need
    # to retain types, including in nested option dictionaries.
    if type(left) is not type(right):
        return False
    if is_dataclass(left):
        return left == right and _same(vars(left), vars(right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


LAWS = {
    "project_uvu": "Group the same path weights by input pair and restore every output slot.",
    "factor_uvu": "Contract the right operand against the angular tensor before multiplying left channels.",
    "project_uvw": "Collect full paths by input pair, preserving conditioning, bias and channel offsets.",
    "reduce_product": "Distribute a scalar window and row sum over the same weighted angular paths.",
    "scalar_tp_sum": "Coupling one even scalar to a harmonic is multiplication in component normalization.",
    "irreps_symmetric_indexed": "Contracting a fixed one-hot attribute selects its species slice.",
    "prune_irreps_sum": "A summand without angular paths or a scalar bias is identically zero.",
    "neighbor_qk": "Gather key and query in the same padded graph and scale their per-head dot.",
    "paired_neighbor_sum": "Two banks share one head layout, neighbor map and coefficient tensor.",
    "packed_moment_sum": "A row sum acts independently on each packed moment, with a common scalar gate.",
    "incidence_sum": "Oriented incidence is the difference of the two endpoint sums.",
    "dyad_sum": "Contract r slots of a power of one displacement and retain the remaining slots.",
    "density_sum": "Sum products shell by shell, with the original optional scalar gate.",
    "gated_density_product": "Shell gates distribute over the radial, angular and pair outer product.",
    "power_density": "Sum squared shell projections using the original bank and filter slot.",
    "symmetric_powers": "Scale each monomial by the square root of its orbit size before squared norms.",
    "triplet_projection": "Sum input column projections at the original endpoints and add the bias once.",
    "bilinear_sum": "A bias-free bilinear contraction distributes over the sum of outer products.",
    "grid_after_concat": "One linear sampling matrix acts independently on two ordered channel banks.",
    "addcmul_transport_sum": "Fuse one multiplication with the addition before the original row sum.",
    "factor_species_gates": "Distribute affine columns over the two endpoints before applying softmax.",
    "spin_fft": "Circular correlation by Fourier multiplication retains the same samples and frozen stencil.",
    "windowed_triplet_sum": "Associate the path window with the basis before gathering incoming edges.",
}


def _path_bijection(group, options):
    """Reconstruct the coefficient, contiguous weight interval and destination
    of every path directly from the typed product, independently of grouping.
    """
    expected, slots, offset = {}, [[] for _ in group.output], 0
    for p, (i, j, k) in enumerate(group.paths):
        u, a = group.left[i]
        v, b = group.right[j]
        w, c = group.output[k]
        _require(c in a * b and (group.mode == "uvw" or w == u), "Invalid angular or channel coupling.")
        expected[p] = (i, j, u, v, a.dim, b.dim, k, offset, c.dim, f"_w3j_{a.l}_{b.l}_{c.l}")
        slots[k].append(p)
        offset += u * v * (w if group.mode == "uvw" else 1)
    for i, j, u, v, a, b, terms in options["groups"]:
        for p, k, start, width, bank in terms:
            _require(_same(expected.pop(p, None), (i, j, u, v, a, b, k, start, width, bank)),
                     "Duplicate or shifted angular weight interval.")
    _require(not expected and _same(options["slots"], tuple(map(tuple, slots))),
             "Missing path or changed output accumulation.")


def _projection(check, op):
    from .products import coupling

    source = check.original(op.name, "irreps_tp", "irreps_channelwise", "irreps_depthwise",
                            "irreps_depthwise_shared", "irreps_fc", "irreps_fc_rs")
    group = coupling(source, check.source.ports)
    layout = group.projection(op.kind, conditioning=group.conditioning(source, check.source))
    _require(layout is not None and check.source.ports[op.name].domain in ("node", "edge", "triplet")
             and _same(op, replace(source, kind=op.kind, literal=dict(source=source.kind, **layout))),
             "Different product paths, weight offsets, conditioning or output slots.")
    _path_bijection(group, op.literal)
    check.outputs(op, op.kind, owner=source.name, paths=len(group.paths), weight=group.weight)


def _reduced_product(check, op):
    from .products import coupling

    root = check.original(op.name, *REDUCTIONS)
    row, = root.inputs
    ports = check.source.ports
    window = ()
    if check.old.producer(row, "irreps_scale"):
        row, gate = check.consume(row, "irreps_scale").inputs
        _require(ports[gate] == Port(ports[row].domain, "0e", 1), "Window must be scalar per row.")
        window = (gate,)
    product = check.consume(row, "irreps_tp", "irreps_channelwise", "irreps_fc")
    group = coupling(product, ports)
    _require(op.inputs == product.inputs + window, "Changed tensor-product operands or window.")
    if op.kind == "scalar_tp_sum":
        slots = group.scalar_harmonics()
        _require(root.kind == "sum_receiver" and slots and len(product.inputs) == 3
                 and check.old.producer(product.inputs[1], "irreps_harmonics", "irreps_so3_harmonics"),
                 "Expected a receiver sum of independent scalar-harmonic paths.")
        degrees, order = zip(*slots)
        expected = degrees if order == tuple(range(len(slots))) else dict(degrees=degrees, order=order)
    else:
        layout = group.projection("reduce_" + group.mode)
        _require(group.mode in ("uvu", "uvw") and layout, "No matching path decomposition.")
        if window:
            layout["per_row"] += min(sum(layout["left"]), sum(layout["right"]))
        pool = group.mode == "uvw" and group.weight == "shared"
        packed = [0] * len(group.left)
        pooled = 0
        for i, j, k in group.paths:
            term = group.output[k]
            packed[i] += term.dim
            pooled += group.left[i].mul * group.right[j].mul * term.ir.dim if pool else term.dim
        if not pool:
            layout["per_row"] += max(packed)
        expected = dict(owner=row, reduce=root.kind, window=bool(window), pooled=pooled, **layout)
        _path_bijection(group, op.literal)
    _require(_same(op.literal, expected), "Changed reduced product path, weight slot or owner.")
    check.outputs(op, op.kind, owner=row, reduction=root.kind, paths=len(group.paths))


def _powers(check, op):
    source = check.original(op.name, "cartesian_powers")
    d = source.literal
    _require(d >= 2 and _same(op, replace(source, kind=op.kind)), "Different Cartesian power.")
    # The embedding C is an isometry on permutation-symmetric components.
    # Verify that it can be pushed through every consumer, up to C^T C.
    live = {op.name}
    ports = check.source.ports
    for use in check.source.ops:
        if live.isdisjoint(use.inputs):
            continue
        if use.kind in ("power_norm", "power_filter", "power_density"):
            _require(use.inputs[0] in live, "Packed values used as a filter.")
            continue
        if use.kind in ("add", "concat"):
            _require(live.issuperset(use.inputs), "Mixed packed and uncompressed moments.")
        elif use.kind in ("mul", "divide"):
            _require(sum(k in live for k in use.inputs) == 1 and
                     all(k in live or ports[k].irrep == "0e" for k in use.inputs),
                     "Only scalar gates commute with packing.")
            if use.kind == "divide":
                _require(use.inputs[0] in live, "Cannot invert packed components.")
        else:
            _require(use.kind in ("power_mix", "sender", "receiver", "sum_receiver", "sum_sender",
                                  "mean_receiver", "scale", "linear_no_bias", "split"),
                     f"Unverified packed moment consumer {use.kind}.")
        live.update(use.outputs)
    _require(live.isdisjoint(check.source.returns), "Packed components escape the block.")
    for key in live:
        expected = replace(ports[key], irrep=f"symmetric:{d}", coefficients=comb(d + 3, 3))
        # A private mix eliminated by a proved power_density before
        # compression leaves only its original, unused port declaration.
        if key in check.elided_power_mixes and _same(check.target.ports[key], ports[key]):
            continue
        _require(ports[key].irrep == ports[op.name].irrep and _same(check.target.ports[key], expected),
                 f"Missing or inconsistent compressed layout at {key}.")
    check.retyped.difference_update(live)
    check.outputs(op, op.kind, degree=d, compressed=sorted(live))


def _density(check, op):
    if op.kind == "power_density":
        root = check.original(op.name, "power_norm")
        mix = check.consume(root.inputs[0], "power_mix")
        _require(op.inputs == mix.inputs and _same(op.literal, mix.literal), "Different power filter slot.")
        check.elided_power_mixes.add(mix.name)
        check.outputs(op, op.kind, bank=mix.inputs[1], slot=mix.literal)
        return
    if op.kind == "density_sum":
        root = check.original(op.name, "sum_receiver")
        field, = root.inputs
        gate = check.consume(field, "shell_gate") if check.old.producer(field, "shell_gate") else None
        key = gate.inputs[0] if gate else field
        degree = int(check.source.ports[key].irrep.split(":")[1])
        literal = tuple(comb(d + 2, 2) for d in range(degree + 1))
    else:
        gate = check.original(op.name, "shell_gate")
        key, literal = gate.inputs[0], gate.literal
    product = check.original(key, "density_product")
    check.covered.add(key)  # Multiple gates can share a stateless product.
    _require(op.inputs == product.inputs + (gate.inputs[1:] if gate else ()) and _same(op.literal, literal),
             "Changed shell sizes, density factors or gates.")
    check.outputs(op, op.kind, product=key)


def _dyad(check, op):
    from .cartesian_moments import _rank

    root = check.original(op.name, "sum_receiver")
    gate, result = check.consume(root.inputs[0], "mul").inputs
    value, power = check.consume(result, "cartesian_contract").inputs
    dyad = check.original(power, "cartesian_dyad")
    r = _rank(check.source.ports[value])
    s = dyad.literal - r
    _require(r > 0 and s > 0 and op.inputs[:2] == (gate, value) and _same(op.literal, dyad.literal),
             "Different rank, feature or dyad gate.")
    if len(op.inputs) == 4:
        for name, degree in zip(op.inputs[2:], (r, s)):
            part = check.original(name, "cartesian_dyad")
            _require(part.inputs == dyad.inputs and part.literal == degree, "Different displacement or rank.")
    else:
        _require(op.inputs[2:] == dyad.inputs, "Different dyad axis.")
    check.covered.add(power)
    check.outputs(op, op.kind, ranks=[r, s])


def _joint(check, op):
    _require(op.literal is None and len(op.outputs) >= 2, "Invalid joint reduction.")
    ports = check.source.ports
    if op.kind == "paired_neighbor_sum":
        a, b, weights, index = op.inputs
        left, right = op.outputs
        for name, bank in ((left, a), (right, b)):
            row = check.original(name, "neighbor_value_sum")
            _require(row.inputs == (bank, weights, index) and ports[a].width == ports[b].width,
                     "Different bank, neighbor index or head weights.")
    else:
        gate, *fields = op.inputs
        basis = check.old.producer(fields[0], "cartesian_harmonics")
        _require(basis is not None, "Expected a common harmonic frame.")
        for key, moment in zip(op.outputs, fields, strict=True):
            root = check.original(key, "sum_receiver")
            term = check.consume(root.inputs[0], "mul")
            _require(term.inputs == (gate, moment) and moment in basis.outputs, "Changed moment or gate.")
    check.outputs(op, op.kind)


def _triplet(check, op):
    linear = check.original(op.name, "linear", "linear_no_bias")
    cat = check.original(linear.inputs[0], "concat", "concat_many")
    check.covered.add(cat.name)

    def columns(key):
        child = check.old.private(key, "concat")
        if child is None:
            yield key
        else:
            check.covered.add(key)
            for item in child.inputs:
                yield from columns(item)

    sources, routes = [], []
    for part in cat.inputs:
        for key in columns(part):
            read = check.old.producer(key, "incoming", "outgoing")
            if read:
                check.covered.add(key)
            routes.append(read.kind if read else None)
            sources.append(read.inputs[0] if read else key)
    port = check.source.ports[op.name]
    expected = dict(gathers=routes, bias=linear.kind == "linear", linear=linear.literal)
    _require(port.domain == "triplet" and port.irrep == "0e" and {"incoming", "outgoing"} <= set(routes)
             and op.inputs == tuple(sources) and _same(op.literal, expected), "Different triplet affine columns.")
    check.outputs(op, op.kind, owner=linear.name, gathers=routes)


def _window(check, op):
    root = check.original(op.name, "sum_triplets")
    result, = root.inputs
    outer = check.original(result, "mul", private=True)
    new = check.new.producer(result, "mul")
    _require(new is not None and new.literal is None, "Missing path weight.")
    basis, window = new.inputs
    _require(window in outer.inputs and check.source.ports[window] == Port("triplet", "0e", 1),
             "Different triplet window.")
    pair = check.consume(outer.inputs[1 - outer.inputs.index(window)], "mul")
    _require(basis in pair.inputs, "Different triplet basis.")
    incoming = check.consume(pair.inputs[1 - pair.inputs.index(basis)], "incoming")
    port = check.source.ports[basis]
    _require(new.outputs == (result,) and port == check.source.ports[incoming.name] and port.irrep == "0e"
             and op.inputs == (result, *incoming.inputs)
             and _same(op.literal, dict(gather="incoming", reduce="sum_triplets")), "Different path gather.")
    check.handled.add(result)
    check.covered.add(result)
    check.outputs(op, "windowed_triplet_sum", window=window)


def _grid(check, op):
    root = check.original(op.name, "concat")
    a, b = [check.consume(k, "s2_grid") for k in root.inputs]
    name, = op.inputs
    joined = check.new.producer(name, "concat", private=True)
    ports = check.source.ports
    layout = replace(ports[a.inputs[0]], width=ports[root.name].width)
    _require(_same(a.literal, b.literal) and name not in ports and joined is not None
             and joined.outputs == (name,) and joined.literal is None and joined.inputs == a.inputs + b.inputs
             and _same(check.target.ports[name], layout)
             and _same(op.literal, dict(a.literal, projector=a.literal.get("projector", a.name))),
             "Different grid, sampling owner or concatenation.")
    check.handled.add(name)
    check.outputs(op, "grid_after_concat", owner=op.literal["projector"])


def _elementary(check, op):
    ports = check.source.ports
    if op.kind == "neighbor_qk":
        product = check.original(op.name, "mul")
        query, key, graph, gate = op.inputs
        _require(gate in product.inputs, "Different score gate.")
        dot = check.consume(product.inputs[1 - product.inputs.index(gate)], "head_dot")
        q = check.consume(dot.inputs[0], "neighbor_receiver")
        k = check.consume(dot.inputs[1], "neighbor_sender")
        _require(q.inputs == (query, graph) and k.inputs == (key, graph) and ports[dot.name] == ports[gate]
                 and _same(dot.literal, op.literal), "Different padding, direction, heads or keys.")
    elif op.kind == "incidence_sum":
        diff = check.original(op.name, "sub")
        a, b = [check.consume(k, "sum_receiver", "sum_sender") for k in diff.inputs]
        field, = op.inputs
        _require(op.inputs == a.inputs == b.inputs and a.kind == op.literal and a.kind != b.kind
                 and ports[field] == Port("edge", "0e", ports[field].width), "Different oriented incidence.")
    elif op.kind == "bilinear_sum":
        root = check.original(op.name, *REDUCTIONS)
        field, = root.inputs
        pair = check.consume(field, "bilinear")
        _require(op.inputs == pair.inputs and
                 _same(op.literal, dict(name=field, shape=pair.literal, reduce=root.kind)), "Changed bilinear bank.")
    else:
        source_kind = {"irreps_symmetric_indexed": "irreps_symmetric", "factor_species_gates": "species_gates",
                       "spin_fft": "spin_convolution"}[op.kind]
        original = check.original(op.name, source_kind)
        _require(_same(op, replace(original, kind=op.kind)), f"Changed {source_kind} owner or options.")
        if op.kind == "irreps_symmetric_indexed":
            from .products import fixed_species
            _require(fixed_species(original, check.source), "Expected fixed integer species and one-hot attributes.")
        if op.kind == "factor_species_gates":
            _require(op.literal["domain"] == "edge", "Species gates are not edge gathers.")
    check.outputs(op, op.kind)


def validate(check, op):
    if op.kind in ("packed_moment_sum", "paired_neighbor_sum"):
        _joint(check, op)
        return True
    _require(len(op.outputs) == 1, f"Unverified multi-output {op.kind}.")
    if op.kind in ("project_uvu", "project_uvw", "factor_uvu"):
        _projection(check, op)
    elif op.kind in ("reduce_product", "scalar_tp_sum"):
        _reduced_product(check, op)
    elif op.kind == "symmetric_powers":
        _powers(check, op)
    elif op.kind in ("gated_density_product", "density_sum", "power_density"):
        _density(check, op)
    elif op.kind == "dyad_sum":
        _dyad(check, op)
    elif op.kind == "triplet_projection":
        _triplet(check, op)
    elif op.kind == "s2_grid":
        _grid(check, op)
    elif op.kind == "gather_weighted_sum" and check.old.producer(op.name, "sum_triplets") and (
            check.old.producer(op.name).inputs[0] in check.new.last):
        _window(check, op)
    elif op.kind in ("neighbor_qk", "incidence_sum", "bilinear_sum", "irreps_symmetric_indexed",
                     "factor_species_gates", "spin_fft"):
        _elementary(check, op)
    else:
        return False
    return True
