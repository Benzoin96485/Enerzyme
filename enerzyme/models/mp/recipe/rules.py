"""Typed graph rewrite rules shared by static planning and offline search.

Match against the current def-use graph. Every rule replaces one root,
optionally changing a named producer and adding a typed temporary. Liveness
removes private intermediates after the edit, never before matching.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from math import comb

from ..dataflow import Dataflow, Op
from ..equivariant.so2.program import ORDER_CONTRACTIONS
from .ir import Port, Program
from . import contractions
from .contractions import REDUCTIONS as _REDUCTIONS


@dataclass(frozen=True)
class Edit:
    replacement: Op
    producers: tuple[Op, ...] = ()
    temporary: tuple[Op, Port] | None = None
    label: str = ""
    retyped: tuple[tuple[str, Port], ...] = ()
    # Mark compatible sites of one rule as a single tuning choice.
    group_by_rule: bool = False
    # Joint producers preserve the names of the single-output operations
    # they replace. Remove the old definitions before the liveness walk.
    absorbed: tuple[str, ...] = ()

    def apply(self, program: Program) -> Program:
        updates = {op.name: op for op in (*self.producers, self.replacement)}
        ports = {**program.ports, **dict(self.retyped)} if self.retyped else program.ports
        ops = []
        for original in program.ops:
            if original.name in self.absorbed:
                continue
            if original.name == self.replacement.name and self.temporary is not None:
                op, port = self.temporary
                ports = {**ports, op.name: port}
                ops.append(op)
            ops.append(updates.get(original.name, original))
        live = set(program.returns)
        kept = []
        for op in reversed(ops):
            if not live.isdisjoint(op.outputs):
                kept.append(op)
                live.update(op.inputs)
        return replace(program, ops=kept[::-1], ports=ports)


@dataclass(frozen=True)
class Rule:
    name: str
    roots: tuple[str, ...]  # Empty for rules selected by operand metadata.
    match: Callable[[Op, Dataflow, Program], Edit | None]
    edge_fusion: bool = False
    # Offer one prefix per family of schedules with large intermediates.
    # Further splits of the remainder grow the search exponentially.
    split_family: tuple[str, ...] = ()
    # Offer a separately measurable node subset of a mixed-domain group.
    node_subset: bool = False


def _transport_inputs(key, flow, program, *, explicit_axis=False):
    add = flow.private(key, "add")
    if add is None:
        return None
    first, second = (flow.private(key, "mul") for key in add.inputs)
    if first is None or second is None:
        return None
    ports = program.ports
    for (a, direction), (b, source) in ((first.inputs, second.inputs), (second.inputs, first.inputs)):
        axis = ports[direction]
        polynomial = axis.irrep.startswith("polynomial:")
        if direction != "direction" and not (explicit_axis or polynomial):
            continue
        gather = flow.private(source, "sender")
        if gather is None or axis.width != 1 or axis.domain != "edge" or not (polynomial or axis.irrep == "1o"):
            continue
        vector = gather.inputs[0]
        width = ports[vector].width
        if ports[vector] == replace(axis, domain="node", width=width) and ports[a] == ports[b] == Port("edge", "0e", width):
            return vector, a, b, direction


def _transport(op, flow, program):
    if inputs := _transport_inputs(op.inputs[0], flow, program):
        # A polynomial tower is already in the requested basis. Keep that
        # exact axis, including its normalization, instead of reading xyz.
        return Edit(Op(op.outputs, "transport_sum", inputs[:3] if inputs[3] == "direction" else inputs))


def _addcmul_transport(op, flow, program):
    # Preserve the supplied basis and the sender gather. Fusing one product
    # with the addition saves an edge tensor but may change rounding.
    if len(op.inputs) == 3:
        return Edit(replace(op, kind="addcmul_transport_sum"), group_by_rule=True)


def _scaled_transport(op, flow, program):
    # Moving a uniform scale after the sum changes rounding. Only enumerate
    # it for calibration, and keep the exact direction tensor supplied by the graph.
    scale = flow.private(op.inputs[0], "scale")
    if scale is not None:
        if inputs := _transport_inputs(scale.inputs[0], flow, program, explicit_axis=True):
            return Edit(Op(op.outputs, "scaled_transport_sum", inputs, scale.literal))


def _project(op, flow, program):
    # Only pure row selection commutes with a biased map. Keep its module
    # under the original name even if other consumers still need the gather.
    gather = flow.producer(op.inputs[0], "sender", "receiver", "incoming", "outgoing")
    if gather is None or len(op.outputs) != 1 or op.name.startswith("_"):
        return None
    projected = "_" + op.name
    # An equivariant affine may change both the multiplicities and the
    # representation layout. Only the row domain comes from the source.
    port = replace(program.ports[op.name], domain=program.ports[gather.inputs[0]].domain)
    return Edit(
        Op(op.outputs, gather.kind, (projected,)),
        temporary=(replace(op, outputs=(projected,), inputs=gather.inputs), port),
        label=f"project before {gather.kind}",
        # Repeated endpoint maps would otherwise quadruple the search space per layer.
        group_by_rule=op.kind == "irreps_affine",
    )


def _neighbor_degree(op, flow, program):
    gate = flow.private(op.inputs[0], "degree_gate")
    if gate is None or program.ports[gate.inputs[0]].width != 1:
        return None
    return Edit(Op(op.outputs, "neighbor_degree_sum", (*gate.inputs, op.inputs[1]), program.sphere.lmax))


def _radial_rotation(op, flow, program):
    gate = flow.private(op.inputs[0], "degree_gate")
    if gate is None:
        return None
    value, radial = gate.inputs
    pair = flow.private(value, "concat")
    names = pair.inputs if pair else (value,)
    gathers = [flow.private(key, "sender", "receiver") for key in names]
    if not all(gathers) or any(p.inputs != gathers[0].inputs for p in gathers):
        return None
    options = {"gate": gate.name, "endpoints": [p.kind for p in gathers]}
    return Edit(Op(op.outputs, "gather_degree_rotate", (*gathers[0].inputs, radial), options))


def _activation_score(op, flow, program):
    activation = flow.private(op.inputs[0], "smooth_leaky_relu", "silu")
    if activation:
        options = {"heads": op.literal, "activation": activation.kind, "name": activation.name}
        return Edit(Op(op.outputs, "activation_head_score", activation.inputs, options))


def _head_dot(op, flow, program):
    # A dot product is symmetric. Either order of the endpoint reads is legal.
    for left, right in (op.inputs, op.inputs[::-1]):
        query, key = flow.private(left, "receiver"), flow.private(right, "sender")
        if query and key:
            return Edit(replace(op, kind="sparse_head_dot", inputs=query.inputs + key.inputs))


def _neighbor_qk(op, flow, program):
    # The padded layout already supplies both the output order and source
    # indices. Fold the gathers only when the score and both rows are private.
    for dot, gate in (op.inputs, op.inputs[::-1]):
        score = flow.private(dot, "head_dot")
        if score is None or program.ports[dot] != program.ports[gate]:
            continue
        query = flow.private(score.inputs[0], "neighbor_receiver")
        key = flow.private(score.inputs[1], "neighbor_sender")
        if query and key and query.inputs[1] == key.inputs[1]:
            inputs = (query.inputs[0], key.inputs[0], query.inputs[1], gate)
            return Edit(Op(op.outputs, "neighbor_qk", inputs, score.literal), group_by_rule=True)


def _power_density(op, flow, program):
    mix = flow.private(op.inputs[0], "power_mix")
    if mix:
        return Edit(Op(op.outputs, "power_density", mix.inputs, mix.literal), group_by_rule=True)


def _symmetric_powers(op, flow, program):
    """Compress equivalent permutations only along component-linear paths.

    The square root of each multiplicity travels with its representative
    up to the invariant norm. A filter bank depends only on shell widths,
    while mixing with another, uncompressed branch would change its layout.
    """
    degree = op.literal
    if degree < 2:
        return
    live = {op.name}
    for user in program.ops:
        if live.isdisjoint(user.inputs):
            continue
        if user.kind in ("power_filter", "power_density", "power_norm"):
            continue
        if user.kind in ("add", "concat"):
            if not live.issuperset(user.inputs):
                return
        elif user.kind not in (
            "mul",
            "power_mix",
            "sender",
            "receiver",
            "sum_receiver",
            "sum_sender",
            "mean_receiver",
            "scale",
            "divide",
            "linear_no_bias",
            "split",
        ):
            return
        if any(program.ports[key].irrep != program.ports[op.name].irrep for key in user.outputs):
            return
        live.update(user.outputs)
    if not live.isdisjoint(program.returns):
        return
    retyped = tuple(
        (key, replace(port, irrep=f"symmetric:{degree}", coefficients=comb(degree + 3, 3)))
        for key, port in program.ports.items()
        if key in live
    )
    return Edit(replace(op, kind="symmetric_powers"), retyped=retyped, group_by_rule=True)


def _degree_modulate_sum(op, flow, program):
    product = flow.private(op.inputs[0], "degree_modulate")
    if product:
        return Edit(Op(op.outputs, "degree_modulate_sum", product.inputs, product.literal), group_by_rule=True)


def _private_product(op, flow, program, *kinds):
    # A single invariant per row commutes with every angular component.
    # A per-multiplicity gate would need a distinct slice for each path.
    scale = flow.private(op.inputs[0], "irreps_scale")
    if scale and program.ports[scale.inputs[1]] != Port(program.ports[scale.name].domain, "0e", 1):
        return None, None
    return flow.private((scale or op).inputs[0], *kinds), scale


def _scalar_tp_sum(op, flow, program):
    product, scale = _private_product(op, flow, program, "irreps_tp", "irreps_channelwise")
    if product is None or not flow.producer(product.inputs[1], "irreps_harmonics", "irreps_so3_harmonics"):
        return
    from .products import coupling

    slots = coupling(product, program.ports).scalar_harmonics()
    if slots:
        inputs = product.inputs + (scale.inputs[1],) if scale else product.inputs
        degrees, order = zip(*slots)
        # Retain existing graph identities for consecutive weight slots.
        options = degrees if order == tuple(range(len(order))) else dict(degrees=degrees, order=order)
        return Edit(Op(op.outputs, "scalar_tp_sum", inputs, options), group_by_rule=True)


def _gate_before_density(op, flow, program):
    product = flow.producer(op.inputs[0], "density_product")
    if product:
        return Edit(
            replace(op, kind="gated_density_product", inputs=(*product.inputs, op.inputs[1])),
            group_by_rule=True,
        )


def _density_sum(op, flow, program):
    gate = flow.private(op.inputs[0], "shell_gate")
    # A raw moment and several gated moments can share a stateless product.
    # Liveness preserves it if another consumer still needs the edge tensor.
    product = flow.producer(gate.inputs[0] if gate else op.inputs[0], "density_product")
    if product:
        lmax = int(program.ports[product.name].irrep.split(":")[1])
        widths = tuple(comb(degree + 2, 2) for degree in range(lmax + 1))
        inputs = product.inputs + ((gate.inputs[1],) if gate else ())
        return Edit(Op(op.outputs, "density_sum", inputs, widths), group_by_rule=True)


def _weighted_channels_sum(op, flow, program):
    channels = flow.private(op.inputs[0], "weighted_channels")
    if channels:
        options = {"name": channels.name, "width": channels.literal}
        return Edit(Op(op.outputs, "weighted_channels_sum", channels.inputs, options), group_by_rule=True)


def _indexed_contraction(op, flow, program):
    from .products import fixed_species

    # Only the graph's one-hot element table has a known integer index.
    # A learned mixture, even one of identical width, needs the dense path.
    if fixed_species(op, program):
        return Edit(replace(op, kind="irreps_symmetric_indexed"), group_by_rule=True)


def _incidence_sum(op, flow, program):
    """An oriented edge transfer contributes once at each end with opposite signs."""
    add = flow.private(op.inputs[0], "sum_sender", "sum_receiver")
    remove = flow.private(op.inputs[1], "sum_sender", "sum_receiver")
    if not add or not remove or add.kind == remove.kind or add.inputs != remove.inputs:
        return None
    field = program.ports[add.inputs[0]]
    if field == Port("edge", "0e", field.width):
        return Edit(Op(op.outputs, "incidence_sum", add.inputs, add.kind), group_by_rule=True)


def _dyad_sum(op, flow, program):
    """Contract the incoming tensor before forming the outgoing dyad."""
    product = flow.private(op.inputs[0], "mul")
    if not product:
        return None
    gate, tensor = product.inputs
    contraction = flow.private(tensor, "cartesian_contract")
    if not contraction:
        return None
    feature, sink = contraction.inputs
    dyad = flow.producer(sink, "cartesian_dyad")
    if not dyad or program.ports[feature].irrep == "0e" or program.ports[tensor].irrep == "0e":
        return None
    from .cartesian_moments import _rank

    incoming = _rank(program.ports[feature])
    outgoing = dyad.literal - incoming
    # A different edge field can have the same shape but a different
    # direction. Only borrow earlier powers of this exact displacement.
    known = {p.literal: p.name for p in flow.ops[:flow.last[op.name]]
             if p.kind == "cartesian_dyad" and p.inputs == dyad.inputs}
    if incoming in known and outgoing in known:
        inputs = (gate, feature, known[incoming], known[outgoing])
    else:
        inputs = (gate, feature, *dyad.inputs)
    return Edit(Op(op.outputs, "dyad_sum", inputs, dyad.literal), group_by_rule=True)


def _packed_moment_sum(op, flow, program):
    """Combine independent reductions of one gate in a shared harmonic frame."""
    product = flow.private(op.inputs[0], "mul")
    if not product:
        return None
    gate, first = product.inputs
    harmonics = flow.producer(first, "cartesian_harmonics")
    if not harmonics:
        return None
    # All coefficients were produced together before the first reduction.
    # The gate is also available here, even when later products are not.
    outputs, inputs = [op.name], [gate, first]
    for other in flow.ops[flow.last[op.name] + 1 :]:
        if other.kind != op.kind:
            continue
        term = flow.private(other.inputs[0], "mul")
        if term and term.inputs[0] == gate and term.inputs[1] in harmonics.outputs:
            inputs.append(term.inputs[1])
            outputs.append(other.name)
    if len(outputs) > 1:
        joint = Op(tuple(outputs), "packed_moment_sum", tuple(inputs))
        return Edit(joint, group_by_rule=True, absorbed=tuple(outputs[1:]))


def _paired_neighbor_sum(op, flow, program):
    """Gather two banks with a common head layout and identical weights once."""
    start = flow.last[op.name]
    first, weights, index = op.inputs
    for end in range(start + 1, len(flow.ops)):
        other = flow.ops[end]
        if other.kind != op.kind or other.inputs[1:] != (weights, index):
            continue
        second = other.inputs[0]
        if program.ports[first].width != program.ports[second].width or flow.conflict(start, end):
            continue
        inputs = first, second, weights, index
        joint = Op((op.name, other.name), "paired_neighbor_sum", inputs)
        return Edit(joint, group_by_rule=True, absorbed=other.outputs)


def _zonal_inverse(op, flow, program):
    # Only the leading m=0 rows survive in an order-major zonal seed.
    seed = flow.private(op.inputs[0], "zonal_seed")
    if seed:
        return Edit(Op(op.outputs, "zonal_inverse", seed.inputs, seed.literal), group_by_rule=True)


def _rotated_sum(op, flow, program):
    if len(op.inputs) != 1:  # A nonzero initial value must survive the reduction.
        return
    inverse = flow.private(op.inputs[0], "rotate_inv")
    if inverse and (product := flow.private(inverse.inputs[0], "head_mul")):
        reduction = op.kind if op.kind == "index_add_receiver" else None
        return Edit(Op(op.outputs, "rotated_sum", product.inputs, reduction))


def _rotate_first(op, flow, program):
    # Scalar head weights commute with the inverse rotation. The full-order
    # form has no expansion of the unweighted intermediate.
    inverse = flow.private(op.inputs[0], "rotate_inv")
    if inverse and program.sphere.mmax == program.sphere.lmax:
        product = flow.private(inverse.inputs[0], "head_mul")
        if product:
            return Edit(
                Op(op.outputs, "weighted_sum", (product.inputs[0], inverse.name)),
                producers=(replace(inverse, inputs=(product.inputs[1],)),),
                label="rotate_inv before weighted_sum",
            )


def _sparse_sum(op, flow, program):
    product = flow.private(op.inputs[0], "head_mul")
    if product and (gather := flow.private(product.inputs[1], "sender")):
        return Edit(Op(op.outputs, "sparse_weighted_sum", (product.inputs[0], gather.inputs[0])))


def _weighted_sum(op, flow, program):
    product = flow.private(op.inputs[0], "head_mul")
    if product:
        return Edit(Op(op.outputs, "weighted_sum", product.inputs))


def _irreps_weighted_sum(op, flow, program):
    product = flow.private(op.inputs[0], "irreps_head_mul")
    if product:
        return Edit(Op(op.outputs, "irreps_weighted_sum", product.inputs))


def _prune_irreps_sum(op, flow, program):
    # Only measured alternatives bypass terms. RecipeSearch.choose excludes
    # all instrumented modules, including hooks that could populate zero paths.
    if op.literal is not None:
        return None
    value = flow.producer(op.inputs[1], "irreps_linear_rs", "irreps_fc_rs", "irreps_fc")
    if value is not None:
        from .irreps import active_terms

        active = active_terms(value, program.ports)
        if any(active) and not all(active):
            return Edit(replace(op, literal=active))


def _gather_concat_projection(op, flow, program):
    """Split an edge affine into node projections and at most one local map."""
    cat = flow.private(op.inputs[0], "concat")
    if cat is None:
        return None
    out = program.ports[op.name]
    if out.domain not in ("slot", "edge") or out.irrep != "0e":
        return None
    inputs, gathers, graph = [], [], ()
    for key in cat.inputs:
        # Other consumers may keep the unprojected rows. Liveness drops
        # the original gather only when this concat was its sole use.
        read = flow.producer(key, "sender", "receiver", "slot_gather")
        if read is None or program.ports[read.inputs[0]].domain != "node":
            inputs.append(key)
            gathers.append(None)
        else:
            inputs.append(read.inputs[0])
            gathers.append(read.kind)
            if read.kind == "slot_gather":
                graph = read.inputs[1:]
    if not any(gathers):
        return None
    options = dict(gathers=gathers, bias=op.kind == "linear", linear=op.literal)
    return Edit(Op(op.outputs, "gather_concat_projection", (*inputs, *graph), options))


def _concat_columns(name, flow):
    """Preserve column order. Shared or exported subtrees remain intact."""
    cat = flow.private(name, "concat")
    if cat is None:
        yield name
    else:
        for key in cat.inputs:
            yield from _concat_columns(key, flow)


def _joined_columns(packed, flow):
    # Preserve a shared root and expand only its unobserved children.
    return tuple(k for part in packed.inputs for k in _concat_columns(part, flow))


def _triplet_projection(op, flow, program):
    """Apply the endpoint columns of a triplet affine map before gathering."""
    if program.ports[op.name].domain != "triplet" or program.ports[op.name].irrep != "0e":
        return None
    cat = flow.producer(op.inputs[0], "concat", "concat_many")
    if cat is None:
        return None
    columns = _joined_columns(cat, flow)
    reads = [flow.producer(key, "outgoing", "incoming") for key in columns]
    if {read.kind for read in reads if read} != {"outgoing", "incoming"}:
        return None
    inputs = tuple(read.inputs[0] if read else key for key, read in zip(columns, reads))
    options = dict(gathers=[read.kind if read else None for read in reads],
                   bias=op.kind == "linear", linear=op.literal)
    return Edit(Op(op.outputs, "triplet_projection", inputs, options), group_by_rule=True)


def _packed_concat(op, flow, program):
    """Pack a concat tree once, even when several projections share the rows."""
    packed = flow.producer(op.inputs[0], "concat")
    if packed is None or packed.name in program.returns:
        return None
    columns = _joined_columns(packed, flow)
    if len(columns) < 3:
        return None
    if op.kind not in ("gated_mlp", "species_mlp"):
        # A directed edge seed combines both atom rows with edge-local
        # features. Keep the original order, even for sender-first programs.
        domain = program.ports[packed.name].domain
        if domain.startswith("edges:"):
            # The two endpoint maps must refer to this particular edge view.
            # Additional gathers (e.g. from the parent graph) can be local features.
            view = domain.removeprefix("edges:")
            rows = {read.inputs[1] for key in columns if (read := flow.producer(key, "row_gather"))}
            if not {view + "_sender", view + "_receiver"} <= rows:
                return None
        else:
            pair = {"edge": ("sender", "receiver"), "triplet": ("incoming", "outgoing")}.get(domain)
            if pair is None or {read.kind for key in columns if (read := flow.producer(key, *pair))} != set(pair):
                return None
    return Edit(replace(packed, kind="concat_many", inputs=columns), group_by_rule=True)


def _species_projection(op, flow, program):
    """Flatten a private concat tree without depending on variable names."""
    # Projection needs an ordinary nn.Linear. The e3nn layer applies its
    # own activation and the init_scale variant stores transposed weights.
    if op.kind == "radial_mlp" and (op.literal.get("style") == "e3nn" or "init_scale" in op.literal):
        return None

    columns = list(_concat_columns(op.inputs[0], flow))
    if len(columns) < 2 or columns.count("rbf") != 1:
        return None
    tables = [key for key in columns if key != "rbf"]
    if not all(flow.private(key, "species") for key in tables):
        return None
    tables.sort(key=flow.last.get)
    inputs = ("rbf", *tables)
    producers = tuple(replace(flow.producer(key), kind="species_table") for key in tables)
    options = dict(
        kind=op.kind,
        widths=op.literal["widths"] if op.kind == "radial_mlp" else [program.ports[op.name].width],
        endpoints=[p.literal["endpoint"] for p in producers],
        elements=sum(p.literal["elements"] for p in producers),
        order=[inputs.index(key) for key in columns],
    )
    if op.kind != "radial_mlp" and isinstance(op.literal, dict):
        options["linear"] = op.literal
    if op.kind == "radial_mlp" and "output_gain" in op.literal:
        options["output_gain"] = op.literal["output_gain"]
    return Edit(Op(op.outputs, "species_projection", inputs, options), producers)


def _bilinear_sum(op, flow, program):
    """Distribute a private, bias-free channel map over its reduction."""
    product = flow.private(op.inputs[0], "bilinear")
    if product is not None:
        options = dict(name=product.name, shape=product.literal, reduce=op.kind)
        return Edit(Op(op.outputs, "bilinear_sum", product.inputs, options), group_by_rule=True)


def _gated_reduction(kind):
    def match(op, flow, program):
        replacement = contractions.gated_reduction(op, flow, program, kind)
        if replacement is not None:
            return Edit(replacement)
        return None

    return match


def _windowed_triplet_sum(op, flow, program):
    """Combine the per-path window and basis before gathering the edge values."""
    weighted = flow.private(op.inputs[0], "mul")
    if weighted is None:
        return None
    for window, key in (weighted.inputs, weighted.inputs[::-1]):
        if program.ports[window] != Port("triplet", "0e", 1):
            continue
        product = flow.private(key, "mul")
        if product is None:
            continue
        for source, basis in (product.inputs, product.inputs[::-1]):
            gather = flow.private(source, "incoming")
            port = program.ports[basis]
            if gather is None or port.irrep != "0e" or port != program.ports[source]:
                continue
            # Reassociate only private, equal-width products so the weight
            # keeps its declared type. This can change rounding.
            weights = replace(weighted, inputs=(basis, window))
            options = dict(gather=gather.kind, reduce=op.kind)
            result = Op(op.outputs, "gather_weighted_sum", (weights.name, *gather.inputs), options)
            return Edit(result, producers=(weights,), group_by_rule=True)


def _rotate_before_map(op, flow, program):
    """Move an edge map to retained coefficients, preserving its parameter name."""
    layer = flow.private(op.inputs[0], "degree_gate", "so3_linear")
    if layer is None or len(layer.outputs) != 1:
        return None
    source, *extra = layer.inputs
    reduced = replace(program.ports[op.name], width=program.ports[source].width)
    kind = "local_degree_gate" if layer.kind == "degree_gate" else "local_so3_linear"
    options = {"name": layer.name}
    if kind == "local_so3_linear":
        options["width"] = program.ports[layer.name].width
        if isinstance(layer.literal, dict):
            options.update(layer.literal)
    return Edit(
        Op(op.outputs, kind, (layer.name, *extra), options),
        producers=(Op(layer.outputs, "rotate", (source,)),),
        retyped=((layer.name, reduced),),
    )


def _map_before_inverse(op, flow, program):
    # Inverse rescaling depends on degree, not channel. The scalar bias
    # occupies the invariant l=m=0 row in both coefficient layouts.
    inverse = flow.private(op.inputs[0], "rotate_inv")
    if inverse is None or len(op.outputs) != 1:
        return None
    local = replace(program.ports[inverse.inputs[0]], width=program.ports[op.name].width)
    options = op.literal if isinstance(op.literal, dict) else {"width": op.literal}
    return Edit(
        Op(op.outputs, "rotate_inv", (inverse.name,)),
        producers=(Op(inverse.outputs, "local_so3_linear", inverse.inputs, {"name": op.name, **options}),),
        retyped=((inverse.name, local),),
    )


def _weighted_inverse(op, flow, program):
    """Channel or scalar gates commute with an inverse on the coefficient axis."""
    product = flow.private(op.inputs[0], "mul")
    if product is None:
        return None
    gate, value = product.inputs
    inverse = flow.private(value, "rotate_inv")
    if inverse and program.ports[gate].width in (1, program.ports[value].width):
        return Edit(Op(op.outputs, "rotated_sum", (gate, *inverse.inputs)))


def _grid_after_concat(op, flow, program):
    """Project the concatenated coefficient channels once, using the same grid."""
    left, right = (flow.private(key, "s2_grid") for key in op.inputs)
    if left is None or right is None or left.literal != right.literal:
        return None
    # Move the concat directly before the projection. The original left
    # projector still owns its buffer when replaying this alternative.
    name = "_" + op.name
    port = replace(program.ports[left.inputs[0]], width=program.ports[op.name].width)
    return Edit(
        Op(
            op.outputs, "s2_grid", (name,), {**left.literal, "projector": left.literal.get("projector", left.name)}
        ),
        temporary=(Op((name,), "concat", left.inputs + right.inputs), port),
    )


def _factor_species_gates(op, flow, program):
    if op.literal["domain"] == "edge":
        return Edit(replace(op, kind="factor_species_gates"), group_by_rule=True)


def _spin_fft(op, flow, program):
    return Edit(replace(op, kind="spin_fft"), group_by_rule=True)


def _order_contraction(method):
    def match(op, flow, program):
        if program.sphere.mmax and "contraction" not in op.literal:
            return Edit(replace(op, literal={**op.literal, "contraction": method}))

    return match


def _contract_kernel(op, flow, program):
    replacement = contractions.from_op(op, program).specialize(op)
    if replacement is not None:
        # Try local kernel selection as a single pass. Enumerating every
        # subset of equivalent spellings crowds out graph-level alternatives.
        return Edit(replacement, group_by_rule=True)


def _share_outer(op, flow, program):
    """Reuse x ⊗ y for several xᵀ A y forms on exactly the same rows."""
    from .products import quadratic_forms

    forms = tuple(quadratic_forms(op, program))
    if not forms:
        return
    _, (x, _, y) = forms[0]
    if len(forms) > 1:
        # A composite keeps its private row domain. Let its lowering
        # materialize the dyad only for the lifetime of those terms.
        if not op.literal and all((a, b) == (x, y) for _, (a, _, b) in forms):
            return Edit(replace(op, literal=dict(shared_outer=True)), group_by_rule=True)
        return
    key = "_outer_" + op.name
    if key in program.ports:
        return
    terms = [
        Op((name,), "contract", (key, matrix), dict(equation="ijc,ijc->c"))
        for other in flow.ops if other.kind == "contract"
        for name, (a, matrix, b) in quadratic_forms(other, program)
        if (a, b) == (x, y)
    ]
    if len(terms) < 2 or terms[0].name != op.name:
        return
    # Insert immediately before the first form. The matrices themselves
    # may be produced later and are left at their original uses.
    result = program.ports[op.name]
    outer = Op((key,), "shared_outer", (x, y))
    port = Port(result.domain, "cartesian:2", result.width, 9)
    return Edit(terms[0], producers=tuple(terms[1:]), temporary=(outer, port), group_by_rule=True)


def _exchange_cg(op, flow, program):
    from .products import coupling, exchange

    if exchange(op, coupling(op, program.ports)):
        return Edit(replace(op, kind="exchange_cg"), group_by_rule=True)


def _shared_cg(op, flow, program):
    from .products import coupling, shared_pairs

    folded = op.kind == "exchange_cg"
    if shared_pairs(coupling(op, program.ports), folded=folded):
        options = dict(lmax=op.literal, exchange=folded)
        return Edit(replace(op, kind="shared_cg", literal=options), group_by_rule=True)


def _weighted_projection(method):
    def match(op, flow, program):
        from .products import coupling

        if program.ports[op.name].domain not in ("node", "edge", "triplet"):
            return
        product = coupling(op, program.ports)
        plan = product.projection(method, conditioning=product.conditioning(op, program))
        if plan is not None:
            return Edit(replace(op, kind=method, literal=dict(source=op.kind, **plan)), group_by_rule=True)

    return match


def _reduce_product(op, flow, program):
    """Fuse a private channel coupling and optional scalar envelope into a sum."""
    from .products import coupling

    product, scale = _private_product(op, flow, program, "irreps_tp", "irreps_channelwise", "irreps_fc")
    if product is None:
        return
    group = coupling(product, program.ports)
    if group.mode not in ("uvu", "uvw"):
        return
    plan = group.projection("reduce_" + group.mode)
    if plan is None:
        return
    inputs = product.inputs
    if scale:
        inputs += (scale.inputs[1],)
        # Scale the narrower angular operand. This avoids expanding a
        # shared u-by-v-by-w bank into one matrix per edge.
        plan["per_row"] += min(sum(plan["left"]), sum(plan["right"]))
    # Bound the temporary edge pack by the largest left term. For
    # shared full products we pool angular columns before mixing.
    pool_first = group.mode == "uvw" and group.weight == "shared"
    packed = [0] * len(group.left)
    pooled = 0
    for i, j, k in group.paths:
        target = group.output[k]
        packed[i] += target.dim
        pooled += group.left[i].mul * group.right[j].mul * target.ir.dim if pool_first else target.dim
    if not pool_first:
        plan["per_row"] += max(packed)
    opts = dict(owner=product.name, reduce=op.kind, window=scale is not None, pooled=pooled, **plan)
    return Edit(Op(op.outputs, "reduce_product", inputs, opts), group_by_rule=True)


def _factor_contraction(op, flow, program):
    replacement = contractions.factor(op, flow, program)
    if replacement is not None:
        return Edit(replacement, group_by_rule=True)


def _parallel_linear(op, flow, program):
    """Combine pure projections of one SSA value at the first use of that value.

    The frontend supplies the module binding. Consumers and projection widths
    stay independent, including when a projection is read more than once.
    """
    bindings = program.affine_paths
    if not bindings or op.name not in bindings or bindings[op.name][0] != op.kind:
        return None
    group = [
        other for other in flow.ops
        if other.inputs == op.inputs and other.name in bindings and bindings[other.name][0] == other.kind
        and (op.kind == "linear_no_bias") == (other.kind == "linear_no_bias")
    ]
    if len(group) < 2 or group[0] is not op:
        return None
    outputs = tuple(other.name for other in group)
    paths = tuple(bindings[other.name][1] for other in group)
    joint = Op(outputs, "parallel_linear", op.inputs, paths)
    return Edit(joint, group_by_rule=True, absorbed=outputs[1:])


def _compact_cloud_pairs(op, flow, program):
    # Only typed cloud programs with C3-masked updates, no dropout and
    # unchanged off-support memory can opt into dynamic compaction.
    if op.literal:
        return Edit(replace(op, kind="compact_cloud_pairs"), group_by_rule=True)


# Opt-in, measured alternatives. Keep static planning independent of the
# user's search budget and of data-dependent backend choices.
_UVU_SCHEDULES = ("project_uvu", "factor_uvu")
_PRODUCT_SCHEDULES = (*_UVU_SCHEDULES, "reduce_product")

ALGEBRA = (
    Rule("parallel_linear", (), _parallel_linear, True),
    Rule("compact_cloud_pairs", ("cloud_pairs",), _compact_cloud_pairs, True),
    Rule("gather_concat_projection", ("linear", "linear_no_bias"), _gather_concat_projection, True),
    Rule("triplet_projection", ("linear", "linear_no_bias"), _triplet_projection, True),
    Rule("bilinear_sum", tuple(_REDUCTIONS), _bilinear_sum, True, split_family=("bilinear_sum",)),
    Rule("factor_contraction", tuple(_REDUCTIONS), _factor_contraction, True),
    Rule("exchange_cg", ("sparse_cg",), _exchange_cg, node_subset=True),
    Rule("shared_cg", ("sparse_cg", "exchange_cg"), _shared_cg, node_subset=True),
    *(
        Rule(method, ("irreps_tp", "irreps_channelwise", "irreps_depthwise", "irreps_depthwise_shared"),
             _weighted_projection(method), split_family=_PRODUCT_SCHEDULES)
        for method in _UVU_SCHEDULES
    ),
    Rule("project_uvw", ("irreps_fc", "irreps_fc_rs"), _weighted_projection("project_uvw")),
    Rule("reduce_product", tuple(_REDUCTIONS), _reduce_product, True, split_family=_PRODUCT_SCHEDULES),
    Rule("share_outer", ("contract", "gaussian_overlap"), _share_outer, node_subset=True),
    Rule("windowed_triplet_sum", ("sum_triplets",), _windowed_triplet_sum, True),
    Rule("incidence_sum", ("sub",), _incidence_sum, True),
    Rule("dyad_sum", ("sum_receiver",), _dyad_sum, True),
    Rule("packed_moment_sum", ("sum_receiver",), _packed_moment_sum, True),
    Rule("symmetric_powers", ("cartesian_powers",), _symmetric_powers, True),
    Rule("power_density", ("power_norm",), _power_density, True),
    Rule("degree_modulate_sum", ("sum_receiver",), _degree_modulate_sum, True),
    Rule("scalar_tp_sum", ("sum_receiver",), _scalar_tp_sum, True),
    Rule("density_sum", ("sum_receiver",), _density_sum, True),
    Rule("gate_before_density", ("shell_gate",), _gate_before_density, True),
    Rule("weighted_channels_sum", ("sum_receiver",), _weighted_channels_sum, True),
    Rule("indexed_contraction", ("irreps_symmetric",), _indexed_contraction, True),
    Rule("paired_neighbor_sum", ("neighbor_value_sum",), _paired_neighbor_sum, True),
    Rule("neighbor_qk", ("mul",), _neighbor_qk, True),
    Rule("grid_after_concat", ("concat",), _grid_after_concat, True),
    Rule("prune_irreps_sum", ("irreps_weighted_sum",), _prune_irreps_sum, True),
    Rule("addcmul_transport_sum", ("transport_sum",), _addcmul_transport, True),
    Rule("scaled_transport_sum", ("sum_receiver",), _scaled_transport, True),
    Rule("rotate_before_map", ("rotate",), _rotate_before_map, True),
    Rule("map_before_inverse", ("so3_linear",), _map_before_inverse, True),
    Rule("weighted_inverse_sum", ("sum_receiver",), _weighted_inverse, True),
    Rule("factor_species_gates", ("species_gates",), _factor_species_gates, True),
    Rule("spin_fft", ("spin_convolution",), _spin_fft, True),
    *(
        Rule(f"so2_{method}", ("so2_linear",), _order_contraction(method), True)
        for method in ORDER_CONTRACTIONS
        if method != "auto"
    ),
)


# Phase and declaration order give the deterministic default plan. Search
# considers every applicable rule, including alternatives at the same root.
PHASES = (
    (
        Rule("contract_kernel", ("contract",), _contract_kernel),
        Rule("transport_sum", ("sum_receiver",), _transport),
        Rule("project_before_gather", ("linear", "linear_no_bias", "so3_linear", "irreps_affine"), _project),
    ),
    (
        Rule("gather_degree_rotate", ("rotate",), _radial_rotation, True),
        Rule("neighbor_degree_sum", ("sum_neighbors",), _neighbor_degree, True),
        Rule("activation_head_score", ("head_score",), _activation_score, True),
        Rule("sparse_head_dot", ("head_dot",), _head_dot),
        Rule("zonal_inverse", ("rotate_inv",), _zonal_inverse, True),
        Rule("rotated_sum", ("sum_receiver", "index_add_receiver"), _rotated_sum, True),
        Rule("rotate_before_weight", ("sum_receiver",), _rotate_first),
        Rule("sparse_weighted_sum", ("sum_receiver",), _sparse_sum),
        Rule("weighted_sum", ("sum_receiver",), _weighted_sum),
        Rule("irreps_weighted_sum", ("sum_receiver",), _irreps_weighted_sum, True),
    ),
    (
        Rule("gated_concat", ("gated_mlp", "species_mlp"), _packed_concat, True),
        Rule("species_projection", ("linear", "linear_no_bias", "radial_mlp"), _species_projection, True),
        Rule("endpoint_concat", ("linear", "linear_no_bias"), _packed_concat, True),
        Rule("factor_sum", tuple(_REDUCTIONS), _gated_reduction("factor_sum"), True),
        Rule("gather_weighted_sum", tuple(_REDUCTIONS), _gated_reduction("gather_weighted_sum"), True),
    ),
)


def matches(program: Program, fuse_edges: bool, *, algebra=False) -> Iterator[tuple[Rule, Edit]]:
    """Find legal one-step successors. Rebuild def-use after every edit."""
    flow = Dataflow(program.ops, program.returns)
    for rules in (*PHASES, ALGEBRA) if algebra else PHASES:
        for op in program.ops:
            for rule in rules:
                if (rule.roots and op.kind not in rule.roots) or (rule.edge_fusion and not fuse_edges):
                    continue
                edit = rule.match(op, flow, program)
                if edit is not None:
                    yield rule, edit
