"""Build a typed product ladder with optional messages between ACE layers."""

import torch

from ..block import BlockState
from ..equivariant.degree_blocks import pack_features
from .bind import _fn, _instrumented, _sender_indices, _template, bind_interactions, with_neighbor_scale
from .lower import lower


def _join(ops, label, kind, terms):
    result = terms[0]
    for i, other in enumerate(terms[1:], 1):
        key = label if i == len(terms) - 1 else f"{label}_{i}"
        ops.append([key, kind, result, other])
        result = key
    return result


def _degrees(ops, source, lmax):
    if not lmax:
        return [source]
    terms = [f"{source}_l{degree}" for degree in range(lmax + 1)]
    ops.append([terms, "irreps_unpack", source])
    return terms


def _indicator(ops, prefix, paths, indicator, orders):
    """Gather every contributing order separately for each outgoing degree."""
    fields = []
    for degree, species in enumerate(indicator.species):
        key = f"{prefix}l{degree}"
        sources = [terms[degree] for terms in orders if degree < len(terms)]
        joined = _join(ops, key + "_orders", "concat", sources)
        hidden, field = key + "_hidden", key + "_field"
        ops.extend([
            [hidden, "species_linear", joined, dict(elements=species.n_species, width=indicator.hidden, bias=degree == 0)],
            [field, "linear_no_bias", hidden, dict(width=indicator.channels_out, init="torch")],
        ])
        paths[hidden] = f"indicator.species.{degree}"
        paths[field] = f"indicator.project.{degree}"
        fields.append(field)
    return _join(ops, prefix + "indicator", "irreps_pack", fields)


def _atomic(ops, prefix, paths, block, radial, incoming, average):
    def emit(label, kind, *args):
        label = prefix + label
        ops.append([label, kind, *args])
        return label

    chemical = emit("chemical", "linear_no_bias", "x", dict(width=block.n_rad, init="torch"))
    paths[chemical] = "atomic.embed"
    neighbor = emit("neighbor", "sender", chemical)
    sh = emit("harmonics", "irreps_harmonics", block.lmax)
    message = emit("message", "degree_modulate", radial, neighbor, sh)
    pooled = emit("pooled", "sum_receiver", message)
    if incoming is None:
        return emit("atomic", "divide", pooled, average)

    # The second branch couples the same radial and angular basis to the
    # incoming equivariant message, without the scalar chemical gate.
    scalar = emit("scalar", "divide", pooled, average)
    ones = emit("unit_gate", "ones_like", neighbor)
    basis = emit("basis", "degree_modulate", radial, ones, sh)
    field = emit("field", "sender", incoming)
    coupled = emit("coupled", "sparse_cg", basis, field, block.lmax)
    paths[coupled] = "atomic.edge_product"
    summed = emit("summed", "sum_receiver", coupled)
    scaled = emit("scaled", "divide", summed, average)
    parts = zip(_degrees(ops, scalar, block.lmax), _degrees(ops, scaled, block.lmax))
    joined = [emit(f"combined{degree}", "concat", a, b) for degree, (a, b) in enumerate(parts)]
    combined = _join(ops, prefix + "combined", "irreps_pack", joined)
    result = emit("atomic", "degree_mix", combined, dict(width=block.n_rad, normalize=False))
    paths[result] = "atomic.combine"
    return result


def _products(ops, prefix, paths, block, atomic):
    ladder = block.ladder
    orders = [atomic]

    def mix(name, source):
        layer = getattr(ladder, name)
        options = dict(width=layer.channels_out, lmax=layer.lmax, epsilon=layer.epsilon)
        ops.append([prefix + name, "degree_mix", source, options])
        paths[prefix + name] = "ladder." + name
        return prefix + name

    for name, order in zip(("pair", "triple", "quad"), block.orders[1:]):
        if name == "triple":
            left = mix("mix_triple_left", orders[1])
            right = mix("mix_triple_right", atomic)
        else:
            left = right = mix("mix_" + name, atomic if name == "pair" else orders[1])
        ops.append([prefix + name, "sparse_cg", left, right, order.lmax])
        paths[prefix + name] = "ladder.prod_" + name
        orders.append(prefix + name)
    return orders


def bind(core, cutoff, name):
    spec = _template(name)
    spec.update(channels=core.dim_embedding, num_rbf=core.num_rbf, cutoff=core.cutoff_sr)
    spec["state"]["densities"]["width"] = core.n_densities
    ops, columns, ports, bindings = [], [], {}, {}
    spec["blocks"]["products"]["ops"] = ops
    average = float(core.embed.avg_n_neigh)
    radial = ["rbf"]
    if len(core.blocks) > 1:
        radial = [f"radial{i}" for i in range(len(core.blocks))]
        ops.append([radial, "split_widths", "rbf", [b.radial_width for b in core.blocks]])

    incoming = None
    for i, block in enumerate(core.blocks):
        key = f"layer{i}"
        prefix = f"{key}_" if len(core.blocks) > 1 else ""
        paths = bindings[key] = {}
        atomic = _atomic(ops, prefix, paths, block, radial[i], incoming, average)
        orders = _products(ops, prefix, paths, block, atomic)
        inputs = [] if incoming is None else [incoming]
        if block.indicator is not None:
            terms = [_degrees(ops, label, order.lmax) for label, order in zip(orders, block.orders)]
            incoming = _indicator(ops, prefix, paths, block.indicator, terms)
            columns.extend(parts[0] for parts in terms)
            orders.append(incoming)
        else:
            for j, label in enumerate(orders, 1):
                key_out = f"{prefix}order{j}"
                ops.append([key_out, "degree_scalars", label])
                columns.append(key_out)
        ports[key] = inputs, orders

    invariants = _join(ops, "invariants", "concat", columns)
    ops.append(["projected", "species_linear", invariants,
                dict(elements=core.max_Za + 1, width=core.n_densities, bias=True)])
    bind_interactions(core, name, spec, ports, bindings, seed=dict(neighbor_scale="avg_n_neigh"),
                      head=dict(projected="density.linear"), interaction_program="products",
                      boundary=dict(neighbor_scale="divide"))
    # Splitting the CPU coordinate derivative is faster for the tested
    # product ladders. Keep the native CPU path and the CUDA override.
    core._joint_cuda_force_inference = True


def lower_block(program, inputs, paths):
    program = with_neighbor_scale(program, "divide")
    extra = (*inputs, "_neighbor_scale")
    if any(op.kind == "species_linear" for op in program.ops):
        extra += ("_atomic_numbers",)
    return lower(program, extra, True, bindings=paths, return_degrees=True)


def step(block, state, ctx):
    if not ctx.num_edges or torch.is_autocast_enabled(ctx.rbf.device.type):
        return None
    if _instrumented(block.atomic, block.ladder) or (
        block.indicator is not None and _instrumented(block.indicator, block.indicator.species, block.indicator.project)
    ):
        return None
    harmonics, scale, species = state.edge
    extra = () if state.equi is None else (pack_features(state.equi),)
    extra += (scale,) if block.indicator is None else (scale, species)
    values = _fn(block, ctx)(
        block, x=state.scalar, rbf=ctx.rbf, sh=harmonics, extra=extra,
        i=ctx.receiver, j=_sender_indices(ctx), n=ctx.num_nodes,
    )
    orders = list(values)
    outgoing = None if block.indicator is None else orders.pop()
    return BlockState(state.scalar, outgoing, state.edge, {"orders": orders})
