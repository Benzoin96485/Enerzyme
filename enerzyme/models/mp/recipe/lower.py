"""Lower a checked program once. Forward passes execute ordinary PyTorch."""

from __future__ import annotations

import math
import operator

import torch
from torch import fx, nn

from ..equivariant.cg import wigner_3j
from ..dataflow import Dataflow
from ..nn.guards import statically_known_true
from ..nn.activation import ShiftedSoftplus, shifted_softplus
from ..nn.radial_projection import projection_key
from ..ops import gather_sender, scatter_mean, scatter_sum, segment_softmax
from ..ops.attention import sparse_weighted_sum
from ..ops.contraction import dot, packed_outer
from ..ops.gated_vector import gated_vector_message, gated_vector_sum
from ..ops.scatter import affine_scatter_sum, component_sum
from .ir import Program
from . import fragments


def _incidence_sum(transfer, incoming, outgoing, n):
    # Only the local accumulator is mutated. There is no reverse-edge
    # lookup and no second node buffer. Reassociation is opt-in.

    delta = scatter_sum(transfer, incoming, n)
    if statically_known_true(incoming.numel() == 0):
        return delta
    return delta.index_add_(0, outgoing.long(), transfer, alpha=-1)


def _transport_sum(vector, unit, a, b, i, j, n, *, training):
    if torch.compiler.is_compiling() and vector.device.type == "cpu" and vector.shape[1] > 3:
        return component_sum(gated_vector_message(vector, unit, a, b, j), i, n)
    return gated_vector_sum(vector, unit, a, b, i, j, n, training=training)


def _addcmul_transport_sum(vector, unit, a, b, i, j, n):
    directed = a.unsqueeze(1) * unit.unsqueeze(-1)
    message = torch.addcmul(directed, b.unsqueeze(1), gather_sender(vector, j))
    return component_sum(message, i, n)


class _Transport(nn.Module):
    def forward(self, vector, unit, a, b, i, j, n):
        return _transport_sum(vector, unit, a, b, i, j, n, training=self.training)


def _transport_reference(vector, unit, a, b, i, j, n):
    message = a.unsqueeze(1) * unit.unsqueeze(-1) + b.unsqueeze(1) * gather_sender(vector, j)
    return scatter_sum(message, i, n)


def _gated_sum(weights, values, index, source, size, factor, enabled=True, *, rowwise=False):
    # An empty scatter has no gradient edge. Multiplying that zero by a
    # node feature would instead produce a zero gradient on unused weights.
    # Factoring out a receiver table also requires one physical row per
    # output. A shared sender/receiver table stays global across cuts.
    if (
        not enabled
        or torch.compiler.is_compiling()
        or (factor and values.shape[0] != size)
        or not index.numel()
        or weights.dtype != values.dtype
        or weights.dtype not in (torch.float32, torch.float64)
    ):
        gate = weights.unsqueeze(1) if values.ndim == 3 else weights
        gathered = values.index_select(0, source) if rowwise else gather_sender(values, source)
        return scatter_sum(gate * gathered, index, size)
    if not factor:
        return sparse_weighted_sum(weights, values, index, source, size)
    total = scatter_sum(weights, index, size)
    return (total.unsqueeze(1) if values.ndim == 3 else total) * values


def _norm(x, eps):
    if eps == "l1":
        return x.abs().sum(dim=-2)
    return (dot(x, x, 1) + eps).sqrt()


class _Couple(nn.Module):
    """Channel-wise O(3) tensor product with orthonormal CG columns."""

    def __init__(self, left, right, degree):
        super().__init__()
        self.degree = degree
        cg = wigner_3j(left, right, degree, normalized=False, dtype=torch.float64)
        self.register_buffer("cg", cg, persistent=False)

    def forward(self, a, b):
        if a.ndim == 2:
            a = a.unsqueeze(1)
        if b.ndim == 2:
            b = b.unsqueeze(1)
        pair = a.unsqueeze(2) * b.unsqueeze(1)
        out = torch.einsum("eijc,ijk->ekc", pair, self.cg.to(pair))
        return out.squeeze(1) if self.degree == 0 else out


class _AxialLinear(nn.Module):
    """Same-degree edge-frame map, sharing each real channel map across ±m."""

    def __init__(self, degree, width, out):
        super().__init__()
        self.start, self.stop = degree**2, (degree + 1) ** 2
        self.register_buffer("order", torch.arange(-degree, degree + 1).abs(), persistent=False)
        self.weight = nn.Parameter(torch.empty(degree + 1, width, out))
        for w in self.weight.unbind():
            nn.init.xavier_uniform_(w)

    def forward(self, x, wigner):
        degree = slice(self.start, self.stop)
        matrix = wigner[:, degree, degree]
        local = torch.bmm(matrix, x)
        weights = self.weight.index_select(0, self.order)
        mixed = torch.einsum("emi,mio->emo", local, weights)
        return torch.bmm(matrix.transpose(1, 2), mixed)


def make_linear(width, output, bias, *, zero=False):
    gain = 1.0
    if isinstance(output, dict):
        if output.get("init") == "zero":
            layer = nn.Linear(width, output["width"])
            nn.init.zeros_(layer.weight)
            nn.init.constant_(layer.bias, output["bias"])
            return layer
        if output.get("init") == "identity":
            layer = nn.Linear(width, output["width"], bias=bias)
            nn.init.eye_(layer.weight)
            if bias:
                nn.init.zeros_(layer.bias)
            return layer
        if output.get("init") == "torch":
            layer = nn.Linear(width, output["width"], bias=bias)
            if "bias" in output:
                nn.init.constant_(layer.bias, output["bias"])
            return layer
        if output.get("init") == "he_orthogonal":
            from ...gemnet.layers import he_orthogonal_

            layer = nn.Linear(width, output["width"], bias=bias)
            he_orthogonal_(layer.weight)
            if bias:
                nn.init.zeros_(layer.bias)
            return layer
        gain, output = output["gain"], output["width"]
    layer = nn.Linear(width, output, bias=bias)
    if zero:
        nn.init.zeros_(layer.weight)
    else:
        nn.init.xavier_uniform_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def projection_owner(owner, fn, node):
    """Resolve only the registered module paths emitted for an affine read."""
    if node.op == "get_attr":
        return fn.get_submodule(node.target)
    if node.op == "placeholder" and node.target == "owner":
        return owner
    if node.op == "call_function" and node.target in (getattr, operator.getitem):
        parent, key = node.args
        return projection_owner(owner, fn, parent)._modules[str(key)]
    raise ValueError("Indirect projection owner.")


def _project_or_read(layer, rbf, cache, source):
    if cache is not None:
        projected = cache.get(projection_key(layer, source))
        if projected is not None:
            return projected
    return layer(rbf)


def affine_sums(program):
    """Private edge affines can be lowered together with their reduction."""
    flow = Dataflow(program.ops, program.returns)
    return {
        op.inputs[0]: op.kind
        for op in program.ops
        if op.kind in ("sum_receiver", "sum_sender") and flow.private(op.inputs[0], "linear")
    }


def _product_sums(program):
    """A private coupling may consume a private endpoint row directly."""
    from .rules import _private_product

    flow = Dataflow(program.ops, program.returns)
    products, sources, gates = {}, {}, {}
    for op in program.ops:
        if op.kind not in ("sum_receiver", "sum_sender"):
            continue
        src, scale = _private_product(op, flow, program, "irreps_tp", "irreps_channelwise")
        if src is None or len(src.inputs) != 3 or (src.kind == "irreps_channelwise" and src.literal["mode"] != "uvu"):
            continue
        if scale is not None:
            # Keep the product at its original call site. In particular a
            # gate derived from a later computation cannot move before it.
            gate = scale.inputs[1]
            if flow.last.get(gate, -1) >= flow.last[src.name]:
                continue
            products[scale.name] = op.kind
            gates[src.name] = gate
        products[src.name] = op.kind
        endpoint = flow.private(src.inputs[0], "sender", "receiver")
        if endpoint is not None:
            sources[endpoint.name] = endpoint.kind
    return products, sources, gates


def _affine_sum(layer, x, index, size, cache, source):
    if cache is not None and source is not None:
        return scatter_sum(_project_or_read(layer, x, cache, source), index, size)
    return affine_scatter_sum(layer, x, index, size)


# Additional paths consumed by bound operators, including in a subprogram.
IMPLICIT_BINDINGS = {kind: ("reshape",) for kind in ("irreps_symmetric", "irreps_symmetric_indexed")}
_LINEAR = ("linear", "linear_no_bias", "zero_linear", "zero_linear_no_bias")


def radial_names(program, optimize):
    if not optimize or program.cutoff is not None:
        return {}
    fields = {"rbf": "rbf"}
    fields.update(
        {
            k: "recipe_" + k
            for k in program.fixed_inputs
            if k in program.ports and program.ports[k].domain == "edge" and program.ports[k].irrep == "0e"
        }
    )
    return {
        "op_" + op.name: fields[op.inputs[0]]
        for op in program.ops
        # A projection moved across a triplet gather is absent in the
        # unmodified graph. Only group inputs common to all alternatives.
        if op.kind in _LINEAR and op.inputs[0] in fields and not op.name.startswith("_")
    }


_FUNCTIONAL = {
    "silu": torch.nn.functional.silu, "sigmoid": torch.sigmoid,
    "relu": torch.nn.functional.relu, "shifted_softplus": shifted_softplus,
}


def _prune_unused_views(graph):
    """Remove only unread tensor views, before recording the lowered graph."""
    removed = []
    for node in reversed(list(graph.nodes)):
        if node.users:
            continue
        if node.op == "call_method" and node.target in {"transpose", "unflatten"}:
            removed.append(node.target)
        elif (node.op == "call_function" and node.target is operator.getitem
              and isinstance(node.args[0], fx.Node) and node.args[0].target is torch.split
              and type(node.args[1]) is int):
            removed.append("split_item")
        else:
            continue
        graph.erase_node(node)
    return tuple(removed)


def lower(program: Program, extra_names, optimize, *, radial_only=False, fuse_edges=True, borrowed=False,
          bindings=None, radial_sources=None, functional_activations=False, emit_bound_module=None,
          return_degrees=False, prune_inputs=False, emit_bound_op=None, mapping_paths=(), prune_views=False,
          replay_owner=None, separate_receiver=False):
    # A preset can lend its own module tree instead of the op_* namespace.
    # Resolve paths on each call so assign=True loads and device moves work.
    used = set()
    borrowed = borrowed or bindings is not None
    graph, modules = fx.Graph(), nn.Module()
    owner = graph.placeholder("owner") if borrowed else None
    rbf, window = graph.placeholder("rbf"), graph.placeholder("window")
    x, v, extra, unit, i, j, n, incoming, outgoing, ne, sh, rotation = (
        None if radial_only else graph.placeholder(name)
        for name in ("x", "v", "extra", "unit", "i", "j", "n", "incoming", "outgoing", "ne", "sh", "rotation")
    )
    call = graph.call_function
    auxiliary = (graph.placeholder("source_z"), graph.placeholder("target_z"))
    auxiliary += (None, None) if radial_only else (graph.placeholder("wigner"), graph.placeholder("inverse"))
    molecular = {"euclidean_attention", "performer", "equilibrate_charge", "graph_softmax", "graph_drop_path"}
    if any(op.kind in molecular for op in program.ops):
        molecules = tuple(graph.placeholder(k) for k in ("positions", "batch", "num_graphs"))
        auxiliary += molecules
    if any(op.kind == "performer" for op in program.ops):
        auxiliary += (graph.placeholder("molecule_mask"),)
    # A receiver tile can reduce to local rows while reading the original
    # node table through both endpoints (including fused rotation gathers).
    read_i = graph.placeholder("read_i") if separate_receiver else i
    projections = radial_names(program, optimize)
    if radial_sources:
        # The projection cache is keyed by the actual pre-Core field.
        projections = {k: radial_sources.get(source, source) for k, source in projections.items()}
    cache = graph.placeholder("radial_cache", default_value=None) if projections else None
    # A private, optional topology input keeps the recipe's public ports and
    # indices identical in ordinary, split, replayed and restored FX graphs.
    nonself = None
    if program.cutoff is None and any(op.kind == "sum_other_receiver" for op in program.ops):
        nonself = graph.placeholder("nonself_rows", default_value=None)
    fragment_count = None
    if "fragment_position" not in extra_names and any(op.kind == "fragment_mean" for op in program.ops):
        fragment_count = graph.placeholder("fragment_count", default_value=None)
    values = {"x": x, "v": v, "rbf": rbf, "window": window}
    reads = {key for op in program.ops for key in op.inputs}.union(program.returns)
    if "direction" in reads:
        values["direction"] = graph.call_method("unsqueeze", (unit, -1))
    extra_names = tuple(extra_names)
    for idx, name in enumerate(extra_names):
        values[name] = call(operator.getitem, (extra, idx))
    gathers = {"sender": j, "receiver": read_i, "incoming": incoming, "outgoing": outgoing}
    sums = {"sum_sender": (j, n), "sum_receiver": (i, n), "sum_triplets": (outgoing, ne)}
    # Incoming-only triplet paths have no second endpoint gather to protect.
    # The column-wise CPU workaround changes second-derivative accumulation.
    rowwise_paths = not any(op.kind == "outgoing" or (isinstance(op.literal, dict)
                            and op.literal.get("gather") == "outgoing") for op in program.ops)
    reductions = affine_sums(program)
    channels = optimize and fuse_edges and emit_bound_op is None and emit_bound_module is None
    local_products = []
    products, sources, product_gates = _product_sums(program) if channels else ({}, {}, {})
    ports = program.ports
    # Share FX nodes for common prefixes, without caching live modules or
    # tensors across calls. A binding can name a layer, parameter or buffer.
    paths = {"": owner}

    def resolve(path):
        if path not in paths:
            parent, _, field = path.rpartition(".")
            layer = resolve(parent)
            if field.isdigit():
                index = field if parent in mapping_paths else int(field)
                paths[path] = call(operator.getitem, (layer, index))
            else:
                paths[path] = call(getattr, (layer, field))
        return paths[path]

    def native(label):
        if label not in bindings:
            raise ValueError(f"missing native binding for {label}")
        used.add(label)
        return resolve(bindings[label])

    for op in program.ops:
        kind, literal = op.kind, op.literal
        inputs = tuple(values[k] for k in op.inputs)
        if op.name in sources or (kind == "irreps_scale" and op.name in products):
            values[op.name] = inputs[0]
            continue
        if kind == "axial_product":
            inputs += (values["_axial_frame"],)
        if kind == "species_mlp":
            inputs = (inputs[0], values["_element_groups"], *inputs[1:])
        if kind in ("irreps_symmetric_indexed", "species_linear"):
            inputs += (values["_atomic_numbers"],)
        if kind == "species" and literal["endpoint"] == "node":
            inputs = (values["_atomic_numbers"],)
        args = [ports[k] for k in op.inputs]

        def module(factory, *nodes, name=None, attribute=False):
            # Optimizer temporaries start with "_" and keep the source parameter path.
            label = (name or op.name).lstrip("_")
            key = "op_" + label
            if not attribute and op.name in products:
                from ..equivariant.product_sum import product_sum

                tp = module(factory, name=name, attribute=True)
                source = gathers.get(sources.get(op.inputs[0]))
                python_index = bindings is not None and args[0].irrep.startswith("irreps:")
                options = {"python_index": python_index}
                if op.name in product_gates:
                    options["post_scale"] = values[product_gates[op.name]]
                return call(product_sum, (tp, *nodes, *sums[products[op.name]], source), options)
            if (not attribute and channels and (kind == "channel_product" or
                    kind == "irreps_channelwise" and literal["mode"] == "uuu")):
                from ..equivariant._grouped_product import shared_right
                from ..equivariant.product_sum import analytic_paths, channel_product
                from .products import coupling

                product = coupling(op, ports)
                simple = analytic_paths(product.left, product.right, product.output, product.paths)
                shared = (kind == "channel_product" and product.left.lmax >= 2)
                if simple or len(nodes) == 3 or (shared and borrowed):
                    tp = module(factory, name=name, attribute=True)
                    result = call(channel_product, (tp, *nodes))
                    result.meta["analytic_uuu"] = bool(simple)
                    result.meta["polynomial_uuu"] = args[0].domain
                    if shared:
                        result.meta["packed_cg"] = args[0].domain
                        result.meta["cg_widths"] = tuple(
                            sum(ir.dim for _, ir in axis) for axis in (product.left, product.output)
                        )
                    elif not simple and shared_right(product.left, product.right, product.output, product.paths):
                        result.meta["grouped_uuu"] = True
                    local_products.append(result)
                    return result
            if borrowed:
                layer = resolve(key) if bindings is None else native(label)
                if not attribute and emit_bound_module is not None:
                    result = emit_bound_module(graph, op, layer, nodes, owner)
                    if result is not None:
                        return result
                return layer if attribute else graph.call_method("__call__", (layer, *nodes))
            if not (kind in ("tempered", "layer_norm") and isinstance(literal, dict)
                    and "share" in literal and hasattr(modules, key)):
                # Inspection regenerates the wiring without reinitializing
                # weights, advancing RNG state or replacing live modules.
                modules.add_module(key, factory() if replay_owner is None else replay_owner.get_submodule(key))
            return graph.get_attr(key) if attribute else graph.call_module(key, nodes)

        if bindings is not None and emit_bound_op is not None:
            # A live state can have a different physical representation
            # from the real-valued ports of the exported program.
            bound = emit_bound_op(graph, op, inputs, values, native, owner)
            if bound is not None:
                if len(op.outputs) == 1:
                    values[op.name] = bound
                else:
                    values.update(zip(op.outputs, bound, strict=True))
                continue
        if kind in ("project_uvu", "factor_uvu", "project_uvw", "reduce_product"):
            from ..equivariant.weighted_product import weighted_product
            from .irreps import _flatten

            if not borrowed:
                raise ValueError("weighted projection requires a live parameter owner")
            layer = module(None, name=literal.get("owner"), attribute=True)
            left, right = (_flatten(graph, value, port) for value, port in zip(inputs[:2], args))
            weights = None if literal["shared"] else inputs[2]
            options = {}
            if literal.get("conditioning") == "species":
                options["species"] = values["_atomic_numbers"]
            if kind == "reduce_product":
                options["index"], options["size"] = sums[literal["reduce"]]
                if literal["window"]:
                    options["window"] = inputs[-1]
            values[op.name] = call(weighted_product, (layer, left, right, weights, literal), options)
            continue
        if bindings is not None and "_stf" in extra_names and kind in ("stf_apply", "stf_outer", "stf_trace_cube"):
            from .stf import product

            values[op.name] = call(product, (values["_stf"], kind, args[0].width == 1, *inputs))
            continue
        if bindings is not None and kind in ("degree_gate", "local_degree_gate", "gather_degree_rotate"):
            from .bind_so2 import emit_gate

            values[op.name] = emit_gate(graph, op, inputs, native, owner, auxiliary[2], read_i, j, program.sphere)
            continue
        if bindings is not None and kind in ("shell_filter", "shell_mix", "shell_gate", "shell_scale", "shell_decay"):
            from .density import emit_bound

            values[op.name] = emit_bound(graph, native, op, inputs)
            continue
        if bindings is not None and kind in ("irreps_symmetric", "irreps_symmetric_indexed"):
            # The preset exposes the channel reshape separately, whereas a
            # standalone product owns both modules.
            shaped = graph.call_method("__call__", (native("reshape"), inputs[0]))
            values[op.name] = graph.call_method("__call__", (native(op.name), shaped, *inputs[1:]))
            continue
        if bindings is not None and kind == "divide" and op.name in bindings:
            # Bound convolutions lend the parameter directly and handle empty graphs in the block.
            values[op.name] = call(operator.truediv, (*inputs, native(op.name)))
            continue
        if bindings is not None and kind == "scale" and op.name in bindings:
            scale = graph.call_method("to", (native(op.name), inputs[0]))
            values[op.name] = call(operator.mul, (*inputs, scale))
            continue
        if bindings is not None and kind == "head_linear":
            from .lower_v2 import head_linear

            # A native attention block registers a bare parameter per projection.
            values[op.name] = call(head_linear, (*inputs, native(op.name)))
            continue
        if bindings is not None and kind == "sphc_gate":
            from ..equivariant.sph.l0_contraction import repeat_degree_weights

            repeats = native(op.name)
            gates = call(repeat_degree_weights, (inputs[1], literal, repeats, args[0].width))
            values[op.name] = call(operator.mul, (inputs[0], gates))
            continue
        if bindings is not None and kind == "bilinear":
            from .line import bound_bilinear

            values[op.name] = call(bound_bilinear, (*inputs, native(op.name)))
            continue
        if bindings is not None and kind == "euclidean_attention":
            # The preset owns both the projections and the grid. A native
            # autocast forward chooses the grid dtype from the unprojected x.
            layer = native(op.name)
            values[op.name] = graph.call_method("_aggregate", (layer, *inputs, *molecules), {"reference": x})
            continue
        if functional_activations and kind in _FUNCTIONAL and not (bindings and op.name in bindings):
            # Some native modules apply activations without registering a submodule.
            values[op.name] = call(_FUNCTIONAL[kind], inputs)
            continue
        if kind == "parallel_linear":
            from ..nn.radial_projection import parallel_linear

            # Search variants borrow the original graph's modules. Resolve
            # every path at call time to keep checkpoint loading live.
            if not borrowed:
                raise ValueError("parallel_linear requires a live parameter owner")
            if bindings is not None:
                used.update(op.outputs)
            projected = call(parallel_linear, (*inputs, *(resolve(path) for path in literal)))
            for index, name in enumerate(op.outputs):
                values[name] = call(operator.getitem, (projected, index))
            continue
        if kind == "head_split":
            # Interleaved values are packed [head, part, channel]. A
            # contiguous split of the full projection would mix heads.
            packed = graph.call_method("unflatten", (inputs[0], -1, literal))
            parts = call(torch.unbind, (packed, -2))
            for index, name in enumerate(op.outputs):
                part = call(operator.getitem, (parts, index))
                values[name] = graph.call_method("flatten", (part, -2))
                values[name].meta["head_slice"] = (literal[0], literal[2])
            continue
        if kind in ("split", "split_widths"):
            sizes = literal if kind == "split_widths" else ports[op.name].width
            parts = call(torch.split, (inputs[0], sizes, -1))
            for index, name in enumerate(op.outputs):
                values[name] = call(operator.getitem, (parts, index))
            continue
        if kind in _LINEAR:

            def linear():
                return make_linear(
                    args[0].width, literal, not kind.endswith("_no_bias"), zero=kind.startswith("zero_")
                )

            source = projections.get("op_" + op.name)
            if op.name in reductions:
                target = sums[reductions[op.name]]
                out = call(_affine_sum, (module(linear, attribute=True), *inputs, *target, cache, source))
            elif source:
                out = call(_project_or_read, (module(linear, attribute=True), *inputs, cache, source))
            else:
                out = module(linear, *inputs)
        elif kind == "triplet_projection":
            from ..nn.gather_projection import triplet_projection

            width = sum(a.width for a in args)
            layer = module(lambda: make_linear(width, literal["linear"], literal["bias"]), attribute=True)
            rows = tuple(gathers[k] if k else None for k in literal["gathers"])
            out = call(triplet_projection, (layer, inputs, rows))
        elif kind == "gather_concat_projection":
            from ..nn.gather_projection import gather_concat_projection
            from .biknn import source_indices

            width = args[0].width + args[1].width
            layer = module(lambda: make_linear(width, literal["linear"], literal["bias"]), attribute=True)
            indices = {None: None, "sender": j, "receiver": i}
            if len(inputs) == 3:
                indices["slot_gather"] = call(source_indices, (inputs[2],))
            rows = tuple(indices[k] for k in literal["gathers"])
            out = call(gather_concat_projection, (layer, *inputs[:2], *rows))
        elif kind == "edge_reverse":
            out = graph.call_method("index_select", (*inputs, 0, values["_reverse"]))
        elif kind in fragments.INDEX:
            out = fragments.emit(
                graph, kind, inputs, values[fragments.INDEX[kind]], n, values.get("fragment_position"), fragment_count,
            )
        elif kind == "exp_normal":
            out = module(lambda: fragments.ExpNormal(**literal), *inputs)
        elif kind == "axial_linear":
            out = module(lambda: _AxialLinear(args[0].degree, args[0].width, literal), *inputs, rotation)
        elif kind in ("irreps_harmonics", "irreps_so3_harmonics"):
            out = call(operator.getitem, (sh, (slice(None), slice(0, (literal + 1) ** 2))))
        elif kind in ("harmonics", "unit_harmonics"):
            block = call(operator.getitem, (sh, (slice(None), slice(literal**2, (literal + 1) ** 2))))
            if kind == "unit_harmonics":
                block = call(operator.truediv, (block, math.sqrt(2 * literal + 1)))
            out = graph.call_method("unsqueeze", (block, -1))
        elif kind == "couple":
            out = module(lambda: _Couple(args[0].degree, args[1].degree, literal), *inputs)
        elif kind in ("silu", "shifted_softplus"):
            out = module(nn.SiLU if kind == "silu" else ShiftedSoftplus, *inputs)
        elif kind == "incoming" and rowwise_paths:
            out = graph.call_method("index_select", (inputs[0], 0, incoming))
        elif bindings is not None and kind in ("sender", "receiver") and args[0].irrep.startswith("irreps:"):
            out = call(operator.getitem, (inputs[0], gathers[kind]))
        elif kind in gathers:
            out = call(gather_sender, (*inputs, gathers[kind]))
        elif kind == "incidence_sum":
            ends = (j, i) if literal == "sum_sender" else (i, j)
            out = call(_incidence_sum, (*inputs, *ends, n))
        elif kind in sums:
            components = args[0].irrep == "sphere" or args[0].irrep.startswith("polynomial:")
            reducer = component_sum if components else scatter_sum
            fused = op.inputs[0] in reductions or op.inputs[0] in products
            out = inputs[0] if fused else call(reducer, (*inputs, *sums[kind]))
        elif kind in ("factor_sum", "gather_weighted_sum"):
            target, count = sums[literal["reduce"]]
            gather = literal["gather"]
            out = call(_gated_sum, (*inputs, target, gathers[gather], count, kind == "factor_sum"),
                       {"rowwise": True} if gather == "incoming" and rowwise_paths else {})
        elif kind == "shared_outer":
            out = call(packed_outer, inputs)
        elif kind == "component_head_dot":
            from ..ops.contraction import component_head_dot

            out = call(component_head_dot, (*inputs, literal))
        elif kind in ("contract", "factored_contraction"):
            from . import contractions

            if kind == "contract":
                out = contractions.emit(graph, op, inputs, args)
            else:
                out = contractions.emit_factored(graph, op, inputs, args, sums)
        elif kind == "bilinear_sum":
            from .line import _Bilinear, bilinear_sum

            layer = module(lambda: _Bilinear(*literal["shape"]), attribute=True, name=literal["name"])
            out = call(bilinear_sum, (layer, *inputs, *sums[literal["reduce"]]))
        elif kind == "mean_receiver":
            out = call(scatter_mean, (*inputs, i, n))
        elif kind == "softmax_receiver":
            out = call(segment_softmax, (*inputs, i, n), literal or {})
        elif kind == "mul":
            gate, features = inputs
            if args[0].irrep == "0e" and (args[1].coefficients is not None or args[1].degree):
                gate = graph.call_method("unsqueeze", (gate, 1))
            out = call(operator.mul, (gate, features))
        elif kind == "add":
            out = call(operator.add, inputs)
        elif kind == "dot":
            out = call(dot, (*inputs, 1))
        elif kind == "norm":
            out = call(_norm, (*inputs, literal))
        elif kind in ("concat", "concat_many"):
            out = call(torch.cat, (inputs, -1))
        elif kind == "addcmul_transport_sum":
            out = call(_addcmul_transport_sum, (inputs[0], unit, inputs[1], inputs[2], i, j, n))
        elif kind in ("transport_sum", "scaled_transport_sum"):
            axis = unit if len(inputs) == 3 else graph.call_method("squeeze", (inputs[3], -1))
            nodes = (inputs[0], axis, inputs[1], inputs[2], i, j, n)
            if bindings is not None or (borrowed and len(inputs) == 4):
                # Neither a preset nor a search-only contraction owns a transport module.
                training = call(getattr, (owner, "training"))
                out = call(_transport_sum, nodes, {"training": training})
            else:
                out = module(_Transport, *nodes) if optimize else call(_transport_reference, nodes)
            out.meta["vector_shape"] = args[0].shape
            if kind == "scaled_transport_sum":
                out = call(operator.mul, (out, literal))
        else:
            from .lower_v2 import emit

            if kind == "sum_other_receiver" and nonself is not None:
                inputs = (*inputs, nonself)
            out = emit(
                graph,
                module,
                op,
                inputs,
                args,
                program.sphere,
                optimize,
                read_i if kind in ("sparse_head_dot", "gather_degree_rotate") else i,
                j,
                n,
                *auxiliary,
                fuse_edges=fuse_edges,
            )
            if len(op.outputs) > 1:
                values.update(zip(op.outputs, out))
                continue
        if kind == "rejection_inner":
            out.meta["vector_shape"] = args[0].shape
        if kind == "weighted_channels" and out.op == "call_method" and out.target == "__call__":
            out.meta["weighted_channels"] = True
        if kind in ("weighted_channels", "degree_modulate"):
            from ..ops._weighted_lift import supported
            from .irreps import _layout

            basis = args[0] if kind == "weighted_channels" else args[2]
            width = literal if kind == "weighted_channels" else args[1].width
            widths = tuple(ir.dim for _, ir in _layout(basis))
            if supported(widths, width) and (kind == "degree_modulate" or args[1].width != width):
                out.meta["lift_domain"] = basis.domain
        values[op.name] = out
    if return_degrees:
        from .ladder import _dimensions, _unpack

        # Native taps consume degree lists. Avoid packing them purely for
        # transport, which can turn absent parameter gradients into zeros.
        graph.output(tuple(_unpack(graph, values[k], *_dimensions(ports[k])) for k in program.returns))
    else:
        graph.output(tuple(values[key] for key in program.returns))
    # After wiring all taps, a private right gather can stay inside a
    # channel product. Keep Python indexing distinct from index_select.
    for product in local_products:
        right = product.args[2]
        if (right.op == "call_function" and right.target in (operator.getitem, gather_sender)
                # FX counts users, not occurrences. A self-product can
                # still read this gather as its left operand.
                and len(right.users) == 1 and sum(arg is right for arg in product.args) == 1
                and right.args[1] in (read_i, j)):
            source, rows = right.args
            product.args = (*product.args[:2], source, *product.args[3:])
            product.kwargs = dict(right_index=rows, python_index=right.target is operator.getitem)
            if product.meta.get("packed_cg") == "edge":
                product.meta["indexed_cg"] = "receiver" if rows is read_i else "sender"
            graph.erase_node(right)
    if any(op.kind in ("degree_mix", "sparse_cg", "exchange_cg", "shared_cg") for op in program.ops):
        from .ladder import trim_unused_packs

        trim_unused_packs(graph)
    if bindings is not None:
        if used != bindings.keys():
            raise ValueError(f"unused native bindings {sorted(bindings.keys() - used)}")
    if bindings is not None or prune_inputs:
        for node in list(graph.nodes):
            if node.op == "placeholder" and not node.users:
                graph.erase_node(node)
    # FX reconstructs saved graphs by tracing the generated Python. Keep
    # Enerzyme calls opaque so a Proxy never becomes a cache or hook guard.
    for node in graph.nodes:
        if node.op == "call_function" and getattr(node.target, "__module__", "").startswith("enerzyme."):
            node.meta["is_wrapped"] = True
    removed = _prune_unused_views(graph) if prune_views else ()
    graph.lint()
    fn = fx.GraphModule(modules, graph)
    fn.meta["enerzyme_extra_inputs"] = extra_names
    if bindings is not None:
        # Retain the actual typed target and borrowed paths. Re-running plan()
        # on the template can select different rewrites or stage boundaries.
        fn.meta["enerzyme_bound_ir"] = (program, dict(bindings), fn.code)
        if removed:
            fn.meta["enerzyme_unused_views"] = removed
    return fn
