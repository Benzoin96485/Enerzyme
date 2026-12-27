"""Local optimizations for frozen FX blocks with fixed or per-call receiver graphs.

The inputs to the pass are ordinary FX calls and graph operands. A frontend
can expose additional sparse operations by emitting the same calls. No recipe
template, preset name, channel count or instruction order is required.
"""

import operator
from collections import defaultdict
from functools import partial

import torch
from torch import fx, nn

from ..nn.guards import can_inline, frozen_state as _row_state
from ..ops.attention import head_dot, sparse_head_dot, sparse_weighted_sum
from ..ops.cartesian_messages import _harmonic
from ..ops.csr import FrozenCSR
from ..ops.scatter import gather_sender, scatter_sum
from .cubic import FrozenCubic, _plan, _shared_original, pack_cubics, prepare_frozen_products


class FrozenProjection(nn.Module):
    """One matrix multiply for independent affine maps of a common value."""

    def __init__(self, layers):
        super().__init__()
        if any(type(m) is not nn.Linear or not can_inline(m) for m in layers):
            raise ValueError("frozen projections require uninstrumented nn.Linear layers")
        self.widths = tuple(m.out_features for m in layers)
        weight = torch.cat([m.weight for m in layers]).T.contiguous()
        bias = None
        if any(m.bias is not None for m in layers):
            bias = torch.cat(
                [
                    m.bias if m.bias is not None else weight.new_zeros(m.out_features)
                    for m in layers
                ]
            )
        self.register_buffer("weight", weight, persistent=False)
        self.register_buffer("bias", bias, persistent=False)

    def project(self, x):
        if x.ndim == 2 and self.bias is not None:
            return torch.addmm(self.bias, x, self.weight)
        return torch.nn.functional.linear(x, self.weight.T, self.bias)

    def forward(self, x):
        return self.project(x).split(self.widths, -1)


def _reject_reload(*args):
    raise ValueError("load weights into the original model and rebuild the snapshot")


def _read_only_projections(model):
    # Nonpersistent packs cannot be restored by copying a state dict.
    # Reject before any partial load, without polling weights on each step.
    if any(isinstance(m, (FrozenProjection, FrozenCubic)) for m in model.modules()):
        for m in model.modules():
            if (m is model or isinstance(m, (fx.GraphModule, nn.Linear, FrozenCubic))
                    or vars(m).get("_shared_program") is not None):
                m.register_load_state_dict_pre_hook(_reject_reload)
    return model


def _bound_layer(owner, node):
    """Resolve only registered submodules in a borrowed FX argument."""
    path = []
    while node.op == "call_function" and node.target is getattr and len(node.args) == 2:
        node, field = node.args
        path.append(field)
    if node.op == "placeholder" and node.target == "owner":
        layer = owner
        for field in reversed(path):
            layer = layer._modules.get(field)
            if layer is None:
                return None
        return layer
    return None


def _residual_cubics(fn, owner):
    """base + P(x,x) + Q(P(x,x),x) on a live, borrowed pair of modules."""
    if owner is None:
        return
    graph = fn.graph
    nodes = list(graph.nodes)
    # Stay within one straight-line expression. No intervening calls, no
    # other uses of either intermediate or module, no moved live reads.
    get = ("call_function", operator.getitem)
    call = ("call_method", "__call__")
    add = ("call_function", operator.add)
    for i, out in enumerate(nodes):
        if i < 5 or (out.op, out.target) != add or not out.users:
            continue
        group = nodes[i - 5:i + 1]
        if (tuple((n.op, n.target) for n in group) != (get, call, add, get, call, add)
                or any(n.kwargs for n in group) or any(set(n.users).difference(group) for n in group[:-1])):
            continue
        a, p, mid, b, q, out = group
        if (len(p.args) != 3 or len(mid.args) != 2
                or any(len(n.args) != 2 or type(n.args[1]) is not int for n in (a, b))):
            continue
        products, x, base = a.args[0], p.args[1], mid.args[0]
        if (not all(isinstance(v, fx.Node) and v not in group for v in (products, x, base))
                or a.args != (products, 0) or p.args != (a, x, x) or mid.args != (base, p)
                or b.args != (products, 1) or q.args != (b, p, x) or out.args != (mid, q)):
            continue
        layers = _bound_layer(owner, products)
        if type(layers) is not nn.ModuleList or len(layers) != 2:
            continue
        plan = _plan(*layers, residual=True)
        if plan is not None:
            name = "_cubic_" + out.name
            while hasattr(fn, name):
                name += "_"
            fn.add_module(name, plan)
            with graph.inserting_before(out):
                out.replace_all_uses_with(graph.call_module(name, (x, products, base)))
            for n in reversed(group):
                graph.erase_node(n)
            yield "residual_cubic", products.name


def _linear_calls(fn, owner):
    """Group by the actual input definition, never by widths alone."""
    groups = defaultdict(list)
    for node in fn.graph.nodes:
        if node.kwargs or not node.users:
            continue
        if node.op == "call_module" and len(node.args) == 1:
            layer = fn.get_submodule(node.target)
        elif node.op == "call_method" and len(node.args) == 2 and owner is not None:
            receiver = node.args[0]
            if node.target == "__call__":
                layer = _bound_layer(owner, receiver)
            elif receiver.op == "placeholder" and receiver.target == "owner":
                layer = owner._modules.get(node.target)
            else:
                continue
        else:
            continue
        if (
            type(layer) is not nn.Linear
            or not can_inline(layer)
            or layer.weight.ndim != 2
        ):
            continue
        w = layer.weight
        key = (node.args[-1], layer.in_features, w.dtype, w.device)
        groups[key].append((node, layer))
    return groups


def _pack(fn, owner):
    packed = []
    graph = fn.graph
    for group in _linear_calls(fn, owner).values():
        if len(group) < 2:
            continue
        nodes, layers = zip(*group)
        # A previous group may already have replaced the original source.
        source = nodes[0].args[-1]
        name = f"_parallel_linear_{len(packed)}"
        while hasattr(fn, name):
            name += "_"
        fn.add_module(name, FrozenProjection(layers))
        with graph.inserting_before(nodes[0]):
            output = graph.call_module(name, (source,))
            for index, node in enumerate(nodes):
                part = graph.call_function(operator.getitem, (output, index))
                node.replace_all_uses_with(part)
        packed.append(
            (
                "parallel_linear",
                tuple(
                    node.args[0].args[1] if node.target == "__call__" else node.target
                    for node in nodes
                ),
            )
        )
        for node in nodes:
            graph.erase_node(node)
    return packed


class _Sparse(nn.Module):
    """Check the live topology, including newly indexed cutoff lists.

    An exact comparison is shared across blocks and only needed for fresh
    tensor objects. CUDA graph recording needs the fixed tensors themselves.
    """

    def __init__(self, layout):
        super().__init__()
        self.layout = layout
        self.versions = (layout.i._version, layout.j._version)
        self.checked = [None, None]

    @classmethod
    @torch.inference_mode(False)
    def from_indices(cls, i, j, size, *, triton=False):
        # Never retain the caller's potentially refillable index buffers.
        return cls(FrozenCSR(i.clone(), j.clone(), size, triton=triton, allow_unsorted=True))

    def _same(self, index, axis):
        fixed = (self.layout.i, self.layout.j)[axis]
        if fixed._version != self.versions[axis]:
            return False
        if index is fixed:
            return True
        if (
            index.shape != fixed.shape
            or index.device != fixed.device
            or index.is_inference()
            or (index.is_cuda and torch.cuda.is_current_stream_capturing())
        ):
            return False
        previous = self.checked[axis]
        if (
            previous is not None
            and index is previous[0]
            and index._version == previous[1]
        ):
            return previous[2]
        same = torch.equal(index, fixed)
        self.checked[axis] = index, index._version, same
        return same

    def _supports(self, *fields):
        return self.layout.backend is None or all(
            t.dtype == torch.float32 for t in fields
        )

    def head_dot(self, query, key, i, j, heads, features=None):
        g = self.layout
        if (
            query.size(0) == g.size
            and key.shape == query.shape
            and self._same(i, 0)
            and self._same(j, 1)
            and self._supports(query, key)
            and (features is None or self._supports(features))
        ):
            return g.head_dot(query, key, heads, features=features)
        if features is not None:
            return head_dot(
                gather_sender(query, i) * gather_sender(key, j), features, heads
            )
        return sparse_head_dot(query, key, i, j, heads)

    def sum(self, values, i, size):
        g = self.layout
        if (
            size != g.size
            or not self._same(i, 0)
            or not self._supports(values)
            or not len(i)
        ):
            return scatter_sum(values, i, size)
        return g.sum(values)

    def weighted_sum(self, weights, values, i, j, size):
        g = self.layout
        if (
            size == g.size == len(values)
            and self._same(i, 0)
            and self._same(j, 1)
            and self._supports(weights, values)
        ):
            return g.weighted_sum(weights, values)
        return sparse_weighted_sum(weights, values, i, j, size)


def _filtered_dot(node):
    """Look through a product of two endpoint gathers. Retain all other users."""
    a, b, heads = node.args
    for pair, features in ((a, b), (b, a)):
        if (
            not isinstance(pair, fx.Node)
            or pair.op != "call_function"
            or pair.target is not operator.mul
        ):
            continue
        left, right = pair.args
        if not all(
            isinstance(n, fx.Node)
            and n.op == "call_function"
            and n.target is gather_sender
            for n in (left, right)
        ):
            continue
        (q, i), (k, j) = left.args, right.args
        if (
            isinstance(i, fx.Node)
            and isinstance(j, fx.Node)
            and i.op == j.op == "placeholder"
        ):
            if (i.target, j.target) == ("i", "j"):
                return q, k, i, j, heads, features
            if (i.target, j.target) == ("j", "i"):
                return k, q, j, i, heads, features
    return None


def _row_operand(graph):
    """Pass the row plan explicitly to an FX block, before any optional inputs."""
    with graph.inserting_before(next(iter(graph.nodes))):
        return graph.placeholder("rows")


def _runtime_rows(block, ctx, *, triton, subset=None):
    if block.training or any(not can_inline(m) for m in block.modules()):
        raise ValueError("runtime rows require an uninstrumented frozen block")
    if block._row_state != _row_state(block):
        raise ValueError("rebuild the snapshot after changing a frozen block")
    if (ctx.receiver is None or ctx.sender is None
            or torch.is_autocast_enabled(ctx.receiver.device.type)
            or (ctx.receiver.is_cuda and torch.cuda.is_current_stream_capturing())):
        raise ValueError("runtime rows require an eager directed graph without autocast")
    if subset is not None:
        return _Sparse.from_indices(subset.i, subset.j, subset.size, triton=triton)
    return ctx.cached(
        ("recipe_rows", triton),
        lambda: _Sparse.from_indices(ctx.receiver, ctx.sender, ctx.num_nodes, triton=triton),
    )


def _sparse(fn, sparse):
    """Keep other domains, reductions and attention options on their original paths."""
    graph = fn.graph
    selected = []
    ref = sparse if isinstance(sparse, fx.Node) else None
    for node in list(graph.nodes):
        if node.op != "call_function" or node.kwargs:
            continue
        args = node.args
        if node.target is sparse_head_dot and len(args) == 5:
            name = "head_dot"
        elif node.target is head_dot and len(args) == 3:
            args = _filtered_dot(node)
            if args is None:
                continue
            name = "head_dot"
        elif node.target is sparse_weighted_sum and len(args) == 5:
            name = "weighted_sum"
        elif node.target is scatter_sum and len(args) == 3:
            name = "sum"
        else:
            continue
        with graph.inserting_before(node):
            if ref is None:
                fn.add_module("_fixed_csr", sparse)
                ref = graph.get_attr("_fixed_csr")
            call = graph.call_method(name, (ref, *args))
        node.replace_all_uses_with(call)
        graph.erase_node(node)
        selected.append(("filtered_head_dot" if len(args) == 6 else name, call.name))
    return selected


def _evaluation_copy(model):
    # Dual e3nn kernels reconstruct scripts from FX on deepcopy. Reject edits
    # that a copy could lose or turn into a different eager program.
    if any(vars(m).get("_shared_program") is not None and not _shared_original(m, rebuilding=True)
           for m in model.modules()):
        raise ValueError("cannot freeze a modified shared tensor product")
    from ..equivariant.e3nn.dispatch import copy_for_freeze

    return copy_for_freeze(model).eval().requires_grad_(False)


@torch.inference_mode(False)
@torch.no_grad()
def freeze_recipe(model, batch=None, *, triton=False, compact=False):
    """Specialize ordinary FX blocks of a private, frozen recipe model.

    Pass an example batch to reuse its graph and fall back for changed edges.
    Omit it to prepare rows on each new graph while sharing the packed
    weights. Only typed site programs with a support rule can also omit
    dormant pairs from each block using compact=True.
    """
    if compact and (batch is not None or not hasattr(model, "_freeze_rows")):
        raise ValueError("compaction requires runtime rows with a support rule")
    if not any(
        isinstance(getattr(block, "fn", None), fx.GraphModule)
        for block in getattr(model, "blocks", ())
    ):
        raise ValueError(
            "expected FX recipe blocks, use block_backend='recipe' for a named model"
        )
    if any(hasattr(b, "_row_state") or getattr(getattr(b, "fn", None), "fixed_ops", None)
           for b in model.blocks):
        raise ValueError("pass the original recipe when preparing another snapshot")
    snapshot = _evaluation_copy(model)
    snapshot.layer_plan = None
    if batch is None:
        if hasattr(snapshot, "_freeze_rows"):
            snapshot._freeze_rows(triton=triton, compact=compact)
            for block in snapshot.blocks:
                block._row_state = _row_state(block)
            return _read_only_projections(snapshot)
        from .core import RecipeBlock

        if not all(
            type(b) is RecipeBlock and b.isolated_shift is None and b.isolated_nodes is None
            for b in snapshot.blocks
        ):
            raise ValueError("runtime rows require standalone recipe blocks")
    layout = sparse = None
    if batch is not None:
        ctx = snapshot.context(snapshot.pre_sequence(dict(batch)))
        sparse = _Sparse.from_indices(ctx.receiver, ctx.sender, ctx.num_nodes, triton=triton)
        layout = sparse.layout
    found = False
    for block in snapshot.blocks:
        fn = getattr(block, "fn", None)
        if isinstance(fn, fx.GraphModule):
            ref = sparse if sparse is not None else _row_operand(fn.graph)
            block.fn = specialize(fn, layout, owner=block, sparse=ref)
            if isinstance(ref, fx.Node) and ref.users:
                block._runtime_rows = partial(_runtime_rows, triton=triton)
                block._row_state = _row_state(block)
            found |= bool(block.fn.fixed_ops)
    if not found:
        raise ValueError("no compatible recipe operations in the model")
    return _read_only_projections(snapshot)


@torch.inference_mode(False)
def freeze_block(fn, layout):
    """Return a private evaluation snapshot of a recipe FX function.

    Pass the layout's i and j tensors as the recipe indices. Other indices
    use ordinary operations. Use a standalone function that owns its weights.
    Only the copy is frozen, leaving the training function untouched.
    """
    if not isinstance(fn, fx.GraphModule):
        raise TypeError("expected a recipe FX function")
    if getattr(fn, "fixed_ops", None):
        raise ValueError("pass the original recipe when preparing another snapshot")
    if any(n.op == "placeholder" and n.target == "owner" for n in fn.graph.nodes):
        raise ValueError("expected a standalone block with its own parameters")
    # Inference tensors have no version counter and cannot be saved for
    # coordinate derivatives. Keep a regular copy of such a layout.
    if layout.i.is_inference() or layout.j.is_inference():
        layout = FrozenCSR(
            layout.i.clone(),
            layout.j.clone(),
            layout.size,
            triton=layout.backend is not None,
            allow_unsorted=True,
        )
    snapshot = specialize(_evaluation_copy(fn), layout)
    return _read_only_projections(snapshot)


def specialize(result, layout, *, owner=None, sparse=None):
    """Specialize a freshly lowered function in a private frozen snapshot."""
    for root in (result, owner):
        if root is None:
            continue
        if any(p.requires_grad for p in root.parameters()):
            raise ValueError("weights must be frozen before specializing")
        if any(not can_inline(m) for m in root.modules()):
            raise ValueError("fixed graph optimization requires uninstrumented modules")
    # Fan-out can move a read earlier. Only specialize functional recipes.
    for node in result.graph.nodes:
        if (
            (
                node.op == "call_method"
                and node.target.endswith("_")
                and not node.target.endswith("__")
            )
            or (
                node.op == "call_module"
                and getattr(result.get_submodule(node.target), "inplace", False)
            )
            or (
                node.op == "call_function"
                and (
                    node.kwargs.get("inplace")
                    or node.kwargs.get("out") is not None
                    or node.target is operator.setitem
                    or node.is_impure()
                    or getattr(node.target, "__name__", "").endswith("_")
                )
            )
        ):
            raise ValueError("fixed graph optimization requires a functional recipe")
    rewrites = _pack(result, owner)
    rewrites.extend(pack_cubics(result))
    rewrites.extend(_residual_cubics(result, owner))
    if not result.training:
        rewrites.extend(("symmetric_cubic", name) for name in prepare_frozen_products(result))
    rewrites.extend(_sparse(result, sparse if sparse is not None else _Sparse(layout)))
    result.graph.eliminate_dead_code()
    if isinstance(sparse, fx.Node) and not sparse.users:
        result.graph.erase_node(sparse)
    result.graph.lint()
    result.recompile()
    result.fixed_ops = tuple(rewrites)
    return result


class FixedLowering:
    """FX emitter for a fixed graph. Endpoint selection stays explicit until use.

    Creating a gather does not force its execution. A consumer accepting node
    tensors can look through the gather, while other users retain the edge
    values. Dead gathers and harmonic tensors are discarded after lowering.
    """

    def __init__(self, block, fields, *, runtime_rows=False):
        self.block = block
        self.fields = fields
        self.runtime_rows = runtime_rows

    def start(self, graph, owner, program):
        self.graph, self.owner = graph, owner
        self.constants = graph.get_attr("_fields")
        self.rows = _row_operand(graph) if self.runtime_rows else None
        if self.rows is not None:
            self.constants = graph.call_method("for_rows", (self.constants, self.rows))
        layout = graph.call_function(getattr, (self.constants, "layout"))
        self.i, self.j, self.size = (
            graph.call_function(getattr, (layout, key)) for key in ("i", "j", "size")
        )

    def split(self, x, count):
        return tuple(
            self.graph.call_function(operator.getitem, (x, k)) for k in range(count)
        )

    def call(self, name, args, count=1):
        x = self.graph.call_method(name, (self.constants, self.owner, *args))
        return self.split(x, count) if count > 1 else (x,)

    def left(self, x):
        return self.graph.call_function(gather_sender, (x, self.i))

    def right(self, x):
        return self.graph.call_function(gather_sender, (x, self.j))

    @staticmethod
    def source(x, index):
        if x.op == "call_function" and x.target is gather_sender and x.args[1] is index:
            return x.args[0]
        return None

    def endpoint_sum_and_value(self, qk, values):
        if qk.op == "call_function" and qk.target is operator.add:
            left = self.source(qk.args[0], self.i)
            right = self.source(qk.args[1], self.j)
            value = self.source(values, self.j)
            if left is not None and right is not None and value is not None:
                return left, right, value
        return None

    def harmonic(self, u):
        return self.graph.call_function(_harmonic, (u,))

    @staticmethod
    def is_harmonic(t2, u):
        return t2.op == "call_function" and t2.target is _harmonic and t2.args[0] is u

    def head_dot(self, q, k, heads):
        return self.graph.call_function(sparse_head_dot, (q, k, self.i, self.j, heads))

    def sum(self, x):
        return self.graph.call_function(scatter_sum, (x, self.i, self.size))

    def finish(self):
        fn = fx.GraphModule({"_fields": self.fields}, self.graph)
        self.graph.eliminate_dead_code()
        ops = [
            (n.target, n.name)
            for n in self.graph.nodes
            if n.op == "call_method" and n.args[0] is self.constants
        ]
        fn = specialize(fn, self.fields.layout, owner=self.block, sparse=self.rows)
        fn.fixed_ops = (*ops, *fn.fixed_ops)
        return fn
