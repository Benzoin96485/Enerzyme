"""Interpret the forward and coordinate VJP in one captured ATen graph."""

from math import prod
import operator

from flint import arb
import numpy as np
import torch

from .roundoff_arithmetic import Arithmetic, _max, array, balls, definite, elementwise
from .roundoff_scales import RowScales


def _along(axis, indices, ndim):
    return (slice(None),) * (axis % ndim) + (indices,)


def _diagonal(x, offset=0, dim1=0, dim2=1):
    result = np.diagonal(x, offset=offset, axis1=dim1, axis2=dim2)
    if x.flags.writeable:
        result.flags.writeable = True
    return result


def _dense_view(x, shape, strides):
    """Recover a storage permutation, without permitting overlapping writes."""
    if not x.size:
        # No addresses or writes exist to distinguish empty storage layouts.
        return x.reshape(tuple(shape))
    order = np.argsort(strides)[::-1]
    view = x.reshape(tuple(shape[i] for i in order)).transpose(np.argsort(order))
    if any(n > 1 and s*view.itemsize != t for n, s, t in zip(shape, strides, view.strides, strict=True)):
        raise ValueError("Expected a dense temporary.")
    if x.size and not np.shares_memory(x, view):
        raise ValueError("Temporary lost storage aliasing.")
    return view


def _fresh_storage(node):
    """Only dense allocations with a known zero offset may be reinterpreted."""
    aten = torch.ops.aten
    if node.target != aten.as_strided.default:
        return False
    source = node.args[0]
    if source.target == aten.copy_.default:
        source = source.args[0]
    return source.target in (aten.new_zeros.default, aten.zeros.default, aten.new_empty_strided.default)


def _storage_view(x, shape, strides, offset):
    # CopySlices can expose a leading block in another factorization,
    # e.g. (1, L, N*C) -> (N, 1, C). Keep a view on the original storage.
    if offset != 0:
        raise ValueError("Unverified strided offset.")
    if len(shape) == x.ndim and all(k <= n and (k == 1 or s*x.itemsize == t)
                                   for k, n, s, t in zip(shape, x.shape, strides, x.strides, strict=True)):
        return x[tuple(slice(k) for k in shape)]
    flat = x.ravel(order="K")
    size = prod(shape)
    if size > flat.size or (x.size and not np.shares_memory(flat, x)):
        raise ValueError("Expected a dense temporary with sufficient storage.")
    return _dense_view(flat[:size], shape, strides)


def _discrete(target, args, kwargs):
    """Reuse ATen index semantics only when every operand and result is discrete."""
    def tensor(x):
        if isinstance(x, np.ndarray) and x.dtype.kind in "iub":
            return torch.from_numpy(x.copy())
        if x is None or type(x) in (int, bool):
            return x
        raise ValueError("Expected a proved integer or boolean operand.")

    values = target(*(tensor(x) for x in args), **kwargs)

    def result(x):
        if x.is_floating_point() or x.is_complex():
            raise ValueError("Expected an exact discrete operation.")
        return balls(x)

    return tuple(map(result, values)) if isinstance(values, tuple) else result(values)


def _masked_log_sums(nodes, mutated):
    """Permit a -inf sentinel only along additions terminating in exp."""
    aten = torch.ops.aten
    allowed = set()
    for n in reversed(nodes):
        if n in mutated or not n.users:
            continue
        if n.target == aten.add.Tensor or (n.target == aten.masked_fill.Scalar and n.args[2] == -np.inf):
            if all(u.target == aten.exp.default or (u.target == aten.add.Tensor and u in allowed)
                   for u in n.users):
                allowed.add(n)
    return allowed


def _key(indices):
    return tuple(slice(None) if i is None else i for i in indices)


def _scatter(x, axis, indices):
    grid = list(np.indices(indices.shape, sparse=True))
    grid[axis] = indices
    return tuple(grid)


def _argmin(x, axis):
    y = x.swapaxes(axis, -1)
    idx = np.argmin(y, axis=-1)
    for row, i in zip(y.reshape(-1, y.shape[-1]), idx.flat, strict=True):
        if any(not (row[i] < z or (j > i and row[i] == z))
               for j, z in enumerate(row) if j != i):
            raise ValueError("Ambiguous helper axis.")
    return idx


def _periodic_uses(angle, mutated):
    """Prove each value use factors through an integer harmonic."""
    aten = torch.ops.aten
    pending, seen = [angle], set()
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        if value in mutated:
            return False
        for user in value.users:
            if user.target in (aten.cos.default, aten.sin.default, aten.new_zeros.default):
                continue
            if user.target == aten.unsqueeze.default:
                pending.append(user)
                continue
            if user.target == aten.mul.Tensor:
                left, right = user.args
                factor = right if left is value else left
                # The arange rule separately checks the integer arguments.
                if (isinstance(factor, torch.fx.Node) and factor.target == aten.arange.start_step
                        and factor not in mutated):
                    pending.append(user)
                    continue
            return False
    return True


def _periodic_angle(y, x):
    # A ball straddling the cut can have an atan2 hull of [-pi, pi].
    # Choose one continuous representative modulo 2*pi on this half-plane.
    if x < 0 and y.contains(0):
        return arb.pi() + (y / x).atan()
    return arb.atan2(y, x)


def _maximum_shift(node, mutated):
    """Prove that each row subtracts a maximum containing that same row."""
    aten = torch.ops.aten

    def match(n, op):
        return isinstance(n, torch.fx.Node) and n not in mutated and n.target == op

    if not match(node, aten.sub.Tensor) or node.kwargs.get("alpha", 1) != 1:
        return False
    scores, gather = node.args
    if not match(gather, aten.index_select.default) or gather.args[1] != 0:
        return False
    maximum, _, ids = gather.args
    if not match(maximum, aten.scatter_reduce.two) or maximum.args[1] != 0 or maximum.args[4] != "amax":
        return False
    index, src = maximum.args[2:4]
    if match(src, aten.detach.default):
        src = src.args[0]
    if src is not scores or src in mutated or ids in mutated or not match(index, aten.expand.default):
        return False
    column = index.args[0]
    if not match(column, aten.view.default) or column.args[0] is not ids or list(column.args[1]) != [-1, 1]:
        return False
    # Require full coverage. A shorter scatter index only reads a prefix.
    shapes = [n.meta.get("val") for n in (scores, index, ids)]
    return (all(torch.is_tensor(t) for t in shapes) and shapes[0].ndim == 2 and shapes[2].ndim == 1
            and shapes[0].shape == shapes[1].shape and shapes[0].shape[0] == shapes[2].numel())


def _shifted_exp(t):
    if not t.is_finite() or t > 0:
        raise ValueError("Invalid maximum-shifted interval.")
    return t.lower().exp().union(t.upper().min(arb(0)).exp())


def _winner_path(node, mutated):
    """Identify a windowed, maximum-shifted sum gathered by the same ids."""
    aten = torch.ops.aten

    def match(n, op):
        return isinstance(n, torch.fx.Node) and n.target == op and n not in mutated

    if not match(node, aten.index_select.default) or node.args[1] != 0:
        return None
    add, _, ids = node.args
    if (not match(add, aten.add.Tensor) or add.kwargs.get("alpha", 1) != 1
            or type(add.args[1]) not in (float, int) or add.args[1] <= 0):
        return None
    acc = add.args[0]
    if acc.target != aten.scatter_add_.default or acc.args[1] != 0:
        return None
    zero, _, index, product = acc.args
    # Only one write, with no other aliases before the out-of-place add.
    if (zero.target != aten.zeros.default or len(zero.users) != 1 or len(acc.users) != 1
            or not match(index, aten.expand.default) or not match(product, aten.mul.Tensor)):
        return None
    col = index.args[0]
    if (not match(col, aten.unsqueeze.default) or col.args[0] is not ids or col.args[1] not in (-1, 1)):
        return None
    exp, win = product.args
    if (not match(exp, aten.exp.default) or not _maximum_shift(exp.args[0], mutated)
            or not isinstance(win, torch.fx.Node) or win in mutated):
        return None
    peak = exp.args[0].args[1]
    if peak.args[2] is not ids or peak.args[0].kwargs.get("include_self", True):
        return None
    shapes = [n.meta.get("val") for n in (index, product, exp)]
    if not all(torch.is_tensor(s) and s.shape == shapes[0].shape and s.numel() for s in shapes):
        return None
    return product


def _saved_norm(node, mutated):
    """A recomputed centered value must use its own saved mean and inverse."""
    if node.target != torch.ops.aten.native_layer_norm_backward.default:
        return None
    _, x, shape, mean, inv, *_ = node.args
    if (not all(isinstance(n, torch.fx.Node) and n.target == operator.getitem and n not in mutated
                for n in (mean, inv)) or mean.args[1] != 1 or inv.args[1] != 2):
        return None
    source = mean.args[0]
    if (isinstance(source, torch.fx.Node) and source is inv.args[0]
            and source.target == torch.ops.aten.native_layer_norm.default
            and source not in mutated and x not in mutated and source.args[0] is x
            and list(source.args[1]) == list(shape)):
        return source
    return None


def _moment_order(node, mutated):
    """Return the producer and the exact index permutation across views."""
    aten = torch.ops.aten
    views = []
    while node.target in (aten.view.default, aten._unsafe_view.default, aten.permute.default,
                          aten.unsqueeze.default):
        if node in mutated:
            return None, None
        views.append(node)
        node = node.args[0]
    sample = node.meta.get("val")
    if node in mutated or not torch.is_tensor(sample):
        return None, None
    index = np.arange(sample.numel()).reshape(tuple(sample.shape))
    for view in reversed(views):
        if view.target == aten.permute.default:
            index = index.transpose(view.args[1])
        else:
            index = index.reshape(tuple(view.meta["val"].shape))
    return node, index


def _normalized_path(node, mutated):
    """Check x * (rsqrt(w @ mean(x^2) + eps) * gain) with exact row alignment."""
    aten = torch.ops.aten

    def match(n, op):
        return isinstance(n, torch.fx.Node) and n.target == op and n not in mutated

    if node.target != aten.mul.Tensor:
        return None
    x, scale = node.args
    if x in mutated or not match(scale, aten.mul.Tensor) or not match(scale.args[0], aten.rsqrt.default):
        return None
    add = scale.args[0].args[0]
    if (not match(add, aten.add.Tensor) or type(add.args[1]) not in (int, float)
            or add.kwargs.get("alpha", 1) != 1 or not isinstance(scale.args[1], torch.fx.Node)):
        return None
    dot, result = _moment_order(add.args[0], mutated)
    if not match(dot, aten.bmm.default):
        return None
    mean, source = _moment_order(dot.args[1], mutated)
    if (not match(mean, aten.mean.dim) or list(mean.args[1]) not in ([-1], [2])
            or not match(mean.args[0], aten.pow.Tensor_Scalar) or mean.args[0].args != (x, 2)):
        return None
    shape = x.meta["val"].shape
    if len(shape) != 3 or scale.meta["val"].ndim > 3:
        return None
    n, r, _ = shape
    # Every output must divide its own row by a moment containing
    # each of the r means in that row, even when n and r are equal.
    if (not np.array_equal(result, np.arange(n).reshape(n, 1, 1))
            or not np.array_equal(source, np.arange(n*r).reshape(n, r).T[None])):
        return None
    return dot, scale, add.args[1]


class Interpreter(torch.fx.Interpreter, Arithmetic):
    """Track balls, tensor aliases and exact discrete indices independently."""

    def __init__(self, graph, dtype, units):
        torch.fx.Interpreter.__init__(self, graph)
        Arithmetic.__init__(self, dtype, units)
        # A different temporary layout can cause NumPy to copy a read-only
        # reshape. A view that shares storage with a write must stay a view.
        aliases, writes = {}, set()
        for node in graph.graph.nodes:
            op = node.target
            base = node
            if node.op == "call_function":
                if op is operator.getitem or (hasattr(op, "_schema") and
                        any(r.alias_info is not None for r in op._schema.returns)):
                    base = aliases[node.args[0]]
                if hasattr(op, "_schema") and op._schema.is_mutable:
                    writes.add(aliases[node.args[0]])
            aliases[node] = base
        self.mutated = {n for n, base in aliases.items() if base in writes}
        self.log_sums = _masked_log_sums(aliases, self.mutated)
        self.winners = {n: source for n in aliases if (source := _winner_path(n, self.mutated)) is not None}
        self.recomputed = {n: source for n in aliases if (source := _saved_norm(n, self.mutated)) is not None}
        self.normalized = {n: path for n in aliases if (path := _normalized_path(n, self.mutated)) is not None}
        self.norm_operands = {k: i for dot, scale, _ in self.normalized.values()
                              for k, i in ((dot, 0), (scale, 1))}
        self.periodic = {n for n in aliases if n.target == torch.ops.aten.atan2.default
                         and _periodic_uses(n, self.mutated)}
        self.tables = {}
        for n in aliases:
            if n.op != "get_attr" or n in self.mutated or not n.users:
                continue
            if not all(u.target == torch.ops.aten._to_copy.default and u.kwargs.get("dtype") == dtype
                       and set(u.kwargs) <= {"device", "dtype"}
                       and u.kwargs.get("device") in (None, torch.device("cpu")) for u in n.users):
                continue
            t = self.fetch_attr(n.target)
            if (torch.is_tensor(t) and t.dtype in (torch.float32, torch.float64)
                    and t.device.type == "cpu" and not t.requires_grad and not isinstance(t, torch.nn.Parameter)):
                # These are fixed stored operands, e.g. constant Wigner tables.
                self.tables[n] = balls(t.to(dtype))

    def run(self, *args, **kwargs):
        # A cut with external saved operands does not preserve correlations
        # with the original numerator unless the entire proof is replayed.
        self.complete_trace = not kwargs.get("initial_env")
        self.scales = RowScales(self.normalized if self.units and self.complete_trace else {})
        self.softplus_hulls = 0
        self.winner_floors = {}
        self.winner_caps = {}
        self.saved_norm_caps = {}
        self.recomputed_norms = []
        self.window_bounds = {}
        self.norm_inputs = {}
        self.norm_caps = []
        self.nonnegative = set()
        self.floors = {}
        self.index_buffers = False
        return super().run(*args, **kwargs)

    def get_attr(self, target, args, kwargs):
        return balls(super().get_attr(target, args, kwargs))

    def _moment(self, node):
        """Track signs of squares through views, means and positive weighted sums."""
        if node in self.mutated or node.op != "call_function":
            return
        aten = torch.ops.aten
        op, args = node.target, node.args
        if node in self.winners.values():
            window = self.env[args[1]]
            self.window_bounds[node] = min(v.lower() for v in window.flat), max(v.upper() for v in window.flat)
        if node in self.winners and self.winners[node] in self.window_bounds:
            lo, hi = self.window_bounds[self.winners[node]]
            depth = int(np.unique(self.env[args[2]], return_counts=True)[1].max()) + 1
            if lo > 0 and max(depth, self.units)*self.u < arb(1)/2:
                # At least one term per occupied receiver has exp(0). Even
                # allow elementary errors to send tiny positive terms below
                # zero. Include the epsilon addition in the reduction depth.
                em = (self.units*self.tiny)/(1-self.units*self.u)
                one = 1 - self.units*self.u/(1-self.units*self.u) - em
                winner = (1-2*self.u)*lo*one - 2*self.tiny
                loss = (1+2*self.u)*hi*em + 2*self.tiny
                gamma = depth*self.u/(1-depth*self.u)
                offset = (1+gamma)*depth*loss + depth*self.tiny/(1-depth*self.u)
                floor = ((1-gamma)*winner - offset).lower()
                if winner > 0 and floor > 0:
                    self.winner_floors[node] = floor
                    # An individual nonnegative term a satisfies
                    # sum >= (1-gamma)*a - offset. Negative terms are
                    # bounded by the absolute elementary underflow loss.
                    self.winner_caps[node] = ((1+offset/floor)/(1-gamma)).max(loss/floor).upper()
        if op == aten.pow.Tensor_Scalar and args[1] == 2:
            self.nonnegative.add(node)
        elif op in (aten.unsqueeze.default, aten.permute.default, aten.view.default,
                    aten._unsafe_view.default, aten.mean.dim, aten.sum.dim_IntList):
            if args[0] in self.nonnegative:
                self.nonnegative.add(node)
        elif op in (aten.bmm.default, aten.mm.default) and any(a in self.nonnegative for a in args):
            if all(a in self.nonnegative or all(v >= 0 for v in self.env[a].flat) for a in args):
                self.nonnegative.add(node)
        elif (op == aten.add.Tensor and args[0] in self.nonnegative and type(args[1]) in (float, int)
              and node.kwargs.get("alpha", 1) == 1):
            # The actual products and reductions of nonnegative terms
            # stay nonnegative under round-to-nearest, including underflow.
            # Adding a representable epsilon can never round below it.
            self.floors[node] = self.scalar(args[1])

    def run_node(self, n):
        self.written = n in self.mutated
        self.log_sum = n in self.log_sums
        self.fresh_storage = _fresh_storage(n)
        self.result_dtype = getattr(n.meta.get("val"), "dtype", None)
        try:
            if n not in self.tables:
                for t in torch.utils._pytree.tree_leaves(n.meta.get("val")):
                    if torch.is_tensor(t) and (t.is_complex() or (t.is_floating_point() and t.dtype != self.dtype)):
                        raise ValueError("Mixed or complex intermediate precision.")
            if self.units:
                self._moment(n)
                if n in self.norm_operands:
                    self.norm_inputs[n] = self.env[n.args[self.norm_operands[n]]].copy()
            if n in self.tables:
                result = self.tables[n]
            elif n.target == torch.ops.aten._to_copy.default and n.args[0] in self.tables:
                # A cut at the VJP seed may have saved the unconverted source.
                result = self.tables[n.args[0]].copy()
            elif n in self.periodic:
                args, _ = self.fetch_args_kwargs_from_env(n)
                # Carry each error on the lifted representative. At a cut
                # its interval contains pi, hence its peak dominates every
                # unlifted magnitude. Symmetric rounding inflation and exact
                # integer factors preserve this property until sin or cos.
                result = self.rounded(elementwise(_periodic_angle, *args), depth=self.units or 1)
            elif n.target == torch.ops.aten.rsqrt.default and n.args[0] in self.floors:
                result = self.inverse_deviation(self.env[n.args[0]], self.floors[n.args[0]])
            elif n.target == torch.ops.aten.div.Tensor and n.args[1] in self.winner_floors:
                x, y = (self.env[a] for a in n.args)
                floor = self.winner_floors[n.args[1]]

                def ratio(a, b):
                    if b > 0:
                        return a / b
                    if b.upper() < floor:
                        raise ValueError("Inconsistent grouped sum floor.")
                    return a * (1 / b.upper()).union(1 / floor)

                quotients = elementwise(ratio, x, y)
                if n.args[0] is self.winners[n.args[1]]:
                    bound = arb(0, self.winner_caps[n.args[1]])
                    quotients = elementwise(lambda t: t if bound.contains(t) else t.intersection(bound), quotients)
                result = self.rounded(quotients)
            elif n in self.recomputed and self.recomputed[n] in self.saved_norm_caps:
                args, _ = self.fetch_args_kwargs_from_env(n)
                cap = self.saved_norm_caps[self.recomputed[n]]
                result = self.normalize("native_layer_norm_backward", args, saved_cap=cap)
                self.recomputed_norms.append(n.name)
            elif (n.target == torch.ops.aten.mul.Tensor and not n.kwargs and n not in self.mutated
                  and all(k in self.scales.bounds for k in n.args)):
                result = self.scales.product(self, n)
            elif (self.units and n.target == torch.ops.aten.exp.default
                  and _maximum_shift(n.args[0], self.mutated)):
                result = self.fn(self.env[n.args[0]], _shifted_exp)
            else:
                result = super().run_node(n)
            if self.units and n in self.normalized:
                dot, scale, eps = self.normalized[n]
                if dot in self.norm_inputs and scale in self.norm_inputs:
                    result = self.cap_normalized(result, self.env[n.args[0]], self.scalar(eps),
                                                 weights=self.norm_inputs[dot], gain=self.norm_inputs[scale])
                    self.norm_caps.append(n.name)
            if self.units and self.complete_trace and n in self.recomputed.values():
                x = self.env[n.args[0]]
                centered = self.rounded(x - result[1])
                cap = self.normalized_cap(centered, self.scalar(n.args[4]))
                if cap is not None:
                    self.saved_norm_caps[n] = cap
            if n.op == "call_function" and isinstance(result, arb):
                result = array(result)
            expected = n.meta.get("val")
            if torch.is_tensor(expected) and np.shape(result) != tuple(expected.shape):
                raise ValueError("The interpreted shape differs from the captured trace.")
            if self.units and self.scales.starts:
                result = self.scales.refine(self, n, result)
            return result
        except (ArithmeticError, AttributeError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"{n.name} ({n.target}): {exc}") from exc

    def call_function(self, target, args, kwargs):
        if target is operator.getitem:
            return operator.getitem(*args)
        if not isinstance(target, torch._ops.OpOverload) or target.namespace != "aten":
            raise ValueError("Unverified kernel.")
        op = target._schema.name.split("::")[1]
        if target._schema.is_mutable and not op.endswith("_"):
            raise ValueError("Explicit output buffers are unsupported.")
        if kwargs.get("alpha", 1) != 1 or kwargs.get("beta", 1) != 1:
            raise ValueError("Unsupported scaled arithmetic.")
        if self.index_buffers:
            def initialized(x):
                if not np.ma.isMaskedArray(x):
                    return x
                if np.ma.is_masked(x):
                    raise ValueError("Read from an uninitialized index buffer.")
                return x.data

            # Index offsets can be assembled by writing the initial 0
            # and the cumulative counts through two disjoint views.
            i = int(op in ("select", "slice", "copy_"))
            args = (*args[:i], *torch.fx.node.map_aggregate(args[i:], initialized))
        x = args[0]
        a = args[1] if len(args) > 1 else None
        b = args[2] if len(args) > 2 else None
        if op in ("alias", "detach"):
            return x
        if op in ("clone", "lift_fresh_copy"):
            return x.copy(order="C" if kwargs.get("memory_format") == torch.contiguous_format else "K")
        if op in ("view", "_unsafe_view"):
            y = x.reshape(tuple(a))
            if self.written and x.size and not np.shares_memory(x, y):
                raise ValueError("Reshape lost storage aliasing.")
            return y
        if op == "as_strided":
            if not self.fresh_storage or len(args) != 4:
                raise ValueError("Unverified strided alias.")
            return _storage_view(x, a, b, args[3])
        if op == "new_empty_strided":
            return _dense_view(np.empty(tuple(a), dtype=object), a, b)
        if op == "empty" and kwargs.get("dtype") == torch.int64:
            self.index_buffers = True
            return np.ma.masked_all(tuple(x), dtype=np.int64)
        if op == "copy_":
            x[...] = a
            return x
        if op == "roll":
            return np.roll(x, tuple(a) if b else a[0], axis=tuple(b) if b else None)
        if op == "t":
            return x.T
        if op == "transpose":
            return x.swapaxes(a, b)
        if op == "permute":
            return x.transpose(tuple(a))
        if op == "expand":
            return np.broadcast_to(x, tuple(x.shape[i-len(a)] if s == -1 else s for i, s in enumerate(a)))
        if op == "unsqueeze":
            return np.expand_dims(x, a)
        if op == "squeeze":
            return np.squeeze(x, axis=a) if a is None or x.shape[a] == 1 else x
        if op == "cat":
            # ATen ignores 1D empty placeholders even on higher-rank axes.
            pieces = [part for part in x if part.shape != (0,)]
            return np.concatenate(pieces or x, axis=a or 0)
        if op == "stack":
            return np.stack(x, axis=a or 0)
        if op in ("split", "split_with_sizes"):
            dim = b or 0
            cuts = range(a, x.shape[dim], a) if op == "split" else np.cumsum(a)[:-1]
            return np.split(x, list(cuts), axis=dim)
        if op == "unbind":
            return tuple(np.moveaxis(x, a or 0, 0))
        if op == "nonzero":
            if x.dtype.kind not in "iub":
                raise ValueError("Expected a discrete nonzero mask.")
            return np.argwhere(x)
        if op in ("bitwise_and", "bitwise_not", "any", "bincount", "cumsum", "sort",
                  "repeat_interleave", "floor_divide", "remainder") or (
                op in ("add", "sub", "mul", "eq", "ne", "lt", "le", "ge", "gt") and
                np.asarray(x).dtype.kind in "iub" and np.asarray(a).dtype.kind in "iub"):
            return _discrete(target, args, kwargs)
        if op == "_to_copy" and x.dtype.kind in "iub" and kwargs.get("dtype") == self.dtype:
            return balls(torch.from_numpy(x.copy()).to(self.dtype))
        if op == "eye" and kwargs.get("dtype") == self.dtype:
            return balls(torch.eye(*args, **kwargs))
        if op == "argmin":
            if a is None or b:
                raise ValueError("Expected argmin along one axis without keepdim.")
            return _argmin(x, a)
        if op == "arange":
            if not all(type(k) is int and abs(k) <= 2**24 for k in args):
                raise ValueError("Expected an exactly representable integer range.")
            if kwargs.get("dtype") not in (None, torch.int32, torch.int64, self.dtype):
                raise ValueError("Unexpected index type.")
            return balls(torch.arange(*args, **kwargs))
        if op in ("zeros", "ones", "new_zeros", "new_ones", "new_full", "full", "full_like",
                  "zeros_like", "ones_like", "scalar_tensor"):
            shape = () if op == "scalar_tensor" else (x.shape if op.endswith("like") else
                                                      a if op.startswith("new") else x)
            val = (x if op == "scalar_tensor" else b if op == "new_full" else a if "full" in op
                   else int("ones" in op))
            if self.result_dtype is not None and not self.result_dtype.is_floating_point:
                return balls(torch.full(tuple(shape), val, dtype=self.result_dtype))
            return np.full(shape, self.scalar(val), dtype=object)
        if op == "constant_pad_nd":
            pads = [(0, 0)] * x.ndim
            for i in range(len(a)//2):
                pads[-1-i] = tuple(a[i*2:i*2+2])
            crop = tuple(slice(max(0, -lo), min(hi, 0) or None) for lo, hi in pads)
            pad = [(max(0, lo), max(0, hi)) for lo, hi in pads]
            return np.pad(x[crop], pad, constant_values=self.scalar(b or 0))
        if op in ("index", "embedding", "index_select", "gather"):
            if op == "index":
                return x[_key(a)]
            if op == "embedding":
                return x[a]
            return np.take(x, b, axis=a) if op == "index_select" else np.take_along_axis(x, b, axis=a)
        if op == "slice":
            return x[_along(a, slice(*args[2:]), x.ndim)]
        if op == "select":
            # A scalar select is still an alias, including writes to offsets.
            pos = b if b >= 0 else x.shape[a] + b
            return x[_along(a, slice(pos, pos+1), x.ndim)].squeeze(axis=a)
        if op == "diagonal":
            return _diagonal(x, *args[1:])
        if op == "diagonal_backward":
            out = np.full(a, arb(0), dtype=object)
            _diagonal(out, *args[2:])[...] = x
            return out
        if op in ("slice_backward", "select_backward"):
            out = np.full(a, arb(0), dtype=object)
            index = slice(*args[3:]) if op == "slice_backward" else args[3]
            out[_along(b, index, len(a))] = x
            return out
        if op in ("index_put", "index_put_"):
            out = x if op.endswith("_") else x.copy()
            if len(args) > 3 and args[3]:
                return self.accumulate(out, _key(a), b)
            out[_key(a)] = b
            return out
        if op in ("index_add", "index_add_"):
            dest = x if op.endswith("_") else x.copy()
            return self.accumulate(dest, _along(a, b, x.ndim), args[3])
        if op in ("scatter_", "scatter_add_", "scatter_add", "scatter_reduce"):
            idx = _scatter(x, a, b)
            if op == "scatter_":
                if not isinstance(args[3], (int, float)):
                    raise ValueError("Expected a scalar scatter fill.")
                x[idx] = self.scalar(args[3])
                return x
            if op in ("scatter_add", "scatter_add_"):
                dest = x if op.endswith("_") else x.copy()
                if args[3].shape != b.shape:
                    raise ValueError("Expected an index per scatter_add operand.")
                return self.accumulate(dest, idx, args[3])
            if args[4] != "amax":
                raise ValueError("Expected a maximum.")
            out = x.copy()
            if not kwargs.get("include_self", True):
                out[idx] = None
            np.frompyfunc(lambda u, v: v if u is None else u.max(v), 2, 1).at(out, idx, args[3])
            return out
        if op == "where":
            return np.where(x, a, b)
        if op in ("masked_fill", "masked_fill_"):
            y = x if op.endswith("_") else x.copy()
            np.copyto(y, arb.neg_inf() if self.log_sum and b == -np.inf else self.scalar(b), where=a)
            return y
        if op in ("lt", "le", "ge", "gt", "eq", "ne"):
            if op == "ne":
                return np.logical_not(definite(x, self.scalar(a), operator.eq))
            return definite(x, self.scalar(a), getattr(operator, op))
        if op == "logical_and_":
            x &= a
            return x
        if op in ("clamp", "clamp_min"):
            y = x if a is None else _max(x, self.scalar(a))
            return y if b is None else elementwise(lambda u, v: u.min(v), y, self.scalar(b))
        if op in ("mm", "bmm", "addmm"):
            return self.matmul(a, b, bias=x) if op == "addmm" else self.matmul(x, a)
        if op == "add_":
            x[...] = self.add(x, self.scalar(a))
            return x
        if op in ("add", "sub", "rsub", "mul", "div"):
            if kwargs.get("rounding_mode") is not None:
                raise ValueError("Unsupported division mode.")
            x = self.scalar(x)
            value = self.scalar(a)
            if self.log_sum and self.units:
                def plus(u, v):
                    if (u == arb.neg_inf() and (v.is_finite() or v == arb.neg_inf())) or (
                            v == arb.neg_inf() and u.is_finite()):
                        return arb.neg_inf()
                    return self.rounded(u + v).item()

                return elementwise(plus, x, value)
            if op == "rsub":
                return self.add(value, x, subtract=True)
            if op == "div":
                return self.divide(x, value)
            if op == "mul":
                return self.mul(x, value)
            return self.add(x, value, subtract=op == "sub")
        if op == "addcmul":
            factor = self.scalar(kwargs.get("value", 1))
            return self.add(x, self.mul(self.mul(factor, a), b))
        if op == "neg":
            return self.negative(x)
        if op == "abs":
            return abs(x)
        if op in ("sum", "mean"):
            return self.reduce(x, a, b or False, mean=op == "mean")
        if op == "pow":
            if a == 0:
                return np.full(x.shape, arb(1), dtype=object)
            if type(a) is float and not a.is_integer():
                exponent = self.scalar(a)

                def power(t):
                    if not t > 0:
                        raise ValueError("Fractional power needs a positive base.")
                    return t ** exponent

                return self.fn(x, power)
            if a not in (1, 2, 3, 4, 5, 6):
                raise ValueError("Expected a small positive integer exponent.")
            y = x
            for _ in range(int(a)-1):
                y = self.mul(y, x)
            return y
        if op in ("exp", "cos", "sin", "acos", "tanh", "log", "erf"):
            return self.fn(self.scalar(x), lambda t: getattr(t, op)())
        if op == "tanh_backward":
            return self.mul(x, self.rounded(1 - self.mul(a, a)))
        if op == "atan2":
            def angle(u, v):
                if not isinstance(u, arb) or not isinstance(v, arb):
                    raise ValueError("Expected real angle components.")
                return arb.atan2(u, v)
            return self.rounded(elementwise(angle, self.scalar(x), self.scalar(a)), depth=self.units or 1)
        if op == "sqrt":
            return self.rounded(elementwise(lambda t: t.sqrt(), self.scalar(x)))
        if op == "rsqrt":
            return self.inverse_deviation(x)
        if op == "reciprocal":
            return self.divide(arb(1), x)
        if op in ("sigmoid", "silu", "softplus", "silu_backward", "softplus_backward", "sigmoid_backward"):
            return self.activate(op, args)
        if op in ("_softmax", "_softmax_backward_data"):
            return self.softmax(op, args)
        if op in ("native_layer_norm", "native_layer_norm_backward"):
            return self.normalize(op, args)
        if op == "linalg_vector_norm" and a == 2:
            norm2 = self.reduce(self.mul(x, x), b, len(args) > 3 and args[3])
            return self.rounded(elementwise(lambda t: t.sqrt(), norm2))
        if op == "linalg_cross":
            axis = kwargs.get("dim", -1)
            def pair(q, v):
                return self.mul(np.roll(q, -1, axis=axis), np.roll(v, -2, axis=axis))
            return self.add(pair(x, a), pair(a, x), subtract=True)
        raise ValueError("No real-arithmetic rule for this operation.")
