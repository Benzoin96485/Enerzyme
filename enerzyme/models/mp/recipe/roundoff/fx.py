"""Interpret the forward and coordinate VJP in one captured ATen graph."""

import operator

from flint import arb
import numpy as np
import torch

from .arithmetic import Arithmetic, _max, array, balls, definite, elementwise
from .complex import complex_operation
from .groups import (cosine_guard, empty_maximum, maximum_comparisons, maximum_masks,
                     reduced_comparisons, reduced_mask, subtract_extremum)
from .layout import Layout, _argmin, _extremum, _fresh_storage, sorted_padding
from .scales import RowScales
from .spatial import convolution, global_average, group_norm
from .trace import _node_format, _stored_attribute


def _masked_log_sums(nodes, mutated):
    """Allow -inf on paths to exp, including a verified maximum shift."""
    aten = torch.ops.aten
    allowed = set()
    for n in reversed(nodes):
        if n in mutated or not n.users:
            continue
        if (_maximum_shift(n, mutated) and all(u.target == aten.exp.default for u in n.users)
                and n.args[0].target == aten.masked_fill.Scalar and n.args[0].args[2] == -np.inf):
            scores = n.args[0]
            peak = n.args[1].args[0]
            # Tracing a detach can produce multiple detach nodes.
            # The entire alias path must be private to this maximum.
            reader = peak
            source = reader.args[3]
            while source is not scores and list(source.users) == [reader]:
                reader, source = source, source.args[0]
            if source is scores and all(u in (n, reader) for u in scores.users):
                allowed.update((n, scores))
        if n.target == aten.add.Tensor or (n.target == aten.masked_fill.Scalar and n.args[2] == -np.inf):
            if all(u.target == aten.exp.default or (u.target == aten.add.Tensor and u in allowed)
                   for u in n.users):
                allowed.add(n)
    return allowed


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
            # Packing does not combine angles. Check every consumer of
            # the entire result, including other uses of the same stack.
            if user.target in (aten.unsqueeze.default, aten.stack.default, aten.cat.default):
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


def _principal_angle(y, x):
    """Include both sides of the principal cut, including signed zero."""
    if not isinstance(y, arb) or not isinstance(x, arb):
        raise ValueError("Expected real angle components.")
    # Real balls forget the sign of zero. In particular atan2(-0, -1)
    # and atan2(+0, -1) differ by 2 pi, and the sign of a zero abscissa
    # can even change the cosine at the origin.
    if y.contains(0) and not x > 0:
        return arb(0, arb.pi().upper())
    return arb.atan2(y, x)


def _periodic_angle(y, x):
    # A ball straddling the cut can have an atan2 hull of [-pi, pi].
    # Choose one continuous representative modulo 2*pi on this half-plane.
    if x < 0 and y.contains(0):
        return arb.pi() + (y / x).atan()
    return _principal_angle(y, x)


def _masked_ratio(node, mutated):
    """Recognize a quotient used only after filling the zero-denominator rows."""
    aten = torch.ops.aten
    if (node.target != aten.div.Tensor or node.kwargs or len(node.users) != 1
            or not all(isinstance(n, torch.fx.Node) and torch.is_tensor(n.meta.get("val"))
                       and n.meta["val"].is_floating_point() for n in node.args)):
        return False
    fill = next(iter(node.users))
    if fill.target not in (aten.masked_fill.Scalar, aten.masked_fill_.Scalar) or fill.args[0] is not node:
        return False
    mask = fill.args[1]
    return (isinstance(mask, torch.fx.Node) and mask.target == aten.eq.Scalar
            and mask.args[0] is node.args[1] and type(mask.args[1]) in (int, float) and mask.args[1] == 0
            and node.args[1] not in mutated and mask not in mutated)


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
    while src is not scores and match(src, aten.detach.default):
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
    if t == arb.neg_inf():
        return arb(0)
    if not t.is_finite() or t > 0:
        raise ValueError("Invalid maximum-shifted interval.")
    return t.lower().exp().union(t.upper().min(arb(0)).exp())


def _winner_path(node, mutated):
    """Identify a maximum-shifted sum gathered by the same ids, with optional window."""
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
            or not match(index, aten.expand.default)):
        return None
    col = index.args[0]
    if (not match(col, aten.unsqueeze.default) or col.args[0] is not ids or col.args[1] not in (-1, 1)):
        return None
    if match(product, aten.mul.Tensor):
        exp, win = product.args
        if not isinstance(win, torch.fx.Node) or win in mutated:
            return None
    else:
        exp = product
    if not match(exp, aten.exp.default) or not _maximum_shift(exp.args[0], mutated):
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
    while node.target in (aten.view.default, aten._unsafe_view.default, aten.permute.default, aten.clone.default,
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


class Interpreter(torch.fx.Interpreter, Arithmetic, Layout):
    """Track balls, tensor aliases and exact discrete indices independently."""

    def __init__(self, graph, dtype, units):
        torch.fx.Interpreter.__init__(self, graph)
        self.mixed_policy = graph.meta.get("mixed_policy")
        if self.mixed_policy:
            dtype = torch.float32
        Arithmetic.__init__(self, dtype, units)
        # A different temporary layout can cause NumPy to copy a read-only
        # reshape. A view that shares storage with a write must stay a view.
        aliases, writes = {}, set()
        for node in graph.graph.nodes:
            op = node.target
            base = node
            if node.op == "get_attr":
                _stored_attribute(graph, node)
            if node.op == "call_function":
                if op is operator.getitem or (hasattr(op, "_schema") and
                        any(r.alias_info is not None for r in op._schema.returns)):
                    base = aliases[node.args[0]]
                if hasattr(op, "_schema") and op._schema.is_mutable:
                    writes.add(aliases[node.args[0]])
            aliases[node] = base
        self.mutated = {n for n, base in aliases.items() if base in writes}
        self.comparisons = maximum_comparisons(aliases, self.mutated)
        self.reduced_comparisons = reduced_comparisons(aliases, self.mutated)
        self.reduced_guard = None
        self.masked_ratios = {n for n in aliases if _masked_ratio(n, self.mutated)}
        self.extrema = {n: m for n in aliases if (m := subtract_extremum(n, self.mutated)) is not None}
        self.cosines = {n for n in aliases if not self.units and cosine_guard(n, self.mutated)}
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
            # Fixed FP64 graph inputs such as charge can appear as get_attr.
            # Their explicit conversions belong to the mixed computation.
            if self.mixed_policy or n.op != "get_attr" or n in self.mutated or not n.users:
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
        formats = {n: dtype if n in self.tables else _node_format(n) for n in aliases}
        components = {torch.complex64: torch.float32, torch.complex128: torch.float64}
        self.complex_nodes = {n for n, t in formats.items() if t in components}
        self.formats = {n: components.get(t, t) for n, t in formats.items()}
        self.casts = {}
        self.grids = {}
        self.wide_tables = set()
        self.wide_reductions = set()
        self.wide_promotions = set()

    def _select_format(self, n):
        """Check every change of working precision before charging arithmetic."""
        base = self.storage_dtype
        result = self.formats[n]
        inputs = {self.formats[t] for t in n.all_input_nodes} - {None}
        allowed = {base, torch.float64} if n.op == "call_function" else {base}
        if self.mixed_policy and n.op == "output":
            # Packing the checked energy and force pair has no arithmetic.
            return
        if self.mixed_policy and n.op == "placeholder":
            allowed = {torch.float64}
        if base == torch.float32 and result == torch.float64 and n.op == "get_attr" and n not in self.mutated:
            t = self.fetch_attr(n.target)
            if (torch.is_tensor(t) and t.dtype == result and t.device.type == "cpu" and
                    (self.mixed_policy or not t.requires_grad and not isinstance(t, torch.nn.Parameter))):
                allowed.add(result)
                self.wide_tables.add(n)
        conversion = n.target == torch.ops.aten._to_copy.default
        self.complex_op = n in self.complex_nodes or any(t in self.complex_nodes for t in n.all_input_nodes)
        if self.complex_op:
            if n in self.mutated or n.op != "call_function":
                raise ValueError("Complex values require read-only intermediate expressions.")
            if conversion and inputs and inputs != {result}:
                raise ValueError("Mixed component precision in a complex conversion.")
        if (result is not None and result not in allowed) or not inputs <= allowed:
            raise ValueError("Mixed or complex intermediate precision.")
        aten = torch.ops.aten
        if (n.target in (aten.sum.dim_IntList, aten.sum.default, aten.mean.dim, aten.mean.default)
                and n.kwargs.get("dtype") == result == torch.float64 and inputs == {torch.float32}):
            self.wide_reductions.add(n)
        elif (base == torch.float32 and self.mixed_policy in (None, "fp32_fp64_inputs")
              and not self.complex_op
              and result == torch.float64 and inputs == {torch.float32, torch.float64}
              and n.target in (aten.add.Tensor, aten.sub.Tensor, aten.mul.Tensor, aten.div.Tensor,
                               aten.pow.Tensor_Tensor, aten.where.self)):
            # Both real operands enter the binary64 operation exactly.
            # This includes adding an FP32 term to a local FP64 reduction.
            # The geometry-only policy still requires its explicit boundary.
            # A 0-d double can instead narrow to a vector's format.
            # That case has a binary32 result and remains unsupported.
            self.wide_promotions.add(n)
        elif not conversion and len(inputs | ({result} if result is not None else set())) > 1:
            raise ValueError("Mixed operands without an explicit cast.")
        dtype = result or next(iter(inputs), base)
        if dtype != self.dtype:
            self.set_format(dtype)
        if (conversion and inputs and result is not None and result not in inputs
                and n.args[0] not in self.tables):
            if n.kwargs.get("dtype") != result:
                raise ValueError("Missing explicit target format.")
            self.casts[n] = result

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
        self.masks = {}
        self.verified_masks = []
        self.reduced_guards = []
        self.ambiguous_sign = False
        self.cosine_guards = []
        self.zero_residuals = []
        return super().run(*args, **kwargs)

    def get_attr(self, target, args, kwargs):
        return balls(super().get_attr(target, args, kwargs))

    def winner_ratio(self, x, y, quotients, floor):
        """Use the checked denominator floor and any matching numerator cap."""
        return self.rounded(quotients)

    def _moment(self, node):
        """Track signs of squares through views, means and positive weighted sums."""
        if (node in self.mutated or node.op != "call_function"
                or self.result_dtype != self.dtype or self.complex_op):
            return
        aten = torch.ops.aten
        op, args = node.target, node.args
        if node in self.winners.values():
            if op == aten.exp.default:
                self.window_bounds[node] = arb(1), arb(1)
            else:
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
        if ((op == aten.pow.Tensor_Scalar and args[1] == 2)
                or (op == aten.mul.Tensor and args[0] is args[1] and not self.complex_op)):
            self.nonnegative.add(node)
        elif op in (aten.unsqueeze.default, aten.permute.default, aten.view.default,
                    aten._unsafe_view.default, aten.clone.default, aten.detach.default,
                    aten.expand.default, aten.transpose.int, aten.squeeze.dim, aten.slice.Tensor):
            if args[0] in self.nonnegative:
                self.nonnegative.add(node)
            if args[0] in self.floors:
                self.floors[node] = self.floors[args[0]]
        elif op in (aten.mean.dim, aten.sum.dim_IntList) and args[0] in self.nonnegative:
            self.nonnegative.add(node)
        elif op in (aten.bmm.default, aten.mm.default) and any(a in self.nonnegative for a in args):
            if all(a in self.nonnegative or all(v >= 0 for v in self.env[a].flat) for a in args):
                self.nonnegative.add(node)
        elif (op == aten.add.Tensor and args[0] in self.nonnegative and type(args[1]) in (float, int)
              and node.kwargs.get("alpha", 1) == 1):
            # The actual products and reductions of nonnegative terms
            # stay nonnegative under round-to-nearest, including underflow.
            # Adding a representable epsilon can never round below it.
            floor = self.scalar(args[1])
            if floor >= 0:
                self.nonnegative.add(node)
                self.floors[node] = floor
        elif op == aten.sqrt.default and args[0] in self.nonnegative:
            self.nonnegative.add(node)
            floor = self.floors.get(args[0], arb(0)).sqrt()
            self.floors[node] = (floor-self.error_budget(1)(floor)).lower().max(arb(0))
        elif (op == aten.mul.Tensor and args[0] in self.floors
              and type(args[1]) in (float, int) and args[1] > 0):
            floor = self.floors[args[0]]*self.scalar(args[1])
            self.floors[node] = (floor-self.error_budget(1)(floor)).lower().max(arb(0))
            self.nonnegative.add(node)

    def run_node(self, n):
        self.written = n in self.mutated
        self.reduced_guard = n if self.complete_trace and n in self.reduced_comparisons else None
        self.log_sum = n in self.log_sums
        self.fresh_storage = _fresh_storage(n)
        self.sorted_padding = sorted_padding(n, self.mutated)
        self.result_dtype = getattr(n.meta.get("val"), "dtype", None)
        self.inactive_fill = (n.target == torch.ops.aten.full_like.default and n not in self.mutated
                              and n.users and all(u.target == torch.ops.aten.where.self for u in n.users))
        self.empty_max = n not in self.mutated and empty_maximum(n, self.comparisons)
        self.overwritten = (n.target == torch.ops.aten.full.default and n.args[1] == np.inf
                            and len(n.users) == 1 and next(iter(n.users)).target == torch.ops.aten.index_put_.default)
        try:
            self._select_format(n)
            if self.units:
                self._moment(n)
                if n in self.norm_operands:
                    self.norm_inputs[n] = self.env[n.args[self.norm_operands[n]]].copy()
            if self.complete_trace and n in self.cosines:
                values = self.env[n.args[0]]
                if any(not v.is_finite() for v in values.flat):
                    raise ValueError("Unbounded normalized dot product.")
                result = np.ones(values.shape, dtype=bool)
                self.cosine_guards.append(n.name)
            elif n in self.masks:
                result = self.masks.pop(n).copy()
                self.verified_masks.append(n.name)
            elif n in self.tables:
                result = self.tables[n]
            elif n.target == torch.ops.aten._to_copy.default and n.args[0] in self.tables:
                # A cut at the VJP seed may have saved the unconverted source.
                result = self.tables[n.args[0]].copy()
            elif n in self.casts:
                x = self.env[n.args[0]]
                if np.ma.is_masked(x):
                    raise ValueError("Conversion of an uninitialized buffer.")
                result = x.copy() if self.dtype == torch.float64 else self.narrow(x)
            elif n.target in (torch.ops.aten.linspace.default, torch.ops.aten.logspace.default):
                if n.all_input_nodes or self.result_dtype != self.dtype:
                    raise ValueError("Expected a fixed real-valued grid.")
                # The concrete CPU table, like a stored input, is held
                # identical in both programs. Do not approximate its knots.
                self.grids[n] = balls(n.target(*n.args, **n.kwargs))
                result = self.grids[n].copy()
            elif n in self.periodic:
                args, _ = self.fetch_args_kwargs_from_env(n)
                # Carry each error on the lifted representative. At a cut
                # its interval contains pi, hence its peak dominates every
                # unlifted magnitude. Symmetric rounding inflation and exact
                # integer factors preserve this property until sin or cos.
                result = self.rounded(elementwise(_periodic_angle, *args), depth=self.units or 1)
            elif n.target == torch.ops.aten.rsqrt.default and n.args[0] in self.floors:
                result = self.inverse_deviation(self.env[n.args[0]], self.floors[n.args[0]])
            elif n.target == torch.ops.aten.sqrt.default and n.args[0] in self.nonnegative:
                result = self.root(self.env[n.args[0]], self.floors.get(n.args[0], arb(0)))
            elif n in self.masked_ratios and not self.complex_op:
                # The input VJP of a norm commonly masks 0/0 this way.
                # No unmasked reader can observe the dummy quotient.
                args, _ = self.fetch_args_kwargs_from_env(n)
                x, y = self.initialized_args("div", args)
                mask = definite(y, arb(0), operator.eq)
                result = self.divide(np.where(mask, arb(0), x), np.where(mask, arb(1), y))
            elif (n.target == torch.ops.aten.div.Tensor and not n.kwargs and not self.complex_op
                  and self.floors.get(n.args[1], arb(0)) > 0):
                args, _ = self.fetch_args_kwargs_from_env(n)
                x, y = self.initialized_args("div", args)
                floor = self.floors[n.args[1]]
                if all(t > 0 for t in y.flat):
                    result = self.divide(self.scalar(x), y)
                else:
                    # The reciprocal is a coefficient in the analysis. Only
                    # the original division incurs a rounding charge.
                    def inverse(t):
                        if not t.is_finite() or t.upper() < floor:
                            raise ValueError("Invalid positive denominator.")
                        return 1/t if t > 0 else (1/t.upper()).union(1/floor)
                    result = self.mul(self.scalar(x), elementwise(inverse, y))
            elif n.target == torch.ops.aten.div.Tensor and n.args[1] in self.winner_floors:
                x, y = (self.env[a] for a in n.args)
                floor = self.winner_floors[n.args[1]]

                def ratio(a, b):
                    if b.upper() < floor:
                        raise ValueError("Inconsistent grouped sum floor.")
                    if b > 0:
                        return a / b
                    return a * (1 / b.upper()).union(1 / floor)

                quotients = elementwise(ratio, x, y)
                if n.args[0] is self.winners[n.args[1]]:
                    bound = arb(0, self.winner_caps[n.args[1]])
                    quotients = elementwise(lambda t: t if bound.contains(t) else t.intersection(bound), quotients)
                result = self.winner_ratio(x, y, quotients, floor)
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
            if n in self.comparisons:
                args, kwargs = self.fetch_args_kwargs_from_env(n)
                masks = maximum_masks(n, args, kwargs)
                if masks is not None:
                    self.masks.update({k: masks[i] for k, i in self.comparisons[n].items()})
            if self.complete_trace and n in self.extrema:
                axis, maximum = self.extrema[n]
                x = self.env[n.args[0]]
                indices = np.expand_dims(_argmin(-x if maximum else x, axis), axis)
                np.put_along_axis(result, indices, arb(0), axis)
                self.zero_residuals.append(n.name)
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
        scaled = kwargs.get("alpha", 1) != 1
        if kwargs.get("beta", 1) != 1 or (scaled and (op not in ("add", "sub") or self.log_sum)):
            raise ValueError("Unsupported scaled arithmetic.")
        if self.index_buffers:
            args = self.initialized_args(op, args)
        if self.complex_op:
            result = complex_operation(self, op, args, kwargs)
            if result is not NotImplemented:
                return result
        result = self.layout(target, op, args, kwargs)
        if result is not NotImplemented:
            return result
        x = args[0]
        a = args[1] if len(args) > 1 else None
        b = args[2] if len(args) > 2 else None
        if op == "where":
            result = np.where(x, a, b)
            if any(isinstance(t, arb) and not t.is_finite() for t in result.flat):
                raise ValueError("Nonfinite masked value selected.")
            return result
        if op in ("masked_fill", "masked_fill_"):
            y = x if op.endswith("_") else x.copy()
            if self.sorted_padding:
                np.copyto(y, arb.pos_inf(), where=a)
                return y
            if b == -np.inf and not np.any(a):
                return y
            np.copyto(y, arb.neg_inf() if self.log_sum and b == -np.inf else self.scalar(b), where=a)
            return y
        if op == "isnan":
            if any(not t.is_finite() for t in x.flat):
                raise ValueError("Unproved finiteness in a NaN guard.")
            return np.zeros(x.shape, dtype=bool)
        if op in ("lt", "le", "ge", "gt", "eq", "ne"):
            if op in ("ne", "eq") and type(a) is float and a == -np.inf:
                if any(not v.is_finite() for v in x.flat):
                    raise ValueError("Unproved finiteness for -inf comparison.")
                return np.full(x.shape, op == "ne", dtype=bool)
            if self.reduced_guard is not None and not self.complex_op:
                value, refined = reduced_mask(op, x, self.scalar(a), self.reduced_guard.users)
                if refined:
                    self.reduced_guards.append(self.reduced_guard.name)
                return value
            if op == "ne":
                return np.logical_not(definite(x, self.scalar(a), operator.eq))
            return definite(x, self.scalar(a), getattr(operator, op))
        if op in ("logical_and_", "logical_or_"):
            if x.dtype.kind != "b" or a.dtype.kind != "b":
                raise ValueError("Expected boolean operands.")
            x[...] = x & a if op == "logical_and_" else x | a
            return x
        if op in ("min", "max") and len(args) in (2, 3):
            if not isinstance(a, int):
                raise ValueError("Expected a reduction axis.")
            return _extremum(x, a, b or False, op == "max")
        if op == "maximum":
            return _max(x, a)
        if op in ("amax", "max") and (op == "amax" or len(args) == 1):
            if not x.size:
                raise ValueError("Expected a nonempty maximum.")
            out = x
            axes = sorted((i % x.ndim for i in a), reverse=True) if a else reversed(range(x.ndim))
            for axis in axes:
                out = np.frompyfunc(lambda u, v: u.max(v), 2, 1).reduce(out, axis=axis, keepdims=b or False)
            return out
        if op in ("clamp", "clamp_min", "clamp_max"):
            if op == "clamp_max":
                a, b = None, a
            y = x if a is None else _max(self.scalar(x), self.scalar(a))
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
                    if op == "sub":
                        if u == arb.neg_inf() and v.is_finite():
                            return arb.neg_inf()
                        return self.rounded(u - v).item()
                    if (u == arb.neg_inf() and (v.is_finite() or v == arb.neg_inf())) or (
                            v == arb.neg_inf() and u.is_finite()):
                        return arb.neg_inf()
                    return self.rounded(u + v).item()

                return elementwise(plus, x, value)
            if scaled:
                value = self.mul(value, self.scalar(kwargs["alpha"]))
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
        if op == "_neg_view" and self.written:
            raise ValueError("A negated view requires a read-only alias.")
        if op in ("neg", "_neg_view"):
            return self.negative(x)
        if op == "abs":
            return abs(x)
        if op in ("sum", "mean"):
            return self.reduce(x, a, b or False, mean=op == "mean")
        if op == "pow":
            if isinstance(a, np.ndarray):
                def positive_power(base, exponent):
                    if not base > 0:
                        raise ValueError("Tensor exponent needs a strictly positive base.")
                    return base ** exponent
                return self.rounded(elementwise(positive_power, x, a), depth=self.units or 1)
            if a == 0:
                return np.full(x.shape, arb(1), dtype=object)
            if type(a) is float and not a.is_integer():
                exponent = self.scalar(a)

                def power(t):
                    if not t > 0:
                        raise ValueError("Fractional power needs a positive base.")
                    return t ** exponent

                return self.fn(x, power)
            if a not in range(1, 17):
                raise ValueError("Expected a small positive integer exponent.")
            y = x
            for _ in range(int(a)-1):
                y = self.mul(y, x)
            return y
        if op in ("exp", "expm1", "cos", "sin", "acos", "asin", "tanh", "log", "erf"):
            return self.fn(self.scalar(x), lambda t: getattr(t, op)())
        if op == "sinc":
            # PyTorch uses the normalized sinc. Use an absolute budget at its roots.
            value = elementwise(lambda t: t.sinc_pi(), x)
            return self.rounded(value, scale=arb(1), depth=self.units or 1)
        if op == "sgn":
            result = elementwise(lambda t: t.sgn(), x)
            if not self.units and any(not t.is_exact() for t in result.flat):
                self.ambiguous_sign = True
            return result
        if op == "relu":
            return _max(x, arb(0))
        if op == "threshold_backward":
            return np.where(definite(a, self.scalar(b), operator.gt), x, arb(0))
        if op == "tanh_backward":
            return self.mul(x, self.rounded(1 - self.mul(a, a)))
        if op == "atan2":
            return self.rounded(elementwise(_principal_angle, self.scalar(x), self.scalar(a)), depth=self.units or 1)
        if op == "sqrt":
            return self.rounded(elementwise(lambda t: t.sqrt(), self.scalar(x)))
        if op == "rsqrt":
            return self.inverse_deviation(x)
        if op == "reciprocal":
            return self.divide(arb(1), x)
        if op in ("gelu", "gelu_backward") and kwargs.get("approximate", "none") != "none":
            raise ValueError("Only the exact GELU formula is supported.")
        if op in ("sigmoid", "silu", "softplus", "gelu", "silu_backward", "softplus_backward",
                  "gelu_backward", "sigmoid_backward"):
            return self.activate(op, args)
        if op in ("_softmax", "_softmax_backward_data"):
            return self.softmax(op, args)
        if op == "_safe_softmax":
            if any(not t.is_finite() for t in x.flat):
                raise ValueError("The finite softmax rule cannot cover nonfinite masked rows.")
            return self.softmax("_softmax", (x, a, False))
        if op in ("native_layer_norm", "native_layer_norm_backward"):
            return self.normalize(op, args)
        if op in ("native_group_norm", "native_group_norm_backward"):
            return group_norm(self, args, op.endswith("_backward"))
        if op in ("avg_pool2d", "avg_pool2d_backward"):
            return global_average(self, args, op.endswith("_backward"))
        if op in ("convolution", "convolution_backward"):
            return convolution(self, args, op.endswith("_backward"))
        if op == "linalg_vector_norm" and a == 2:
            norm2 = self.reduce(self.mul(x, x), b, len(args) > 3 and args[3])
            return self.root(norm2, arb(0))
        if op == "linalg_cross":
            axis = kwargs.get("dim", -1)
            def pair(q, v):
                return self.mul(np.roll(q, -1, axis=axis), np.roll(v, -2, axis=axis))
            return self.add(pair(x, a), pair(a, x), subtract=True)
        raise ValueError("No real-arithmetic rule for this operation.")
