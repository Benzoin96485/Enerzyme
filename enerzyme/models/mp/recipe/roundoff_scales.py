"""Additional magnitude bounds correlated by a shared row scale.

The interval interpreter still executes every operation and checks its
overflow guards. A scale is an inequality on a real operand, not an
extra operation on the stored values.
"""

from dataclasses import dataclass, replace
from math import prod

import numpy as np
import torch
from flint import arb

from .roundoff_arithmetic import array, elementwise


def _peak(a):
    return max((t.abs_upper() for t in a.flat), default=arb(0))


@dataclass
class _Bound:
    # |v[i]| <= coefficient * lambda[rows[i]]**power, 1 <= lambda <= limit
    source: torch.fx.Node
    rows: np.ndarray
    limit: arb
    power: int
    coefficient: np.ndarray

    def rounded(self, engine, coefficient, power, depth=1):
        # Relative error scales with the operands. The absolute underflow
        # term must be divided by lambda**power even for a negative power.
        loss = depth*engine.tiny * self.limit**max(0, -power)
        upper = (coefficient + loss)/(1-depth*engine.u)
        return replace(self, coefficient=elementwise(lambda x: x.upper(), upper), power=power)


class RowScales:
    """Follow matching numerator and inverse powers through an ATen trace."""

    def __init__(self, normalized):
        self.starts = {scale.args[0]: (node.args[0], dot, eps)
                       for node, (dot, scale, eps) in normalized.items()}
        self.bounds = {}
        self.tightened = []
        self.products = []

    def _start(self, engine, node, result):
        x, dot, eps = self.starts[node]
        if dot not in engine.norm_inputs or x not in engine.env or not result.size:
            return
        data = engine.env[x]
        cap = engine.normalized_cap(data, engine.scalar(eps), weights=engine.norm_inputs[dot])
        peak = _peak(result)
        if cap is None or not peak > 0 or not cap > 0:
            return
        # For each row X = max |x_i|, s = |rsqrt|, X*s <= cap.
        # With a = cap / peak, lambda = max(1,X/a), both X <= a*lambda
        # and s <= peak/lambda. Use the same a for every row.
        a = (cap/peak).upper()
        limit = (_peak(data)/a).upper()
        if not limit.is_finite() or not limit > 1:
            return
        rows = np.arange(len(data)).reshape(-1, 1, 1)
        self.bounds[x] = _Bound(node, np.broadcast_to(rows, data.shape), limit, 1,
                                elementwise(lambda t: min(t.abs_upper(), a), data))
        self.bounds[node] = _Bound(node, rows, limit, -1, np.full(rows.shape, peak, dtype=object))

    def product(self, engine, node):
        """Intersect the exact product before testing that multiply for overflow."""
        left, right = (self.bounds[k] for k in node.args)
        a, b = (engine.env[k] for k in node.args)
        value = array(np.multiply(a, b))
        if (left.source is right.source and left.power+right.power <= 0
                and np.array_equal(np.broadcast_to(left.rows, value.shape),
                                   np.broadcast_to(right.rows, value.shape))):
            cap = array(left.coefficient * right.coefficient)
            if any(c.upper() < t.abs_upper() for c, t in zip(cap.flat, value.flat, strict=True)):
                self.products.append(node.name)
                value = elementwise(lambda t, c: t if t.abs_upper() <= c else t.intersection(arb(0, c.upper())),
                                    value, cap)
        return engine.rounded(value)

    def _transfer(self, engine, node, result):
        op = node.target._schema.name.split("::")[1]
        if not node.args or not isinstance(node.args[0], torch.fx.Node):
            return None
        args, kwargs = engine.fetch_args_kwargs_from_env(node)
        left = self.bounds.get(node.args[0])
        if op in ("mul", "bmm"):
            if any(isinstance(t, np.ndarray) and t.dtype != object for t in args[:2]):
                return None
            right = self.bounds.get(node.args[1])
            if op == "bmm" and args[0].shape[-1] != 1:
                return None
            if left is None and right is None:
                return None
            ref = left or right
            rows = np.broadcast_to(ref.rows, result.shape)
            if left and right and (left.source is not right.source or
                                   not np.array_equal(rows, np.broadcast_to(right.rows, result.shape))):
                return None
            a = left.coefficient if left else elementwise(lambda x: x.abs_upper(), engine.scalar(args[0]))
            b = right.coefficient if right else elementwise(lambda x: x.abs_upper(), engine.scalar(args[1]))
            power = (left.power if left else 0) + (right.power if right else 0)
            return replace(ref, rows=rows).rounded(engine, a*b, power)
        if left is None:
            return None
        if op in ("alias", "detach", "view", "_unsafe_view", "permute", "transpose",
                  "expand", "unsqueeze", "squeeze", "t", "clone"):
            rows = engine.call_function(node.target, (left.rows, *args[1:]), kwargs)
            coeff = engine.call_function(node.target, (left.coefficient, *args[1:]), kwargs)
            return replace(left, rows=rows, coefficient=coeff)
        if op == "pow":
            # Only repeated multiplication preserves this integer power
            # representation. In particular x**0 no longer carries x.
            if type(args[1]) not in (int, float) or args[1] not in range(1, 17):
                return None
            out = left
            for _ in range(int(args[1])-1):
                out = out.rounded(engine, out.coefficient*left.coefficient, out.power+left.power)
            return out
        if op == "div" and type(args[1]) in (int, float):
            return left.rounded(engine, left.coefficient/abs(engine.scalar(args[1])), left.power)
        if op == "sum":
            axes = tuple(args[1]) if len(args) > 1 and args[1] else tuple(range(left.rows.ndim))
            count = prod(left.rows.shape[d] for d in axes)
            rows = left.rows.min(axis=axes, keepdims=True)
            if not np.all(rows == left.rows):
                return None
            coeff = left.coefficient.sum(axis=axes, keepdims=True).reshape(result.shape)
            return replace(left, rows=rows.reshape(result.shape)).rounded(engine, coeff, left.power, count-1)
        return None

    def refine(self, engine, node, result):
        if (node in engine.mutated or not isinstance(node.target, torch._ops.OpOverload)
                or not isinstance(result, np.ndarray) or result.dtype != object or not result.size):
            return result
        if node in self.starts:
            self._start(engine, node, result)
            return result
        if not any(n in self.bounds for n in node.all_input_nodes):
            return result
        tag = self._transfer(engine, node, result)
        if tag is None or tag.rows.shape != result.shape or tag.coefficient.shape != result.shape:
            return result
        if tag.power:
            self.bounds[node] = tag
        # Layout operations just transport the inequality. Re-intersecting
        # an outward-rounded hull at every view does not add any evidence.
        if tag.power > 0 or node.target._schema.name not in (
                "aten::mul", "aten::bmm", "aten::pow", "aten::sum", "aten::div"):
            return result
        if not any(c < t.abs_upper() for c, t in zip(tag.coefficient.flat, result.flat, strict=True)):
            return result
        self.tightened.append(node.name)
        return elementwise(lambda t, c: t if t.abs_upper() <= c else t.intersection(arb(0, c)),
                           result, tag.coefficient)
