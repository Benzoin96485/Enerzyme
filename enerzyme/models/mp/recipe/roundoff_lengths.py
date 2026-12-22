"""Joint enclosures for a regularized length and its expanded pullback.

The ordinary trace executes first, including all overflow checks. Only
replace its enclosure if the root, reduction axis, input identity and
broadcast are proved on the same read-only real path.
"""

from dataclasses import dataclass

from flint import arb
import numpy as np
import torch

from .roundoff_arithmetic import elementwise

aten = torch.ops.aten


@dataclass(frozen=True)
class _Path:
    x: torch.fx.Node
    axis: int
    epsilon: float


def _real(n, mutated):
    if not isinstance(n, torch.fx.Node) or n in mutated:
        return False
    value = n.meta.get("val")
    return torch.is_tensor(value) and value.dtype in (torch.float32, torch.float64)


def _op(n, target, mutated):
    return (_real(n, mutated) and n.op == "call_function" and n.target == target
            and not n.kwargs)


def _length(root, mutated):
    if not _op(root, aten.sqrt.default, mutated):
        return None
    add = root.args[0]
    # A separate length bound would charge the reduction twice if
    # another consumer (e.g. rsqrt) shares this same rounded moment.
    if not _op(add, aten.add.Tensor, mutated) or len(add.users) != 1:
        return None
    total, eps = add.args
    if (type(eps) not in (float, int) or eps <= 0 or not _op(total, aten.sum.dim_IntList, mutated)
            or len(total.args) != 2 or len(total.args[1] or ()) != 1):
        return None
    square, (axis,) = total.args
    if not ((_op(square, aten.mul.Tensor, mutated) and square.args[0] is square.args[1])
            or (_op(square, aten.pow.Tensor_Scalar, mutated) and square.args[1] == 2)):
        return None
    x = square.args[0]
    if not _real(x, mutated) or not x.meta["val"].numel() or not x.meta["val"].ndim:
        return None
    return _Path(x, axis % x.meta["val"].ndim, eps)


def _product(node, mutated, roots):
    if not _op(node, aten.mul.Tensor, mutated):
        return None
    for x, expand in (node.args, node.args[::-1]):
        if not _op(expand, aten.expand.default, mutated):
            continue
        insert = expand.args[0]
        if not _op(insert, aten.unsqueeze.default, mutated):
            continue
        div, axis = insert.args
        if not _op(div, aten.div.Tensor, mutated):
            continue
        g, twice = div.args
        if (not _real(g, mutated) or not any(_op(twice, op, mutated) for op in (aten.mul.Scalar, aten.mul.Tensor))
                or twice.args[1] != 2):
            continue
        root = twice.args[0]
        while _op(root, aten.detach.default, mutated):
            root = root.args[0]
        p = roots.get(root)
        if (p and p.x is x and axis % x.meta["val"].ndim == p.axis
                and g.meta["val"].shape == root.meta["val"].shape
                and expand.meta["val"].shape == x.meta["val"].shape):
            return root, g
    return None


def _ratios(engine, eps, size):
    """Enclose rounded length divided by exact length for the same x."""
    d = size+1
    u, tiny = engine.u, engine.tiny
    if not eps > 0 or d*u >= 1:
        return None
    # size products, size-1 additions, one epsilon addition. The exact
    # positive sum is at least eps, including when x vanishes.
    a = (d*u + 2*size*tiny/eps)/(1-d*u)
    if not a < 1:
        return None
    gamma, eta = u/(1-u), tiny/(1-u)
    lower = ((1-a).sqrt()*(1-gamma)-eta/eps.sqrt()).lower()
    upper = ((1+a).sqrt()*(1+gamma)+eta/eps.sqrt()).upper()
    if lower > 0:
        return lower, (1-lower).max(upper-1).upper()
    return None


def _norm(x, axis):
    return elementwise(lambda v: v.sqrt(), (x*x).sum(axis=axis))


def _forward(engine, value, path, a, eps, relative):
    k = path.axis
    centre = elementwise(lambda v: (v+eps).sqrt(), (a.centre*a.centre).sum(axis=k))
    delta = _norm(np.broadcast_to(a.dev, a.x.shape), k)
    # L is 1-Lipschitz. Its exact remainder is
    # (||dx||^2 - (L(x)-L(c))^2) / (2 L(c)).
    weight = a.centre/np.expand_dims(centre, k)
    remainder = delta*delta/(2*centre)
    gap = (abs(weight)*a.gaps()).sum(axis=k)
    error = (centre+delta)*relative
    target = np.expand_dims(np.arange(value.size).reshape(value.shape), k)
    box = elementwise(lambda t, c, d: t.intersection(c+arb(0, d.abs_upper())), value, centre, delta+error)
    root = engine.support(box, centre, remainder+gap, a.source(weight, target), error,
                          difference=remainder+2*gap)
    # For the two exact unit vectors (constant epsilon coordinate
    # included), their squared distance is (delta^2-dL^2)/(L*L0).
    minimum = elementwise(lambda t: t.max(eps.sqrt()).lower(), centre-delta)
    direction = delta/elementwise(lambda v: v.sqrt(), minimum*centre)
    return root, np.expand_dims(centre, k), np.expand_dims(direction, k)


def _backward(engine, value, a, b, h, eps, lower, change_norm):
    # b contains either exact or rounded L. |x_i/b| <= 1/lower in both cases.
    u, tiny = engine.u, engine.tiny
    gamma, eta = u/(1-u), tiny/(1-u)
    ratio = 1-gamma-eta/(2*lower*eps.sqrt())
    if not ratio > 0:
        return None
    cap = elementwise(lambda r: r.lower().max(lower*eps.sqrt()).lower(), b.x)
    magnitude = elementwise(lambda t: t.abs_upper().min(1/lower).upper(), a.x/cap)
    peak = abs(h.x)*magnitude/2
    # Charge rounding for 2*b, division and final multiplication. The
    # computed root is a tracked input, with its own rounding on the tape.
    error = peak*((1+gamma)**2/ratio-1) + ((1+gamma)*abs(a.x)+1)*eta
    box = elementwise(lambda t, p: t.intersection(arb(0, p.abs_upper())), value, peak+error)
    p = a.centre/b.centre
    # dp = (dx - p*db)/b0 - dp*db/b0. Use the absolute cap on
    # the varying quotient even if b has a wide interval.
    change = elementwise(lambda x, y, z: x.abs_upper().min(y.abs_upper()).min(z).upper(),
                         abs(p)+magnitude, (a.dev+b.dev*magnitude)/b.centre, change_norm)
    wx, wg = h.centre/(2*b.centre), p/2
    wr = -wx*p
    tail = (h.dev+abs(h.centre)*b.dev/b.centre)*change/2
    residual = abs(wx)*a.gap + abs(wr)*b.gap + abs(wg)*h.gap + tail
    sources = a.source(wx)+b.source(wr)+h.source(wg)
    return engine.support(box, h.centre*wg, residual, sources, error)


class Lengths:
    """Keep the operand identity through the few permitted layout operations."""

    def __init__(self, nodes, mutated):
        self.roots = {n: p for n in nodes if (p := _length(n, mutated))}
        self.products = {n: p for n in nodes if (p := _product(n, mutated, self.roots))}
        self.keep = {p.x for p in self.roots.values()} | {g for _, g in self.products.values()}
        self.saved, self.proved = {}, {}
        self.sites = {"roots": [], "products": []}

    def refine(self, engine, node, value, operand):
        if node in self.roots:
            p = self.roots[node]
            a = operand(self.saved[p.x])
            eps = engine.scalar(p.epsilon)
            ratios = _ratios(engine, eps, a.x.shape[p.axis])
            if ratios is not None:
                lower, relative = ratios
                value, centre, direction = _forward(engine, value, p, a, eps, relative)
                b = operand(np.expand_dims(value, p.axis))
                # Account for rounding of the actual length and for the
                # dyadic expansion point used for its signed representation.
                change = direction + relative/lower + abs(centre-b.centre)/b.centre
                self.proved[node] = a, b, eps, lower, elementwise(lambda t: t.abs_upper(), change)
                self.sites["roots"].append(node.name)
        if node in self.products:
            root, g = self.products[node]
            if root in self.proved:
                a, b, eps, lower, change = self.proved[root]
                h = operand(np.expand_dims(self.saved[g], self.roots[root].axis))
                result = _backward(engine, value, a, b, h, eps, lower, change)
                if result is not None:
                    value = result
                    self.sites["products"].append(node.name)
        if node in self.keep:
            self.saved[node] = value
        return value
