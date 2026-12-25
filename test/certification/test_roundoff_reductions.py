"""Check reduction bounds independently of the binary tree and contraction order."""

from fractions import Fraction
from itertools import permutations

import numpy as np
import pytest
import torch

flint = pytest.importorskip("flint")

from enerzyme.models.mp.recipe.roundoff.arithmetic import Arithmetic, balls


def _all_sums(leaves, u):
    # Enumerate every full binary tree over the ordered leaves. Multiplication
    # by 1 represents an exact product, including a fused multiply-add.
    if len(leaves) == 1:
        value, product = leaves[0]
        for error in ((-u, 0, u) if product else (0,)):
            yield value*(1+error)
        return
    for i in range(1, len(leaves)):
        for x in _all_sums(leaves[:i], u):
            for y in _all_sums(leaves[i:], u):
                for error in (-u, u):
                    yield (x+y)*(1+error)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("products", [0, 3, 4])
def test_cancelling_reductions_cover_every_rounding_vertex(dtype, products):
    arb = flint.arb
    with flint.ctx.workprec(320):
        engine = Arithmetic(dtype, units=4)
        u = Fraction(1, 2**(24 if dtype == torch.float32 else 53))
        terms = (7, -5, -4, 2)
        leaves = [(x, i < products) for i, x in enumerate(terms)]
        total, scale = sum(terms), sum(map(abs, terms))
        depth = len(terms)-1+bool(products)
        original = engine.error_budget(depth, len(terms)-1+products)(arb(scale))
        radius = engine.tree_errors(arb(total), arb(scale), len(terms)-1, products=products).item()
        # The underflow terms retain their full count.
        assert float(radius/original) == pytest.approx(.5 if products else 1/3, rel=1.e-14)
        # Rational arithmetic including all cross terms of all orders.
        worst = max(abs(x-total) for order in permutations(leaves) for x in _all_sums(order, u))
        assert arb(worst.numerator)/worst.denominator <= radius

        a = balls(torch.tensor([terms], dtype=dtype))
        if products:
            b = balls(torch.ones((products, 1), dtype=dtype))
            result = engine.matmul(a[:, :products], b, None if products == 4 else a[:, -1:])
        else:
            result = engine.reduce(a, (1,))
        assert result.item().contains(arb(total, radius))


def test_cancellation_preserves_intermediate_checks_and_underflow_allowance():
    arb = flint.arb
    with flint.ctx.workprec(192):
        engine = Arithmetic(torch.float32, units=4)
        with pytest.raises(ValueError, match="overflow"):
            engine.tree_errors(arb(0), 2*engine.limit, 2)
        with pytest.raises(ValueError, match="small-error"):
            engine.tree_errors(arb(0), arb(2), 2**24)
        assert engine.tree_errors(arb(0), 2*engine.tiny, 1).item() >= engine.tiny
        assert engine.tree_errors(arb(0), arb(0), 1).item().is_zero()
        # A single product or same-sign terms still get the original budget.
        for n in (1, 5, 17):
            assert engine.tree_errors(arb(2), arb(2), n-1, products=n).item() >= 2*n*engine.u
        # Uncertainty in the root sum is itself enclosed.
        x = np.array([arb(1, .02), arb(-1, .01)], dtype=object)
        result = engine.reduce(x, (0,)).item()
        assert result.contains(arb(.03)*(1+engine.u))
        assert result.contains(arb(-.03)*(1+engine.u))


def _parent_paths(tree, path=()):
    if tree is None:
        return [path[:-1]]
    return _parent_paths(tree[0], path+(0,)) + _parent_paths(tree[1], path+(1,))


def _ordered_trees(n):
    if n == 1:
        yield None
    for k in range(1, n):
        for left in _ordered_trees(k):
            for right in _ordered_trees(n-k):
                yield left, right


def test_parent_distance_and_path_moment_bounds_for_all_small_trees():
    # Paths are explicit edge lists. Count the two suffixes after the
    # common ancestor, independently of the induction in the guide.
    for n in range(2, 10):
        for tree in _ordered_trees(n):
            paths = _parent_paths(tree)
            depths = [len(path)+1 for path in paths]
            assert 2*sum(depths) <= (n-1)*(n+2)
            assert 6*sum(d*d for d in depths) <= (n-1)*n*(2*n-1) + 6*(n-1)**2
            squared = 0
            for i, a in enumerate(paths):
                for b in paths[:i]:
                    common = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                    squared += (len(a)+len(b)-2*common)**2
            assert 12*squared <= (n-1)*(n-2)*(n*n+7*n-12)


def _exact_extremes(terms, products, u):
    # Dynamic programming over all bipartitions, leaf orders and rounding
    # signs. Each addition is monotone at a fixed sign. A zero product
    # charge also covers an exact leaf of a fused multiply-add.
    extrema = {}
    for group in range(1, 1 << len(terms)):
        values = []
        if group.bit_count() == 1:
            i = group.bit_length()-1
            values = [terms[i]*(1+e) for e in ((-u, 0, u) if i < products else (0,))]
        else:
            left = (group-1) & group
            while left:
                right = group ^ left
                if left < right:
                    for x, y in zip(extrema[left], extrema[right], strict=True):
                        values.extend(((x+y)*(1-u), (x+y)*(1+u)))
                left = (left-1) & group
        extrema[group] = min(values), max(values)
    return extrema[(1 << len(terms))-1]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("products", [0, 7, 8])
@pytest.mark.parametrize("terms", [[1]*8, [1, -1]*4])
def test_tree_moment_covers_all_rounding_extremes_and_improves_mass_bound(dtype, products, terms):
    arb = flint.arb
    u = Fraction(1, 2**(24 if dtype == torch.float32 else 53))
    lo, hi = _exact_extremes(terms, products, u)
    with flint.ctx.workprec(320):
        engine = Arithmetic(dtype, units=4)
        total = arb(sum(terms))
        old = engine.tree_errors(total, arb(8), 7, products=products).item()
        radius = engine.tree_errors(total, arb(8), 7, products=products, squares=arb(8)).item()
        assert radius < old
        a = balls(torch.tensor([terms], dtype=dtype))
        if products:
            b = balls(torch.ones((products, 1), dtype=dtype))
            result = engine.matmul(a[:, :products], b, a[:, -1:] if products == 7 else None)
        else:
            result = engine.reduce(a, (-1,))
        assert result.item().rad() < old
        for extreme in (lo, hi):
            value = flint.fmpq(extreme.numerator, extreme.denominator)
            assert abs(arb(value) - total) <= radius
            assert result.item().contains(value)


def test_scatter_moments_include_initial_destinations_and_different_fan_in():
    arb = flint.arb
    engine = Arithmetic(torch.float32, units=4)
    dest = balls(torch.tensor([1., -2., 3., 0.]))
    values = balls(torch.tensor([1., 2., 1., -3., 1., 1., 1., 1., 1.]))
    indices = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0])
    result = engine.accumulate(dest, indices, values)
    assert result is dest and result[0].contains(8) and result[1].contains(-3)
    assert result[0].rad() < engine.tree_errors(arb(8), arb(8), 7).item()
    assert result[2].is_exact() and result[3].is_zero()
    # Second moments of wide signed terms enclose every choice of leaves.
    wide = np.array([arb(0, 1), arb(1), arb(1), arb(1)], dtype=object)
    enclosure = engine.reduce(wide, (0,)).item()
    assert enclosure.contains(arb(2)) and enclosure.contains(arb(4))
