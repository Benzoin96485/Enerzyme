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
