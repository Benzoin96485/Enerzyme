"""The dense solver proposes a basis, Arb verifies every norm bound."""

import itertools

import numpy as np
import pytest

flint = pytest.importorskip("flint")
from enerzyme.certification._spectral import spectral


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("extra", [0., 1.e-24, .125])
def test_nearly_repeated_rectangular_singular_values(transpose, extra):
    with flint.ctx.workprec(192):
        w = flint.arb_mat([[3, -4], [4, 3], [extra, 0]])
        sigma = (25+flint.arb(extra)**2).sqrt()
        bound = spectral(w.transpose() if transpose else w)
        assert bound >= sigma.lower()
        assert bound < sigma+1.e-13


def test_interval_entries_and_uncertain_eigenvalue_order():
    # Each of the 16 matrices is a different allowed realization.
    with flint.ctx.workprec(192):
        w = flint.arb_mat([[flint.arb(3, .125), flint.arb(-4, .25)],
                           [flint.arb(4, .125), flint.arb(3, .25)]])
        bound = spectral(w)
        for a, b, c, d in itertools.product(*[(v.lower(), v.upper()) for v in w]):
            trace = a*a+b*b+c*c+d*d
            disc = (a*a+c*c-b*b-d*d)**2+4*(a*b+c*d)**2
            exact = ((trace+disc.sqrt())/2).sqrt()
            assert bound >= exact.lower()


@pytest.mark.parametrize("issue", ["failure", "nan", "singular", "nonorthogonal", "wrong"])
def test_unreliable_eigenproposals_never_justify_an_underestimate(monkeypatch, issue):
    def propose(g):
        if issue == "failure":
            raise np.linalg.LinAlgError("no convergence")
        if issue == "nan":
            return np.array([np.nan, 1.]), np.eye(2)
        if issue == "singular":
            return np.zeros(2), np.zeros_like(g)
        if issue == "nonorthogonal":
            return np.zeros(2), np.diag([.25, 1.])
        return np.zeros(2), np.eye(2)

    monkeypatch.setattr(np.linalg, "eigh", propose)
    with flint.ctx.workprec(192):
        assert 5 <= spectral(flint.arb_mat([[5, 0], [0, 1]])) < 6


@pytest.mark.parametrize("scale", ["1e-500", "1e500"])
def test_proposal_dynamic_range_does_not_limit_certification(scale):
    with flint.ctx.workprec(192):
        s = flint.arb(scale)
        upper = spectral(flint.arb_mat([[s, 0], [0, s]]))
        assert s.lower() <= upper < 1.05*s
        assert spectral(flint.arb_mat([[s, 0]])) >= s.lower()
        assert spectral(flint.arb_mat(3, 2)) == 0
        assert spectral(flint.arb_mat(3, 0)) == 0
