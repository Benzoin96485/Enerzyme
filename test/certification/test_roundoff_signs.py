"""Repeated real subgradient coefficients must keep their identity."""

from itertools import product

import numpy as np
import pytest
import torch

from enerzyme.models.mp.recipe import analyze_roundoff

flint = pytest.importorskip("flint")


class Potential(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, data):
        x = data["Ra"]
        e = self.fn(x).abs().sum().view(1)
        return dict(E=e, Fa=-torch.autograd.grad(e.sum(), x)[0])


def test_identical_sign_reaches_the_output_by_opposite_paths():
    # Even when Arb cannot decide the sign of 3*(x/3) - x, the two
    # contributions to x's derivative cancel for every possible sign.
    x = torch.ones(1, 3)
    model = Potential(lambda x: (x/3)*3-x).eval()
    r = analyze_roundoff(model, dict(Ra=x), bits=160, max_reference_bits=160,
                         split_vjp=True, compare_fp64=True, fp64_mode="trace", elementary_units=4)
    attempts = r["real_reference"]["attempts"]
    assert len(attempts) == 1
    signs = attempts[0]["sign_cancellation"]
    assert sum(signs["ambiguous"].values()) == 3
    assert signs["initial_radius"]["Fa"] > 1
    assert r["observed"]["Fa"]["resolved"] and r["observed"]["Fa"]["frobenius"] < 1.e-42
    assert r["fp64_control"]["vs_real"]["Fa"]["resolved"]
    assert r["saved_forward"]["forward"]["frobenius"] < 1.e-42
    # The rounded branches can disagree. Never apply this real
    # simplification to the conditional finite-precision interval.
    assert r["propagated"]["Fa"]["frobenius"] > 1


def test_true_cusp_and_distinct_unknown_signs_stay_wide():
    x = torch.ones(1, 3)
    for fn in (lambda x: (x/3)*3-1, lambda x: x/3*3-x.flip(-1)):
        r = analyze_roundoff(Potential(fn).eval(), dict(Ra=x), bits=160, max_reference_bits=240)
        attempts = r["real_reference"]["attempts"]
        assert len(attempts) == 2 and "sign_cancellation" in attempts[-1]
        assert not r["observed"]["Fa"]["resolved"]
        assert r["observed"]["Fa"]["max_abs"] >= 1
        assert r["observed"]["Fa"]["frobenius_lower"] == 0


def test_exact_sign_and_complex_sign_do_not_request_an_extra_replay():
    for fn in (lambda x: x.clone(), lambda x: torch.complex(x, x)):
        x = torch.tensor([[.25, -.5, 1.]])
        r = analyze_roundoff(Potential(fn).eval(), dict(Ra=x), bits=160)
        assert all("sign_cancellation" not in a for a in r["real_reference"]["attempts"])


@pytest.mark.parametrize("axis", [0, 1])
def test_signed_box_covers_every_independent_sign_for_nonlinear_consumers(axis):
    from torch.fx.experimental.proxy_tensor import make_fx

    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, elementwise
    from enerzyme.models.mp.recipe.roundoff.signs import refine_signs

    m = torch.tensor([[1., 2.], [-1., .5]], dtype=torch.double)

    def program(x):
        v = torch.sgn(x)
        a = (v @ m) + v.roll(1, 0)
        b = v + .5*v.flip(-1)
        y = (a*b)/(4+b)
        return a.sum(axis), (y-a)+a

    # The trace input and the closed-over matrix must have distinct
    # identities, otherwise FX reads both from the coordinate argument.
    graph = make_fx(program)(m.clone())
    inputs = elementwise(lambda _: flint.arb(0, .1), np.zeros((2, 2)))
    with flint.ctx.workprec(192):
        direct = Interpreter(graph, torch.double, None).run(inputs.copy())
        refined, info = refine_signs(graph, torch.double, inputs, direct)
        assert sum(info["ambiguous"].values()) == 4
        q = flint.fmpq
        exact_matrix = np.array([[q(1), q(2)], [q(-1), q(1, 2)]], dtype=object)
        for choice in product((-1, 0, 1), repeat=4):
            v = np.array(list(map(q, choice)), dtype=object).reshape(2, 2)
            a = v @ exact_matrix + v[::-1]
            b = v + v[:, ::-1]/2
            for y, box in zip((a.sum(axis), (a*b)/(4+b)), refined, strict=True):
                for t, bound in zip(y.flat, box.flat, strict=True):
                    assert bound.contains(t)
