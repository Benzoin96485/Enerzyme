"""Fixed-graph enclosures, including saved operands and cancellation."""

import json

import pytest
import torch

from enerzyme.models.mp.recipe import analyze_roundoff

flint = pytest.importorskip("flint")


class _Energy(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, data):
        x = data["Ra"]
        e = self.fn(x).sum().reshape(1)
        return {"E": e, "Fa": -torch.autograd.grad(e.sum(), x)[0]}


def _report(fn, values, **kwargs):
    model = _Energy(fn).eval()
    return analyze_roundoff(model, {"Ra": torch.tensor([values], dtype=torch.double)}, **kwargs)


def _check(report):
    json.dumps(report, allow_nan=False)
    assert report["propagated"]["status"] == "conditional"
    for key in ("E", "Fa"):
        observed = report["observed"][key]
        assert report["propagated"][key]["frobenius"] >= observed["frobenius"] >= observed["frobenius_lower"] >= 0
        assert observed["max_abs"] >= observed["max_abs_lower"] >= 0
    split = report["saved_forward"]
    assert split["propagated"]["status"] == "conditional_on_saved_forward"
    assert split["propagated"]["reverse"]["frobenius"] >= split["reverse"]["frobenius"]


def test_cancellation_distinguishes_forward_values_from_reverse_arithmetic():
    v = float(2**54)
    report = _report(lambda x: ((x + v) - v).square(), [1., 0., 0.], elementary_units=4, split_vjp=True)
    _check(report)
    assert report["observed"]["E"]["max_abs"] == 1.
    assert report["observed"]["Fa"]["max_abs"] == 2.
    assert report["saved_forward"]["forward"]["max_abs"] == 2.
    assert report["saved_forward"]["reverse"]["max_abs"] == 0.


@pytest.mark.parametrize("fn,values", [
    (lambda x: (x.square() + 1.e-20).reciprocal(), [0., -1.e-10, 1.e-12]),
    (lambda x: x.softmax(dim=-1).square(), [1000., -1000., 999.]),
    (lambda x: torch.nn.functional.layer_norm(x, (3,)).square(), [1., 1. + 1.e-9, 1.]),
    (lambda x: torch.nn.functional.silu(x).sum().square(), [.1, -.2, .3]),
])
def test_nonlinear_vjp_controls(fn, values):
    _check(_report(fn, values, elementary_units=4, split_vjp=True))


def test_unknown_guard_and_unverified_kernel_are_never_zero():
    v = float(2**54)
    report = _report(lambda x: torch.nn.functional.softplus(x + v - v + 20), [1., 0., 0.], elementary_units=4)
    assert report["propagated"]["status"] == "unknown"
    assert "guard" in report["propagated"]["reason"]
    with pytest.raises(ValueError, match="erf"):
        _report(torch.erf, [1.])
    with pytest.raises(ValueError, match="positive integer"):
        _report(torch.exp, [1.], elementary_units=0)
    with pytest.raises(ValueError, match="Mixed"):
        _report(lambda x: x.float().double(), [1.])
    with pytest.raises(ValueError, match="80 bits"):
        _report(torch.exp, [1.], bits=72)
    assert "propagated" not in _report(torch.exp, [1.])


def test_fixed_cast_table_is_the_operand_but_live_mixed_precision_is_rejected():
    table = torch.tensor([1 + 2.**-30], dtype=torch.double)
    data = {"Ra": torch.ones((1, 1))}
    report = analyze_roundoff(_Energy(lambda x: x * table.float()).eval(), data, split_vjp=True)
    assert len(report["real_reference"]["stored_casts"]) == 1
    assert report["observed"]["E"]["max_abs"] == report["observed"]["Fa"]["max_abs"] == 0
    table.requires_grad_()
    with pytest.raises(ValueError, match="Mixed"):
        analyze_roundoff(_Energy(lambda x: x * table.float()).eval(), data)


def test_branch_cut_lift_only_for_verified_periodic_observers():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, array

    def harmonics(y, x):
        a = torch.atan2(y, x)
        m = torch.arange(2, -3, -1, dtype=x.dtype)
        return a.sin(), (m * a.unsqueeze(1)).cos(), a.new_zeros((1,))

    def engine(fn, units=None):
        x = torch.ones(1, dtype=torch.double)
        return Interpreter(make_fx(fn)(x, -x), x.dtype, units)

    with flint.ctx.workprec(180):
        y, x = array([flint.arb(0, 1.e-16)]), array([flint.arb(-1)])
        run = engine(harmonics)
        assert len(run.periodic) == 1
        sine, cosine, _ = run.run(y, x)
        assert sine[0].contains(0) and sine[0].rad() < 2.e-16
        assert all(v.contains((-1)**k) and v.rad() < 1.e-14 for k, v in enumerate(cosine.flat))
        assert not engine(harmonics, units=4).periodic
        raw = engine(lambda a, b: (torch.atan2(a, b), torch.atan2(a, b).sin()))
        assert raw.run(y, x)[0].item().rad() > 3
        half = engine(lambda a, b: (torch.atan2(a, b) * .5).sin())
        assert not half.periodic
        assert half.run(y, x).item().rad() >= 1

        def extra_reader(a, b):
            angle = torch.atan2(a, b)
            return angle.cos(), angle.unsqueeze(0)

        assert not engine(extra_reader).periodic


def test_interval_overlap_is_not_a_tie_and_subnormal_error_is_charged():
    import numpy as np
    from enerzyme.models.mp.recipe.roundoff import _check_observation, _compare
    from enerzyme.models.mp.recipe.roundoff_arithmetic import Arithmetic
    from enerzyme.models.mp.recipe.roundoff_fx import _argmin

    arb = flint.arb
    with flint.ctx.workprec(128):
        wide = _compare(np.array([arb(1, .5)]), np.array([arb(1)]), observed=True)
        assert wide["frobenius_lower"] == 0 and wide["frobenius"] >= wide["reference_radius"] >= .5
        assert _argmin(np.array([[arb(1), arb(1)]]), -1).item() == 0
        with pytest.raises(ValueError, match="Ambiguous"):
            _argmin(np.array([[arb(1, .5), arb(1)]]), -1)
        for dtype in (torch.float32, torch.float64):
            engine = Arithmetic(dtype, 4)
            tiny = arb(torch.finfo(dtype).tiny)
            subnormal = engine.mul(tiny, engine.u)
            assert subnormal.item().contains(0) and subnormal.item().contains(tiny * engine.u)
            with pytest.raises(ValueError, match="contradicts"):
                _check_observation(subnormal, torch.ones((), dtype=dtype))
            with pytest.raises(ValueError, match="overflow"):
                engine.mul(engine.limit, arb(2))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lowered_network_pair(dtype):
    from scripts.audit_recipe_roundoff import audit

    precision = flint.ctx.prec
    plain, optimized = audit("first", dtype=dtype, elementary_units=4, split_vjp=True)
    assert flint.ctx.prec == precision
    for row in (plain, optimized):
        _check(row)
        assert row["observed"]["Fa"]["frobenius"] > 0
    assert plain["operations"] != optimized["operations"]
    assert optimized["observed_order_difference"]["Fa"] <= sum(
        r["propagated"]["Fa"]["frobenius"] for r in (plain, optimized))
