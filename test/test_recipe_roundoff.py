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


def test_softplus_branch_hulls_include_both_reverse_paths():
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, array
    from torch.fx.experimental.proxy_tensor import make_fx

    for reverse in (False, True):
        def apply(x):
            if reverse:
                return torch.ops.aten.softplus_backward.default(torch.ones_like(x), x, 1, 0)
            return torch.nn.functional.softplus(x, threshold=0)

        x = torch.zeros(1, dtype=torch.double)
        engine = Interpreter(make_fx(apply)(x), x.dtype, 4)
        with flint.ctx.workprec(160):
            # A threshold at zero makes both jumps easily measurable.
            value = engine.run(array([flint.arb(0, .01)])).item()
            assert engine.softplus_hulls == 1
            for t in (-.009, 0., .009):
                assert value.contains(apply(x+t).item())

    v = float(2**54)
    report = _report(lambda x: torch.nn.functional.softplus(x + v - v + 20), [1., 0., 0.],
                     elementary_units=4, split_vjp=True)
    _check(report)
    assert report["propagated"]["softplus_hulls"] > 0


def test_unknown_guard_and_unverified_kernel_are_never_zero():
    v = float(2**54)
    report = _report(lambda x: torch.where(x + v - v > 0, x, -x), [1., 0., 0.], elementary_units=4)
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
        bounded = engine(harmonics, units=4)
        assert len(bounded.periodic) == 1
        s, c, _ = bounded.run(y, x)
        assert 1.e-15 < s[0].rad() < 1.e-14
        assert all(v.contains((-1)**k) and v.rad() < 1.e-14 for k, v in enumerate(c.flat))
        for sign in (1., -1.):
            t = torch.tensor([sign*1e-16], dtype=torch.double)
            observed, observed_c, _ = harmonics(t, -torch.ones_like(t))
            assert s[0].contains(observed.item())
            assert all(v.contains(w.item()) for v, w in zip(c.flat, observed_c.flatten(), strict=True))
        raw = engine(lambda a, b: (torch.atan2(a, b), torch.atan2(a, b).sin()))
        assert raw.run(y, x)[0].item().rad() > 3
        half = engine(lambda a, b: (torch.atan2(a, b) * .5).sin())
        assert not half.periodic
        assert not engine(lambda a, b: (torch.atan2(a, b)*.5).sin(), units=4).periodic
        assert half.run(y, x).item().rad() >= 1

        def extra_reader(a, b):
            angle = torch.atan2(a, b)
            return angle.cos(), angle.unsqueeze(0)

        assert not engine(extra_reader).periodic


def test_inverse_deviation_recovers_only_proved_nonnegative_moments():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, array, balls

    def weighted(x, w):
        m = x.square().mean(-1).view(1, 2)
        return torch.rsqrt(m @ w + 1.e-5)

    w = torch.ones(2, 1, dtype=torch.double)
    x = torch.ones(2, 2, dtype=torch.double)
    with flint.ctx.workprec(160):
        engine = Interpreter(make_fx(weighted)(x, w), x.dtype, 4)
        uncertain = array([[flint.arb(0, 1.e5)]*2]*2)
        out = engine.run(uncertain, balls(w)).item()
        assert out.is_finite() and out.contains(1.e-5**(-.5)) and out.contains((2.e10+1.e-5)**(-.5))
        with pytest.raises(ValueError, match="strictly positive"):
            engine.run(uncertain, balls(-w))


def test_sigmoid_is_finite_across_a_wide_ball():
    from enerzyme.models.mp.recipe.roundoff_arithmetic import _sigmoid

    s = _sigmoid(flint.arb(0, 1.e9))
    assert s.is_finite() and s.contains(.5) and s.lower() > -.001 and s.upper() < 1.001
    assert _sigmoid(flint.arb(-1000)).is_finite()


@pytest.mark.parametrize("permuted", [True, False])
def test_weighted_rms_requires_its_own_rows(permuted):
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, array, balls

    def normalize(x, weights, gain):
        moments = x.square().mean(-1, True)
        if permuted:
            rows = moments.view(1, 2, 2)
        else:
            rows = moments.permute(2, 1, 0)
        variance = torch.bmm(weights, rows).view(2, 1, 1)
        return x * (torch.rsqrt(variance+1.e-5)*gain)

    x = torch.ones(2, 2, 3)
    weights = torch.full((1, 1, 2), .5)
    gain = torch.ones(1, 2, 3)
    with flint.ctx.workprec(160):
        engine = Interpreter(make_fx(normalize)(x, weights, gain), x.dtype, 4)
        wide = array([flint.arb(0, 100.)]*12).reshape(2, 2, 3)
        out = engine.run(wide, balls(weights), balls(gain))
        assert bool(engine.norm_caps) != permuted
        assert all(t.contains(0) and t.contains(6.**.5) for t in out.flat)
        assert (out[0, 0, 0].upper() > 100.) == permuted
        zeros = engine.run(wide, balls(weights*0), balls(gain))
        assert zeros[0, 0, 0].upper() > 100.


def test_shifted_exp_needs_identical_rows_and_receivers():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, array, balls

    def attention(scores, i, j):
        index = i.view(-1, 1).expand(3, 2)
        m = scores.new_zeros((2, 2)).scatter_reduce(0, index, scores.detach(), "amax")
        return (scores - m.index_select(0, j)).exp()

    x = torch.ones(3, 2)
    ids = torch.tensor([0, 1, 1])
    with flint.ctx.workprec(160):
        wide = array([[flint.arb(0, 200)]*2]*3)
        paired = make_fx(lambda a, b: attention(a, b, b))(x, ids)
        out = Interpreter(paired, x.dtype, 4).run(wide, balls(ids))
        assert all(t.contains(1) and t.upper() < 1.001 for t in out.flat)
        rev = ids.flip(0)
        different = make_fx(attention)(x, ids, rev)
        with pytest.raises(ValueError, match="overflow"):
            Interpreter(different, x.dtype, 4).run(wide, balls(ids), balls(rev))


def test_scatter_denominator_needs_an_actual_winner_per_group():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, array, balls

    x = torch.ones(3, 2)
    ids = torch.tensor([0, 1, 1])
    for mismatch in ("none", "include_self", "index", "read", "zero_window"):
        def attention(scores, i, j, win):
            index = i.view(-1, 1).expand(3, 2)
            m = scores.new_zeros((2, 2)).scatter_reduce(
                0, index, scores.detach(), "amax", include_self=mismatch == "include_self")
            a = (scores - m.index_select(0, i)).exp() * win
            rows = (j if mismatch == "index" else i).unsqueeze(-1).expand(3, 2)
            z = torch.zeros(2, 2).scatter_add_(0, rows, a) + 1.e-16
            return a / z.index_select(0, j if mismatch == "read" else i)

        window = torch.full_like(x, .5)
        if mismatch == "zero_window":
            window[0] = 0
        args = (ids, ids.flip(0), window)
        with flint.ctx.workprec(160):
            engine = Interpreter(make_fx(attention)(x, *args), x.dtype, 4)
            inputs = (array([[flint.arb(0, 200)]*2]*3), *map(balls, args))
            if mismatch == "none":
                out = engine.run(*inputs)
                assert len(engine.winner_floors) == 1
                assert all(t.contains(1) and t.contains(0) and t.upper() < 1.01 for t in out.flat)
            else:
                with pytest.raises(ValueError, match="singular"):
                    engine.run(*inputs)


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
