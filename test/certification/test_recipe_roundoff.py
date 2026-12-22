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
    with pytest.raises(ValueError, match="atan"):
        _report(torch.atan, [1.])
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


@pytest.mark.parametrize("transpose", [True, False])
def test_inverse_cubes_only_cancel_powers_on_their_own_rows(transpose):
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, array, balls

    def calculation(x, weights, gain):
        means = x.square().mean(-1, True).permute(2, 1, 0)
        inv = torch.rsqrt(torch.bmm(weights, means).view(2, 1, 1) + 1.e-5)
        out = x * (inv * gain)
        dot = ((x * gain) * gain).sum([1, 2], True)
        cube = inv.detach().pow(3)
        adjoint = (dot * -.5) * cube
        row = torch.bmm(weights.transpose(1, 2), adjoint.view(1, 1, 2)).permute(2, 1, 0)
        scaled = row.expand(2, 2, 3) / 3
        factor = x.transpose(0, 1) if transpose else x
        return out, scaled * (factor.pow(1.) * 2.)

    x = torch.ones(2, 2, 3)
    weights = torch.full((1, 1, 2), .5)
    gain = torch.ones(1, 2, 3)
    with flint.ctx.workprec(160):
        engine = Interpreter(make_fx(calculation)(x, weights, gain), x.dtype, 4)
        wide = array([flint.arb(0, 1.e7)]*12).reshape(2, 2, 3)
        _, back = engine.run(wide, balls(weights), balls(gain))
        assert engine.scales.tightened
        assert (back[0, 1, 0].upper() > 1.e8) == transpose
        for v in (0., .002, 1., 1.e5):
            values = x.clone()
            values[0] = v
            values[1] = 1.e6
            expected = calculation(values, weights, gain)[1]
            assert all(t.contains(float(y)) for t, y in zip(back.flat, expected.flatten(), strict=True))
        # An earlier run must never supply a scale after its proof fails.
        engine.run(wide, balls(weights*0), balls(gain))
        assert not engine.scales.tightened


@pytest.mark.parametrize("other_row", [False, True])
def test_pre_rounding_product_cap_requires_row_alignment(other_row):
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, array, balls

    def calculation(x, weights, gain):
        means = x.square().mean(-1, True).permute(2, 1, 0)
        inv = torch.rsqrt(torch.bmm(weights, means).view(2, 1, 1) + 1.e-5)
        factor = x.transpose(0, 1) if other_row else x
        return x * (inv * gain), (factor * 1.e18) * inv.detach().pow(3)

    x, w, gain = torch.ones(2, 2, 3), torch.full((1, 1, 2), .5), torch.ones(1, 2, 3)
    with flint.ctx.workprec(160):
        engine = Interpreter(make_fx(calculation)(x, w, gain), x.dtype, 4)
        wide = array([flint.arb(0, 1.e15)]*12).reshape(2, 2, 3)
        if other_row:
            # One row can be huge while the other has inverse 1/sqrt(eps).
            with pytest.raises(ValueError, match="overflow"):
                engine.run(wide, balls(w), balls(gain))
        else:
            _, result = engine.run(wide, balls(w), balls(gain))
            assert engine.scales.products
            assert all(t.abs_upper() < 1.e24 for t in result.flat)
            assert result[0, 0, 0].contains(float(calculation(x, w, gain)[1][0, 0, 0]))


@pytest.mark.parametrize("unrelated", [False, True])
def test_scalar_product_after_squeeze_requires_the_same_inverse_source(unrelated):
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, array, balls

    def calculation(x, y, weights, gain):
        def rms(t):
            means = t.square().mean(-1, True).permute(2, 1, 0)
            inv = torch.rsqrt(torch.bmm(weights, means).view(1, 1, 1) + 1.e-5)
            return t * (inv * gain), inv.squeeze()

        a, s = rms(x)
        b, t = rms(y)
        return a, b, (x.squeeze() * 1.e18) * (t if unrelated else s).pow(3)

    x = torch.ones(1, 1, 1)
    with flint.ctx.workprec(160):
        engine = Interpreter(make_fx(calculation)(x, x.clone(), x.clone(), x.clone()), x.dtype, 4)
        wide = array([[[flint.arb(0, 1.e15)]]])
        if unrelated:
            with pytest.raises(ValueError, match="overflow"):
                engine.run(wide, wide.copy(), balls(x), balls(x))
        else:
            _, _, back = engine.run(wide, wide.copy(), balls(x), balls(x))
            assert back.shape == () and back.item().abs_upper() < 1.e24


@pytest.mark.parametrize("mismatch", [True, False])
def test_recomputed_layer_norm_uses_the_same_input_and_statistics(mismatch):
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, array, balls

    def calculation(x, other, grad):
        _, mean, inv = torch.native_layer_norm(x, [3], None, None, 1.e-5)
        return torch.ops.aten.native_layer_norm_backward.default(
            grad, other if mismatch else x, [3], mean, inv, None, None, [True, False, False])[0]

    x, other, grad = torch.ones(2, 3), torch.zeros(2, 3), torch.eye(3)[:2]
    with flint.ctx.workprec(160):
        engine = Interpreter(make_fx(calculation)(x, other, grad), x.dtype, 4)
        wide = array([[flint.arb(0, 1.e4)]*3]*2)
        back = engine.run(wide, wide.copy(), balls(grad))
        assert bool(engine.recomputed_norms) != mismatch
        assert (back[0, 0].upper() > 1.e6) == mismatch
        for values in (x, grad, grad*1.e3):
            expected = calculation(values, other, grad)
            assert all(t.contains(float(y)) for t, y in zip(back.flat, expected.flatten(), strict=True))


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


def test_windowed_ratio_caps_only_its_own_numerator():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, array, balls

    def attention(scores, ids, win):
        index = ids.view(-1, 1).expand(3, 2)
        peak = torch.zeros(2, 2).scatter_reduce(0, index, scores.detach(), "amax", include_self=False)
        a = (scores-peak.index_select(0, ids)).exp()*win
        rows = ids.unsqueeze(-1).expand(3, 2)
        d = (torch.zeros(2, 2).scatter_add_(0, rows, a)+1.e-16).index_select(0, ids)
        return a/d, (a*10)/d

    x, ids = torch.ones(3, 2), torch.tensor([0, 1, 1])
    window = torch.tensor([[1.e-5], [1.], [.01]])
    with flint.ctx.workprec(160):
        engine = Interpreter(make_fx(attention)(x, ids, window), x.dtype, 4)
        own, other = engine.run(array([[flint.arb(0, 200)]*2]*3), balls(ids), balls(window))
        assert all(t.upper() < 1.001 for t in own.flat)
        assert other[1, 0].upper() > 100 and other[0, 1].contains(10)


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
    from scripts.audits.audit_recipe_roundoff import audit

    precision = flint.ctx.prec
    plain, optimized = audit("first", dtype=dtype, elementary_units=4, split_vjp=True)
    assert flint.ctx.prec == precision
    for row in (plain, optimized):
        _check(row)
        assert row["observed"]["Fa"]["frobenius"] > 0
    assert plain["operations"] != optimized["operations"]
    assert optimized["observed_order_difference"]["Fa"] <= sum(
        r["propagated"]["Fa"]["frobenius"] for r in (plain, optimized))


def test_diagonal_permutation_and_index_offsets_keep_storage_aliases():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, balls

    def fn(x, ids):
        b = x.new_zeros(12)
        v = b.as_strided((2, 3, 2), (2, 4, 1), 0)
        v.diagonal(1, 1, 2).copy_(x)
        offsets = torch.empty(4, dtype=torch.long)
        offsets[0] = 0
        offsets[1:] = torch.bincount(ids, minlength=3).cumsum(0)
        order = torch.sort(ids, stable=True).indices
        return b, offsets[order], torch.repeat_interleave(ids)

    x = torch.tensor([[.5], [-1.5]])
    ids = torch.tensor([1, 0, 2, 1])
    with flint.ctx.workprec(160):
        engine = Interpreter(make_fx(fn)(x, ids), x.dtype, 4)
        actual = engine.run(balls(x), balls(ids))
        for result, expected in zip(actual, fn(x, ids), strict=True):
            assert result.tolist() == expected.tolist()

        def holes(x):
            a = torch.empty(4, dtype=torch.long)
            a[1:] = x[:3]
            return a[x]

        with pytest.raises(ValueError, match="uninitialized"):
            Interpreter(make_fx(holes)(ids), x.dtype, 4).run(balls(ids))

        def overlap(x):
            return x.new_zeros(4).as_strided((2, 2), (1, 1), 0)

        with pytest.raises(ValueError, match="dense"):
            Interpreter(make_fx(overlap)(x), x.dtype, 4).run(balls(x))


def test_dense_prefix_view_and_out_of_place_scatter_keep_storage_semantics():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, balls

    def fn(x):
        b = x.new_empty_strided((1, 2, 6), (12, 6, 1)).copy_(x)
        w = b.as_strided((3, 1, 2), (2, 6, 1), 0)
        w.copy_(torch.ones_like(w))
        z = x.new_empty_strided((0, 3, 5), (15, 5, 1))
        return b, z

    def scatter(x, index):
        original = x.new_zeros(2, 2)
        result = original.scatter_add(0, index, x)
        return original, result

    x = torch.arange(12, dtype=torch.float).view(1, 2, 6)
    ids = torch.tensor([[0, 1], [0, 0], [1, 1]])
    for function, args in ((fn, (x,)), (scatter, (x.view(6, 2)[:3], ids))):
        with flint.ctx.workprec(160):
            actual = Interpreter(make_fx(function)(*args), x.dtype, None).run(*map(balls, args))
        for result, expected in zip(actual, function(*args)):
            assert result.shape == expected.shape and result.tolist() == expected.tolist()

    def unknown_base(x):
        return x[:, 1:].as_strided((1, 2, 3), (6, 3, 1), 0)

    def offset(x):
        return x.new_zeros(12).as_strided((2, 3), (3, 1), 2)

    for unsupported in (unknown_base, offset):
        with pytest.raises(ValueError, match="strided"):
            Interpreter(make_fx(unsupported)(x), x.dtype, None).run(balls(x))


def test_discrete_sequences_and_undecided_ne_guards():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, balls, array

    def choose(x, i):
        mask = (i % 3 != 0) & ~(i // 2 == 1)
        return x * mask.any(1).float()

    x = torch.tensor([.5, 1.5])
    ids = torch.arange(6).view(2, 3)
    engine = Interpreter(make_fx(choose)(x, ids), x.dtype, 4)
    result = engine.run(balls(x), balls(ids))
    assert all(v.contains(y) for v, y in zip(result, choose(x, ids).tolist(), strict=True))
    test = Interpreter(make_fx(lambda x: x != 0)(x), x.dtype, 4)
    with pytest.raises(ValueError, match="Undecided"):
        test.run(array([flint.arb(0, .1), flint.arb(1)]))


def test_masked_log_sum_only_allows_sentinel_before_exponential():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, balls

    x = torch.tensor([.1, .2, .3])
    mask = torch.tensor([False, True, False])

    def shift(x):
        return x + x.masked_fill(mask, -torch.inf)

    def fn(x):
        return (shift(x) + x).exp()
    result = Interpreter(make_fx(fn)(x), x.dtype, 8).run(balls(x))
    assert result[1].is_zero()
    assert all(v.contains(y) for v, y in zip(result, fn(x).tolist(), strict=True))
    with pytest.raises(ValueError, match="Nonfinite"):
        Interpreter(make_fx(shift)(x), x.dtype, 8).run(balls(x))


def test_error_function_and_fractional_power_vjp():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff_fx import Interpreter, array

    def fn(x):
        y = torch.cat((x.new_zeros(0), x), 1)
        return y.tanh().erf() * torch.roll(y, shifts=1, dims=1) + y.pow(.23)

    _check(_report(fn, [.25, 1.5, 2.], elementary_units=8, split_vjp=True))
    graph = make_fx(lambda x: x.pow(.23))(torch.ones(1))
    with pytest.raises(ValueError, match="positive base"):
        Interpreter(graph, torch.float32, 4).run(array([flint.arb(1, 2)]))
