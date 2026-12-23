"""Signed local-defect propagation on a fixed CPU VJP."""

import json
import math

import pytest
import torch

from enerzyme.models.mp.recipe import analyze_roundoff

flint = pytest.importorskip("flint")


class Energy(torch.nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, data):
        x = data["Ra"]
        e = self.f(x).sum().view(1)
        return {"E": e, "Fa": -torch.autograd.grad(e.sum(), x)[0]}


def analyze(f, *, dtype=torch.float32, **options):
    x = torch.tensor([[1., -.2, .35], [.45, 1., .01]], dtype=dtype)
    report = analyze_roundoff(Energy(f).eval(), {"Ra": x}, **options)
    json.dumps(report, allow_nan=False)
    return report


def _check(report):
    s = report["saved_forward"]
    t = s["transfer"]
    assert t["status"] == "conditional_on_saved_forward", t
    assert t["sites"] > 0 and t["slots"] >= t["sites"]
    for k in ("max_abs", "frobenius"):
        assert t["reverse"][k] >= s["reverse"][k]
        assert t["Fa"][k] >= report["observed"]["Fa"][f"{k}_lower"]
    return t


def test_adjoint_reused_with_opposite_signs_cancels_before_magnitude():
    report = analyze(lambda x: torch.nn.functional.silu(x-x), elementary_units=4, adjoint_transfer=True)
    t = _check(report)
    base = report["saved_forward"]["propagated"]["reverse"]
    assert 0 <= t["reverse"]["frobenius"] < 1.e-5*base["frobenius"]


@pytest.mark.parametrize("block_size", [None, 2, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("f", [
    lambda x: (x.softmax(-1)*x.square()).sum(),
    lambda x: torch.nn.functional.layer_norm(x, (3,)).cos(),
    lambda x: torch.nn.functional.silu(x)*torch.tanh(x),
    lambda x: torch.nn.functional.softplus(x) / (x.square()+1.),
    lambda x: torch.nn.functional.softplus(x, beta=.5) * torch.nn.functional.gelu(x),
    lambda x: torch.add(x.relu(), x.exp(), alpha=-.3),
    lambda x: (x.T @ x).square() + (x.T @ x)*x.sum(),
    lambda x: (x.expand(4, -1, -1).mean(0) * x.sigmoid()).square(),
    lambda x: torch.linalg.cross(x, x.roll(1, 0)).sin(),
    lambda x: x[[0, 0, 1]].square() + x.index_select(0, torch.tensor([1, 0, 0])).cos(),
    lambda x: torch.stack([x, x.roll(1, 0)]).bmm(torch.stack([x.T, x.T])).cos(),
    lambda x: torch.sin(x) * (x > 0),
    lambda x: (x > 0) * torch.cos(x),
    lambda x: torch.zeros_like(x).scatter_reduce(
        0, torch.zeros_like(x, dtype=torch.long), x, "amax").square(),
])
def test_signed_enclosures_include_observed_reverse_gap(f, dtype, block_size):
    result = _check(analyze(f, dtype=dtype, elementary_units=8, adjoint_transfer=True,
                            adjoint_block_size=block_size))
    if block_size:
        assert result["ellipsoids"]["block_size"] == block_size
        assert result["ellipsoids"]["rows"] >= result["sites"]


def test_resolution_retries_are_separate_from_the_simulated_dtype():
    def cancellation(x):
        return (x.exp()+2.**110)-2.**110

    coarse = analyze(cancellation, dtype=torch.float64, bits=80, max_reference_bits=80)
    assert not coarse["observed"]["E"]["resolved"]
    assert coarse["observed"]["E"]["frobenius_lower"] == 0
    improved = analyze(cancellation, dtype=torch.float64, bits=80)
    reference = improved["real_reference"]
    assert improved["bits"] == 80 and 80 < reference["bits"] <= 160
    assert len(reference["attempts"]) >= 2
    gap = improved["observed"]["E"]
    assert gap["resolved"] and gap["frobenius_lower"] > 1.
    assert math.isclose(gap["frobenius"], gap["frobenius_lower"], rel_tol=1.e-8)


def test_transfer_and_precision_options_are_checked():
    with pytest.raises(ValueError, match="elementary_units"):
        analyze(torch.sin, adjoint_transfer=True)
    with pytest.raises(ValueError, match="max_reference_bits"):
        analyze(torch.sin, bits=160, max_reference_bits=80)
    with pytest.raises(ValueError, match="booleans"):
        analyze(torch.sin, split_vjp="yes")
    for width in (0, True, 1.5, 257):
        with pytest.raises(ValueError, match="adjoint_block_size"):
            analyze(torch.sin, elementary_units=4, adjoint_block_size=width)
    with pytest.raises(ValueError, match="elementary_units"):
        analyze(torch.sin, adjoint_block_size=16)


def test_norm_enclosure_counts_broadcasts_and_overlapping_gathers():
    import numpy as np
    from enerzyme.models.mp.recipe.roundoff.arithmetic import array
    from enerzyme.models.mp.recipe.roundoff.norms import enclose, norm, operator_norm

    arb = flint.arb
    with flint.ctx.workprec(160):
        zero = array([arb(0)]*2)
        v, count = enclose(np.arange(2), array([arb(0, 5)]*2), zero, zero, arb(2))
        assert count == 2 and norm(v) == 2
        weights = array([[arb(3), arb(1)], [arb(-4), arb(1)]])
        assert norm(v, weights) == 10
        assert norm(v[[0, 1, 0, 0, 0]]) == 4
        w, _ = enclose(np.arange(2, 4), array([arb(0, 3)]*2), zero, zero, arb(1))
        joined = norm(np.concatenate([v, w]))
        assert joined >= arb(5).sqrt().lower() and joined < 2.24
        a = array([[arb(3), arb(-4)], [arb(4), arb(3)]])
        assert operator_norm(a) == 5
        assert operator_norm(np.stack([a, a*2])) == 10


def test_recenter_charges_are_included_in_new_block():
    import numpy as np
    from enerzyme.models.mp.recipe.roundoff.arithmetic import array
    from enerzyme.models.mp.recipe.roundoff.norms import enclose

    arb = flint.arb
    with flint.ctx.workprec(160):
        v, count = enclose(np.arange(1), array([arb(0, 5)]), array([arb(.25)]),
                           array([arb(1, .5)]), arb(.75))
        assert count == 1
        assert v[0].ball.contains(2.5) and v[0].ball.contains(-.5)


def test_posterior_caps_are_a_separate_named_condition():
    def square(x):
        for _ in range(4):
            x = torch.nn.functional.silu(x) + x
        return x.square()

    report = analyze(square, elementary_units=8, adjoint_caps=True, adjoint_transfer=True)
    saved = report["saved_forward"]
    primary = _check(report)
    posterior = saved["capped_transfer"]
    assert posterior["status"] == "conditional_on_saved_forward_and_adjoint_caps"
    assert "internal_caps" not in primary and "internal_caps" in posterior
    assert "this run" in posterior["assumption"]
    for metric in ("max_abs", "frobenius"):
        assert posterior["reverse"][metric] >= saved["reverse"][metric]
    only = analyze(square, elementary_units=8, adjoint_caps=True)["saved_forward"]
    assert "transfer" not in only and only["capped_transfer"] == posterior
    with pytest.raises(ValueError, match="elementary_units"):
        analyze(square, adjoint_caps=True)


def test_fp64_accumulation_and_two_downcasts_have_separate_budgets():
    def fn(x):
        return (x.double()*(1+2.**-25)).float()

    report = analyze(fn, elementary_units=4, adjoint_transfer=True)
    detail = report["real_reference"]["explicit_casts"]
    assert list(detail.values()).count("torch.float32") == 2
    assert list(detail.values()).count("torch.float64") == 2
    assert report["observed"]["Fa"]["max_abs"] == 2.**-25
    assert report["saved_forward"]["reverse"]["max_abs"] == 2.**-25
    assert report["saved_forward"]["forward"]["max_abs"] == 0
    assert 2.**-25 <= _check(report)["reverse"]["max_abs"] < 1.e-7
    assert report["propagated"]["status"] == "conditional"

    def average(x):
        return x.double().mean(-1).float()

    _check(analyze(average, elementary_units=4, adjoint_transfer=True))


def test_local_widening_is_exact_but_narrowing_and_mixed_components_still_refused():
    report = analyze(lambda x: (x.double()+x).float(), elementary_units=4, adjoint_transfer=True)
    assert report["real_reference"]["fp64_promotions"]
    _check(report)
    for fn in (lambda x: x.double().sum()+x, lambda x: x.bfloat16().float(),
               lambda x: (x.double() + x.double()).sum(), lambda x: x.to(torch.complex128).abs().float()):
        with pytest.raises(ValueError, match="Mixed"):
            analyze(fn, elementary_units=4)


def test_fixed_linspace_knots_are_recorded_as_operands():
    report = analyze(lambda x: (x - torch.linspace(0., .7, 3)).square(),
                     elementary_units=4, adjoint_transfer=True)
    assert report["real_reference"]["fixed_grids"] == ["linspace"]
    _check(report)


def test_explicit_wide_reduction_and_frozen_fp64_operand():
    table = torch.tensor([1., 2., 3.], dtype=torch.double)

    def fn(x):
        return (x.sum(-1, keepdim=True, dtype=torch.double)*table).float()

    report = analyze(fn, elementary_units=4, adjoint_transfer=True)
    assert report["real_reference"]["fp64_reductions"]
    assert report["real_reference"]["fp64_tables"]
    _check(report)


def test_reference_retries_finite_balls_wider_than_the_json_format():
    def cancellation(x):
        return ((x/3*3-x)*2.**100).exp()

    with pytest.raises(ValueError, match="reporting range"):
        analyze(cancellation, dtype=torch.double, bits=80, max_reference_bits=80)
    improved = analyze(cancellation, dtype=torch.double, bits=80, max_reference_bits=320)
    attempts = improved["real_reference"]["attempts"]
    assert attempts[0] == dict(bits=80, reason="finite_enclosure_outside_reporting_range")
    assert improved["observed"]["Fa"]["resolved"]


def test_optional_split_failure_keeps_the_complete_reference():
    class NoCut(torch.nn.Module):
        def forward(self, fields):
            x = fields["Ra"]
            return {"E": x.sum().reshape(1), "Fa": -torch.ones_like(x)}

    model = NoCut().eval()
    report = analyze_roundoff(model, {"Ra": torch.rand(2, 3)}, split_vjp=True, elementary_units=4)
    assert report["saved_forward"]["status"] == "unknown"
    assert "unit seed" in report["saved_forward"]["reason"]
    assert report["propagated"]["status"] == "conditional"
    assert report["observed"]["Fa"]["frobenius"] == 0


def test_finite_safe_softmax_and_fixed_log_grid():
    def fn(x):
        return torch.ops.aten._safe_softmax.default(x, -1) * torch.logspace(-2., 1., 3)
    report = analyze(fn, elementary_units=4, adjoint_transfer=True)
    assert report["real_reference"]["fixed_grids"] == ["logspace"]
    _check(report)


def test_directional_enclosures_cover_box_vertices_under_all_signed_maps():
    from itertools import product
    import numpy as np
    from enerzyme.models.mp.recipe.roundoff.arithmetic import array
    from enerzyme.models.mp.recipe.roundoff.ellipsoids import Ellipsoids
    from enerzyme.models.mp.recipe.roundoff.norms import enclose

    arb = flint.arb
    joint = Ellipsoids(3)
    offset = 0

    def stage(local, sources=()):
        nonlocal offset
        zeros = np.full(local.shape, arb(0))
        ids = np.arange(offset, offset+local.size).reshape(local.shape)
        offset += local.size
        slots, _ = enclose(ids, np.full(local.shape, arb(0, 1.e6)),
                           local, zeros, arb(1.e6))
        joint.refine(slots, local, zeros, sources)
        return slots

    # Three independent scalar errors feed a repeated gather. The two
    # signed maps have a null direction. A diagonal-only envelope loses it.
    x = stage(array([[arb(1), arb(2), arb(3)]]))
    right = np.array([[1, 2, 0], [-1, 0, 2], [4, 1, 3], [0, 1, 1]], dtype=object)
    left = np.array([[2, 3], [-1, 4]], dtype=object)
    select = [0, 2, 2, 1]
    a = stage(np.full((1, 3), arb(0)), [(x[:, select], right, "right")])
    b = stage(np.full((2, 3), arb(0)), [(a, 1, None), (a, np.array([[-1], [2]]), None)])
    c = stage(np.full((2, 3), arb(0)), [(b, left, "left")])
    targets = np.array([[0, 1, 0], [2, 1, 0]])
    d = stage(np.full((3,), arb(0)), [(c, 1, targets)])
    assert all(v.ball.contains(0) and v.ball.rad() < 1.e-30 for v in b[0])
    directions = list(product((-2, 0, 1), repeat=3))
    for vertex in product((-1, 1), (-2, 2), (-3, 3)):
        y = np.array(vertex, dtype=object)[select] @ right
        z = left @ np.stack((y*0, 3*y))
        t = np.zeros(3, dtype=object)
        np.add.at(t, targets, z)
        for values, exact in ((a[0], y), (c[0], z[0]), (c[1], z[1]), (d, t)):
            assert all(v.ball.contains(int(q)) for v, q in zip(values, exact, strict=True))
            gram = values[0].row.gram
            for u in directions:
                sq = sum((gram[i, j]*u[i]*u[j] for i in range(3) for j in range(3)), arb(0))
                assert int(np.dot(u, exact))**2 <= sq.upper()
    assert joint.maps and joint.tightened and joint.rows


def test_directional_transfer_is_available_without_posterior_caps():
    def fn(x):
        h = x.unsqueeze(0).repeat((2, 1, 1))
        return h.sin().mean(dim=(1, 2)).square()

    result = _check(analyze(fn, elementary_units=4, adjoint_block_size=2))
    assert result["ellipsoids"]["rows"] > 0
    assert "internal_caps" not in result


def test_shared_branch_elimination_preserves_other_inputs_and_fresh_error():
    from itertools import count, product

    from enerzyme.models.mp.recipe.roundoff.arithmetic import array
    from enerzyme.models.mp.recipe.roundoff.ellipsoids import Ellipsoids
    from enerzyme.models.mp.recipe.roundoff.norms import enclose

    arb = flint.arb
    ids = count(1)
    joint = Ellipsoids(1)

    def step(local, *sources, shift=0):
        nominal = array([arb(0, shift)])
        radius = array([arb(local)])
        slots, _ = enclose(array([next(ids)]), array([arb(0, 10000)]), radius, nominal, arb(10000))
        joint.refine(slots, radius, nominal, [(v, c, None) for v, c in sources])
        return slots

    # a=2x+e1, b=y-x+e2, c=a+2b+e3. The large x error cancels.
    # Keep the second source, local errors and nominal recentering.
    x, y = step(200), step(2)
    a = step(1, (x, 2), shift=.5)
    b = step(1, (x, -1), (y, 1))
    c = step(.5, (a, 1), (b, 2))
    assert joint.stats()["selected"] == 1
    assert float(c[0].ball.rad()) == pytest.approx(8.)
    for u, v, e, f, g in product((-200, 200), (-2, 2), (-1.5, 1.5), (-1, 1), (-.5, .5)):
        exact = 2*u+e+2*(v-u+f)+g
        assert c[0].ball.contains(exact)
        assert c[0].row.gram[0, 0].upper() >= exact**2


def test_directional_join_with_a_direct_path_can_cancel_an_entire_row():
    from enerzyme.models.mp.recipe.roundoff.arithmetic import array
    from enerzyme.models.mp.recipe.roundoff.ellipsoids import Ellipsoids
    from enerzyme.models.mp.recipe.roundoff.norms import enclose

    arb = flint.arb
    joint = Ellipsoids(2)

    def apply(index, fresh, *sources):
        zeros, local = array([arb(0)]*2), array([arb(fresh)]*2)
        slots, _ = enclose(array([index, index+1]), array([arb(0, 1000)]*2), local, zeros, arb(1000))
        joint.refine(slots, local, zeros, sources)
        return slots

    a = apply(1, 1)
    b = apply(3, 0, (a[::-1], 1, None))
    c = apply(5, 0, (b, 2, None))
    d = apply(7, 0, (c[::-1], 1, None), (a, -2, None))
    assert all(x.ball.is_zero() for x in d)
    assert d[0].row.gram is None and joint.stats()["selected"] == 1


@pytest.mark.parametrize("width,sizes", [
    (1, [1]*12), (3, [3, 1]*3), (4, [4]*3), (5, [5, 5, 2]), (10, [10, 2]), (64, [12]),
])
@pytest.mark.parametrize("whole_axes", [False, True])
def test_directional_blocks_fold_split_channels_and_preserve_signed_maps(width, sizes, whole_axes):
    import numpy as np
    from enerzyme.models.mp.recipe.roundoff.ellipsoids import _Row, _blocks
    from enerzyme.models.mp.recipe.roundoff.norms import Slot

    # Union of two dense, one pointwise, and one overlapping scatter path.
    # Build the exact columns independently by applying them to basis vectors.
    shape = (2, 3, 4)
    origin = _Row(11, 2, flint.arb_mat([[1, 0], [0, 1]]))
    src = np.array([Slot(i, None, None, None, origin) for i in (11, 12)], dtype=object)
    a = np.arange(12).reshape(2, 3, 2) % 2
    b = np.arange(16).reshape(2, 4, 2).swapaxes(-2, -1) % 2
    left = np.arange(6).reshape(1, 3, 2) - 3
    right = np.arange(16).reshape(2, 2, 4) - 8
    weight = np.arange(12).reshape(3, 4) - 6
    # Repeated destinations on both sides of a block boundary.
    targets = (np.arange(32)*17 % 24)[::-1]
    sel = targets % 2
    terms = [(src[a], right, "right"), (src[b], left, "left"),
             (src[b[:, :1]], weight, None), (src[sel], -1, targets)]
    expected = []
    for col in np.eye(2, dtype=int):
        values = col[a] @ right + left @ col[b] + col[b[:, :1]]*weight
        np.add.at(values.reshape(-1), targets, -col[sel])
        expected.append(values.reshape(-1))
    expected = np.column_stack(expected)
    pieces = list(_blocks(shape, width, terms, whole_axes=whole_axes))
    if whole_axes and 4 < width < 12:
        sizes = [4]*3
    assert [s.stop-s.start for s, _ in pieces] == sizes*2
    assert [i for s, _ in pieces for i in range(s.start, s.stop)] == list(range(24))
    for s, maps in pieces:
        assert maps[origin] == flint.arb_mat(expected[s].tolist())


def test_joint_channel_groups_fold_a_complete_trailing_axis_only():
    from enerzyme.models.mp.recipe.roundoff.ellipsoids import _blocks

    def sizes(width, whole_axes):
        return [s.stop-s.start for s, _ in _blocks((6, 8, 5, 1), width, [], whole_axes=whole_axes)]

    assert sizes(32, False) == [32, 8]*6
    assert sizes(32, True) == [5]*48
    assert sizes(40, True) == [40]*6


@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_grouped_convolution_and_group_norm_input_vjp(affine, dtype):
    F = torch.nn.functional
    weight = torch.linspace(-.5, .5, 4*2*2, dtype=dtype).reshape(4, 2, 2)
    bias = torch.tensor([.3, -.1, .75, 2.], dtype=dtype) if affine else None
    scale = torch.tensor([1.5, -.4, .25, .5], dtype=dtype) if affine else None

    def fn(x):
        signal = torch.stack([x, x.sin()], dim=1).reshape(1, 4, 3)
        y = F.conv1d(signal, weight, bias, groups=2)
        y = F.group_norm(y, 2, scale, bias)
        z = F.avg_pool2d(y.unsqueeze(-2), (1, 2))
        return z.cos() * z

    r = analyze(fn, dtype=dtype, elementary_units=8, adjoint_block_size=3)
    assert r["propagated"]["status"] == "conditional", r["propagated"]
    assert r["observed"]["Fa"]["frobenius"] < (1.e-4 if dtype == torch.float32 else 1.e-12)
    _check(r)


def test_incomplete_spatial_contracts_are_reported():
    F = torch.nn.functional
    weight = torch.ones(2, 2, 2)
    with pytest.raises(ValueError, match="unit-stride"):
        analyze(lambda x: F.conv1d(x.unsqueeze(0), weight, stride=2))
    with pytest.raises(ValueError, match="global average"):
        analyze(lambda x: F.avg_pool2d(x[None, None], (1, 2)))
    with pytest.raises(ValueError, match="default divisor"):
        analyze(lambda x: F.avg_pool2d(x[None, None], (2, 3), divisor_override=2))


def test_roundoff_discrete_bin_certification():
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls
    from torch.fx.experimental.proxy_tensor import make_fx

    def indices(x):
        return x.floor().long() % 3

    x = torch.tensor([1.4, -1.1, 0., 2.3])
    engine = Interpreter(make_fx(indices)(x), x.dtype, 4)
    assert engine.run(balls(x)).tolist() == indices(x).tolist()
    y = balls(x)
    y[2] = flint.arb(0, .01)
    with pytest.raises(ValueError, match="Ambiguous floor"):
        engine.run(y)
    cast = Interpreter(make_fx(lambda t: t.long())(x), x.dtype, None)
    for value in (1.5, 1 << 63, -(1 << 64)):
        with pytest.raises(ValueError, match="int64 index"):
            cast.run(balls(torch.full_like(x, float(value))))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("fn", [
    lambda x: torch.complex(x, x).abs(),
    lambda x: torch.angle(torch.complex(x, x+2.)),
    lambda x: (torch.complex(x, x.sin()) @ torch.complex(x, x.cos()).mH).real,
    lambda x: torch.view_as_real(torch.complex(x, x.cos())/(1.+x.square())).square(),
    lambda x: torch.view_as_complex(torch.stack([x, 1.+x], -1)).conj().imag.sin(),
])
def test_complex_pairs_preserve_real_gradients(fn, dtype):
    report = analyze(fn, dtype=dtype, elementary_units=8, adjoint_block_size=3)
    assert report["propagated"]["status"] == "conditional", report["propagated"]
    assert report["real_reference"]["complex_pairs"]
    assert report["observed"]["Fa"]["frobenius"] < (1.e-4 if dtype == torch.float32 else 1.e-12)
    _check(report)


def test_unsupported_complex_cases_are_explicit():
    def mutate(x):
        t = torch.complex(x, 1.+x)
        t.real.add_(1.)
        return t.abs()

    with pytest.raises(ValueError, match="read-only"):
        analyze(mutate)
    with pytest.raises(ValueError, match="branch cut"):
        analyze(lambda x: torch.angle(torch.complex(-x.abs(), x-x)))
    with pytest.raises(ValueError, match="real divisors"):
        analyze(lambda x: (torch.complex(x, x) / torch.complex(x, x+2.)).real)


def test_zero_norm_pullback_does_not_expose_its_masked_quotient():
    def fn(x):
        return torch.linalg.vector_norm(torch.stack((x, x-x)), dim=-1)

    report = analyze(fn, elementary_units=4, adjoint_block_size=2, adjoint_caps=True)
    assert report["real_reference"]["masked_ratios"]
    _check(report)
    assert report["saved_forward"]["propagated"]["status"] == "conditional_on_saved_forward"
    assert report["saved_forward"]["capped_transfer"]["status"].endswith("adjoint_caps")


def test_masked_quotient_rejects_wrong_or_modified_guard_and_unmasked_uses():
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls
    from torch.fx.experimental.proxy_tensor import make_fx

    x = torch.tensor([1., 2.])
    d = torch.tensor([0., .5])
    for change in ("none", "wrong", "modified", "leak"):
        def fn(x, d):
            y = x/d
            mask = (x == 0) if change == "wrong" else (d == 0)
            if change == "modified":
                mask.logical_or_(x < 1.)
            safe = y.masked_fill(mask, 3.)
            return safe + y if change == "leak" else safe

        engine = Interpreter(make_fx(fn)(x, d), x.dtype, 4)
        if change == "none":
            value = engine.run(balls(x), balls(d))
            assert value[0] == 3 and value[1].contains(4.)
            denom = balls(d)
            denom[0] = flint.arb(0, 1.e-5)
            with pytest.raises(ValueError, match="Undecided interval guard"):
                engine.run(balls(x), denom)
        else:
            with pytest.raises(ValueError, match="Unbounded operand"):
                engine.run(balls(x), balls(d))


def test_recentered_matrices_dominate_every_direction_after_asymmetric_enclosure():
    from itertools import product

    from enerzyme.models.mp.recipe.roundoff.ellipsoids import _recenter

    arb, matrix = flint.arb, flint.arb_mat
    with flint.ctx.workprec(140):
        roots = matrix([[2, -1], [-1, 3], [3, 2]])
        exact = roots*roots.transpose()
        # A 3 by 3 rank-two form with imprecise off-diagonal entries
        # only in the first row. Midpoint alone loses a true direction.
        box = exact.mid()
        box[0, 1] += arb(-2, 2)
        box[0, 2] += arb(3, 3)
        assert box.contains(exact)
        centre = _recenter(box)
        assert all(t.is_exact() for t in centre.entries())
        assert centre[1, 1] > exact[1, 1] and centre[2, 2] > exact[2, 2]
        assert centre[0, 0] > exact[0, 0]
        midpoint_would_fail = False
        for direction in product(range(-4, 5), repeat=3):
            u = matrix(3, 1, list(direction))
            lower = (u.transpose()*exact*u)[0, 0]
            midpoint_would_fail |= (u.transpose()*box.mid()*u)[0, 0] < lower
            assert (u.transpose()*centre*u)[0, 0] >= lower
        assert midpoint_would_fail


def test_gram_reset_does_not_spend_error_on_exact_null_directions():
    from enerzyme.models.mp.recipe.roundoff.ellipsoids import _recenter

    x = flint.arb_mat([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])
    assert _recenter(x) == x
    u = flint.arb_mat([[1], [1], [1]])
    assert (u.transpose()*_recenter(x)*u)[0, 0].is_zero()
