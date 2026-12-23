"""Joint forward and backward bounds, including independent local perturbations."""

from fractions import Fraction
from itertools import product
import json

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from .test_roundoff_transfer import analyze

flint = pytest.importorskip("flint")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_signed_tape_encloses_all_256_perturbation_vertices(dtype):
    from enerzyme.models.mp.recipe.roundoff.fx import balls
    from enerzyme.models.mp.recipe.roundoff.joint import Joint

    def expression(x):
        a = x+1.
        b = x-.25
        c = a*b
        d = b/a
        h = c*d-b*b
        return h, h+a

    x = torch.tensor([1.75], dtype=dtype)
    graph = make_fx(expression)(x)
    u = Fraction(1, 2**(24 if dtype == torch.float32 else 53))

    def evaluate(errors):
        a = Fraction(11, 4)*(1+errors[0])
        b = Fraction(3, 2)*(1+errors[1])
        c = a*b*(1+errors[2])
        d = b/a*(1+errors[3])
        h = (c*d*(1+errors[4])-b*b*(1+errors[5]))*(1+errors[6])
        return h, (h+a)*(1+errors[7])

    with flint.ctx.workprec(240):
        engine = Joint(graph, dtype, 4, 2)
        outputs = engine.run(balls(x))
        upper = [engine.reverse(t)[0].item().upper() for t in outputs]
        ideal = evaluate([Fraction(0)]*8)
        for signs in product((-u, u), repeat=8):
            for k, value in enumerate(evaluate(signs)):
                delta = abs(value-ideal[k])
                assert outputs[k].item().contains(flint.fmpq(value.numerator, value.denominator))
                assert upper[k] >= flint.arb(flint.fmpq(delta.numerator, delta.denominator)).upper()
        # At first order h = (9/4)*(e2 + e3 + e4 - e5). Both the
        # signed pullback and the rejoined interval must eliminate the
        # e0 and e1 contributions. Neither needs to win the comparison.
        assert engine.joint.stats()["selected"] > 0
        assert max(upper[0], outputs[0].item().rad()) < flint.arb("9.0001")*float(u)


def test_second_order_remainder_survives_a_zero_linearization():
    from enerzyme.models.mp.recipe.roundoff.fx import balls
    from enerzyme.models.mp.recipe.roundoff.joint import Joint

    def expression(x):
        d = (x+1.) - (x*2.)
        return d*d

    x = torch.ones((1, 1))
    engine = Joint(make_fx(expression)(x), x.dtype, 4, 4)
    with flint.ctx.workprec(160):
        result = engine.run(balls(x))
        upper = engine.reverse(result)[0].item()
        # Send the first two rounding errors in opposite directions.
        assert upper >= (4.*2.**-24)**2


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("fn", [
    lambda x: (x.softmax(-1)*x.square()).sum(),
    lambda x: torch.nn.functional.layer_norm(x, (3,)).cos(),
    lambda x: torch.nn.functional.silu(x)*torch.tanh(x),
    lambda x: torch.nn.functional.softplus(x)/(x.square()+1.),
    lambda x: torch.nn.functional.softplus(x, beta=.5) * torch.nn.functional.gelu(x),
    lambda x: torch.add(x.relu(), x.exp(), alpha=-.3),
    lambda x: (x.T @ x).square() + (x.T @ x)*x.sum(),
    lambda x: (x.expand(4, -1, -1).mean(0) * x.sigmoid()).square(),
    lambda x: torch.linalg.cross(x, x.roll(1, 0)).sin(),
    lambda x: x[[0, 0, 1]].square() + x.index_select(0, torch.tensor([1, 0, 0])).cos(),
    lambda x: torch.stack([x, x.roll(1, 0)]).bmm(torch.stack([x.T, x.T])).cos(),
    lambda x: torch.sin(x) * (x > 0),
    lambda x: torch.complex(x, x+1.).angle(),
    lambda x: x.double().mean(-1).to(x.dtype),
])
def test_full_directional_enclosures_include_actual_energy_and_force(fn, dtype):
    report = analyze(fn, dtype=dtype, elementary_units=8, joint_block_size=2)
    assert "saved_forward" not in report
    q = report["propagated"]
    assert q["status"] == "conditional", q.get("reason")
    assert q["ellipsoids"]["block_size"] == 2
    detail = q["joint_transfer"]
    for k in ("E", "Fa"):
        for metric in ("frobenius", "max_abs"):
            assert q[k][metric] == min(detail["interval"][k][metric], detail["signed"][k][metric])
            assert q[k][metric] >= report["observed"][k][metric+"_lower"]
    json.dumps(q, allow_nan=False)


def test_joint_options_and_saved_operands_are_distinct():
    for value in (0, -1, 16., True, 257):
        with pytest.raises(ValueError, match="joint_block_size"):
            analyze(torch.sin, elementary_units=4, joint_block_size=value)
    with pytest.raises(ValueError, match="elementary_units"):
        analyze(torch.sin, joint_block_size=16)
    r = analyze(torch.sin, elementary_units=4, joint_block_size=3, adjoint_block_size=2)
    assert r["propagated"]["ellipsoids"]["block_size"] == 3
    assert r["saved_forward"]["transfer"]["ellipsoids"]["block_size"] == 2
    assert r["propagated"]["ellipsoids"]["partition"] == "whole_axes"
    assert r["saved_forward"]["transfer"]["ellipsoids"]["partition"] == "contiguous"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_length_and_expanded_pullback_include_independent_roundings(dtype):
    from enerzyme.models.mp.recipe.roundoff.fx import balls
    from enerzyme.models.mp.recipe.roundoff.joint import Joint

    def expression(x):
        a = x*.5
        r = ((a*a).sum(-1)+.125).sqrt()
        g = x[..., 0]+.5
        p = (g/(2*r)).unsqueeze(-1).expand_as(a)*a
        return r, p[..., 0]

    def evaluate(t):
        a = .25*t[0]
        b = -.875*t[1]
        s = (a*a*t[2]+b*b*t[3])*t[4]
        r = ((s+.125)*t[5]).sqrt()*t[6]
        g = t[7]
        return r, a*(g/(2*r*t[8])*t[9])*t[10]

    x = torch.tensor([[.5, -1.75]], dtype=dtype)
    graph = make_fx(expression)(x)
    with flint.ctx.workprec(232):
        engine = Joint(graph, dtype, 4, 2)
        values = engine.run(balls(x))
        assert len(engine.lengths.sites["roots"]) == 1
        assert len(engine.lengths.sites["products"]) == 1
        bounds = [engine.reverse(t)[0].item().upper() for t in values]
        nominal = evaluate([flint.arb(1)]*11)
        for terms in product((1-engine.u, 1+engine.u), repeat=11):
            for k, value in enumerate(evaluate(terms)):
                assert values[k].item().contains(value)
                assert bounds[k] >= (value-nominal[k]).abs_upper()


@pytest.mark.parametrize("axis", [-2, -1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_length_uses_same_components_along_each_axis(dtype, axis):
    def f(x):
        t = x*1.5-.015
        return ((t*t).sum(axis)+1.e-8).sqrt()

    report = analyze(f, dtype=dtype, elementary_units=4, joint_block_size=2)
    q = report["propagated"]
    assert q["status"] == "conditional"
    assert len(q["regularized_lengths"]["products"]) == 2
    assert q["Fa"]["frobenius"] >= report["observed"]["Fa"]["frobenius_lower"]


@pytest.mark.parametrize("mismatch", ["axis", "value", "factor", "mutation", "alpha", "cast"])
def test_length_never_pairs_mismatched_operands(mismatch):
    from enerzyme.models.mp.recipe.roundoff.fx import balls
    from enerzyme.models.mp.recipe.roundoff.joint import Joint

    def expression(x):
        t = x.clone()
        q = (t*t).sum(1)
        if mismatch == "alpha":
            q = torch.add(q, .125, alpha=3)
        else:
            q = q+.125
        r = q.sqrt()
        if mismatch == "mutation":
            t.add_(1.)
        w = t+1. if mismatch == "value" else t
        denominator = r.double().float() if mismatch == "cast" else r
        ratio = x[0]/(denominator*(1.5 if mismatch == "factor" else 2))
        return ratio.unsqueeze(0 if mismatch == "axis" else 1).expand_as(t)*w

    x = torch.tensor([[.5, -.75], [.8, .4]])
    graph = make_fx(expression)(x)
    with flint.ctx.workprec(160):
        engine = Joint(graph, x.dtype, 4, 2)
        engine.run(balls(x))
        assert not engine.lengths.sites["products"]
        if mismatch in ("alpha", "mutation"):
            assert not engine.lengths.sites["roots"]


def test_scalar_length_and_underflow_regime():
    def f(x):
        z = x.flatten()
        return ((z*z).sum(-1)+.25).sqrt()

    r = analyze(f, elementary_units=4, joint_block_size=1)["propagated"]
    assert len(r["regularized_lengths"]["products"]) == 2
    r = analyze(lambda x: ((x*x).sum(-1)+2.**-149).sqrt(),
                elementary_units=4, joint_block_size=1)["propagated"]
    assert r["status"] == "conditional"
    assert not r["regularized_lengths"]["roots"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shared_moment_signs_survive_root_and_inverse_root(dtype):
    from enerzyme.models.mp.recipe.roundoff.fx import balls
    from enerzyme.models.mp.recipe.roundoff.joint import Joint

    def expression(x):
        a = 2*x
        t = (a*a).sum(-1)+.125
        u, v = t.sqrt(), t.rsqrt()
        return u, v, u*v

    x = torch.tensor([[.375, -.5]], dtype=dtype)
    with flint.ctx.workprec(240):
        engine = Joint(make_fx(expression)(x), dtype, 4, 2)
        outputs = engine.run(balls(x))
        bounds = [engine.reverse(t)[0].item().upper() for t in outputs]
        centre = flint.arb(1.6875).sqrt()
        ideal = (centre, 1/centre, flint.arb(1))
        # Endpoint choices of independently injected local errors. Use
        # the elementary budget at rsqrt and one unit at sqrt.
        for signs in product((-1, 1), repeat=9):
            q = [1+s*engine.u*(4 if i == 7 else 1) for i, s in enumerate(signs)]
            a, b = .75*q[0], -q[1]
            t = ((a*a*q[2]+b*b*q[3])*q[4]+.125)*q[5]
            u, v = t.sqrt()*q[6], q[7]/t.sqrt()
            for k, value in enumerate((u, v, u*v*q[8])):
                assert outputs[k].item().contains(value)
                assert bounds[k] >= (value-ideal[k]).abs_upper()
        # In sqrt(t)*rsqrt(t) the moment's first variation cancels.
        assert bounds[2] < 6.1*engine.u


@pytest.mark.parametrize("inverse", [False, True])
def test_root_map_retains_untracked_input_gap_and_zero_centre_fallback(inverse):
    import numpy as np
    from enerzyme.models.mp.recipe.roundoff.joint import Joint

    arb = flint.arb
    with flint.ctx.workprec(192):
        graph = make_fx(lambda x: x+1)(torch.ones(1))
        engine = Joint(graph, torch.float32, 4, 2)
        engine.run(np.array([arb(1)]))
        for v in (arb(1, .75), arb(0, 2)):
            result = engine._root_map(np.array([v]), arb(.0625), inverse)
            for t in (arb(.25), arb(1), arb(1.75)):
                z = 1/t.sqrt() if inverse else t.sqrt()
                assert result.item().contains(z)
            assert engine.reverse(result)[0].item() >= abs(arb(.25).sqrt()-1)


@pytest.mark.parametrize("batch", [(), (2,), (2, 3)])
def test_interval_contractions_contain_dyadic_products_of_perturbed_cells(batch):
    import numpy as np

    from enerzyme.models.mp.recipe.roundoff.arithmetic import contract, elementwise
    from enerzyme.models.mp.recipe.roundoff.linearized import _Cell

    # Use exactly representable inputs, perturbations and products. Check
    # multiple corners of a non-square box with strided right operands.
    rng = np.random.default_rng(105)
    x = rng.integers(-16, 17, (*batch, 8, 32))
    y = rng.integers(-16, 17, (*batch, 12, 32)).swapaxes(-2, -1)
    a = elementwise(lambda t: _Cell(int(t), .25), x)
    b = elementwise(lambda t: flint.arb(int(t), .125), y)
    out = contract(a, b)
    assert out.shape == (*batch, 8, 12)
    assert all(type(v) is flint.arb for v in out.flat)
    for _ in range(8):
        exact = (x + rng.choice([-.25, .25], x.shape)) @ (y + rng.choice([-.125, .125], y.shape))
        assert all(v.contains(float(t)) for v, t in zip(out.flat, exact.flat, strict=True))


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("cache", [True, False])
def test_interval_pullback_retains_signs_and_repeated_indices(side, cache):
    import numpy as np

    from enerzyme.models.mp.recipe.roundoff.arithmetic import elementwise
    from enerzyme.models.mp.recipe.roundoff.norms import Slot
    from enerzyme.models.mp.recipe.roundoff.tape import Tape, _push

    rng = np.random.default_rng(419)
    weights = rng.integers(-2, 3, (24, 16))
    shape = (24, 8) if side == "left" else (12, 16)
    dual = rng.integers(-8, 9, shape)
    expected = weights.T @ dual if side == "left" else dual @ weights.T
    indices = rng.integers(1, 51, expected.shape)
    totals = np.zeros(51, dtype=int)
    np.add.at(totals, indices, expected)

    tape = Tape()
    if not cache:
        tape._cache_entries = 0
    slots = elementwise(lambda i: Slot(int(i), None, None, None), indices)
    balls = lambda m: elementwise(lambda t: flint.arb(int(t)), m)
    tape.record("projection", np.zeros(shape), [(slots, balls(weights), side)])
    maps = tape.entries[0][2]
    assert isinstance(maps[0][1], flint.arb_mat) == cache
    pending = np.full(51, flint.arb(0))
    _push(pending, balls(dual), maps)
    assert all(v == int(t) for v, t in zip(pending, totals, strict=True))


def test_dual_recentering_charges_interval_width_before_signed_cancellation():
    import numpy as np

    from enerzyme.models.mp.recipe.roundoff.arithmetic import elementwise
    from enerzyme.models.mp.recipe.roundoff.norms import Slot
    from enerzyme.models.mp.recipe.roundoff.tape import Tape

    # A^2 = 0. For x[i] = A x[i-1] + d[i], |d[i]| <= 1, the last
    # coordinate has sharp bound 1 + 2a over the entire chain. Squaring
    # a takes more than 64 bits, so the dual cancellations incur width.
    with flint.ctx.workprec(64):
        zero, one = flint.arb(0), flint.arb(1)
        a = 2+one/(2**44)
        weight = np.asarray([[a, a], [-a, -a]], dtype=object)
        tape = Tape()
        slots = None
        for k in range(80):
            sources = [] if slots is None else [(slots, weight, "right")]
            indices = tape.record(f"stage{k}", np.full((1, 2), one), sources)
            slots = elementwise(lambda i: Slot(i, flint.arb(0, 6), zero, None), indices)
            tape.enclose_difference(slots)
        radii, _ = tape.reverse(slots)
        assert all(v >= 1+2*a and v < 5.00000001 for v in radii.flat)
        assert 0 < tape.dual_remainder < 1.e-10
        # Plain interval products are also safe, but accumulate numerical
        # width down a chain whose exact long-range gain is zero.
        tape.diameters.clear()
        loose, _ = tape.reverse(slots)
        assert all(v > 1.e8 for v in loose.flat)
        assert tape.dual_remainder.is_zero()


@pytest.mark.parametrize("shape", [(), (2,)])
def test_full_diameter_replaces_the_map_and_the_remainder_together(shape):
    import numpy as np

    from enerzyme.models.mp.recipe.roundoff.arithmetic import elementwise
    from enerzyme.models.mp.recipe.roundoff.norms import Slot
    from enerzyme.models.mp.recipe.roundoff.tape import Tape

    # x in [-1,1]. The first coordinate y = -x admits the loose expansion
    # y = 32x + r with |delta r| <= 66. Substituting a bound of 2 for
    # |delta y| while keeping the map would cancel with the other path
    # in y - 32x and yield 2 for a difference that can reach 66.
    with flint.ctx.workprec(96):
        arb = flint.arb
        tape = Tape()

        def record(name, local, radius, maps):
            indices = tape.record(name, np.array(local, dtype=object), maps)
            slots = elementwise(lambda i, r: Slot(i, arb(0, r), arb(0), None), indices, radius)
            tape.enclose_difference(slots, limit_residual=True)
            return slots

        x = record("x", np.full(shape, arb(2)), arb(1), [])
        local = np.full(shape, arb(0))
        local.flat[0] = arb(66)
        radius = np.full(shape, arb(32))
        radius.flat[0] = arb(1)
        y = record("y", local, radius, [(x, 32, None)])
        z = record("z", np.full(shape, arb(0)), arb(33), [(y, 1, None), (x, -32, None)])
        bounds, costs = tape.reverse(z)
        assert 66 <= bounds.flat[0] < 66.000001
        # A second component has y = 32x. Preserve its exact cancellation.
        assert all(v.is_zero() for v in bounds.flat[1:])
        assert 2 <= costs["y"] < 2.000001 and costs["x"] == 64
        assert sum(int(mask.sum()) for mask in tape.stops.values()) == 1
        with pytest.raises(ValueError, match="latest map"):
            tape.enclose_difference(y, limit_residual=True)


def test_square_uses_identical_operands_and_single_sided_remainders():
    from enerzyme.models.mp.recipe.roundoff.fx import array, balls
    from enerzyme.models.mp.recipe.roundoff.joint import Joint

    def expression(x):
        return x*x, x.square(), x*x.flip(0)

    x = torch.ones(2)
    with flint.ctx.workprec(192):
        engine = Joint(make_fx(expression)(x), x.dtype, 4, 2)
        products = engine.run(array([flint.arb(0, 1)]*2))
        for value in products[:2]:
            assert all(t.contains(0) and t.contains(1) and not t.contains(-.01) for t in value)
            assert all(t.upper() < 1.01 for t in engine.reverse(value)[0])
        assert all(t.contains(-1) and t.contains(1) for t in products[2])
        # A source with zero deviation still pays for the product.
        square = engine.run(balls(x))[0]
        assert all(t.contains(1+engine.u) for t in square)


def _grouped(x):
    ids = torch.zeros(2, dtype=torch.long)
    scores = 2*x
    index = ids.view(-1, 1).expand_as(scores)
    peak = scores.new_zeros((1, 1)).scatter_reduce(
        0, index, scores.detach(), "amax", include_self=False)
    a = (scores-peak.index_select(0, ids)).exp()
    dest = ids.unsqueeze(-1).expand_as(scores)
    z = torch.zeros((1, 1), dtype=x.dtype).scatter_add_(0, dest, a)+.125
    return a/z.index_select(0, ids), peak


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("tied", [False, True])
def test_joint_grouped_exponential_encloses_independent_roundings(dtype, tied):
    from enerzyme.models.mp.recipe.roundoff.fx import balls
    from enerzyme.models.mp.recipe.roundoff.joint import Joint
    from enerzyme.models.mp.recipe.roundoff.linearized import _Cell

    x = torch.tensor([[.75], [.75 if tied else -.5]], dtype=dtype)
    graph = make_fx(_grouped)(x)
    with flint.ctx.workprec(192):
        engine = Joint(graph, dtype, 4, 2)
        out, peak = engine.run(balls(x))
        assert len(engine.winner_floors) == 1
        assert isinstance(peak.item(), _Cell) is not tied
        assert all(isinstance(t, _Cell) for t in out.flat)
        bounds = engine.reverse(out)[0]

        def evaluate(signs):
            a, b, shift, p, q, total, eps, left, right = [
                1+s*engine.u*(4 if i in (3, 4) else 1) for i, s in enumerate(signs)]
            a, b = 1.5*a, (1.5 if tied else -1)*b
            m = max(a, b)
            # One difference vanishes, whichever input wins.
            p *= ((a-m)*shift).exp()
            q *= ((b-m)*shift).exp()
            z = ((p+q)*total+.125)*eps
            return p*left/z, q*right/z

        ideal = evaluate([0]*9)
        for signs in product((-1, 1), repeat=9):
            for k, value in enumerate(evaluate(signs)):
                assert out[k, 0].contains(value)
                assert bounds[k, 0].upper() >= (value-ideal[k]).abs_upper()


def test_joint_grouped_wide_denominator_keeps_floor_and_ratio_cap():
    from enerzyme.models.mp.recipe.roundoff.fx import array
    from enerzyme.models.mp.recipe.roundoff.joint import Joint

    x = torch.ones((2, 1))
    graph = make_fx(_grouped)(x)
    with flint.ctx.workprec(192):
        engine = Joint(graph, x.dtype, 4, 2)
        out, _ = engine.run(array([[flint.arb(0, 200)]]*2))
        assert len(engine.winner_floors) == 1
        for t in out.flat:
            assert t.contains(0) and t.contains(1/1.125) and t.upper() < 1.01


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_joint_grouped_energy_and_executed_vjp(dtype):
    report = analyze(lambda x: _grouped(x[:, :1])[0].square(), dtype=dtype, elementary_units=4, joint_block_size=2)
    assert report["propagated"]["winner_floors"]
    assert report["propagated"]["status"] == "conditional"
    for k in ("E", "Fa"):
        assert report["propagated"][k]["frobenius"] >= report["observed"][k]["frobenius_lower"]


@pytest.mark.parametrize("predicate", [
    lambda x: x >= -1., lambda x: x < 1., lambda x: x == -1., lambda x: x != 1.,
    lambda x: (x >= -1.).logical_and_(x <= 1.),
])
def test_private_mask_encloses_both_branches_and_all_readers(predicate):
    from enerzyme.models.mp.recipe.roundoff.fx import array
    from enerzyme.models.mp.recipe.roundoff.joint import Joint
    from enerzyme.models.mp.recipe.roundoff.linearized import _Cell

    def expression(x):
        mask = predicate(x)
        a, b = 2*x, x[:1].T+.25
        return torch.where(mask, a, b), torch.where(mask, b, a)

    x = torch.tensor([[-1.], [0.], [1.], [2.]])
    graph = make_fx(expression)(x)
    with flint.ctx.workprec(192):
        engine = Joint(graph, x.dtype, 4, 2)
        wide = array([[flint.arb(t, .125 if abs(t) == 1 else 0)] for t in (-1, 0, 1, 2)])
        outputs = engine.run(wide)
        assert len(engine.selection_hulls) == 2
        for out in outputs:
            assert isinstance(out[1, 0], _Cell) and isinstance(out[3, 0], _Cell)
            assert any(type(v) is flint.arb for v in out.flat)
        bounds = [engine.reverse(out)[0] for out in outputs]
        for u, v in product((-.125, 0, .125), repeat=2):
            point = x+torch.tensor([[u], [0.], [v], [0.]])
            for k, y in enumerate(expression(point)):
                delta = (y-expression(x)[k]).abs()
                for i in range(len(x)):
                    assert outputs[k][i, 0].contains(y[i, 0].item())
                    assert bounds[k][i, 0] >= delta[i, 0].item()


@pytest.mark.parametrize("leak", ["output", "alias", "before_write", "after_write"])
def test_undecided_mask_cannot_escape_a_private_selection(leak):
    from enerzyme.models.mp.recipe.roundoff.fx import array
    from enerzyme.models.mp.recipe.roundoff.joint import Joint

    def expression(x):
        mask = x >= -1.
        extra = mask.clone() if leak == "before_write" else mask
        if leak in ("before_write", "after_write"):
            mask = mask.logical_and_(x <= 1.)
        if leak == "alias":
            extra = mask.view(-1)
        return torch.where(mask, x, -x), extra

    with flint.ctx.workprec(192):
        graph = make_fx(expression)(torch.tensor([-1.]))
        engine = Joint(graph, torch.float32, 4, 2)
        with pytest.raises(ValueError, match="Undecided"):
            engine.run(array([flint.arb(-1, .125)]))


def test_possible_selection_rejects_infinite_padding():
    from enerzyme.models.mp.recipe.roundoff.fx import array
    from enerzyme.models.mp.recipe.roundoff.joint import Joint

    def expression(x):
        return torch.where(x < 0., torch.full_like(x, -torch.inf), x)

    with flint.ctx.workprec(192):
        graph = make_fx(expression)(torch.zeros(()))
        engine = Joint(graph, torch.float32, 4, 2)
        assert engine.run(array(flint.arb(0))).item().is_zero()
        with pytest.raises(ValueError, match="Nonfinite masked"):
            engine.run(array(flint.arb(0, .125)))


def test_joint_clamp_vjp_charges_the_derivative_jump():
    report = analyze(lambda x: torch.clamp(1.*x, -1., 1.), elementary_units=4, joint_block_size=2)
    joint = report["propagated"]
    assert joint["status"] == "conditional", joint
    assert len(joint["selection_hulls"]) == 1
    assert joint["Fa"]["max_abs"] >= 1


@pytest.mark.parametrize("width", [2, 4, 8, 16])
def test_singleton_gate_views_preserve_the_channel_partition_and_pullback(width):
    from enerzyme.models.mp.recipe.roundoff.fx import balls
    from enerzyme.models.mp.recipe.roundoff.joint import Joint

    x = torch.arange(18, dtype=torch.float32).reshape(2, 9)/8

    def evaluate(extra):
        def expression(a):
            y = a + .375
            shape = y.shape + (1,)*extra
            gate = (y - .5).reshape(shape)
            signal = (y + .5).reshape(shape)
            return (gate*signal).reshape_as(y)

        engine = Joint(make_fx(expression)(x), x.dtype, 4, width)
        output = engine.run(balls(x))
        sizes = [v.slot.row.size for v in output.flat]
        radii = [v.rad() for v in output.flat]
        bounds = list(engine.reverse(output)[0].flat)
        return sizes, radii, bounds

    with flint.ctx.workprec(192):
        direct = evaluate(0)
        assert direct[0][0] == min(width, 9)
        assert evaluate(1) == evaluate(2) == direct


@pytest.mark.parametrize("width", [2, 4, 8])
def test_rowwise_scalar_projection_matches_individual_dots(width):
    from enerzyme.models.mp.recipe.roundoff.fx import balls
    from enerzyme.models.mp.recipe.roundoff.joint import Joint

    x = torch.arange(2*9*8, dtype=torch.float32).reshape(2, 9, 8)/32
    weights = torch.linspace(-1, 1, 16).reshape(2, 8, 1)

    def evaluate(a, b):
        graph = make_fx(lambda z: torch.bmm(z + .375, b))(a)
        engine = Joint(graph, a.dtype, 4, width)
        out = engine.run(balls(a))
        assert all(v.slot.row.size == 1 for v in out.flat)
        return [v.rad() for v in out.flat], list(engine.reverse(out)[0].flat)

    with flint.ctx.workprec(192):
        rows = evaluate(x, weights)
        assert rows == evaluate(x.reshape(18, 1, 8), weights.repeat_interleave(9, dim=0))


def test_projection_of_shared_coefficients_can_still_group_output_channels():
    from enerzyme.models.mp.recipe.roundoff.fx import balls
    from enerzyme.models.mp.recipe.roundoff.joint import Joint

    x = torch.arange(16, dtype=torch.float32).reshape(2, 8, 1)
    matrix = torch.linspace(-1, 1, 2*9*8).reshape(2, 9, 8)
    graph = make_fx(lambda z: torch.bmm(matrix, z + .375))(x)
    with flint.ctx.workprec(192):
        out = Joint(graph, x.dtype, 4, 4).run(balls(x))
        assert [v.slot.row.size for v in out.flat] == ([4]*8 + [1])*2


def test_transposed_channel_reduction_preserves_shared_source_blocks():
    from enerzyme.models.mp.recipe.roundoff.fx import balls
    from enerzyme.models.mp.recipe.roundoff.joint import Joint

    x = torch.arange(2*3*9, dtype=torch.float32).reshape(2, 3, 9)/32
    weights = torch.linspace(-1, 1, 6).reshape(2, 3, 1)
    graph = make_fx(lambda z: torch.bmm((z + .375).transpose(1, 2).contiguous(), weights))(x)
    with flint.ctx.workprec(192):
        out = Joint(graph, x.dtype, 4, 4).run(balls(x))
        assert [v.slot.row.size for v in out.flat] == ([4]*8 + [1])*2
