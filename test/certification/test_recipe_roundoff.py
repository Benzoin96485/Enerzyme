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


def test_capture_reports_force_drift_even_when_the_energies_match():
    calls = iter([1., 1. + 2.**-52])
    with pytest.raises(ValueError, match="Fa has a maximum absolute difference of 2.22045e-16"):
        _report(lambda x: next(calls) * x, [0., 0., 0.])


def test_capture_rejects_same_values_in_a_different_format():
    formats = iter([torch.float64, torch.float32])
    with pytest.raises(ValueError, match=r"E replay has .*torch.float32.*Expected .*torch.float64"):
        _report(lambda x: x.to(next(formats)), [1., 0., 0.])


def test_internal_node_names_are_scoped_to_the_recorded_program():
    a = _report(lambda x: x.square(), [1.])
    b = _report(lambda x: x.square(), [2.], reverse_only=True)
    c = _report(lambda x: x*x, [1.])
    assert len(a["aten_code_sha256"]) == 64
    assert a["aten_code_sha256"] == b["aten_code_sha256"]
    assert a["aten_code_sha256"] != c["aten_code_sha256"]


def _geometry_model():
    from enerzyme.models.layers._base_layer import BaseFFCore
    from enerzyme.models.layers.geometry import DistanceLayer
    from enerzyme.models.layers.gradient import ForceLayer
    from enerzyme.models.mp.rotation_precision import _input_policies

    class Probe(BaseFFCore):
        implicit = False

        def __init__(self):
            super().__init__({"Ra", "Dij", "Q"}, {"E"})
            self.scale = torch.nn.Parameter(torch.tensor(1., dtype=torch.float32))
            self.build([])

        def build(self, layers):
            self.pre_sequence.append(DistanceLayer())
            self.post_sequence.append(ForceLayer())

        def get_output(self, Ra, Dij, Q):
            charge = Q.double() if self.implicit else Q
            return {"E": self.scale * (Dij.square().sum() + (Ra[1, 0] * charge).float())}

    return next(net for name, net, _ in _input_policies(Probe().eval()) if name == "fp32_fp64_geometry")


@pytest.mark.parametrize("joint", [None, 4])
def test_fp64_geometry_rounds_coordinates_distances_and_constant_graph_inputs(joint):
    from enerzyme import certify

    # In real arithmetic E = 2 d^2 + Q d + 6e-30 and F = (4d, -4d-Q).
    # All three narrowings give 1. Holding Q fixed *after* its conversion
    # would understate both the energy and force discrepancies.
    eps = 2.**-25
    data = dict(Ra=[[0., 0., 0.], [1.+eps, 0., 0.]], Za=[1, 1], Q=1.+eps)
    model = _geometry_model()
    result = certify(
        model, data, method="roundoff", elementary_units=4, split_vjp=True, adjoint_block_size=4,
        joint_block_size=joint, compare_fp64=True, fp64_mode="trace", compare_device="cpu",
    )
    assert result.status == "conditional", result.evidence.get("reason")
    evidence = result.evidence
    assert evidence["output_dtypes"] == {"E": "torch.float32", "Fa": "torch.float64"}
    assert not evidence["real_reference"]["stored_casts"]
    assert list(evidence["real_reference"]["explicit_casts"].values()).count("torch.float32") >= 3
    expected = {"E": 6*eps+3*eps**2, "Fa": 41**.5 * eps}
    for key, gap in expected.items():
        assert evidence["observed"][key]["frobenius"] == pytest.approx(gap, abs=1.e-18)
        assert evidence["propagated"][key]["frobenius"] >= gap
        assert evidence["fp64_control"]["vs_real"][key]["frobenius"] < 1.e-13
    saved = evidence["saved_forward"]
    assert saved["transfer"]["status"] == "conditional_on_saved_forward", saved["transfer"].get("reason")
    assert saved["transfer"]["Fa"]["frobenius"] >= expected["Fa"]
    reverse = certify(model, data, method="vjp", elementary_units=4, adjoint_block_size=4)
    assert reverse.status == "conditional_on_saved_forward"
    assert reverse.evidence["observed"]["reverse_Fa"] == saved["reverse"]


def test_geometry_checks_narrowing_overflow_and_rejects_implicit_promotion():
    from enerzyme import certify

    model = _geometry_model()
    data = dict(Ra=[[0., 0., 0.], [1., 0., 0.]], Za=[1, 1], Q=torch.finfo(torch.float32).max)
    result = certify(model, data, method="roundoff", elementary_units=4)
    assert result.status == "unknown" and "overflow" in result.evidence["reason"]
    model.implicit = True
    with pytest.raises(ValueError, match="Mixed operands"):
        certify(model, dict(data, Q=1.), method="roundoff")


def _wide_input_model(fn):
    scale = torch.ones(1, dtype=torch.float32)
    model = _Energy(lambda x: fn(x, scale)).eval()
    model.register_buffer("scale", scale)
    model.precision_input_dtype = torch.float64
    return model


@pytest.mark.parametrize("wide_energy", [True, False])
def test_wide_inputs_charge_narrowing_but_widen_binary32_operands_exactly(wide_energy):
    eps = 2.**-25
    data = {"Ra": torch.tensor([[1.+eps, 0., 0.]], dtype=torch.float64)}

    def fn(x, scale):
        y = (x * scale).float()
        return (y.double() if wide_energy else y).square()

    report = analyze_roundoff(
        _wide_input_model(fn), data, elementary_units=4, split_vjp=True,
        adjoint_block_size=4, joint_block_size=4, compare_device="cpu", compare_fp64=True, fp64_mode="trace",
    )
    assert report["arithmetic"]["input_policy"] == "fp32_fp64_inputs"
    assert report["output_dtypes"]["E"] == ("torch.float64" if wide_energy else "torch.float32")
    assert report["real_reference"]["fp64_promotions"]
    assert report["real_reference"]["explicit_casts"]
    for key, gap in (("E", 2*eps+eps*eps), ("Fa", 2*eps)):
        assert report["observed"][key]["frobenius"] == pytest.approx(gap, abs=1.e-20)
        assert report["propagated"][key]["frobenius"] >= gap
        assert report["fp64_control"]["vs_real"][key]["frobenius"] == 0.
    assert report["saved_forward"]["transfer"]["Fa"]["frobenius"] >= 2*eps


def test_wide_inputs_require_an_explicit_policy_and_never_infer_a_narrowing():
    data = {"Ra": torch.ones((1, 3), dtype=torch.float64)}
    model = _wide_input_model(lambda x, scale: x[0, 0] * scale)
    # A 0-d double with a binary32 vector has a binary32 result.
    with pytest.raises(ValueError, match="Mixed operands"):
        analyze_roundoff(model, data)
    with pytest.raises(ValueError, match="Expected FP64 inputs"):
        analyze_roundoff(model, {"Ra": data["Ra"].float()})
    del model.precision_input_dtype
    with pytest.raises(ValueError, match="Mixed input"):
        analyze_roundoff(model, data)


@pytest.mark.parametrize("joint", [False, True])
def test_local_double_expression_preserves_widening_and_charges_both_returns(joint):
    eps = 2.**-25
    data = {"Ra": torch.ones((1, 1), dtype=torch.float32)}
    model = _Energy(lambda x: ((x.double() + eps) * x).float()).eval()
    report = analyze_roundoff(model, data, elementary_units=4, split_vjp=True,
                              joint_block_size=4 if joint else None, adjoint_block_size=4,
                              compare_fp64=True, fp64_mode="trace")
    assert report["real_reference"]["fp64_promotions"]
    assert report["real_reference"]["explicit_casts"]
    # The final energy and the adjoint of the FP32 factor each round away eps.
    for key in ("E", "Fa"):
        assert report["observed"][key]["frobenius"] == pytest.approx(eps, abs=1.e-20)
        assert report["propagated"][key]["frobenius"] >= eps
        assert report["fp64_control"]["vs_real"][key]["frobenius"] == 0.
    assert report["saved_forward"]["transfer"]["reverse"]["frobenius"] >= eps
    with pytest.raises(ValueError, match="Mixed operands"):
        analyze_roundoff(_Energy(lambda x: x * (x.double()[0, 0] + eps)).eval(), data)


@pytest.mark.parametrize("layer", ["ChargeConservation", "EnergyReduce"])
def test_selected_schnet_reductions_with_float_inputs_support_roundoff(layer):
    from enerzyme import certify
    from enerzyme.certification import load_model
    from enerzyme.models.mp.rotation_precision import _candidates

    model = load_model("schnet", init_seed=105, dtype=torch.float32)
    data = dict(Za=[8, 1, 1], Ra=[[0., 0., 0.], [.96, 0., 0.], [-.24, .93, 0.]], Q=0.)
    # Timing can select a different region on each host. Exercise both.
    candidate = next(net for _, net, policy in _candidates(model, 4, False)
                     if any(r["layer"] == layer for r in policy.get("regions", [])))
    report = certify(candidate, data, method="roundoff", elementary_units=4, bits=160, split_vjp=True)
    assert report.status == "conditional", report.evidence.get("reason")
    assert report.evidence["real_reference"]["fp64_promotions"]
    for key in ("E", "Fa"):
        field = report.checks[key]
        assert field["conditional"]["frobenius"] >= field["observed"]["frobenius"]


def test_wide_inputs_preserve_powers_and_selection_in_double_precision():
    def fn(x, w):
        ratio = (x + w) / (x - w)
        return torch.where(x > 0, ratio.pow(w), w)

    data = {"Ra": torch.full((1, 3), 3., dtype=torch.float64)}
    result = analyze_roundoff(_wide_input_model(fn), data, elementary_units=4)
    # w=1. Each ratio is 2 and its negative coordinate derivative is 1/2.
    assert result["propagated"]["status"] == "conditional"
    sites = result["real_reference"]["fp64_promotions"]
    assert {"add", "sub", "pow", "where"} <= {name.split("_")[0] for name in sites}
    assert result["observed"]["E"]["frobenius"] == 0.
    assert result["observed"]["Fa"]["frobenius"] == 0.


def test_device_and_cpu_must_report_the_same_energy_format(monkeypatch):
    from enerzyme.models.mp.recipe.roundoff import device

    execute = device.execute

    def changed(*args):
        info, values = execute(*args)
        return info, [(e.double(), f) for e, f in values]

    monkeypatch.setattr(device, "execute", changed)
    model = _wide_input_model(lambda x, w: (x * w).float())
    with pytest.raises(ValueError, match="Device execution changed the energy format"):
        analyze_roundoff(model, {"Ra": torch.ones((1, 3), dtype=torch.float64)}, compare_device="cpu")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_polar_splat_pins_the_inactive_longitude_before_cell_selection(dtype):
    from enerzyme.models.spinconv.geometry import _smooth_projection

    index = torch.zeros(1, dtype=torch.long)
    weights = torch.tensor([[1.], [2.], [3.], [4.]], dtype=dtype)

    def fn(x):
        # A single incident edge gives a vanishing frame normal. The
        # longitude of both splats is exactly 6, on an integer boundary.
        _, coefficients, _ = _smooth_projection(
            x, index, x.norm(dim=-1), 4., 1, 6, 12, (index, index), .01)
        return coefficients * weights

    data = {"Ra": torch.tensor([[1., 0., 0.]], dtype=dtype)}
    result = analyze_roundoff(_Energy(fn).eval(), data, elementary_units=4)
    assert result["propagated"]["status"] == "conditional", result["propagated"]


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
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array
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


@pytest.mark.parametrize("trainable", [False, True])
def test_implicit_narrowing_of_stored_double_scalars_is_rejected(trainable):
    # A 0-d FP64 operand with an FP32 array can yield an FP32 result.
    # Older FX captures omit meta["val"] on the stored operand.
    scalar = torch.tensor(1 + 2.**-30, dtype=torch.double, requires_grad=trainable)
    data = {"Ra": torch.ones((1, 1), dtype=torch.float32)}
    with pytest.raises(ValueError, match="Mixed"):
        analyze_roundoff(_Energy(lambda x: x * scalar).eval(), data, elementary_units=4)


def test_joint_where_recovers_missing_stored_operand_metadata(monkeypatch):
    from enerzyme.models.mp.recipe.roundoff import trace

    table = torch.tensor([1.], dtype=torch.double)
    capture = trace.capture_aten

    def without_attributes(*args):
        graph = capture(*args)
        stored = [node for node in graph.graph.nodes if node.op == "get_attr"]
        assert stored
        for node in stored:
            node.meta.pop("val", None)
        return graph

    monkeypatch.setattr(trace, "capture_aten", without_attributes)
    report = _report(lambda x: torch.where(x.square() < 1., x, table), [1., 2., 1.],
                     elementary_units=4, joint_block_size=2)
    joint = report["propagated"]
    assert joint["status"] == "conditional", joint
    assert len(joint["selection_hulls"]) == 2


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
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array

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
        def packed(a, b):
            alpha = torch.atan2(a, b)
            return torch.stack([alpha, b, alpha])

        def bank(a, b):
            angles = packed(a, b)
            m = torch.arange(-1, 2, 1, dtype=b.dtype)
            return (angles.unsqueeze(-1) * m).cos()

        for units in (None, 4):
            batched = engine(bank, units)
            assert len(batched.periodic) == 1
            result = batched.run(y, x)
            assert result[0, 0, 0].contains(-1) and result[0, 0, 0].rad() < 1.e-13
            assert not engine(lambda a, b: (packed(a, b) * .5).sin(), units).periodic

            def escape(a, b):
                row = packed(a, b)
                return row.sin(), row[0]

            assert not engine(escape, units).periodic

            def altered(a, b):
                row = packed(a, b)
                row.mul_(.5)
                return row.cos()

            assert not engine(altered, units).periodic
            join = engine(lambda a, b: torch.cat([torch.atan2(a, b), b]).cos(), units)
            assert len(join.periodic) == 1 and join.run(y, x)[0].contains(-1)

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


@pytest.mark.parametrize("units", [None, 4])
def test_atan2_includes_both_zero_signs_on_the_cut_and_at_the_origin(units):
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

    x = torch.tensor([-1., -0., +0., +1.], dtype=torch.float64)
    z = torch.zeros_like(x)
    with flint.ctx.workprec(180):
        raw = Interpreter(make_fx(lambda y, x: torch.atan2(y, x))(z, x), x.dtype, units)
        wrapped = Interpreter(make_fx(lambda y, x: torch.atan2(y, x).cos())(z, x), x.dtype, units)
        angles = raw.run(balls(z), balls(x))
        cosines = wrapped.run(balls(z), balls(x))
        for k in (0, 1, 2):
            assert angles[k].contains(flint.arb.pi()) and angles[k].contains(-flint.arb.pi())
        assert cosines[0].contains(-1) and cosines[0].rad() < 1.e-12
        assert angles[-1].contains(0) and angles[-1].rad() < 1.e-12
        for k in (1, 2):
            assert cosines[k].contains(1) and cosines[k].contains(-1)


def test_inverse_deviation_recovers_only_proved_nonnegative_moments():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array, balls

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
    from enerzyme.models.mp.recipe.roundoff.arithmetic import _sigmoid

    s = _sigmoid(flint.arb(0, 1.e9))
    assert s.is_finite() and s.contains(.5) and s.lower() > -.001 and s.upper() < 1.001
    assert _sigmoid(flint.arb(-1000)).is_finite()


@pytest.mark.parametrize("permuted", [True, False])
def test_weighted_rms_requires_its_own_rows(permuted):
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array, balls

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
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array, balls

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
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array, balls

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
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array, balls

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
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array, balls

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
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array, balls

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
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array, balls

    x = torch.ones(3, 2)
    ids = torch.tensor([0, 1, 1])
    for mismatch in ("none", "bare", "include_self", "index", "read", "zero_window"):
        def attention(scores, i, j, win):
            index = i.view(-1, 1).expand(3, 2)
            m = scores.new_zeros((2, 2)).scatter_reduce(
                0, index, scores.detach(), "amax", include_self=mismatch == "include_self")
            a = (scores - m.index_select(0, i)).exp()
            if mismatch != "bare":
                a = a * win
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
            if mismatch in ("none", "bare"):
                out = engine.run(*inputs)
                assert len(engine.winner_floors) == 1
                assert all(t.contains(1) and t.contains(0) and t.upper() < 1.01 for t in out.flat)
            else:
                with pytest.raises(ValueError, match="singular"):
                    engine.run(*inputs)


def test_windowed_ratio_caps_only_its_own_numerator():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array, balls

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
    from enerzyme.models.mp.recipe.roundoff.analysis import _check_observation, _compare
    from enerzyme.models.mp.recipe.roundoff.arithmetic import Arithmetic
    from enerzyme.models.mp.recipe.roundoff.fx import _argmin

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
    from pathlib import Path

    from enerzyme.certification import molecular_graph
    from enerzyme.models.mp.recipe import load_recipe
    from example.compiler.verify import build

    recipe = load_recipe(Path(__file__).resolve().parents[2] / "example/compiler/first_network.yaml")
    data = molecular_graph(dict(Za=[8, 1, 6, 7], Ra=[
        [.14, .67, .25], [1.41, .25, .17], [.25, 1.52, .5], [.15, .2, 1.44]]))
    data = {k: v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() else v for k, v in data.items()}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        a, b = [build(recipe, optimize, dtype).eval() for optimize in (False, True)]
    b.load_state_dict(a.state_dict(), strict=True)
    precision = flint.ctx.prec
    reports = [analyze_roundoff(net, data, elementary_units=4, split_vjp=True) for net in (a, b)]
    assert flint.ctx.prec == precision
    for row in reports:
        _check(row)
        assert row["observed"]["Fa"]["frobenius"] > 0
    assert reports[0]["operations"] != reports[1]["operations"]
    fa, fb = [net(dict(data, Ra=data["Ra"].clone().requires_grad_()))["Fa"] for net in (a, b)]
    assert (fa.double()-fb.double()).norm() <= sum(r["propagated"]["Fa"]["frobenius"] for r in reports)


def test_diagonal_permutation_and_index_offsets_keep_storage_aliases():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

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
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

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


def test_single_structure_reduction_rechecks_its_guard_on_replay():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.ops import structure_sum
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

    x, seg = torch.tensor([.5, 1.5]), torch.zeros(2, dtype=torch.long)
    graph = make_fx(lambda v, i: structure_sum(v, i, 1))(x, seg)
    result = Interpreter(graph, x.dtype, 4).run(balls(x), balls(seg))
    assert result[0].contains(2.)
    with pytest.raises(ValueError, match="proved true"):
        Interpreter(graph, x.dtype, 4).run(balls(x), balls(torch.tensor([0, 1])))


def test_discrete_sequences_and_undecided_ne_guards():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls, array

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
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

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
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array

    def fn(x):
        y = torch.cat((x.new_zeros(0), x), 1)
        return y.tanh().erf() * torch.roll(y, shifts=1, dims=1) + y.pow(.23)

    _check(_report(fn, [.25, 1.5, 2.], elementary_units=8, split_vjp=True))
    graph = make_fx(lambda x: x.pow(.23))(torch.ones(1))
    with pytest.raises(ValueError, match="positive base"):
        Interpreter(graph, torch.float32, 4).run(array([flint.arb(1, 2)]))


@pytest.mark.parametrize("function", [
    lambda x: torch.nn.functional.softplus(x, beta=.5, threshold=.7),
    lambda x: torch.nn.functional.gelu(x),
    lambda x: torch.relu(x) + torch.expm1(x),
    lambda x: torch.add(x, x.square(), alpha=.3),
    lambda x: x.pow(10) + x.abs().pow(x),
    lambda x: x.sort(dim=1).values.sin(),
    lambda x: x.max(dim=1).values.sin(),
])
def test_activation_and_indexed_reverse_rules(function):
    _check(_report(function, [-.2, .7, 2.], elementary_units=8, split_vjp=True))


def test_sinc_absolute_budget_at_zeroes_and_unsupported_gelu_variant():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

    x = torch.tensor([0., 1., 1.00001, 2., 3.])
    result = Interpreter(make_fx(torch.sinc)(x), x.dtype, 8).run(balls(x))
    assert all(v.contains(y) for v, y in zip(result, x.sinc().tolist(), strict=True))
    assert result[1].rad() > 1.e-7
    with pytest.raises(ValueError, match="exact GELU"):
        _report(lambda x: torch.nn.functional.gelu(x, approximate="tanh"), [1.])


@pytest.mark.parametrize("include_self", [False, True])
def test_group_maximum_vjp_reuses_winning_occurrence(include_self):
    def fn(x):
        base = x.new_full((1, 2), 1. if include_self else -torch.inf)
        index = torch.tensor([[0, 1, 0]])
        return base.scatter_reduce(1, index, x.exp(), "amax", include_self=include_self).square()

    report = _report(fn, [.1, -.4, .3], elementary_units=8, split_vjp=True)
    _check(report)
    assert report["real_reference"]["verified_maximum_masks"]
    assert report["propagated"]["verified_maximum_masks"] == report["real_reference"]["verified_maximum_masks"]


def test_group_maxima_require_identity_and_separation():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls, array

    def run(values, *, other=False, change_ids=False, mutate=False):
        x = torch.tensor([.2, .3, .4])
        first = torch.tensor([0, 1, 0])
        second = torch.tensor([0, 1, 0])

        def f(x, y, i, j):
            peak = x.new_zeros(2).scatter_reduce(0, i, x, "amax")
            if mutate:
                x.fill_(1.)
            return (y if other else x) == peak.detach().gather(0, j if change_ids else i)

        engine = Interpreter(make_fx(f)(x.clone(), x.clone(), first, second), x.dtype, 4)
        result = engine.run(array(values), array(values), balls(first), balls(second))
        return result.tolist(), len(engine.verified_masks)

    arb = flint.arb
    vals = [arb(.1), arb(.3, .1), arb(.4, .1)]
    assert run(vals) == ([False, True, True], 1)
    assert run([arb(2), arb(-1), arb(2)]) == ([True, False, True], 1)
    for kwargs in (dict(other=True), dict(change_ids=True)):
        with pytest.raises(ValueError, match="Undecided"):
            run(vals, **kwargs)
    assert run(vals, mutate=True) == ([False, False, False], 0)
    with pytest.raises(ValueError, match="Undecided"):
        run([arb(.4, .1), arb(0), arb(.4, .1)])


def test_indexed_writes_must_cover_storage_and_keep_aliases():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

    x = torch.arange(15, dtype=torch.float).reshape(3, 5)
    ids = torch.tensor([2, 0])
    middle = torch.tensor([1])

    def write(x, ids):
        buf = x.new_empty(x.shape)
        buf.index_copy_(0, ids, x[:2])
        buf.index_fill_(0, middle, -1.)
        z = x.new_empty_strided(x.shape, (5, 1)).copy_(buf)
        z.as_strided((3, 2), (5, 1), 3).fill_(7.)
        return z + x

    def hole(x, ids):
        return x.new_empty(x.shape).index_copy_(0, ids, x[:2]) + x

    def run(fn, rows):
        return Interpreter(make_fx(fn)(x, rows), x.dtype, None).run(balls(x), balls(rows))

    assert run(write, ids).tolist() == write(x, ids).tolist()
    with pytest.raises(ValueError, match="uninitialized"):
        run(hole, ids)
    with pytest.raises(ValueError, match="Repeated"):
        run(write, torch.tensor([0, 0]))


def test_order_guards_and_nontrivial_reduction_axis():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls, array

    def order(x):
        i = torch.triu_indices(3, 3)
        return x.max(0).indices, x.min(1, keepdim=True).indices, x.sort(dim=1, stable=True).indices, i

    x = torch.tensor([[[1., 3.], [5., 2.], [4., 1.]], [[-1., 6.], [6., 3.], [3., 6.]]])
    result = Interpreter(make_fx(order)(x), x.dtype, None).run(balls(x))
    assert [u.tolist() for u in result] == [u.tolist() for u in order(x)]
    with pytest.raises(ValueError, match="Ambiguous"):
        Interpreter(make_fx(lambda z: z.sort())(x.flatten()[:2]), x.dtype, 8).run(
            array([flint.arb(2), flint.arb(2)]))


def test_extreme_residuals_require_the_same_operand():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

    def fn(x, y):
        t = x.exp()
        v = t.min(-1, keepdim=True).values
        return t - v, y.exp() - v

    x = torch.tensor([[.2, -.3], [-.4, .2]])
    for units in (None, 4):
        engine = Interpreter(make_fx(fn)(x, x.clone()), x.dtype, units)
        own, other = engine.run(balls(x), balls(x))
        assert len(engine.zero_residuals) == 1
        assert own[0, 1].is_zero() and own[1, 0].is_zero()
        assert other[0, 1].rad() > 0 and other[1, 0].rad() > 0

    _check(_report(lambda x: torch.relu(x.exp()-x.exp().detach().min(-1, keepdim=True).values + .1),
                   [.2, -.3, 1.], elementary_units=4, split_vjp=True))
    _check(_report(lambda x: torch.block_diag(x, x.sin()).max(), [.2, -.3, 1.],
                   elementary_units=4, split_vjp=True))


def test_real_cosine_range_proof_is_separate_from_roundoff():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

    def fn(x, y, z):
        num = -(x*y).sum(-1)

        def length(t):
            return torch.linalg.vector_norm(t, dim=-1).clamp_min(1.e-12)

        result = num / (length(x)*length(y))
        other = num / (length(x)*length(z))
        return result <= 1, result >= -1, other <= 1

    x = torch.tensor([[1., 1., 0.]])
    args = (x, -x, x*.5)
    g = make_fx(fn)(*args)
    engine = Interpreter(g, x.dtype, None)
    assert [t.item() for t in engine.run(*map(balls, args))] == [True, True, False]
    assert len(engine.cosine_guards) == 2
    bound = Interpreter(g, x.dtype, 4)
    with pytest.raises(ValueError, match="Undecided"):
        bound.run(*map(balls, args))
    assert not bound.cosine_guards


@pytest.mark.parametrize("expose", [False, True])
def test_masked_maximum_requires_private_detach_chain(expose):
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

    def fn(x, ids, keep):
        scores = x.masked_fill(~keep, -torch.inf)
        copy = scores.detach()
        index = ids.view(-1, 1).expand_as(x)
        maximum = x.new_zeros((1, 2)).scatter_reduce(0, index, copy.detach(), "amax")
        result = (scores - maximum.index_select(0, ids)).exp()
        return (result, copy) if expose else result

    args = torch.ones(2, 2), torch.zeros(2, dtype=torch.long), torch.tensor([[True], [False]])
    check = Interpreter(make_fx(fn)(*args), torch.float32, 4)
    if expose:
        with pytest.raises(ValueError, match="Nonfinite"):
            check.run(*map(balls, args))
    else:
        result = check.run(*map(balls, args))
        assert all(x.contains(1) for x in result[0])
        assert all(x.is_zero() for x in result[1])


def test_shifted_masked_exponential_and_scratch_pads():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

    def fn(x, ids, keep):
        raw = x.masked_fill(~keep, -torch.inf)
        rows = ids.view(-1, 1).expand_as(raw)
        base = x.new_full((2, 2), -2.)
        peak = base.scatter_reduce(0, rows, raw.detach(), "amax")
        return (raw - peak.index_select(0, ids)).exp()

    x = torch.tensor([[.4, -.2], [1., -1.], [8., 8.]])
    ids = torch.tensor([0, 1, 0])
    keep = torch.tensor([[True], [True], [False]])
    for units in (None, 4):
        y = Interpreter(make_fx(fn)(x, ids, keep), x.dtype, units).run(*map(balls, (x, ids, keep)))
        assert all(q.is_zero() for q in y[2])
        assert all(q.contains(1) for q in y[:2].flat)

    def fresh(x, i):
        z = torch.full(x.shape, torch.inf)
        z[i] = x[i]
        return z + x

    for indices in (torch.tensor([0, 1, 2]), torch.tensor([0, 2])):
        engine = Interpreter(make_fx(fresh)(x, indices), x.dtype, None)
        if len(indices) == 3:
            assert engine.run(balls(x), balls(indices)).tolist() == (2*x).tolist()
        else:
            with pytest.raises(ValueError, match="uninitialized"):
                engine.run(balls(x), balls(indices))


def test_selected_strided_prefix_with_two_fixed_indices():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

    def fn(x):
        v = x.new_empty_strided(x.shape, (8, 4, 1)).copy_(x)
        v.as_strided((3,), (8,), 4).fill_(-1.)
        return v

    x = torch.arange(24, dtype=torch.float32).view(3, 2, 4)
    engine = Interpreter(make_fx(fn)(x), x.dtype, None)
    assert engine.run(balls(x)).tolist() == fn(x).tolist()


def test_zero_and_fractional_powers_do_not_keep_a_shared_inverse():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

    def fn(x, weights, gain):
        means = x.square().mean(-1, True).permute(2, 1, 0)
        inv = torch.rsqrt(torch.bmm(weights, means).view(2, 1, 1)+1.e-5)
        return x * (inv * gain), inv.pow(0), inv.pow(.5)

    args = torch.full((2, 2, 3), 100.), torch.full((1, 1, 2), .5), torch.ones(1, 2, 3)
    engine = Interpreter(make_fx(fn)(*args), torch.float32, 4)
    _, one, root = engine.run(*map(balls, args))
    assert all(t.contains(1) for t in one.flat)
    assert all(t.contains(q) for t, q in zip(root.flat, fn(*args)[2].flatten().tolist(), strict=True))
    assert engine.scales.starts
    assert all(k.target != torch.ops.aten.pow.Tensor_Scalar or k.args[1] not in (0, .5)
               for k in engine.scales.bounds)


@pytest.mark.parametrize("axes", [(0,), (0, 2)])
def test_amax_tie_counts_and_restored_axis_identity(axes):
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

    x = torch.tensor([[[.1, .2], [.3, .4]], [[.2, .3], [.5, .6]]])
    shape = [1 if i in axes else 2 for i in range(3)]

    def fn(x):
        y = x.exp()
        peak = y.amax(axes).detach().reshape(shape)
        chosen = peak == y
        return chosen, chosen.sum(axes, True)

    engine = Interpreter(make_fx(fn)(x), x.dtype, 4)
    results = engine.run(balls(x))
    assert engine.verified_masks
    for a, b in zip(results, fn(x), strict=True):
        assert a.tolist() == b.tolist()

    def wrong(x):
        y = x.exp()
        peak = y.amax(axes).detach().reshape((2, 1, 1) if len(axes) == 2 else (2, 1, 2))
        return peak == y

    engine = Interpreter(make_fx(wrong)(x), x.dtype, 4)
    assert not engine.comparisons


def test_sorted_infinite_padding_is_confined_to_known_guards():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, balls

    def sort(x, exclude):
        return x.masked_fill(exclude, torch.inf).sort()

    def filtered(x, exclude):
        values, ids = sort(x, exclude)
        return values[values <= 5.], ids

    def sliced(x, exclude):
        values, ids = sort(x, exclude)
        tail = values[:, 1:]
        return tail[tail <= 5.], ids[:, 1:]

    def different_slice(x, exclude):
        values, _ = sort(x, exclude)
        return values[:, 1:][values[:, :-1] <= 5.]

    def leak(x, exclude):
        values, _ = sort(x, exclude)
        return values[~exclude]

    x = torch.tensor([[1., 4., 3.], [2., 4., 8.]])
    exclude = torch.eye(2, 3, dtype=torch.bool)
    args = balls(x), balls(exclude)
    for valid in (filtered, sliced):
        engine = Interpreter(make_fx(valid)(x, exclude), x.dtype, 4)
        assert [t.tolist() for t in engine.run(*args)] == [t.tolist() for t in valid(x, exclude)]
    for invalid in (leak, different_slice):
        with pytest.raises(ValueError, match="Nonfinite"):
            Interpreter(make_fx(invalid)(x, exclude), x.dtype, 4).run(*args)


def test_installed_roundoff_audit_records_independent_coverage(monkeypatch, capsys):
    from enerzyme.cli import main

    monkeypatch.setattr("sys.argv", ["enerzyme", "audit", "roundoff", "schnet", "--atoms", "2",
                                    "--backend", "both", "--elementary-units", "4", "--split-vjp"])
    assert main() == 0
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["backend"] for row in results] == ["native", "recipe"]
    for row in results:
        meta = row["report"]["metadata"]
        assert meta["architecture"] == "schnet" and meta["block_backend"] == row["backend"]
        assert meta["weights"] == "untrained, seed 105"
        assert row["coverage"]["reference"] == {"E": "resolved", "Fa": "resolved"}
        assert row["coverage"]["joint"] == "conditional"
        assert row["coverage"]["backward"]["propagated"] == "conditional_on_saved_forward"
        assert row["report"]["status"] == "conditional"
    assert results[0]["report"]["checks"] == results[1]["report"]["checks"]

    monkeypatch.setattr("sys.argv", ["enerzyme", "audit", "roundoff", "schnet", "--adjoint-transfer"])
    with pytest.raises(SystemExit, match="2"):
        main()


def test_moment_floors_survive_clones_and_sqrt_but_reject_independent_factors():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array

    def root(x):
        t = (x*x).clone().permute(1, 0).contiguous().sum(-1)
        return torch.ones_like(t)/(2*(t+1.e-6).sqrt().detach())

    def wrong(x, y):
        return (torch.sum(x*y, -1)+1.e-6).sqrt()

    def mutate(x):
        y = x*x
        y.add_(-1.)
        return (y.sum(-1)+1.e-6).sqrt()

    x = torch.ones(3, 2)
    wide = array([[flint.arb(0., 1.e6)]*2]*3)
    with flint.ctx.workprec(160):
        calc = Interpreter(make_fx(root)(x), x.dtype, 4)
        r = calc.run(wide)
        for sample in (x, x*0., x*1.e6):
            assert all(t.contains(float(v)) for t, v in zip(r.flat, root(sample), strict=True))
        for fn, values, inputs in ((wrong, (x, x.clone()), (wide, wide.copy())), (mutate, (x,), (wide,))):
            with pytest.raises(ValueError, match="Unbounded"):
                Interpreter(make_fx(fn)(*values), x.dtype, 4).run(*inputs)


def test_vector_norm_zero_interval_uses_a_proved_nonnegative_sum():
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array

    def fn(x):
        return torch.linalg.vector_norm(x, dim=-1)

    x = torch.ones(1, 3)
    wide = array([[flint.arb(0, 2)]*3])
    result = Interpreter(make_fx(fn)(x), x.dtype, 4).run(wide)
    assert result.item().contains(0) and result.item().contains(float(fn(x*2)))


@pytest.mark.parametrize("op", ["eq", "ne", "gt", "lt", "ge", "le"])
@pytest.mark.parametrize("units", [None, 4])
def test_reduced_predicates_need_only_proved_outputs_at_every_use(op, units):
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array

    def choose(x):
        mask = getattr(torch, op)(x, 0.)
        return mask.all(-1, keepdim=True), mask.any(1), mask.all(), mask.any()

    arb = flint.arb
    x = torch.tensor([[0., -1., 1., 0.], [1., 0., -1., .1]])
    data = array([[arb(0), arb(-1), arb(1), arb(0, 1)],
                  [arb(1), arb(0), arb(-1), arb(.1)]])
    engine = Interpreter(make_fx(choose)(x), x.dtype, units)
    got = engine.run(data)
    assert len(engine.reduced_guards) == 1
    for value in (-1., 0., 1.):
        x[0, -1] = value
        for actual, expected in zip(got, choose(x), strict=True):
            assert actual.tolist() == expected.tolist() and actual.shape == expected.shape


@pytest.mark.parametrize("use", ["all", "any", "extra", "alias", "two"])
def test_ambiguous_or_visible_predicate_is_never_replaced(use):
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.fx import Interpreter, array

    def choose(x):
        mask = x == 0
        if use == "all":
            return mask.all(-1)
        if use == "any":
            return mask.any(-1)
        if use == "two":
            return mask.all(), mask.any(-1)
        if use == "alias":
            return mask.view(-1).all()
        return mask.all(), mask

    arb = flint.arb
    x = torch.zeros(2, 2)
    data = array([[arb(0, 1), arb(1)], [arb(0), arb(0, 1)]])
    engine = Interpreter(make_fx(choose)(x), x.dtype, 4)
    with pytest.raises(ValueError, match="Undecided"):
        engine.run(data)
