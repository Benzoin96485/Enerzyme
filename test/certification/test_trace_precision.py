"""Empirical ATen estimates retain FP32 scalar operands and reverse branches."""

import json
import sys

import pytest
import torch

from enerzyme import certify

DATA = dict(Za=[1, 1], Ra=[[1., 0., 0.], [0., 0., 0.]])


@pytest.mark.parametrize("compatibility_path", [False, True])
def test_capture_keeps_dispatched_silu_backward_distinct_from_explicit_operations(compatibility_path):
    from torch.fx.experimental.proxy_tensor import make_fx
    from enerzyme.models.mp.recipe.roundoff.trace import _silu_backward, capture_aten

    op = torch.ops.aten.silu_backward.default

    def both(x, grad):
        native = op(grad, x)
        sigmoid = x.sigmoid()
        explicit = grad*(sigmoid*(1+x*(1-sigmoid)))
        return native, explicit

    inputs = (torch.tensor([[1., -.2, .35], [.45, 1., .01]]), torch.tensor([[1., -.5, .2], [.1, 1., .8]]))
    if compatibility_path:
        graph = make_fx(both, decomposition_table={op: _silu_backward})(*inputs)
    else:
        graph = capture_aten(both, *inputs)
    calls = [n.target for n in graph.graph.nodes if n.op == "call_function"]
    assert calls.count(op) == calls.count(torch.ops.aten.sigmoid.default) == 1
    for args in (inputs, tuple(t.flip(0) for t in inputs)):
        assert all(torch.equal(a, b) for a, b in zip(graph(*args), both(*args), strict=True))


class LiteralSpring(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(.1, dtype=torch.float32))

    def forward(self, inputs):
        x = inputs["Ra"]
        k = self.scale-.1
        if x.dtype == torch.float64:
            k = k+.5
        energy = (k*x.square()).sum().reshape(1)
        return dict(E=energy, Fa=-torch.autograd.grad(energy.sum(), x)[0])


class LostUnit(LiteralSpring):
    def forward(self, inputs):
        x = inputs["Ra"]
        y = (x+2**24)-2**24
        energy = y.square().sum().reshape(1)
        return dict(E=energy, Fa=-torch.autograd.grad(energy.sum(), x)[0])


class OppositeErrors(LiteralSpring):
    """A coefficient and an adjoint each lose a unit, with opposite signs."""

    def forward(self, inputs):
        x = inputs["Ra"]
        a = 2**26
        k = (self.scale.new_ones(())+a)-a
        energy = (x*k - ((x*a+x)-x*a)).sum().reshape(1)
        return dict(E=energy, Fa=-torch.autograd.grad(energy.sum(), x)[0])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"))])
def test_split_trace_detects_errors_that_cancel_in_the_total_force(device):
    from enerzyme import apply_rotation_precision, compile_rotation_precision

    model = OppositeErrors().eval().to(device)
    settings = dict(fp64_mode="trace", fp64_tolerance={"forward_Fa": .5, "reverse_Fa": .5})
    sample = certify(model, DATA, method="sampled", pairs=5, **settings)
    assert sample.checks["fp64_Fa"]["max"] == 0.
    assert sample.evidence["fp64_control"]["graphs"] == 1
    for name in settings["fp64_tolerance"]:
        assert sample.checks["fp64_"+name]["median"] == pytest.approx(6**.5)
    risk = certify(model, [DATA]*2, method="risk", pairs=5, **settings)
    assert risk.status == "inconclusive" and risk.evidence["failures"] == 5
    assert risk.evidence["exceedances"] == {"fp64_forward_Fa": 5, "fp64_reverse_Fa": 5}
    assert risk.evidence["fp64_control"]["checked_poses"] == 10
    _, policy = compile_rotation_precision(model, DATA, tolerance={"Fa": 0.}, max_probability=.4,
                                           screen_pairs=1, repeats=1, max_local=0, **settings)
    assert policy["selected"] == "fp64"
    assert policy["candidates"][0]["screen"]["exceedances"]["fp64_reverse_Fa"] == 1
    assert policy["candidates"][1]["identity_drift"]["frames"][0]["fp64_forward_Fa"] == 0.
    assert apply_rotation_precision(model, policy).scale.dtype == torch.double


def test_split_trace_needs_a_force_field_and_a_reverse_cut():
    class Independent(LiteralSpring):
        def forward(self, inputs):
            x = inputs["Ra"]
            return {"E": x.sum().reshape(1), "Fa": -torch.ones_like(x)}

    settings = dict(method="risk", pairs=2, fp64_tolerance={"reverse_Fa": .1})
    model = Independent().eval()
    with pytest.raises(ValueError, match="observables"):
        certify(model, DATA, fp64_mode="model", **settings)
    with pytest.raises(ValueError, match="observables"):
        certify(model, DATA, fp64_mode="trace", observables=("E",), **settings)
    with pytest.raises(ValueError, match="unit seed"):
        certify(model, DATA, fp64_mode="trace", **settings)
    with pytest.raises(ValueError, match="fp64_mode"):
        certify(model, DATA, method="sampled", pairs=2, split_vjp=True)


def test_lift_keeps_packaged_precision_and_program_branch():
    model = LiteralSpring().eval()
    measured = certify(model, DATA, method="sampled", pairs=1, compare_fp64=True)
    assert measured.checks["fp64_Fa"]["max"] > .99
    result = certify(model, DATA, method="trace")
    assert result.status == "estimated" and "estimated gap" in result.summary()
    assert result.evidence["graph"]["literal_sites"]
    assert all(x["frobenius"] == 0. for x in result.checks.values())
    with pytest.raises(ValueError, match="fp64_mode"):
        certify(model, DATA, method="trace", fp64_mode="model")
    with pytest.raises(ValueError, match="Include Fa"):
        certify(model, DATA, method="trace", observables=("E",), split_vjp=True)
    with pytest.raises(ValueError, match="CPU FP32"):
        certify(model.double(), DATA, method="trace")


def test_reverse_replay_exposes_which_pass_lost_a_unit():
    result = certify(LostUnit().eval(), DATA, method="trace", split_vjp=True)
    assert result.checks["E"]["max_abs"] == 1.
    assert result.checks["Fa"]["frobenius"] == 2.
    cut = result.evidence["saved_forward"]
    assert cut["forward"]["frobenius"] == 2.
    assert cut["reverse"]["frobenius"] == 0.
    assert "reverse arithmetic" in result.summary()


def test_lift_preserves_fixed_grids_and_rounds_large_scalar_operands():
    class Grid(LiteralSpring):
        def forward(self, inputs):
            x = inputs["Ra"]
            y = x*torch.linspace(.1, .3, 3, dtype=torch.float32)
            energy = (y.sum()+16777217).reshape(1)
            return dict(E=energy, Fa=-torch.autograd.grad(energy.sum(), x)[0])

    result = certify(Grid().eval(), DATA, method="trace", split_vjp=True)
    assert result.evidence["graph"]["fixed_grids"]
    assert result.checks["Fa"]["frobenius"] == 0.
    assert result.checks["E"]["frobenius"] == pytest.approx(.1)


class CastSpring(LiteralSpring):
    """A captured FP64 constant whose immediate FP32 cast loses a bit."""

    def __init__(self, wide):
        super().__init__()
        self.table = torch.tensor([1. + 2.**-25], dtype=torch.float64)
        if wide:
            self.precision_input_dtype = torch.float64

    def forward(self, inputs):
        x = inputs["Ra"]
        y = x.float() * self.table.float()
        energy = y.sum().reshape(1)
        return dict(E=energy, Fa=-torch.autograd.grad(energy.sum(), x)[0])


@pytest.mark.parametrize("mode", ["trace", "eager_trace"])
@pytest.mark.parametrize("wide", [True, False])
def test_trace_uses_the_same_table_operand_as_the_real_reference(wide, mode):
    model = CastSpring(wide).eval()
    result = certify(model, DATA, method="trace", split_vjp=True, fp64_mode=mode)
    # Uniform storage fixes a converted table. A wide-input program
    # charges every explicit narrowing, including the fixed constant.
    gap = 2.**-25 if wide else 0.
    assert result.checks["E"]["frobenius"] == gap
    assert result.checks["Fa"]["frobenius"] == pytest.approx(6**.5 * gap)
    assert bool(result.evidence["graph"]["stored_casts"]) == (not wide)
    cut = result.evidence["saved_forward"]
    assert cut["forward"]["frobenius"] == pytest.approx(6**.5 * gap)
    assert cut["reverse"]["frobenius"] == 0.
    risk = certify(model, DATA, method="risk", pairs=3, fp64_mode=mode,
                   fp64_tolerance={"forward_Fa": 2.**-26})
    assert risk.evidence["failures"] == (3 if wide else 0)


@pytest.mark.parametrize("wide", [True, False])
def test_table_cast_trace_agrees_with_interval_replay(wide):
    pytest.importorskip("flint")
    model = CastSpring(wide).eval()
    trace = certify(model, DATA, method="trace", split_vjp=True)
    interval = certify(model, DATA, method="roundoff", split_vjp=True)
    for key in ("E", "Fa"):
        measured = interval.evidence["observed"][key]
        value = trace.checks[key]["frobenius"]
        assert measured["frobenius_lower"] <= value <= measured["frobenius"]


def test_mixed_input_trace_rejects_resume_with_different_table_casts(tmp_path, monkeypatch):
    from enerzyme import certify_frames
    from enerzyme.models.mp.recipe import precision_report

    model = CastSpring(True).eval()
    settings = dict(method="trace", output=tmp_path / "mixed.jsonl", reuse_trace=True)
    first, = certify_frames(model, [DATA], **settings)
    assert first.evidence["cast_rule"] == "preserve_fp64_operands"
    monkeypatch.setattr(precision_report, "MIXED_CAST_RULE", "other")
    with pytest.raises(ValueError, match="match"):
        list(certify_frames(model, [DATA], resume=True, **settings))


def test_trace_does_not_average_away_opposing_member_errors():
    class Ensemble(LostUnit):
        def forward(self, inputs):
            y = super().forward(inputs)
            return {k: torch.stack((v, -v, 2*v), dim=-1) for k, v in y.items()}

    report = certify(Ensemble().eval(), DATA, method="trace")
    assert report.evidence["members"] == 3 and "3 ensemble members" in report.summary()
    assert report.checks["Fa"]["member_norms"] == [2., 2., 4.]
    assert report.checks["Fa"]["frobenius"] == 4.


def test_trace_and_model_proxies_can_be_checked_against_the_real_cpu_trace():
    pytest.importorskip("flint")
    model = LiteralSpring().eval()
    args = dict(method="roundoff", split_vjp=True, compare_fp64=True, elementary_units=4)
    actual = certify(model, DATA, **args)
    fixed = certify(model, DATA, fp64_mode="trace", **args)
    assert actual.checks == fixed.checks
    assert actual.evidence["fp64_control"]["vs_real"]["Fa"]["frobenius"] > .99
    proxy = fixed.evidence["fp64_control"]
    assert proxy["mode"] == "trace"
    assert proxy["vs_real"]["Fa"]["frobenius"] == 0.
    assert proxy["vs_cpu"]["Fa"]["frobenius"] == 0.
    for opts in (dict(fp64_mode="trace"), dict(fp64_mode="unknown", compare_fp64=True)):
        with pytest.raises(ValueError, match="fp64_mode"):
            certify(model, DATA, method="roundoff", **opts)


def test_trace_cli_and_resume_without_interval_runtime(tmp_path, monkeypatch, capsys):
    from enerzyme.cli import main

    data = tmp_path/"h2.json"
    data.write_text(json.dumps([DATA]))
    report = tmp_path/"trace.jsonl"
    args = ["enerzyme", "certify", "schnet", "--init-seed", "42", "--dataset", str(data),
            "--dtype", "float32", "--method", "trace", "--split-vjp", "--output", str(report)]
    monkeypatch.setitem(sys.modules, "flint", None)
    monkeypatch.setattr(sys, "argv", args)
    assert main() == 0
    first = report.read_bytes()
    assert json.loads(first)["status"] == "estimated"
    monkeypatch.setattr(sys, "argv", args+["--resume"])
    assert main() == 0 and report.read_bytes() == first
    monkeypatch.setattr(sys, "argv", args[:-2]+["--require-pass"])
    with pytest.raises(SystemExit, match="2"):
        main()


def test_replay_is_checked_at_every_pose_and_frame():
    model = LiteralSpring().eval()
    sample = certify(model, DATA, method="sampled", pairs=4, compare_fp64=True, fp64_mode="trace")
    assert sample.checks["fp64_Fa"]["max"] == 0.
    stats = sample.evidence["fp64_control"]
    assert stats["mode"] == "trace" and stats["graphs"] == 1 and stats["checked_poses"] == 4
    many = [DATA, dict(DATA, Za=[8, 1]), dict(Za=[8], Ra=[[.21, .01, 0.]])]
    risk = certify(model, many, method="risk", pairs=7, fp64_tolerance={"Fa": .01}, fp64_mode="trace")
    stats = risk.evidence["fp64_control"]
    assert stats["graphs"] == 2 and stats["checked_poses"] == 21
    assert risk.checks["fp64_Fa"]["max"] == 0.


def test_a_python_branch_specialized_at_the_original_pose_is_rejected():
    class AxisSpring(LiteralSpring):
        def forward(self, inputs):
            x = inputs["Ra"]
            y = x if x[0, 0].item() > .9999 else 2*x
            e = y.square().sum().reshape(1)
            return dict(E=e, Fa=-torch.autograd.grad(e.sum(), x)[0])

    with pytest.raises(ValueError, match="ATen replay changed"):
        certify(AxisSpring().eval(), DATA, method="sampled", pairs=5, compare_fp64=True, fp64_mode="trace")
    with pytest.raises(ValueError, match="autocast"):
        certify(LiteralSpring().eval(), DATA, method="sampled", pairs=1, compare_fp64=True,
                fp64_mode="trace", autocast_dtype=torch.bfloat16)


@pytest.mark.parametrize("read", [
    lambda x: x.item(),
    lambda x: x.tolist(),
    lambda x: x.detach().numpy().item(),
    lambda x: bool(torch.equal(x, torch.ones_like(x))),
    lambda x: len(torch.nonzero(x > .9999)),
])
def test_low_precision_agreement_cannot_hide_a_specialized_host_read(read):
    class HiddenBranch(LiteralSpring):
        def forward(self, inputs):
            x = inputs["Ra"]
            c = 1. if read(x[0, 0]) > .9999 else 3.
            k = (self.scale.new_ones(())*c + 2**26) - 2**26
            e = (k*x.square()).sum().reshape(1)
            return dict(E=e, Fa=-torch.autograd.grad(e.sum(), x)[0])

    # Both coefficients round to zero, but lifting different branches
    # yields force norms two and six. Checking low outputs alone misses it.
    with pytest.raises(ValueError, match="host read or dynamic output shape"):
        certify(HiddenBranch().eval(), DATA, method="sampled", pairs=2, fp64_mode="trace", compare_fp64=True)


def test_trace_matches_actual_input_strides_for_streams_and_rotated_poses():
    from enerzyme import certify_frames

    class LayoutBranch(LiteralSpring):
        def forward(self, inputs):
            x = inputs["Ra"]
            c = 1. if x.is_contiguous() else 3.
            k = (self.scale.new_ones(())*c + 2**26) - 2**26
            energy = (k*x.square()).sum().reshape(1)
            return dict(E=energy, Fa=-torch.autograd.grad(energy.sum(), x)[0])

    model = LayoutBranch().eval()
    other = dict(DATA, Ra=torch.tensor(DATA["Ra"]).T.contiguous().T)
    stream = certify_frames(model, [DATA, other, other], method="trace", reuse_trace=True)
    assert [r.checks["Fa"]["frobenius"] for r in stream] == [2., 6., 6.]
    # The rotated coordinates are contiguous, even when the source was strided.
    sample = certify(model, other, method="sampled", pairs=2, compare_fp64=True, fp64_mode="trace")
    assert sample.checks["fp64_Fa"]["max"] == pytest.approx(2.)


def test_offline_stream_recaptures_a_changed_branch_and_reuses_only_checked_layouts():
    from enerzyme import certify_frames

    class HiddenBranch(LiteralSpring):
        def forward(self, inputs):
            x = inputs["Ra"]
            c = 1. if x[0, 0].item() > 0. else 3.
            k = (self.scale.new_ones(())*c + 2**26) - 2**26
            energy = (k*x.square()).sum().reshape(1)
            return dict(E=energy, Fa=-torch.autograd.grad(energy.sum(), x)[0])

    model = HiddenBranch().eval()
    other = dict(DATA, Ra=[[-1., 0., 0.], [0., 0., 0.]])
    frames = [DATA, DATA, other, dict(Za=[1], Ra=[[1., 0., 0.]]), other]
    records = list(certify_frames(model, iter(frames), method="trace", reuse_trace=True, split_vjp=True))
    assert [r.evidence["reuse"]["action"] for r in records] == [
        "captured", "reused", "recaptured", "captured", "reused"]
    assert [r.checks["Fa"]["frobenius"] for r in records] == [2., 2., 6., 2., 6.]
    for x, r in zip(frames, records, strict=True):
        check = certify(model, x, method="trace", split_vjp=True)
        assert r.checks == check.checks
        assert r.evidence["saved_forward"]["reverse"] == check.evidence["saved_forward"]["reverse"]
        assert r.evidence["reuse"]["scalar_reads"]
        assert r.status == "estimated" and r.evidence["reuse"]["action"] in r.summary()
    records[0].evidence["graph"]["literal_sites"].append("edit")
    assert "edit" not in records[1].evidence["graph"]["literal_sites"]


def test_compiler_validates_lifted_control_and_replays_the_selected_policy():
    from enerzyme import compile_rotation_precision, apply_rotation_precision

    model = LostUnit().eval()
    _, selection = compile_rotation_precision(
        model, [DATA], holdouts=[dict(DATA, Ra=[[.125, 0, 0], [0., 0., 0.]])],
        tolerance={"Fa": 4.}, change_tolerance={"Fa": 4.}, fp64_tolerance={"Fa": 1.e-5},
        fp64_mode="trace", screen_pairs=2, repeats=1, max_probability=.4,
    )
    assert selection["selected"] == "fp64"
    assert selection["candidates"][0]["screen"]["exceedances"]["fp64_Fa"] > 0
    for key in ("screen", "identity_drift", "validation"):
        control = selection["candidates"][1][key]["fp64_control"]
        assert control["mode"] == "trace" and control["checked_poses"] > 0
    assert apply_rotation_precision(model, selection).scale.dtype == torch.float64


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"))])
def test_control_updates_species_offsets_and_edge_values_between_frames(device):
    class EdgeSpring(LiteralSpring):
        def forward(self, inputs):
            x = inputs["Ra"]
            i, j = inputs["idx_i"], inputs["idx_j"]
            diff = (x[i] - x[j] + inputs["offsets"])
            term = diff.square().sum(dim=1) * inputs["Za"][i].to(x)
            e = (term * self.scale).sum().reshape(1)
            return dict(E=e, Fa=-torch.autograd.grad(e.sum(), x)[0])

    a = dict(DATA, idx_i=[1], idx_j=[0], offsets=[[.31, -.5, .2]])
    b = dict(a, Za=[8, 1], idx_i=[0], idx_j=[1], offsets=[[.1, .41, .21]])
    model = EdgeSpring().to(device).eval()

    def run(mode):
        return certify(model, [a, b], method="risk", seed=4, pairs=5, fp64_tolerance={"E": .001, "Fa": .001},
                       fp64_mode=mode)

    fast, slow = run("trace"), run("model")
    assert fast.evidence["fp64_control"]["graphs"] == 1
    assert fast.checks == slow.checks


@pytest.mark.parametrize("method", ["sampled", "risk", "trace", "roundoff"])
def test_mutating_model_buffers_cannot_supply_a_fixed_execution(method):
    if method == "roundoff":
        pytest.importorskip("flint")

    class Stateful(LiteralSpring):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(()))

        def forward(self, data):
            self.count.add_(1.)
            return super().forward(data)

    args = {"pairs": 1, "tolerance": {"Fa": 1.}} if method in ("sampled", "risk") else {}
    with pytest.raises(ValueError, match="Model tensors changed"):
        certify(Stateful().eval(), DATA, method=method, **args)


def test_reuse_trace_cli_records_actions_and_requires_trace(tmp_path, monkeypatch, capsys):
    from enerzyme.cli import main

    data = tmp_path/"frames.json"
    data.write_text(json.dumps([DATA, DATA]))
    args = ["enerzyme", "certify", "schnet", "--dataset", str(data), "--init-seed", "42",
            "--all-frames", "--json", "--dtype", "float32", "--reuse-trace"]
    monkeypatch.setattr(sys, "argv", args + ["--method", "trace", "--split-vjp"])
    assert main() == 0
    rows = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert [r["evidence"]["reuse"]["action"] for r in rows] == ["captured", "reused"]
    assert rows[0]["checks"] == rows[1]["checks"]
    monkeypatch.setattr(sys, "argv", args + ["--method", "sampled"])
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "--reuse-trace requires --method trace" in capsys.readouterr().err


def test_trace_mode_is_recorded_by_cli_sampling_risk_and_precision(tmp_path, monkeypatch, capsys):
    from enerzyme.cli import main

    data = tmp_path/"h2.json"
    data.write_text(json.dumps([DATA]))
    base = ["schnet", "--dataset", str(data), "--init-seed", "42", "--dtype", "float32",
            "--fp64-mode", "trace", "--json"]

    def run(command, *flags):
        monkeypatch.setattr(sys, "argv", ["enerzyme", command, *base, *flags])
        assert main() == 0
        return json.loads(capsys.readouterr().out)

    sample = run("certify", "--method", "sampled", "--compare-fp64", "--pairs", "1")
    assert sample["evidence"]["fp64_control"]["checked_poses"] == 1
    options = ["--fp64-tolerance", "Fa=.01", "--max-probability", ".5"]
    risk = run("certify", "--method", "risk", *options)
    assert risk["evidence"]["fp64_control"]["mode"] == "trace"
    picked = run("precision", "--tolerance", "Fa=.01", "--max-local", "0", "--repeats", "1", *options)
    assert picked["design"]["fp64_mode"] == "trace" and picked["selected"]
    with pytest.raises(SystemExit, match="2"):
        run("precision", "--tolerance", "Fa=.01")
    sample = run("certify", "--method", "sampled", "--split-vjp", "--pairs", "1")
    assert "fp64_reverse_Fa" in sample["checks"]
    limits = ["--fp64-tolerance", "reverse_Fa=.01", "--max-probability", ".5"]
    risk = run("certify", "--method", "risk", *limits)
    assert set(risk["checks"]) == {"fp64_reverse_Fa"}
    picked = run("precision", "--tolerance", "Fa=.01", "--max-local", "0", "--repeats", "1", *limits)
    assert picked["design"]["thresholds"]["fp64_reverse_Fa"] == .01 and picked["selected"]


def test_eager_control_measures_the_actual_candidate_and_restores_dispatch():
    from enerzyme.models.mp.nn.md_kernels import allow_eager_kernels, md_inference_kernels

    class FusedPath(LiteralSpring):
        def forward(self, inputs):
            x = inputs["Ra"]
            scale = 2 if allow_eager_kernels() else 1
            energy = (scale*x.square()).sum().reshape(1)
            return dict(E=energy, Fa=-torch.autograd.grad(energy.sum(), x)[0])

    model = FusedPath().eval()
    options = dict(method="risk", pairs=5, fp64_tolerance={"Fa": .01}, fp64_mode="eager_trace")
    r = certify(model, DATA, **options)
    assert r.evidence["failures"] == 5
    assert r.checks["fp64_Fa"]["max"] == pytest.approx(2.)
    control = r.evidence["fp64_control"]
    assert control["mode"] == "eager_trace" and control["checked_poses"] == 5
    assert control["eager_path_max"] == pytest.approx({"E": 1., "Fa": 2.})
    limits = dict(dispatch_E=.5, dispatch_Fa=.5, reverse_Fa=1.e-5, forward_Fa=1.e-5)
    split = certify(model, DATA, **dict(options, fp64_tolerance=limits))
    assert split.evidence["exceedances"] == {
        "fp64_dispatch_E": 5, "fp64_dispatch_Fa": 5, "fp64_reverse_Fa": 0, "fp64_forward_Fa": 0}
    assert split.evidence["fp64_control"]["split_vjp"]
    with md_inference_kernels(False):
        assert certify(model, DATA, **options).evidence["failures"] == 0
        assert not allow_eager_kernels()
    assert allow_eager_kernels()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"))])
def test_pose_and_stream_report_dispatch_before_reverse_arithmetic(device, tmp_path):
    from enerzyme import certify_frames
    from enerzyme.models.mp.nn.md_kernels import allow_eager_kernels

    class Branch(LiteralSpring):
        def forward(self, inputs):
            x = inputs["Ra"]
            scale = 2 if allow_eager_kernels() else 1
            energy = (scale*x.square()).sum().reshape(1)
            return dict(E=energy, Fa=-torch.autograd.grad(energy.sum(), x)[0])

    settings = dict(method="trace", split_vjp=True, fp64_mode="eager_trace")
    model = Branch().eval().to(device)
    path = tmp_path / "trace.jsonl"
    frames = [DATA, dict(DATA, Ra=[[.5, 0., 0.], [0., 0., 0.]])]
    stored = list(certify_frames(model, frames, **settings, output=path, reuse_trace=True))
    assert [r.evidence["reuse"]["action"] for r in stored] == ["captured", "reused"]
    for graph, report, gap in zip(frames, stored, (2., 1.), strict=True):
        separate = certify(model, graph, **settings)
        assert "gap from changing kernels" in separate.summary()
        assert report.status == "estimated" and device.upper() in report.scope
        assert report.checks == separate.checks == report.evidence["dispatch"]
        assert report.checks["Fa"]["frobenius"] == gap
        assert all(report.evidence["saved_forward"][key]["frobenius"] == 0. for key in ("forward", "reverse"))
        assert allow_eager_kernels()
    with pytest.raises(ValueError):
        list(certify_frames(model, frames, **dict(settings, fp64_mode="trace"),
                            output=path, resume=True, reuse_trace=True))


def test_eager_control_restores_attention_and_jit_on_rejection():
    from torch.backends.cuda import flash_sdp_enabled, math_sdp_enabled
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from enerzyme.models.mp.nn.md_kernels import allow_eager_kernels

    class FusedPath(LiteralSpring):
        def forward(self, inputs):
            if not allow_eager_kernels():
                assert not flash_sdp_enabled() and math_sdp_enabled()
                assert not torch._C._get_graph_executor_optimize()
                raise ValueError("control reached")
            assert flash_sdp_enabled() and torch._C._get_graph_executor_optimize()
            return super().forward(inputs)

    with sdpa_kernel([SDPBackend.MATH, SDPBackend.FLASH_ATTENTION]), torch.jit.optimized_execution(True):
        with pytest.raises(ValueError, match="control reached"):
            certify(FusedPath().eval(), DATA, method="sampled", pairs=1, compare_fp64=True, fp64_mode="eager_trace")
        assert flash_sdp_enabled() and math_sdp_enabled()
        assert torch._C._get_graph_executor_optimize()
        assert allow_eager_kernels()


def test_control_disables_jiterator_without_changing_the_soft_potential_pullback(monkeypatch):
    from enerzyme.models.layers import u_series
    from enerzyme.models.mp.nn.md_kernels import md_inference_kernels

    monkeypatch.setattr(u_series, "_cuda_kernel", lambda *a: pytest.fail("unexpected launch"))
    x = torch.tensor([.1, 2., 5.], requires_grad=True)
    with md_inference_kernels(False):
        e = u_series._SoftPotential.apply(x, 2.)
    grad, = torch.autograd.grad(e.sum(), x)
    assert torch.equal(e, u_series._torch_kernel(x, 2., False))
    assert torch.equal(grad, -.5*u_series._torch_kernel(x, 2., True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_eager_control_can_lift_the_unfused_gate_and_check_its_pullback():
    from enerzyme.models.mp.equivariant.s2.product import gate_merge

    class Gates(LiteralSpring):
        def forward(self, inputs):
            x = inputs["Ra"]
            values = x[:, :, None].expand(-1, -1, 16).contiguous()
            gates = values.reshape(len(x), 1, -1) * self.scale
            energy = gate_merge(values, gates).mean().reshape(1)
            return dict(E=energy, Fa=-torch.autograd.grad(energy.sum(), x)[0])

    sample = certify(Gates().eval().cuda(), DATA, method="sampled", pairs=3, compare_fp64=True,
                     fp64_mode="eager_trace")
    assert sample.checks["fp64_Fa"]["max"] < 1.e-5
    assert sample.evidence["fp64_control"]["checked_poses"] == 3


def test_shared_cancellation_can_hide_a_lost_unit_in_both_floating_point_runs():
    class Extreme(LiteralSpring):
        def forward(self, inputs):
            x = inputs["Ra"]
            y = (x+2.**55)-2.**55
            energy = y.square().sum().reshape(1)
            return dict(E=energy, Fa=-torch.autograd.grad(energy.sum(), x)[0])

    estimate = certify(Extreme().eval(), DATA, method="trace")
    assert estimate.status == "estimated"
    assert estimate.checks["Fa"]["frobenius"] == 0.
    pytest.importorskip("flint")
    real = certify(Extreme().eval(), DATA, method="roundoff", compare_fp64=True, fp64_mode="trace")
    assert real.evidence["fp64_control"]["vs_real"]["Fa"]["frobenius"] == pytest.approx(2.)


def test_private_eager_control_retains_frozen_tensors_and_leaves_the_source_hot():
    from enerzyme.certification import load_model
    from enerzyme.certification.inputs import model_digest
    from enerzyme.models.mp.recipe.precision_report import _format, _run
    from enerzyme.models.mp.recipe.roundoff.control import _unfused_copy
    from enerzyme.certification import molecular_graph

    simple = LiteralSpring().eval()
    assert _unfused_copy(simple) is simple
    graph = molecular_graph(DATA)
    eye = torch.eye(3, dtype=torch.double)
    for name in ("e2former", "equiformer", "nequix"):
        model = load_model(name, init_seed=105, dtype=torch.float32)
        fmt = _format(model)
        before = model_digest(model)
        reference = _run(model, graph, fmt, eye)
        replica = _unfused_copy(model)
        assert replica is not model and _format(replica) == fmt
        assert model_digest(replica) == model_digest(model) == before
        with torch.jit.optimized_execution(False):
            current = _run(replica, graph, fmt, eye)
        for a, b in zip(current, reference, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
        assert model_digest(model) == before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_warmed_script_uses_the_original_candidate_and_fresh_control():
    from enerzyme.certification import load_model

    model = load_model("nequix", init_seed=105, dtype=torch.float32, device="cuda")
    certify(model, DATA, method="sampled", pairs=3)
    report = certify(model, DATA, method="sampled", pairs=2, compare_fp64=True, fp64_mode="eager_trace")
    assert report.evidence["fp64_control"]["refreshed_jit"]
    assert report.evidence["fp64_control"]["checked_poses"] == 2


class FragmentSpring(LiteralSpring):
    def forward(self, inputs):
        from enerzyme.models.layers.fragments import _fit_fragments

        x = inputs["Ra"]
        ids, _ = _fit_fragments(x.detach(), 2, 0, False)
        # Move the force with the atoms in the first fragment. A unit
        # loss in k is invisible to FP32 even when membership changes.
        k = (self.scale.new_ones(()) + 2**26) - 2**26
        selected = (ids == ids[0]).to(x).reshape(-1, 1)
        energy = (k * selected * x.square()).sum().reshape(1)
        return dict(E=energy, Fa=-torch.autograd.grad(energy.sum(), x)[0])


def _fragments(x):
    return dict(Za=[1]*4, Ra=[[0., 0., 0.], [float(x), 0., 0.], [10., 0., 0.], [11., 0., 0.]])


def test_fragment_import_is_isolated_but_a_random_fit_is_rejected(monkeypatch):
    import random
    from sklearn.cluster import KMeans
    from enerzyme.models.layers import fragments

    load, fit = fragments.import_module, KMeans.fit_predict
    imports = []

    def first_import(name):
        imports.append(name)
        random.getrandbits(24)
        return load(name)

    def random_fit(self, *args, **kwargs):
        random.random()
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(fragments, "import_module", first_import)
    model = FragmentSpring().eval()
    fragments._cluster_backend.cache_clear()
    initial = random.getstate()
    r = certify(model, _fragments(1.), method="trace")
    assert r.checks["Fa"]["frobenius"] == 2.
    assert imports == ["sklearn.cluster"] and random.getstate() == initial
    monkeypatch.setattr(KMeans, "fit_predict", random_fit)
    fragments._cluster_backend.cache_clear()
    with pytest.raises(ValueError, match="consumes random numbers"):
        certify(model, _fragments(1.), method="trace")
    assert random.getstate() == initial


def test_discrete_labels_are_measured_again_for_every_pose():
    from enerzyme import certify_frames

    frames = [_fragments(1.), _fragments(9.)]
    model = FragmentSpring().eval()
    reports = list(certify_frames(model, frames, method="trace", reuse_trace=True, split_vjp=True))
    assert [r.checks["Fa"]["frobenius"] for r in reports] == [2., 0.]
    assert reports[-1].evidence["reuse"]["action"] == "reused"
    assert len({r.evidence["fixed_choices"]["labels_sha256"] for r in reports}) == 2
    assert all("integer labels" in r.summary() for r in reports)
    for graph, report in zip(frames, reports, strict=True):
        assert certify(model, graph, method="trace").checks == report.checks
    r = certify(model, frames, method="risk", fp64_mode="trace", fp64_tolerance={"Fa": 1.}, pairs=4)
    assert r.evidence["failures"] == 4
    assert r.evidence["fp64_control"]["fixed_choices"]


def test_interval_reference_holds_only_the_discrete_assignment():
    pytest.importorskip("flint")

    model = FragmentSpring().eval()
    graph = _fragments(1.)
    report = certify(model, graph, method="roundoff", compare_fp64=True, fp64_mode="trace",
                     split_vjp=True, elementary_units=4)
    measured = certify(model, graph, method="trace")
    assert "integer labels" in report.summary()
    assert report.evidence["fixed_choices"]["labels_sha256"] == measured.evidence["fixed_choices"]["labels_sha256"]
    assert report.checks["Fa"]["observed"]["frobenius"] == 2.
    assert report.evidence["fp64_control"]["vs_real"]["Fa"]["frobenius"] == 0.


@pytest.mark.parametrize("method", ["trace", "roundoff"])
def test_an_opaque_floating_centroid_cannot_be_frozen_as_a_label(method):
    if method == "roundoff":
        pytest.importorskip("flint")

    class UsesCenters(LiteralSpring):
        def forward(self, inputs):
            from enerzyme.models.layers.fragments import _fit_fragments

            x = inputs["Ra"]
            ids, centers = _fit_fragments(x.detach(), 2, 0, False)
            energy = (x-centers[ids]).square().sum().reshape(1)
            return dict(E=energy, Fa=-torch.autograd.grad(energy.sum(), x)[0])

    with pytest.raises(ValueError, match="custom operator|Unverified kernel"):
        certify(UsesCenters().eval(), _fragments(1.), method=method)
