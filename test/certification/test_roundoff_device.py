"""Real CPU trace with separate, repeatable execution measurements."""

import json
import random
import sys

import numpy as np
import pytest
import torch

from enerzyme import certify, certify_frames
from enerzyme.models.mp.recipe import analyze_roundoff

pytest.importorskip("flint")

PAIR = dict(Za=[8, 1], Ra=[[.41, .63, 1.09], [-.76, 1.04, .01]])


class Polynomial(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.tensor(.83))

    def forward(self, data):
        x = data["Ra"]
        e = (self.p*x.square()).sum().reshape(1)
        return dict(E=e, Fa=-torch.autograd.grad(e.sum(), x)[0])


@pytest.mark.parametrize("method", ["roundoff", "vjp", "trace"])
@pytest.mark.parametrize("broken", [
    lambda e, f: dict(E=e, Fa=f[:0]),
    lambda e, f: dict(E=e, Fa=f.sum(0, keepdim=True)),
    lambda e, f: dict(E=e.expand(len(f)), Fa=f),
    lambda e, f: dict(E=e[:, None].expand(-1, 2), Fa=f[..., None]),
    lambda e, f: dict(E=e),
    lambda e, f: dict(Fa=f),
])
def test_incomplete_outputs_cannot_pass_a_force_budget(method, broken):
    class Broken(Polynomial):
        def forward(self, data):
            out = super().forward(data)
            return broken(out["E"], out["Fa"])

    with pytest.raises(ValueError, match="E and Fa tensor|per atom per member"):
        certify(Broken().eval(), PAIR, method=method)


def test_roundoff_preserves_member_axis_and_rejects_packed_input_as_one_molecule():
    class Members(Polynomial):
        def forward(self, data):
            out = super().forward(data)
            return dict(E=out["E"][:, None].expand(-1, 2), Fa=out["Fa"][..., None].expand(-1, -1, 2))

    model = Members().eval()
    assert certify(model, PAIR, method="roundoff").status == "observed"
    with pytest.raises(ValueError, match="single molecule"):
        certify(model, dict(PAIR, N=[1, 1]), method="roundoff")


def test_low_level_roundoff_checks_each_structure_in_a_packed_input():
    class Packed(Polynomial):
        def forward(self, data):
            x = data["Ra"]
            e = (self.p*x.square()).sum(1)
            return dict(E=e, Fa=-torch.autograd.grad(e.sum(), x)[0])

    inputs = dict(Ra=torch.tensor(PAIR["Ra"]), N=[1, 1])
    analyze_roundoff(Packed().eval(), inputs, compare_device="cpu")
    with pytest.raises(ValueError, match="per atom per member"):
        analyze_roundoff(Polynomial().eval(), inputs, compare_device="cpu")
    with pytest.raises(ValueError, match="per atom per member"):
        analyze_roundoff(Polynomial().eval(), dict(inputs, N=[]))


def test_repeated_observations_have_separate_scope_and_leave_cpu_proof_unchanged():
    model = Polynomial().eval()
    original = certify(model, PAIR, method="roundoff", elementary_units=4)
    result = certify(model, PAIR, method="roundoff", elementary_units=4,
                     compare_device="cpu", compare_repeats=3)
    assert original.checks == result.checks
    assert original.evidence["propagated"] == result.evidence["propagated"]
    assert "3 recorded runs" in result.summary()
    comparison = json.loads(result.to_json())["evidence"]["comparison"]
    assert comparison["tensors_sha256"] == result.metadata["tensors_sha256"]
    assert comparison["target"]["location"] == "cpu"
    assert comparison["status"] == "observed"
    assert len(comparison["runs"]) == 3
    for run in comparison["runs"]:
        assert run["vs_real"] == original.evidence["observed"]
        for key in ("E", "Fa"):
            assert run["vs_first"][key]["frobenius"] == run["vs_cpu"][key]["frobenius"] == 0
    assert model.p.device.type == "cpu" and model.p.grad is None


def test_device_measurement_does_not_inherit_a_bound(monkeypatch):
    from enerzyme.models.mp.recipe.roundoff import device as roundoff_device

    execute = roundoff_device.execute

    def changed(*args):
        info, values = execute(*args)
        e, f = values[-1]
        values[-1] = (e+1., f*2.)
        return info, values

    monkeypatch.setattr(roundoff_device, "execute", changed)
    result = certify(Polynomial().eval(), PAIR, method="roundoff", compare_device="cpu",
                     compare_repeats=2, elementary_units=4)
    assert result.status == "conditional"
    c = result.evidence["comparison"]
    assert c["status"] == "observed"
    assert "conditional" not in c
    assert c["maxima"]["vs_first"]["E"]["frobenius_lower"] > .99
    assert c["maxima"]["vs_real"]["Fa"]["frobenius_lower"] > 1.
    assert result.checks["Fa"]["conditional"]["frobenius"] < 1.e-4


@pytest.mark.parametrize("device,repeats", [
    (None, 1), ("meta", 1), (None, 0), (17, 1), ("bad_device", 1), ("cpu", -1), ("cpu", True), ("cpu", 1.5)
])
def test_invalid_comparisons(device, repeats):
    with pytest.raises(ValueError, match="compare_"):
        certify(Polynomial().eval(), PAIR, method="roundoff", compare_device=device, compare_repeats=repeats)


@pytest.mark.parametrize("rng", [random.random, np.random.random, lambda: torch.rand(1)])
def test_reject_random_execution_and_restore_states(rng):
    class Random(Polynomial):
        def forward(self, data):
            rng()
            return super().forward(data)

    cpu, py, numpy = torch.get_rng_state(), random.getstate(), np.random.get_state()
    with pytest.raises(ValueError, match="random numbers"):
        analyze_roundoff(Random().eval(), dict(Ra=torch.ones(1, 3)))
    assert torch.equal(cpu, torch.get_rng_state()) and py == random.getstate()
    np.testing.assert_equal(numpy, np.random.get_state())


@pytest.mark.parametrize("method", ["roundoff", "vjp"])
def test_changed_stored_operand_rule_prevents_resume(method, tmp_path, monkeypatch):
    from enerzyme.models.mp.recipe.roundoff import trace

    settings = dict(method=method, output=tmp_path/"single.jsonl")
    model = Polynomial().eval()
    first, = certify_frames(model, [PAIR], **settings)
    repeated, = certify_frames(model, [PAIR], resume=True, **settings)
    assert repeated.to_json() == first.to_json()
    monkeypatch.setattr(trace, "STORED_OPERAND_RULE", "other")
    with pytest.raises(ValueError, match="match"):
        list(certify_frames(model, [PAIR], resume=True, **settings))


def test_changed_device_target_prevents_resume(tmp_path, monkeypatch):
    from enerzyme.models.mp.recipe.roundoff import device as roundoff_device

    settings = dict(method="roundoff", compare_device=torch.device("cpu"), output=tmp_path/"single.jsonl")
    model = Polynomial().eval()
    first, = certify_frames(model, [PAIR], **settings)
    repeated, = certify_frames(model, [PAIR], resume=True, **settings)
    assert repeated.to_json() == first.to_json()
    monkeypatch.setattr(roundoff_device, "comparison_target", lambda *args: dict(location="different"))
    with pytest.raises(ValueError, match="match"):
        list(certify_frames(model, [PAIR], resume=True, **settings))


def test_cli_comparison(tmp_path, monkeypatch, capsys):
    from enerzyme.cli import main

    path = tmp_path/"pair.json"
    path.write_text(json.dumps(PAIR))
    args = ["enerzyme", "certify", "schnet", "--method", "roundoff", "--dataset", str(path),
            "--init-seed", "105", "--bits", "160", "--compare-device", "cpu", "--compare-repeats", "2", "--json"]
    monkeypatch.setattr(sys, "argv", [*args, "--compare-fp64"])
    assert main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["evidence"]["comparison"]["repeats"] == 2
    assert payload["evidence"]["fp64_control"]["vs_real"]["Fa"]["resolved"]
    with pytest.raises(SystemExit):
        monkeypatch.setattr(sys, "argv", args+["--require-pass"])
        main()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_compare_cuda_with_a_different_device_branch(dtype):
    class Other(Polynomial):
        def forward(self, data):
            result = super().forward(data)
            if data["Ra"].is_cuda:
                result["E"] += 2.
            return result

    model = Other().to(dtype).eval()
    report = certify(model, PAIR, method="roundoff", compare_device="cuda", compare_repeats=2)
    c = report.evidence["comparison"]
    assert c["target"]["location"] == f"cuda:{torch.cuda.current_device()}"
    assert c["maxima"]["vs_real"]["E"]["frobenius_lower"] > 1.99
    assert c["maxima"]["vs_cpu"]["E"]["frobenius"] < 2.01
    assert c["maxima"]["vs_first"]["E"]["frobenius"] == 0.
    assert report.checks["E"]["observed"]["frobenius"] < 1.e-5
    assert model.p.device.type == "cpu"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_measured_proxy_and_its_error_use_separate_verified_gaps(dtype):
    model = Polynomial().to(dtype=dtype).eval()
    result = certify(model, PAIR, method="roundoff", compare_fp64=True, elementary_units=4,
                     compare_device="cpu", compare_repeats=2)
    assert result.status == "conditional"
    assert len(result.evidence["comparison"]["runs"]) == 2
    c = result.evidence["fp64_control"]
    assert "proxy error" in result.summary()
    for k, item in result.checks.items():
        true = item["observed"]["frobenius"]
        proxy = c["vs_cpu"][k]["frobenius"]
        residual = c["vs_real"][k]["frobenius"]
        assert abs(true-proxy) <= residual+1.e-21
        if dtype == torch.float32:
            assert proxy > residual*1.e5
        else:
            assert proxy == 0.
            assert residual == true


def test_fp64_execution_can_be_a_bad_proxy_without_affecting_the_cpu_proof():
    class DifferentBranch(Polynomial):
        def forward(self, data):
            out = super().forward(data)
            if data["Ra"].dtype == torch.float64:
                out["Fa"] = out["Fa"]+1.
            return out

    model = DifferentBranch().float().eval()
    report = certify(model, PAIR, method="roundoff", compare_fp64=True, elementary_units=4)
    c = report.evidence["fp64_control"]
    assert c["vs_real"]["Fa"]["frobenius_lower"] > 2.
    assert c["vs_cpu"]["Fa"]["frobenius_lower"] > 2.
    assert report.checks["Fa"]["conditional"]["frobenius"] < .001
    assert report.status == "conditional"
