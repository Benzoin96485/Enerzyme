"""Empirical ATen estimates retain FP32 scalar operands and reverse branches."""

import json
import sys

import pytest
import torch

from enerzyme import certify

DATA = dict(Za=[1, 1], Ra=[[1., 0., 0.], [0., 0., 0.]])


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


def test_lift_keeps_packaged_precision_and_program_branch():
    model = LiteralSpring().eval()
    measured = certify(model, DATA, method="sampled", pairs=1, compare_fp64=True)
    assert measured.checks["fp64_Fa"]["max"] > .99
    result = certify(model, DATA, method="trace")
    assert result.status == "estimated" and "estimated gap" in result.summary()
    assert result.evidence["graph"]["literal_sites"]
    assert all(x["frobenius"] == 0. for x in result.checks.values())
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
