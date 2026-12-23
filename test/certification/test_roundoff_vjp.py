"""Arithmetic of an executed backward pass conditional on its saved operands."""

import json
import sys

import pytest
import torch

from enerzyme import certify
from enerzyme.models.mp.recipe import analyze_roundoff

pytest.importorskip("flint")

PAIR = dict(Za=[1, 1], Ra=[[.23, .32, -.04], [.76, .04, .17]])


class Energy(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.p = torch.nn.Parameter(torch.tensor(.83))

    def forward(self, data):
        x = data["Ra"]
        e = (self.p*self.fn(x)).sum().reshape(1)
        return dict(E=e, Fa=-torch.autograd.grad(e.sum(), x)[0])


def test_reverse_is_independent_of_support_for_the_real_forward():
    model = Energy(lambda x: torch.erfinv(x.detach())*x.square()).eval()
    with pytest.raises(ValueError, match="erfinv"):
        certify(model, PAIR, method="roundoff")
    r = certify(model, PAIR, method="vjp", elementary_units=4, adjoint_block_size=2, adjoint_caps=True)
    assert r.status == "conditional_on_saved_forward"
    assert "No energy or total force bound" in r.summary()
    assert "2 channels" in r.summary() and "caps" in r.summary()
    assert r.evidence["scope"] == "saved_forward_vjp"
    assert not any("erfinv" in name for name in r.evidence["operations"])
    checks = json.loads(r.to_json())["checks"]
    assert set(checks) == {"reverse_Fa"}
    vjp = checks["reverse_Fa"]
    assert 0 < vjp["observed"]["frobenius_lower"] <= vjp["observed"]["frobenius"]
    saved = r.evidence["saved_forward"]
    assert "forward" not in saved
    for key in ("transfer", "propagated", "capped_transfer"):
        assert "Fa" not in saved[key]
    assert saved["capped_transfer"]["status"].endswith("adjoint_caps")
    for k in ("frobenius", "max_abs"):
        assert vjp["observed"][k] <= vjp["conditional"][k]
        assert vjp["conditional"][k] == min(saved[name]["reverse"][k] for name in ("transfer", "propagated"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_saved_measurement_matches_split_and_excludes_forward_loss(dtype):
    model = Energy(lambda x: ((x+2.**56)-2.**56).square()).to(dtype).eval()
    full = certify(model, PAIR, method="roundoff", split_vjp=True, bits=192)
    assert full.checks["Fa"]["observed"]["frobenius_lower"] > 1.
    r = certify(model, PAIR, method="vjp", observables="Fa", bits=192)
    assert r.status == "observed" and "propagated" not in r.evidence
    saved = r.evidence["saved_forward"]["reverse"]
    assert full.evidence["saved_forward"]["reverse"] == saved
    assert full.evidence["saved_forward"]["forward"]["frobenius_lower"] > 1.
    assert "Reverse arithmetic  gap [" in full.summary()
    assert saved["resolved"] and saved["frobenius"] == full.evidence["saved_forward"]["reverse"]["frobenius"] == 0.
    assert r.evidence["real_reference"]["bits"] == 192


def test_reverse_reference_can_retry_without_claiming_a_bound():
    # Equal, non-dyadic partials cancel. A loose interval on that zero
    # cannot meet the resolution test relative to the observed error.
    model = Energy(lambda x: x/7-x/7).double().eval()
    data = dict(Ra=torch.tensor(PAIR["Ra"], dtype=torch.float64))
    r = analyze_roundoff(model, data, bits=80, max_reference_bits=320, reverse_only=True)
    assert r["observed"]["reverse_Fa"]["resolved"]
    assert 80 < r["real_reference"]["bits"] <= 320
    assert set(r["real_reference"]["attempts"][0]["radius"]) == {"reverse_Fa"}


def test_reverse_needs_a_cut_and_rejects_incompatible_requests():
    class NoCut(torch.nn.Module):
        def forward(self, data):
            x = data["Ra"]
            return {"E": x.sum().reshape(1), "Fa": -torch.ones_like(x)}

    model = NoCut().eval()
    data = dict(Ra=torch.tensor(PAIR["Ra"]))
    with pytest.raises(ValueError, match="unique unit seed"):
        analyze_roundoff(model, data, reverse_only=True)
    for option in (dict(split_vjp=True), dict(compare_fp64=True), dict(compare_device="cpu"),
                   dict(joint_block_size=3, elementary_units=4)):
        with pytest.raises(ValueError, match="reverse_only"):
            analyze_roundoff(model, data, reverse_only=True, **option)
        with pytest.raises(ValueError, match="Unexpected"):
            certify(model, PAIR, method="vjp", **option)
    with pytest.raises(ValueError, match="only reverse"):
        certify(model, PAIR, method="vjp", observables=["E", "Fa"])


def test_reverse_cli_and_synthetic_audit(tmp_path, monkeypatch, capsys):
    from enerzyme.cli import main

    data, journal = tmp_path/"pair.json", tmp_path/"vjp.jsonl"
    data.write_text(json.dumps([PAIR]))
    base = ["certify", "schnet", "--init-seed", "105", "--dataset", str(data), "--method", "vjp",
            "--output", str(journal), "--dtype", "float32", "--deterministic", "--bits", "192"]

    def run(*options):
        monkeypatch.setattr(sys, "argv", ["enerzyme", *options])
        return main()

    assert run(*base) == 0
    initial = journal.read_bytes()
    assert run(*base, "--resume") == 0 and journal.read_bytes() == initial
    assert set(json.loads(initial)["checks"]) == {"reverse_Fa"}
    synthetic = ["audit", "roundoff", "schnet", "--reverse-only", "--atoms", "2", "--elementary-units", "4"]
    assert run(*synthetic) == 0
    item = json.loads(capsys.readouterr().out)
    assert item["report"]["method"] == "vjp"
    assert item["coverage"]["reference"] == {"reverse_Fa": "resolved"}
    assert item["coverage"]["joint"] is None
    assert item["coverage"]["backward"] == {"propagated": "conditional_on_saved_forward"}
    for invalid in ([*base, "--require-pass"], [*base, "--observables", "E"], [*synthetic, "--split-vjp"]):
        with pytest.raises(SystemExit, match="2"):
            run(*invalid)
