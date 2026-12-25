"""An isotropic output can be invariant and still have large execution error."""

import json
import sys

import pytest
import torch

from enerzyme import apply_rotation_precision, certify, compile_rotation_precision
from enerzyme.certification import load_model
from enerzyme.models.mp.recipe.precision_report import _promoted


DATA = dict(Za=[1, 1], Ra=[[0., 0., 0.], [1., .13, -.2]])
OPTIONS = dict(tolerance={"E": 1.e-5, "Fa": 1.e-5}, change_tolerance={"E": 3., "Fa": 3.},
               max_probability=.25, confidence=.95, repeats=1, fp64_tolerance={"Fa": 1.e-4})


class CancelledSpring(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.k = torch.nn.Parameter(torch.tensor(1., dtype=torch.float32))

    def forward(self, data):
        x = data["Ra"]
        k = (self.k+2**24)-2**24
        energy = k*x.square().sum()
        force, = torch.autograd.grad(energy, x)
        return dict(E=energy.reshape(1), Fa=-force)


def test_the_candidate_can_pass_rotation_and_prediction_but_fail_promoted_control():
    model = CancelledSpring().eval()
    sampled = certify(model, DATA, method="sampled", reference=model, compare_fp64=True, pairs=7)
    for k in ("rotation_E", "rotation_Fa", "change_E", "change_Fa"):
        assert sampled.checks[k]["max"] == 0.
    assert sampled.checks["fp64_Fa"]["median"] > 2
    assert "promoted" in sampled.summary()
    risk = certify(model, DATA, method="risk", reference=model, pairs=7,
                   tolerance={"E": 0.}, change_tolerance={"Fa": 0.}, fp64_tolerance={"Fa": .1})
    assert risk.status == "inconclusive"
    assert risk.evidence["exceedances"] == {"rotation_E": 0, "change_Fa": 0, "fp64_Fa": 7}
    assert risk.evidence["failures"] == 7
    net, record = compile_rotation_precision(model, DATA, **OPTIONS)
    assert record["selected"] == "fp64" and net.k.dtype == torch.float64
    assert record["candidates"][0]["screen"]["exceedances"]["fp64_Fa"] == 1
    assert record["candidates"][1]["validation"]["maxima"]["fp64_Fa"] == 0.
    assert apply_rotation_precision(model, json.loads(json.dumps(record))).k.dtype == torch.float64
    assert model.k.dtype == torch.float32


def test_original_poses_are_vetoed_even_for_uniform_frame_sampling(monkeypatch):
    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency",
                        lambda net, *args: [1. if net.k.dtype == torch.float32 else 2.])
    zero = dict(DATA, Ra=[[0., 0., 0.], [0., 0., 0.]])
    _, record = compile_rotation_precision(CancelledSpring().eval(), zero,
                                           holdouts=[DATA], frame_sampling="uniform", **OPTIONS)
    original = record["candidates"][0]
    assert original["screen"]["failures"] == 0
    assert original["identity_drift"]["failed"] == ["fp64_Fa"]
    assert "validation" not in original
    assert record["selected"] == "fp64"


class Echo(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.tensor(1., dtype=torch.float32))

    def forward(self, data):
        x = data["Ra"]
        return dict(E=x[0, :1], Fa=x)


def test_already_rounded_input_is_identical_in_both_executions():
    model = Echo().eval()
    report = certify(model, DATA, method="sampled", pairs=4, compare_fp64=True,
                     reference=Echo().double().eval())
    assert report.checks["change_Fa"]["max"] > 0.
    assert report.checks["fp64_Fa"]["max"] == 0.
    assert report.evidence["probability"]["simultaneous_claims"] == 6


def test_automatic_table_rebuild_does_not_contaminate_the_control():
    net = load_model("efa", init_seed=42, dtype=torch.float32)
    tables = {k: v.clone() for k, v in net.named_buffers() if k.endswith(("_grid_u", "_grid_w"))}
    assert tables
    high, info = _promoted(net)
    assert set(info["restored"]).intersection(tables)
    for name, value in tables.items():
        assert high.get_buffer(name).dtype == torch.double
        assert torch.equal(high.get_buffer(name), value.double())
        assert torch.equal(net.get_buffer(name), value)


def test_downcast_outputs_and_invalid_budgets_fail_closed():
    class Pinned(Echo):
        def forward(self, data):
            return {k: t.float() for k, t in super().forward(data).items()}

    with pytest.raises(ValueError, match="FP64 energies"):
        certify(Pinned().eval(), DATA, method="sampled", pairs=1, compare_fp64=True)
    for invalid in ({}, "F", {"x": 1}, {"Fa": -1.}, {"E": False}, {"Fa": float("nan")}):
        with pytest.raises(ValueError):
            compile_rotation_precision(CancelledSpring().eval(), DATA, **dict(OPTIONS, fp64_tolerance=invalid))


def test_cli_fp64_control_and_precision_limits(tmp_path, monkeypatch, capsys):
    from enerzyme.cli import main

    dataset = tmp_path / "h2.json"
    dataset.write_text(json.dumps([DATA]))
    args = ["schnet", "--init-seed", "12", "--dataset", str(dataset), "--json"]

    def run(command, *flags):
        monkeypatch.setattr(sys, "argv", ["enerzyme", command, *args, *flags])
        assert main() == 0
        return json.loads(capsys.readouterr().out)

    sample = run("certify", "--method", "sampled", "--compare-fp64", "--pairs", "2")
    assert "fp64_Fa" in sample["checks"]
    limit = ["--fp64-tolerance", "Fa=0.1", "--max-probability", ".5"]
    risk = run("certify", "--method", "risk", *limit)
    assert set(risk["checks"]) == {"fp64_Fa"}
    selection = run("precision", "--tolerance", "Fa=.1", "--max-local", "0", "--repeats", "1", *limit)
    assert selection["design"]["thresholds"]["fp64_Fa"] == .1
    assert selection["selected"] is not None
    with pytest.raises(SystemExit, match="2"):
        run("certify", "--fp64-tolerance", "Fa=.1")


class LookupSpring(torch.nn.Module):
    def __init__(self):
        from enerzyme.models.layers.atom_embedding import NuclearEmbedding

        super().__init__()
        self.table = NuclearEmbedding(8, 1)
        self.float().eval()
        # Leave the cache cold on purpose, as after an in-place update.
        with torch.no_grad():
            self.table.config_linear.weight.fill_(.1)
            self.table.element_embedding.fill_(.2)

    def forward(self, data):
        x = data["Ra"]
        k = self.table.get_embedding(data["Za"])
        energy = (k*x.square()).sum().reshape(1)
        force, = torch.autograd.grad(energy.sum(), x)
        return dict(E=energy, Fa=-force)


def test_cold_embedding_lookup_is_fixed_for_measurement_only():
    from enerzyme.certification.inputs import model_digest
    from enerzyme.models.mp.rotation_precision import _candidates

    net = LookupSpring()
    before = net.table.embedding.clone()
    good = net.table._table().detach()
    assert not torch.equal(before, good)
    cold = model_digest(net)
    promoted, info = _promoted(net)
    assert info["fixed_lookups"] == ["table.embedding"]
    charges = torch.arange(1, 9, dtype=torch.long)
    assert torch.equal(promoted.table.get_embedding(charges), good[1:].double())
    assert torch.equal(before, net.table.embedding)
    # An actual inference policy must keep using its learned projection.
    deployed = next(m for name, m, _ in _candidates(net, 0, True) if name == "fp64")
    full = deployed.table.get_embedding(charges)
    assert torch.equal(full, deployed.table._table()[1:]) and not torch.equal(full, good[1:].double())
    assert torch.equal(net.table.get_embedding(charges), good[1:])
    assert model_digest(net) == cold
    with torch.no_grad():
        net.table.element_embedding.add_(.03)
    assert model_digest(net) != cold


def test_cold_embedding_policy_replays_after_the_first_execution(monkeypatch):
    from enerzyme.models.mp.rotation_precision import _identity

    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency",
                        lambda net, *args: [1. if net.table.embedding.dtype == torch.double else 2.])
    net, other = LookupSpring(), LookupSpring()
    high, report = compile_rotation_precision(net, DATA, **OPTIONS)
    assert report["selected"] == "fp64"
    replay = apply_rotation_precision(other, report)
    assert _identity(high) == _identity(replay)
    for m in (other, replay):
        certify(m, DATA, method="sampled", pairs=1, compare_fp64=True)
    assert _identity(high) == _identity(replay)
    assert _identity(apply_rotation_precision(other, report)) == _identity(high)


def test_roundoff_observations_share_the_effective_lookup():
    pytest.importorskip("flint")
    report = certify(LookupSpring(), DATA, method="roundoff", compare_fp64=True,
                     compare_device="cpu", compare_repeats=2)
    for field in ("comparison", "fp64_control"):
        assert report.evidence[field]["fixed_lookups"] == ["table.embedding"]
    assert report.evidence["comparison"]["maxima"]["vs_cpu"]["Fa"]["frobenius"] == 0.
    assert report.evidence["fp64_control"]["vs_real"]["Fa"]["frobenius"] < 1.e-12
