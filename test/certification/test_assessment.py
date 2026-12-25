"""One fixed new recipe, local failures, deployment controls and measured budgets."""

from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml

from enerzyme import assess, certify
from enerzyme.certification import load_model, molecular_graph
from enerzyme.cli import main


EXAMPLE = Path(__file__).resolve().parents[2] / "example/compiler/first_network.yaml"
WATER = {"Za": [8, 1, 1], "Ra": [[0., 0., 0.], [.7, .6, 0.], [-.8, .3, .1]]}


def design(taper=True):
    spec = yaml.safe_load(EXAMPLE.read_text())
    spec["blocks"]["exchange"]["ops"] = [
        ["filter", "linear", "rbf", "C"],
        ["weights", "mul", "filter", "window"],
        ["sender_state", "sender", "x"],
        ["pair", "mul", "weights" if taper else "filter", "sender_state"],
        ["incoming", "sum_receiver", "pair"],
        ["state", "add", "x", "incoming"],
    ]
    if not taper:
        del spec["blocks"]["exchange"]["ops"][1]
    spec["blocks"]["exchange"]["returns"] = ["state"]
    spec["schedule"] = ["exchange", "exchange"]
    return spec


def test_new_design_keeps_source_obligations_separate_from_contacts(tmp_path):
    case = design(False)
    original = deepcopy(case)
    assert certify(case, symmetry="E(3)", permutation=True, gradient_consistency=True).status == "certified"
    r = assess(case)
    assert case == original
    assert r["status"] == "review" and r["review"] == ["continuity"]
    assert r["continuity"]["issues"][0]["witness"]["reason"] == "affine_bias"
    assert r["continuity"]["proposed_edits"]
    assert r["metrics"] == {} and "sample" not in r
    crossing = tmp_path / "cross.npz"
    np.savez(crossing, R=[[[0, 0, 0], [d, 0, 0], [0, .8, 0]] for d in (4.99, 5.01)], z=[6, 1, 8])
    opts = dict(trajectory=crossing, limits={"contact_work": 1.e-7})
    risk = assess(case, **opts)
    assert risk["status"] == "fail" and risk["exceeded"] == ["contact_work"]
    assert risk["contacts"]["worst_work"]["step"] == 1
    assert risk["contacts"]["coverage"] == "complete"
    guarded = assess(design(), **opts)
    assert guarded["status"] == "pass" and guarded["metrics"]["contact_work"] < 1e-9
    assert json.loads(json.dumps(guarded, allow_nan=False)) == guarded
    assert guarded["model"]["config_sha256"] != risk["model"]["config_sha256"]


def test_timing_and_missing_evidence(tmp_path):
    np.savez(tmp_path / "no_change.npz", R=[WATER["Ra"]] * 2, z=WATER["Za"])
    model = load_model(EXAMPLE, init_seed=23).train()
    state = torch.get_rng_state()
    data = dict(WATER, E=2., Fa=np.zeros((3, 3)))
    report = assess(model, dataset=data, repeats=2, mode="train", trajectory=tmp_path / "no_change.npz",
                    limits={"contact_work": 1., "force_mae": 100., "incremental_peak_mib": 100.})
    assert report["status"] == "review" and not report["exceeded"]
    assert report["contacts"]["coverage"] == "no_events"
    assert report["sample"]["label_errors"] == "untrained"
    assert set(report["missing"]) == {"force_mae", "contact_coverage", "contact_work", "incremental_peak_mib"}
    assert report["sample"]["timing"]["mode"] == "train"
    assert report["metrics"]["median_ms"] > 0 and "force_mae" not in report["metrics"]
    assert model.training and all(p.grad is None for p in model.parameters())
    assert torch.equal(torch.get_rng_state(), state)
    assert "idx_i" not in data
    assert assess(EXAMPLE, max_neighbors=2)["status"] == "review"


def test_strict_checkpoint_observations_and_mae(tmp_path):
    model = load_model(EXAMPLE, init_seed=12, dtype=torch.double)
    ckpt = tmp_path / "data.pt"
    torch.save(dict(model=model.state_dict(), std=3., mean=-2.), ckpt)
    graph = molecular_graph(WATER)
    graph["Ra"].requires_grad_()
    raw = model(graph)
    e, f = float(raw["E"].detach()) * 3 - 2, raw["Fa"].detach().numpy() * 3
    file = tmp_path / "d.npz"
    np.savez(file, R=[WATER["Ra"]] * 2, z=WATER["Za"], E=[[e], [e + 3]], F=[f, f + 1])
    kw = dict(dataset=file, checkpoint=ckpt, energy_scale="std", energy_shift="mean", dtype=torch.double)
    r = assess(EXAMPLE, **kw, all_frames=True, limits={"force_mae": .51, "energy_mae_per_atom": .1})
    assert r["status"] == "fail" and r["exceeded"] == ["energy_mae_per_atom"]
    assert r["metrics"]["energy_mae_per_atom"] == pytest.approx(.5)
    assert r["metrics"]["force_mae"] == pytest.approx(.5)
    s = assess(EXAMPLE, **kw, limits={"force_mae": 1e-10, "symmetry_Fa": 1e-9})
    assert s["status"] == "pass"
    assert s["sample"]["graphs_sha256"] != r["sample"]["graphs_sha256"]
    assert s["metrics"]["energy_mae_per_atom"] < 1e-10
    with pytest.raises(ValueError, match="std"):
        assess(EXAMPLE, energy_scale="std")


def test_preset_and_cli_status(monkeypatch, capsys, tmp_path):
    output = tmp_path / "out.json"

    def check(*extra):
        monkeypatch.setattr(sys, "argv", ["enerzyme", "assess", "schnet", "--block-backend", "recipe",
                                          "--json", "--require-pass", *extra])
        status = main()
        data = json.loads(capsys.readouterr().out)
        return status, data

    code, r = check("--output", str(output))
    assert code == 0 and r == json.loads(output.read_text()) and r["status"] == "pass"
    code, r = check("--limit", "median_ms=3")
    assert code == 1 and r["missing"] == ["median_ms"]
    assert check("--output", str(output))[0] == 2 and json.loads(output.read_text())["status"] == "pass"
    assert check("--limit", "symmetry_E=1", "--limit", "symmetry_E=2")[0] == 2


@pytest.mark.parametrize("options", [
    dict(limits={"bad": 1}), dict(limits={"force_mae": True}), dict(limits={"median_ms": float("nan")}),
    dict(repeats=1), dict(cutoff=4), dict(mode="other"), dict(energy_scale=-2.), dict(energy_shift=float("inf")),
    dict(symmetry="unrecognized"), dict(indices=[1]), dict(max_neighbors=3, trajectory="a.npz"),
])
def test_incompatible_requests(options):
    with pytest.raises(ValueError):
        assess(EXAMPLE, **options)


def test_no_implicit_periodicity_or_label_broadcasting(tmp_path):
    periodic = tmp_path / "periodic.npz"
    np.savez(periodic, R=[WATER["Ra"]], z=WATER["Za"], cell=np.eye(3))
    with pytest.raises(ValueError, match="periodic"):
        assess(EXAMPLE, dataset=periodic)
    with pytest.raises(ValueError, match="shape"):
        assess(EXAMPLE, dataset=dict(WATER, Fa=0.))
    with pytest.raises(ValueError, match="finite"):
        assess(EXAMPLE, dataset=dict(WATER, E=np.nan))


def test_explicit_no_probe_budget_and_extxyz_labels(tmp_path):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    crossing = tmp_path / "contacts.npz"
    np.savez(crossing, R=[[[0, 0, 0], [d, 0, 0]] for d in (4.9, 5.1)], z=[6, 1])
    r = assess(EXAMPLE, trajectory=crossing, max_probes=0)
    assert r["status"] == "review" and r["contacts"]["events"] == 1
    assert r["missing"] == ["contact_coverage"] and "contact_work" not in r["metrics"]
    xyz = tmp_path / "labels.extxyz"
    atoms = Atoms("OHH", positions=WATER["Ra"])
    atoms.calc = SinglePointCalculator(atoms, energy=-2.5, forces=np.ones((3, 3)))
    write(xyz, atoms)
    report = assess(EXAMPLE, dataset=xyz)
    assert report["sample"]["labels"] == ["E", "Fa"]
    assert report["sample"]["label_errors"] == "untrained"


def test_compare_prevents_cross_target_or_label_rankings():
    from enerzyme.diagnostics import compare_assessments

    first = assess(EXAMPLE, dataset=dict(WATER, E=.1), repeats=1)
    new = assess(design(), dataset=dict(WATER, E=.1), repeats=1)
    delta = compare_assessments(first, json.loads(json.dumps(new)))
    assert delta["candidate_minus_baseline"]["median_ms"] == new["metrics"]["median_ms"] - first["metrics"]["median_ms"]
    for key in ("graphs_sha256", "labels_sha256", "dtype", "target"):
        other = deepcopy(new)
        other["sample"][key] = "different"
        with pytest.raises(ValueError, match=key):
            compare_assessments(first, other)
    new["sample"]["timing"]["mode"] = "train"
    with pytest.raises(ValueError, match="mode"):
        compare_assessments(first, new)
