"""Offline end-to-end topology calibration and architecture suggestions."""

from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from enerzyme.models.mp.recipe import build_recipe, calibrate_continuity, explain_continuity, load_recipe
from enerzyme.models.mp.recipe.__main__ import main
from scripts.audits.contacts.audit_topology_limits import equflash_model, pipeline

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "enerzyme/config/recipe_equflashv2.yaml"


def scalar():
    return load_recipe(ROOT / "example/compiler/first_network.yaml")


def frames(*distances):
    return np.array([[[0.0, 0.0, 0.0], [d, 0.0, 0.0]] for d in distances])


def biased_step(x):
    r2 = (x**2).sum(axis=(1, 2))
    return r2 + 2 * (r2 < 25.0), -2 * x


def test_measure_radius_and_keep_static_status():
    result = calibrate_continuity(
        scalar(),
        frames(4.0, 6.0, 4.0),
        evaluate=biased_step,
        suggest=True,
        energy_tolerance=0.01,
        force_tolerance=0.1,
        total_energy=[4.0, 2.0, 4.0],
    )
    assert result["status"] == "guarded"
    data = result["calibration"]
    assert data["coverage"] == "complete" and data["checks"] == [0]
    assert data["above_tolerance"] == 2
    assert result["design"]["actions"][0]["action"] == "review_boundary"
    assert [e["probes"][-1]["jump"] for e in data["measurements"]] == pytest.approx([-2.0, 2.0])
    assert data["net_jump"] == pytest.approx(0.0, abs=1e-12)
    assert data["balance"]["rms_residual"] < 1e-12
    assert data["summary"][-1]["max_jump"] == pytest.approx(2.0)
    assert data["summary"][-1]["max_dF"] < 1e-5
    json.dumps(result, allow_nan=False)


def test_limited_unresolved_contacts_need_one_scan_and_no_model_copy(monkeypatch):
    from enerzyme.certification import load_model
    from enerzyme.models.mp import calibration
    from enerzyme.models.mp.recipe.contacts import Pairs

    # Two coincident crossings at each transition. Limit the probes, but
    # count both directions and all later events in the same interval.
    path = frames(4.9, 4.9, 5.1, 4.9)
    path = np.concatenate((path, -path[:, 1:]), axis=1)
    net = load_model(scalar(), init_seed=19)
    scans = []
    roots = Pairs._roots

    def scan(self, states, radius):
        if len(states) > 2:  # Exclude isolation checks on bracket endpoints.
            scans.append(len(states))
        return roots(self, states, radius)

    monkeypatch.setattr(Pairs, "_roots", scan)
    monkeypatch.setattr(calibration, "_copy_model", lambda m: pytest.fail("No isolated measurements"))
    data = calibrate_continuity(net, path, atomic_numbers=[8, 1, 1], max_probes=1)["calibration"]
    assert scans == [4]
    assert (data["events"], data["probed"], data["coverage"]) == (4, 1, "unresolved")


def test_missing_data_is_not_a_pass():
    def unexpected(_):
        pytest.fail("no isolated events")

    for positions, coverage in [
        (frames(1.0, 2.0), "no_events"),
        (np.concatenate((frames(4.0, 6.0), -frames(4.0, 6.0)[:, 1:]), axis=1), "unresolved"),
    ]:
        result = calibrate_continuity(
            scalar(), positions, evaluate=unexpected, energy_tolerance=0.01, total_energy=[0.0, 1.0]
        )
        data = result["calibration"]
        assert data["coverage"] == coverage and data["net_jump"] is None
        assert not data["summary"] and data["balance"] is None and data["above_tolerance"] is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("geometry", ["isolated", "image", "strain"])
def test_contact_endpoint_ownership_and_repeated_boundary_frames(dtype, geometry):
    # The strict test excludes equality. An outside approach to 5.0 has
    # no event, but touching 5.0 from inside and returning has two.
    d = np.array([5.001, 5., 5., 4.99, 5., 4.99, 5., 5.001], dtype=dtype)
    x, cell = frames(*d).astype(dtype), None
    if geometry == "image":
        cell = np.diag([16., 14., 15.])
        x[:, 1, 0] -= 16
    elif geometry == "strain":
        cell = np.array([np.diag([a, 14., 15.]) for a in d], dtype=dtype)
        x = x[:, :1]

    def evaluate(r, lattice=None):
        values = (np.zeros(len(r)), np.zeros_like(r))
        return values if lattice is None else (*values, np.zeros_like(lattice))

    data = calibrate_continuity(scalar(), x, cell=cell, evaluate=evaluate)["calibration"]
    assert data["coverage"] == "complete" and data["events"] == 4
    assert [(e["step"], e["alpha"], e["leaving"]) for e in data["measurements"]] == [
        (3, 0., False), (4, 1., True), (5, 0., False), (6, 1., True),
    ]
    if cell is not None:
        assert all(e["shift"] == [1, 0, 0] for e in data["measurements"])


def test_endpoint_exits_contribute_to_work_and_input_precision(tmp_path):
    from enerzyme import assess

    # A second, ordinary crossing used to earn complete coverage even
    # when the root of 4.99 -> 5.0 rounded to 1.000000000000002.
    x = np.array([[[0., 0., 0.], [a, 0., 0.], [0., b, 0.]]
                  for a, b in ((4.99, 5.2), (5., 5.2), (5.01, 4.8))])

    def evaluate(r):
        return 8. * (r[:, 1, 0] < 5.), np.zeros_like(r)

    data = calibrate_continuity(scalar(), x, evaluate=evaluate, total_energy=evaluate(x)[0],
                                energy_tolerance=.01)["calibration"]
    assert data["events"] == data["isolated"] == 2 and data["above_tolerance"] == 1
    assert data["net_jump"] == -8. and data["balance"]["end_residual"] == 0.
    path = tmp_path / "contacts.npz"
    np.savez(path, R=x, z=[6, 1, 8])
    report = assess(scalar(), trajectory=path, init_seed=5, dtype=torch.float32, limits={"contact_unresolved": 0})
    assert report["status"] == "fail" and report["metrics"]["contact_unresolved"] == 1
    np.savez(path, R=frames(5.001, 5.), z=[6, 1])
    report = assess(scalar(), trajectory=path, init_seed=5, dtype=torch.float64)
    assert report["status"] == "review" and report["contacts"]["coverage"] == "no_events"


def test_tangent_and_one_ulp_interior_excursion_are_distinct():
    for distance, count in ((np.nextafter(5., np.inf), 0), (5., 0), (np.nextafter(5., 0.), 2)):
        x = frames(-.27, .11)
        x[:, 1, 1] = distance
        data = calibrate_continuity(scalar(), x, evaluate=biased_step, max_probes=0)["calibration"]
        assert data["events"] == count
    data = calibrate_continuity(scalar(), frames(-5., 5.), evaluate=biased_step)["calibration"]
    assert [(e["alpha"], e["leaving"]) for e in data["measurements"]] == [(0., False), (1., True)]


@pytest.mark.parametrize(
    "options",
    [
        {"energy_tolerance": -1.0},
        {"force_tolerance": float("inf")},
        {"cutoff": 3.0},
        {"atomic_numbers": [1]},
        {"cell": np.zeros((2, 3, 3))},
        {"total_energy": [1.0]},
        {"energy_scale": 2.0},
        {"energy_scale": 0.0},
    ],
)
def test_invalid_probe_inputs(options):
    with pytest.raises(ValueError):
        calibrate_continuity(scalar(), frames(4.0, 6.0), evaluate=biased_step, **options)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_nonfinite_predictions(value):
    with pytest.raises(ValueError, match="nonfinite"):
        calibrate_continuity(scalar(), frames(4.0, 6.0), evaluate=lambda x: (np.full(len(x), value), x))


def test_periodic_crossing_keeps_a_specific_shift():
    # Only the image at x-8 reaches a distance of 5. The base pair stays inside.
    result = calibrate_continuity(
        scalar(),
        frames(2.8, 3.2),
        cell=np.diag([8.0, 20.0, 20.0]),
        evaluate=lambda x: (np.zeros(len(x)), 0 * x),
    )
    events = result["calibration"]["measurements"]
    assert len(events) == 1 and events[0]["shift"] == [-1, 0, 0]
    assert not events[0]["leaving"]


def test_projected_gate_repeated_block_is_checked_once_and_original_is_unchanged():
    spec = scalar()
    del spec["blocks"]["exchange"]["ops"][1]
    spec["blocks"]["exchange"]["ops"][2][2] = "filter"
    spec["schedule"] *= 2
    original = deepcopy(spec)
    result = explain_continuity(spec, suggest=True)
    assert result["status"] == "risk" and len(result["design"]["actions"]) == 2
    candidate = result["design"]["candidate"]
    assert candidate["changes_function"] and candidate["requires_retraining"] and not candidate["applied"]
    assert len(candidate["edits"]) == 1
    assert explain_continuity(build_recipe(candidate["recipe"]))["status"] == "guarded"
    assert spec == original
    cap = explain_continuity(spec, max_neighbors=4, suggest=True)
    assert cap["design"]["candidate"] is None
    assert "check_replacements" in [x["action"] for x in cap["design"]["actions"]]


@pytest.mark.parametrize("mode", [False, True])
def test_continuity_edit_preserves_conditional_readout(mode):
    from enerzyme import assess
    from enerzyme.models.presets.recipe import _standalone_params, default_layers

    spec = load_recipe(ROOT / "example/compiler/exchange_unwindowed.yaml")
    layers = default_layers(spec)
    readout = next(layer for layer in layers if layer["name"] == "SimpleReadout")
    readout["params"]["shallow_ensemble_size"] = 2
    layers.append(dict(name="ShallowEnsembleReduce", params=dict(var=["E", "Fa"], test_only=True)))
    entry = dict(architecture="recipe", layers=layers, build_params=_standalone_params(spec))
    source = {"Modelhub": {"internal_FFs": {"FF01": entry}}}
    report = assess(source, init_seed=5, test_mode=mode)
    assert report["continuity"]["proposed_edits"] and report["continuity"]["status"] == "risk"


def test_higher_order_candidate_and_unnamed_window():
    source = scalar()
    assert explain_continuity(source, suggest=True)["design"]["candidate"] is None
    result = explain_continuity(source, order=2, suggest=True)
    assert result["design"]["actions"][0]["action"] == "increase_order"
    proposal = result["design"]["candidate"]
    assert explain_continuity(proposal["recipe"], order=2)["checks"][0]["power"] == 4
    source.update(schema=2, window_input="cutoff_values_sr")
    assert explain_continuity(source, suggest=True)["design"]["candidate"] is None


def test_local_cartesian_and_density_ops():
    hyff = explain_continuity(pipeline("hyff"), order=2)
    assert hyff["status"] == "risk"
    assert {c["cutoff"] for c in hyff["checks"] if c["status"] == "guarded"} == {3.5, 4.5}
    # A direction divided by max(r, 1e-9) has an inner derivative switch.
    assert {(c["operation"], c["cutoff"]) for c in hyff["checks"] if c["status"] != "guarded"} == {
        ("clamp", 1.e-9)
    }
    for name in ("cace", "cace_ethanol"):
        model = pipeline(name)
        audit = explain_continuity(model)
        assert audit["status"] == "guarded"
        assert explain_continuity(model.recipe_spec)["status"] == "unknown"
        assert not any(c["reason"] == "unknown_row_coupling" for c in audit["checks"])
        spec = deepcopy(model.recipe_spec)
        spec.pop("window_input")
        assert explain_continuity(spec, order=2)["status"] == "guarded"


def dimer_path(radius=6.0):
    axis = np.array([2.0, 3.0, 6.0]) / 7
    return np.array(
        [
            [[0.0, 0.0, 0.0], [-1.35, -0.52, -0.34], r * axis, r * axis + [1.1, 0.7, 0.43]]
            for r in (radius - 0.01, radius + 0.01)
        ]
    )


def test_pipeline_read_only_and_candidate_matches_independent_edit():
    from enerzyme.models.ff import build_model
    from enerzyme.models.mp.recipe.ir import load_model_document

    # Inject a single affine projection to exercise a failure after a smooth basis.
    _, entry = load_model_document(CONFIG)
    for block in entry["build_params"]["recipe"]["blocks"].values():
        weights = next(op for op in block["ops"] if op[0] == "weights")
        weights[1:] = ["linear", "rbf", "3C"]
    model = build_model("recipe", entry["layers"], entry["build_params"], verbose=0).train()
    report = explain_continuity(model)
    assert report["status"] == "risk"
    for row in report["checks"]:
        assert row["reason"] == "affine_bias" and row["path"] == ["weights", "message", "pooled"]
    state = {k: t.clone() for k, t in model.state_dict().items()}
    before = torch.random.get_rng_state()
    result = calibrate_continuity(model, dimer_path(), atomic_numbers=[6, 1, 8, 1], suggest=True)
    assert model.training and torch.equal(torch.random.get_rng_state(), before)
    for k, t in model.state_dict().items():
        torch.testing.assert_close(t, state[k], rtol=0, atol=0)
    assert all(p.grad is None and p.dtype == torch.float32 for p in model.parameters())
    assert result["calibration"]["events"] == 1
    candidate = result["design"]["candidate"]
    assert candidate["recipe"]["window_input"] == "cutoff_values_sr"
    assert {e["block"] for e in candidate["edits"]} == {"hidden", "final"}
    for block in candidate["recipe"]["blocks"].values():
        gate = next(row for row in block["ops"] if row[0] == "weights_tapered")
        assert gate[1:] == ["mul", "weights", "window"]
        assert "weights_tapered" in next(row for row in block["ops"] if row[0] == "message")
    with pytest.raises(ValueError, match="graph-aware"):
        calibrate_continuity(model, dimer_path(), atomic_numbers=[6, 1, 8, 1], max_neighbors=2)


def test_modelhub_cli(tmp_path, monkeypatch, capsys):
    np.savez(tmp_path / "trajectory.npz", R=dimer_path(), z=[6, 1, 8, 1], U=[1.0, 2.0], K=[1.0, 1.0])
    net = equflash_model()
    torch.save(dict(model=net.state_dict(), std=2.0), tmp_path / "model.pt")
    base = [
        "recipe",
        str(CONFIG),
        "--continuity",
        "--suggest",
        "--trajectory",
        str(tmp_path / "trajectory.npz"),
    ]
    monkeypatch.setattr(sys, "argv", base)
    with pytest.raises(SystemExit):
        main()
    monkeypatch.setattr(
        sys,
        "argv",
        base + ["--checkpoint", str(tmp_path / "model.pt"), "--energy-scale", "std", "--energy-balance"],
    )
    main()
    r = json.loads(capsys.readouterr().out)
    assert r["status"] == "guarded" and r["design"]["candidate"] is None
    assert r["calibration"]["balance"]["end_delta"] == 1.0
    torch.save({"model": {}}, tmp_path / "model.pt")
    with pytest.raises(SystemExit):
        main()


def test_long_range_field_requires_its_own_boundary():
    model = pipeline("visnet_pima")
    z = [6, 1, 8, 1]
    with pytest.raises(ValueError, match="choose one atomic cutoff"):
        calibrate_continuity(model, dimer_path(5.0), atomic_numbers=z)
    short = calibrate_continuity(model, dimer_path(5.0), atomic_numbers=z, cutoff=5.0, suggest=True)
    long = calibrate_continuity(model, dimer_path(15.0), atomic_numbers=z, cutoff=15.0, suggest=True)
    assert short["calibration"]["graph"] == "short"
    assert short["calibration"]["summary"][-1]["max_jump"] < 1e-10
    assert long["calibration"]["graph"] == "long"
    assert {long["checks"][i]["reason"] for i in long["calibration"]["checks"]} == {"hard_multipole_cutoff"}
    assert long["design"]["candidate"] is None
    low, high = long["calibration"]["summary"]
    assert high["max_jump"] > 1e-8
    assert low["max_jump"] == pytest.approx(high["max_jump"], rel=1e-5)


@pytest.mark.parametrize("name", ["escn", "freecg", "visnet", "m3gnet"])
def test_shared_sequence_edits_round_trip_the_pipeline(name):
    from enerzyme.models.ff import build_model
    from enerzyme.models.mp.recipe.ir import load_model_document
    from scripts.audits.contacts.audit_topology_limits import contact_scan

    model = pipeline(name)
    before = deepcopy(model.recipe_spec)
    design = explain_continuity(model, suggest=True)["design"]
    assert model.recipe_spec == before
    candidate = design["candidate"]
    edits = candidate["edits"]
    assert len(edits) == len({edit["block"] for edit in edits}) >= 2
    _, entry = load_model_document(CONFIG.parent / f"recipe_{name}.yaml")
    entry["build_params"]["recipe"] = candidate["recipe"]
    trial = build_model("recipe", entry["layers"], entry["build_params"], verbose=0).double().eval()
    trial.load_state_dict(model.state_dict(), strict=True)
    assert explain_continuity(trial)["status"] == "guarded"
    if name == "escn":
        assert all(e["insert"][2:] == ["window", "global_update"] for e in edits)
        assert contact_scan(model, 6.0)["curves"][-1]["work_residual"] > 1e-6
        assert contact_scan(trial, 6.0)["curves"][-1]["work_residual"] < 1e-10


def test_first_probe_budget_counts_remaining_crossings_and_withholds_balance():
    coordinates = frames(4.99, 5.01, 4.99, 5.01)
    data = calibrate_continuity(scalar(), coordinates, evaluate=biased_step, max_probes=1,
                                total_energy=[1., 0., 1., 0.])["calibration"]
    assert data["events"] == 3 and data["probed"] == data["isolated"] == 1
    assert data["coverage"] == "partial"
    assert data["net_jump"] is None and data["balance"] is None
    assert data["summary"][-1]["max_jump"] == pytest.approx(2.)

    def forbidden(_):
        pytest.fail("A count-only request must avoid model execution")

    data = calibrate_continuity(scalar(), coordinates, evaluate=forbidden, max_probes=0)["calibration"]
    assert data["events"] == 3 and data["probed"] == 0 and data["coverage"] == "unresolved"
    assert data["measurements"] == [] and data["summary"] == []
    for value in (-1, False, 1.5):
        with pytest.raises(ValueError, match="max_probes"):
            calibrate_continuity(scalar(), coordinates, evaluate=forbidden, max_probes=value)


@pytest.mark.parametrize("periodic", [True, False])
def test_refresh_preserves_steps_images_and_two_roots(periodic):
    # Each interval traverses the cutoff twice with the same endpoint masks.
    # The far third atom forces a list rebuild without affecting the contact.
    xyz = np.zeros((4, 3, 3))
    xyz[:, 1, 0] = np.array([-5.1, 5.1, -5.1, 5.1]) + (24 if periodic else 0)
    xyz[:, 1, 1] = .6
    xyz[:, 2, 2] = np.arange(4) * 5.5 + 9
    cell = np.diag([24., 32., 36.]) if periodic else None
    data = calibrate_continuity(scalar(), xyz, cell=cell, evaluate=biased_step)["calibration"]
    expected = [1, 1, 2, 2, 3, 3]
    assert [r["step"] for r in data["measurements"]] == expected
    assert data["isolated"] == 6 and data["coverage"] == "complete"
    assert all(r["shift"] == ([-1, 0, 0] if periodic else [0, 0, 0]) for r in data["measurements"])
    assert len({r["list_start"] for r in data["measurements"]}) > 1


def test_moving_cell_accounts_for_position_and_lattice_work_and_far_self_images():
    # Image (+1,0,0) begins beyond a conventional 2 Å skin. Compression
    # crosses the cutoff on a single atom. No relative particle motion.
    states = np.array([[[1., 2., -.2]], [[.1, -.5, .3]]])
    cells = np.array([[[a, .4, 0.], [.7, 9., .3], [.5, .6, 12.]] for a in (9., 4.5)])

    def energy(positions, lattice):
        # E = ||r||² + ||H||² + 2 * 1(|h_1| < 5). Smooth work of both
        # quadratic terms is integrated exactly by the trapezoid.
        atom = np.einsum("bni,bnj->bij", positions, positions)
        box = np.einsum("bni,bnj->bij", lattice, lattice)
        e = np.trace(atom + box, axis1=1, axis2=2) + 2 * (np.linalg.norm(lattice[:, 0], axis=1) < 5.)
        sigma = 2 * (atom + box) / np.linalg.det(lattice)[:, None, None]
        return e, -2 * positions, sigma

    data = calibrate_continuity(scalar(), states, cell=cells, evaluate=energy)["calibration"]
    assert data["coverage"] == "complete" and data["cell_path"] == "linear"
    event, = data["measurements"]
    assert event["shift"] == [1, 0, 0] and not event["leaving"] and event["i"] == event["j"] == 0
    for value in event["probes"]:
        assert value["jump"] == pytest.approx(2., abs=1.e-12)
        assert value["max_dF"] == pytest.approx(10. * value["eps"])


def test_contact_can_have_a_stress_jump_with_continuous_energy_and_zero_atomic_force():
    cells = np.array([np.diag([a, 8., 10.]) for a in (4.9, 5.1)])

    def energy(r, h):
        distance = h[:, 0, 0]
        e = np.maximum(5. - distance, 0.)
        sigma = np.zeros_like(h)
        sigma[:, 0, 0] = np.where(distance < 5., -1. / 80., 0.)
        return e, np.zeros_like(r), sigma

    data = calibrate_continuity(scalar(), np.zeros((2, 1, 3)), cell=cells, evaluate=energy)["calibration"]
    assert data["events"] == data["isolated"] == 1
    for p in data["summary"]:
        assert p["max_jump"] < 1.e-12 and p["max_dF"] == 0.
        assert p["max_dstress"] == pytest.approx(.0125)


def test_strain_rejects_singular_paths_wrong_stress_and_energy_balance():
    cells = np.array([np.diag([a, 8., 10.]) for a in (4.9, 5.1)])
    r = np.zeros((2, 1, 3))

    def energy(r, h):
        return np.zeros(len(r)), np.zeros_like(r), np.zeros((len(h), 6))

    with pytest.raises(ValueError, match="full stress tensor"):
        calibrate_continuity(scalar(), r, cell=cells, evaluate=energy)
    with pytest.raises(ValueError, match="energy balance"):
        calibrate_continuity(scalar(), r, cell=cells, evaluate=energy, total_energy=[1., 2.])
    cells[1, 0, 0] *= -1
    with pytest.raises(ValueError, match="distortion"):
        calibrate_continuity(scalar(), r, cell=cells, evaluate=energy)


def test_strained_assessment_probes_both_directions_and_respects_the_budget(tmp_path):
    from enerzyme import assess

    # Keep one pair of self images throughout. The other enters and leaves.
    cells = np.array([np.diag([a, 3.7, 11.]) for a in (5.2, 4.8, 5.2)])
    path = tmp_path / "deform.npz"
    np.savez(path, R=np.zeros((3, 1, 3)), z=[1], cell=cells, pbc=True)
    reports = []
    for budget in (0, 1, 2):
        row = assess(scalar(), trajectory=path, max_probes=budget, limits=dict(contact_dstress=1.))
        assert row["contacts"]["isolated"] == budget and row["contacts"]["events"] == 2
        assert bool(row["missing"]) == (budget < 2)
        assert ("contact_dstress" in row["metrics"]) == bool(budget)
        reports.append(row)
    assert reports[2]["metrics"]["contact_work"] < 1.e-9
    assert reports[2]["metrics"]["contact_dF"] == 0.
    assert reports[2]["contacts"]["worst_dstress"]["shift"] == [1, 0, 0]

    row = assess(scalar(), dataset=path, trajectory=path, all_frames=True, stress=True, graph_radius=5.)
    assert row["sample"]["directed_pairs"] == 8
    assert row["metrics"]["contact_dstress"] == pytest.approx(reports[2]["metrics"]["contact_dstress"])
    np.savez(path, R=np.zeros((2, 1, 3)), z=[1], cell=cells)
    with pytest.raises(ValueError, match="cell"):
        assess(scalar(), dataset=path, graph_radius=5.)


def test_fixed_cell_can_probe_stress_without_changing_contact_work():
    cell = np.eye(3) * 12.

    def callback(x, cells):
        energy, forces = biased_step(x)
        return energy, forces, -np.swapaxes(x, 1, 2) @ forces / np.linalg.det(cell)

    data = calibrate_continuity(scalar(), frames(4., 6.), cell=cell, stress=True, evaluate=callback,
                               total_energy=[2., 0.])["calibration"]
    assert data["cell_path"] == "fixed" and data["isolated"] == 1
    assert data["net_jump"] == pytest.approx(-2.)
    assert data["balance"]["end_residual"] == pytest.approx(0., abs=1.e-12)
    assert data["summary"][-1]["max_dstress"] > 0.


def test_coincident_self_images_are_measured_once_without_per_edge_credit(tmp_path):
    from enerzyme import assess

    cells = np.array([np.diag([a, 11., 18.]) for a in (5.1, 4.9)])
    r = np.array([[[0., 0., 0.], [0., 2., 0.]]] * 2)
    calls = []

    def callback(x, cells):
        calls.append(len(x))
        return 2. * (cells[:, 0, 0] < 5.), np.zeros_like(x), np.zeros_like(cells)

    def run(limit):
        return calibrate_continuity(scalar(), r, cell=cells, max_probes=limit, evaluate=callback,
                                    energy_tolerance=.1)["calibration"]

    short = run(1)
    assert short["isolated"] == short["coincident_groups"] == 0 and not calls
    full = run(2)
    assert "input_resolution" not in full
    assert full["events"] == full["probed"] == 2 and calls == [2, 2]
    assert full["isolated"] == 0 and full["coincident_groups"] == 1
    assert full["coverage"] == "partial" and full["net_jump"] is None
    assert full["summary"][-1]["max_jump"] == 2. and full["above_tolerance"] == 1
    event, = full["measurements"]
    assert [(m["i"], m["j"]) for m in event["group"]] == [(0, 0), (1, 1)]

    path = tmp_path / "shell.npz"
    np.savez(path, R=r, z=[1, 8], cell=cells)
    report = assess(scalar(), trajectory=path)
    assert report["contacts"]["worst_work"]["group_size"] == 2
    assert report["contacts"]["input_resolution"]["summary"][-1]["tested"] == 2
    assert "contact_unresolved" not in report["metrics"]
    assert report["status"] == "review" and "contact_coverage" in report["missing"]
    assert "contact_dstress" in report["metrics"] and report["metrics"]["contact_work"] < 1.e-9
