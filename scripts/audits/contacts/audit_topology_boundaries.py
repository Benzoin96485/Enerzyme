"""Seeded controls for radial windows, several row domains and a rank exchange.

Use the same initialized state for each pair of designs. All displacements
are in angstroms. Residuals and force differences use each model's own units.
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from ase import Atoms

from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import calibrate_continuity, explain_continuity, load_recipe
from enerzyme.models.mp.recipe.contacts import Pairs, _pipeline_evaluator
from enerzyme.models.mp.recipe.ir import load_model_document
from scripts.audits.contacts.audit_topology_catalog import default_entry

CONFIG = Path(__file__).resolve().parents[3] / "enerzyme" / "config"
RADII = {
    "cace": [5.5],
    "cace_ethanol": [4.0],
    "camp": [5.0],
    "chgnet": [3.0, 5.0],
    "dpa3": [4.0, 6.0],
    "e2former_v3": [6.0],
    "e2former_v3_flash": [5.0],
    "equireann": [5.0],
    "facto": [6.0],
    "gemnet_oc": [6.0],
    "gemnet_q": [5.0, 10.0],
    "geodite": [6.0],
    "penne": [4.0, 6.0],
    "reann": [5.0],
    "tucip": [5.5],
}
STANDALONE = ("channel_mixing", "species_feedback", "pair_response", "weighted_paths")


def build(entry, reference=None):
    entry = deepcopy(entry)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        model = build_model("recipe", entry.get("layers"), entry["build_params"], verbose=0)
    if reference is not None:
        model.load_state_dict(reference.state_dict(), strict=True)
    return model


def measure(model, pos, direction, numbers, *, rank_exchange=False):
    radius = model.recipe_spec["cutoff"]
    inputs = {}
    if model.recipe_spec.get("roles", {}).get("water"):
        inputs["hoh_o_mask"] = torch.zeros(len(pos), dtype=torch.bool)
    pairs = Pairs(Atoms(numbers=numbers, positions=pos), radius)
    evaluate = _pipeline_evaluator(model, numbers, pairs, radius, 1.0, inputs)
    rows = []
    for h in (1e-3, 1e-6):
        d = h * direction
        frames = np.stack([pos - d, pos + d])
        if rank_exchange:
            _check_exchange(frames)
        else:
            events = list(pairs.events(frames, pos[1, 0]))
            if len(events) != 1 or (events[0]["i"], events[0]["j"]) != (0, 1):
                raise ValueError("the test pair must cross alone")
        energy, force = evaluate(frames)
        residual = energy[1] - energy[0] + np.sum((force[0] + force[1]) * d)
        rows.append(dict(h=h, work_residual=float(residual), max_dF=float(abs(force[0] - force[1]).max())))
    return rows


def crossing(model, r):
    pos = np.array([[0.0, 0.0, 0.0], [r, 0.0, 0.0], [1.3, 1.2, 0.35], [r - 1.14, -0.8, 0.38]])
    direction = np.zeros_like(pos)
    direction[1, 0] = 1.0
    return measure(model, pos, direction, [6, 8, 1, 1])


def _check_exchange(frames):
    distances = np.linalg.norm(frames[:, :, None] - frames[:, None], axis=-1)
    if np.any((distances[0] < 6.0) != (distances[1] < 6.0)):
        raise ValueError("a radius crossing would confound the rank exchange")
    # Exclude self. Verify the entire directed graph, including other receivers.
    distances[:, np.arange(10), np.arange(10)] = np.inf
    rank = distances.argsort(axis=-1).argsort(axis=-1)
    keep = (rank < 8) & (distances < 6.0)
    if np.argwhere(keep[0] != keep[1]).tolist() != [[0, 8], [0, 9]]:
        raise ValueError("expected one exchange at the eighth-neighbor limit")


def rank_control(entry, model):
    """Exchange two chemically distinct senders strictly inside the radius."""
    rng = np.random.default_rng(2026)
    rays = rng.normal(size=(9, 3))
    unit = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    radii = np.r_[np.linspace(1.7, 2.9, 7), 3.2, 3.2]
    pos = np.vstack([np.zeros(3), unit * radii[:, None]])
    direction = np.zeros_like(pos)
    direction[-1] = unit[-1]
    z = [6, 1, 8, 1, 6, 1, 7, 8, 1, 6]
    modified = deepcopy(entry)
    bridge = modified["build_params"]["recipe"]["edge_views"]["bridge"]
    if bridge.pop("limit") != 8:
        raise ValueError("the bridge limit changed")
    control = build(modified, model)
    return {
        name: measure(m, pos, direction, z, rank_exchange=True)
        for name, m in (("capped", model), ("bridge_uncapped", control))
    }


def external_list_control():
    """Exercise the optional full-list embedding with three actual graph radii."""
    model = build(load_model_document(CONFIG / "recipe_xpainn.yaml")[1])
    results = {}
    for radius in (4.5, 5.0, 5.5):
        pos = np.array([[0.0, 0.0, 0.0], [radius, 0.0, 0.0], [1.3, 1.2, 0.35], [radius - 1.14, -0.8, 0.38]])
        delta = np.zeros_like(pos)
        delta[1, 0] = 0.5
        report = calibrate_continuity(
            model, [pos - delta, pos + delta], atomic_numbers=[6, 8, 1, 1], external_cutoff=radius
        )
        (contact,) = [
            event for event in report["calibration"]["measurements"] if (event["i"], event["j"]) == (0, 1)
        ]
        results[str(radius)] = dict(status=report["status"], probes=contact["probes"])
    return results


def run(*, xpainn=False):
    results = {}
    if xpainn:
        results["xpainn"] = external_list_control()
    for name, radii in RADII.items():
        _, entry = load_model_document(CONFIG / f"recipe_{name}.yaml")
        model = build(entry)
        report = explain_continuity(model, suggest=True)
        rows = results[name] = dict(
            status=report["status"], crossings={str(r): crossing(model, r) for r in radii}
        )
        if name == "gemnet_oc":
            rows["rank_exchange"] = rank_control(entry, model)
        if name == "camp":
            entry["build_params"]["recipe"] = report["design"]["candidate"]["recipe"]
            rows["candidate"] = crossing(build(entry, model), radii[0])
    for name in (*STANDALONE, "mobile_sites"):
        spec = load_recipe(CONFIG / "recipes" / f"{name}.yaml")
        entry = default_entry(spec)
        model = build(entry)
        r = spec["cutoff"]
        rows = results[name] = dict(
            default_status=explain_continuity(model)["status"], default=crossing(model, r)
        )
        if name in STANDALONE:
            design = explain_continuity(spec, suggest=True)["design"]
            rows["candidate"] = crossing(build(default_entry(design["candidate"]["recipe"]), model), r)
            gaussian = next(layer for layer in entry["layers"] if layer["name"] == "GaussianRBF")
            gaussian["params"].update(apply_cutoff_fn=True, cutoff_fn="cosine")
            rows["windowed_rbf"] = crossing(build(entry, model), r)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--xpainn", action="store_true", help="also probe an available XequiNet XEmbedding")
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = run(xpainn=args.xpainn)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
