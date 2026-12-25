"""Audit actual contact switches on short NVE paths, including periodic images.

All calculations use unwrapped positions in angstroms. Stored crystal energies
are in eV and molecular energies in kcal/mol. Time steps are in fs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ase.build import bulk
from enerzyme.models.mp.recipe.contacts import Pairs, epsilon_effect

from scripts.audits.contacts.contact_md import EV, integrate, velocities


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


class Crystal:
    def __init__(self, model, atoms):
        self.model = model
        self.device = next(model.parameters()).device
        self.z = torch.tensor(atoms.numbers, dtype=torch.long, device=self.device)
        self.pairs = Pairs(atoms, model.cutoff)
        self.mass = atoms.get_masses()[:, None]
        self.r = atoms.positions
        self.scores = []
        self.handles = []
        for block in model.blocks:
            if hasattr(block, "ga"):
                self.handles.append(
                    block.ga.attn_softmax.register_forward_hook(self.capture, with_kwargs=True)
                )

    def capture(self, layer, args, kwargs, result):
        if layer.eps != 1e-16 or not isinstance(layer.softcap, torch.nn.Identity):
            raise ValueError("expected unbounded scores and eps=1e-16")
        self.scores.append((args[0].detach(), kwargs["exp_rescale"].detach(), result.detach()))

    def close(self):
        for handle in self.handles:
            handle.remove()

    def evaluate(self, pos, ids=None, *, trace=False):
        ids = self.pairs.active(pos) if ids is None else ids
        edges, offsets = self.pairs.directed(ids)
        if np.bincount(edges[1]).max() > self.model.max_neighbors:
            raise ValueError("the released neighbor cap would change the graph")
        edge = torch.as_tensor(edges, device=self.device)
        x = torch.tensor(pos, device=self.device, dtype=torch.double, requires_grad=True)
        vector = x[edge[0]] - x[edge[1]] + torch.as_tensor(offsets, device=self.device)
        self.scores.clear()
        e = self.model(self.z, edge, vector)
        f = -torch.autograd.grad(e, x)[0]
        result = torch.cat([e.reshape(1), f.flatten()]).detach().cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("nonfinite prediction")
        extra = None
        if trace and self.scores:
            assert len(self.scores) == len(self.handles)
            logits = torch.stack([x[0] for x in self.scores], dim=1)
            weights = self.scores[0][1].flatten()
            normalized = torch.stack([x[2] for x in self.scores], dim=1) * weights[:, None, None]
            extra = (logits.cpu().numpy(), weights.cpu().numpy(), normalized.cpu().numpy())
        self.scores.clear()
        return result[0], result[1:].reshape(pos.shape), extra


def max_effect(pairs, ids, extra, pair):
    scores, windows, _ = extra
    targets = pairs.directed(ids)[0][1]
    rows = np.flatnonzero(np.tile(ids, 2) == pair)
    assert len(rows) == 2
    effects = []
    for k in rows:
        group = np.flatnonzero(targets == targets[k])
        effects.append(epsilon_effect(scores[group], windows[group], np.searchsorted(group, k)))
    return dict(
        gap=max(e["gap"] for e in effects),
        max_delta_weight=max(e["max_delta_weight"] for e in effects),
        winners=sum(e["winners"] for e in effects),
        heads=sum(e["heads"] for e in effects),
    )


def probe(system, frames, event):
    step, k = event["step"], event["pair"]
    d = frames[step] - frames[step - 1]
    origin = frames[step - 1] + event["alpha"] * d
    # Same coordinates, two topologies. Enforce reciprocal removal, leaving
    # unrelated contacts and surviving frames untouched.
    mask = system.pairs.active(origin)
    outside = mask[mask != k]
    inside = np.sort(np.append(outside, k))
    a, fa, extra = system.evaluate(origin, inside, trace=True)
    b, fb, other = system.evaluate(origin, outside, trace=True)
    row = dict(event, delta_E=float(abs(a - b)), max_dF=float(abs(fa - fb).max()))
    if extra is not None:
        row["attention"] = max_effect(system.pairs, inside, extra, k)
        common = np.tile(inside != k, 2)
        row["attention"]["measured_delta_weight"] = float(abs(extra[2][common] - other[2]).max())
    # Independent displacement probes also include the smooth work.
    row["probes"] = []
    for eps in (1e-2, 1e-3):
        x, y = origin - eps * d, origin + eps * d
        start, end = system.pairs.active(x), system.pairs.active(y)
        if not np.array_equal(np.setxor1d(start, end), [k]):
            row["probes"].append(dict(eps=eps, isolated=False))
            continue
        e0, f0, _ = system.evaluate(x, start)
        e1, f1, _ = system.evaluate(y, end)
        row["probes"].append(
            dict(
                eps=eps,
                isolated=True,
                work_residual=float(abs(e1 - e0 + eps * ((f0 + f1) * d).sum())),
                max_dF=float(abs(f1 - f0).max()),
            )
        )
    return row


def trajectory(system, dt, steps, unit, seed=2026):
    history = []

    def evaluate(pos):
        ids = system.pairs.active(pos)
        e, f, extra = system.evaluate(pos, ids, trace=True)
        history.append((ids, extra))
        # The shared integrator takes kcal/mol.
        return e * unit / EV, f * unit / EV, len(ids) * 2

    vel = velocities(system.mass, seed, 300.0)
    data, _ = integrate(evaluate, system.r, vel, system.mass, steps, dt)
    for key in ("K", "U"):
        data[key] *= EV / unit
    events = list(system.pairs.events(data["R"]))
    for event in events:
        step = event["step"]
        ids, extra = history[step - int(event["leaving"])]
        if extra is not None and event["pair"] in ids:
            event["near"] = max_effect(system.pairs, ids, extra, event["pair"])
    energy = data["K"] + data["U"]
    delta = (energy - energy[0]) / len(system.r)
    return data, dict(
        dt=dt,
        steps=steps,
        max_abs_drift=float(abs(delta).max()),
        end_drift=float(delta[-1]),
        mean_T=float(data["T"].mean()),
        events=events,
        edges=[int(data["edges"].min()), int(data["edges"].max())],
    )


CRYSTALS = {"Si": ("diamond", 5.43), "MgO": ("rocksalt", 4.21), "LiF": ("rocksalt", 4.027)}


def crystal_runs(model, name, out, steps=100, samples=8, systems=tuple(CRYSTALS)):
    out.mkdir(parents=True, exist_ok=True)
    for title in systems:
        structure, a = CRYSTALS[title]
        atoms = bulk(title, structure, a=a, cubic=True)
        atoms.rattle(stdev=0.025, seed=42)
        system = Crystal(model, atoms)
        try:
            stem = f"{name}-{title}"
            for dt in (1.0, 0.5):
                data, record = trajectory(system, dt, round(steps / dt), 1.0)
                label = f"{stem}-{dt:g}fs"
                np.savez_compressed(out / f"{label}.npz", **data, z=atoms.numbers, cell=atoms.cell.array)
                save(out / f"{label}.json", record)
                events = record["events"]
                print(label, len(events), record["max_abs_drift"], record["mean_T"], flush=True)
                if dt == 1.0 and events and samples:
                    indices = set(
                        np.linspace(0, len(events) - 1, min(samples, len(events)), dtype=int).tolist()
                    )
                    if any("near" in row for row in events):
                        indices.add(
                            max(
                                range(len(events)),
                                key=lambda i: events[i].get("near", {}).get("gap", -np.inf),
                            )
                        )
                    results = [probe(system, data["R"], events[i]) for i in sorted(indices)]
                    save(out / f"{stem}-contacts.json", results)
                    print(
                        stem,
                        "contacts",
                        max(x["delta_E"] for x in results),
                        max(x["max_dF"] for x in results),
                        flush=True,
                    )
        finally:
            system.close()


def replay_peaks(model, name, out, systems):
    """Recheck the largest near-frame score advantage at the crossing itself."""
    from ase import Atoms

    for title in systems:
        stem = f"{name}-{title}-0.5fs"
        record = json.loads((out / f"{stem}.json").read_text())
        events = [e for e in record["events"] if "near" in e]
        if not events:
            continue
        with np.load(out / f"{stem}.npz", allow_pickle=False) as data:
            frames = data["R"]
            atoms = Atoms(numbers=data["z"], positions=frames[0], cell=data["cell"], pbc=True)
        system = Crystal(model, atoms)
        try:
            event = max(events, key=lambda e: e["near"]["gap"])
            key = ("step", "pair", "i", "j", "leaving", "shift")
            if not any(
                all(e[k] == event[k] for k in key) and abs(e["alpha"] - event["alpha"]) < 1e-9
                for e in system.pairs.events(frames)
            ):
                raise ValueError("trajectory and contact list disagree")
            result = probe(system, frames, event)
            save(out / f"{stem}-peak.json", result)
            print(stem, result["attention"], result["delta_E"], result["max_dF"], flush=True)
        finally:
            system.close()


if __name__ == "__main__":
    from scripts.audits.contacts.uno_crystal_models import MPTrj, Flash, release

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("flash", "mptrj"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=100, help="duration in fs")
    parser.add_argument("--systems", nargs="+", choices=CRYSTALS, default=list(CRYSTALS))
    parser.add_argument(
        "--replay-peaks",
        action="store_true",
        help="probe the highest attention gap on each saved half-step trajectory",
    )
    args = parser.parse_args()
    cls = Flash if args.model == "flash" else MPTrj
    model = cls(release(args.checkpoint, args.model))
    model.double().to(args.device).eval().requires_grad_(False)
    if args.replay_peaks:
        replay_peaks(model, args.model, args.out, args.systems)
    else:
        crystal_runs(model, args.model, args.out, args.steps, systems=args.systems)
