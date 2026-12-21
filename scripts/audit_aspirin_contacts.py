"""Compare learned radial biases and a post-projection taper on MD17 aspirin.

Use a shared held-out path for all three interventions. Integrate only the two
models trained with the same architecture they use for dynamics. Units are
kcal/mol, angstrom and fs. All probes use FP64.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from ase import Atoms

from scripts.audit_real_contacts import Pairs, save
from scripts.audit_topology_limits import equflash_model
from scripts.contact_md import System, integrate, velocities, evaluate_batch
from enerzyme.models.mp.recipe.contacts import balance, probe_events


class Aspirin(System):
    def __init__(self, data, checkpoint, device, *, taper, optimize=True):
        frames = data["index"]
        np.testing.assert_array_equal(frames[:256], np.arange(256))
        np.testing.assert_array_equal(frames[256:1206], checkpoint["train"].numpy())
        np.testing.assert_array_equal(frames[1206:], checkpoint["valid"].numpy())
        if len(np.unique(frames)) != 1256 or min(frames[256:]) < 4096:
            raise ValueError("unexpected MD17 training split")
        train = data["E"][256:1206]
        self.mean, self.std = checkpoint["mean"], checkpoint["std"]
        np.testing.assert_allclose([self.mean, self.std], [train.mean(), train.std()], rtol=1e-12)
        self.model = equflash_model(post_gate=taper, optimize=optimize)
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.double().to(device).eval().requires_grad_(False)
        self.device = device
        self.r, self.e, self.f = (data[key][:256].astype(float) for key in ("R", "E", "F"))
        self.z = data["z"]
        atoms = Atoms(numbers=self.z, positions=self.r[0])
        self.n = len(atoms)
        self.mass = atoms.get_masses()[:, None]
        z = torch.tensor(atoms.numbers, device=device, dtype=torch.long)
        self.fixed = dict(Za=z, N=[self.n], batch_seg=torch.zeros_like(z))
        self.cutoff = self.model.recipe_spec["cutoff"]
        self.pairs = Pairs(atoms, self.cutoff)


def predict(system, frames, batch=8):
    result = [evaluate_batch(system, frames[i : i + batch]) for i in range(0, len(frames), batch)]
    e, f = (np.concatenate(x) for x in zip(*result))
    if not (np.isfinite(e).all() and np.isfinite(f).all()):
        raise FloatingPointError("nonfinite prediction")
    return e, f


def scan(system, frames, *, evaluator=predict):
    return probe_events(system.pairs, frames, lambda batch: evaluator(system, batch))


def run(data, out, device, duration):
    baseline = None
    for title, trained, taper in (("raw", False, False), ("switched", False, True), ("tapered", True, True)):
        name = "equflashv2_tapered" if trained else "equflashv2"
        ck = torch.load(out / f"{name}.pt", map_location="cpu", weights_only=True)
        if ck["architecture"] != name:
            raise ValueError("wrong architecture in checkpoint")
        system = Aspirin(data, ck, device, taper=taper)
        energy, force = predict(system, system.r)
        if baseline is None:
            baseline = energy, force
        record = dict(
            architecture=name,
            step=int(ck["step"]),
            post_gate=taper,
            energy_mae=float(abs(energy + system.mean - system.e.reshape(-1)).mean()),
            force_mae=float(abs(force - system.f).mean()),
            diff_energy_mae=float(abs(energy - baseline[0]).mean()),
            diff_force_mae=float(abs(force - baseline[1]).mean()),
            events=scan(system, system.r),
        )
        save(out / f"aspirin-{title}-replay.json", record)
        print(title, record["energy_mae"], record["force_mae"], len(record["events"]), flush=True)
        if title == "switched":
            continue
        propagate(system, title, out, duration, start=0, seed=2026)


def propagate(system, title, out, duration, *, start, seed):
    suffix = f"-r{start}" if start else ""
    for dt in (0.5, 0.25):
        v = velocities(system.mass, seed, 300.0)
        traj, details = integrate(
            lambda x: system.evaluate(x, torch.float64),
            system.r[start],
            v,
            system.mass,
            round(duration / dt),
            dt,
        )
        events = scan(system, traj["R"])
        summary = dict(
            start=start,
            seed=seed,
            dt=dt,
            steps=len(traj["R"]) - 1,
            events=events,
            balance=balance(traj, events),
            **details,
        )
        path = out / f"aspirin-{title}{suffix}-{dt:g}fs"
        np.savez_compressed(str(path) + ".npz", **traj, z=system.z, mean=system.mean)
        save(Path(str(path) + ".json"), summary)
        print(title, start, dt, len(events), details["max_abs_drift"], summary["balance"], flush=True)


def replica(data, out, device, duration, start):
    for title, taper in (("raw", False), ("tapered", True)):
        name = "equflashv2_tapered" if taper else "equflashv2"
        ck = torch.load(out / f"{name}.pt", map_location="cpu", weights_only=True)
        system = Aspirin(data, ck, device, taper=taper)
        propagate(system, title, out, duration, start=start, seed=2026 + start // 64)


def check_routes(data, out, device):
    """Replay identical frames with the explicit graph and static optimization."""
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.recipe import explain_continuity

    for title, taper in (("raw", False), ("tapered", True)):
        name = "equflashv2_tapered" if taper else "equflashv2"
        ck = torch.load(out / f"{name}.pt", map_location="cpu", weights_only=True)
        results = {}
        for opt in (False, True):
            s = Aspirin(data, ck, device, taper=taper, optimize=opt)
            compile_layers(s.model, enabled=opt)
            findings = explain_continuity(s.model)
            if not opt:
                reference = findings
            elif findings != reference:
                raise ValueError("continuity diagnosis changed with optimization")
            e, f = predict(s, s.r)
            events = scan(s, s.r)
            if any(not row["probes"][-1]["isolated"] for row in events):
                raise ValueError("non-isolated fine probe")
            probes = np.array([[row["probes"][-1][key] for key in ("jump", "max_dF")] for row in events])
            s.model.float()
            ef, ff = predict(s, s.r.astype(np.float32))
            if not opt:
                e0, f0, p0, ef0, ff0 = e, f, probes, ef, ff
            results["optimized" if opt else "explicit"] = dict(
                status=findings["status"],
                frames=len(e),
                events=len(events),
                max_jump=float(abs(probes[:, 0]).max()),
                max_dF=float(probes[:, 1].max()),
                fp64_max_E_change=float(abs(e - e0).max()),
                fp64_max_F_change=float(abs(f - f0).max()),
                max_probe_change=np.max(abs(probes - p0), axis=0).tolist(),
                fp32_max_E_change=float(abs(ef - ef0).max()),
                fp32_max_F_change=float(abs(ff - ff0).max()),
                fp32_vs_fp64_max_E=float(abs(e - ef).max()),
                fp32_vs_fp64_max_F=float(abs(f - ff).max()),
                layer_plan=s.model.layer_plan.describe() if opt else None,
            )
        results["diagnosis"] = reference
        save(out / f"aspirin-{title}-routes.json", results)
        print(title, results["optimized"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path, help="contains the two training checkpoints")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--duration", type=int, default=200, help="duration in fs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--replica", type=int, choices=(64, 128, 192), help="alternate initial frame for paired NVE"
    )
    mode.add_argument(
        "--check-routes",
        action="store_true",
        help="only compare explicit and optimized execution on held-out frames",
    )
    args = parser.parse_args()
    with np.load(args.data / "aspirin.npz", allow_pickle=False) as data:
        if args.replica:
            replica(data, args.out, args.device, args.duration, args.replica)
        elif args.check_routes:
            check_routes(data, args.out, args.device)
        else:
            run(data, args.out, args.device, args.duration)
