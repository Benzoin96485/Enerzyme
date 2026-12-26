"""Replay the EquFlashV2 recipe on held-out MD17 aspirin frames and run NVE.

Units are kcal/mol, angstrom and fs. All contact probes use FP64.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from ase import Atoms

from scripts.audits.contacts.audit_real_contacts import Pairs, save
from scripts.audits.contacts.audit_topology_limits import equflash_model
from scripts.audits.contacts.contact_md import System, integrate, velocities, evaluate_batch
from enerzyme.models.mp.recipe.contacts import balance, probe_events


class Aspirin(System):
    def __init__(self, data, checkpoint, device, *, optimize=True):
        if checkpoint["architecture"] != "equflashv2":
            raise ValueError("wrong architecture in checkpoint")
        frames = data["index"]
        np.testing.assert_array_equal(frames[:256], np.arange(256))
        np.testing.assert_array_equal(frames[256:1206], checkpoint["train"].numpy())
        np.testing.assert_array_equal(frames[1206:], checkpoint["valid"].numpy())
        if len(np.unique(frames)) != 1256 or min(frames[256:]) < 4096:
            raise ValueError("unexpected MD17 training split")
        train = data["E"][256:1206]
        self.mean, self.std = checkpoint["mean"], checkpoint["std"]
        np.testing.assert_allclose([self.mean, self.std], [train.mean(), train.std()], rtol=1e-12)
        self.model = equflash_model(optimize=optimize)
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


def load_checkpoint(out):
    return torch.load(out / "equflashv2.pt", map_location="cpu", weights_only=True)


def run(data, out, device, duration):
    ck = load_checkpoint(out)
    system = Aspirin(data, ck, device)
    energy, force = predict(system, system.r)
    record = dict(
        architecture=ck["architecture"],
        step=int(ck["step"]),
        energy_mae=float(abs(energy + system.mean - system.e.reshape(-1)).mean()),
        force_mae=float(abs(force - system.f).mean()),
        events=scan(system, system.r),
    )
    save(out / "aspirin-equflashv2-replay.json", record)
    print("equflashv2", record["energy_mae"], record["force_mae"], len(record["events"]), flush=True)
    propagate(system, "equflashv2", out, duration, start=0, seed=2026)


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
    system = Aspirin(data, load_checkpoint(out), device)
    propagate(system, "equflashv2", out, duration, start=start, seed=2026 + start // 64)


def check_routes(data, out, device):
    """Replay identical frames with the explicit graph and static optimization."""
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.recipe import explain_continuity

    ck = load_checkpoint(out)
    results = {}
    for opt in (False, True):
        s = Aspirin(data, ck, device, optimize=opt)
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
    save(out / "aspirin-equflashv2-routes.json", results)
    print("equflashv2", results["optimized"], flush=True)


def time_replay(data, out, device, duration, destination):
    """Run both forces in the integrator. Include graph builds and host transfers."""
    from time import perf_counter

    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.precision_identity import numerical_target
    from enerzyme.models.mp.replay import RadiusGraphReplay

    if torch.device(device).type != "cuda" or duration < 1:
        raise ValueError("Use CUDA with a positive integration duration.")
    result = dict(target=numerical_target(torch.device(device)), duration_fs=duration, runs=[])
    for dtype in (torch.float64, torch.float32):
        system = Aspirin(data, load_checkpoint(out), device)
        compile_layers(system.model.to(dtype))
        field = system.fields(system.r[0], dtype)
        # Absolute bound for the directed, nonperiodic candidate list.
        capacity = system.n * (system.n - 1)
        for _ in range(4):
            system.evaluate(system.r[0], dtype)
        t = perf_counter()
        replay = RadiusGraphReplay(system.model, field, edge_capacity=capacity)
        system.evaluate(system.r[0], dtype, replay=replay)
        setup = 1e3 * (perf_counter() - t)
        for start in (0, 64, 128, 192):
            seed = 2026 + start // 64
            for dt in (0.5, 0.25):
                row = dict(dtype=str(dtype), start=start, seed=seed, dt=dt, capacity=capacity, setup_ms=setup)
                hits, misses = replay.hits, replay.misses
                trajectories = {}
                order = ("eager", "replay") if (seed + int(4 * dt)) % 2 else ("replay", "eager")
                for route in order:
                    kernel = replay if route == "replay" else None
                    v = velocities(system.mass, seed, 300.)
                    trajectories[route], row[route] = integrate(
                        lambda x: system.evaluate(x, dtype, replay=kernel), system.r[start], v, system.mass,
                        round(duration / dt), dt,
                    )
                a, b = trajectories["eager"], trajectories["replay"]
                row.update(hits=replay.hits - hits, misses=replay.misses - misses,
                           max_position_difference=float(abs(a["R"] - b["R"]).max()),
                           different_edge_counts=int(np.count_nonzero(a["edges"] != b["edges"])))
                result["runs"].append(row)
                print(dtype, start, dt, row["hits"], row["misses"], row["eager"]["ms_per_eval"],
                      row["replay"]["ms_per_eval"], row["max_position_difference"], flush=True)
    save(destination, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path, help="contains equflashv2.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--duration", type=int, default=200, help="duration in fs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--replica", type=int, choices=(64, 128, 192), help="alternate initial frame for NVE"
    )
    mode.add_argument(
        "--check-routes",
        action="store_true",
        help="only compare explicit and optimized execution on held-out frames",
    )
    mode.add_argument("--time-replay", type=Path, help="write paired, closed-loop CUDA NVE measurements")
    args = parser.parse_args()
    with np.load(args.data / "aspirin.npz", allow_pickle=False) as data:
        if args.replica:
            replica(data, args.out, args.device, args.duration, args.replica)
        elif args.time_replay:
            time_replay(data, args.out, args.device, args.duration, args.time_replay)
        elif args.check_routes:
            check_routes(data, args.out, args.device)
        else:
            run(data, args.out, args.device, args.duration)
