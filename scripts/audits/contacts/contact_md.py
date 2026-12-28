"""MD17 aspirin data and common NVE controls for the cutoff experiments."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ase import units

EV = units.kcal / units.mol
URL = "https://www.sgdml.org/secure_proxy.php?file=data/npz/md17_aspirin.npz"
SHA256 = "af4ce531bf8cf07610c0bd876cb5b321f3c301d2365720967d98d45e1db1f748"


def checked(path, url, digest):
    if not path.exists():
        with urllib.request.urlopen(url, timeout=180) as src, path.open("xb") as dest:
            shutil.copyfileobj(src, dest)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"unexpected checksum for {path}")
    return path


def split_indices(size):
    # Reserve an entire initial segment for MD replay. Select by validation only.
    return np.r_[
        np.arange(256), np.random.default_rng(2026).choice(np.arange(4096, size), 1000, replace=False)
    ]


def prepare(path):
    path.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as folder:
        source = checked(Path(folder) / "md17_aspirin.npz", URL, SHA256)
        with np.load(source, allow_pickle=False) as data:
            ids = split_indices(len(data["R"]))
            np.savez(
                path / "aspirin.npz",
                index=ids,
                z=data["z"],
                R=data["R"][ids],
                E=data["E"][ids].reshape(-1),
                F=data["F"][ids],
            )


class System:
    """Directed, uncapped, single-molecule evaluation in kcal/mol and angstrom."""

    def fields(self, r, dtype):
        # Up to 118 atoms. Deterministic directed list without a neighbor cap.
        delta = r[:, None, :] - r[None, :, :]
        neighbors = np.einsum("ijk,ijk->ij", delta, delta) < self.cutoff**2
        np.fill_diagonal(neighbors, False)
        i, j = torch.tensor(np.array(np.nonzero(neighbors)), device=self.device)
        x = torch.tensor(r, device=self.device, dtype=dtype, requires_grad=True)
        return dict(self.fixed, Ra=x, idx_i=i, idx_j=j)

    def evaluate(self, r, dtype, *, replay=None):
        inputs = self.fields(r, dtype)
        if replay is None:
            out = self.model(inputs)
            energy, force = out["E"], out["Fa"]
        else:
            energy, force = replay(inputs["Ra"], inputs["idx_i"], inputs["idx_j"])
        # One device -> host transfer per frame. No quantization of the large
        # molecular reference energy in the force calculation or drift metric.
        values = torch.cat((energy.reshape(1), force.reshape(-1))).detach().cpu().numpy()
        result = values.astype(float) * self.std
        if not np.isfinite(result).all():
            raise FloatingPointError("non-finite prediction")
        return result[0], result[1:].reshape(self.n, 3), inputs["idx_i"].numel()


def velocities(mass, seed, temperature):
    v = np.random.default_rng(seed).normal(size=(len(mass), 3)) / np.sqrt(mass)
    v -= (mass * v).sum(0) / mass.sum()
    return v * np.sqrt((v.size - 3) * units.kB * temperature / (mass * v**2).sum())


def integrate(evaluate, r, v, mass, steps, dt_fs):
    """Velocity Verlet in ASE internal units. Store positions and synchronized velocities."""
    dt = dt_fs * units.fs
    r, v = r.copy(), v.copy()
    frames = []
    force = None
    start = perf_counter()
    for step in range(steps + 1):
        if force is not None:
            v += 0.5 * dt * force * EV / mass
            r += dt * v
        potential, force, edges = evaluate(r)
        if step:
            v += 0.5 * dt * force * EV / mass
        twice_ke = np.sum(mass * v * v)
        temp = twice_ke / ((v.size - 3) * units.kB)
        frames.append((r.copy(), v.copy(), potential, 0.5 * twice_ke / EV, temp, edges))
    seconds = perf_counter() - start
    traj = dict(zip(("R", "v", "U", "K", "T", "edges"), map(np.asarray, zip(*frames))))
    total = traj["U"] + traj["K"]
    de = (total - total[0]) / len(r)
    summary = dict(
        ms_per_eval=1000 * seconds / (steps + 1),
        drift_end=de[-1],
        max_abs_drift=np.abs(de).max(),
        T_mean=traj["T"].mean(),
        T_range=[traj["T"].min(), traj["T"].max()],
        edge_counts=len(set(traj["edges"])),
        count_changes=int(np.count_nonzero(np.diff(traj["edges"]))),
    )
    return traj, summary


def evaluate_batch(system, r):
    m, n, _ = r.shape
    delta = r[:, :, None] - r[:, None, :]
    connected = np.einsum("bijk,bijk->bij", delta, delta) < system.cutoff**2
    connected[:, np.arange(n), np.arange(n)] = False
    b, i, j = np.nonzero(connected)
    left, right = torch.tensor(np.stack([b * n + i, b * n + j]), device=system.device)
    fields = {k: v.repeat(m) for k, v in system.fixed.items() if k in ("Za", "cluster_ids")}
    out = system.model(
        dict(
            fields,
            idx_i=left,
            idx_j=right,
            N=[n] * m,
            Ra=torch.tensor(r.reshape(-1, 3), device=system.device, requires_grad=True),
            batch_seg=torch.arange(m, device=system.device).repeat_interleave(n),
        )
    )
    energy = out["E"].detach().cpu().numpy().reshape(m) * system.std
    force = out["Fa"].detach().cpu().numpy().reshape(m, n, 3) * system.std
    return energy, force


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    prepare(parser.parse_args().path)
