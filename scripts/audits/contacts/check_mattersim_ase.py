"""Compare publisher ASE energy, forces and stress on the same periodic snapshots.

Run --export with MatterSim installed. Run --reference with Enerzyme. Each
process builds its own neighbors. Results carry the release and input hashes
so the two installations do not need to share a Python environment.
"""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

from ase import Atoms
import numpy as np
import torch


_RELEASES = {
    "28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be": "mattersim_v1_1m",
    "e3df9fa708725e3d453140646c7d1838324b347a3d1214cf1440522146f872b5": "mattersim_v1_5m",
}


def _frames(paths):
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as d:
            if d["cell"].shape != (3, 3) or "pbc" in d and not d["pbc"].all():
                raise ValueError("Expected a fully periodic fixed cell.")
            for index, pos in enumerate(d["R"]):
                yield dict(source=path.name, sha256=digest, frame=index), Atoms(
                    numbers=d["z"], positions=pos, cell=d["cell"], pbc=True,
                )


def _publisher(path, device):
    from mattersim.forcefield import MatterSimCalculator

    calc = MatterSimCalculator(load_path=str(path), device=device, compute_stress=True)

    def step(atoms):
        atoms.calc = calc
        return dict(E=float(atoms.get_potential_energy()), Fa=atoms.get_forces().tolist(),
                    stress=atoms.get_stress(voigt=False).tolist())

    return step


def _port(name, path, device, bound):
    from enerzyme.data.neighbor_list import cutoff_neighbor_list
    from enerzyme.models.mp.calibration import _step_fields, _stress
    from enerzyme.models.mp.fusion import compile_layers
    from scripts.audits.contacts.audit_public_variants import build, load_matter

    model = build(name, bound=bound).float()
    load_matter(model, torch.load(path, map_location="cpu", weights_only=True))
    model = compile_layers(model.to(device).requires_grad_(False))

    def step(atoms):
        def real(x):
            return torch.tensor(x, dtype=torch.float32, device=device)

        i, j, offsets = cutoff_neighbor_list(atoms.positions, 5., atoms.cell.array, True)
        z = torch.tensor(atoms.numbers, dtype=torch.long, device=device)
        data = _step_fields(dict(Ra=real(atoms.positions), Za=z, N=[len(z)], batch_seg=torch.zeros_like(z),
                                 idx_i=torch.tensor(i, device=device), idx_j=torch.tensor(j, device=device),
                                 cell=real(atoms.cell.array), offsets=real(offsets)), True)
        out = model(data)
        stress = _stress(data, out, False)
        return dict(E=out["E"].item(), Fa=out["Fa"].tolist(), stress=stress.tolist())

    return step


def _errors(result, reference):
    errors = {}
    for name in ("E", "Fa", "stress"):
        a, b = np.asarray(result[name]), np.asarray(reference[name])
        if a.shape != b.shape:
            raise ValueError(f"Mismatched {name} shape.")
        errors[name] = float(np.max(np.abs(a - b)))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("trajectory", type=Path, nargs="+")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", type=Path, help="write upstream JSON Lines")
    mode.add_argument("--reference", type=Path, help="compare with upstream JSON Lines")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--native", action="store_true", help="use named blocks in the comparison")
    args = parser.parse_args()
    digest = hashlib.sha256(args.release.read_bytes()).hexdigest()
    if digest not in _RELEASES or args.export and args.native:
        parser.error("Use a released 1M or 5M file. --native requires --reference.")
    model = _RELEASES[digest]
    env = dict(device=args.device, torch=torch.__version__, ase=version("ase"))
    frames = _frames(args.trajectory)
    if args.export:
        step = _publisher(args.release, args.device)
        with args.export.open("x") as out:
            for key, atoms in frames:
                row = dict(**key, model=model, release=digest, **env, mattersim=version("mattersim"), **step(atoms))
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
        return
    step = _port(model, args.release, args.device, not args.native)
    with args.reference.open() as f:
        for (key, atoms), ref in zip(frames, map(json.loads, f), strict=True):
            if digest != ref["release"] or any(v != ref[k] for k, v in key.items()):
                raise ValueError("Different input, frame order or checkpoint.")
            row = dict(**key, model=model, release=digest, **env, backend="native" if args.native else "recipe",
                       upstream={k: ref[k] for k in (*env, "mattersim")}, max_abs=_errors(step(atoms), ref))
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
