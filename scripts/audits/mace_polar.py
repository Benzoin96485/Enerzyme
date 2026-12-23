"""Real-space rotation control. Run the publisher path from the checkout in the MACE environment."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from ase import Atoms
from scipy.spatial.transform import Rotation

from enerzyme.diagnostics.pretrained import RELEASE_DIGESTS, verify_release


def poses(count):
    yield np.eye(3)
    yield from Rotation.random(count, random_state=419).as_matrix()


def fixture():
    return Atoms("OHHOHH", positions=[
        [0.13, 0.11, 0.12], [0.98, 0.48, 0.09], [-0.34, 0.72, 0.69],
        [2.85, 0.12, -0.16], [3.18, -0.71, 0.20], [3.02, 0.81, 0.50],
    ], info={"charge": 0, "spin": 1, "multiplicity": 1})


def record(calculator, atoms, count):
    xyz = atoms.positions.copy()
    atoms.calc = calculator
    e, f = [], []
    for q in poses(count):
        atoms.positions = xyz @ q
        e.append(float(atoms.get_potential_energy()))
        f.append(atoms.get_forces() @ q.T)
    f = np.array(f)
    delta = np.linalg.norm(f-f[0], axis=(1, 2))
    return dict(E_eV=e, Fa_eV_per_A=f.tolist(), max_energy_eV=float(np.max(abs(np.array(e)-e[0]))),
                max_force_eV_per_A=float(delta.max()), force_norm=float(np.linalg.norm(f[0])),
                worst_rotation=int(delta.argmax()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("upstream", "enerzyme"))
    parser.add_argument("size", choices=("s", "m", "l"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--rotations", type=int, default=8)
    parser.add_argument("--electrostatics-backend", choices=("displaced", "analytic"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rotations < 1:
        parser.error("Provide a positive rotation count.")
    name = f"mace-polar-1-{args.size}"
    data = dict(name=name, backend=args.backend, rotations=args.rotations, seed=419, torch=version("torch"))
    if args.backend == "upstream":
        if args.electrostatics_backend:
            parser.error("Changing the field backend is only supported for Enerzyme M and L.")
        verify_release(args.checkpoint, RELEASE_DIGESTS[name])
        from mace.calculators import mace_polar

        calc = mace_polar(str(args.checkpoint), device="cpu", default_dtype="float64",
                          compute_stress=False, pbc_handling="realspace")
        data.update(mace=version("mace-torch"), graph_longrange=version("graph-longrange"))
    else:
        from enerzyme.tasks.pretrained import pretrained_calculator

        calc = pretrained_calculator(name, checkpoint=args.checkpoint, device="cpu", default_dtype="float64",
                                     electrostatics_backend=args.electrostatics_backend)
        data.update(field=args.electrostatics_backend or "displaced")
    data.update(record(calc, fixture(), args.rotations))
    args.output.write_text(json.dumps(data, allow_nan=False)+"\n")
    print({k: v for k, v in data.items() if k not in ("Fa_eV_per_A", "E_eV")})


if __name__ == "__main__":
    main()
