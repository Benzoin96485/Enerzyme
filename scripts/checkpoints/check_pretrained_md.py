"""Compare upstream and Enerzyme MD outputs in separate Python environments.

Run 'record' twice on the same ASE inputs, then 'compare' the two directories.
Inputs carry charge, spin multiplicity and starting velocities. The files record
energies and every Cartesian force on identical geometries, then on independent
Velocity Verlet trajectories with identical starting conditions.
"""

import argparse
from pathlib import Path
import json

import numpy as np


def calculator(args):
    key = args.model
    if key.startswith("mace-polar-1-"):
        opts = dict(device=args.device, default_dtype=args.precision)
        if args.backend == "enerzyme":
            from enerzyme.tasks.pretrained import pretrained_calculator

            return pretrained_calculator(
                key, checkpoint=args.checkpoint, atoms_per_block=args.block, **opts
            )
        from mace.calculators import mace_polar

        return mace_polar(
            args.checkpoint or key.removeprefix("mace-"),
            compute_stress=False,
            pbc_handling="realspace",
            **opts,
        )
    opts = dict(lr_cutoff=args.cutoff, precision=args.precision)
    if args.backend == "enerzyme":
        from enerzyme.tasks.pretrained import pretrained_calculator

        return pretrained_calculator(
            key, checkpoint=args.checkpoint, device=args.device, **opts
        )
    from so3lr import FlashCalculator, So3lrCalculator

    backend = FlashCalculator if args.backend == "upstream-flash" else So3lrCalculator
    return backend(model=args.checkpoint or key, **opts)


def record(args):
    from ase import units
    from ase.io import read
    from ase.md.verlet import VelocityVerlet

    calc = None
    args.output.mkdir(parents=True, exist_ok=True)
    for path in args.inputs:
        if (
            calc is None
            or args.backend == "upstream"
            and args.model.startswith("so3lr")
        ):
            calc = calculator(args)
        atoms = read(path)
        if "momenta" not in atoms.arrays:
            raise ValueError(
                f"{path} needs identical initial momenta for an MD comparison"
            )
        atoms.calc = calc
        e, f, x = [], [], []

        def snapshot():
            e.append(float(atoms.get_potential_energy()))
            f.append(atoms.get_forces().copy())
            x.append(atoms.positions.copy())

        start = atoms.positions.copy()
        snapshot()
        atoms.positions += np.random.default_rng(77).normal(0, 0.003, start.shape)
        snapshot()
        atoms.positions = start
        dyn = VelocityVerlet(atoms, args.dt * units.fs)
        for _ in range(args.steps):
            dyn.run(1)
            snapshot()
        target = args.output / (path.stem + ".npz")
        np.savez_compressed(
            target, energy=e, forces=f, positions=x, numbers=atoms.numbers
        )
        print(target, flush=True)


def compare(args):
    records = {}
    refs = sorted(args.reference.glob("*.npz"))
    if not refs or {p.name for p in refs} != {
        p.name for p in args.candidate.glob("*.npz")
    }:
        raise ValueError(
            "Both directories must contain the same nonempty set of input cases"
        )
    limits = dict(
        e_meV_atom=args.energy_mev,
        f_max=args.force_max,
        f_rms=args.force_rms,
        x_max=args.position_max,
    )
    for p in refs:
        with np.load(p) as ref, np.load(args.candidate / p.name) as trial:
            np.testing.assert_array_equal(ref["numbers"], trial["numbers"])
            np.testing.assert_array_equal(ref["positions"][:2], trial["positions"][:2])
            for key in ("energy", "forces", "positions"):
                if ref[key].shape != trial[key].shape:
                    raise ValueError(f"{p.name}: different {key} shapes")
            n = len(ref["numbers"])
            de = 1000 * (trial["energy"] - ref["energy"]) / n
            df = trial["forces"] - ref["forces"]
            dx = trial["positions"] - ref["positions"]

            def metrics(frames):
                return dict(
                    e_meV_atom=float(abs(de[frames]).max()),
                    f_max=float(abs(df[frames]).max()),
                    f_rms=float(np.mean(df[frames] ** 2) ** 0.5),
                    x_max=float(abs(dx[frames]).max()),
                )

            groups = {"fixed": metrics(slice(0, 2))}
            if len(de) > 2:
                groups["trajectory"] = metrics(slice(2, None))
            passed = all(
                value <= limits[k]
                for group in groups.values()
                for k, value in group.items()
            )
            records[p.stem] = dict(n=n, md_steps=len(de) - 2, passed=passed, **groups)
    report = dict(limits=limits, cases=records)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not all(c["passed"] for c in records.values()):
        raise SystemExit(f"Parity tolerance exceeded. See {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("record")
    p.set_defaults(func=record)
    p.add_argument(
        "--backend", choices=["upstream", "upstream-flash", "enerzyme"], required=True
    )
    p.add_argument("--model", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", required=True)
    p.add_argument("--cutoff", type=float, default=100.0)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--dt", type=float, default=0.1, help="time step in fs")
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("inputs", nargs="+", type=Path)
    p = sub.add_parser("compare")
    p.set_defaults(func=compare)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--energy-mev", type=float, required=True, help="maximum meV per atom"
    )
    p.add_argument(
        "--force-max", type=float, required=True, help="maximum Cartesian error in eV/A"
    )
    p.add_argument(
        "--force-rms", type=float, required=True, help="RMS Cartesian error in eV/A"
    )
    p.add_argument(
        "--position-max", type=float, required=True, help="maximum Cartesian error in A"
    )
    args = parser.parse_args()
    args.func(args)
