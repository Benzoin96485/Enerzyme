"""Measure molecular rotations and compare upstream and Enerzyme MD outputs.

Run 'record' twice on the same ASE inputs, then 'compare' the two directories.
Inputs carry charge, spin multiplicity and starting velocities. The files record
energies and every Cartesian force on identical geometries, then on independent
Velocity Verlet trajectories with identical starting conditions.
"""

import math
from pathlib import Path
import json


def calculator(args):
    key = args.model
    if key.startswith("mace-polar-1-"):
        opts = dict(device=args.device, default_dtype=args.precision)
        if args.backend == "enerzyme":
            from enerzyme.tasks.pretrained import pretrained_calculator

            return pretrained_calculator(
                key, checkpoint=args.checkpoint, atoms_per_block=args.block,
                electrostatics_backend=args.electrostatics_backend, **opts
            )
        from mace.calculators import mace_polar

        return mace_polar(
            args.checkpoint,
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
    return backend(model=args.checkpoint, **opts)


def _check_options(args):
    if args.block < 1 or args.frame < 0 or not 0 < args.cutoff < math.inf:
        raise ValueError("Check the frame index, cutoff and block size.")
    if args.model.startswith("mace-") and args.precision == "mixed":
        raise ValueError("MACE needs float32 or float64.")
    if args.electrostatics_backend is not None and not (
            args.backend == "enerzyme" and args.model in ("mace-polar-1-m", "mace-polar-1-l")):
        raise ValueError("Only the Enerzyme MACE-POLAR M and L releases accept a field override.")


def _prepare_molecule(atoms):
    import numpy as np

    if not len(atoms) or atoms.pbc.any() or atoms.constraints:
        raise ValueError("Use one nonempty, nonperiodic molecule without constraints.")
    if not np.isfinite(atoms.positions).all() or (atoms.numbers <= 0).any():
        raise ValueError("Use positive atomic numbers and finite positions.")
    spin = atoms.info.get("multiplicity", atoms.info.get("spin", 1))
    charge = atoms.info.get("charge", 0)
    for value in (spin, charge):
        x = np.asarray(value)
        if x.shape or x.dtype.kind not in "fiu" or not np.isfinite(x):
            raise ValueError("Use a finite scalar charge and multiplicity.")
    if spin < 1 or not float(spin).is_integer() or not np.array_equal(atoms.info.get("spin", spin), spin):
        raise ValueError("Use matching spin and multiplicity metadata with a positive integer multiplicity.")
    atoms.info.update(charge=np.asarray(charge).item(), spin=int(spin), multiplicity=int(spin))


def record(args):
    import numpy as np
    from ase import units
    from ase.io import read
    from ase.md.verlet import VelocityVerlet

    _check_options(args)
    if args.steps < 0 or not 0 < args.dt < math.inf:
        raise ValueError("Check the step count and time step.")
    targets = [args.output / (path.stem + ".npz") for path in args.inputs]
    if len(set(targets)) != len(targets) or any(p.exists() for p in targets):
        raise ValueError("Use distinct input stems and new output files.")
    calc = None
    args.output.mkdir(parents=True, exist_ok=True)
    for path, target in zip(args.inputs, targets, strict=True):
        atoms = read(path, index=args.frame)
        _prepare_molecule(atoms)
        if args.steps and "momenta" not in atoms.arrays:
            raise ValueError(f"{path} needs identical initial momenta for an MD comparison")
        initial = dict(momenta=atoms.get_momenta().copy(), masses=atoms.get_masses(), numbers=atoms.numbers.copy(),
                       charge=atoms.info["charge"], multiplicity=atoms.info["multiplicity"], dt_fs=args.dt,
                       model=args.model, backend=args.backend, precision=args.precision,
                       field=args.electrostatics_backend or "default")
        if args.model.startswith("so3lr"):
            initial["lr_cutoff"] = args.cutoff
        _validate_initial({key: np.asarray(value) for key, value in initial.items()})
        if (
            calc is None
            or args.backend == "upstream"
            and args.model.startswith("so3lr")
        ):
            calc = calculator(args)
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
        data = dict(energy=np.asarray(e), forces=np.asarray(f), positions=np.asarray(x), **initial)
        _validate(data)
        with target.open("xb") as out:
            np.savez_compressed(out, **data)
        print(target, flush=True)


def _validate_initial(data):
    import numpy as np

    def require(key, shape, kind="fiu"):
        field = data.get(key)
        if (field is None or field.shape != shape or field.dtype.kind not in kind
                or (kind != "U" and not np.isfinite(field).all())):
            raise ValueError(f"Missing or invalid {key}. Record both cases with the current reader.")
        return field

    for key in ("model", "backend", "precision", "field"):
        if not require(key, (), "U").item():
            raise ValueError(f"Missing {key} in the recorded metadata.")
    if data["model"].item().startswith("so3lr") and require("lr_cutoff", ()) <= 0:
        raise ValueError("Expected a positive long-range cutoff.")
    z = data.get("numbers")
    n = z.size if z is not None else 0
    if not n or (require("numbers", (n,), "iu") <= 0).any() or (require("masses", (n,)) <= 0).any():
        raise ValueError("Expected positive atomic numbers and masses.")
    require("momenta", (n, 3))
    require("charge", ())
    spin = require("multiplicity", ())
    if spin < 1 or not float(spin.item()).is_integer() or require("dt_fs", ()) <= 0:
        raise ValueError("Expected an integer multiplicity and positive time step.")


def _validate(data):
    import numpy as np

    n, frames = data["numbers"].size, data.get("energy", np.empty(0)).size
    shapes = dict(energy=(frames,), forces=(frames, n, 3), positions=(frames, n, 3))
    if frames < 2 or any(k not in data or data[k].shape != shape or data[k].dtype.kind != "f"
                         or not np.isfinite(data[k]).all() for k, shape in shapes.items()):
        raise ValueError("Invalid record. Expected two fixed poses and finite energy, forces and coordinates.")
    for k in shapes:
        data[k] = data[k].astype(np.float64, copy=False)


def _load(path):
    import numpy as np

    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError(f"{path} is not a trajectory archive.")
    with archive:
        data = dict(archive)
    _validate_initial(data)
    _validate(data)
    return data


def compare(args):
    import numpy as np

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
    if not all(math.isfinite(val) and val >= 0 for val in limits.values()):
        raise ValueError("All comparison limits must be finite and nonnegative.")
    for p in refs:
        with np.errstate(over="raise", invalid="raise"):
            ref, trial = _load(p), _load(args.candidate / p.name)
            keys = ("numbers", "masses", "model", "charge", "multiplicity")
            if "lr_cutoff" in ref or "lr_cutoff" in trial:
                keys += ("lr_cutoff",)
            if len(ref["energy"]) > 2:
                keys += ("momenta", "dt_fs")
            for key in keys:
                if key not in ref or key not in trial or not np.array_equal(ref[key], trial[key]):
                    raise ValueError(f"{p.name} needs matching {key} in both records.")
            if not np.array_equal(ref["positions"][:2], trial["positions"][:2]):
                raise ValueError(f"{p.name} needs identical fixed poses.")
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
            def configuration(data):
                return {k: data[k].item() for k in ("backend", "precision", "field", "lr_cutoff") if k in data}

            records[p.stem] = dict(n=n, model=str(ref["model"]), md_steps=len(de) - 2, passed=passed,
                                   reference=configuration(ref), candidate=configuration(trial), **groups)
    report = dict(limits=limits, cases=records)
    content = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as out:
        print(content, file=out)
    passed = sum(c["passed"] for c in records.values())
    print(f"{passed}/{len(records)} cases within tolerance. See {args.output}")
    return int(passed != len(records))


def _real_array(data, shape, name):
    import numpy as np

    array = np.asarray(data)
    if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"Expected finite real {name} of shape {shape}.")
    with np.errstate(over="raise", invalid="raise"):
        return array.astype(float, copy=False)


def measure_ase_rotations(calculator, atoms, rotations=8, *, seed=419, reference=None):
    """Measure rotations of one isolated, unconstrained ASE molecule.

    Return a JSON-compatible record. Pose zero is the supplied geometry.
    For each rotation Q evaluate X @ Q and align the forces with Q.T.
    Report the largest absolute energy difference in eV and Frobenius
    force difference in eV/angstrom relative to pose zero. An optional
    record from a previous call adds same-pose changes for both outputs.
    These finite samples give no probability or all-rotation guarantee.

    The input Atoms is copied. The calculator retains its normal caches.
    Only positions rotate. Use position-dependent molecular calculators
    without external fields or fixed directional inputs. Charge defaults
    to zero and spin multiplicity to one. Preserve other calculator
    settings separately when comparing custom calculators.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation

    if type(rotations) is not int or rotations < 1 or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Use a positive rotation count and an unsigned 32-bit seed.")
    molecule = atoms.copy()
    _prepare_molecule(molecule)
    xyz = molecule.positions.copy()
    matrices = Rotation.random(rotations, random_state=seed).as_matrix()
    poses = np.concatenate((np.eye(3)[None], matrices))
    inputs = dict(numbers=molecule.numbers.tolist(), positions=xyz.tolist(),
                  charge=molecule.info["charge"], multiplicity=molecule.info["multiplicity"],
                  rotations=rotations, seed=seed, matrices=poses.tolist())
    if reference is not None:
        if not isinstance(reference, dict) or reference.get("format") != "enerzyme.ase_rotations.v1":
            raise ValueError("Expected a previous ASE rotation record.")
        for key, target in inputs.items():
            actual = _real_array(reference.get(key), np.shape(target), key)
            if not np.array_equal(actual, target):
                raise ValueError(f"Cannot compare rotations with different {key}.")
        ref_e = _real_array(reference.get("E_eV"), (len(poses),), "reference energies")
        ref_f = _real_array(reference.get("Fa_eV_per_A"), (len(poses), len(atoms), 3), "reference forces")

    molecule.calc = calculator
    energies = np.empty(len(poses))
    forces = np.empty((len(poses), len(atoms), 3))
    for i, q in enumerate(poses):
        with np.errstate(over="raise", invalid="raise"):
            molecule.positions = xyz @ q
        energies[i] = _real_array(molecule.get_potential_energy(), (), "energy").item()
        f = _real_array(molecule.get_forces(), xyz.shape, "forces")
        with np.errstate(over="raise", invalid="raise"):
            forces[i] = f @ q.T
    with np.errstate(over="raise", invalid="raise"):
        delta = np.linalg.norm(forces - forces[0], axis=(1, 2))
        result = dict(format="enerzyme.ase_rotations.v1", **inputs, E_eV=energies.tolist(),
                      Fa_eV_per_A=forces.tolist(), max_energy_eV=float(np.max(abs(energies - energies[0]))),
                      max_force_eV_per_A=float(delta.max()), force_norm=float(np.sqrt(np.sum(forces[0] ** 2))),
                      worst_rotation=int(delta.argmax()), scope="Observed poses relative to the input, Frobenius forces")
        if reference is not None:
            change = np.linalg.norm(forces - ref_f, axis=(1, 2))
            result["same_pose"] = dict(max_energy_eV=float(np.max(abs(energies - ref_e))),
                                       max_force_eV_per_A=float(change.max()), worst_rotation=int(change.argmax()))
    return result


def rotations(args):
    from ase.io import read
    from ase.io.formats import UnknownFileTypeError

    _check_options(args)
    if args.output.exists():
        raise ValueError("Choose a new output file.")
    try:
        atoms = read(args.input, index=args.frame)
    except (UnknownFileTypeError, StopIteration, IndexError) as error:
        raise ValueError("Cannot read the requested ASE frame.") from error
    ref = None
    if args.reference:
        ref = json.loads(args.reference.read_text())
        if not isinstance(ref, dict) or ref.get("model") != args.model:
            raise ValueError("Compare the same public model on both paths.")
        if args.model.startswith("so3lr") and ref.get("lr_cutoff") != args.cutoff:
            raise ValueError("Compare Tauri rotations at the same long-range cutoff (--cutoff).")
    result = measure_ase_rotations(calculator(args), atoms, args.rotations, seed=args.seed, reference=ref)
    result.update(model=args.model, backend=args.backend, precision=args.precision, device=args.device,
                  field=args.electrostatics_backend or "default", frame=args.frame,
                  checkpoint_sha256=args.checkpoint_sha256)
    if args.model.startswith("so3lr"):
        result["lr_cutoff"] = args.cutoff
        if args.backend != "enerzyme":
            import jax

            result["device"] = jax.default_backend()
    elif args.backend == "enerzyme":
        result["atoms_per_block"] = args.block
    if ref:
        settings = ("backend", "precision", "device", "field", "lr_cutoff", "atoms_per_block", "checkpoint_sha256")
        result["reference"] = {key: ref[key] for key in settings if key in ref}
    text = json.dumps(result, allow_nan=False)
    with args.output.open("x") as out:
        out.write(text+"\n")
    print(f"Observed {args.rotations} rotations relative to the input. Max energy change "
          f"{result['max_energy_eV']:.6g} eV, max force change {result['max_force_eV_per_A']:.6g} eV/Å.")
    if ref:
        change = result["same_pose"]
        print(f"Same poses vs reference. Max energy change {change['max_energy_eV']:.6g} eV, "
              f"max force change {change['max_force_eV_per_A']:.6g} eV/Å.")


def _model_options(p, releases, *, sample=False):
    p.add_argument(
        "--backend", choices=["upstream", "upstream-flash", "enerzyme"], required=not sample, default="enerzyme"
    )
    p.add_argument("--model", required=True, choices=releases)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--electrostatics-backend", choices=("analytic", "displaced"))
    p.add_argument("--device", default="cpu" if sample else "cuda")
    p.add_argument("--precision", required=not sample, choices=("float32", "float64", "mixed"), default="float64")
    p.add_argument("--cutoff", type=float, default=100.0,
                   help="Tauri long-range cutoff in angstrom. Use the same value on both paths (default 100).")
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--frame", type=int, default=0, help="zero-based input frame (default 0)")
    p.add_argument("--output", type=Path, required=True)


def add_actions(sub, releases):
    p = sub.add_parser("rotations", help="measure molecular rotation errors on one ASE frame")
    _model_options(p, releases, sample=True)
    p.set_defaults(func=rotations)
    p.add_argument("input", type=Path)
    p.add_argument("--rotations", type=int, default=8, help="poses in addition to the identity (default 8)")
    p.add_argument("--seed", type=int, default=419)
    p.add_argument("--reference", type=Path, help="also compare each pose with a saved rotation record")
    p = sub.add_parser("record", help="record two poses and an optional Velocity Verlet trajectory")
    _model_options(p, releases)
    p.set_defaults(func=record)
    p.add_argument("--dt", type=float, default=0.1, help="time step in fs")
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("inputs", nargs="+", type=Path)
    p = sub.add_parser("compare", help="check matched numerical records against four budgets")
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
