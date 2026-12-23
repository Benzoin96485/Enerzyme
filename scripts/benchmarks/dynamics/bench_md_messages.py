"""Compare ASE energy/force evaluations in two source trees on identical moving molecules."""
import argparse
import copy
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def build(name, width, depth):
    import numpy as np
    import torch
    from enerzyme.models.ff import build_model, get_ff_core

    _, settings, layers = get_ff_core(name)
    settings = dict(settings, dim_embedding=width, num_rbf=16, cutoff_sr=5.0)
    layers = copy.deepcopy(layers)
    if name in ("schnet", "physnet"):
        # E/F-only variants isolate the message stack from long-range and dispersion heads.
        layers = [layer for layer in layers if layer["name"] not in (
            "ChargeConservation", "AtomicCharge2Dipole", "ElectrostaticEnergy", "GrimmeD3Energy")]
    core = next(layer for layer in layers if layer["name"] == "Core")
    params = core.setdefault("params", {})
    if name in ("schnet", "painn"):
        params["num_interactions"] = depth
    elif name == "physnet":
        params["num_blocks"] = depth
    else:
        params["num_layers"] = depth
    if name == "schnet":
        params["hidden_channels"] = width
    np.random.seed(294)  # PhysNet's semi-orthogonal initialization uses NumPy.
    torch.manual_seed(294)
    model = build_model(name, layers, settings, verbose=0)
    # PhysNet starts with zero radial and output weights. Use active messages and nonzero forces.
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim == 2 and param.requires_grad and not torch.count_nonzero(param):
                param.normal_(std=0.02)
    return model


def evaluate(args):
    import enerzyme
    import numpy as np
    from ase import Atoms
    from ase.units import Hartree
    import torch
    from enerzyme.tasks.calculator import ASECalculator

    source = os.environ.get("ENERZYME_BENCH_SOURCE")
    if source and Path(enerzyme.__file__).resolve().parents[1] != Path(source):
        raise RuntimeError(f"Expected to load Enerzyme from {source}, found {enerzyme.__file__}")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    calc_options = dict(device=device, dtype=dtype, Hartree_in_E=Hartree,
                        neighbor_list_type="full", neighbor_list_skin=0.6)
    rng = np.random.default_rng(782)
    side = int(np.ceil(np.cbrt(args.atoms)))
    grid = np.indices((side, side, side)).reshape(3, -1).T[:args.atoms] * 1.7
    coords = grid + rng.normal(0, 0.05, grid.shape)
    frames = coords + rng.normal(0, 0.015, (args.frames, *coords.shape))
    atoms = Atoms(numbers=rng.choice([1, 6, 7, 8], args.atoms), positions=coords)
    atoms.info.update(charge=0, spin=1)
    results = {}
    atol, rtol = (1.5e-4, 1e-4) if dtype == torch.float32 else (1e-9, 1e-9)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def frame(calculator, coordinates):
        atoms.positions[:] = coordinates
        calculator.calculate(atoms, properties=["energy", "forces"])

    for name in args.models:
        model = build(name, args.width, args.depth)
        state_path = args.directory / (name + ".pt")
        if args.leg == 0:
            torch.save(model.state_dict(), state_path)
        model.load_state_dict(torch.load(state_path, map_location="cpu", weights_only=True), strict=True)
        model.to(device=device, dtype=dtype).eval()
        calc = ASECalculator(model=model, **calc_options)
        calc.freeze_inference_weights()

        for coords in frames[:4]:
            frame(calc, coords)
        sync()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        times, energies, forces = [], [], []
        for coords in frames:
            start = perf_counter()
            frame(calc, coords)
            sync()
            times.append(1000 * (perf_counter() - start))
            energies.append(np.asarray(calc.results["energy"]).copy())
            forces.append(np.asarray(calc.results["forces"]).copy())
        energies, forces = np.stack(energies), np.stack(forces)
        if not np.isfinite(energies).all() or not np.isfinite(forces).all() or np.max(np.abs(forces)) <= 1e-6:
            raise ValueError(f"Nonfinite or inactive {name} output")
        ref = args.directory / (name + ".npz")
        if args.leg == 0:
            np.savez(ref, E=energies, Fa=forces)
        with np.load(ref) as expected:
            np.testing.assert_allclose(energies, expected["E"], atol=atol, rtol=rtol)
            np.testing.assert_allclose(forces, expected["Fa"], atol=atol, rtol=rtol)
            result = dict(
                median_ms=median(times),
                max_abs_energy=float(np.max(np.abs(energies - expected["E"]))),
                max_abs_force=float(np.max(np.abs(forces - expected["Fa"]))),
            )
        if device.type == "cuda":
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        results[name] = result
        print(name, result, flush=True)
        del model, calc
    details = dict(torch=str(torch.__version__), device=torch.cuda.get_device_name(device)
                   if device.type == "cuda" else "cpu", models=results)
    (args.directory / f"leg{args.leg}.json").write_text(json.dumps(details))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-tree", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--models", nargs="+", choices=("painn", "schnet", "physnet", "visnet", "quinnet", "geodite"),
                        default=["painn", "schnet", "physnet", "visnet", "quinnet", "geodite"])
    parser.add_argument("--atoms", type=int, default=256)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--directory", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--leg", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.atoms, args.width, args.depth, args.frames) < 1:
        parser.error("atom, channel, layer and frame counts must be positive")
    if args.leg is not None:
        evaluate(args)
        return
    script = Path(__file__).resolve()
    candidate = script.parents[3]
    reference = args.reference_tree.resolve()
    if not (reference / "enerzyme/__init__.py").is_file():
        parser.error("--reference-tree must contain the reference enerzyme package")
    legs = []
    with TemporaryDirectory() as tmp:
        for leg, tree in enumerate((reference, candidate, candidate, reference)):
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tree), os.environ.get("PYTHONPATH", "")]),
                       ENERZYME_BENCH_SOURCE=str(tree))
            subprocess.run([sys.executable, str(script), *sys.argv[1:], "--directory", tmp, "--leg", str(leg)],
                           env=env, check=True)
            legs.append(json.loads((Path(tmp) / f"leg{leg}.json").read_text()))
    summary = {}
    for name in args.models:
        timings = [leg["models"][name]["median_ms"] for leg in legs]
        before = median((timings[0], timings[3]))
        after = median(timings[1:3])
        change = 100 * (after / before - 1)
        summary[name] = dict(reference_ms=before, candidate_ms=after, change_percent=change)
        print(f"{name:<8} {before:.3f} -> {after:.3f} ms/frame ({change:+.1f}%)")
    report = dict(device=legs[0]["device"], torch=legs[0]["torch"], dtype=args.dtype,
                  atoms=args.atoms, width=args.width, depth=args.depth, frames=args.frames,
                  order=["reference", "candidate", "candidate", "reference"],
                  summary=summary, legs=[leg["models"] for leg in legs])
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
