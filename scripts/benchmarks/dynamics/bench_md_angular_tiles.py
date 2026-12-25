"""Measure frozen QuinNet or Geodite energy and forces on HcgC with one CUDA GPU.

From the checkout, run for example

    PYTHONPATH=. python scripts/benchmarks/dynamics/bench_md_angular_tiles.py quinnet --atoms 5999 --dtype float64
    PYTHONPATH=. python scripts/benchmarks/dynamics/bench_md_angular_tiles.py geodite --atoms 545 --edge-limit 8192

The default replays seven moving frames. Use --steps 1 for a capacity check.
To compare an older implementation, set PYTHONPATH to its checkout and run
this script from the current checkout.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

# Match the reference runner. Loading NumPy first changes the last bits of
# the CPU QR used to initialize the orthogonal QuinNet readout on our host.
import torch
import numpy as np

from enerzyme.tasks.calculator import ASECalculator
from enerzyme.data.transform import Transform
from enerzyme.models.ff import build_model
from enerzyme.models.presets import default_params

if __package__:
    from .hcg_md_frames import molecule, trajectory
else:
    from hcg_md_frames import molecule, trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("quinnet", "geodite"))
    parser.add_argument("--atoms", type=int, choices=(545, 5999), default=5999)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--edge-limit", type=int, default=0)
    parser.add_argument("--steps", type=int, choices=range(1, 8), default=7)
    parser.add_argument("--save-forces", type=Path, help="Write first-frame forces for component-wise comparisons")
    parser.add_argument("--finite-difference", action="store_true", help="Check the largest first-frame force in FP64")
    args = parser.parse_args()
    if args.finite_difference and args.dtype != "float64":
        parser.error("--finite-difference requires --dtype float64")

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(524)
    np.random.seed(524)
    params, layers = default_params(args.model)
    model = build_model(args.model, layers, params, verbose=0).float().eval()
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode() + str(value.dtype).encode() + str(tuple(value.shape)).encode())
        digest.update(value.detach().contiguous().numpy().tobytes())
    atoms = molecule(args.atoms)
    numbers, frames = trajectory(args.atoms)
    np.testing.assert_array_equal(atoms.numbers, numbers)
    np.testing.assert_array_equal(atoms.positions.astype(np.float32), frames[0])
    frames = frames[:args.steps].astype(np.float64)
    dtype = getattr(torch, args.dtype)
    model.to(device="cuda", dtype=dtype)
    calc = ASECalculator(
        model=model, device=torch.device("cuda"), dtype=dtype, neighbor_list_type="full",
        neighbor_list_skin=0.6, transform=Transform({}), md_edge_limit=args.edge_limit,
    )
    calc.freeze_inference_weights()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    times, energies, maxima = [], [], []
    for i, positions in enumerate(frames):
        atoms.positions[:] = positions
        torch.manual_seed(817 + i)
        torch.cuda.synchronize()
        start = perf_counter()
        calc.calculate(atoms, properties=["energy", "forces"])
        torch.cuda.synchronize()
        times.append((perf_counter() - start) * 1000)
        energy = float(np.asarray(calc.results["energy"]).item())
        forces = np.asarray(calc.results["forces"])
        if not np.isfinite(energy) or forces.shape != positions.shape or not np.isfinite(forces).all():
            raise ValueError("Nonfinite energy or invalid forces")
        if i == 0:
            initial_forces = forces.copy()
            if args.save_forces:
                np.save(args.save_forces, forces)
        energies.append(energy)
        maxima.append(float(np.abs(forces).max()))
    result = dict(
        model=args.model, dtype=args.dtype, atoms=args.atoms, edge_limit=args.edge_limit,
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), weights_sha256=digest.hexdigest(),
        energy_eV=energies, max_abs_force_eV_A=maxima, ms=times,
        median_after_warmup_ms=median(times[2:]) if len(times) > 2 else None,
        peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
    )
    if args.finite_difference:
        row, axis = np.unravel_index(np.abs(initial_forces).argmax(), initial_forces.shape)
        step = 1e-5
        energy = []
        for sign in (-1, 1):
            atoms.positions[:] = frames[0]
            atoms.positions[row, axis] += sign * step
            torch.manual_seed(817)
            calc.calculate(atoms, properties=["energy", "forces"])
            energy.append(float(np.asarray(calc.results["energy"]).item()))
        analytic = float(initial_forces[row, axis])
        numeric = -(energy[1] - energy[0]) / (2 * step)
        result["central_difference_eV_A"] = dict(
            atom=int(row), axis=int(axis), step_A=step, analytic=analytic, numeric=numeric,
            abs_difference=abs(analytic - numeric),
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
