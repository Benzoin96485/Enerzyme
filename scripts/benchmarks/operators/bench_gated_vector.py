"""Compare CUDA transport and its pullback, or time full ASE energies and forces with --models."""
import argparse
import json
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.mp.ops import gated_vector


def measure(args, dtype, components, heads):
    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=dtype)

    n, edges, width = args.nodes, args.edges, args.width
    vector = rand(n, components, width).requires_grad_()
    direction = rand(edges, components).requires_grad_()
    if heads:
        _, gate, coeff = rand(edges, heads, 3 * width // heads).chunk(3, -1)
    else:
        gate, coeff = rand(edges, width * 2).chunk(2, -1)
    fields = (vector, direction, coeff.requires_grad_(), gate.requires_grad_())
    receiver = torch.randint(n, (edges,), device="cuda").sort().values
    sender = torch.randint(n, (edges,), device="cuda")
    upstream = rand(n, components, width)

    def step(check=False):
        result = gated_vector.gated_vector_sum(*fields, receiver, sender, n, training=False)
        if check and type(result.grad_fn).__name__ != "_GatedVectorSumBackward":
            raise RuntimeError("Fused transport did not run. Check Triton and the requested layout.")
        return (result.detach(), *torch.autograd.grad(result, fields, upstream))

    times, peaks = [[], []], [[], []]
    # Pair rounds in reverse order to limit the impact of clock drift.
    for enabled in (False, True, True, False):
        with md_inference_kernels(enabled):
            values = step(check=enabled)
            if not enabled:
                expected = values
            else:
                tol = 1e-4 if dtype == torch.float32 else 1e-10
                torch.testing.assert_close(values, expected, atol=tol, rtol=tol)
            del values
            for _ in range(3):
                step()
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(args.reps):
                start = perf_counter()
                step()
                torch.cuda.synchronize()
                times[enabled].append((perf_counter() - start) * 1000)
            peaks[enabled].append(torch.cuda.max_memory_allocated() - baseline)
    return dict(dtype=str(dtype), components=components, heads=heads,
                eager_ms=median(times[0]), fused_ms=median(times[1]),
                eager_peak_bytes=max(peaks[0]), fused_peak_bytes=max(peaks[1]))


def measure_model(name, dtype, n, rounds):
    from ase import Atoms
    from enerzyme.data.transform import Transform
    from enerzyme.models.ff import build_model
    from enerzyme.models.presets import default_params
    from enerzyme.tasks.calculator import ASECalculator
    from scripts.benchmarks.dynamics.hcg_md_frames import trajectory

    numbers, frames = trajectory(545)
    frames = frames[:, :n].astype(np.float64)
    atoms = Atoms(numbers=numbers[:n], positions=frames[0], pbc=False)
    atoms.info.update(charge=0, spin=1)
    np.random.seed(524)
    torch.manual_seed(524)
    settings, layers = default_params(name)
    model = build_model(name, layers, settings, verbose=0).float().eval().to(device="cuda", dtype=dtype)
    calc = ASECalculator(model=model, device=torch.device("cuda"), dtype=dtype, neighbor_list_type="full",
                         neighbor_list_skin=0.6, transform=Transform({}))
    calc.freeze_inference_weights()

    def evaluate(positions):
        atoms.positions[:] = positions
        calc.calculate(atoms, properties=["energy", "forces"])
        torch.cuda.synchronize()

    backend = gated_vector._cuda_backend()
    if backend is None:
        raise RuntimeError("Triton is required for the fused comparison")
    gate_shape = None

    def observe(*args):
        nonlocal gate_shape
        result = backend(*args)
        if result is not None and gate_shape is None:
            gate_shape = list(args[2].shape)
        return result

    times, peaks, outputs = [[], []], [[], []], [[], []]
    # Keep the other calculator kernels active in both cases.
    for enabled in (False, True, True, False) * rounds:
        with patch.object(gated_vector, "_cuda_backend", lambda: observe if enabled else None):
            for positions in frames[:2]:
                evaluate(positions)
            torch.cuda.reset_peak_memory_stats()
            energy, force = [], []
            for positions in frames:
                start = perf_counter()
                evaluate(positions)
                times[enabled].append((perf_counter() - start) * 1000)
                energy.append(float(np.asarray(calc.results["energy"]).item()))
                force.append(np.asarray(calc.results["forces"]).copy())
            if not np.isfinite(energy).all() or not np.isfinite(force).all():
                raise ValueError("Nonfinite energies or forces")
            peaks[enabled].append(torch.cuda.max_memory_allocated())
            outputs[enabled].append((np.array(energy), np.stack(force)))
    if gate_shape is None:
        raise RuntimeError("The input did not trigger fused transport")

    def differences(samples):
        return {key: float(max(np.max(np.abs(sample[i] - outputs[0][0][i])) for sample in samples))
                for i, key in enumerate(("energy_eV", "force_eV_per_A"))}

    cycle_ms = np.median(np.asarray(times).reshape(2, rounds, -1), axis=-1)
    return dict(model=name, dtype=str(dtype), atoms=n, gate_shape=gate_shape,
                eager_ms=median(times[0]), fused_ms=median(times[1]),
                cycle_speedups=(cycle_ms[0] / cycle_ms[1]).tolist(),
                eager_peak_bytes=max(peaks[0]), fused_peak_bytes=max(peaks[1]),
                max_abs_delta=differences(outputs[1]), max_abs_eager_repeat=differences(outputs[0][1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=1024)
    parser.add_argument("--edges", type=int, default=32768)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--models", nargs="+", choices=("et", "visnet", "freecg"),
                        help="Measure complete moving frames with these frozen default presets")
    parser.add_argument("--atoms", type=int, nargs="+", default=[256], help="Use a prefix of the 545-atom fixture")
    parser.add_argument("--rounds", type=int, default=1, help="Number of ABBA cycles per model")
    parser.add_argument("--dtype", nargs="+", choices=("float32", "float64"), default=["float32", "float64"])
    parser.add_argument("--probe-small-heads", action="store_true",
                        help="Test split FP32 gates below their normal threshold for crossover measurements")
    args = parser.parse_args()
    if args.width % 8:
        parser.error("width must be divisible by eight for the split-head case")
    if args.rounds < 1 or args.reps < 1 or not all(1 <= n <= 545 for n in args.atoms):
        parser.error("rounds and reps must be positive and atoms must be in 1..545")
    torch.manual_seed(616)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    print(json.dumps(dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), **vars(args))))
    minimum = gated_vector.MIN_EDGE_FEATURES if args.probe_small_heads else gated_vector.MIN_FP32_HEAD_FEATURES
    with patch.object(gated_vector, "MIN_FP32_HEAD_FEATURES", minimum):
        for precision in args.dtype:
            dtype = getattr(torch, precision)
            if args.models:
                for name in args.models:
                    for n in args.atoms:
                        print(json.dumps(measure_model(name, dtype, n, args.rounds)), flush=True)
            else:
                for components, heads in ((3, 0), (3, 8), (8, 0)):
                    print(json.dumps(measure(args, dtype, components, heads)), flush=True)
