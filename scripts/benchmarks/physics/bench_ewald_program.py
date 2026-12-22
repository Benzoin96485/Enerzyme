"""Compare full and conjugate Ewald programs including periodic strain.

Run on each target device separately, e.g.
    python -m scripts.benchmarks.physics.bench_ewald_program --device cpu --out cpu.json
    python -m scripts.benchmarks.physics.bench_ewald_program --device cuda --out cuda.json
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from enerzyme.data.neighbor_list import cutoff_neighbor_list
from enerzyme.models.layers.electrostatics import EwaldElectrostaticEnergyLayer as Ewald


RC, KC = 4.25, 6.15


def system(side, channels, device, dtype):
    rng = np.random.default_rng(254 + side)
    grid = np.indices((side,) * 3).reshape(3, -1).T
    cell = side * np.array([[2.05, 0.0, 0.0], [0.36, 2.32, 0.0], [0.1, -0.41, 2.18]])
    pos = ((grid + rng.uniform(0.25, 0.75, grid.shape)) / side) @ cell
    charges = rng.uniform(-1, 1, (len(grid), channels))
    charges[:, 0] -= charges[:, 0].mean()
    i, j, offset = cutoff_neighbor_list(pos, RC, cell=cell, pbc=True)
    shift = np.rint(offset @ np.linalg.inv(cell))
    np.testing.assert_allclose(shift @ cell, offset, atol=1e-10)
    leaves = tuple(torch.tensor(v, device=device, dtype=dtype, requires_grad=True) for v in (pos, cell, charges))
    return leaves, (
        torch.tensor(i, device=device),
        torch.tensor(j, device=device),
        torch.tensor(shift, dtype=dtype, device=device),
    )


def run(layer, inputs, top, order):
    x, cell, q = inputs
    i, j, shift = top
    distances = (x[j] - x[i] + shift @ cell).norm(dim=-1)
    y = layer.get_E_ele_a(x, q, i, j, distances, cell=cell)
    if not order:
        return (y,)
    # Cell rows and positions both deform on the right. This stress
    # differentiates the periodic offsets, phases, kernel and volume.
    dx, dc, dq = torch.autograd.grad(y.sum(), inputs, create_graph=order == 2)
    stress = (x.T @ dx + cell.T @ dc) / torch.linalg.det(cell).abs()
    if order == 1:
        return y, -dx, stress, dq
    loss = dx.square().sum() + stress.square().sum()
    return (y, -dx, stress, dq, *torch.autograd.grad(loss, inputs))


def measure(side, channels, dtype, device, cycles):
    inputs, top = system(side, channels, device, dtype)
    layers = [Ewald(RC, KC, use_fused_ewald=flag) for flag in (False, True)]
    modes = [layer._prepare_force_pairs(*inputs[:2], None, None)[0][1] for layer in layers]
    torch.testing.assert_close(modes[0], torch.cat([modes[1], -modes[1].flip(0)]))
    out = dict(
        atoms=side**3,
        channels=channels,
        dtype=str(dtype),
        directed_edges=len(top[0]),
        modes=[len(m) for m in modes],
        phase_bytes=[len(m) * side**3 * inputs[0].element_size() for m in modes],
    )
    fields = [
        "atomic_energy",
        "force",
        "stress",
        "dE_dq",
        "loss_position_grad",
        "loss_cell_grad",
        "loss_charge_grad",
    ]
    a, b = [run(layer, inputs, top, 2) for layer in layers]
    tol = 2e-10 if dtype == torch.float64 else 5e-5
    torch.testing.assert_close(a, b, atol=tol, rtol=tol)
    out["max_abs"] = {name: (u - v).abs().max().detach().item() for name, u, v in zip(fields, a, b)}
    del a, b
    for order, name in enumerate(["energy", "energy_force_stress", "mixed"]):

        def step(k):
            if order == 0:
                with torch.no_grad():
                    run(layers[k], inputs, top, order)
            else:
                run(layers[k], inputs, top, order)

        for k in [0, 1] * 2:
            step(k)
        times = [[], []]
        peaks = [0, 0]
        for k in [0, 1, 1, 0] * cycles:
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                initial = torch.cuda.memory_allocated()
            start = perf_counter()
            step(k)
            if device == "cuda":
                torch.cuda.synchronize()
            times[k].append((perf_counter() - start) * 1000)
            if device == "cuda":
                peaks[k] = max(peaks[k], torch.cuda.max_memory_allocated() - initial)
        ref, fast = map(median, times)
        out[name] = dict(reference_ms=round(ref, 5), candidate_ms=round(fast, 5), speedup=round(ref / fast, 4))
        if device == "cuda":
            out[name]["extra_peak_bytes"] = peaks
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--sides", type=int, nargs="+", default=[3, 6])
    parser.add_argument("--channels", type=int, default=2)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if min(args.cycles, *args.sides, args.channels) < 1:
        parser.error("sizes and cycles must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    report = dict(
        device=torch.cuda.get_device_name() if args.device == "cuda" else "CPU, 1 thread",
        torch=str(torch.__version__),
        cycles=args.cycles,
        cutoff_real=RC,
        k_cutoff=KC,
        protocol="Jittered triclinic grids with a neutral first channel. Full periodic Ewald layer including mode selection and image distances, excluding neighbor list construction. Two warmups then synchronized ABBA medians. Mixed differentiates sum of squared forces and stress. Phase bytes count one [atoms,modes] matrix. Array order is baseline then use_fused_ewald.",
        results=[],
    )
    for side in args.sides:
        for dtype in (torch.float32, torch.float64):
            result = measure(side, args.channels, dtype, args.device, args.cycles)
            report["results"].append(result)
            print(
                side, dtype, *[result[k]["speedup"] for k in ("energy", "energy_force_stress", "mixed")], flush=True
            )
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
