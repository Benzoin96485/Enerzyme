"""Measure the periodic PENNe mesh solver and force/stress training.

python -m scripts.bench_periodic_mesh --device cpu --out cpu.json
python -m scripts.bench_periodic_mesh --device cuda --out cuda.json
"""

import argparse
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from enerzyme.data.neighbor_list import cutoff_neighbor_list
from enerzyme.models.layers import drude
from enerzyme.diagnostics.harness import build


def structure(side, device, dtype):
    rng = np.random.default_rng(89 + side)
    cell = side * np.array([[3.05, 0.0, 0.0], [0.52, 2.96, 0.0], [-0.33, 0.21, 2.89]])
    grid = np.indices((side,) * 3).reshape(3, -1).T
    x = (grid + rng.uniform(0.25, 0.75, grid.shape)) / side @ cell
    q = rng.uniform(-0.4, 0.4, len(x))
    i, j, offset = cutoff_neighbor_list(x, 9.0, cell=cell, pbc=True)
    shift = np.rint(offset @ np.linalg.inv(cell))
    np.testing.assert_allclose(shift @ cell, offset, atol=1.0e-10)

    def f(x):
        return torch.tensor(x, device=device, dtype=dtype)

    def indices(x):
        return torch.tensor(x, device=device, dtype=torch.long)

    z = indices(rng.choice([1, 6, 7, 8], size=len(x)))
    batch = dict(
        Za=z,
        N=[len(x)],
        batch_seg=torch.zeros_like(z),
        idx_i=indices(i),
        idx_j=indices(j),
        Q_init_a=f(q - q.mean()),
        pbc=torch.ones(3, dtype=torch.bool, device=device),
    )
    return batch, f(x), f(cell), f(shift)


def compare(fn, cycles, cuda):
    elapsed = [[], []]
    peaks = [0, 0]

    def error(old, new):
        if old.keys() != new.keys():
            raise AssertionError("gradient participation changed")
        errs = {}
        for k in old:
            if not (torch.isfinite(old[k]).all() and torch.isfinite(new[k]).all()):
                raise FloatingPointError(k)
            diff = (new[k] - old[k]).abs().max().item()
            if k.startswith("grad."):
                for name, v in (("grad_abs", diff), ("grad_scaled", diff / (1 + old[k].abs().max().item()))):
                    errs[name] = max(errs.get(name, 0.0), v)
            else:
                errs[k] = diff
        errs["gradient_tensors"] = sum(k.startswith("grad.") for k in old)
        return errs

    errors = error(fn(False, True), fn(True, True))
    for k in [0, 1] * 2:
        fn(bool(k), False)
    for k in [0, 1, 1, 0] * cycles:
        if cuda:
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        fn(bool(k), False)
        if cuda:
            torch.cuda.synchronize()
        elapsed[k].append(1000 * (perf_counter() - start))
        if cuda:
            peaks[k] = max(peaks[k], torch.cuda.max_memory_allocated() - before)
    plain, analytic = map(median, elapsed)
    result = dict(
        reference_ms=round(plain, 4),
        analytic_ms=round(analytic, 4),
        speedup=round(plain / analytic, 3),
        errors=errors,
    )
    if cuda:
        result["incremental_peak_mib"] = [round(v / 2**20, 2) for v in peaks]
    return result


def measure(side, device, dtype, cycles):
    torch.manual_seed(47)
    random.seed(47)
    np.random.seed(47)
    model = build("penne").to(device=device, dtype=dtype)
    layer = next(m for m in model.post_sequence if isinstance(m, drude.DrudeEnergyLayer))
    batch, x, cell, shifts = structure(side, device, dtype)
    trainable = [(p, p.requires_grad) for p in model.parameters()]
    cuda = device == "cuda"
    model.eval().requires_grad_(False)

    def run(analytic, check):
        layer.analytic_mesh_field = analytic
        r = x.detach().requires_grad_()
        c = cell.detach().requires_grad_(model.training)
        out = model({**batch, "Ra": r, "cell": c, "offsets": shifts @ c})
        if model.training:
            (dc,) = torch.autograd.grad(out["E"].sum(), c, create_graph=True)
            stress = (c.T @ dc - r.T @ out["Fa"]) / c.det().abs()
            (out["Fa"].square().mean() + stress.square().sum()).backward()
        result = {}
        if check:
            result = {k: out[k].detach() for k in ("E", "Fa", "E_pol_a", "drude_offset")}
            if model.training:
                result["stress"] = stress.detach()
                result.update(
                    {"grad." + k: p.grad.detach() for k, p in model.named_parameters() if p.grad is not None}
                )
        model.zero_grad(set_to_none=True)
        return result

    # Capture the exact solver closures outside the timed loop. The single-field
    # measurement excludes the static grid construction paid in the model calls.
    fields = []
    counts = []
    original = drude._solve

    def capture(field, offset, *args):
        fields.append((field, offset))
        count = 0

        def counted(x):
            nonlocal count
            count += 1
            return field(x)

        displacement = original(counted, offset, *args)
        counts.append(count)
        return displacement

    with patch.object(drude, "_solve", capture):
        for enabled in (False, True):
            run(enabled, False)
    assert len(fields) == 2

    @torch.no_grad()
    def field_step(analytic, check):
        field, v = fields[int(analytic)]
        value = field(v)
        return {"field": value} if check else {}

    entry = dict(atoms=len(x), directed_edges=len(shifts), dtype=str(dtype), scf_iterations=counts)
    entry["field"] = compare(field_step, cycles, cuda)
    fields.clear()
    entry["energy_force"] = compare(run, cycles, cuda)
    model.train()
    for p, requires_grad in trainable:
        p.requires_grad_(requires_grad)
    entry["force_stress_training"] = compare(run, cycles, cuda)
    for label in ("field", "energy_force", "force_stress_training"):
        print(len(x), dtype, label, entry[label], flush=True)
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--sides", type=int, nargs="+", default=[3, 6])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.cycles, *args.sides) < 1:
        parser.error("sizes and cycles must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    data = dict(
        torch=str(torch.__version__),
        cycles=args.cycles,
        device=torch.cuda.get_device_name() if args.device == "cuda" else "CPU, one thread",
        protocol=(
            "Initialized PENNe with seed 47, four sites per atom, default SCF tolerance. "
            "Jittered triclinic periodic systems and fixed directed lists through 9 angstroms. "
            "Same model with analytic_mesh_field off then on. Two warmups and synchronized ABBA medians. "
            "Field excludes static preparation. Full model includes preparation. "
            "Frozen energy and forces or backward of mean(force²)+sum(stress²) without optimizer. "
            "Stress is the affine energy derivative per volume. Gradient scaled error uses "
            "1+max(abs(reference)) separately for each parameter. Pair arrays report reference then analytic."
        ),
        results=[],
    )
    for side in args.sides:
        for dtype in (torch.float32, torch.float64):
            data["results"].append(measure(side, args.device, dtype, args.cycles))
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
