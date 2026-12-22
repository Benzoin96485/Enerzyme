"""DPA4 edge fusion relative to packed signed orders in both paths.

python -m scripts.benchmarks.operators.bench_focus_transport --device cpu --cycles 3 --out cpu.json
python -m scripts.benchmarks.operators.bench_focus_transport --device cuda --cycles 5 --out cuda.json

The reference keeps order packing enabled. In the ablations an explicit
forward override retains the original call for one side of the convolution.
"""
import argparse
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.benchmarks.operators.bench_cartesian_wigner import model_step
from scripts.benchmarks.operators.bench_focus_order import model_and_batch
from scripts.benchmarks.operators.bench_so2_program import measure


def compare(atoms, dtype, device, cycles, *, multi=False):
    core = dict(n_focus=4, focus_dim=16, n_atten_head=2) if multi else {}
    model, batch = model_and_batch("dpa4", atoms, dtype, device, **core)
    reference = deepcopy(model)
    for block in reference.blocks:
        block.module.so2_conv.fuse_edges = False
    candidates = {"joint": model}
    if atoms == 64 and not multi:
        for label, preserve in (("radial_only", "aggregate"), ("reduction_only", "radial_mixer")):
            candidate = deepcopy(model)
            for block in candidate.blocks:
                module = getattr(block.module.so2_conv, preserve)
                module.forward = module.forward
            candidates[label] = candidate

    result = dict(atoms=atoms, edges=len(batch["idx_i"]), **core)
    if multi and device == "cuda" and dtype == torch.float32:
        reduction = import_module("enerzyme.models.mp.ops.rotated_sum")
        backend = reduction._cuda_backend()
        recorded = []

        def record(*args):
            output = backend(*args)
            recorded.append(output is not None)
            return output

        if backend is not None:
            with patch.object(reduction, "_cuda_backend", return_value=record):
                model_step(model, batch)
        result["cuda_kernel_calls"] = sum(recorded)
    for train in (False, True):
        for op in (reference, *candidates.values()):
            op.train(train).requires_grad_(train)
        key = "force_loss" if train else "energy_forces"
        stats = result[key] = {}
        for label, candidate in candidates.items():
            # DPA4 degree norm computes its statistics in float32 in both modes.
            tol = 1e-4 if dtype == torch.float32 else 1e-5
            stats[label] = measure(lambda: model_step(reference, batch), lambda: model_step(candidate, batch),
                                   batch["Ra"], cycles, rtol=tol, atol=tol)
            if label == "joint":
                a, b = model_step(reference, batch), model_step(candidate, batch)
                assert a[1].abs().max() > 0
                errors = [float((x - y).abs().max()) for x, y in zip(a, b, strict=True)]
                stats[label].update(max_energy_error=errors[0], max_force_error=errors[1])
                if train:
                    stats[label].update(max_grad_error=max(errors[2:]), gradients=len(errors) - 2)
                del a, b
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("cycles must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    gpu = args.device == "cuda"
    report = dict(torch=str(torch.__version__), cycles=args.cycles,
                  device=torch.cuda.get_device_name() if gpu else "CPU")
    for dtype in (torch.float32, torch.float64):
        key = str(dtype).split(".")[-1]
        rows = report[key] = []
        for atoms, multi in [(16, False), (32, True), (64, False)]:
            row = compare(atoms, dtype, args.device, args.cycles, multi=multi)
            rows.append(row)
            print(key, row, flush=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
