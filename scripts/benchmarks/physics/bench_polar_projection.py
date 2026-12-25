"""Evaluate displaced-charge projection reuse and precision against full FP64.

Run with python -m scripts.benchmarks.physics.bench_polar_projection --out polar.json on a CUDA device.
"""

import argparse
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import torch

from enerzyme.models.mace.polar import PolarFieldLayer
from enerzyme.diagnostics.harness import build
from enerzyme.diagnostics.harness import hcg_batch


def case(frame, repeats):
    torch.manual_seed(241)
    native = build("mace_polar").float().cuda()
    full = copy.deepcopy(native).double()
    batch = hcg_batch(frame, "cuda")
    target = torch.randn_like(batch["Ra"]) / 8
    trainable = [p.requires_grad for p in native.parameters()]

    def step(model, training):
        dtype = next(model.parameters()).dtype
        model.zero_grad(set_to_none=True)
        inputs = {
            k: v.to(dtype).detach().requires_grad_(k == "Ra") if torch.is_tensor(v) and v.is_floating_point() else v
            for k, v in batch.items()
        }
        out = model(inputs)
        if training:
            (out["Fa"] - target).square().mean().backward()
        grads = {k: p.grad.detach() for k, p in model.named_parameters() if p.grad is not None}
        return out["E"].detach(), out["Fa"].detach(), grads

    report = {"frame": frame}
    for training, label in ((False, "energy_forces"), (True, "force_loss")):
        for model in (native, full):
            model.train(training)
            for p, enabled in zip(model.parameters(), trainable):
                p.requires_grad_(training and enabled)
        field = next(m for m in full.post_sequence if type(m) is PolarFieldLayer)
        with patch.object(field, "_share_projection", lambda *a: False):
            energy, force, grads = step(full, training)
        results = {}
        for name, model, mode in (
            ("fp32", native, "native"),
            ("fp32_mixed", native, "mixed"),
            ("fp32_field64", native, "float64"),
            ("fp64_reference", full, "native"),
            ("fp64_shared", full, "native"),
        ):
            field = next(m for m in model.post_sequence if type(m) is PolarFieldLayer)
            field.displaced_precision = mode
            times = []
            errors = []
            peak = 0
            control = (
                patch.object(field, "_share_projection", lambda *a: False)
                if name == "fp64_reference"
                else nullcontext()
            )
            with control:
                for _ in range(2):
                    step(model, training)
                for _ in range(repeats):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    base = torch.cuda.memory_allocated()
                    start = time.perf_counter()
                    e, f, g = step(model, training)
                    torch.cuda.synchronize()
                    times.append(1000 * (time.perf_counter() - start))
                    peak = max(peak, torch.cuda.max_memory_allocated() - base)
                    if g.keys() != grads.keys():
                        raise AssertionError("Parameter gradient participation changed")
                    error = [(e - energy).abs().max(), (f - force).abs().max()]
                    if g:
                        error.append(torch.stack([(x - grads[k]).abs().max() for k, x in g.items()]).max())
                    errors.append(torch.stack(error))
                    if name.startswith("fp64"):
                        torch.testing.assert_close((e, f, g), (energy, force, grads), atol=1.0e-9, rtol=1.0e-8)
                    del e, f, g
            err = torch.stack(errors).amax(0).tolist()
            row = dict(
                median_ms=statistics.median(times),
                incremental_peak_mib=peak / 2**20,
                max_abs_energy=err[0],
                max_abs_force=err[1],
            )
            if training:
                row.update(max_abs_gradient=err[2], gradients=len(grads))
            print(frame, label, name, row, flush=True)
            results[name] = row
        report[label] = results
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, nargs="+", choices=range(7), default=[0])
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    report = dict(
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
        seed=241,
        repeats=args.repeats,
        protocol="Initialized MACE Polar on HcgC 545, all directed candidate edges. Copy the FP32 model into FP64 for the unshared control. Same geometry and weights for all runs. Two warmups, synchronized medians and peak above the warmed allocation. Errors are maxima across repeats relative to one FP64 control, including scatter noise. Frozen E+F or backward of a mean square force loss. No optimizer.",
        variants={
            "fp32": "native",
            "fp32_mixed": "shared field and double precision final Coulomb",
            "fp32_field64": "shared double precision field and final Coulomb",
            "fp64_reference": "unshared FP64",
            "fp64_shared": "shared FP64",
        },
        results=[case(f, args.repeats) for f in args.frames],
    )
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
