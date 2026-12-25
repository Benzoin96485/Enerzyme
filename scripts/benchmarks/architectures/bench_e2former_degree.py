"""Compare degree contraction against the packed E2Former projections on one model.

    python -m scripts.benchmarks.architectures.bench_e2former_degree --device cuda
"""
import argparse
import json
import random
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

from enerzyme.models.e2former.so3_ops import SO3Linear2Scalar
from enerzyme.models.presets import default_params
from enerzyme.diagnostics.harness import build, measure_energy_forces
from scripts.benchmarks.compiler.profile_equivariant import CUTOFF, SEED, molecular_batch


def packed_projection(self, x):
    """Previous shared weight expansion, single einsum and per-degree splits."""
    shape = x.shape[:-2]
    x = x.reshape(shape.numel(), *x.shape[-2:])
    weight = torch.cat((self.weight, self.weight2), dim=1).index_select(0, self.expand_index)
    first, second = torch.einsum("bmi,moi->bmo", x, weight).chunk(2, dim=-1)
    widths = [2 * ell + 1 for ell in range(self.lmax + 1)]
    left, right = first.split(widths, dim=1), second.split(widths, dim=1)
    scalar = (left[0] + self.bias).to(first.dtype)
    chunks = [(scalar * right[0]).squeeze(1)]
    chunks.extend((a * b).sum(dim=1) for a, b in zip(left[1:], right[1:]))
    return self.final_linear(torch.cat(chunks, dim=-1)).reshape(shape + (self.out_features,))


def compare(model, batch, training, repeats):
    paths = {"packed": packed_projection, "degree": SO3Linear2Scalar.forward}
    samples, peaks = {k: [] for k in paths}, {}
    reference = None
    errors = [0., 0.]
    for name in ("packed", "degree", "degree", "packed") * 2:
        with patch.object(SO3Linear2Scalar, "forward", paths[name]):
            ms, peaks[name], outputs = measure_energy_forces(model, batch, training, repeats)
        samples[name].append(round(ms, 4))
        if reference is None:
            reference = outputs
        elif name == "degree":
            torch.testing.assert_close(outputs, reference, rtol=3e-4, atol=5e-5)
            errors = [max(prev, (a - b).abs().max().item()) for prev, a, b in zip(errors, outputs, reference)]
    before, after = (median(v) for v in samples.values())
    return dict(block_medians_ms=samples, packed_ms=before, degree_ms=after, speedup=before / after,
                peak_allocated_mib=peaks, max_abs_error=dict(energy=errors[0], force=errors[1]))


def double_errors(model, batch):
    """Exercise the default-width projection in a full FP64 force-loss backward."""
    model.double().train()
    batch = {k: x.double() if torch.is_tensor(x) and x.is_floating_point() else x for k, x in batch.items()}

    def derivatives(forward):
        positions = batch["Ra"].detach().requires_grad_()
        with patch.object(SO3Linear2Scalar, "forward", forward):
            out = model({**batch, "Ra": positions})
            grads = torch.autograd.grad(out["Fa"].square().mean(), (positions, *model.parameters()),
                                        allow_unused=True)
        return out["E"].detach(), out["Fa"].detach(), grads[0], tuple(grads[1:])

    before = derivatives(packed_projection)
    after = derivatives(SO3Linear2Scalar.forward)
    torch.testing.assert_close(after, before, rtol=1e-9, atol=1e-10)
    fields = ("energy", "force", "force_loss_wrt_positions")
    errors = {field: (a - b).abs().max().item() for field, a, b in zip(fields, after, before)}
    errors["force_loss_wrt_parameters"] = max((a - b).abs().max().item()
                                               for a, b in zip(after[3], before[3]) if a is not None)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--check-double", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    batch = molecular_batch(args.device)
    params, layers = default_params("e2former_v3")
    params["cutoff_sr"] = CUTOFF
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    model = build("e2former_v3", layers, params).float().to(args.device)
    if args.check_double:
        print(json.dumps(double_errors(model, batch), indent=2))
        return
    result = dict(model="e2former_v3", dtype="float32", repeats=args.repeats, seed=SEED,
                  device=torch.cuda.get_device_name() if args.device == "cuda" else "CPU")
    for mode, training in (("energy_forces", False), ("force_training", True)):
        result[mode] = compare(model, batch, training, args.repeats)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
