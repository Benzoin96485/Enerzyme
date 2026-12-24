"""Paired end-to-end timings for the E2Former SO3Linear2Scalar projections.

    python -m scripts.benchmarks.architectures.bench_e2former_projection --device cuda
    python -m scripts.benchmarks.architectures.bench_e2former_projection --check-double
"""
import argparse
from contextlib import nullcontext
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


def original_projection(self, inputs):
    """Reference before packing. The two degree weights are expanded independently."""
    shape = inputs.shape[:-2]
    x = inputs.reshape(shape.numel(), *inputs.shape[-2:])
    left = torch.einsum("bmi,moi->bmo", x, self.weight.index_select(0, self.expand_index))
    left = left.clone()
    left[:, :1, :] = left.narrow(1, 0, 1) + self.bias
    right = torch.einsum("bmi,moi->bmo", x, self.weight2.index_select(0, self.expand_index))
    chunks = []
    for ell in range(self.lmax + 1):
        start, stop = ell**2, (ell + 1)**2
        chunks.append((left[:, start:stop] * right[:, start:stop]).sum(1))
    return self.final_linear(torch.cat(chunks, -1)).reshape(shape + (self.out_features,))


def paired(model, batch, training, repeats):
    # Alternate order to balance run-to-run drift. Each block gets three warmups.
    samples = {"original": [], "packed": []}
    reference = None
    peak = {}
    for name in ("original", "packed", "packed", "original") * 2:
        context = (patch.object(SO3Linear2Scalar, "forward", original_projection)
                   if name == "original" else nullcontext())
        with context:
            ms, memory, outputs = measure_energy_forces(model, batch, training, repeats)
        samples[name].append(round(ms, 4))
        peak[name] = memory
        if reference is None:
            reference = outputs
        else:
            torch.testing.assert_close(outputs, reference, atol=5e-5, rtol=3e-4)
    before, after = (median(values) for values in samples.values())
    return dict(block_medians_ms=samples, original_ms=before, packed_ms=after,
                speedup=before / after, peak_allocated_mib=peak)


def double_errors(name):
    """Compare the force-loss derivatives on a reduced FP64 CPU model."""
    batch = {k: v.double() if torch.is_tensor(v) and v.is_floating_point() else v
             for k, v in molecular_batch("cpu").items()}
    params, layers = default_params(name)
    params.update(dim_embedding=12, num_rbf=12, channels=16, light_channels=8, radial_hidden=12,
                  num_attn_heads=4, light_attn_heads=2, attn_scalar_head=4, cutoff_sr=CUTOFF)
    torch.manual_seed(SEED)
    model = build(name, layers, params).double().train()

    def derivatives(forward):
        positions = batch["Ra"].detach().requires_grad_()
        with patch.object(SO3Linear2Scalar, "forward", forward):
            out = model({**batch, "Ra": positions})
            grads = torch.autograd.grad(out["Fa"].square().mean(), (positions, *model.parameters()),
                                        allow_unused=True)
        return out["E"], out["Fa"], grads[0], torch.cat([g.flatten() for g in grads[1:] if g is not None])

    before = derivatives(original_projection)
    after = derivatives(SO3Linear2Scalar.forward)
    fields = ("energy", "force", "force_loss_wrt_positions", "force_loss_wrt_parameters")
    return {field: (a - b).abs().max().item() for field, a, b in zip(fields, after, before)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--model", choices=["e2former_v3", "e2former_v3_flash"], default="e2former_v3")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--check-double", action="store_true", help="Compare both small FP64 variants on CPU")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    if args.check_double:
        print(json.dumps({name: double_errors(name) for name in ("e2former_v3", "e2former_v3_flash")}, indent=2))
        return
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    batch = molecular_batch(args.device)
    params, layers = default_params(args.model)
    params["cutoff_sr"] = CUTOFF
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    model = build(args.model, layers, params).float().to(args.device)
    result = dict(model=args.model, dtype="float32", repeats=args.repeats, seed=SEED,
                  device=torch.cuda.get_device_name() if args.device == "cuda" else "CPU")
    result["energy_forces"] = paired(model, batch, False, args.repeats)
    result["force_training"] = paired(model, batch, True, args.repeats)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
