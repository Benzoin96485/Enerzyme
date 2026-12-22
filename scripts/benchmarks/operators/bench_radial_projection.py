"""Isolate radial projection grouping and learned Gaussian expansion in PhysNet.

    python -m scripts.benchmarks.operators.bench_radial_projection --device cpu
    python -m scripts.benchmarks.operators.bench_radial_projection --device cuda --cycles 5

PhysNet uses compile_layers for grouped projections. Check the selected
modules and runtime cache before measuring the full model.
"""

import argparse
import json
import random
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from enerzyme.models.layers.rbf import ExponentialGaussianRBFLayer
from enerzyme.models.mp.basis.radial import ExponentialGaussianBasis
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.physnet.interaction import InteractionLayer
from enerzyme.models.mp.nn.radial_projection import project_radial_group
from scripts.benchmarks.operators.bench_so2_program import measure
from enerzyme.diagnostics.harness import build, make_batch, random_molecules


def compare(reference, candidate, x, cycles, tolerance):
    return measure(reference, candidate, x, cycles, rtol=tolerance, atol=tolerance)


def gaussian_case(edges, dtype, device, cycles):
    op = ExponentialGaussianBasis(64, cutoff_sr=10., init_alpha=1.).to(device=device, dtype=dtype)
    x = torch.linspace(0., 10.1, edges, device=device, dtype=dtype, requires_grad=True)
    window = torch.rand_like(x, requires_grad=True)
    g = torch.randn(edges, 64, device=device, dtype=dtype, requires_grad=True) * .125
    args = (x, window, *op.parameters())
    direction = tuple(torch.randn_like(t) * .01 for t in args)

    def step(enable):
        op.use_fused_rbf = enable
        y = op(x, window)
        if mode == "forward":
            return (y,)
        first = torch.autograd.grad(y, args, g, create_graph=mode == "mixed")
        if mode == "input_and_shape_vjp":
            return first
        return torch.autograd.grad(first, (*args, g), direction)

    result = dict(edges=edges)
    for mode in ("forward", "input_and_shape_vjp", "mixed"):
        result[mode] = compare(lambda: step(False), lambda: step(True), x, cycles,
                               1e-4 if dtype == torch.float32 else 1e-10)
    if x.is_cuda:
        from enerzyme.models.mp.basis import _gaussian_cuda
        op.use_fused_rbf = True
        if type(op(x, window).grad_fn).__name__ != "_ExpansionBackward" or _gaussian_cuda._failed:
            raise RuntimeError("Gaussian CUDA expansion or its derivatives fell back to PyTorch")
    return result


def projection_case(edges, dtype, device, cycles):
    x = torch.randn(edges, 64, device=device, dtype=dtype, requires_grad=True)
    ws = tuple((torch.randn(128, 64, device=device, dtype=dtype) * .1).requires_grad_() for _ in range(5))
    source = torch.randn(edges, 128, device=device, dtype=dtype)
    if project_radial_group(x, ws) is None:
        raise RuntimeError("benchmark exceeds the projection budget")

    def step(kind):
        if kind == "separate":
            values = tuple(F.linear(x, w) for w in ws)
        elif kind == "group":
            values = project_radial_group(x, ws)
        else:
            values = torch.bmm(x.expand(len(ws), -1, -1), torch.stack(ws).transpose(1, 2)).unbind(0)
        if mode == "forward":
            return values
        loss = sum((v * source).square().mean() for v in values)
        first, = torch.autograd.grad(loss, x, create_graph=mode == "mixed")
        return torch.autograd.grad(first.square().sum(), (x, *ws)) if mode == "mixed" else (first,)

    result = dict(edges=edges)
    for mode in ("forward", "input_vjp", "mixed"):
        result[mode] = {kind: compare(lambda: step("separate"), lambda: step(kind), x, cycles,
                                      1e-5 if dtype == torch.float32 else 1e-11)
                        for kind in ("group", "batched")}
    return result


def check_group(model, batch):
    names = tuple(f"blocks.{i}.interaction.k2f" for i in range(len(model.blocks)))
    if model.layer_plan.projections != (names,):
        raise RuntimeError(f"unexpected PhysNet projection plan: {model.layer_plan.projections}")
    seen = set()
    original = InteractionLayer._interact

    def observe(layer, x, rbf, i, j, projected):
        if projected is None:
            raise RuntimeError("projection was planned but skipped")
        torch.testing.assert_close(projected, layer.k2f(rbf))
        seen.add(layer.k2f)
        return original(layer, x, rbf, i, j, projected)

    with patch.object(InteractionLayer, "_interact", observe):
        model({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
    if seen != {block.interaction.k2f for block in model.blocks}:
        raise RuntimeError("not all planned PhysNet projections ran")
    return len(names)


def physnet_model(atoms, device, dtype):
    torch.manual_seed(31)
    np.random.seed(31)
    random.seed(31)
    model = build("physnet").to(device=device, dtype=dtype)
    # Default k2f and output projections are zero-initialized. Exercise the learned path.
    with torch.no_grad():
        for block in model.blocks:
            block.interaction.k2f.weight.normal_(0, .008)
        for layer in model.head.readouts:
            layer.output.weight.normal_(0, .005)
    batch = make_batch(random_molecules(25, [atoms]), dtype)
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    return model, batch


def model_case(atoms, dtype, device, cycles, *, gaussian_only=False):
    original, batch = physnet_model(atoms, device, dtype)
    report = dict(atoms=atoms, edges=len(original.pre_sequence(batch)["rbf"]))
    tolerance = 2e-4 if dtype == torch.float32 else 1e-9

    def step(model, *, check=False):
        model.zero_grad(set_to_none=True)
        positions = batch["Ra"].detach().requires_grad_()
        out = model({**batch, "Ra": positions})
        result = out["E"].detach(), out["Fa"].detach()
        if training:
            loss = out["E"].square().mean() + out["Fa"].square().mean()
            if check:
                grads = torch.autograd.grad(loss, (positions, *model.parameters()), allow_unused=True)
                return result + (grads[0], torch.cat([g.flatten() for g in grads[1:] if g is not None]))
            loss.backward()
        return result

    modes = ("group", "gaussian", "both") if device == "cuda" else ("group",)
    for name in (("gaussian",) if gaussian_only else modes):
        candidate = build("physnet").to(device=device, dtype=dtype)
        candidate.load_state_dict(original.state_dict(), strict=True)
        if name in ("group", "both"):
            compile_layers(candidate)
            report["cached_projections"] = check_group(candidate, batch)
        if name in ("gaussian", "both"):
            basis = next(m for m in candidate.pre_sequence if isinstance(m, ExponentialGaussianRBFLayer))
            basis.use_fused_rbf = True
            if type(candidate.pre_sequence(batch)["rbf"].grad_fn).__name__ != "_ExpansionBackward":
                raise RuntimeError("model did not use fused Gaussian expansion")
        report[name] = {}
        for training in (False, True):
            original.train(training)
            candidate.train(training)
            a, b = step(original, check=True), step(candidate, check=True)
            torch.testing.assert_close(a, b, atol=tolerance, rtol=tolerance)
            stats = compare(lambda: step(original), lambda: step(candidate), batch["Ra"], cycles, tolerance)
            fields = ("energy", "force", "loss_wrt_positions", "loss_wrt_parameters")
            stats["max_absolute_error"] = {k: float((u - v).abs().max()) for k, u, v in zip(fields, a, b)}
            report[name]["force_training" if training else "energy_forces"] = stats
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--large-only", action="store_true",
                        help="measure the learned Gaussian expansion on a larger CUDA graph")
    args = parser.parse_args()
    if args.cycles <= 0:
        parser.error("cycles must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(237)
    dtype = getattr(torch, args.dtype)
    cuda = args.device == "cuda"
    cases = (dtype, args.device, args.cycles)
    result = dict(torch=str(torch.__version__), device=torch.cuda.get_device_name() if cuda else "cpu",
                  dtype=args.dtype, cycles=args.cycles)
    if args.large_only:
        if not cuda:
            parser.error("--large-only requires CUDA")
        result["physnet"] = model_case(384, *cases, gaussian_only=True)
    else:
        result["projection"] = projection_case(4096 if cuda else 1024, *cases)
        if cuda:
            result["gaussian"] = [gaussian_case(edges, *cases) for edges in (2048, 65536)]
        result["physnet"] = model_case(64 if cuda else 32, *cases)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
