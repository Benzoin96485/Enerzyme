"""Measure the two scalar branches between SO(2) projections.

    python -m scripts.benchmarks.operators.bench_head_score --dtype float32 --cycles 5
    python -m scripts.benchmarks.operators.bench_head_score --dtype float64 --cycles 5
    python -m scripts.benchmarks.operators.bench_head_score --dtype float64 --cycles 12 --models-only
    python -m scripts.benchmarks.operators.bench_head_score --device cpu --dtype float64 --cycles 3

Model comparisons leave the existing optimized edge and grid transforms
enabled on both sides. They switch the two scalar kernels and the layout
of sliced FP64 orders with frozen projection weights.
"""
import argparse
import json
from unittest.mock import patch

import torch

from enerzyme.models.mp.equivariant.s2 import product
from enerzyme.models.mp.equivariant.so2 import ops as order
from enerzyme.models.mp.nn.activation import SmoothLeakyReLU
from enerzyme.models.mp.ops import head_score
from scripts.benchmarks.operators.bench_cartesian_wigner import model_step
from scripts.benchmarks.operators.bench_so2_program import measure


def isolated(kind, n, dtype, cycles):
    def rand(*shape):
        return torch.randn(*shape, dtype=dtype).cuda()

    if kind == "score":
        x, w = rand(n, 4, 32), rand(4, 32) * 0.1
        act = SmoothLeakyReLU()

        def op(fuse):
            return head_score.activation_head_score(x, w, act, optimize=fuse)
    else:
        x, w = rand(n, 9, 64), rand(n, 1, 704)[:, :, 128:320]

        def op(fuse):
            return product.gate_merge(x, w, optimize=fuse)

    x.requires_grad_()
    kernel = type(op(True).grad_fn).__name__
    assert kernel == ("_GateMergeBackward" if kind == "merge" else "_HeadScoreBackward"), kernel
    result = dict(edges=n)
    for mode in ("forward", "input_vjp", "mixed"):
        mixed = mode == "mixed"
        w.requires_grad_(mixed or kind == "merge")

        def step(fuse):
            with torch.set_grad_enabled(mode != "forward"):
                y = op(fuse)
                if mode == "forward":
                    return (y,)
                args = (x, w) if kind == "merge" else (x,)
                grads = torch.autograd.grad(y.square().sum(), args, create_graph=mixed)
                if not mixed:
                    return grads
                return torch.autograd.grad(sum(g.square().mean() for g in grads), (x, w))

        tol = 2e-5 if dtype == torch.float32 else 1e-11
        result[mode] = measure(lambda: step(False), lambda: step(True), x, cycles, rtol=tol, atol=tol)
    return result


def order_case(width, cycles):
    """Frozen, strided FP64 sign pairs on CPU."""
    n = 4032
    layer = order.SO2MLinear(1, width // 2, width // 2, 2, 2).double().requires_grad_(False)
    coeff = torch.randn(n, 9, width // 2, dtype=torch.double)
    x = coeff[:, 3:7].reshape(n, 2, width).requires_grad_()
    probe = torch.randn_like(x)

    def step(pack):
        layer.pack = pack
        y = layer(x)
        return y.detach(), *torch.autograd.grad(y, x, probe)

    stats = measure(lambda: step(False), lambda: step(True), x, cycles)
    return dict(edges=n, width=width, **stats)


def model_case(architecture, dtype, cycles, *, layout=True, device="cuda"):
    from enerzyme.models.presets import default_params
    from enerzyme.diagnostics.harness import build

    torch.manual_seed(41)
    params, layers = default_params(architecture)
    params["use_fused_edges"] = True
    if architecture == "equiformer_v3":
        params["use_fused_grid"] = True
    model = build(architecture, layers, params).to(device=device, dtype=dtype)
    assert all(block.module.ga.fuse_edges for block in model.blocks)
    grid = torch.arange(4)
    coords = torch.cartesian_prod(grid, grid, grid) * 0.87
    coords += 0.12 * torch.rand_like(coords)
    if device == "cpu":
        coords = coords[:32]
    n = len(coords)
    i, j = torch.where(~torch.eye(n, dtype=torch.bool, device=device))
    batch = dict(Ra=coords.to(device=device, dtype=dtype), Za=torch.randint(1, 10, (n,)).to(device), N=[n],
                 batch_seg=torch.zeros(n, dtype=torch.long, device=device), idx_i=i, idx_j=j)

    score_backend = head_score._cuda_backend
    merge_backend = product._merge_backend
    order_input = order.frozen_order_input
    frozen_pair = order.can_pack_frozen_pair
    counts = dict(score=0, merge=0)

    def tracked(key, backend):
        def invoke(*args):
            out = backend()(*args)
            if out is not None:
                counts[key] += 1
            return out
        return lambda: invoke

    if device == "cuda":
        with (patch.object(head_score, "_cuda_backend", tracked("score", score_backend)),
              patch.object(product, "_merge_backend", tracked("merge", merge_backend))):
            model_step(model.eval(), batch)
        assert counts["score"] and (counts["merge"] or architecture == "equiformer_v2")

    def step(fuse):
        with (patch.object(head_score, "_cuda_backend", score_backend if fuse else lambda: None),
              patch.object(order, "frozen_order_input", order_input if fuse and layout else lambda _, x: x),
              patch.object(order, "can_pack_frozen_pair", frozen_pair if fuse and layout else lambda _, x: False),
              patch.object(product, "_merge_backend", merge_backend if fuse else lambda: None)):
            return model_step(model, batch)

    result = dict(atoms=n, edges=len(i), kernel_calls=counts)
    for train in ((False, True) if device == "cuda" else (False,)):
        model.train(train).requires_grad_(train)
        a, b = step(False), step(True)
        tol = 2e-4 if dtype == torch.float32 else 2e-9
        errors = [float((x - y).abs().max()) for x, y in zip(a, b, strict=True)]
        stats = dict(energy=float(a[0].sum()), force_norm=float(a[1].norm()),
                     max_energy_delta=errors[0], max_force_delta=errors[1])
        if train:
            stats.update(max_grad_delta=max(errors[2:]), gradients=len(errors) - 2)
        del a, b
        stats.update(measure(lambda: step(False), lambda: step(True), batch["Ra"], cycles,
                             rtol=tol, atol=tol))
        result["force_loss" if train else "energy_forces"] = stats
    return result


def run(dtype, cycles, *, models_only=False, layout=True, device="cuda"):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    report = dict(torch=str(torch.__version__), device=device, dtype=str(dtype), cycles=cycles)
    if device == "cpu":
        report["orders"] = [order_case(width, cycles) for width in (64, 128, 256)]
        for name in ("equiformer_v2", "equiformer_v3"):
            report[name] = model_case(name, dtype, cycles, device=device)
        return report
    report["device"] = torch.cuda.get_device_name()
    if not models_only:
        for name in ("score", "merge"):
            report[name] = [isolated(name, n, dtype, cycles) for n in (240, 4032, 65536)]
    names = ("equiformer_v3", "equiformer_v2") if models_only else ("equiformer_v2", "equiformer_v3")
    for name in names:
        report[name] = model_case(name, dtype, cycles, layout=layout)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--models-only", action="store_true", help="Repeat the model comparison in reverse order.")
    parser.add_argument("--skip-layout", action="store_true", help="Isolate the two scalar kernels.")
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    if args.device == "cpu" and (args.dtype != "float64" or args.models_only or args.skip_layout):
        parser.error("The CPU comparison uses --dtype float64 and measures only the frozen layout change.")
    report = run(getattr(torch, args.dtype), args.cycles, models_only=args.models_only, layout=not args.skip_layout,
                 device=args.device)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
