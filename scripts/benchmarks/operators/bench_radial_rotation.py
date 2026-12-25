"""Measure fused lookup, degree gating, rotation and SO(2) matrix packing."""

import argparse
import json

import torch

from enerzyme.models.mp.equivariant.so2.radial import gather_degree_rotate
from enerzyme.models.mp.equivariant.so2.utils import num_so2_components, so3_expand_index
from enerzyme.diagnostics import benchmark_pair as measure
from scripts.benchmarks.operators.bench_so2_program import case as order_case


def case(edges, lmax, mmax, channels, pair, cycles, device):
    nodes = max(edges // 48, 16)
    full, local = (lmax + 1) ** 2, num_so2_components(lmax, mmax)
    degree = so3_expand_index(lmax, lmax)[1].to(device)
    x = torch.randn(nodes, full, channels, device=device)
    gates = torch.randn(edges, lmax + 1, channels * (2 if pair else 1), device=device)
    wigner = torch.randn(edges, local, full, device=device) / full**0.5
    first = torch.randint(nodes, (edges,), device=device)
    second = torch.arange(edges, device=device) % nodes if pair else None
    fields = (x, gates, wigner)
    probe = [torch.randn_like(t) / 16 for t in fields]
    result = dict(edges=edges, lmax=lmax, mmax=mmax, channels=channels, pair=pair)
    for order, name in enumerate(("forward", "first", "mixed")):
        for field in fields:
            field.requires_grad_(order > 0)

        def step(fast):
            y = gather_degree_rotate(*fields, degree, first, second, optimize=fast)
            if fast and order and device == "cuda" and "GatherRotate" not in type(y.grad_fn).__name__:
                raise RuntimeError("Expected fused execution")
            if not order:
                return (y,)
            grad = torch.autograd.grad(y.square().sum() / 16, fields, create_graph=order == 2)
            if order == 1:
                return grad
            return torch.autograd.grad(grad, fields, probe)

        result[name] = measure(lambda: step(False), lambda: step(True), x, cycles, atol=1e-4, rtol=1e-4)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cycles", type=int, default=5)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    if args.cycles < 1:
        p.error("cycles must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(196)
    inputs = (
        (512, 2, 2, 64, True),
        (3072, 2, 2, 64, True),
        (24576, 2, 2, 64, True),
        (24576, 3, 1, 32, False),
        (24576, 2, 1, 32, False),
    )
    report = dict(
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        dtype="float32",
        cycles=args.cycles,
        seed=196,
        gather=[case(*dims, args.cycles, args.device) for dims in inputs],
        pack=[
            order_case(e, 2, 2, c, torch.float32, args.device, args.cycles, pack=True)
            for e in (512, 3072, 24576)
            for c in (32, 64, 128)
        ],
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
