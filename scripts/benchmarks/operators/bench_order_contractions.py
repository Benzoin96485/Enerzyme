"""Compare per-call real SO(2) contractions using one shared OrderLinear.

python -m scripts.benchmarks.operators.bench_order_contractions --cycles 3 --out cpu.json
python -m scripts.benchmarks.operators.bench_order_contractions --cycles 3 --pack --out packed.json
"""
import argparse
import json
from pathlib import Path

import torch

from enerzyme.diagnostics import benchmark_pair as measure
from enerzyme.models.mp.equivariant.so2.program import ORDER_CONTRACTIONS, OrderLinear, _can_contract


def compare(edges, lmax, mmax, cin, cout, dtype, cycles, pack):
    torch.manual_seed(634)
    layer = OrderLinear(cin, cout, lmax, mmax, pack=pack).to(dtype=dtype)
    x = torch.randn(edges, layer.layout.num_coefficients, cin, dtype=dtype, requires_grad=True)
    probe = torch.randn_like(x)
    row = dict(edges=edges, lmax=lmax, mmax=mmax, cin=cin, cout=cout)
    for mode in ("frozen_input_vjp", "mixed"):
        train = mode == "mixed"
        layer.train(train).requires_grad_(train)

        def run(contraction):
            y = layer(x, contraction)
            grad, = torch.autograd.grad(y.square().sum(), x, create_graph=train)
            result = (y.detach(), grad.detach())
            if not train:
                return result
            return (*result, *torch.autograd.grad(grad, tuple(layer.parameters()), probe))

        tol = 3e-4 if dtype == torch.float32 else 1e-10
        results = row[mode] = {}
        for candidate in ORDER_CONTRACTIONS[1:]:
            if not _can_contract(layer, x, candidate):
                assert pack and not train and candidate == "packed"
                results[candidate] = {"duplicate_of": "auto"}
                continue
            results[candidate] = measure(lambda: run("auto"), lambda: run(candidate), x, cycles,
                                         rtol=tol, atol=tol)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--pack", action="store_true", help="enable the baseline's packing policy")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cycles <= 0:
        parser.error("cycles must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    report = dict(torch=str(torch.__version__), cycles=args.cycles, threads=1, device="cpu", pack=args.pack)
    for dtype in (torch.float32, torch.float64):
        rows = report[str(dtype).split(".")[-1]] = []
        for case in [(64, 2, 1, 16, 32), (512, 3, 2, 32, 64), (1024, 3, 3, 96, 128)]:
            row = compare(*case, dtype, args.cycles, args.pack)
            rows.append(row)
            print(dtype, case, row, flush=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
