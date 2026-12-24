"""Compare torch.scatter_add, Enerzyme dispatch and optional torch_scatter.

    python -m scripts.benchmarks.operators.bench_scatter_sum --device cpu --cycles 3
"""

import argparse
import json

import torch

from enerzyme.diagnostics import benchmark_pair
from enerzyme.models.mp.ops.scatter import scatter_sum


def run_case(edges, width, nodes, device, dtype, cycles):
    src = torch.randn(edges, width, device=device, dtype=dtype)
    index = torch.randint(nodes, (edges,), device=device)

    def reference():
        return src.new_zeros(nodes, width).scatter_add(0, index[:, None].expand_as(src), src)

    # CUDA atomic additions can change order across invocations.
    tol = {torch.bfloat16: 0.125, torch.float32: 2e-5, torch.float64: 2e-12}[dtype]
    options = dict(example=src, cycles=cycles, rtol=tol, atol=tol)
    row = dict(edges=edges, width=width, nodes=nodes, device=device, dtype=str(dtype),
               reference="torch.scatter_add", cycles=cycles, rtol=tol, atol=tol)
    row["enerzyme"] = benchmark_pair(reference, lambda: scatter_sum(src, index, nodes), **options)
    try:
        import torch_scatter
    except ImportError:
        row["torch_scatter"] = None
    else:
        def extension():
            return torch_scatter.scatter_sum(src, index, dim=0, dim_size=nodes)

        row["torch_scatter"] = benchmark_pair(reference, extension, **options)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float64"), default="float32")
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--case", nargs=3, type=int, action="append", metavar=("EDGES", "WIDTH", "NODES"))
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("The CUDA benchmark requires a CUDA device.")
    cases = args.case or [(50_000, 16, 10_000), (200_000, 16, 50_000), (200_000, 64, 50_000),
                          (1_000_000, 16, 200_000), (1_000_000, 64, 200_000)]
    if args.cycles < 1 or any(min(case) < 1 for case in cases):
        parser.error("Use positive dimensions and cycle counts.")
    torch.manual_seed(args.seed)
    for case in cases:
        row = run_case(*case, args.device, getattr(torch, args.dtype), args.cycles)
        print(json.dumps(dict(seed=args.seed, **row), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
