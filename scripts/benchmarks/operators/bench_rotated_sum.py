"""Benchmark the L=2 attention reduction in isolation on CUDA.

Run from the repository root with
python -m scripts.benchmarks.operators.bench_rotated_sum --output test/fixtures/validation/rotated_sum.json
"""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from enerzyme.models.mp.ops.attention import head_mul, weighted_sum
from enerzyme.models.mp.ops.scatter import scatter_sum
from enerzyme.models.mp.ops.rotated_sum import MIN_ROTATED_EDGES, rotated_sum


def _previous(w, x, a, i, n):
    if x.shape[1] == a.shape[1]:
        return weighted_sum(w, torch.bmm(a, x), i, n)
    return scatter_sum(torch.bmm(a, head_mul(w, x)), i, n)


def _case(nodes, k, repeats, steps):
    torch.manual_seed(104)
    edges = nodes * 48

    def rand(*shape):
        return (torch.randn(*shape, device="cuda") * 0.25).requires_grad_()

    inputs = (rand(edges, 4), rand(edges, k, 64), rand(edges, 9, k))
    i = torch.randint(nodes, (edges,), device="cuda")
    grad = rand(nodes, 9, 64)
    probes = tuple(torch.randn_like(x) * 0.25 for x in inputs)

    def run(op, order):
        output = op(*inputs, i, nodes)
        if order == 0:
            return (output,)
        d = torch.autograd.grad(output, inputs, grad, create_graph=order == 2)
        if order == 1:
            return d
        return torch.autograd.grad(d, (*inputs, grad), probes)

    check = rotated_sum(*inputs, i, nodes)
    if type(check.grad_fn).__name__ != "_RotatedSumBackward":
        raise RuntimeError(f"Expected fused dispatch for E={edges}, K={k}, minimum E={MIN_ROTATED_EDGES}")
    del check
    result = dict(nodes=nodes, edges=edges, components=k)
    for order, name in enumerate(("forward", "vjp", "mixed")):
        ops = [_previous, rotated_sum]
        ref, new = [run(op, order) for op in ops]
        errors = [float((x-y).detach().abs().max()) for x, y in zip(ref, new)]
        for x, y in zip(ref, new):
            torch.testing.assert_close(x, y, atol=1e-4, rtol=1e-4)
        del ref, new, x, y
        peak, samples = [], [[], []]
        for op in ops:
            for _ in range(4):
                run(op, order)
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            run(op, order)
            peak.append(round((torch.cuda.max_memory_allocated() - baseline) / 2**20, 2))
        for _ in range(repeats):
            for j in (0, 1, 1, 0):
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(steps):
                    run(ops[j], order)
                stop.record()
                stop.synchronize()
                samples[j].append(start.elapsed_time(stop) / steps)
        old, fused = map(median, samples)
        result[name] = dict(previous_ms=round(old, 4), fused_ms=round(fused, 4),
                            speedup=round(old / fused, 3), previous_MiB=peak[0],
                            fused_MiB=peak[1], max_abs_error=errors)
        print(nodes, k, name, result[name], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, nargs="+", default=[16, 128, 512, 2048])
    parser.add_argument("--components", type=int, nargs="+", default=[9, 7, 3])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import triton
    torch.backends.cuda.matmul.allow_tf32 = False
    data = dict(device=torch.cuda.get_device_name(), pytorch=str(torch.__version__),
                cuda=torch.version.cuda, triton=triton.__version__, seed=104, dtype="float32",
                heads=4, per_head_channels=16, global_components=9, average_degree=48,
                minimum_edges=MIN_ROTATED_EDGES,
                inputs="IID Gaussian (std=0.25), dense contiguous inverse, random uniform COO receivers",
                previous="K=9 bmm then weighted_sum(auto), K<9 head_mul then bmm then scatter_sum",
                candidate="rotated_sum(auto), including dispatch and validation, fused kernel verified",
                method="Median CUDA event time across ABBA groups, four warmup steps, peak extra allocated MiB",
                derivatives="Cumulative with forward. VJP for w,x,A. Mixed differentiates VJP for w,x,A and upstream.",
                repeats=args.repeats, steps=args.steps, atol=1e-4, rtol=1e-4)
    data["measurements"] = [_case(n, k, args.repeats, args.steps) for n in args.nodes for k in args.components]
    if args.output:
        args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
