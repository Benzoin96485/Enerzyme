"""Measure COO QK, normalization and V reduction including their derivatives.

Run with python -m scripts.benchmarks.operators.bench_attention_program on a CUDA GPU.
All variants use identical tensors and edge order for each comparison.
"""

import argparse
from functools import partial
import json
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from enerzyme.models.mp.ops import attention
from enerzyme.models.mp.ops.attention import (
    attention_weights, sparse_head_dot, sparse_weighted_sum, weighted_sum,
)


def measure(args, dtype, mode, mixed):
    torch.manual_seed(62)
    # E2Former-V3 standard, Flash light bank, and a spherical edge-value case.
    heads, q_dim, v_dim = {"standard": (128, 8, 2), "flash": (16, 4, 2), "edge": (8, 16, 16),
                           "recipe": (4, 16, 16)}[mode]
    nodes, sources, edges = args.nodes, args.nodes * 5 // 4, args.edges
    receiver = torch.randint(nodes, (edges,), device="cuda").sort().values
    sender = torch.randint(sources, (edges,), device="cuda")

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=dtype)

    query, key = rand(nodes, heads * q_dim), rand(sources, heads * q_dim)
    value_shape = (heads * v_dim,) if mode == "recipe" else (9, heads * v_dim)
    values = rand(edges if mode == "edge" else sources, *value_shape)
    gate, envelope = rand(edges, heads).sigmoid(), rand(edges, 1).sigmoid()
    inputs = tuple(x.requires_grad_() for x in (query, key, values, gate, envelope))
    upstream = rand(nodes, *value_shape)
    probes = tuple(rand(*x.shape) for x in inputs) if mixed else None

    kernels = []

    def step(optimize, check=False):
        raw = sparse_head_dot(query, key, receiver, sender, heads, optimize=optimize)
        logits = raw * (q_dim ** -.5)
        if mode == "flash":
            weights = attention_weights(logits, receiver, nodes, normalization="softplus",
                                        cutoff=envelope, eta=gate)
        elif mode == "recipe":
            weights = attention_weights(logits + gate, receiver, nodes, eps=1e-12, cutoff=envelope) * envelope
        else:
            options = dict(null_mass=1e-3) if mode == "standard" else dict(normalization="graph_softmax")
            weights = attention_weights(logits * gate, receiver, nodes, cutoff=envelope, **options)
        if mode == "edge":
            out = weighted_sum(weights, values, receiver, nodes, optimize=optimize)
        else:
            out = sparse_weighted_sum(weights, values, receiver, sender, nodes, optimize=optimize)
        if check and optimize:
            kernels[:] = [name for name, x in (("qk", raw), ("v", out))
                          if type(x.grad_fn).__name__ == "_SparseContractionBackward"]
        grad = torch.autograd.grad(out, inputs, upstream, create_graph=mixed)
        if mixed:
            second = torch.autograd.grad(grad, inputs, probes)
            return (out.detach(), *(x.detach() for x in grad), *second)
        return out.detach(), *grad

    times, peaks = [[], []], [[], []]
    max_error = 0.0
    tolerance = 2e-4 if dtype == torch.float32 else 1e-9
    for optimize in (False, True, True, False):
        output = step(optimize, check=True)
        if not optimize:
            reference = output
        else:
            torch.testing.assert_close(output, reference, atol=tolerance, rtol=tolerance)
            max_error = max(max_error, *(float((a - b).abs().max()) for a, b in zip(output, reference)))
        del output
        for _ in range(3):
            step(optimize)
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.reps):
            start = perf_counter()
            step(optimize)
            torch.cuda.synchronize()
            times[optimize].append((perf_counter() - start) * 1000)
        peaks[optimize].append(torch.cuda.max_memory_allocated() - baseline)
    return dict(mode=mode, dtype=str(dtype), mixed=mixed, heads=heads, q_dim=q_dim, v_dim=v_dim, kernels=kernels,
                eager_ms=median(times[0]), fused_ms=median(times[1]), speedup=median(times[0]) / median(times[1]),
                eager_peak_bytes=max(peaks[0]), fused_peak_bytes=max(peaks[1]), max_abs_error=max_error)


def measure_model(name, dtype, reps):
    """Compare E2Former-V3 backends without changing the preset's dispatch."""
    from enerzyme.models.e2former import v3
    from enerzyme.models.ff import build_model
    from scripts.benchmarks.architectures.bench_e2former_v3 import sample

    torch.manual_seed(17)
    model = build_model(name, verbose=0).to(device="cuda", dtype=dtype).eval().requires_grad_(False)
    data = sample(6, "cuda", 6.0 if name == "e2former_v3" else 5.0)
    data["Ra"] = data["Ra"].detach().to(dtype).requires_grad_()
    modes = ("native", "coo", "padded") if dtype == torch.float32 else ("native", "coo")
    runs = {mode: dict(ms=[], peaks=[], errors=[]) for mode in modes}
    reference = None

    def step():
        result = model(data)
        return result["E"].detach(), result["Fa"].detach()

    for mode in (*modes, *reversed(modes)):
        model.embed.use_triton = mode == "padded"

        def call(function, *args, **kwargs):
            kwargs["optimize"] = mode != "native"
            return function(*args, **kwargs)

        run = runs[mode]
        with (patch.object(v3, "sparse_head_dot", partial(call, attention.sparse_head_dot)),
              patch.object(v3, "sparse_weighted_sum", partial(call, attention.sparse_weighted_sum))):
            for _ in range(3):
                result = step()
            if reference is None:
                reference = result
            torch.testing.assert_close(result, reference, atol=1e-5, rtol=1e-5)
            run["errors"].append([(x - y).abs().max().item() for x, y in zip(reference, result)])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(reps):
                start = perf_counter()
                step()
                torch.cuda.synchronize()
                run["ms"].append((perf_counter() - start) * 1000)
            run["peaks"].append(torch.cuda.max_memory_allocated())
    for mode, run in runs.items():
        yield dict(model=name, atoms=len(data["Ra"]), edges=data["idx_i"].numel(), dtype=str(dtype),
                   mode=mode, median_ms=median(run["ms"]), peak_bytes=max(run["peaks"]),
                   max_abs_E=max(x[0] for x in run["errors"]), max_abs_F=max(x[1] for x in run["errors"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=512)
    parser.add_argument("--edges", type=int, default=16384)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--threshold-mib", type=int, default=attention.MIN_COO_BYTES >> 20)
    parser.add_argument("--mode", nargs="+", default=["standard", "flash", "edge", "recipe"],
                        choices=("standard", "flash", "edge", "recipe"))
    parser.add_argument("--dtype", nargs="+", default=["float32", "float64"], choices=("float32", "float64"))
    parser.add_argument("--models", action="store_true", help="Time entire frozen E2Former-V3 energy/force calls")
    args = parser.parse_args()
    if min(args.nodes, args.edges, args.reps) < 1:
        parser.error("nodes, edges and reps must be positive")
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), **vars(args))))
    with patch.object(attention, "MIN_COO_BYTES", args.threshold_mib << 20):
        for dtype in args.dtype:
            if args.models:
                for name in ("e2former_v3", "e2former_v3_flash"):
                    for row in measure_model(name, getattr(torch, dtype), args.reps):
                        print(json.dumps(row), flush=True)
                continue
            for mode in args.mode:
                for mixed in (False, True):
                    print(json.dumps(measure(args, getattr(torch, dtype), mode, mixed)), flush=True)
