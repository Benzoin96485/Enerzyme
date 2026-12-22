"""Compare order-linear execution, coefficient layout and Wigner rotations in eager PyTorch.

    python -m scripts.benchmarks.operators.bench_so2_program --device cuda
    python -m scripts.benchmarks.operators.bench_so2_program --device cpu --cycles 3

Inputs are synthetic local-frame tensors. Each operation is timed separately.
Timings exclude construction, scatter, readout and optimizer steps.
"""
import argparse
import json
from statistics import median
from time import perf_counter

import torch
from e3nn import o3

from enerzyme.models.mp.equivariant.rotation.wigner_jd import wigner_D, wigner_from_rotation_matrix
from enerzyme.models.mp.equivariant.so2.program import OrderLinear


def measure(reference, candidate, x, cycles, **tolerances):
    """Two warmups per implementation, followed by interleaved ABBA measurements."""
    functions = [reference, candidate]
    for _ in range(2):
        a, b = reference(), candidate()
        torch.testing.assert_close(a, b, **tolerances)
    delta = max(float((u - v).abs().max().detach()) for u, v in zip(a, b))
    del a, b
    samples = [[], []]
    peaks = [0, 0]
    for method in [0, 1, 1, 0] * cycles:
        if x.is_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
        start = perf_counter()
        functions[method]()
        if x.is_cuda:
            torch.cuda.synchronize()
        samples[method].append(1000 * (perf_counter() - start))
        if x.is_cuda:
            peaks[method] = max(peaks[method], torch.cuda.max_memory_allocated() - baseline)
    old, new = map(median, samples)
    result = dict(reference_ms=old, candidate_ms=new, speedup=old / new, max_abs_delta=delta)
    if x.is_cuda:
        result["incremental_peak_bytes"] = peaks
    return result


def _single_chart(frame, lmax):
    """Original Euler decomposition and full-width padded additions on regular frames."""
    alpha, beta = o3.xyz_to_angles(frame[:, :, 1])
    inverse = o3.angles_to_matrix(alpha, beta, torch.zeros_like(alpha)).transpose(-1, -2)
    residual = torch.bmm(inverse, frame)
    gamma = torch.atan2(residual[:, 0, 2], residual[:, 0, 0])
    size = (lmax + 1) ** 2
    w = frame.new_zeros(len(frame), size, size)
    for degree in range(lmax + 1):
        block = wigner_D(degree, alpha, beta, gamma)
        start, end = degree**2, size - (degree + 1)**2
        w = w + torch.nn.functional.pad(block, (start, end, start, end))
    return w


def rotation_case(edges, lmax, dtype, device, cycles):
    alpha, beta, gamma = torch.rand(3, edges, dtype=dtype)
    frame = o3.angles_to_matrix(6 * alpha, 0.4 + 2.3 * beta, 6 * gamma).to(device).requires_grad_()
    probe = torch.randn(edges, (lmax + 1)**2, (lmax + 1)**2, dtype=dtype).to(device)

    def step(operation):
        w = operation(frame, lmax)
        return (w.detach(), *torch.autograd.grad(w, frame, probe))

    tol = 5e-5 if dtype == torch.float32 else 1e-10
    stats = measure(lambda: step(_single_chart), lambda: step(wigner_from_rotation_matrix),
                    frame, cycles, rtol=tol, atol=tol)
    return dict(edges=edges, lmax=lmax, **stats)


def case(edges, lmax, mmax, channels, dtype, device, cycles, *, pack=False):
    ops = [
        OrderLinear(channels, channels, lmax, mmax, 16, optimize=enabled or pack, pack=enabled and pack)
        for enabled in (False, True)
    ]
    ops[1].load_state_dict(ops[0].state_dict())
    layout = ops[0].layout
    x = torch.randn(edges, layout.num_coefficients, channels, dtype=dtype).to(device)
    for op in ops:
        op.to(device=device, dtype=dtype)
    result = dict(edges=edges, lmax=lmax, mmax=mmax, channels=channels)
    for mode in ("forward", "input_vjp", "mixed"):
        mixed = mode == "mixed"
        x.requires_grad_(mode != "forward")
        for op in ops:
            op.requires_grad_(mixed)

        def step(op):
            y, extra = op(x)
            if mode == "forward":
                return y, extra
            loss = y.square().sum() + extra.square().sum()
            grad, = torch.autograd.grad(loss, x, create_graph=mixed)
            if mixed:
                return torch.autograd.grad(grad.square().mean(), tuple(op.parameters()))
            return (grad,)

        tol = dict(atol=1e-4, rtol=1e-4) if pack and dtype == torch.float32 else {}
        result[mode] = measure(lambda: step(ops[0]), lambda: step(ops[1]), x, cycles, **tol)

    if pack:
        return result

    # The original degree-to-order conversion is a dense one-hot matrix.
    # Report the layout probe separately from the already order-major map.
    matrix = torch.eye(layout.num_coefficients, dtype=dtype, device=device)[layout.order_index]
    probe = torch.randn_like(x)

    def permute(indexed):
        y = layout.to_order(x) if indexed else torch.einsum("nac,ba->nbc", x, matrix)
        return (y.detach(), *torch.autograd.grad(y, x, probe))

    result["layout_input_vjp"] = measure(lambda: permute(False), lambda: permute(True), x, cycles)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--cycles", type=int, default=5)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(275)
    cases = [(64, 2, 2, 16), (2048, 2, 2, 64), (1024, 6, 3, 32)]
    report = dict(
        torch=str(torch.__version__), device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        dtype=args.dtype, cycles=args.cycles, seed=275,
        results=[case(*shape, getattr(torch, args.dtype), args.device, args.cycles) for shape in cases],
        regular_wigner_input_vjp=[
            rotation_case(2048, degree, getattr(torch, args.dtype), args.device, args.cycles) for degree in (2, 4)
        ],
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
