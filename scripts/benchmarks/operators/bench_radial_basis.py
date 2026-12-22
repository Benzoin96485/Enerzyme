"""Time eager Gaussian basis evaluation, coordinate VJPs and mixed derivatives.

    python -m scripts.benchmarks.operators.bench_radial_basis --device cpu --cycles 3
    CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m scripts.benchmarks.operators.bench_radial_basis --device cuda --cycles 10
"""
import argparse
import json

import torch

from enerzyme.models.mp.basis.radial import ExpNormalBasis, GaussianBasis
from scripts.benchmarks.operators.bench_so2_program import measure


def radial_case(kind, edges, width, device, dtype, cycles):
    def build(enabled):
        if kind == "expnormal":
            op = ExpNormalBasis(width, 5., use_fused_rbf=enabled)
        else:
            op = GaussianBasis(width, 5., flavor="gemnet-oc" if kind == "gemnet" else "SchNet",
                               apply_cutoff_fn=kind == "precomputed", use_fused_rbf=enabled)
        return op.to(device=device, dtype=dtype)

    plain, candidate = build(False), build(True)
    candidate.load_state_dict(plain.state_dict(), strict=True)
    x = torch.linspace(0., 5.2, edges, dtype=dtype).to(device).requires_grad_()
    window = None
    if kind == "precomputed":
        window = torch.rand(edges, dtype=dtype).to(device).requires_grad_()
    g = torch.randn(edges, width, dtype=dtype).to(device).requires_grad_()
    result = dict(kind=kind, edges=edges, width=width)
    if x.is_cuda:
        from enerzyme.models.mp.basis import _gaussian_cuda
        result["fused"] = type(candidate(x, window).grad_fn).__name__ == "_ExpansionBackward"
    for mode in ("forward", "input_vjp", "mixed"):
        def step(op):
            with torch.set_grad_enabled(mode != "forward"):
                values = op(x, window)
                if mode == "forward":
                    return (values,)
                inputs = (x,) if window is None else (x, window)
                gradients = torch.autograd.grad(values, inputs, g, create_graph=mode == "mixed")
                if mode == "input_vjp":
                    return gradients
                return torch.autograd.grad(sum(v.square().mean() for v in gradients), (*inputs, g))
        tol = 2e-4 if dtype == torch.float32 else 1e-10
        result[mode] = measure(lambda: step(plain), lambda: step(candidate), x, cycles,
                               atol=tol, rtol=tol)
    if x.is_cuda and _gaussian_cuda._failed:
        raise RuntimeError("the CUDA toolchain did not build every requested derivative kernel")
    return result


def et_case(device, dtype, cycles):
    from enerzyme.models.presets import default_params
    from enerzyme.diagnostics.harness import build, make_batch

    torch.manual_seed(127)
    xyz = torch.cartesian_prod(*(torch.arange(4, dtype=dtype) for _ in range(3))) * .9
    z = torch.randint(1, 10, (len(xyz),))
    batch = make_batch([dict(Ra=xyz.numpy(), Za=z.numpy(), N=len(z), Q=0., S=1.)], dtype=dtype)
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    params, layers = default_params("et")
    models = [build("et", layers, {**params, "use_fused_rbf": enable}).to(device=device, dtype=dtype)
              for enable in (False, True)]
    models[1].load_state_dict(models[0].state_dict(), strict=True)
    report = dict(atoms=len(xyz))
    for training in (False, True):
        for model in models:
            model.train(training)

        def step(model):
            out = model({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
            values = out["E"].detach(), out["Fa"].detach()
            if not training:
                return values
            loss = out["Fa"].square().mean()
            grads = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
            return (*values, *(v for v in grads if v is not None))

        a, b = [step(model) for model in models]
        tol = 2e-4 if dtype == torch.float32 else 1e-9
        stats = measure(lambda: step(models[0]), lambda: step(models[1]), batch["Ra"], cycles,
                        rtol=tol, atol=tol)
        deltas = [float((u - v).abs().max()) for u, v in zip(a, b)]
        stats.update(energy=float(a[0].sum()), force_norm=float(a[1].norm()),
                     max_energy_delta=deltas[0], max_force_delta=deltas[1])
        if training:
            stats.update(gradients=len(deltas)-2, max_gradient_delta=max(deltas[2:]))
        report["force_loss" if training else "energy_forces"] = stats
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--cycles", default=3, type=int)
    parser.add_argument("--model", action="store_true", help="also measure the ET model")
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    torch.manual_seed(183)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dtype = getattr(torch, args.dtype)
    shapes = [("gaussian", 2048, 32), ("expnormal", 2048, 32),
              ("gaussian", 8192, 128), ("expnormal", 32768, 32),
              ("gemnet", 16384, 64), ("precomputed", 32768, 32)]
    if args.device == "cuda":
        shapes.extend([("gaussian", 131072, 128), ("expnormal", 131072, 64)])
    cases = [radial_case(*shape, args.device, dtype, args.cycles) for shape in shapes]
    result = dict(device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
                  dtype=args.dtype, torch=str(torch.__version__), cycles=args.cycles, radial=cases)
    if args.model:
        result["et"] = et_case(args.device, dtype, args.cycles)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
