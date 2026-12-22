"""Compare opt-in Cartesian Wigner matrices with the pole-safe JD implementation.

    python -m scripts.benchmarks.operators.bench_cartesian_wigner --device cpu --cycles 3
    python -m scripts.benchmarks.operators.bench_cartesian_wigner --device cuda --cycles 5

The isolated benchmark includes edge frame construction and fused order projection.
The full model uses default random EquiformerV3 weights and the unrotated doublet.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from enerzyme.models.mp.equivariant.rotation import SO3RotationFused, edge_rotation
from enerzyme.models.mp.equivariant.rotation.wigner_cartesian import CartesianWigner
from scripts.benchmarks.operators.bench_so2_program import measure


def rotation_case(edges, degree, dtype, device, cycles):
    limit = min(2, degree)
    ops = [SO3RotationFused(degree, limit, use_cartesian=enabled).to(device=device, dtype=dtype)
           for enabled in (False, True)]
    vectors = torch.nn.functional.normalize(torch.randn(edges, 3, dtype=dtype), dim=-1)
    vectors[:3] = torch.eye(3, dtype=dtype)
    vectors = vectors.to(device).requires_grad_()
    width = ops[0].wigner_index_to_m_array.shape[0]
    probe = torch.randn(edges, width, (degree + 1)**2, dtype=dtype).to(device).requires_grad_()
    result = dict(edges=edges, lmax=degree, mmax=limit)
    for mode in ("forward", "input_vjp", "mixed"):
        def step(op):
            with torch.set_grad_enabled(mode != "forward"):
                matrix, inverse = edge_rotation(vectors, degree, op, mmax=limit)
                if mode == "forward":
                    return matrix, inverse
                grad, = torch.autograd.grad(matrix, vectors, probe, create_graph=mode == "mixed")
                if mode == "input_vjp":
                    return (grad,)
                return torch.autograd.grad(grad.square().mean(), (vectors, probe))

        tol = 1e-4 if dtype == torch.float32 else 5e-11
        result[mode] = measure(lambda: step(ops[0]), lambda: step(ops[1]), vectors, cycles,
                               rtol=tol, atol=tol)
    return result


def models_and_batch(dtype, device):
    from enerzyme.models.presets import default_params
    from enerzyme.diagnostics.harness import build, make_batch

    data = json.loads((Path(__file__).resolve().parents[3] / "test/fixtures/pretrained_doublet.json").read_text())
    batch = make_batch([dict(Ra=np.asarray(data["positions"]), Za=np.asarray(data["numbers"]),
                             N=len(data["numbers"]), Q=-1., S=1.)], dtype=dtype)
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    torch.manual_seed(41)
    params, layers = default_params("equiformer_v3")
    params["cutoff_sr"] = 5.
    model = build("equiformer_v3", layers, params).to(device=device, dtype=dtype)
    candidate = copy.deepcopy(model)
    rotations = [m for m in candidate.modules() if type(m) is SO3RotationFused]
    assert rotations and all(m.cartesian is None for m in rotations)
    for rotation in rotations:
        rotation.cartesian = CartesianWigner(rotation.lmax).to(device=device, dtype=dtype)
    candidate.load_state_dict(model.state_dict(), strict=True)
    return (model, candidate), batch


def model_step(model, batch):
    outputs = model({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
    values = outputs["E"].detach(), outputs["Fa"].detach()
    if not model.training:
        return values
    loss = outputs["Fa"].square().mean()
    grads = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
    return (*values, *(grad for grad in grads if grad is not None))


def model_case(dtype, device, cycles):
    models, batch = models_and_batch(dtype, device)
    result = {}
    for training in (False, True):
        for model in models:
            model.train(training)
        a, b = [model_step(model, batch) for model in models]
        errors = [float((x - y).abs().max()) for x, y in zip(a, b)]
        tol = 1e-3 if dtype == torch.float32 else 1e-9
        stats = measure(lambda: model_step(models[0], batch), lambda: model_step(models[1], batch),
                        batch["Ra"], cycles, atol=tol, rtol=tol)
        stats.update(energy=float(a[0].sum()), force_norm=float(a[1].norm()),
                     max_energy_delta=errors[0], max_force_delta=errors[1])
        if training:
            stats.update(max_grad_delta=max(errors[2:]), gradients=len(errors) - 2)
        result["force_loss" if training else "energy_forces"] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    parser.add_argument("--cycles", type=int, default=3)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(275)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    dtype = getattr(torch, args.dtype)
    report = dict(device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
                  torch=str(torch.__version__), dtype=args.dtype, cycles=args.cycles,
                  rotations=[rotation_case(n, degree, dtype, args.device, args.cycles)
                             for n, degree in ((240, 2), (2048, 2), (2048, 3))],
                  equiformer_v3=model_case(dtype, args.device, args.cycles))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
