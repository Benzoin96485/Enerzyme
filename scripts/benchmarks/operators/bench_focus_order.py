"""Compare signed order layouts and the multi-focus SO(2) layer.

python -m scripts.benchmarks.operators.bench_focus_order --device cpu --cycles 3 --out cpu.json
python -m scripts.benchmarks.operators.bench_focus_order --device cuda --cycles 5 --out cuda.json
python -m scripts.benchmarks.operators.bench_focus_order --device cuda --check-roundoff --out roundoff.json
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from enerzyme.models.mp.equivariant.so2 import focus, ops
from enerzyme.models.mp.equivariant.so2.utils import complex_pair, packed_complex_pair
from enerzyme.models.presets import default_params
from scripts.benchmarks.operators.bench_cartesian_wigner import model_step
from scripts.benchmarks.operators.bench_so2_program import measure
from enerzyme.diagnostics.harness import build

ROUNDOFF_REPEATS = 8


def frozen_case(edges, width, dtype, device, cycles):
    """Compare a compacted [2E,I] pair with a [E,2I] view and a packed weight."""
    x = torch.randn(edges, 6, width, device=device, dtype=dtype)[:, 1:3].requires_grad_()
    w = torch.randn(2 * width, width, device=device, dtype=dtype) / width**0.5
    probe = torch.randn_like(x)

    def step(pack):
        y = packed_complex_pair(x, w) if pack else complex_pair(F.linear(x.contiguous(), w))
        return y.detach(), *torch.autograd.grad(y, x, probe)

    tol = 2.0e-5 if dtype == torch.float32 else 2.0e-11
    result = measure(lambda: step(False), lambda: step(True), x, cycles, rtol=tol, atol=tol)
    return dict(edges=edges, width=width, fits=focus.can_pack_order_view(x, width), **result)


def focus_case(edges, streams, degree, order, width, dtype, device, cycles):
    layers = [focus.FocusSO2Linear(degree, order, width, 2 * width, streams).to(device=device, dtype=dtype)]
    layers.append(deepcopy(layers[0]))
    layers[1].pack = True
    x = torch.randn(streams, edges, layers[0].reduced_dim, width, device=device, dtype=dtype)
    assert layers[1]._can_pack(x)
    case = dict(edges=edges, streams=streams, lmax=degree, mmax=order, width=width)
    for mode in ("forward", "frozen_input_vjp", "mixed"):
        mixed = mode == "mixed"
        x.requires_grad_(mode != "forward")
        for layer in layers:
            layer.requires_grad_(mixed)

        def step(layer):
            y = layer(x)
            if mode == "forward":
                return (y,)
            (dx,) = torch.autograd.grad(y.square().sum(), x, create_graph=mixed)
            if mixed:
                return torch.autograd.grad(dx.square().mean(), tuple(layer.parameters()))
            return (dx,)

        tol = 4.0e-5 if dtype == torch.float32 else 2.0e-11
        case[mode] = measure(lambda: step(layers[0]), lambda: step(layers[1]), x, cycles, rtol=tol, atol=tol)
    return case


def model_and_batch(name, atoms, dtype, device, **core):
    torch.manual_seed(41)
    params, layers = default_params(name)
    for layer in layers:
        if layer["name"] == "Core":
            layer["params"].update(core)
    params = dict(params, use_fused_edges=True)
    if name == "equiformer_v3":
        params["use_fused_grid"] = True
    model = build(name, layers, params).to(device=device, dtype=dtype)
    if name == "dpa4":
        with torch.no_grad():
            for block in model.blocks:
                block.module.so2_conv.post_mix.weight.normal_(std=0.04)
    grid = torch.arange(4)
    coords = torch.cartesian_prod(grid, grid, grid)[:atoms] * 0.87
    coords += 0.12 * torch.rand_like(coords)
    i, j = torch.where(~torch.eye(atoms, device=device, dtype=torch.bool))
    batch = dict(
        Ra=coords.to(device=device, dtype=dtype),
        Za=torch.randint(1, 10, (atoms,)).to(device),
        N=[atoms],
        batch_seg=torch.zeros(atoms, dtype=torch.long, device=device),
        idx_i=i,
        idx_j=j,
    )
    return model, batch


def stack_case(name, atoms, dtype, device, cycles, *, roundoff=False):
    model, batch = model_and_batch(name, atoms, dtype, device)
    is_focus = name == "dpa4"
    if is_focus:
        for block in model.blocks:
            block.module.so2_conv.fuse_edges = False  # Isolate signed order packing.
    model.eval().requires_grad_(False)
    fn = focus if is_focus else ops
    calls = []

    def record(x, w):
        calls.append((tuple(x.shape), tuple(w.shape)))
        return packed_complex_pair(x, w)

    with patch.object(fn, "packed_complex_pair", record):
        model_step(model, batch)
    assert calls
    result = dict(atoms=atoms, edges=len(batch["idx_i"]), packed_calls=len(calls))

    def step(use_fused):
        if is_focus:
            for block in model.blocks:
                for layer in block.module.so2_conv.so2_layers:
                    layer.pack = use_fused
            return model_step(model, batch)
        # Reference retains the previous FP64 contiguous sign pair and
        # all other activated grid, attention and rotation rewrites.
        with patch.object(
            ops, "can_pack_frozen_pair", ops.can_pack_frozen_pair if use_fused else lambda *_: False
        ):
            return model_step(model, batch)

    for training in (False, True) if is_focus else (False,):
        model.train(training).requires_grad_(training)
        label = "force_loss" if training else "energy_forces"
        if roundoff:
            # Compare the spread of repeated native evaluations with the
            # spread from changing the order implementation on one batch.
            rows = {"native": [], "packed": []}
            ref = step(False)
            for idx in range(ROUNDOFF_REPEATS):
                for packed in (False, True) if idx % 2 else (True, False):
                    errors = [float((x - y).abs().max()) for x, y in zip(ref, step(packed), strict=True)]
                    rows["packed" if packed else "native"].append(
                        errors[:2] + ([max(errors[2:])] if training else [])
                    )
            result[label] = {key: list(map(max, zip(*samples))) for key, samples in rows.items()}
            continue
        a, b = step(False), step(True)
        diffs = [float((x - y).abs().max()) for x, y in zip(a, b, strict=True)]
        assert a[1].abs().max() > 0
        tol = 3.0e-5 if dtype == torch.float32 else (1.0e-6 if is_focus else 1.0e-10)
        stats = measure(lambda: step(False), lambda: step(True), batch["Ra"], cycles, rtol=tol, atol=tol)
        stats.update(max_energy_error=diffs[0], max_force_error=diffs[1])
        if training:
            stats.update(max_grad_error=max(diffs[2:]), gradients=len(diffs) - 2)
        result[label] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--check-roundoff", action="store_true", help="check DPA4 against repeated native calls"
    )
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("cycles must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    gpu = args.device == "cuda"
    report = dict(torch=str(torch.__version__), device=torch.cuda.get_device_name() if gpu else "CPU")
    if args.check_roundoff:
        report["repeats"] = ROUNDOFF_REPEATS
    else:
        report["cycles"] = args.cycles
    for dtype in (torch.float64, torch.float32):
        torch.manual_seed(18)
        params = (dtype, args.device, args.cycles)
        key = str(dtype).split(".")[-1]
        if args.check_roundoff:
            report[key] = stack_case("dpa4", 64 if gpu else 32, *params, roundoff=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            continue
        case = report[key] = {}
        for label, fn, shapes in [
            ("frozen", frozen_case, [(32, 256), (256, 64), (1024, 128), (4032, 64), (4032, 256)]),
            ("focus", focus_case, [(256, 1, 2, 1, 32), (1024, 2, 3, 2, 16), (4032, 1, 2, 1, 32)]),
        ]:
            case[label] = [fn(*shape, *params) for shape in shapes]
            print(key, label, flush=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        names = ("dpa4", "equiformer_v2", "equiformer_v3") if dtype == torch.float64 else ("dpa4",)
        for name in names:
            case[name] = stack_case(name, 64 if gpu else 32, *params)
            print(key, name, case[name], flush=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
