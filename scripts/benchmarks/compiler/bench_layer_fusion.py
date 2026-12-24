"""A/B the actual compiled SO3LR stack on held-out HcgC geometries."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from enerzyme.models.mp import fusion
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.diagnostics.harness import build
from enerzyme.diagnostics.harness import hcg_batch


def timed(step, cuda):
    if cuda:
        torch.cuda.synchronize()
    t = perf_counter()
    out = step()
    if cuda:
        torch.cuda.synchronize()
    return round((perf_counter() - t) * 1e3, 3), out


def snapshot(model, out):
    fields = ("E", "Fa", "M2", "E_ele_a", "E_disp_a")
    return (
        {k: out[k].detach().cpu() for k in fields},
        {k: p.grad.detach().cpu() for k, p in model.named_parameters() if p.grad is not None},
    )


def compare(ref, result):
    a, g = ref
    b, h = result
    assert g.keys() == h.keys()

    def delta(x, y):
        if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise FloatingPointError("non-finite output or gradient")
        return (x - y).abs().max().item()

    return dict(
        **{k: delta(a[k], b[k]) for k in a},
        gradients=len(g),
        max_grad_abs=max((delta(g[k], h[k]) for k in g), default=0.0),
        max_grad_scaled=max((delta(g[k], h[k]) / (1 + g[k].abs().max().item()) for k in g), default=0.0),
    )


def measure(model, plan, batches, train, repeats):
    model.train(train)
    cuda = next(model.parameters()).is_cuda
    plans = {"plain": None, "window": replace(plan, pairs=()), "joint": plan}

    def step(force_only=False):
        model.zero_grad(set_to_none=True)
        out = model({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
        if train:
            loss = out["Fa"].square().mean()
            if not force_only:
                loss = out["E"].square().mean() + loss
            loss.backward()
        return out

    first = {}
    errors = {}
    for frame, batch in batches.items():
        for name in ("plain", "joint"):
            model.layer_plan = plans[name]
            elapsed, out = timed(step, cuda)
            values = snapshot(model, out)
            del out
            if name == "plain":
                ref = values
            else:
                errors[frame] = compare(ref, values)
            first.setdefault(name, elapsed)
    batch = next(iter(batches.values()))
    if train:
        model.layer_plan = None
        ref = snapshot(model, step(force_only=True))
        model.layer_plan = plan
        errors["force_loss_first_frame"] = compare(ref, snapshot(model, step(force_only=True)))
    joint = fusion._joint_pairs

    def check(*args):
        result = joint(*args)
        assert result is not None, "joint plan did not dispatch"
        return result

    with patch.object(fusion, "_joint_pairs", side_effect=check) as actual:
        step()
        assert actual.call_count == 1, "joint plan did not dispatch"
    samples = {k: [] for k in plans}
    peaks = {}
    for name in plans:
        model.layer_plan = plans[name]
        for _ in range(3):
            step()
        if not cuda:
            continue
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        step()
        peaks[name] = round((torch.cuda.max_memory_allocated() - start) / 2**20, 2)
    for idx in range(repeats):
        for name in reversed(plans) if idx % 2 else plans:
            model.layer_plan = plans[name]
            samples[name].append(timed(step, cuda)[0])
    times = {k: round(median(v), 3) for k, v in samples.items()}
    return dict(
        first_ms=first,
        median_ms=times,
        speedup=round(times["plain"] / times["joint"], 3),
        peak_extra_mib=peaks,
        max_errors=errors,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=14)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 3, 6])
    parser.add_argument(
        "--interleave-dipole", action="store_true", help="put the dipole between the two pair laws in both arms"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    seed = 241
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    batches = {i: hcg_batch(i, args.device) for i in args.frames}
    model = compile_layers(build("so3lr").float().to(args.device))
    if args.interleave_dipole:
        (start,) = model.layer_plan.pairs
        layers = model.post_sequence
        assert isinstance(layers[start + 2], fusion.AtomicCharge2DipoleLayer)
        layers[start + 1], layers[start + 2] = layers[start + 2], layers[start + 1]
        compile_layers(model)
        assert model.layer_plan.pair_spans == ((start, start + 2),)
    plan = model.layer_plan
    print(plan)
    report = dict(
        device=torch.cuda.get_device_name() if args.device == "cuda" else "CPU, 2 threads",
        torch=str(torch.__version__),
        seed=seed,
        repeats=args.repeats,
        plan=plan.describe(),
        interleave_dipole=args.interleave_dipole,
        protocol="Initialized SO3LR FP32. Frozen E+F or backward of mean(E²)+mean(F²) without optimizer. Compare all frames against plain. Also check a pure force loss on first frame. First call includes any compilation with available disk cache. Three warmups, alternating synchronized medians on first frame, incremental peak MiB on CUDA.",
        source="HcgC 545 atoms, 296480 directed long-range edges",
    )
    trainable = [(p, p.requires_grad) for p in model.parameters()]
    for label, train in (("energy_forces", False), ("force_training", True)):
        for p, enabled in trainable:
            p.requires_grad_(enabled and train)
        report[label] = measure(model, plan, batches, train, args.repeats)
        print(label, report[label])
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
