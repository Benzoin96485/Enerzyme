"""Inventory preset layer stacks and profile CUDA work before, inside and after the Core."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import torch

from enerzyme.diagnostics.harness import build, measure_energy_forces
from scripts.profile_equivariant import SEED, ROTATION, activities, breakdown, molecular_batch, _finite


MODELS = (
    "physnet",
    "spookynet",
    "so3lr",
    "tensornet2",
    "schnet",
    "painn",
    "et",
    "equiformer_v3",
    "geodite",
    "penne",
    "mace_polar",
)


def inventory():
    """Each preset appears once per layer name regardless of the number of instances."""
    from enerzyme.models.presets import available_architectures, default_params

    users = defaultdict(list)
    counts = defaultdict(int)
    stacks = {}
    for name in available_architectures():
        _, layers = default_params(name)
        stack = [layer["name"] for layer in layers]
        stacks[name] = stack
        for kind in stack:
            counts[kind] += 1
        for kind in dict.fromkeys(stack):
            users[kind].append(name)
    return {
        "presets": len(stacks),
        "stacks": stacks,
        "layers": {kind: {"calls": counts[kind], "presets": names} for kind, names in sorted(users.items())},
    }


def targets(model):
    for prefix, seq in (("pre", model.pre_sequence), ("post", model.post_sequence)):
        for k, layer in enumerate(seq):
            yield f"{prefix}/{k}.{type(layer).__name__}", layer, "forward"
    yield "core", model, "_forward"


def summarize(rows):
    groups = defaultdict(float)
    for key, value in rows["percent"].items():
        groups[key.split("/")[0]] += value
    rows["phases"] = {key: round(value, 3) for key, value in groups.items()}
    return rows


def profile(name, batch, repeats):
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    model = build(name).float().cuda()
    result = {}
    trainable = [(p, p.requires_grad) for p in model.parameters()]
    for label, training in (("energy_forces", False), ("force_training", True)):
        for p, enabled in trainable:
            p.requires_grad_(training and enabled)
        ms, peak, out = measure_energy_forces(model, batch, training, repeats)
        _finite(model, out)
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        scopes = []
        with ExitStack() as labels, torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as trace:
            for key, module, method in targets(model):
                scopes.append(key)
                wrapper = torch.profiler.record_function("enerzyme/" + key)(getattr(module, method))
                labels.enter_context(patch.object(module, method, wrapper))
            out = model({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
            if training:
                (out["E"].square().mean() + out["Fa"].square().mean()).backward()
            torch.cuda.synchronize()
        _finite(model, (out["E"], out["Fa"]))
        row = summarize(breakdown(activities(trace), layers=scopes))
        row["median_ms"], row["peak_allocated_mib"] = round(ms, 3), round(peak, 2)
        result[label] = row
        print(name, label, row["phases"], flush=True)
        del out, trace
        gc.collect()
    return result


def hcg_batch(frame, device):
    from scripts.hcg_md_frames import trajectory

    z, frames = trajectory(545)
    n = len(z)
    positions = torch.tensor(frames[frame], device=device)
    numbers = torch.tensor(z, dtype=torch.long, device=device)
    i, j = torch.where(~torch.eye(n, device=device, dtype=torch.bool))
    return dict(
        Ra=positions,
        Za=numbers,
        idx_i=i,
        idx_j=j,
        batch_seg=torch.zeros_like(numbers),
        N=[n],
        Q=positions.new_zeros(1),
        S=positions.new_ones(1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    analysis = parser.add_mutually_exclusive_group()
    analysis.add_argument("--inventory", action="store_true", help="read the registry only, without a GPU")
    analysis.add_argument("--plans", action="store_true", help="inspect built layer stacks on CPU without executing them")
    parser.add_argument("--only", nargs="+", default=MODELS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--hcg-frame", type=int, choices=range(7), help="profile a 545 atom HcgC frame")
    parser.add_argument(
        "--explicit-physics", action="store_true", help="use the unfactored D3/D4 and weighted Coulomb formulas"
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.inventory:
        report = inventory()
    elif args.plans:
        from enerzyme.models.mp.fusion import explain_layers

        report = {name: explain_layers(build(name)) for name in args.only}
    else:
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("highest")
        small = args.hcg_frame is None
        batch = molecular_batch("cuda") if small else hcg_batch(args.hcg_frame, "cuda")
        with ExitStack() as stack:
            if args.explicit_physics:
                from scripts.bench_physical_layers import reference

                stack.enter_context(reference(True))
            models = {name: profile(name, batch, args.repeats) for name in args.only}
        report = dict(
            torch=str(torch.__version__),
            device=torch.cuda.get_device_name(),
            seed=SEED,
            repeats=args.repeats,
            source="test/pretrained_doublet.json" if small else f"HcgC 545 frame {args.hcg_frame}",
            atoms=len(batch["Ra"]),
            pairs=batch["idx_i"].numel(),
            rotation_vector_rad=ROTATION if small else None,
            precision="FP32, highest, eager",
            protocol="Initialized default model and cutoffs. Frozen force inference and backward of mean(E²) + mean(F²) without optimizer. Three warmups, synchronized medians. Peak allocation includes inputs and model. Percentages are a separate single-step sum of CUDA kernels, copies and memsets. Derivatives inherit the layer that created the forward operation. Unlinked work remains unassigned.",
            explicit_physics=args.explicit_physics,
            models=models,
        )
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
