"""Calibrate periodic PENNe, then replay a serialized policy on a displaced atom.

enerzyme audit mesh --device cpu --out cpu.json
enerzyme audit mesh --device cuda --out cuda.json
"""

import argparse
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import numpy as np
import torch

from enerzyme.models.mp.calibration import _compare, _snapshot, _stress, calibrate_layers
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.data.neighbor_list import cutoff_neighbor_list
from enerzyme.diagnostics.harness import build


def structure(side, device, dtype):
    rng = np.random.default_rng(89 + side)
    cell = side * np.array([[3.05, 0.0, 0.0], [0.52, 2.96, 0.0], [-0.33, 0.21, 2.89]])
    grid = np.indices((side,) * 3).reshape(3, -1).T
    x = (grid + rng.uniform(0.25, 0.75, grid.shape)) / side @ cell
    q = rng.uniform(-0.4, 0.4, len(x))
    i, j, offset = cutoff_neighbor_list(x, 9.0, cell=cell, pbc=True)
    shift = np.rint(offset @ np.linalg.inv(cell))
    np.testing.assert_allclose(shift @ cell, offset, atol=1.0e-10)

    def f(x):
        return torch.tensor(x, device=device, dtype=dtype)

    def indices(x):
        return torch.tensor(x, device=device, dtype=torch.long)

    z = indices(rng.choice([1, 6, 7, 8], size=len(x)))
    batch = dict(
        Za=z,
        N=[len(x)],
        batch_seg=torch.zeros_like(z),
        idx_i=indices(i),
        idx_j=indices(j),
        Q_init_a=f(q - q.mean()),
        pbc=torch.ones(3, dtype=torch.bool, device=device),
    )
    return batch, f(x), f(cell), f(shift)


def replay(model, batch, profile, calls, repeats):
    policy = FusionPolicy(json.loads(json.dumps(profile, allow_nan=False)), expected_calls=calls)
    training = model.training
    xyz = batch["Ra"].clone()
    xyz[0] += xyz.new_tensor([0.002, -0.003, 0.001])

    def run(enabled, check=False):
        compile_layers(model, enabled=enabled, policy=policy if enabled else None)
        model.zero_grad(set_to_none=True)
        fields = {**batch, "Ra": xyz.detach().requires_grad_()}
        for key in ("cell", "offsets"):
            fields[key] = fields[key].detach().requires_grad_(training)
        if xyz.is_cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        out = model(fields)
        if training:
            out["stress"] = _stress(fields, out, True)
            (out["E"].square().mean() + out["Fa"].square().mean() + out["stress"].square().sum()).backward()
        if xyz.is_cuda:
            torch.cuda.synchronize()
        elapsed = 1000 * (perf_counter() - start)
        return _snapshot(model, out) if check else elapsed

    reference = run(False, True)
    with trace_fusions() as events:
        candidate = run(True, True)
    ok, errors = _compare(reference, candidate, profile["tolerance"], elementwise=True)
    if not ok:
        # Keep the failed evidence, but do not ship an enabled record when
        # the policy disagreed with the reference on the second geometry.
        for row in profile["records"]:
            if any(
                e["selected"] and e["target"] == row["target"] and e["workload"] == row["workload"] for e in events
            ):
                row.update(verified=False, break_even_calls=None)
    choices = [dict(rule=e["workload"]["rule"], selected=e["selected"], reason=e["reason"]) for e in events]
    times = [[], []]
    for n in range(repeats):
        for k in (1, 0) if n % 2 else (0, 1):
            times[k].append(run(bool(k)))
    base, replayed = map(median, times)
    return dict(
        verified=ok,
        errors=errors,
        choices=choices,
        plain_ms=base,
        replay_ms=replayed,
        speedup=base / replayed,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="enerzyme audit mesh", description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", nargs="+", choices=("float32", "float64"), default=["float32", "float64"])
    parser.add_argument("--side", type=int, default=3)
    parser.add_argument("--reference", choices=("native", "float64"), default="native")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--expected-calls", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.side < 2 or args.expected_calls < 1 or args.repeats < 3:
        parser.error("Use --side >= 2, --expected-calls >= 1 and --repeats >= 3")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    result = dict(
        format=FORMAT,
        records=[],
        skipped=[],
        replay={},
        device=args.device,
        repeats=args.repeats,
        atoms=args.side**3,
        expected_calls=args.expected_calls,
        protocol=(
            "Initialized PENNe, seed 47, four sites. One triclinic periodic system. "
            "Frozen E+F or training with mean(E²)+mean(F²)+sum(stress²). "
            "Replay uses a JSON round trip and moves atom zero by (0.002, -0.003, 0.001) "
            "angstrom at fixed image indices. Alternating whole-step median against the unplanned model. "
            "Timings exclude layer planning and neighbor-list generation."
        ),
    )
    for dtype in dict.fromkeys(args.dtype):
        for training in (False, True):
            torch.manual_seed(47)
            np.random.seed(47)
            random.seed(47)
            dt = getattr(torch, dtype)
            model = build("penne").to(device=args.device, dtype=dt).train(training)
            if not training:
                model.requires_grad_(False)
            fields, pos, cell, images = structure(args.side, args.device, dt)
            fields.update(Ra=pos, cell=cell, offsets=images @ cell)
            report = calibrate_layers(model, fields, stress=training, repeats=args.repeats, reference=args.reference)
            key = f"{dtype}_{'train_stress' if training else 'frozen'}"
            holdout = replay(model, fields, report, args.expected_calls, args.repeats)
            for name in ("tolerance", "reference", "reference_repeat_verified", "reference_repeat_errors",
                         "reference_controls", "float64_controls", "native_verified", "native_vs_float64"):
                if name in report:
                    holdout[name] = report[name]
            result["records"].extend(report["records"])
            result["skipped"].extend(report["skipped"])
            result["replay"][key] = holdout
            print(
                key, holdout["choices"], round(holdout["speedup"], 3), "verified", holdout["verified"], flush=True
            )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
