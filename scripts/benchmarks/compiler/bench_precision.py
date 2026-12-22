"""Reproduce the local precision search on a trained fixture or an initialized preset.

PYTHONPATH=. CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 \
  python scripts/benchmarks/compiler/bench_precision.py test/fixtures/main_legacy/schnet_default.pt.gz \
  --device cuda --out precision.json
"""

import argparse
import copy
import json
import random
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

if __package__:
    from .bench_cores import (
        SYSTEM_SETS,
        _add_fixture_features,
        _batch,
        _build_fixture_model,
        _fixture_configuration,
    )
else:
    from bench_cores import (
        SYSTEM_SETS,
        _add_fixture_features,
        _batch,
        _build_fixture_model,
        _fixture_configuration,
    )
from enerzyme.models.mp.calibration import (
    _copy_model,
    _force_step,
    _snapshot,
    _step_fields,
    compare_snapshots,
)
from enerzyme.models.mp.fusion_cost import DEFAULT_MAX_VARIANTS, program_signature
from enerzyme.models.mp.precision import compile_precision


def _rebuilt(config, state, selected, device):
    """Require an exact layer-list mapping before applying inferred arguments."""
    config = copy.deepcopy(config)
    layers = config["layers"]
    start = next(i for i, layer in enumerate(layers) if layer["name"] == "Core") + 1
    for region in selected:
        if region["layer"] == "Core":
            layer = layers[start - 1]
        else:
            index = int(region["path"].removeprefix("post_sequence."))
            layer = layers[start + index]
        if layer["name"] != region["layer"]:
            raise ValueError(f"fixture layer order differs at {region['path']}")
        layer.setdefault("params", {}).update(region["params"])
    model, _, _ = _build_fixture_model(config, state, torch.float32)
    return model.to(device).train()


def _time_steps(original, selected, rebuilt, batch, repeats, reduction):
    device = batch["Ra"].device

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def step(net, verify=False):
        net.zero_grad(set_to_none=True)
        fields = _step_fields(batch, False)
        sync()
        start = perf_counter()
        out = _force_step(net, fields, False, reduction)
        sync()
        elapsed = (perf_counter() - start) * 1e3
        if verify:
            return _snapshot(net, out, extra_outputs=("Ea", "Qa", "Q"))
        return elapsed

    if program_signature(selected) != program_signature(rebuilt):
        raise ValueError("rebuilding changed the selected program")
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        expected = step(selected, verify=True)
    torch.testing.assert_close(step(rebuilt, verify=True), expected, rtol=0, atol=0)
    for _ in range(3):
        step(original)
        step(selected)
    native, promoted = [], []
    for i in range(repeats):
        pair = [(original, native), (selected, promoted)]
        for net, times in reversed(pair) if i % 2 else pair:
            times.append(step(net))
    return dict(
        original_ms=native,
        selected_ms=promoted,
        median_ratio=median(b / a for a, b in zip(native, promoted)),
    )


def _audit(original, selected, samples, tolerance):
    """Single-step transfer checks on fresh molecules, without further selection."""

    def step(model, batch, promote=False):
        device = batch["Ra"].device
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            model.zero_grad(set_to_none=True)
            out = _force_step(model, _step_fields(batch, False, promote=promote), False)
            values = _snapshot(model, out, extra_outputs=("Ea", "Qa", "Q"))
            return tuple(
                {k: v.double() if v.is_floating_point() else v for k, v in part.items()}
                for part in values
            )

    reference = _copy_model(original).double()
    rows = []
    for seed, n, data in samples:
        gold = step(reference, data, True)
        row = dict(seed=seed, atoms=n)
        for key, model in (("original", original), ("selected", selected)):
            row[key] = compare_snapshots(
                gold, step(model, data), tolerance, details=False
            )
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("fixture", type=Path, nargs="?")
    source.add_argument(
        "--preset", help="seeded model and two independent eight-atom geometries"
    )
    parser.add_argument("--block-backend", choices=("native", "recipe"))
    parser.add_argument(
        "--first", action="store_true", help="stop at the first verified plan"
    )
    parser.add_argument("--max-variants", type=int, default=DEFAULT_MAX_VARIANTS)
    parser.add_argument(
        "--calibration-seeds",
        type=int,
        nargs="+",
        help="extra preset inputs used to select precision",
    )
    parser.add_argument(
        "--audit-start",
        type=int,
        default=1,
        help="start of the independent audit seed range",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="check transfer on 16 additional preset inputs",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.audit_start < 0:
        parser.error("use a nonnegative audit seed")
    if args.repeats < 3 or (
        args.fixture and args.out.resolve() == args.fixture.resolve()
    ):
        parser.error(
            "use at least three timing pairs and an output separate from the fixture"
        )
    if (args.audit or args.calibration_seeds) and args.fixture:
        parser.error("--audit and --calibration-seeds require --preset")
    seeds = tuple(dict.fromkeys(args.calibration_seeds or ()))
    if any(seed < 0 or seed in (25, 44) for seed in seeds):
        parser.error("use nonnegative calibration seeds distinct from 25 and 44")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(241)
    np.random.seed(241)
    random.seed(241)
    if args.fixture:
        config, digest, state, features = _fixture_configuration(args.fixture)
        metadata = dict(fixture=args.fixture.name, config_sha256=digest)
        reduction = "sum"
    else:
        from enerzyme.diagnostics.harness import build, make_batch, random_molecules
        from enerzyme.models.presets import default_params

        params, layers = default_params(args.preset)
        config = dict(architecture=args.preset, build_params=params, layers=layers)
        metadata = dict(preset=args.preset, initialization_seed=241)
        reduction = "mean"
    if args.block_backend:
        config["build_params"]["block_backend"] = args.block_backend
    metadata["block_backend"] = config["build_params"].get("block_backend", "native")

    if args.fixture:
        model, _, _ = _build_fixture_model(config, state, torch.float32)
        cutoff = max(
            6.0,
            *(
                float(config["build_params"].get(k) or 0)
                for k in ("cutoff_sr", "cutoff_lr")
            ),
        )

        def sample(name):
            batch = _batch(name, SYSTEM_SETS["acceptance"][name], torch.float32, cutoff)
            return _add_fixture_features(batch, features, torch.float32)

        batch, holdout = sample("large_2000"), sample("mol_batch_32x20")
        metadata.update(
            cutoff=cutoff, calibration="large_2000", validation="mol_batch_32x20"
        )
    else:
        model = build(args.preset, config["layers"], config["build_params"]).float()
        state = model.state_dict()
        batch, holdout = (
            make_batch(random_molecules(seed, [8]), torch.float32) for seed in (25, 44)
        )
        metadata.update(calibration="8 atoms, seed 25", validation="8 atoms, seed 44")

    def move(data):
        return {
            k: v.to(args.device) if torch.is_tensor(v) else v for k, v in data.items()
        }

    model.to(args.device).train()
    batch, holdout = move(batch), move(holdout)
    model_selected, report = compile_precision(
        model,
        batch,
        holdouts=[holdout],
        exhaustive=not args.first,
        loss_reduction=reduction,
        max_variants=args.max_variants,
        calibration_batches=[
            move(make_batch(random_molecules(seed, [8]), torch.float32))
            for seed in seeds
        ],
    )
    report.update(**metadata, edges=len(batch["idx_i"]), calibration_seeds=seeds)
    if report["status"] == "promoted":
        rebuilt = _rebuilt(config, state, report["selected"], args.device)
        report["timing"] = _time_steps(
            model, model_selected, rebuilt, batch, args.repeats, reduction
        )
        report["rebuild_exact"] = True
    if args.audit and report["verified"]:
        audit_seeds = [
            s
            for s in range(args.audit_start, args.audit_start + len(seeds) + 10)
            if s not in (*seeds, 25, 44)
        ][:8]
        samples = (
            (seed, n, move(make_batch(random_molecules(seed, [n]), torch.float32)))
            for n in (8, 16)
            for seed in audit_seeds
        )
        report["audit"] = _audit(model, model_selected, samples, report["tolerance"])
        passed = sum(row["selected"]["verified"] for row in report["audit"])
        report["audit_verified"] = passed == len(report["audit"])
        print("independent audit", passed, "of", len(report["audit"]), "passed")
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(
        args.fixture.name if args.fixture else args.preset,
        report["status"],
        report.get("reason", report["selected"]),
        "median time ratio",
        report.get("timing", {}).get("median_ratio"),
    )


if __name__ == "__main__":
    main()
