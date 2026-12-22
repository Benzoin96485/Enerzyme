"""Report real orbit bounds, device statistics and output sensitivities separately."""

import argparse
import copy
import json
import math
from pathlib import Path

from flint import ctx
import numpy as np
import torch

from enerzyme.models.mp.recipe import format_precision_report, measure_grid_response, measure_precision
from .__main__ import CONFIG, build_recipe_model, compiled_reference, example, tables
from .directions import EFA, add_site_option, excite, variant
from .ethanol import TRAIN, VALIDATION, batch, digest, load
from .orientation import enclose
from .resolution import V2
from .validation import rotations


def _cases(args):
    if args.model == "v3" and args.ethanol:
        dataset, model = load(*args.ethanol)
        meta = dict(data=digest(args.ethanol[0]), checkpoint=digest(args.ethanol[1]),
                    scale=float(dataset["scale"]))
        if args.rebuild:
            tables(model, True)
        for k in args.validation:
            inputs, _ = batch(dataset, [TRAIN+k])
            yield model, inputs, dict(meta, validation=k, index=int(dataset["ids"][TRAIN+k]))
    else:
        path = {"v2": V2, "v3": CONFIG, "efa": EFA}[args.model]
        model = build_recipe_model(path)
        meta = dict(recipe=digest(path), scale=1.)
        if args.model == "efa":
            excite(model, args.residual, site=args.residual_site)
            model = variant(model, args.directions)
            meta.update(directions=args.directions, residual=args.residual, residual_site=args.residual_site)
        if args.rebuild:
            tables(model, True)
        yield model, example("molecule"), meta


def _force_budget(upper, threshold, pair=None):
    """Only the lower endpoint at a replayed pair can disprove a tolerance."""
    lower = 0. if pair is None else pair[0]
    if not 0 <= lower <= upper or not math.isfinite(upper):
        raise ArithmeticError("The replayed lower bound contradicts the orbit enclosure.")
    status = "certified" if upper <= threshold else "violated" if lower > threshold else "undetermined"
    return dict(status=status, threshold=threshold, lower=lower, upper=upper)


def report(args, model, inputs):
    result = {}
    if args.orbit:
        with ctx.workprec(args.bits):
            bounds = {}
            compiled_reference(model, inputs, bounds)
            orbit = bounds["energy"]
            if args.witness:
                # Only borrow the two pose seeds. Recompute both energies
                # and forces for this exact reference and geometry.
                orbit["witness"] = dict(poses=args.witness, **enclose(model, inputs, args.witness))
            if args.force_threshold is not None:
                pair = orbit.get("witness", {}).get("force")
                orbit["force_budget"] = _force_budget(orbit["jacobian"], args.force_threshold, pair)
        result["real_orbit"] = dict(scope="CPU FP64 reference constants in real arithmetic, fixed branch",
                                    bits=args.bits, **orbit)
    if args.grid_rotations:
        qs = torch.stack(list(rotations(args.grid_rotations)))
        result["grid_response"] = measure_grid_response(model, inputs, qs, resolution=args.grid_resolution)
    if args.pairs:
        candidate = copy.deepcopy(model).to(device=args.device, dtype=getattr(torch, args.dtype)).eval()
        thresholds = {k: v for k, v in (("rotation_Fa", args.force_threshold), ("change_Fa", args.change_threshold))
                      if v is not None}
        result["execution"] = measure_precision(
            candidate, inputs, reference=model, pairs=args.pairs, seed=args.seed, confidence=args.confidence,
            thresholds=thresholds, elementary_units=args.elementary_units,
            autocast_dtype=torch.float16 if args.autocast else None)
    return result


def _summary(row):
    lines = [f"{row['model']} in model units, scale {row['scale']:.9g}"]
    if "validation" in row:
        lines.append(f"Validation frame {row['validation']} with index {row['index']}")
    if row.get("residual_site") is not None:
        lines.append(f"Only EFA exit {row['residual_site']} uses residual scale {row['residual']}")
    if "real_orbit" in row:
        x = row["real_orbit"]
        lines.append(f"Uniform rotation bound on the fixed real branch of the reference, "
                     f"E <= {x['value']}, Fa <= {x['jacobian']}")
        if "witness" in x:
            lines.append(f"Replayed pair force interval  {x['witness']['force']}")
        if "force_budget" in x:
            budget = x["force_budget"]
            lines.append(f"Reference force tolerance {budget['threshold']}  {budget['status']}")
        if "contributions" in x:
            rows = x["contributions"].items()
            largest = sorted(rows, key=lambda kv: -kv[1]["jacobian"])[:3]
            lines.append("Largest contributions to the reverse force bound")
            lines.extend(f"  {name}  {v['jacobian']:.6g}" for name, v in largest)
    if "grid_response" in row:
        samples = row["grid_response"]
        lines.append(f"Grid linearization over {len(samples)} sampled rotations")
        for key in ("E", "Fa"):
            peak = max(r["residual"][key] for r in samples)
            lines.append(f"  {key}  max measured residual {peak:.6g}")
    if "execution" in row:
        lines.append(format_precision_report(row["execution"]))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("v2", "v3", "efa"))
    p.add_argument("--format", choices=("json", "text"), default="json")
    p.add_argument("--ethanol", nargs=2, type=Path, metavar=("DATA", "CHECKPOINT"))
    p.add_argument("--validation", nargs="+", type=int, default=[0])
    p.add_argument("--rebuild", action="store_true", help="Rebuild both V3 grids in double precision")
    p.add_argument("--directions", type=int, default=26)
    p.add_argument("--residual", type=float, default=.01)
    add_site_option(p)
    p.add_argument("--orbit", action="store_true", help="Run the independent real-arithmetic certificate")
    p.add_argument("--witness", type=Path, help="Re-evaluate force_search poses from one orientation JSON record")
    p.add_argument("--bits", type=int, default=192)
    p.add_argument("--grid-rotations", type=int, default=0)
    p.add_argument("--grid-resolution", nargs=2, type=int, metavar=("LAT", "LON"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    p.add_argument("--autocast", action="store_true")
    p.add_argument("--pairs", type=int, default=64, help="Zero skips device sampling")
    p.add_argument("--seed", type=int, default=419)
    p.add_argument("--confidence", type=float, default=.95)
    p.add_argument("--force-threshold", type=float, help="Force rotation tolerance in model units for each analysis")
    p.add_argument("--change-threshold", type=float, help="Change from CPU FP64 in model units")
    p.add_argument("--elementary-units", type=int, help="Also request a conditional CPU rounding bound")
    args = p.parse_args()
    if args.residual_site is not None and args.model != "efa":
        p.error("--residual-site requires EFA.")
    if ((args.ethanol or args.rebuild) and args.model != "v3") or (not args.ethanol and args.validation != [0]):
        p.error("Use V3 for ethanol or rebuilt tables, with a checkpoint for validation frames.")
    if not all(0 <= k < VALIDATION for k in args.validation):
        p.error("Invalid validation frame.")
    if args.grid_rotations < 0 or (args.grid_rotations and args.model == "efa"):
        p.error("Grid response requires a nonnegative count and a spherical grid.")
    if args.grid_resolution is not None and not args.grid_rotations:
        p.error("Use --grid-resolution with --grid-rotations.")
    if args.pairs == 0 and (args.change_threshold is not None or args.elementary_units is not None):
        p.error("Prediction changes and rounding checks require --pairs > 0.")
    if args.force_threshold is not None and (not math.isfinite(args.force_threshold) or args.force_threshold < 0
                                             or not (args.orbit or args.pairs)):
        p.error("Use a finite nonnegative tolerance and enable --orbit or rotation pairs.")
    if args.witness:
        if not args.orbit:
            p.error("Use --orbit to enclose the witness.")
        try:
            poses = np.asarray(json.loads(args.witness.read_text())["force_search"]["poses"], dtype=float)
        except (KeyError, OSError, TypeError, ValueError, OverflowError):
            p.error("Expected one orientation record with force_search poses.")
        if poses.shape != (2, 3, 3) or not np.isfinite(poses).all():
            p.error("Expected two finite rotation seeds.")
        args.witness = poses.tolist()
    if args.pairs < 0 or (not args.pairs and not args.orbit and not args.grid_rotations) or args.bits < 160:
        p.error("Select an analysis, nonnegative pair count and at least 160 bits.")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    for model, inputs, meta in _cases(args):
        result = report(args, model, inputs)
        row = dict(model=args.model, rebuilt=args.rebuild, units="model", **meta, **result)
        print(_summary(row) if args.format == "text" else json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
