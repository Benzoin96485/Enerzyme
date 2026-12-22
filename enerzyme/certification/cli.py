"""Command-line front end for single-graph reports."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path

from .api import METHODS, certify
from .inputs import load_model


def add_arguments(subparsers):
    parser = subparsers.add_parser("certify", help="check model symmetry or evaluate offline error reports")
    parser.set_defaults(certification_parser=parser)
    parser.add_argument("source", help="preset name, Modelhub config or standalone recipe")
    parser.add_argument("--ff", default="FF01", help="Modelhub force field ID")
    parser.add_argument("--method", choices=METHODS, default="static")
    parser.add_argument("--observables", nargs="+", choices=("E", "Fa"), default=["E", "Fa"])
    parser.add_argument("--tolerance", action="append", default=[], metavar="FIELD=VALUE",
                        help="absolute rotation tolerance in model units, repeat for E and Fa")
    parser.add_argument("--require-pass", action="store_true",
                        help="exit 1 unless every selected static check or rigorous budget is certified")
    parser.add_argument("--json", action="store_true", help="emit one JSON object per frame")
    parser.add_argument("--output", type=Path, help="write a new JSON Lines file")
    weight = parser.add_mutually_exclusive_group()
    weight.add_argument("--checkpoint", type=Path, help="tensor checkpoint, using EMA when available")
    weight.add_argument("--init-seed", type=int, help="explicitly test an untrained initialization")
    parser.add_argument("--weights", choices=("inference", "stored"), default="inference")
    parser.add_argument("--dtype", choices=("float32", "float64"), help="cast weights before evaluation")
    parser.add_argument("--device", default="cpu", help="sampling device, e.g. cpu or cuda")
    parser.add_argument("--dataset", type=Path, help="XYZ, extended XYZ, graph JSON or JSON Lines")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--frames", type=int, nargs="+", help="zero-based frame indices (default 0)")
    selection.add_argument("--all-frames", action="store_true", help="explicitly evaluate every frame")
    group = parser.add_argument_group("static checks")
    group.add_argument("--symmetry", choices=("SO(3)", "O(3)", "SE(3)", "E(3)"), default="SO(3)")
    group.add_argument("--permutation", action="store_true")
    group.add_argument("--assume-spherical-activation", action="store_true",
                       help="report a conditional result under explicit activation assumptions")
    group = parser.add_argument_group("sampling and grid response")
    group.add_argument("--pairs", type=int, help="independent Haar pairs (default 64)")
    group.add_argument("--confidence", type=float, help="simultaneous confidence per frame (default .95)")
    group.add_argument("--seed", type=int, help="rotation seed, independent of initialization")
    group.add_argument("--rotations", type=int, help="poses for sensitivity analysis (default 4)")
    group.add_argument("--resolution", type=int, nargs=2, metavar=("LAT", "LON"))
    group = parser.add_argument_group("all-rotation or arithmetic bounds, requires enerzyme[certification]")
    group.add_argument("--bits", type=int, help="Arb working precision (default 320)")
    pair = group.add_mutually_exclusive_group()
    pair.add_argument("--witness", type=Path, help="JSON array with two 3 by 3 rotation seed matrices")
    pair.add_argument("--search-rotations", type=int, help="search for witnesses and enclose both poses")
    group.add_argument("--max-response", action="store_true", help="also bound detached maximum responses")
    group.add_argument("--elementary-units", type=int, help="conditional CPU elementary-function error budget")
    group.add_argument("--split-vjp", action="store_true", help="isolate rounding in the executed backward pass")


def _read(path):
    suffix = path.suffix.lower()
    if suffix == ".json":
        frames = json.loads(path.read_text())
        yield from frames if isinstance(frames, list) else [frames]
    elif suffix == ".jsonl":
        with path.open() as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    elif suffix in (".xyz", ".extxyz"):
        from ase.io import iread

        for atoms in iread(path, index=":", format="extxyz"):
            if atoms.pbc.any():
                raise ValueError("Supply an explicit graph with Cartesian image offsets for periodic inputs.")
            frame = dict(Ra=atoms.positions, Za=atoms.numbers)
            for src, key in (("charge", "Q"), ("multiplicity", "S")):
                if src in atoms.info:
                    frame[key] = atoms.info[src] - int(key == "S")
            yield frame
    else:
        raise ValueError("Use XYZ, extended XYZ, graph JSON or JSON Lines.")


def frames(path, selected, all_frames):
    """Read in dataset order without materializing the trajectory."""
    if path is None:
        raise ValueError("Select --dataset for numerical analysis.")
    if selected is not None and (min(selected) < 0 or len(set(selected)) != len(selected)):
        raise ValueError("Use distinct nonnegative frame indices.")
    pending = set(selected or [0])
    seen = False
    for index, frame in enumerate(_read(path)):
        seen = True
        if all_frames or index in pending:
            yield index, frame
            pending.discard(index)
        if not all_frames and not pending:
            return
    if not seen or (not all_frames and pending):
        raise ValueError("Empty dataset or missing requested frame indices.")


def _options(args):
    flags = dict(static=("permutation", "assume_spherical_activation"),
                 sampled=("pairs", "confidence", "seed"), sensitivity=("rotations", "seed", "resolution"),
                 rigorous=("bits", "witness", "search_rotations", "max_response"),
                 roundoff=("bits", "elementary_units", "split_vjp"))
    result = {}
    for option in sorted(set().union(*flags.values())):
        val = getattr(args, option)
        if val is not None and val is not False:
            if option not in flags[args.method]:
                raise ValueError(f"--{option.replace('_', '-')} does not apply to {args.method}.")
            result[option] = val
    if args.witness is not None:
        result["witness"] = json.loads(args.witness.read_text())
    tolerance = {}
    for item in args.tolerance:
        key, sep, value = item.partition("=")
        if key in tolerance or not sep or key not in args.observables:
            raise ValueError("Use --tolerance E=... and/or --tolerance Fa=... once per selected observable.")
        tolerance[key] = float(value)
    if args.require_pass and not (args.method == "static" or (
            args.method == "rigorous" and tolerance.keys() == set(args.observables))):
        raise ValueError("--require-pass needs static checks or rigorous tolerances for all selected observables.")
    return dict(method=args.method, symmetry=args.symmetry, observables=args.observables,
                tolerance=tolerance, **result)


def run(args):
    import torch
    import yaml

    try:
        options = _options(args)
        if args.device != "cpu" and args.method != "sampled":
            raise ValueError("Only the sampled method accepts a non-CPU device.")
        if args.method == "static":
            if args.dataset or args.frames or args.all_frames:
                raise ValueError("Choose a numerical --method to evaluate a dataset.")
            if args.checkpoint is None and args.init_seed is None:
                args.init_seed = 105
            rows = [(None, None)]
        else:
            rows = frames(args.dataset, args.frames, args.all_frames)
        model = load_model(args.source, checkpoint=args.checkpoint, ff_id=args.ff,
                           init_seed=args.init_seed, weights=args.weights, device=args.device,
                           dtype=getattr(torch, args.dtype) if args.dtype else None)
        status = 0
        with (args.output.open("x", encoding="utf8") if args.output else nullcontext(sys.stdout)) as out:
            for frame, data in rows:
                report = certify(model, data, **options)
                if frame is not None:
                    report.metadata["frame"] = frame
                print(report.to_json() if args.json or args.output else report.summary(), file=out, flush=True)
                if report.status == "unsupported":
                    status = 2
                elif args.require_pass and report.status != "certified":
                    status = max(status, 1)
        return status
    except (OSError, ValueError, TypeError, RuntimeError, NotImplementedError, ImportError, yaml.YAMLError) as error:
        args.certification_parser.error(str(error))
