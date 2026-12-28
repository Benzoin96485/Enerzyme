"""Command-line front end for single-graph reports."""

import argparse
import json
from pathlib import Path

from .._execution import deterministic_argument
from .api import METHODS, METHOD_OPTIONS, certify
from .inputs import _fixed_scope, _load_model as load_model, _with_precision, embedding_inputs
from .frames import DATASET_HELP, certify_frames, frames


def _source_arguments(parser):
    parser.set_defaults(certification_parser=parser)
    parser.add_argument("--tolerance", action="append", default=[], metavar="FIELD=VALUE",
                        help="absolute rotation tolerance in model units, repeat for E and Fa")
    parser.add_argument("--fp64-tolerance", action="append", default=[], metavar="FIELD=VALUE",
                        help="limit E and Fa gaps on the same rounded inputs. "
                             "Trace modes also accept forward_Fa and reverse_Fa. "
                             "eager_trace adds dispatch_E and dispatch_Fa")
    parser.add_argument("--fp64-mode", choices=("model", "trace", "eager_trace"),
                        help="promote a model copy or lift ATen operations. The trace method uses trace by default. "
                             "eager_trace requests eager kernels and math attention only in the comparison")
    model_arguments(parser)


def model_arguments(parser):
    deterministic_argument(parser)
    parser.add_argument("source", help="preset name, Modelhub config or standalone recipe")
    parser.add_argument("--ff", default="FF01", help="Modelhub force field ID")
    parser.add_argument("--block-backend", choices=("native", "recipe"),
                        help="explicitly override the execution backend of a named Core")
    parser.add_argument("--json", action="store_true", help="emit machine-readable result")
    parser.add_argument("--output", type=Path, help="write a new report file")
    weight = parser.add_mutually_exclusive_group()
    weight.add_argument("--checkpoint", type=Path, help="tensor checkpoint, using EMA when available")
    weight.add_argument("--init-seed", type=int, help="explicitly test an untrained initialization")
    parser.add_argument("--weights", choices=("inference", "stored"), default="inference")
    parser.add_argument("--test-mode", action="store_true",
                        help="match the test_only and test_exclude branches of enerzyme predict")
    parser.add_argument("--dtype", choices=("float32", "float64"), help="cast weights before evaluation")
    parser.add_argument("--device", default="cpu", help="sampling device, e.g. cpu or cuda")
    parser.add_argument("--dataset", type=Path, help=DATASET_HELP)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--frames", type=int, nargs="+", help="zero-based frame indices (default 0)")
    selection.add_argument("--all-frames", action="store_true", help="explicitly evaluate every frame")


def _model_options(args, dtype=None):
    """Translate model_arguments once for all four diagnostics commands."""
    import torch

    dtype = dtype or args.dtype
    return dict(checkpoint=args.checkpoint, ff_id=args.ff, init_seed=args.init_seed, weights=args.weights,
                block_backend=args.block_backend, test_mode=args.test_mode, device=args.device,
                dtype=getattr(torch, dtype) if dtype else None)


_SELECTION_ONLY = ("fp64_mode", "fp64_tolerance", "holdout_frames", "screen_pairs", "max_local",
                   "quadrature_order", "repeats", "min_latency_gain", "no_downcast", "try_fp64_inputs")


class _MethodHelp(argparse.Action):
    """Use the API's method table to keep unrelated options out of the help screen."""

    def __call__(self, parser, namespace, values, option_string=None):
        from copy import deepcopy

        # Notebook and test clients may reuse a parser after displaying help.
        parser = deepcopy(parser)
        if hasattr(namespace, "method"):
            method = namespace.method
            hidden = self._hidden(method)
            parser.description = (f"Options for {method}. Use 'enerzyme certify --method METHOD --help' for another "
                                  "method. Start with 'enerzyme assess' for a fixed design and measured budgets.")
        elif namespace.check_budgets:
            hidden = _SELECTION_ONLY
            parser.description = ("Test the original model for incompatible rotation and change limits. "
                                  "A statistical conflict exits 1. Exit 0 means undetermined. "
                                  "This check cannot establish feasibility or select a policy.")
        else:
            hidden = {"check_at"}
            parser.description = ("Select a precision policy. Use 'enerzyme precision --check-budgets --help' "
                                  "to check for incompatible limits first.")
        for action in parser._actions:
            if action.dest in hidden:
                action.help = argparse.SUPPRESS
        parser.print_help()
        parser.exit()

    @staticmethod
    def _hidden(method):
        hidden = set().union(*METHOD_OPTIONS.values()) - set(METHOD_OPTIONS[method])
        if method == "static":
            hidden.update(("dataset", "frames", "all_frames", "resume"))
        if method not in ("static", "rigorous"):
            hidden.add("require_pass")
        if method != "risk":
            hidden.update(("joint_frames", "require_statistical_pass"))
        if method != "trace":
            hidden.add("reuse_trace")
        if method not in ("sampled", "risk"):
            hidden.add("reference_dtype")
        if method not in ("static", "sampled"):
            hidden.add("symmetry")
        if method not in ("sampled", "risk", "rigorous"):
            hidden.add("tolerance")
        if method not in ("sampled", "risk", "trace"):
            hidden.add("device")
        return hidden


def add_arguments(subparsers):
    parser = subparsers.add_parser("certify", add_help=False, help="investigate a specific verification question")
    parser.add_argument("-h", "--help", action=_MethodHelp, nargs=0, help="show options for the selected method")
    _source_arguments(parser)
    parser.add_argument("--method", choices=METHODS, default="static")
    parser.add_argument("--compare-fp64", action="store_true",
                        help="compare a promoted copy on the same stored inputs (sampled or roundoff)")
    parser.add_argument("--observables", nargs="+", choices=("E", "Fa", "stress"),
                        help="select checks (default E and Fa). Sampled and risk require the model to return "
                             "both E and Fa. Only static accepts stress. Use Fa alone for vjp")
    gate = parser.add_mutually_exclusive_group()
    gate.add_argument("--require-pass", action="store_true",
                      help="exit 1 unless every selected static check or rigorous budget is certified")
    gate.add_argument("--require-statistical-pass", action="store_true",
                      help="exit 1 unless the risk test passes, with no worst-case guarantee")
    parser.add_argument("--joint-frames", action="store_true",
                        help="test one risk budget across the selected graphs in a single report")
    parser.add_argument("--resume", action="store_true",
                        help="verify and reuse a completed prefix of the numerical --output report")
    parser.add_argument("--reuse-trace", action="store_true",
                        help="reuse checked ATen graphs across frames for --method trace")
    parser.add_argument("--precision-policy", type=Path, help="apply a validated Enerzyme precision policy")
    group = parser.add_argument_group("source checks and fixed sample controls")
    group.add_argument("--symmetry", choices=("SO(3)", "O(3)", "SE(3)", "E(3)"), default="SO(3)")
    group.add_argument("--permutation", action="store_true",
                       help="include relabeling in static checks or add atom and edge order controls to sampled")
    group.add_argument("--gradient-consistency", action="store_true",
                       help="include the coordinate derivative contract in the static verdict")
    group.add_argument("--verify-rewrites", action="store_true",
                       help="include static IR rewrites of an inline or bound recipe in the verdict")
    group.add_argument("--assume-spherical-activation", action="store_true",
                       help="report a conditional result under explicit activation assumptions")
    group.add_argument("--bound-spherical-products", action="store_true",
                       help="bound local bilinear products using the stored spherical tables")
    group.add_argument("--spherical-radius", type=float, metavar="R",
                       help="bound supported local spherical SiLU paths on a coefficient ball of radius R")
    group.add_argument("--frame-min-length", type=float, metavar="L",
                       help="bound Wigner maps assuming chart input lengths of at least L")
    group = parser.add_argument_group("sampling and response diagnostics")
    group.add_argument("--pairs", type=int, help="independent Haar pairs (64 for sampled, automatic for risk)")
    group.add_argument("--max-probability", type=float, help="joint failure probability budget for risk (default .05)")
    sampling = "test all frames per pair or draw one uniformly with replacement for mean risk"
    group.add_argument("--frame-sampling", choices=("all", "uniform"), help=sampling+" (use --joint-frames)")
    group.add_argument("--confidence", type=float, help="simultaneous confidence per frame (default .95)")
    group.add_argument("--seed", type=int, help="rotation or slope direction seed, independent of initialization")
    group.add_argument("--slope-step", type=float, dest="step", help="also compare a central difference in response")
    group.add_argument("--reference-dtype", choices=("float32", "float64"),
                       help="reload the same source at this precision to measure prediction changes")
    group.add_argument("--change-tolerance", action="append", default=[], metavar="FIELD=VALUE",
                       help="drift limit against --reference-dtype or the source before --precision-policy")
    group.add_argument("--autocast-dtype", choices=("float16", "bfloat16"), help="autocast the sampled candidate")
    group.add_argument("--rotations", type=int, help="poses for sensitivity analysis (default 4)")
    group.add_argument("--resolution", type=int, nargs=2, metavar=("LAT", "LON"))
    group = parser.add_argument_group("all-rotation or arithmetic bounds, requires enerzyme[certification]")
    group.add_argument("--bits", type=int, help="Arb working precision (default 320)")
    pair = group.add_mutually_exclusive_group()
    pair.add_argument("--witness", type=Path, help="JSON array with two 3 by 3 rotation seed matrices")
    pair.add_argument("--search-rotations", type=int, help="search for witnesses and enclose both poses")
    group.add_argument("--witness-only", action="store_true",
                       help="verify just the pose pair. A pair can disprove a limit but cannot certify it")
    group.add_argument("--max-response", action="store_true", help="also bound detached maximum responses")
    group.add_argument("--elementary-units", type=int, help="conditional CPU elementary-function error budget")
    group.add_argument("--max-reference-bits", type=int, help="real reference retry limit (default twice --bits)")
    group.add_argument("--compare-device", help="also measure cpu or cuda outputs against the real CPU trace")
    group.add_argument("--compare-repeats", type=int, help="repeat the device comparison this many times")
    group.add_argument("--split-vjp", action="store_true",
                       help="isolate the reverse pass in trace, roundoff or sampled with a trace control")
    group.add_argument("--adjoint-transfer", action="store_true",
                       help="bound signed backward paths on saved operands, requires --elementary-units")
    group.add_argument("--adjoint-block-size", type=int,
                       help="enable signed transfer with directional bounds for 1 to 256 channels per block")
    group.add_argument("--joint-block-size", type=int,
                       help="track directions across both passes in blocks of 1 to 256 channels")

    precision = subparsers.add_parser("precision", add_help=False, help="select an inference policy on independent rotations")
    precision.add_argument("-h", "--help", action=_MethodHelp, nargs=0, help="show options for the selected task")
    _source_arguments(precision)
    precision.add_argument("--change-tolerance", action="append", default=[], metavar="FIELD=VALUE",
                           help="prediction drift budget against the original (default matches rotation limits)")
    precision.add_argument("--holdout-frames", type=int, nargs="+", help="frames used for validation only")
    precision.add_argument("--check-budgets", action="store_true",
                           help="test for statistical conflicts on the source only, without choosing a policy")
    precision.add_argument("--check-at", type=int, action="append", default=[], metavar="N",
                           help="with --check-budgets, allow an early conflict after N pairs. "
                                "Repeat in increasing order below --pairs. Confidence covers all checks")
    precision.add_argument("--pairs", type=int,
                           help="pair count (default 64 for --check-budgets, computed from risk for selection)")
    precision.add_argument("--frame-sampling", choices=("all", "uniform"), default="all", help=sampling)
    precision.add_argument("--screen-pairs", type=int, default=2, help="pilot pair count per policy")
    precision.add_argument("--confidence", type=float, default=.95)
    precision.add_argument("--max-probability", type=float, default=.05)
    precision.add_argument("--seed", type=int, help="default 23177 for --check-budgets and 419 for selection")
    precision.add_argument("--max-local", type=int, default=4, help="additional local FP64 plans to screen")
    precision.add_argument("--quadrature-order", action="append", type=int, default=[], metavar="ORDER",
                           help="also screen FP64 grids of at least this integration order. Repeat for more orders")
    precision.add_argument("--repeats", type=int, default=3, help="timing repeats after the pilot")
    precision.add_argument("--min-latency-gain", type=float, default=0., metavar="FRACTION",
                           help="prefer a qualifying original unless median latency falls by this fraction")
    precision.add_argument("--no-downcast", action="store_true", help="exclude FP32 policies for FP64 models")
    precision.add_argument("--try-fp64-inputs", action="store_true",
                           help="also screen FP32 weights with FP64 floating graph inputs")


def _limits(items, fields):
    result = {}
    for item in items:
        key, sep, value = item.partition("=")
        if key in result or not sep or key not in fields:
            raise ValueError("Specify FIELD=VALUE at most once for each of " + ", ".join(fields) + ".")
        result[key] = float(value)
    return result


def _options(args):
    import torch

    if args.observables is None:
        args.observables = ["Fa"] if args.method == "vjp" else ["E", "Fa"]
    if args.method == "vjp" and args.observables != ["Fa"]:
        raise ValueError("Use only Fa for --method vjp.")
    result = {}
    separate = {"reference", "change_tolerance", "fp64_tolerance", "direction"}
    for option in sorted(set().union(*METHOD_OPTIONS.values()) - separate):
        val = getattr(args, option)
        if val is not None and val is not False:
            if option not in METHOD_OPTIONS[args.method]:
                label = "slope-step" if option == "step" else option.replace("_", "-")
                raise ValueError(f"--{label} does not apply to {args.method}.")
            result[option] = val
    if args.autocast_dtype:
        result["autocast_dtype"] = getattr(torch, args.autocast_dtype)
    if args.fp64_tolerance:
        from ..models.mp.recipe.precision_report import _fp64_fields

        if args.method not in ("sampled", "risk"):
            raise ValueError("--fp64-tolerance requires sampled or risk.")
        result["fp64_tolerance"] = _limits(args.fp64_tolerance, _fp64_fields(args.fp64_mode, args.observables))
    if args.reference_dtype or args.change_tolerance:
        if args.method not in ("sampled", "risk"):
            raise ValueError("Prediction comparisons require sampled or risk.")
        if args.method == "risk" and not args.change_tolerance:
            raise ValueError("Use --change-tolerance to include a comparison in joint risk.")
        if not args.precision_policy and not args.reference_dtype:
            raise ValueError("Choose --reference-dtype or --precision-policy to measure drift.")
        result["change_tolerance"] = _limits(args.change_tolerance, args.observables)
    if args.witness is not None:
        result["witness"] = json.loads(args.witness.read_text())
    tolerance = _limits(args.tolerance, args.observables)
    if args.require_pass and not (args.method == "static" or (
            args.method == "rigorous" and tolerance.keys() == set(args.observables))):
        raise ValueError("--require-pass needs static checks or rigorous tolerances for all selected observables.")
    if (args.require_statistical_pass or args.joint_frames) and args.method != "risk":
        raise ValueError("--require-statistical-pass and --joint-frames apply only to risk tests.")
    if args.frame_sampling and not args.joint_frames:
        raise ValueError("Use --joint-frames when choosing --frame-sampling.")
    if args.resume and (not args.output or args.method == "static" or args.joint_frames):
        raise ValueError("--resume requires a numerical per-frame --output file.")
    if args.reuse_trace and args.method != "trace":
        raise ValueError("--reuse-trace requires --method trace.")
    return dict(method=args.method, symmetry=args.symmetry, observables=args.observables,
                tolerance=tolerance, **result)


def _precision_output(args, report, scalars):
    if args.output:
        with args.output.open("x", encoding="utf8") as out:
            print(json.dumps(report, allow_nan=False), file=out)
    if args.json:
        print(json.dumps(report, allow_nan=False))
    elif scalars:
        print(_fixed_scope(scalars).strip())


def _check_budgets(args, model, tolerance, change):
    from ..models.mp.rotation_precision import check_rotation_budgets

    for name in _SELECTION_ONLY:
        if getattr(args, name) != args.certification_parser.get_default(name):
            raise ValueError(f"--{name.replace('_', '-')} does not apply to --check-budgets.")
    scalars = embedding_inputs(model)
    selected = list(frames(args.dataset, args.frames, args.all_frames, scalars=scalars))
    report = check_rotation_budgets(
        model, [data for _, data in selected], tolerance=tolerance, change_tolerance=change or None,
        pairs=64 if args.pairs is None else args.pairs, seed=23177 if args.seed is None else args.seed,
        check_at=args.check_at,
        confidence=args.confidence, max_probability=args.max_probability, frame_sampling=args.frame_sampling,
    )
    report["frames"] = [i for i, _ in selected]
    _precision_output(args, report, scalars)
    if not args.json:
        scope = "Mean" if args.frame_sampling == "uniform" else "Joint"
        print(f"{report['status']}  {report['separated_pairs']}/{report['pairs']} separated source pairs")
        if args.check_at:
            print(f"Used {report['pairs']} of {report['planned_pairs']} pairs. "
                  f"Confidence covers all {report['comparisons']} planned checks.")
        print(f"{scope} failure probability >= {report['probability_lower']} at {args.confidence} confidence "
              f"for a fixed replacement, target <= {args.max_probability}.")
        print("Exact distances on stored aligned outputs. No policy selected. Undetermined leaves feasibility open.")
    return int(report["status"] == "statistical_conflict")


def _select(args, model):
    from ..models.mp.recipe.precision_report import _fp64_fields
    from ..models.mp.rotation_precision import compile_rotation_precision

    tolerance = _limits(args.tolerance, ("E", "Fa"))
    change = _limits(args.change_tolerance, ("E", "Fa"))
    if not tolerance:
        raise ValueError("Provide a tolerance such as --tolerance Fa=0.001.")
    if args.check_budgets:
        return _check_budgets(args, model, tolerance, change)
    if args.check_at:
        raise ValueError("--check-at requires --check-budgets.")
    if args.fp64_mode and not args.fp64_tolerance:
        raise ValueError("Use --fp64-tolerance to select an --fp64-mode.")
    holdout = set(args.holdout_frames or ())
    if holdout and (args.all_frames or holdout.intersection(args.frames or [0])):
        raise ValueError("Keep --holdout-frames separate from the pilot frames.")
    # Read once in dataset order. Keep duplicate IDs visible to frames().
    selected = (args.frames or [0]) + args.holdout_frames if holdout else args.frames
    pilot, extra = [], []
    scalars = embedding_inputs(model)
    for row in frames(args.dataset, selected, args.all_frames, scalars=scalars):
        (extra if row[0] in holdout else pilot).append(row)
    _, report = compile_rotation_precision(
        model, [data for _, data in pilot], holdouts=[data for _, data in extra],
        tolerance=tolerance, change_tolerance=change or None, pairs=args.pairs,
        fp64_tolerance=_limits(args.fp64_tolerance, _fp64_fields(args.fp64_mode)) or None,
        fp64_mode=args.fp64_mode or "model",
        max_probability=args.max_probability, confidence=args.confidence,
        frame_sampling=args.frame_sampling, quadrature_orders=args.quadrature_order,
        screen_pairs=args.screen_pairs, repeats=args.repeats, seed=419 if args.seed is None else args.seed,
        max_local=args.max_local, allow_downcast=not args.no_downcast, min_latency_gain=args.min_latency_gain,
        try_fp64_inputs=args.try_fp64_inputs,
    )
    report.update(frames=[i for i, _ in pilot], holdout_frames=[i for i, _ in extra])
    _precision_output(args, report, scalars)
    if args.json:
        return int(report["selected"] is None)
    if report["selected"] is not None:
        choice = next(r for r in report["candidates"] if r["name"] == report["selected"])
        validation = choice["validation"]
        print(f"{choice['name']}  {choice['median_ms']:.4g} ms/frame  "
              f"{validation['failures']}/{validation['pairs']} failed validation pairs")
        selected = report["selected_model"]
        if "graph_after_geometry" in selected:
            print("Supply FP64 graph inputs. The graph passes to the network in "
                  f"{selected['graph_after_geometry']} after the first geometry layer.")
        elif "input_dtype" in selected:
            print(f"Supply FP64 graph inputs. Primary weights use {selected['dtype']}.")
        if "latency_gain" in choice:
            print(f"Measured median latency reduction vs original  {choice['latency_gain']:.2%}  "
                  f"(selected MAD {choice['mad_ms']:.3g} ms/frame)")
        if validation["frame_sampling"] == "uniform":
            covered = sum(n > 0 for n in validation["pairs_per_frame"])
            print(f"Validation drew one uniform frame per pair  {covered}/{validation['frames']} frames visited")
            label = "Mean exceedance probability under uniform frame sampling"
        else:
            label = "Joint exceedance probability"
        print(f"{label} <= {validation['probability_upper']} "
              f"at {args.confidence} simultaneous confidence on the supplied frames.")
    else:
        print(report["reason"])
    return int(report["selected"] is None)


def run(args):
    import yaml

    try:
        selecting = args.command == "precision"
        if not selecting:
            options = _options(args)
            if args.device != "cpu" and args.method == "roundoff":
                raise ValueError("Keep the trace on CPU and use --compare-device for measurements.")
            if args.device != "cpu" and args.method not in ("sampled", "risk", "trace"):
                raise ValueError("Only sampled, risk and trace checks accept a non-CPU device.")
        if not selecting and args.method == "static":
            if args.dataset or args.frames or args.all_frames:
                raise ValueError("Choose a numerical --method to evaluate a dataset.")
            if args.checkpoint is None and args.init_seed is None:
                args.init_seed = 105

        model = load_model(args.source, **_model_options(args))
        if selecting:
            return _select(args, model)
        if args.reference_dtype:
            options["reference"] = load_model(args.source, **_model_options(args, args.reference_dtype))
        elif args.precision_policy and (args.change_tolerance or args.method == "sampled"):
            options["reference"] = model
        model = _with_precision(model, args.precision_policy)
        if args.method == "static":
            report = certify(model, **options)
            if args.output:
                with args.output.open("x", encoding="utf8") as out:
                    print(report.to_json(), file=out)
            reports = (report,)
        else:
            reports = certify_frames(model, args.dataset, indices=None if args.all_frames else args.frames or [0],
                                     output=args.output, resume=args.resume, joint=args.joint_frames,
                                     reuse_trace=args.reuse_trace, **options)
        status = 0
        for report in reports:
            if args.json or not args.output:
                print(report.to_json() if args.json else report.summary(), flush=True)
            if report.status == "unsupported":
                status = 2
            elif ((args.require_pass and report.status != "certified")
                  or (args.require_statistical_pass and report.status != "statistical_pass")):
                status = max(status, 1)
        return status
    except (OSError, ValueError, TypeError, RuntimeError, ArithmeticError, LookupError, ImportError, yaml.YAMLError) as error:
        args.certification_parser.error(str(error))
