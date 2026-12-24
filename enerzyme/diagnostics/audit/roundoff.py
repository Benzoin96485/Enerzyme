"""Audit fixed CPU traces on synthetic molecules. For real data use enerzyme certify.

Each JSON line describes one untrained preset and backend. The observed
reference, full rounding envelope and optional saved-forward envelopes
are reported separately. A missing rule or failed run is recorded and
sets a nonzero exit code after the remaining presets finish.
"""

import argparse
import gc
import json
import math
import time

import torch

from ...certification import certify
from ..harness import make_batch, native_presets, random_molecules, role_probe_inputs
from .forces import _activate_zero_matrices
from .orbits import _model


def coverage(report):
    """Do not conflate an enclosure of one observation with a rounding proof."""
    evidence = report.evidence
    saved = evidence.get("saved_forward", {})
    return {
        "reference": {k: "resolved" if v["resolved"] else "wide" for k, v in evidence["observed"].items()},
        "joint": evidence.get("propagated", {}).get("status"),
        "saved": ("unknown" if saved.get("reason") else "observed") if saved else None,
        "backward": {k: saved[k]["status"] for k in ("propagated", "transfer", "capped_transfer") if k in saved},
    }


def inspect(name, args, data, backend):
    """Use the same weights for an isolated recipe run as for the native run."""
    dtype = getattr(torch, args.dtype)
    model = _model(name, "native", dtype, core_params=args.core_params)
    filled = _activate_zero_matrices(model, args.activation) if args.activation else []
    if backend == "recipe":
        model = _model(name, "recipe", dtype, state=model.state_dict(), core_params=args.core_params)
    model._certification_source = dict(weights="untrained, seed 105")
    if filled:
        model._certification_source.update(dormant_projection_seed=100, dormant_projection_std=args.activation)
    graph = role_probe_inputs(model, data)
    if args.cluster_ids is not None:
        if "cluster_ids" not in model._input_fields:
            raise ValueError("This model has no fragment input.")
        graph = dict(graph, cluster_ids=args.cluster_ids)
    options = dict(bits=args.bits, max_reference_bits=args.max_reference_bits, elementary_units=args.elementary_units,
                   adjoint_transfer=args.adjoint_transfer, adjoint_caps=args.adjoint_caps,
                   adjoint_block_size=args.adjoint_block_size)
    if not args.reverse_only:
        options.update(split_vjp=args.split_vjp, joint_block_size=args.joint_block_size,
                       compare_device=args.compare_device, compare_repeats=args.compare_repeats,
                       compare_fp64=args.compare_fp64)
        if args.fp64_mode:
            options["fp64_mode"] = args.fp64_mode
    report = certify(model, graph, method="vjp" if args.reverse_only else "roundoff", **options)
    return dict(filled=filled, coverage=coverage(report), report=report.to_dict())


def main(argv=None):
    from ..._execution import deterministic_argument, execution

    parser = argparse.ArgumentParser(prog="enerzyme audit roundoff", description=__doc__)
    deterministic_argument(parser)
    parser.add_argument("presets", nargs="*", help="Named presets, for example schnet painn")
    parser.add_argument("--all", action="store_true", help="All native presets without optional backbones. Slow.")
    parser.add_argument("--backend", choices=("native", "recipe", "both"), default="native")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--seed", type=int, default=42, help="Geometry seed. Model seed is 105.")
    parser.add_argument("--atoms", type=int, default=3)
    parser.add_argument("--activation", type=float, default=.02,
                        help="Std of dormant matrix entries using seed 100. Set 0 to keep the initial zeros.")
    parser.add_argument("--core-params", type=json.loads, help="Override Core options with a JSON object")
    parser.add_argument("--cluster-ids", type=json.loads, help="JSON list for fragment_mode=precomputed")
    parser.add_argument("--bits", type=int, default=192, help="Initial Arb precision, at least 160")
    parser.add_argument("--max-reference-bits", type=int, help="Retry wide real references up to this precision")
    parser.add_argument("--compare-device", help="Measure cpu or cuda outputs against the real CPU trace")
    parser.add_argument("--compare-fp64", action="store_true", help="Enclose FP64 proxy error on this pose")
    parser.add_argument("--fp64-mode", choices=("model", "trace"), help="Select a promoted module or ATen replay")
    parser.add_argument("--compare-repeats", type=int, help="Repeat device comparisons this many times")
    parser.add_argument("--elementary-units", type=int, help="Enable a conditional arithmetic model")
    parser.add_argument("--split-vjp", action="store_true", help="Separate saved-operand and backward errors")
    parser.add_argument("--reverse-only", action="store_true",
                        help="Check only the backward arithmetic at the actual saved operands")
    parser.add_argument("--adjoint-transfer", action="store_true", help="Pull local errors back with signs")
    parser.add_argument("--adjoint-block-size", type=int, help="Enable signed transfer with channel blocks")
    parser.add_argument("--joint-block-size", type=int, help="Track directions across both passes")
    parser.add_argument("--adjoint-caps", action="store_true", help="Also assume observed internal adjoint caps")
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("INDEX", "TOTAL"))
    args = parser.parse_args(argv)
    index, count = args.shard
    if bool(args.presets) == args.all:
        parser.error("Choose named presets or --all.")
    if not 0 <= index < count or args.seed < 0 or args.atoms < 2:
        parser.error("Check the shard, geometry seed and atom count.")
    if not math.isfinite(args.activation) or args.activation < 0:
        parser.error("Use a nonnegative finite activation scale.")
    if args.bits < 160 or args.max_reference_bits is not None and args.max_reference_bits < args.bits:
        parser.error("Use at least 160 bits and a reference ceiling at least as high.")
    if args.compare_repeats is not None and (args.compare_repeats < 1 or args.compare_device is None):
        parser.error("Use positive --compare-repeats with --compare-device.")
    if args.fp64_mode and not args.compare_fp64:
        parser.error("Use --compare-fp64 with --fp64-mode.")
    if args.reverse_only and (args.split_vjp or args.compare_device is not None or args.compare_fp64
                              or args.joint_block_size is not None):
        parser.error("--reverse-only cannot include a split, comparisons or joint bounds.")
    for label in ("adjoint-block-size", "joint-block-size"):
        width = getattr(args, label.replace("-", "_"))
        if width is not None and not 1 <= width <= 256:
            parser.error(f"Use an integer from 1 to 256 for --{label}.")
    signed = args.adjoint_transfer or args.adjoint_caps or args.adjoint_block_size or args.joint_block_size
    if (signed and args.elementary_units is None
            or args.elementary_units is not None and args.elementary_units < 1):
        parser.error("Use positive --elementary-units for rounding bounds.")
    if args.core_params is not None and not isinstance(args.core_params, dict):
        parser.error("Expected a JSON object for --core-params.")
    if args.cluster_ids is not None and (
            not isinstance(args.cluster_ids, list) or len(args.cluster_ids) != args.atoms
            or not all(type(i) is int and i >= 0 for i in args.cluster_ids)
            or (args.core_params or {}).get("fragment_mode") != "precomputed"):
        parser.error("Use one nonnegative label per atom and fragment_mode=precomputed.")
    try:
        from flint import ctx
    except ImportError:
        parser.error("Install the optional 'enerzyme[certification]' extra first.")
    if not hasattr(ctx, "workprec"):
        parser.error("Use python-flint with working precision support.")
    with execution(args.deterministic, threads=1):
        return _run(args, index, count)


def _run(args, index, count):
    names = args.presets or native_presets()
    backends = ("native", "recipe") if args.backend == "both" else (args.backend,)
    batch = make_batch(random_molecules(args.seed, [args.atoms], density=.14))
    data = dict(Ra=batch["Ra"], Za=batch["Za"], Q=0., S=0.)
    failed = False
    for name in names[index::count]:
        for backend in backends:
            start = time.perf_counter()
            row = dict(name=name, backend=backend, dtype=args.dtype, bits=args.bits,
                       upper_bits=args.max_reference_bits or 2*args.bits, seed=105, input_seed=args.seed,
                       atoms=args.atoms, density=.14, fill_std=args.activation, core_params=args.core_params,
                       cluster_ids=args.cluster_ids, elementary_units=args.elementary_units)
            try:
                row.update(inspect(name, args, data, backend))
            except (ValueError, TypeError, KeyError, RuntimeError, ImportError, ArithmeticError) as error:
                failed = True
                row.update(error=str(error).partition("\n")[0], kind=type(error).__name__)
            row.update(seconds=time.perf_counter()-start)
            print(json.dumps(row, allow_nan=False), flush=True)
            gc.collect()
    return int(failed)
