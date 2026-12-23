"""Reproducible symmetry controls on matched native and recipe presets."""

import argparse
import gc
import json
import math
import random

import numpy as np
import torch

from enerzyme.certification._witness import rotations
from enerzyme.certification.controls import _reindex
from enerzyme.certification.inputs import model_digest
from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe.precision_report import _promoted
from enerzyme.models.presets import default_params
from enerzyme.diagnostics.harness import native_presets
from enerzyme.diagnostics.audit.forces import _activate_zero_matrices
from enerzyme.diagnostics.harness import forward, make_batch, random_molecules, role_probe_inputs, with_core_params


def _seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def _model(name, backend, dtype, state=None, core_params=None):
    _seed(105)
    params, layers = default_params(name)
    layers = with_core_params(name, layers, core_params)
    params["block_backend"] = backend
    model = build_model(name, layers, params, verbose=0).to(dtype).eval()
    if state is not None:
        model.load_state_dict(state, strict=True)
    return model


def _poses(data, count):
    n = len(data["Ra"])
    eye = torch.eye(3, dtype=torch.double)
    yield "identity", eye, None
    for q in rotations(count):
        yield "rotation", q, None
    yield "inversion", -eye, None
    yield "permutation", eye, torch.randperm(n, generator=torch.Generator().manual_seed(10))


def _run(model, data, q, order, dtype):
    inputs = role_probe_inputs(model, data)
    if order is not None:
        inputs, inverse = _reindex(inputs, order)
    inputs = dict(inputs, Ra=inputs["Ra"] @ q)
    if "offsets" in inputs:
        inputs["offsets"] = inputs["offsets"] @ q
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
    _seed(20)
    before = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    out = forward(model, inputs, dtype)
    e, f = out["E"].detach().cpu().double().reshape(()), out["Fa"].detach().cpu().double() @ q.T
    if not torch.isfinite(e) or not torch.isfinite(f).all():
        raise ValueError("Nonfinite prediction")
    random_used = not torch.equal(before, torch.get_rng_state())
    if cuda is not None:
        random_used |= not torch.equal(cuda, torch.cuda.get_rng_state(device))
    return e, f if order is None else f[inverse], random_used


def _compare(values, key, x, y):
    for label, delta in (("E", x[0]-y[0]), ("Fa", x[1]-y[1])):
        name = key+"_"+label
        values[name] = max(values.get(name, 0.), float(delta.norm()))


def _measure(model, data, dtype, count, results, backend, native, reference=None):
    """Keep every pose paired across implementations and optional table changes."""
    metrics = results[backend]
    outputs = []
    for i, (kind, q, order) in enumerate(_poses(data, count)):
        y = _run(model, data, q, order, dtype)
        metrics["random"] |= y[2]
        if not i:
            metrics.update(E=float(y[0]), Fa=float(y[1].norm()))
        else:
            _compare(metrics, kind, outputs[0], y)
        if reference is not None:
            _compare(metrics, "change", reference[i], y)
        if backend == "recipe":
            _compare(results, "transfer", native[i], y)
        outputs.append(y)
    return outputs


def inspect(name, data, dtype, count, activation, *, core_params=None, device="cpu", promote_from_fp32=False,
            compare_tables=False, quadrature_order=None, preserve_fp64=False):
    """Compare identical native and recipe states, optionally promoted from FP32."""
    if promote_from_fp32 and dtype != torch.float64:
        raise ValueError("Promotion from FP32 requires FP64 evaluation.")
    if compare_tables and dtype != torch.float64:
        raise ValueError("Comparing rebuilt tables requires FP64 evaluation.")
    if not compare_tables and (quadrature_order is not None or preserve_fp64):
        raise ValueError("Select the table comparison to change quadrature or reductions.")
    source_dtype = torch.float32 if promote_from_fp32 else dtype
    state = baseline = rebuilt_baseline = None
    row = dict(model=name, dtype=str(dtype), activation=activation, rotations=count, atoms=len(data["Ra"]))
    row.update(core_params=core_params or {}, device=device, source_dtype=str(source_dtype),
               init_seed=105, activation_seed=100, promote_from_fp32=promote_from_fp32)
    if compare_tables:
        from ...models.mp.precision_tables import _pin_lookups, rebuild_precision_tables

        tables = row["tables"] = dict(quadrature_order=quadrature_order, preserve_fp64=preserve_fp64)
    for backend in ("native", "recipe"):
        model = _model(name, backend, source_dtype, state, core_params)
        if state is None:
            row["changed"] = _activate_zero_matrices(model, activation) if activation else []
            state = model.state_dict()
        model.to(device)
        metrics = row[backend] = dict(random=False, source_sha256=model_digest(model))
        if promote_from_fp32:
            # Promote the activated parameters on the actual target. The
            # same RNG seed alone does not fix normal samples across dtypes.
            model, control = _promoted(model)
            metrics.update(restored=control["restored"], fixed_lookups=control["fixed_lookups"],
                           promoted_sha256=model_digest(model))
        if compare_tables:
            candidate, info = rebuild_precision_tables(
                model, quadrature_order=quadrature_order, preserve_fp64=preserve_fp64)
            if info.get("cleared_layer_plan"):
                raise ValueError("An active layer plan would change in the comparison.")
            # A copy can invalidate a cached nuclear embedding. Use the
            # reference lookup values before changing any orientations.
            lookups = _pin_lookups(candidate, model)
            tables[backend] = dict(random=False, edits=info, fixed_lookups=lookups,
                                   candidate_sha256=model_digest(candidate))
        baseline = _measure(model, data, dtype, count, row, backend, baseline)
        if compare_tables:
            rebuilt_baseline = _measure(candidate, data, dtype, count, tables, backend, rebuilt_baseline, baseline)
            del candidate
        del model
    return row


def main(argv=None):
    from ..._execution import deterministic_argument, execution

    parser = argparse.ArgumentParser(prog="enerzyme audit orbits", description=__doc__)
    deterministic_argument(parser)
    parser.add_argument("presets", nargs="*")
    parser.add_argument("--rotations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--atoms", type=int, default=5)
    parser.add_argument("--activation", type=float, default=.02, help="Std of dormant matrices. Set 0 to leave intact.")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--promote-from-fp32", action="store_true",
                        help="For FP64 evaluation preserve the FP32 weights, fixed tables and dormant draws. "
                             "Use the original FP64 coordinates.")
    parser.add_argument("--compare-tables", action="store_true",
                        help="Also rebuild recognized tables in FP64 and measure prediction changes on the same poses.")
    parser.add_argument("--quadrature-order", type=int,
                        help="With --compare-tables, request this minimum order for typed spherical grids.")
    parser.add_argument("--preserve-fp64", action="store_true",
                        help="With --compare-tables, retain FP64 at supported reduction sites.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--core-params", type=json.loads, help="Core options as a JSON object")
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("INDEX", "TOTAL"))
    args = parser.parse_args(argv)
    shard, total = args.shard
    if not (0 <= shard < total and args.rotations >= 1 and args.atoms >= 2):
        parser.error("Check shard, atom count and rotation count.")
    if not math.isfinite(args.activation) or args.activation < 0:
        parser.error("Use a finite nonnegative activation scale.")
    if args.promote_from_fp32 and args.dtype != "float64":
        parser.error("--promote-from-fp32 requires --dtype float64.")
    if args.compare_tables and args.dtype != "float64":
        parser.error("--compare-tables requires --dtype float64.")
    if (args.preserve_fp64 or args.quadrature_order is not None) and not args.compare_tables:
        parser.error("--preserve-fp64 and --quadrature-order need --compare-tables.")
    if args.quadrature_order is not None and args.quadrature_order < 1:
        parser.error("Use a positive quadrature order.")
    if args.core_params is not None and not isinstance(args.core_params, dict):
        parser.error("Use a JSON object for --core-params.")
    with execution(args.deterministic, threads=1):
        return _run_presets(args, shard, total)


def _run_presets(args, shard, total):
    from ...models.mp.precision_identity import numerical_target

    target = numerical_target(args.device)
    names = args.presets or native_presets()
    data = make_batch(random_molecules(args.seed, [args.atoms], density=.14))
    errors = []
    for name in names[shard::total]:
        try:
            row = inspect(name, data, getattr(torch, args.dtype), args.rotations, args.activation,
                          device=args.device, core_params=args.core_params, promote_from_fp32=args.promote_from_fp32,
                          compare_tables=args.compare_tables, quadrature_order=args.quadrature_order,
                          preserve_fp64=args.preserve_fp64)
        except Exception as e:
            errors.append(name)
            row = dict(model=name, error=repr(e))
        print(json.dumps(dict(row, geometry_seed=args.seed, target=target), allow_nan=False), flush=True)
        gc.collect()
    if errors:
        raise SystemExit(f"Failed presets {errors}")


if __name__ == "__main__":
    main()
