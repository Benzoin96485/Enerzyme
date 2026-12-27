"""Diagnose one measured rewrite without admitting it to a fusion profile.

Use enerzyme diagnose --help for synthetic controls.
For a trained model use diagnose(model, batch, operation) on a real batch.
"""

import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from enerzyme.models.mp.calibration import (
    DisconnectedLoss,
    _copy_model,
    _double_snapshot,
    _loss_terms,
    _snapshot,
    _step_fields,
    _stress,
    _validate_stress_batch,
    compare_snapshots as compare,
)
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.models.mp.precision_identity import numerical_target
from enerzyme.models.mp.precision_tables import _control_double
from enerzyme.diagnostics.harness import (
    build,
    make_batch,
    random_molecules,
    role_probe_inputs,
    with_core_params,
)


def _check(reference, candidate, tolerance):
    return compare(reference, candidate, tolerance, details=False)


def _select(events, operation):
    # Compare just this rule across as many sites as possible. Never
    # silently include a second optimization or substitute the reference.
    matches = []
    for event in events:
        key = event["workload"]
        if key["rule"] == "recipe_contractions":
            ops = key["operations"]
            if set(ops) == {operation}:
                matches.append((len(ops), key))
        elif key["rule"] == operation:
            matches.append((1, key))
    if not matches:
        raise ValueError(f"no isolated candidate for {operation} in the current search")
    size = max(n for n, _ in matches)
    keys = [k for n, k in matches if n == size]
    if any(k != keys[0] for k in keys):
        raise ValueError(f"ambiguous candidates for {operation}")
    return keys[0]


_TERMS = {"energy": "E", "forces": "Fa", "stress": "stress"}


def _objective(model, batch, loss, stress):
    if (loss != "joint" and loss not in _TERMS) or (loss == "stress" and not stress):
        raise ValueError("choose an available loss component")
    if stress:
        _validate_stress_batch(batch)
    info = dict(loss=loss if model.training else None)
    if info["loss"] == "joint":
        info["gradient_scope"] = "Combined loss only. Check individual terms separately."
    return info


def _evaluate(model, batch, loss, stress, *, promote=False):
    fields = _step_fields(batch, stress, promote=promote)
    model.zero_grad(set_to_none=True)
    out = model(fields)
    if not {"E", "Fa"}.issubset(out):
        raise ValueError("diagnostics require both energy and force outputs")
    if stress:
        out = dict(out, stress=_stress(fields, out, model.training))
    if model.training:
        parts = _loss_terms(out, stress, "mean", None)
        objective = sum(parts.values()) if loss == "joint" else parts[_TERMS[loss]]
        if not objective.requires_grad:
            raise DisconnectedLoss(objective)
        objective.backward()
        out = dict(out, _training_loss=objective.detach())
    return _snapshot(model, out)


def _response(a, b, input_change):
    if a.keys() != b.keys() or any(a[k].shape != b[k].shape for k in a):
        raise ValueError(
            "perturbation changed the tensor layout or gradient participation"
        )
    scale = math.hypot(*(float(x.double().norm()) for x in a.values()))
    delta = math.hypot(
        *(float((b[k].double() - x.double()).norm()) for k, x in a.items())
    )
    if not math.isfinite(scale) or not math.isfinite(delta):
        raise ValueError("nonfinite response to coordinate perturbation")
    relative = delta / scale if scale else None
    return dict(
        norm=scale,
        delta_norm=delta,
        relative_l2=relative,
        amplification=relative / input_change if scale else None,
    )


def conditioning(model, batch, *, direction_seed=0, loss="joint", stress=False):
    """Directional sensitivity to one FP32 spacing, evaluated in double.

    Run the unoptimized model on the identical coordinates twice, then on a
    perturbed copy. Report the observed node states and derivative changes.
    The result is specific to this direction, geometry, origin and loss.
    """
    from enerzyme.models.mp.block import BlockState
    from enerzyme.diagnostics.benchmark import _check_training_values
    from torch.utils._pytree import tree_flatten

    objective = _objective(model, batch, loss, stress)
    x = batch["Ra"].detach()
    if x.dtype != torch.float32 or not torch.isfinite(x).all():
        raise ValueError("conditioning requires finite FP32 coordinates")
    g = torch.Generator().manual_seed(direction_seed)
    signs = torch.randint(2, x.shape, generator=g).to(x.device)
    positive = torch.full_like(x, torch.inf)
    shifted = torch.nextafter(x, torch.where(signs.bool(), positive, -positive))
    scale = float(x.double().norm())
    change = float((shifted.double() - x.double()).norm())
    if not scale or not change or not math.isfinite(change):
        raise ValueError(
            "conditioning needs nonzero coordinates and a finite perturbation"
        )
    rho = change / scale
    net = compile_layers(_control_double(model)[0], enabled=False)
    states, topology = [], []

    def capture(module, args, out):
        if not isinstance(out, BlockState):
            return
        fields, _ = tree_flatten((out.scalar, out.equi))
        states.append(
            {
                i: v.detach().to("cpu", copy=True)
                for i, v in enumerate(fields)
                if torch.is_tensor(v) and v.is_floating_point()
            }
        )
        ctx = args[1]
        topology.append(
            tuple(
                v.detach().to("cpu", copy=True)
                for v in (ctx.receiver, ctx.sender)
                if v is not None
            )
        )

    def run(positions, repetition):
        states.clear()
        topology.clear()
        with torch.random.fork_rng(devices=[x.device] if x.is_cuda else []):
            snapshot = _evaluate(
                net, dict(batch, Ra=positions), loss, stress, promote=True
            )
        if net.training:
            _check_training_values(*snapshot, repetition)
            snapshot[0].pop("_training_loss")
        return snapshot, list(states), list(topology)

    for i in range(2):
        run(x, i)
    handles = [
        block.register_forward_hook(capture) for block in getattr(net, "blocks", ())
    ]
    try:
        (outputs, grads), a, edges = run(x, 2)
        (again, grads_again), _, repeat_edges = run(x, 3)
        (moved, grads_moved), b, moved_edges = run(shifted, 4)
    finally:
        for handle in handles:
            handle.remove()
    for other in (repeat_edges, moved_edges):
        if len(edges) != len(other) or any(
            len(p) != len(q) or any(not torch.equal(i, j) for i, j in zip(p, q))
            for p, q in zip(edges, other)
        ):
            raise ValueError("observed block neighbor lists changed under the probe")

    def compare_outputs(values):
        return {k: _response({k: v}, {k: values[k]}, rho) for k, v in outputs.items()}

    return dict(
        direction_seed=direction_seed,
        input_relative_l2=rho,
        **objective,
        edges=[int(t[0].numel()) if t else None for t in edges],
        blocks=[_response(left, right, rho) for left, right in zip(a, b)],
        outputs=compare_outputs(moved),
        gradients=_response(grads, grads_moved, rho),
        repeat_outputs=compare_outputs(again),
        repeat_gradients=_response(grads, grads_again, rho),
    )


def diagnose(
    model,
    batch,
    operation,
    *,
    repeats=2,
    max_variants=16,
    workspace_mib=32,
    loss="joint",
    stress=False,
    fp64_anchor=False,
):
    """Run an isolated trial and same-graph controls with identical Torch RNG.

    Mode, parameter trainability and dtype come from the model. The returned
    comparisons concern this batch only. No timings or dispatch data are emitted.
    """
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        raise ValueError("energy and force diagnostics need autograd enabled")
    if type(repeats) is not int or repeats < 2:
        raise ValueError("need at least two evaluations per graph")
    objective = _objective(model, batch, loss, stress)
    x = batch["Ra"]
    if x.dtype not in (torch.float32, torch.float64):
        raise ValueError("expected FP32 or FP64 coordinates")
    if x.device.type not in ("cpu", "cuda") or torch.is_autocast_enabled(x.device.type):
        raise ValueError("use an unautocast CPU or CUDA batch")
    if fp64_anchor and x.dtype != torch.float32:
        raise ValueError("the FP64 anchor is for an FP32 batch")
    tolerance = 1e-8 if x.dtype == torch.float64 else 1e-4
    options = dict(
        algebra=True,
        search_strategy="coverage",
        max_variants=max_variants,
        workspace_bytes=workspace_mib * 1024**2,
    )
    policy = FusionPolicy(**options)
    net = _copy_model(model)
    compile_layers(net, policy=policy)

    devices = [x.device] if x.is_cuda else []

    def run(key):
        policy._trial = key
        with torch.random.fork_rng(devices=devices), trace_fusions() as rows:
            values = _evaluate(net, batch, loss, stress)
        if key is not None and not any(
            e["selected"] and e["workload"] == key for e in rows
        ):
            reasons = [e["reason"] for e in rows if e["workload"] == key]
            raise RuntimeError(f"{operation} did not run: {reasons}")
        return values, rows

    # Startup (including JIT specialisation) can change the numerical path
    # even in deterministic mode. Keep this evidence separate from steady runs.
    first_ref, events = run(None)
    key = _select(events, operation)
    first_trial, _ = run(key)
    warm_ref, _ = run(None)
    warm_trial, _ = run(key)
    ref, _ = run(None)
    trial, _ = run(key)
    report = dict(
        operation=operation,
        max_variants=max_variants,
        workspace_mib=workspace_mib,
        sites=key.get("sites"),
        layout=key.get("layout"),
        training=net.training,
        **objective,
        stress=stress,
        repeats=repeats,
        dtype=str(x.dtype),
        tolerance=tolerance,
        warmup_pairs=2,
        first_to_warm=dict(
            reference=_check(first_ref, ref, tolerance),
            candidate=_check(first_trial, trial, tolerance),
        ),
        warm_repeat=dict(
            reference=_check(warm_ref, ref, tolerance),
            candidate=_check(warm_trial, trial, tolerance),
        ),
        comparison=compare(ref, trial, tolerance),
        reference_repeats=[],
        candidate_repeats=[],
        paired_repeats=[],
    )
    del first_ref, first_trial, warm_ref, warm_trial
    for _ in range(repeats - 1):
        a, _ = run(None)
        b, _ = run(key)
        report["reference_repeats"].append(_check(ref, a, tolerance))
        report["candidate_repeats"].append(_check(trial, b, tolerance))
        report["paired_repeats"].append(_check(a, b, tolerance))
        del a, b
    if fp64_anchor:
        del net
        high, restored, lookups = _control_double(model)
        compile_layers(high, policy=FusionPolicy(**options))

        def wide():
            with torch.random.fork_rng(devices=devices):
                return _evaluate(high, batch, loss, stress, promote=True)

        first, warm, anchor = wide(), wide(), wide()
        startup = _check(first, warm, 1e-8)
        repeat = _check(warm, anchor, 1e-8)
        stable = startup["verified"] and repeat["verified"]
        report["float64_controls"] = dict(
            tolerance=1e-8, first_to_warm=startup, warm_repeat=repeat, verified=stable,
            restored=restored, fixed_lookups=lookups,
        )
        report["against_fp64"] = {}
        for label, snapshot in (("reference", ref), ("candidate", trial)):
            check = compare(anchor, _double_snapshot(snapshot), tolerance)
            if not stable:
                check["verified"] = False
                check["errors"].setdefault("reason", "unstable float64 reference")
            report["against_fp64"][label] = check
    return report


def main(argv=None):
    from .._execution import deterministic_argument, execution

    parser = argparse.ArgumentParser(prog="enerzyme diagnose", description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--only", help="named model (recipe backend for isolated rewrites)")
    sources.add_argument("--recipe", type=Path, help="standalone recipe or the FF01 pipeline in a Modelhub file")
    sources.add_argument("--config", type=Path, help="Modelhub YAML with the model to probe")
    parser.add_argument("--ff", help="force field ID in --config (default FF01)")
    parser.add_argument("--checkpoint", type=Path, help="load a tensor checkpoint")
    parser.add_argument("--weights", choices=("inference", "stored"), default="inference")
    sources.add_argument(
        "--mesh-side",
        type=int,
        help="PENNe periodic stress probe from enerzyme audit mesh",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--operation", help="isolated rewrite name or layer fusion rule")
    mode.add_argument(
        "--conditioning",
        action="store_true",
        help="measure FP64 response to one FP32 spacing",
    )
    parser.add_argument("--direction-seed", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--model-seed", type=int)
    parser.add_argument("--seed", type=int, default=25)
    data_source = parser.add_mutually_exclusive_group()
    data_source.add_argument("--atoms", type=int, default=12)
    data_source.add_argument("--dataset", type=Path, help="XYZ, extended XYZ, graph JSON or JSON Lines")
    parser.add_argument("--frame", type=int, help="zero-based dataset index (default 0)")
    parser.add_argument("--core-params", type=json.loads)
    parser.add_argument("--e3nn-codegen", choices=("default", "dual", "fx"))
    parser.add_argument(
        "--loss",
        default="joint",
        choices=("joint", "energy", "forces", "stress", "frozen"),
        help="joint checks only the combined backward. Use forces to isolate the force loss.",
    )
    deterministic_argument(parser)
    parser.add_argument(
        "--fp64-anchor",
        action="store_true",
        help="check both FP32 paths against the promoted original",
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-variants", type=int, default=16)
    parser.add_argument("--workspace-mib", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    with execution(args.deterministic, threads=1):
        return _run(parser, args)


def _run(parser, args):
    from enerzyme.certification.frames import frames
    from enerzyme.certification.inputs import _load_checkpoint, molecular_graph, tensor_digest
    from enerzyme.diagnostics.calibration import _baseline_pipeline, _transfer
    from enerzyme.models.presets import default_params

    stress = args.mesh_side is not None
    if args.ff and not args.config:
        parser.error("--ff requires --config")
    if args.frame is not None and not args.dataset:
        parser.error("--frame requires --dataset")
    if args.dataset and stress:
        parser.error("--mesh-side generates its own periodic structure")
    if args.weights == "stored" and not args.checkpoint:
        parser.error("--weights stored requires --checkpoint")
    if any(p and p.resolve() == args.out.resolve() for p in (args.recipe, args.config, args.checkpoint, args.dataset)):
        parser.error("The output must differ from the input files.")
    if stress and args.mesh_side < 2:
        parser.error("--mesh-side must be at least 2")
    if (
        args.core_params is not None or args.e3nn_codegen is not None
    ) and not args.only:
        parser.error("--core-params and --e3nn-codegen need --only")
    if args.conditioning and (args.dtype != "float32" or args.fp64_anchor):
        parser.error(
            "--conditioning needs --dtype float32 and already evaluates in FP64"
        )
    if args.fp64_anchor and args.dtype != "float32":
        parser.error("--fp64-anchor needs --dtype float32")
    if args.loss == "stress" and not stress:
        parser.error("--loss stress needs --mesh-side")
    if args.model_seed is None:
        args.model_seed = 47 if stress else 241
    dtype = getattr(torch, args.dtype)
    if stress:
        from enerzyme.diagnostics.audit.mesh import structure

        batch, xyz, cell, shifts = structure(args.mesh_side, args.device, dtype)
        batch.update(Ra=xyz, cell=cell, offsets=shifts @ cell)
        name, layers, params = "penne", None, None
    else:
        if args.dataset:
            args.frame, raw = next(frames(args.dataset, [args.frame or 0], False))
            graph = molecular_graph(raw)
        else:
            graph = make_batch(random_molecules(args.seed, [args.atoms]), dtype)
        batch = _transfer(graph, args.device, dtype)
        if args.only:
            name = args.only
            params, layers = default_params(name)
            params = (
                dict(params)
                if args.conditioning
                else dict(params, block_backend="recipe")
            )
            if args.e3nn_codegen:
                params["e3nn_codegen"] = args.e3nn_codegen
            layers = with_core_params(name, layers, args.core_params)
        else:
            name, layers, params = _baseline_pipeline(args)
    torch.manual_seed(args.model_seed)
    np.random.seed(args.model_seed)
    random.seed(args.model_seed)
    model = build(name, layers, params)
    if args.checkpoint:
        weights = _load_checkpoint(model, args.checkpoint, weights=args.weights, dtype=dtype)
        digest = tensor_digest([*model.named_parameters(), *model.named_buffers()])
    model.to(device=args.device, dtype=dtype)
    if args.loss == "frozen":
        model.eval().requires_grad_(False)
    else:
        model.train()
    data = batch if args.dataset else role_probe_inputs(model, batch)
    loss = args.loss if model.training else "joint"
    if args.conditioning:
        report = conditioning(
            model, data, direction_seed=args.direction_seed, stress=stress, loss=loss
        )
    else:
        report = diagnose(
            model,
            data,
            args.operation,
            repeats=args.repeats,
            max_variants=args.max_variants,
            workspace_mib=args.workspace_mib,
            stress=stress,
            fp64_anchor=args.fp64_anchor,
            loss=loss,
        )
    report.update(target=numerical_target(args.device), model=name, model_seed=args.model_seed)
    if args.checkpoint:
        report.update(weights=weights, tensors_sha256=digest)
    if args.config:
        report.update(config=args.config.name, ff=args.ff or "FF01")
    if stress:
        report.update(mesh_side=args.mesh_side)
    elif args.dataset:
        report.update(dataset=args.dataset.name, frame=args.frame, core_params=args.core_params)
    else:
        report.update(seed=args.seed, atoms=args.atoms, core_params=args.core_params)
    if args.e3nn_codegen:
        report.update(e3nn_codegen=args.e3nn_codegen)
    if args.recipe:
        report.update(recipe=str(args.recipe))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.conditioning:
        print(name, "gradient amplification", report["gradients"]["amplification"])
    else:
        print(args.operation, report["comparison"]["errors"])


if __name__ == "__main__":
    main()
