"""Enumerate autocast placements on a fixed checkpoint, including force-loss derivatives."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from itertools import combinations
import json
from math import comb
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils._pytree import tree_map

from .backend import environment
from .compare import metrics, ordered_parameters, run_step
from .ethanol import TRAIN, VALIDATION, batch, digest, load
from .validation import predictions, rotations

REGIONS = ("outside", "seed", "first", "second", "readout")
FRAMES = ("wigner", "order")
COORDINATE = ("coordinate",)


def regions(frames, coordinate):
    return REGIONS + (FRAMES if frames else ()) + (COORDINATE if coordinate else ())


def subsets(names):
    for k in range(len(names)+1):
        yield from combinations(names, k)


def marginal_costs(values, names=REGIONS):
    """Average marginal change over all region orders (exact Shapley sum)."""
    if set(values) != {frozenset(s) for s in subsets(names)}:
        raise ValueError("Expected every subset exactly once.")
    costs = {}
    for name in names:
        others = [k for k in names if k != name]
        costs[name] = sum((values[frozenset(s) | {name}] - values[frozenset(s)])
                          / (len(names)*comb(len(others), len(s))) for s in subsets(others))
    return costs


def _float(t):
    return t.float() if torch.is_tensor(t) and t.dtype in (torch.float16, torch.bfloat16) else t


@contextmanager
def placement(model, active, device="cuda", *, frames=False, coordinate=False):
    """Switch the FX calls and dense head independently. Leave module state unchanged."""
    names = regions(frames, coordinate)
    if len(model.blocks) != 3 or any(b.radial is not None for b in model.blocks) or set(active)-set(names):
        raise ValueError("Expected a seed, two inline interaction graphs and known precision regions.")
    targets = [b.fn for b in model.blocks] + [model.post_sequence[0].head]
    if len(set(targets)) != len(targets):
        raise ValueError("A shared target needs a call-site policy.")
    calls = Counter()

    def wrap(fn, name):
        def execute(*args, **kwargs):
            calls[name] += 1
            enabled = name in active
            if not enabled and name != "coordinate":
                args, kwargs = tree_map(_float, (args, kwargs))
            with torch.autocast(device, dtype=torch.float16, enabled=enabled):
                return fn(*args, **kwargs)
        return execute

    with ExitStack() as stack:
        for name, module in zip(REGIONS[1:], targets, strict=True):
            stack.enter_context(patch.object(module, "forward", wrap(module.forward, name)))
        if frames:
            request, = model.requires.rotations
            backend = request.backend
            if backend.cartesian is not None or backend.use_rotation_mask:
                raise ValueError("Expected the unmasked JD rotation path.")
            for name, attr in zip(FRAMES, ("_rotation_to_wigner_matrix", "project"), strict=True):
                stack.enter_context(patch.object(backend, attr, wrap(getattr(backend, attr), name)))
        if coordinate:
            force = model.post_sequence[-1]
            # Deliberately re-enable autocast *inside* the normal guard
            # to measure the effect of the historic nested VJP.
            attr = "_coordinate_vjp"
            stack.enter_context(patch.object(force, attr, wrap(getattr(force, attr), "coordinate")))
        yield calls


def policies(names, repeats):
    """With repeats, include uninstrumented runs alongside the same wrapped endpoints."""
    if not repeats:
        for active in subsets(names):
            yield active, False, 0
        return
    if repeats < 0 or names not in (REGIONS + FRAMES, REGIONS + FRAMES + COORDINATE):
        raise ValueError("Use --frames and a positive repeat count.")
    for index in range(repeats):
        yield (), True, index
        yield tuple(s for s in names if s != "coordinate"), True, index
        for active in ((), names, ("wigner",), ("order",), ("outside",),
                       tuple(s for s in names if s != "wigner"), REGIONS, REGIONS[1:]):
            yield active, False, index
        if "coordinate" in names:
            yield COORDINATE, False, index
            yield REGIONS + FRAMES, False, index


def measure(data, model, size, count, *, frames=False, coordinate=False, repeats=0):
    if not (0 < size <= VALIDATION and count > 0):
        raise ValueError("Expected at least one validation frame and rotation.")
    ids = list(range(TRAIN, TRAIN+size))
    original, _ = batch(data, ids)
    device = torch.device("cuda")
    inputs, labels = batch(data, ids, device, torch.float32)
    model = model.to(device, torch.float32)
    params = ordered_parameters(model, "optimized")
    qs = list(rotations(count))
    scale = data["scale"]

    def training(amp):
        model.train()
        out = run_step(model, params, inputs, labels, True, autocast=amp)
        model.eval()
        return out

    # Include uninstrumented endpoints to reveal changes from wrapping or repeats.
    controls = {flag: training(flag) for flag in (False, True)}
    names = regions(frames, coordinate)
    for active, raw, repeat in policies(names, repeats):
        outer = "outside" in active
        scope = nullcontext() if raw else placement(model, active, frames=frames, coordinate=coordinate)
        with scope as calls:
            values = training(outer)
            e, f = predictions(model, original, scale, autocast=outer)
            pairs = [predictions(model, original, scale, q, autocast=outer) for q in qs]
            if not raw and calls != Counter(dict.fromkeys(names[1:], count+2)):
                raise ValueError(f"Execution bypassed the requested precision boundaries: {calls}")
        de = torch.stack([ee - e for ee, _ in pairs])
        df = torch.stack([ff - f for _, ff in pairs]).flatten(2).norm(dim=2)
        result = dict(active=active, E_rotation_mse=float(de.square().mean()), Fa_rotation_mse=float(df.square().mean()),
                      E_max=float(de.abs().max()), Fa_max=float(df.max()),
                      training_vs_fp32=metrics(controls[False], values, scale))
        if repeats:
            result.update(uninstrumented=raw, repeat=repeat)
        if set(active) >= set(names)-set(COORDINATE):
            result["training_vs_amp"] = metrics(controls[True], values, scale)
        yield result


def attribution(records, names=REGIONS):
    results = {}
    for key in ("E_rotation_mse", "Fa_rotation_mse", "grad_force_loss", "grad_joint"):
        def cost(r):
            if key in r:
                return r[key]
            delta = r["training_vs_fp32"][key]
            return delta["norm"]**2 / delta["count"]
        values = {frozenset(r["active"]): cost(r) for r in records}
        if len(values) != len(records):
            raise ValueError("Repeated precision policy.")
        results[key] = dict(marginal=marginal_costs(values, names), base=values[frozenset()], full=values[frozenset(names)])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--size", type=int, default=12)
    parser.add_argument("--rotations", type=int, default=16)
    parser.add_argument("--frames", action="store_true", help="Separate JD construction and order projection.")
    parser.add_argument("--coordinate", action="store_true", help="Also test re-enabling autocast inside the VJP.")
    parser.add_argument("--controls", type=int, default=0, help="Repeat selected policies and unwrapped endpoints.")
    parser.add_argument("--deterministic", action="store_true", help="Require PyTorch deterministic algorithms.")
    args = parser.parse_args()
    if args.controls < 0 or (args.controls and not args.frames):
        parser.error("Use --controls with a positive count and --frames.")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    data, model = load(args.data, args.checkpoint)
    rows = []
    for row in measure(data, model, args.size, args.rotations, frames=args.frames,
                       coordinate=args.coordinate, repeats=args.controls):
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    print(json.dumps(dict(environment=environment(torch.device("cuda")), checkpoint=digest(args.checkpoint),
                          indices=data["ids"][TRAIN:TRAIN+args.size].tolist(), rotations=args.rotations,
                          deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                          attribution=None if args.controls else attribution(rows, regions(args.frames, args.coordinate))),
                     allow_nan=False))


if __name__ == "__main__":
    main()
