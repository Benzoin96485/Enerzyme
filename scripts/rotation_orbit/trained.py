"""Fixed-geometry rotation certificates on held-out rMD17 development frames."""

import argparse
import json
import time
from pathlib import Path

import torch
from flint import arb, ctx

from enerzyme import rebuild_precision_tables
from enerzyme.certification._orbit.compiled import evaluate
from enerzyme.certification._orbit.proof import grid_bounds, max_response, radii, upward

from .__main__ import probe
from .ethanol import RECIPES, TRAIN, VALIDATION, batch, digest, forward, load, recipe


def certificate(model, inputs, scale, *, rotations, response=False):
    """Return real bounds and separately labelled PyTorch observations."""
    stages = {}

    def record(call, block, step, key, rows):
        if step.rule in ("add", "normalized_scores", "graph_attention", "s2_swiglu", "gated_grid"):
            stages[f"{call}.{block}.{key}"] = dict(rule=step.rule, **radii(rows))

    start = time.perf_counter()
    result = evaluate(model, inputs, record, trace=True)
    proof = grid_bounds(result, scale)
    seconds = time.perf_counter() - start
    force = -torch.tensor(result.j.astype(float).reshape(inputs["Ra"].shape))
    center = float(result.v[0]), force
    measurements = probe(model, inputs, center, rotations)
    bound = dict(E=proof["value"], Fa=proof["jacobian"])
    sample = dict(E=scale * measurements["max_energy"], Fa=scale * measurements["max_force"])
    row = dict(real_bound=bound, output_proof=proof, observed=sample, seconds=seconds, normalized_stages=stages,
               centered_energy=scale*measurements["energy"], force_norm=scale*measurements["force_norm"],
               rotations=rotations, observation_within_bound={k: sample[k] <= bound[k] for k in bound})
    if response:
        row["normalized_response"] = max_response(model, inputs, result)
        row["normalized_response"]["executed_rotation"] = upward(arb(bound["Fa"])/arb(scale))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--recipe", choices=RECIPES, default="v3")
    parser.add_argument("--checkpoint", type=Path, help="Omit only for the matching initialization control.")
    parser.add_argument("--validation", type=int, nargs="+", default=[0])
    parser.add_argument("--table", choices=("stored", "fp64"), default="stored")
    parser.add_argument("--quadrature-order", type=int, help="minimum grid order with --table fp64")
    parser.add_argument("--rotations", type=int, default=64)
    parser.add_argument("--bits", type=int, default=256)
    parser.add_argument("--max-response", action="store_true")
    args = parser.parse_args()
    if args.rotations < 1 or args.bits < 160 or not all(0 <= i < VALIDATION for i in args.validation):
        parser.error("Expected positive rotations, at least 160 bits and validation offsets in [0, 50).")
    if args.quadrature_order is not None and (args.table != "fp64" or args.quadrature_order < 1):
        parser.error("A positive --quadrature-order requires --table fp64.")
    torch.set_num_threads(1)
    if args.checkpoint:
        data, original = load(args.data, args.checkpoint, family=args.recipe)
    else:
        data = torch.load(args.data, map_location="cpu", weights_only=True)
        original = recipe(family=args.recipe)
    model, changes = original, None
    if args.table == "fp64":
        model, changes = rebuild_precision_tables(original, quadrature_order=args.quadrature_order)
        if changes["unmatched"]:
            raise ValueError("Unexpected grid values in the development checkpoint.")
    with ctx.workprec(args.bits):
        for offset in args.validation:
            i = TRAIN + offset
            inputs, _ = batch(data, [i])
            row = certificate(model, inputs, data["scale"], rotations=args.rotations, response=args.max_response)
            row.update(family=args.recipe, config=digest(RECIPES[args.recipe]),
                       data=digest(args.data), checkpoint=digest(args.checkpoint) if args.checkpoint else None,
                       validation=offset, index=int(data["ids"][i]), original_index=int(data["old_indices"][i]),
                       bits=args.bits, table=args.table, scale=data["scale"])
            if changes is not None:
                before, after = forward(original, inputs), forward(model, inputs)
                row.update(tables=changes, quadrature_order=args.quadrature_order,
                           identity_change={k: data["scale"]*(after[k]-before[k]).detach().norm().item()
                                            for k in ("E", "Fa")})
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
