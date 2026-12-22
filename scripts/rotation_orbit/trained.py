"""Fixed-geometry rotation certificates on held-out rMD17 development frames."""

import argparse
import json
import time
from pathlib import Path

import torch
from flint import arb, ctx

from enerzyme.certification._orbit.compiled import evaluate
from enerzyme.certification._orbit.proof import grid_bounds, max_response, radii, upward

from .__main__ import probe, tables
from .ethanol import TRAIN, VALIDATION, batch, digest, load, recipe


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
    parser.add_argument("--checkpoint", type=Path, help="Omit only for the matching initialization control.")
    parser.add_argument("--validation", type=int, nargs="+", default=[0])
    parser.add_argument("--table", choices=("stored", "fp64"), default="stored")
    parser.add_argument("--rotations", type=int, default=64)
    parser.add_argument("--bits", type=int, default=256)
    parser.add_argument("--max-response", action="store_true")
    args = parser.parse_args()
    if args.rotations < 1 or args.bits < 160 or not all(0 <= i < VALIDATION for i in args.validation):
        parser.error("Expected positive rotations, at least 160 bits and validation offsets in [0, 50).")
    torch.set_num_threads(1)
    if args.checkpoint:
        data, model = load(args.data, args.checkpoint)
    else:
        data, model = torch.load(args.data, map_location="cpu", weights_only=True), recipe()
    if args.table == "fp64":
        tables(model, True)
    with ctx.workprec(args.bits):
        for offset in args.validation:
            i = TRAIN + offset
            inputs, _ = batch(data, [i])
            row = certificate(model, inputs, data["scale"], rotations=args.rotations, response=args.max_response)
            row.update(data=digest(args.data), checkpoint=digest(args.checkpoint) if args.checkpoint else None,
                       validation=offset, index=int(data["ids"][i]), original_index=int(data["old_indices"][i]),
                       bits=args.bits, table=args.table, scale=data["scale"])
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
