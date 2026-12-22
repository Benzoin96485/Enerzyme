"""Separate edge-local and world quadrature errors with identical learned tensors."""

import argparse
import json
import time
from pathlib import Path

import torch
from flint import ctx

from enerzyme.certification._orbit.proof import compiled_reference
from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import check_recipe, load_recipe
from enerzyme.models.mp.recipe.ir import modelhub_entry

from .__main__ import CONFIG, build_recipe_model, example, probe
from .ethanol import digest, forward

V2 = CONFIG.with_name("recipe_equiformer_v2.yaml")


def variant(path, source, *, local=None, world=None, precise=False):
    """Edit paired transforms in source order while preserving learned state."""
    entry = modelhub_entry(load_recipe(path))
    params = entry["build_params"]
    spec = params["recipe"]
    _, programs = check_recipe(source.recipe_spec)
    changes = {}

    def visit(lines, ports):
        for line in lines:
            if isinstance(line, dict):
                visit(line["sequence"], ports)
            elif line[1] == "s2_grid":
                is_local = ports[line[2]].irrep == "local"
                size = local if is_local else world
                # YAML aliases may provide the same mapping for multiple sites.
                options = dict(line[3])
                if size is not None:
                    options["resolution"] = [size, size+1]
                if precise:
                    options["table_dtype"] = "float64"
                if id(line) in changes and changes[id(line)] != options:
                    raise ValueError("An aliased grid has incompatible requested changes.")
                changes[id(line)] = options
                line[3] = options

    for name, body in spec["blocks"].items():
        visit(body["ops"], programs[name].ports)
    if not changes:
        raise ValueError("Expected explicit spherical grids.")
    with torch.random.fork_rng(devices=[]):
        model = build_model("recipe", entry["layers"], params, verbose=0).double().eval()
    model.load_state_dict(source.state_dict(), strict=True)
    return model


def check(model, data, count, *, response=False):
    stages, shift = {}, {} if response else None
    start = time.perf_counter()
    center = compiled_reference(model, data, stages, response=shift)
    elapsed = time.perf_counter()-start
    measured = probe(model, data, center, count)
    return dict(seconds=elapsed, bounds=stages, probe=measured, max_response=shift)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=V2)
    parser.add_argument("--case", choices=("molecule", "image"), default="molecule")
    parser.add_argument("--local", type=int)
    parser.add_argument("--world", type=int)
    parser.add_argument("--fp64-tables", action="store_true")
    parser.add_argument("--rotations", type=int, default=64)
    parser.add_argument("--bits", type=int, default=192)
    parser.add_argument("--max-response", action="store_true")
    args = parser.parse_args()
    if args.rotations < 1 or args.bits < 160:
        parser.error("Expected positive rotations and at least 160 bits.")
    torch.set_num_threads(1)
    source = build_recipe_model(args.recipe)
    model = variant(args.recipe, source, local=args.local, world=args.world, precise=args.fp64_tables)
    data = example(args.case)
    with ctx.workprec(args.bits):
        report = check(model, data, args.rotations, response=args.max_response)
    original, candidate = forward(source, data), forward(model, data)
    shift = {key: float((original[key]-candidate[key]).detach().norm()) for key in ("E", "Fa")}
    report.update(case=args.case, local=args.local, world=args.world, fp64_tables=args.fp64_tables,
                  bits=args.bits, recipe=digest(args.recipe), change=shift, torch=str(torch.__version__))
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
