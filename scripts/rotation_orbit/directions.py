"""Probe fixed directional rules with a controlled nonzero residual path."""

import argparse
import json
import math

from flint import ctx
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import check_recipe, load_recipe
from enerzyme.models.mp.recipe.ir import modelhub_entry
from .__main__ import CONFIG, build_recipe_model, example
from .ethanol import digest, forward
from .resolution import check

EFA = CONFIG.with_name("recipe_efa.yaml")


def add_site_option(parser):
    parser.add_argument("--residual-site", type=int, choices=(0, 1),
                        help="Activate only this EFA exit in order of first use (default both).")


@torch.no_grad()
def excite(model, scale, *, site=None):
    """Set the selected fresh residual exits to scale times identity."""
    if not math.isfinite(scale):
        raise ValueError("Expected a finite residual scale.")
    _, programs = check_recipe(model.recipe_spec)
    exits = []
    for block, program in zip(model.blocks, programs.values(), strict=True):
        for op in program.ops:
            if op.kind == "zero_linear":
                layer = getattr(block.fn, "op_" + op.name.lstrip("_"))
                if (layer.in_features != layer.out_features or layer.weight.count_nonzero()
                        or layer.bias.count_nonzero()):
                    raise ValueError("Expected a fresh square zero-initialized exit.")
                exits.append(layer)
    if len(exits) != 2 or exits[0].weight is exits[1].weight:
        raise ValueError("Expected two nonlocal residual exits.")
    if site is not None and (type(site) is not int or site not in (0, 1)):
        raise ValueError("Expected residual site 0 or 1.")
    for i, layer in enumerate(exits):
        if site is None or site == i:
            torch.nn.init.eye_(layer.weight).mul_(scale)


def variant(source, directions):
    entry = modelhub_entry(load_recipe(EFA))
    params = entry["build_params"]
    for block in params["recipe"]["blocks"].values():
        for line in block["ops"]:
            if line[1] == "euclidean_attention":
                line[-1]["lebedev_num"] = directions
    with torch.random.fork_rng(devices=[]):
        model = build_model("recipe", entry["layers"], params, verbose=0).double().eval()
    model.load_state_dict(source.state_dict(), strict=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("molecule", "image"), default="molecule")
    parser.add_argument("--directions", type=int, default=146)
    parser.add_argument("--residual", type=float, default=0.)
    add_site_option(parser)
    parser.add_argument("--rotations", type=int, default=64)
    parser.add_argument("--bits", type=int, default=192)
    args = parser.parse_args()
    if args.rotations < 1 or args.bits < 160:
        parser.error("Expected positive rotations and at least 160 bits.")
    torch.set_num_threads(1)
    source = build_recipe_model(EFA)
    excite(source, args.residual, site=args.residual_site)
    model = variant(source, args.directions)
    data = example(args.case)
    with ctx.workprec(args.bits):
        report = check(model, data, args.rotations)
    original, candidate = forward(source, data), forward(model, data)
    shift = {key: float((original[key]-candidate[key]).detach().norm()) for key in ("E", "Fa")}
    report.update(case=args.case, directions=args.directions, residual=args.residual, bits=args.bits,
                  residual_site=args.residual_site, recipe=digest(EFA), change=shift, torch=str(torch.__version__))
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
