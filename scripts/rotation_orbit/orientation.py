"""Search for numerical witnesses on a single rotational orbit. No upper bound."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from flint import ctx

from enerzyme.certification._orbit.proof import enclose
from enerzyme.certification._witness import search

from .__main__ import build_recipe_model, example
from .directions import EFA, add_site_option, excite, variant
from .ethanol import TRAIN, VALIDATION, batch, digest, load
from .resolution import V2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("v2", "efa", "v3"))
    p.add_argument("--case", choices=("molecule", "image"), default="molecule")
    p.add_argument("--directions", type=int, default=26)
    p.add_argument("--residual", type=float, default=.01)
    add_site_option(p)
    p.add_argument("--ethanol", type=Path, nargs=2, metavar=("DATA", "CHECKPOINT"))
    p.add_argument("--validation", type=int, help="Ethanol validation offset for V3 (default 0)")
    p.add_argument("--rotations", type=int, default=2048)
    p.add_argument("--steps", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--replay", type=Path, help="Reuse a saved search for the same model and graph.")
    p.add_argument("--enclose", choices=("energy", "force", "both"))
    p.add_argument("--bits", type=int, default=192)
    args = p.parse_args()
    if args.residual_site is not None and args.model != "efa":
        p.error("--residual-site requires EFA.")
    if args.validation is not None and (args.model != "v3" or not 0 <= args.validation < VALIDATION):
        p.error(f"--validation requires V3 and an offset in [0, {VALIDATION}).")
    torch.set_num_threads(1)
    meta = dict(model=args.model, case=args.case, torch=str(torch.__version__))
    if args.model == "v3":
        if not args.ethanol or args.case != "molecule":
            p.error("V3 requires --ethanol DATA CHECKPOINT and the molecular case.")
        dataset, model = load(*args.ethanol)
        offset = args.validation or 0
        data, _ = batch(dataset, [TRAIN + offset])
        meta.update(case=f"validation-{offset}", data=digest(args.ethanol[0]), checkpoint=digest(args.ethanol[1]),
                    scale=float(dataset["scale"]))
    else:
        data = example(args.case)
        path = EFA if args.model == "efa" else V2
        meta.update(recipe=digest(path))
        model = build_recipe_model(path)
        if args.model == "efa":
            excite(model, args.residual, site=args.residual_site)
            model = variant(model, args.directions)
            meta.update(residual=args.residual, residual_site=args.residual_site, directions=args.directions)
    model.eval()
    if args.replay:
        saved = json.loads(args.replay.read_text())
        if any(saved.get(k) != v for k, v in meta.items()):
            p.error("Replay model or input metadata mismatch.")
        for key in ("energy_search", "force_search"):
            poses = saved[key]["poses"]
            if np.shape(poses) != (2, 3, 3) or not np.isfinite(poses).all():
                p.error("Expected a finite pair of poses.")
            meta[key] = dict(poses=poses)
        meta.update(replay=digest(args.replay))
    else:
        meta.update(search(model, data, args.rotations, args.steps, args.batch_size))
    if args.enclose:
        if args.bits < 160:
            p.error("Use at least 160 bits.")
        meta.update(bits=args.bits)
        with ctx.workprec(args.bits):
            for key in ("energy", "force"):
                if args.enclose in (key, "both"):
                    row = meta[key+"_search"]
                    row["interval"] = enclose(model, data, row["poses"])
    print(json.dumps(meta, allow_nan=False))


if __name__ == "__main__":
    main()
