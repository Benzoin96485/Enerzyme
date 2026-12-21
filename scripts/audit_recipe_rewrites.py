"""Replay static FX and audit bounded algebraic searches without timing or installing them.

Run with python -m scripts.audit_recipe_rewrites --max-variants 128.
One static row per model, then a row for each distinct candidate. Truncation
means more candidates exist. A zero exit status covers only the rows emitted.
"""

import argparse
import csv
import gc
import sys

import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.fusion import plan_layers
from enerzyme.models.mp.fusion_cost import SEARCH_STRATEGIES
from enerzyme.models.mp.recipe import analyze_rewrites, build_recipe, explain_rewrites, load_recipe
from enerzyme.models.presets import available_architectures, default_params, get_architecture
from scripts.audit_recipe_contracts import CONFIG


def sources(family):
    if family == "named":
        for name in available_architectures():
            if name != "xpainn" and get_architecture(name).family not in {"recipe", "wrapper"}:
                yield name, None
    else:
        paths = CONFIG.glob("recipe_*.yaml") if family == "inline" else (CONFIG / "recipes").glob("*.yaml")
        for path in sorted(paths):
            if path.stem not in ("recipe_layers_example", "recipe_xpainn"):
                yield path.stem, path


def _build(name, path, family):
    torch.manual_seed(105)
    if family == "standalone":
        return build_recipe(load_recipe(path))
    if family == "named":
        params, layers = default_params(name)
        params["block_backend"] = "recipe"
        return build_model(name, layers, params, verbose=0)
    entry = load_recipe(path)["Modelhub"]["internal_FFs"]["FF01"]
    return build_model("recipe", entry.get("layers"), entry["build_params"], verbose=0)


def _row(family, name, proof, *, graph_id="", truncated=False):
    blocks = proof.get("blocks", {})
    problems = [f"{key} {v.get('reason', '')}" for key, v in blocks.items() if v["status"] != "certified"]
    frozen = {s["kind"] for b in blocks.values() for s in b.get("reverse", {}).get("frozen", ())}
    return dict(family=family, model=name, kind="candidate" if graph_id else "static", graph_id=graph_id,
                truncated=truncated, regions=len(blocks), fx=sum("fx" in b for b in blocks.values()),
                reverse=sum("reverse" in b for b in blocks.values()), frozen=" ".join(sorted(frozen)),
                transfers=" ".join(sorted(proof.get("layer_transfers", {}))),
                groups=len(proof.get("projection_groups", ())), laws=" ".join(sorted(proof.get("laws", {}))),
                status=proof["status"], reason=proof.get("reason", " | ".join(problems)))


def audit(family, limit, names=(), *, strategy=None):
    for name, path in sources(family):
        if names and name not in names:
            continue
        core = _build(name, path, family).eval()
        rng = torch.get_rng_state()
        keys = list(core.state_dict())
        proof = analyze_rewrites(core, layers=plan_layers(core))
        yield _row(family, name, proof)
        search = explain_rewrites(core, max_variants=limit, algebra=True, verify=True, search_strategy=strategy)
        for candidate in search["candidates"]:
            yield _row(family, name, candidate["preservation"], graph_id=candidate["graph_id"],
                       truncated=search["truncated"])
        if not torch.equal(rng, torch.get_rng_state()) or list(core.state_dict()) != keys:
            raise RuntimeError(f"Inspection changed RNG state or checkpoint keys for {name}")
        del core, search, proof
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("inline", "standalone", "named"))
    parser.add_argument("--max-variants", type=int, default=128)
    parser.add_argument("--search-strategy", choices=SEARCH_STRATEGIES,
                        help="Audit a second traversal at the same cap. Compare graph_id within family and model.")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    writer, failed = None, False
    for family in [args.family] if args.family else ("inline", "standalone", "named"):
        for row in audit(family, args.max_variants, args.names, strategy=args.search_strategy):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row))
                writer.writeheader()
            writer.writerow(row)
            failed |= row["status"] != "certified"
    if writer is None:
        parser.error("no matching models")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
