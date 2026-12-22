"""Replay static FX and audit bounded algebraic searches without timing or installing them.

Run with enerzyme audit rewrites --max-variants 128.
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
from enerzyme.models.mp.recipe import analyze_rewrites, analyze_search_space, build_recipe, explain_rewrites, load_recipe
from enerzyme.models.presets import available_architectures, default_params, get_architecture
from enerzyme.diagnostics.audit.contracts import CONFIG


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


def two_steps(core, layers):
    """Traverse two BFS levels from both production endpoints, including grouped edits."""
    from enerzyme.models.mp.recipe.preservation import verify_alternatives
    from enerzyme.models.mp.recipe.search import _endpoints, search_inputs

    _, programs, edges = search_inputs(core)
    projections = bool(layers.projections) and not layers.boundary_projection
    reference, default = _endpoints(programs, edges, projections)
    start = reference.identity()
    seen = {start: reference}
    paths = {}
    if default.sites:
        key = default.identity()
        seen[key] = default
        paths[key] = (0, "", default.sites)
    level = list(seen.items())
    for depth in (1, 2):
        following = []
        for parent_id, parent in level:
            for child in parent.successors(edges, projections, True, root=depth == 1):
                key = child.identity()
                if key in seen:
                    continue
                seen[key] = child
                paths[key] = (depth, parent_id, child.sites[len(parent.sites):])
                following.append((key, child))
        level = following
    witness = next((key for _, parent in level for child in parent.successors(edges, projections, True)
                    if (key := child.identity()) not in seen), "")
    del seen[start]
    proofs = verify_alternatives(reference, list(seen.values()), core=core, layers=layers)
    for key, proof in zip(seen, proofs, strict=True):
        depth, parent, edits = paths[key]
        yield dict(graph_id=key, preservation=proof, depth=depth, parent=parent,
                   edits=" ".join(f"{s}:{r}" for s, r in edits), open_witness=witness)


def audit_closure(family, names, limit, count=False):
    for name, path in sources(family):
        if names and name not in names:
            continue
        core = _build(name, path, family).eval()
        rng, keys = torch.get_rng_state(), list(core.state_dict())
        proof = analyze_search_space(core, max_states_per_block=limit, count_reachable=count)
        blocks = proof["blocks"]
        result = dict(blocks=len(blocks), states=sum(b["states"] for b in blocks.values()),
                      reverse=sum(b["reverse"] for b in blocks.values()), projection=proof["projection"],
                      grouped=sum(b["grouped"] for b in blocks.values()),
                      capped=" ".join(k for k, b in blocks.items() if b["capped"]),
                      lower=proof["lower"], upper=proof["upper"], status=proof["status"], reason=proof["reason"])
        if count:
            info = proof["reachable"]
            result.update(reachable=info.get("graphs"), products=info.get("products"),
                          count_status=info["status"], count_reason=info.get("reason", ""))
        if not torch.equal(rng, torch.get_rng_state()) or list(core.state_dict()) != keys:
            raise RuntimeError(f"Inspection changed RNG state or checkpoint keys for {name}")
        yield dict(family=family, model=name, **result)
        del core
        gc.collect()


def audit(family, limit, names=(), *, strategy=None, pairs=False):
    for name, path in sources(family):
        if names and name not in names:
            continue
        core = _build(name, path, family).eval()
        rng = torch.get_rng_state()
        keys = list(core.state_dict())
        layers = plan_layers(core)
        proof = analyze_rewrites(core, layers=layers)
        static = _row(family, name, proof)
        if pairs:
            yield dict(static, depth="", parent="", edits="", open_witness="")
            for candidate in two_steps(core, layers):
                row = _row(family, name, candidate.pop("preservation"), graph_id=candidate.pop("graph_id"),
                           truncated=bool(candidate["open_witness"]))
                yield {**row, **candidate}
        else:
            yield static
            search = explain_rewrites(core, max_variants=limit, algebra=True, verify=True, search_strategy=strategy)
            for candidate in search["candidates"]:
                yield _row(family, name, candidate["preservation"], graph_id=candidate["graph_id"],
                           truncated=search["truncated"])
            del search
        if not torch.equal(rng, torch.get_rng_state()) or list(core.state_dict()) != keys:
            raise RuntimeError(f"Inspection changed RNG state or checkpoint keys for {name}")
        del core, proof
        gc.collect()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="enerzyme audit rewrites", description=__doc__)
    parser.add_argument("--family", choices=("inline", "standalone", "named"))
    parser.add_argument("--max-variants", type=int, help="candidate cap (default 128)")
    parser.add_argument("--two-steps", action="store_true",
                        help="audit two breadth-first levels without a candidate cap, then probe the frontier")
    parser.add_argument("--block-closure", type=int, metavar="MAX_STATES",
                        help="check a superset of all rewrites using at most MAX_STATES per block")
    parser.add_argument("--count-reachable", action="store_true",
                        help="count graph identities across synchronized rewrite paths with --block-closure")
    parser.add_argument("--search-strategy", choices=SEARCH_STRATEGIES,
                        help="Audit a second traversal at the same cap. Compare graph_id within family and model.")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args(argv)
    if args.count_reachable and args.block_closure is None:
        parser.error("--count-reachable requires --block-closure")
    if args.block_closure is not None and (args.block_closure < 1 or args.two_steps or args.max_variants is not None
                                           or args.search_strategy is not None):
        parser.error("--block-closure takes a positive per-block budget and no other traversal options")
    if args.two_steps and (args.max_variants is not None or args.search_strategy is not None):
        parser.error("--two-steps has its own depth budget and traversal")
    torch.set_num_threads(1)
    writer, failed = None, False
    for family in [args.family] if args.family else ("inline", "standalone", "named"):
        limit = 128 if args.max_variants is None else args.max_variants
        rows = (audit_closure(family, args.names, args.block_closure, args.count_reachable)
                if args.block_closure is not None else
                audit(family, limit, args.names, strategy=args.search_strategy, pairs=args.two_steps))
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row))
                writer.writeheader()
            writer.writerow(row)
            failed |= row["status"] != "certified" or row.get("count_status") == "unknown"
    if writer is None:
        parser.error("no matching models")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
