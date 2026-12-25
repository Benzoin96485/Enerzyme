"""Compare bounded recipe searches on identical named Core programs.

Run enerzyme audit search et equiformer_v2 --out search.json.
Omit the names for all bound presets. Counts describe legal graph proposals,
before workload guards, derivative checks or timing.
"""

import argparse
from collections import Counter
import gc
import json
from pathlib import Path

from enerzyme.models.mp.fusion_cost import SEARCH_STRATEGIES, variant_limit
from enerzyme.models.mp.recipe import explain_rewrites
from enerzyme.models.mp.recipe.bind import BINDINGS
from enerzyme.models.presets import default_params, get_architecture
from enerzyme.diagnostics.harness import build


def coverage(candidates):
    """Count each (output, rule) once, regardless of the edit path."""
    sites = set()
    jointly = Counter()
    families = set()
    for graph in candidates:
        sites.update(graph["sites"])
        counts = Counter(graph["operations"])
        jointly |= counts  # Per-rule maximum in any single graph.
        families.add(frozenset(counts))
    return dict(
        graphs=len(candidates),
        rules=len(jointly),
        site_rules=len(sites),
        joint_sites=sum(jointly.values()),
        rule_sets=len(families),
    )


def compare(model, budgets):
    """Measure both prefixes and check graph identities whenever enumeration finishes."""
    searches = {
        strategy: explain_rewrites(model, algebra=True, max_variants=max(budgets), search_strategy=strategy)
        for strategy in SEARCH_STRATEGIES
    }
    original = searches["breadth_first"]
    for strategy, search in searches.items():
        ids = [g["graph_id"] for g in search["candidates"]]
        if len(ids) != len(set(ids)) or search["reference"]["graph_id"] in ids:
            raise ValueError(f"duplicate or reference graph in {strategy}")
        if search["reference"] != original["reference"] or search["truncated"] != original["truncated"]:
            raise ValueError(f"inconsistent reference or truncation in {strategy}")
        if not search["truncated"] and set(ids) != {g["graph_id"] for g in original["candidates"]}:
            raise ValueError(f"complete graph set changed in {strategy}")
    return {
        budget: {strategy: coverage(search["candidates"][:budget]) for strategy, search in searches.items()}
        for budget in budgets
    }, original["truncated"]


def audit(names, budgets):
    budgets = sorted({variant_limit(value) for value in budgets})
    summary = {n: {s: Counter() for s in SEARCH_STRATEGIES} for n in budgets}
    changed = {n: {} for n in budgets}
    truncated, unavailable = [], {}
    for name in sorted(names):
        try:
            params, layers = default_params(name)
            model = build(name, layers, dict(params, block_backend="recipe"))
        except ImportError as error:
            unavailable[name] = str(error)
            continue
        rows, clipped = compare(model, budgets)
        if clipped:
            truncated.append(name)
        for n, by_strategy in rows.items():
            for strategy, counts in by_strategy.items():
                summary[n][strategy].update(counts)
            if by_strategy["coverage"] != by_strategy["breadth_first"]:
                changed[n][name] = by_strategy
        del model
        gc.collect()
    return dict(
        presets=len(names) - len(unavailable), unavailable=unavailable, budgets=budgets,
        truncated_at_maximum=truncated, totals=summary, changed=changed,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="enerzyme audit search", description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--budgets", nargs="+", type=int, default=[4, 8, 16, 128])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    names = {get_architecture(n).name for n in args.names} or BINDINGS
    if not names <= BINDINGS:
        parser.error(f"unbound presets {sorted(names - BINDINGS)}")
    report = audit(names, args.budgets)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "changed"}, indent=2))


if __name__ == "__main__":
    main()
