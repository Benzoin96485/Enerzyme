"""Run the recipe CLI's local continuity analysis over the shipped YAML examples."""

import argparse
from collections import Counter
import csv
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from enerzyme.models.mp.recipe.__main__ import _continuity_report
from enerzyme.models.mp.recipe.ir import load_model_document

ROOT = Path(__file__).resolve().parents[1]


def default_entry(spec):
    """Mirror the standalone recipe's default energy stack for a separate check."""
    from enerzyme.models.presets.recipe import default_layers

    return dict(
        architecture="recipe",
        layers=default_layers(spec),
        build_params=dict(
            dim_embedding=spec["channels"],
            num_rbf=spec["num_rbf"],
            max_Za=94,
            cutoff_sr=spec["cutoff"],
            recipe=spec,
        ),
    )


def catalog(order=1, *, suggest=False):
    options = SimpleNamespace(
        continuity_order=order,
        max_neighbors=None,
        reference=False,
        no_edge_fusion=False,
        cartesian=False,
        modelhub=False,
        suggest=suggest,
    )
    patterns = ("enerzyme/config/recipe_*.yaml", "enerzyme/config/recipes/*.yaml", "example/compiler/*.yaml")
    reports = {}
    for path in sorted(path for pattern in patterns for path in ROOT.glob(pattern)):
        spec, entry = load_model_document(path)
        report = _continuity_report(spec, entry, options)
        if entry is None and report.get("design", {}).get("input_contract"):
            # Keep the standalone result. An arbitrary user-supplied RBF may
            # have different support from the example's default embedding.
            report["default_pipeline"] = _continuity_report(spec, default_entry(spec), options)
        reports[str(path.relative_to(ROOT))] = report
        # Some pipelines contain large modules with cyclic references.
        gc.collect()
    return reports


def summary(path, report, prior):
    checks = report["checks"]
    counts = Counter(c["status"] for c in checks)
    example = next((c for c in checks if c["status"] == report["status"]), {})
    contract = report.get("design", {}).get("input_contract") or {}
    row = dict(
        configuration=path,
        order=report["order"],
        previous_status=prior.get("status", ""),
        status=report["status"],
        source=report["source"],
        candidate=report.get("design", {}).get("candidate") is not None,
        input_field=contract.get("field"),
        required_power=contract.get("min_power"),
        default_pipeline_status=report.get("default_pipeline", {}).get("status"),
    )
    for status in ("guarded", "risk", "unknown"):
        row[status + "_checks"] = counts[status]
    for status in ("risk", "unknown"):
        row[status + "_reasons"] = ", ".join(sorted({c["reason"] for c in checks if c["status"] == status}))
    row.update(
        example_graph=example.get("graph"),
        cutoff_A=example.get("cutoff"),
        block=example.get("block"),
        operator=example.get("operation"),
        leg=example.get("leg"),
        role=example.get("role"),
        example_path=" -> ".join(example.get("path", [])),
        unavailable_pipeline=report.get("unavailable_pipeline"),
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--order", choices=(0, 1, 2), type=int, default=1)
    parser.add_argument("--previous", type=Path, help="Optional JSON catalog at the same derivative order")
    parser.add_argument(
        "--suggest", action="store_true", help="include checked opt-in candidates in the JSON"
    )
    args = parser.parse_args()
    previous = json.loads(args.previous.read_text()) if args.previous else {}
    if any(item["order"] != args.order for item in previous.values()):
        parser.error("the previous catalog must use the same derivative order")
    torch.set_num_threads(1)
    reports = catalog(args.order, suggest=args.suggest)
    rows = [summary(k, v, previous.get(k, {})) for k, v in reports.items()]
    rows.sort(key=lambda r: r["previous_status"] == r["status"])
    args.folder.mkdir(parents=True, exist_ok=True)
    (args.folder / "topology-catalog.json").write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    with (args.folder / "topology-summary.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(dict(Counter(row["status"] for row in rows)))


if __name__ == "__main__":
    main()
