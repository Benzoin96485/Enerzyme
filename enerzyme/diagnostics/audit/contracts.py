"""Cross-reference the public recipe vocabulary with observed local contracts.

Run with enerzyme audit contracts [--cases cases.csv].
Count source declarations once, including reused sequences, and retain each
distinct local result across calls of a shared block. No model is built.
"""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

from enerzyme.models.mp.recipe import analyze_symmetry, load_recipe
from enerzyme.models.mp.recipe.derivatives import _contract, maximum_response
from enerzyme.models.mp.recipe.ir import _instructions, check_recipe
from enerzyme.models.mp.recipe.symmetry import ACTIONS, _source


CONFIG = Path(__file__).resolve().parents[2] / "config"


def vocabulary():
    definitions = json.loads((CONFIG / "recipes/recipe.schema.json").read_text())["$defs"]
    result = set()
    for part in ("instruction", "extended"):
        for entry in definitions[part]["oneOf"]:
            tag = entry["prefixItems"][1]
            result.update([tag["const"]] if "const" in tag else tag["enum"])
    return result


def programs():
    for path in sorted(CONFIG.glob("recipe_*.yaml")) + sorted((CONFIG / "recipes").glob("*.yaml")):
        if path.stem == "recipe_layers_example":
            continue  # Partial Modelhub section.
        spec = _source(load_recipe(path), "FF01")
        yield path, spec, check_recipe(spec)[1]


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _signature(spec, program, op):
    return _json(dict(
        schema=spec["schema"], kind=op.kind, literal=op.literal,
        inputs=[asdict(program.ports[k]) for k in op.inputs],
        aliases=[op.inputs.index(k) for k in op.inputs],
        outputs=[asdict(program.ports[k]) for k in op.outputs],
        sphere=asdict(program.sphere) if program.sphere else None,
        backend=spec.get("sphere_backend", "fused"), convention=spec["edge_convention"],
        **({"inverse_rescale": spec.get("inverse_rescale", "retained")}
           if op.kind == "rotate_inv" and spec.get("sphere_backend") == "quaternion" else {}),
    ))


def _outcome(node):
    issue = node.get("issue", {})
    ad = _contract(node)
    # Only the local obligations. Inherited failures have their own source
    # locations and must not be counted against every downstream operator.
    result = {a: issue["status"] if a in issue.get("actions", ()) else "certified" for a in ACTIONS}
    if ad and ad[0] == "detached_max":
        result["max_response"] = maximum_response(node)
    return dict(rule=node["rule"], **result, reason=issue.get("reason", ""),
                derivative=ad[0] if ad else "reviewed", derivative_reason=ad[1] if ad else "")


def audit(*, spherical_paths=None):
    """Return one summary row per public spelling and one witness per observed case."""
    names = vocabulary()
    counts = defaultdict(Counter)
    cases = defaultdict(dict)
    for path, spec, blocks in programs():
        category = ("standalone" if path.parent.name == "recipes" else
                    "external" if path.stem == "recipe_xpainn" else "inline")
        report = analyze_symmetry(spec)
        values = report["values"]
        traced = {}
        for name, program in blocks.items():
            calls = [i for i, block in enumerate(spec["schedule"]) if block == name]
            if not calls:
                raise ValueError(f"Untraced block {path}:{name}")
            lines = _instructions(spec["blocks"][name]["ops"], spec["schema"])
            for (position, line), op in zip(lines, program.ops, strict=True):
                spelling = line[1]
                if spelling not in names:
                    raise ValueError(f"Missing schema entry for {spelling} in {path}")
                counts[spelling][category] += 1
                signature = _signature(spec, program, op)
                for step in calls:
                    outcomes = [_outcome(values[f"{step}.{name}.{out}"]) for out in op.outputs]
                    key = signature, _json(outcomes)
                    if spherical_paths is not None:
                        for out in op.outputs:
                            traced[f"{step}.{name}.{out}"] = spelling, key
                    cases[spelling].setdefault(key, dict(
                        operation=spelling, file=str(path.relative_to(CONFIG)), step=step,
                        location=f"blocks.{name}.{position}", outputs=_json(op.outputs),
                        signature=signature, contracts=key[1],
                    ))

        if spherical_paths is not None:
            for key, site in report.get("spherical_quadrature", {}).items():
                path_keys = [*site["grid_values"], key]
                spherical_paths.append(dict(
                    file=str(path.relative_to(CONFIG)), projection=key, frame=site["frame"],
                    grid=_json(site["grid"]), integrand_band=site["integrand_band"],
                    exact_through=site["exact_through"], exact_actions=" ".join(site["exact_actions"]),
                    values=_json(path_keys), cases=[traced[k] for k in path_keys],
                ))

    summary, witnesses, numbers = [], [], {}
    for op in sorted(names):
        counter = Counter()
        for key, case in cases[op].items():
            witnesses.append(case)
            numbers[op, key] = len(witnesses)
            outcomes = json.loads(case["contracts"])
            statuses = {entry[a] for entry in outcomes for a in ACTIONS}
            # Unknown and violated can occur on different outputs of one op.
            counter["local_pass"] += statuses == {"certified"}
            for status in ("unknown", "violated", "conditional"):
                counter[status] += status in statuses
            ad = {o["derivative"] for o in outcomes}
            counter["ad_reviewed" if ad == {"reviewed"} else
                    "ad_unknown" if "unreviewed" in ad else "ad_conditional"] += 1
        summary.append(dict(
            operation=op, inline_rows=counts[op]["inline"], standalone_rows=counts[op]["standalone"],
            external_rows=counts[op]["external"], cases=len(cases[op]),
            local_pass=counter["local_pass"], unknown=counter["unknown"], violated=counter["violated"],
            conditional=counter["conditional"], ad_reviewed=counter["ad_reviewed"],
            ad_conditional=counter["ad_conditional"], ad_unknown=counter["ad_unknown"],
        ))
    if spherical_paths is not None:
        for row in spherical_paths:
            row["cases"] = _json([numbers[k] for k in row["cases"]])
    return summary, witnesses


def _write(handle, rows):
    writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="enerzyme audit contracts", description=__doc__)
    parser.add_argument("--cases", type=Path, help="Save normalized signatures and per-output obligations.")
    parser.add_argument("--spherical-paths", type=Path,
                        help="Map every grid value to its 1-based --cases row at each complete projection.")
    args = parser.parse_args(argv)
    paths = [] if args.spherical_paths else None
    summary, cases = audit(spherical_paths=paths)
    _write(sys.stdout, summary)
    if args.cases:
        with args.cases.open("w", newline="", encoding="utf8") as handle:
            _write(handle, cases)
    if args.spherical_paths:
        with args.spherical_paths.open("w", newline="", encoding="utf8") as handle:
            _write(handle, paths)


if __name__ == "__main__":
    main()
