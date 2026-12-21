"""Report source, coordinate derivative and static IR evidence for native presets."""

import argparse
import csv
import gc
import sys

import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import analyze_rewrites, analyze_symmetry, require_symmetry
from enerzyme.models.mp.recipe.symmetry import ACTIONS
from enerzyme.models.presets import available_architectures, default_params, get_architecture


def classify(report):
    if not {"E", "Fa"} <= report["outputs"].keys():
        return "unsupported", report.get("unsupported", "Missing E or Fa")
    for group in ("E(3)", "SE(3)"):
        try:
            for field in ("E", "Fa"):
                require_symmetry(report, group, "permutation", output=field)
        except ValueError as exc:
            reason = str(exc).split(" Path:")[0]
        else:
            return group, ""
    return "unproven", reason


def inspect(name, backend):
    torch.manual_seed(105)
    params, layers = default_params(name)
    if backend == "recipe":
        params["block_backend"] = backend
    model = build_model(name, layers, params, verbose=0)
    rng, keys = torch.get_rng_state(), list(model.state_dict())
    proof = analyze_rewrites(model) if backend == "recipe" else {}
    blocks = proof.get("blocks", {})
    problems = [f"{k}: {v.get('reason')}" for k, v in blocks.items() if v["status"] != "certified"]
    for training in (True, False):
        model.train(training)
        report = analyze_symmetry(model)
        group, reason = classify(report)
        assumed = group
        if report.get("spherical_quadrature") and group != "E(3)":
            assumed, _ = classify(analyze_symmetry(model, assume_spherical_activation=True))
        derivative = report["derivatives"]
        issues = sorted({d["kind"] + "/" + d["operation"] for d in derivative["diagnostics"]})
        actions = {f"{field}_{action}": report["outputs"].get(field, {}).get("checks", {}).get(action)
                   for field in ("E", "Fa") for action in ACTIONS}
        if not torch.equal(rng, torch.get_rng_state()) or list(model.state_dict()) != keys:
            raise RuntimeError(f"Inspection changed RNG state or checkpoint keys for {name}")
        yield dict(preset=name, backend=backend, mode="train" if training else "eval",
                   source=group, reason=reason, with_spherical_assumption=assumed,
                   **actions,
                   force_binding=derivative["force_binding"],
                   ad_rotation=derivative["force_equivariance"]["rotation"],
                   gradient=derivative["gradient_consistency"], derivative_issues=" | ".join(issues),
                   switching=derivative["continuity"]["status"],
                   ir_scope=proof.get("scope"), ir=proof.get("status"), regions=len(blocks),
                   passed_regions=len(blocks)-len(problems), ir_reason=proof.get("reason") or next(iter(problems), ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("default", "recipe"))
    parser.add_argument("presets", nargs="*", help="default to all native presets excluding wrappers and XPaiNN")
    args = parser.parse_args()
    torch.set_num_threads(1)
    names = args.presets or [n for n in available_architectures() if n != "xpainn"
                             and get_architecture(n).family not in {"recipe", "wrapper"}]
    writer = None
    for backend in ([args.backend] if args.backend else ("default", "recipe")):
        for name in names:
            for row in inspect(name, backend):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, list(row))
                    writer.writeheader()
                writer.writerow(row)
            sys.stdout.flush()
            gc.collect()


if __name__ == "__main__":
    main()
