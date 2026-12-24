"""Compare scripted e3nn checkpoints and public dual execution on one CPU thread.

Run with enerzyme audit e3nn --out e3nn_dispatch.json.
The backend records Dynamo graphs and executes their FX operators directly.
"""
import argparse
import copy
import json
from pathlib import Path
import random

import e3nn
import numpy as np
import torch

from enerzyme.models import pipeline
from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.equivariant.e3nn.dispatch import _GeneratedKernel
from enerzyme.diagnostics.audit.forces import compare_fields, step
from enerzyme.diagnostics.harness import build, make_batch, random_molecules


CASES = {
    "botnet": "default", "mace": "default", "eqnorm": "default",
    "mace_polar": "default", "equflashv2": "default", "nequix": "default",
    "nequip": "default", "allegro": "default",
    "e2former": "dual", "e2former_lsr": "dual", "tace": "dual",
    "tece": "dual", "equflash": "dual", "equiformer": "dual",
}


def errors(expected, actual, tol):
    if expected.keys() != actual.keys():
        raise AssertionError("Parameter names differ")
    fields, changed, failed = compare_fields(expected, actual, tol, tol)
    if changed or failed:
        raise AssertionError((changed, failed))
    return {
        "E": fields.pop("E")["max_abs"], "Fa": fields.pop("Fa")["max_abs"],
        "gradients": max(field["max_abs"] for field in fields.values()),
    }


def check(name):
    torch.manual_seed(21)
    np.random.seed(21)
    random.seed(21)
    constructor, params, layers = get_ff_core(name)
    reference = pipeline._build_layers(constructor, copy.deepcopy(layers), copy.deepcopy(params), 0)
    model = build(name, build_params={**params, "e3nn_codegen": CASES[name]})
    if not reference._scripted_force_kernels or model._scripted_force_kernels:
        raise AssertionError("Expected a scripted reference and a traceable candidate")
    model.load_state_dict(reference.state_dict(), strict=True, assign=True)
    model = copy.deepcopy(model)
    result = {"codegen": CASES[name], "kernels": sum(isinstance(m, _GeneratedKernel) for m in model.modules())}
    for dtype in (torch.float32, torch.float64):
        torch.compiler.reset()
        batch = make_batch(random_molecules(107, [5, 4], density=0.12), dtype)
        reference.to(dtype)
        model.to(dtype)
        graphs = []

        def record(graph, inputs):
            graphs.append(sum(getattr(n.target, "__name__", "") in ("tensordot", "einsum")
                              for n in graph.graph.nodes))
            return graph.forward

        gold = step(reference, reference, batch, dtype)
        eager = step(model, model, batch, dtype)
        traced = step(model, torch.compile(model, backend=record), batch, dtype)
        guarded = name == "equiformer" or dtype in getattr(model, "_native_force_training_dtypes", ())
        if (guarded and graphs) or (not guarded and (len(graphs) != 1 or not graphs[0])):
            raise AssertionError((name, dtype, graphs))
        tol = 5e-4 if dtype == torch.float32 else 1e-8
        result[str(dtype).removeprefix("torch.")] = {
            "contractions_per_graph": graphs,
            "parameter_gradients": sum(x is not None for x in gold.values()) - 2,
            "eager_max_abs": errors(gold, eager, tol),
            "compiled_max_abs": errors(gold, traced, tol),
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="enerzyme audit e3nn", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    report = {
        "command": "enerzyme audit e3nn --out e3nn_dispatch.json",
        "torch": str(torch.__version__), "e3nn": e3nn.__version__, "device": "cpu", "threads": 1,
        "reference": "Default preset built directly with the original scripted e3nn generator, seed 21.",
        "candidate": "Public build_model, strict checkpoint load with assign=True, then deepcopy.",
        "inputs": "random_molecules(107, [5, 4], density=0.12) with the measured dtype.",
        "training": "Seed 22. Compare E, Fa, and all named parameter gradients of sum(E**2) + sum(Fa**2), including None.",
        "backend": "Dynamo recording backend runs graph.forward. Counts einsum and tensordot. Empty lists indicate protected native derivatives. No Inductor lowering or performance measurement.",
        "atol_and_rtol": {"float32": 5e-4, "float64": 1e-8},
        "results": {},
    }
    for name in args.models:
        result = check(name)
        print(name, result, flush=True)
        report["results"][name] = result
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
