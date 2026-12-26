"""Compare fixed CPU graphs with Arb, including the executed coordinate VJP."""

import argparse
import json
from pathlib import Path

import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import analyze_roundoff, load_recipe
from scripts.rotation_orbit.__main__ import CONFIG, build_recipe_model, example

FIRST = Path(__file__).resolve().parents[2] / "example/compiler/first_network.yaml"


def _build(name, optimize, dtype):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        if name == "first":
            spec = load_recipe(FIRST)
            params = dict(dim_embedding=spec["channels"], num_rbf=spec["num_rbf"],
                          cutoff_sr=spec["cutoff"], max_Za=94, recipe=spec, optimize=optimize)
            model = build_model("recipe", build_params=params, verbose=0)
        elif name == "schnet":
            model = build_model(name, verbose=0)
        else:
            return build_recipe_model(CONFIG)
        return model.to(dtype).eval()


def audit(name, *, dtype=torch.float64, bits=320, elementary_units=None, split_vjp=False):
    if name == "v3" and dtype != torch.float64:
        raise ValueError("The V3 control uses the pinned double-precision replay.")
    case = "molecule" if name == "first" else "image"
    data = {k: t.to(dtype) if torch.is_tensor(t) and t.is_floating_point() else t
            for k, t in example(case).items()}
    baseline = None
    for optimize in ([False, True] if name == "first" else [None]):
        model = _build(name, optimize, dtype)
        if baseline is not None:
            model.load_state_dict(baseline.state_dict(), strict=True)
        report = analyze_roundoff(model, data, bits=bits, elementary_units=elementary_units, split_vjp=split_vjp)
        report.update(model=name, optimize=optimize, example=case, seed=105)
        if baseline is not None:
            def predict(net):
                return net(dict(data, Ra=data["Ra"].detach().clone().requires_grad_()))
            left, right = predict(baseline), predict(model)
            report["observed_order_difference"] = {
                k: float((left[k].detach().double() - right[k].detach().double()).norm()) for k in ("E", "Fa")
            }
        yield report
        baseline = model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=["first", "schnet", "v3"], default=["first"])
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--bits", type=int, default=320)
    parser.add_argument("--elementary-units", type=int)
    parser.add_argument("--split-vjp", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name in args.models:
        for row in audit(name, dtype=getattr(torch, args.dtype), bits=args.bits,
                         elementary_units=args.elementary_units, split_vjp=args.split_vjp):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
