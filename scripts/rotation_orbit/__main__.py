"""Run from the checkout with python -m scripts.rotation_orbit (needs python-flint)."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from flint import ctx

from enerzyme.certification import load_model
from enerzyme.certification._orbit.proof import compiled_reference

from .validation import tables

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme/config/recipe_equiformer_v3.yaml"


def build_recipe_model(path):
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("the reference initialization uses FP32")
    return load_model(path, init_seed=105, dtype=torch.float64)


def example(key):
    if key == "image":
        pos = [[1.44, 1.0, 0.3], [2.3, 0.45, 0.62]]
        species = [6, 1]
    elif key == "molecule":
        pos = [[0.14, 0.67, 0.25], [1.41, 0.25, 0.17], [0.25, 1.52, 0.5], [0.15, 0.2, 1.44]]
        species = [8, 1, 6, 7]
    else:
        raise ValueError(key)
    n = len(pos)
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    offsets = torch.zeros((len(i), 3), dtype=torch.double)
    if key == "image":
        offsets[0, 1:] = torch.tensor([1.0, 0.25])
        offsets[1] = -offsets[0]
    return dict(
        Ra=torch.tensor(pos, dtype=torch.double),
        Za=torch.tensor(species),
        idx_i=i,
        idx_j=j,
        offsets=offsets,
        batch_seg=torch.zeros(n, dtype=torch.long),
        N=[n],
    )


def probe(model, data, expected, count):
    def forward(q):
        r = (data["Ra"] @ q).requires_grad_()
        out = model(dict(data, Ra=r, offsets=data["offsets"] @ q))
        return out["E"].detach().item(), out["Fa"].detach()

    energy, force = forward(torch.eye(3, dtype=torch.double))
    np.testing.assert_allclose(expected[0], energy, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(expected[1], force, atol=1e-12, rtol=1e-12)
    gen = torch.Generator().manual_seed(419)
    delta = []
    for _ in range(count):
        q, r = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double, generator=gen))
        q *= r.diagonal().sign()
        q[:, -1] *= q.det().sign()
        e, f = forward(q)
        delta.append((abs(e - energy), (f - force @ q).norm().item()))
    return dict(
        energy=energy,
        force_norm=force.norm().item(),
        rotations=count,
        max_energy=max(a for a, _ in delta),
        max_force=max(b for _, b in delta),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", choices=("image", "molecule"), default=["image", "molecule"])
    parser.add_argument("--table", nargs="+", choices=("default", "fp64"))
    parser.add_argument("--recipe", type=Path, help="Compile an inline Modelhub recipe with its own stored tables.")
    parser.add_argument("--rotations", type=int, default=32)
    parser.add_argument("--max-response", action="store_true",
                        help="Also propagate the omitted derivative of each detached receiver maximum.")
    args = parser.parse_args()
    if args.rotations < 1:
        parser.error("at least one rotation is required")
    torch.set_num_threads(1)
    recipe = args.recipe or CONFIG
    model = build_recipe_model(recipe)
    with ctx.workprec(160):
        for key in args.case:
            data = example(key)
            for table in args.table or (["stored"] if args.recipe else ["default", "fp64"]):
                report = {}
                response = {} if args.max_response else None
                if table != "stored":
                    tables(model, table == "fp64")
                center = compiled_reference(model, data, report, response=response)
                result = dict(
                    case=key, table=table, bounds=report, probe=probe(model, data, center, args.rotations)
                )
                if response is not None:
                    result["max_response"] = response
                result["recipe"] = str(recipe)
                print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
