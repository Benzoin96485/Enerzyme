"""Run from the checkout with python -m scripts.rotation_orbit (needs python-flint)."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from flint import arb, ctx
import numpy as np
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.equivariant.s2.grid import SO3Grid
from enerzyme.models.mp.recipe import analyze_symmetry, load_recipe, require_symmetry
from .jets import maximum
from .network import evaluate

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme/config/recipe_equiformer_v3.yaml"


def build():
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("the reference initialization uses FP32")
    if (
        hashlib.sha256(CONFIG.read_bytes()).hexdigest()
        != "9c3b42cc10d802789dd99f5f33eb0d31377a6a6352d73c16216eeffa2dc5dd23"
    ):
        raise ValueError("review the replay before changing the source program")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        spec = load_recipe(CONFIG)["Modelhub"]["internal_FFs"]["FF01"]
        model = build_model("recipe", spec["layers"], spec["build_params"], verbose=0).double().eval()
    require_symmetry(analyze_symmetry(model), "SE(3)", "permutation", "gauge")
    for block in model.blocks[1:]:
        f = block.fn
        local = f.op_act.so3_grid
        for flag, s, p in (
            (True, local.to_grid_mat, local.from_grid_mat),
            (False, f.op_grid.matrix, f.op_coefficients.matrix),
        ):
            reference = SO3Grid(2, 2, resolution=8, use_m_primary=flag).double()
            if not torch.equal(s, reference.to_grid_mat) or not torch.equal(p, reference.from_grid_mat):
                raise ValueError("the recipe and replay use different default grids")
    return model


def tables(model, precise):
    for block in model.blocks[1:]:
        f = block.fn
        for local in (False, True):
            grid = SO3Grid(
                2, 2, resolution=8, use_m_primary=local, table_dtype=torch.double if precise else None
            ).double()
            if local:
                f.op_act.so3_grid = grid
            else:
                f.op_grid.matrix = grid.to_grid_mat
                f.op_coefficients.matrix = grid.from_grid_mat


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


def upward(value):
    hi = value.upper()
    result = float(hi)
    if not math.isfinite(result) or not hi >= 0:
        raise ValueError("invalid enclosure")
    return result if arb(result) >= hi else math.nextafter(result, math.inf)


def reference(model, data, report):
    # Compare one deterministic directional derivative of every residual as
    # well as the complete force. Hooks on the next normalization see the skip.
    layers = [model.blocks[i].fn for i in (1, 2)]
    modules = [
        layers[0].op_norm_1,
        layers[0].op_norm_2,
        layers[1].op_norm_1,
        layers[1].op_norm_2,
        layers[1].op_norm,
    ]
    captures = []
    handles = [m.register_forward_pre_hook(lambda _, a: captures.append(a[0])) for m in modules]
    x = data["Ra"]
    h = torch.randn(x.shape, generator=torch.Generator().manual_seed(19), dtype=x.dtype)
    try:

        def hidden(r):
            captures.clear()
            model(dict(data, Ra=r))
            return tuple(captures)

        values, directions = torch.autograd.functional.jvp(hidden, x, h)
    finally:
        for handle in handles:
            handle.remove()
    if len(values) != 5:
        raise ValueError("missing model intermediates")

    def record(stage, xs):
        if stage != "energy":
            idx = len(report)
            v = np.stack([x.v.astype(float) for x in xs])
            dv = np.stack([np.tensordot(h.numpy().ravel(), x.j.astype(float), 1) for x in xs])
            np.testing.assert_allclose(v, values[idx].detach().numpy(), rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(dv, directions[idx].detach().numpy(), rtol=1e-11, atol=1e-12)
        report[stage] = dict(
            value=upward(2 * maximum(x.r for x in xs)), jacobian=upward(2 * maximum(x.g for x in xs))
        )

    out = evaluate(model, data, record)
    return float(out.v[0]), -torch.tensor(out.j.astype(float).reshape(x.shape))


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
    parser.add_argument("--table", nargs="+", choices=("default", "fp64"), default=["default", "fp64"])
    parser.add_argument("--rotations", type=int, default=32)
    args = parser.parse_args()
    if args.rotations < 1:
        parser.error("at least one rotation is required")
    torch.set_num_threads(1)
    model = build()
    with ctx.workprec(160):
        for key in args.case:
            data = example(key)
            for table in args.table:
                tables(model, table == "fp64")
                report = {}
                center = reference(model, data, report)
                result = dict(
                    case=key, table=table, bounds=report, probe=probe(model, data, center, args.rotations)
                )
                print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
