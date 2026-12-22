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
from enerzyme.models.mp.recipe.ir import modelhub_entry
from .jets import maximum
from .network import evaluate

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme/config/recipe_equiformer_v3.yaml"


def build_recipe_model(path):
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("the reference initialization uses FP32")
    spec = modelhub_entry(load_recipe(path))
    if spec is None:
        raise ValueError("A complete Modelhub recipe with embedding and readout is required.")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        return build_model("recipe", spec["layers"], spec["build_params"], verbose=0).double().eval()


def build():
    if (
        hashlib.sha256(CONFIG.read_bytes()).hexdigest()
        != "9c3b42cc10d802789dd99f5f33eb0d31377a6a6352d73c16216eeffa2dc5dd23"
    ):
        raise ValueError("review the replay before changing the source program")
    model = build_recipe_model(CONFIG)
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


def radii(rows):
    return dict(value=upward(2 * maximum(x.r for x in rows)), jacobian=upward(2 * maximum(x.g for x in rows)))


def max_response(model, data, frozen):
    """Enclose the base force gap separately from the two rotation defects."""
    from .compiled import evaluate as execute
    from .jets import norm

    branches = []
    total = execute(model, data, max_response=branches)
    if not total.v[0].overlaps(frozen.v[0]):
        raise ValueError("Restoring maximum responses changed the reference energy.")
    delta = total.j - frozen.j
    lo = sum((v.abs_lower() ** 2 for v in delta.flat), arb(0)).sqrt().lower()
    lower = float(lo)
    if arb(lower) > lo:
        lower = math.nextafter(lower, 0.)
    ambiguous = sum(n > 1 for n in branches)
    return dict(status="branch_envelope" if ambiguous else "smooth_branch", heads=len(branches),
                ambiguous=ambiguous, base_force_gap=[lower, upward(norm(delta))],
                uniform_force_gap=upward(total.gap), executed_rotation=upward(2*frozen.g),
                total_rotation=upward(2*total.g))


def grid_bounds(result, scale=1):
    """Keep the independent forward bound and itemize the reverse proof."""
    from .angular_output import reverse_remainder

    if result.terms:
        raise ValueError("Use output_bounds for affine plane-wave sources.")
    budget = {}
    r, g = reverse_remainder(result, budget=budget)

    def report(v, j):
        return dict(value=upward(2*arb(scale)*v), jacobian=upward(2*arb(scale)*j))

    return dict(**report(result.r.min(r), result.g.min(g)), forward=report(result.r, result.g),
                reverse=report(r, g), contributions={k: report(*a) for k, a in budget.items()})


def compiled_reference(model, data, report, *, response=None):
    from .compiled import evaluate as execute

    def record(call, block, step, key, rows):
        report[f"{call}.{block}.{key}"] = dict(rule=step.rule, **radii(rows))

    result = execute(model, data, record, trace=True)
    report["energy"] = grid_bounds(result) if result.traced else radii([result])
    if result.terms:
        from .angular_output import output_bounds

        tight = output_bounds(result)
        if tight["waves"]:
            row = report["energy"]
            row["independent"] = dict(row)
            row.update(value=upward(tight["value"]), jacobian=upward(tight["jacobian"]),
                       angular_sources=tight["waves"], angular_tables=tight["tables"],
                       forward_remainder=dict(value=upward(2*result.rem.r), jacobian=upward(2*result.rem.g)))
            for section in ("angular", "reverse"):
                row[section] = {k: upward(tight[f"{section}_{k}"]) for k in ("value", "jacobian")}
    if response is not None:
        response.update(max_response(model, data, result))
        response["executed_rotation"] = report["energy"]["jacobian"]
    return float(result.v[0]), -torch.tensor(result.j.astype(float).reshape(data["Ra"].shape))


def cross_check(model, data, stages):
    """Compare both schedules on every atom and Cartesian input of the pinned example."""
    from .compiled import evaluate as execute

    matches = {}
    pending = iter(stages.items())

    def check(label, rows):
        stage, expected = next(pending, (None, None))
        if expected is None or (stage == "energy") != (label == "energy"):
            raise ValueError(f"Unexpected IR checkpoint {label}")
        for x, y in zip(rows, expected, strict=True):
            if x.a.shape != y.a.shape or not all(a.overlaps(b) for a, b in zip(x.a.flat, y.a.flat, strict=True)):
                raise ValueError(f"Different reference value or Jacobian at {label}")
            if (upward(2 * x.r), upward(2 * x.g)) != (upward(2 * y.r), upward(2 * y.g)):
                raise ValueError(f"Different reported error bound at {label}")
        matches[stage] = dict(source=label, rows=len(rows), entries=sum(x.a.size for x in rows))

    def record(call, block, step, key, rows):
        if step.rule == "add":
            check(f"{call}.{block}.{key}", rows)

    result = execute(model, data, record)
    check("energy", [result])
    if len(matches) != len(stages):
        raise ValueError("Incomplete IR checkpoints")
    return matches


def reference(model, data, report, *, ir=None, response=None):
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

    stages = {}

    def record(stage, xs):
        if ir is not None:
            stages[stage] = xs
        if stage != "energy":
            idx = len(report)
            v = np.stack([x.v.astype(float) for x in xs])
            dv = np.stack([np.tensordot(h.numpy().ravel(), x.j.astype(float), 1) for x in xs])
            np.testing.assert_allclose(v, values[idx].detach().numpy(), rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(dv, directions[idx].detach().numpy(), rtol=1e-11, atol=1e-12)
        report[stage] = radii(xs)

    out = evaluate(model, data, record)
    if ir is not None:
        ir.update(cross_check(model, data, stages))
    if response is not None:
        response.update(max_response(model, data, out))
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
    parser.add_argument("--table", nargs="+", choices=("default", "fp64"))
    parser.add_argument("--recipe", type=Path, help="Compile an inline Modelhub recipe with its own stored tables.")
    parser.add_argument("--rotations", type=int, default=32)
    parser.add_argument("--check-ir", action="store_true", help="Cross-check every residual against the IR program.")
    parser.add_argument("--max-response", action="store_true",
                        help="Also propagate the omitted derivative of each detached receiver maximum.")
    args = parser.parse_args()
    if args.rotations < 1:
        parser.error("at least one rotation is required")
    if args.recipe and (args.table or args.check_ir):
        parser.error("--table and --check-ir use the pinned handwritten reference")
    torch.set_num_threads(1)
    model = build_recipe_model(args.recipe) if args.recipe else build()
    with ctx.workprec(160):
        for key in args.case:
            data = example(key)
            for table in (["stored"] if args.recipe else args.table or ["default", "fp64"]):
                report = {}
                ir = {} if args.check_ir else None
                response = {} if args.max_response else None
                if args.recipe:
                    center = compiled_reference(model, data, report, response=response)
                else:
                    tables(model, table == "fp64")
                    center = reference(model, data, report, ir=ir, response=response)
                result = dict(
                    case=key, table=table, bounds=report, probe=probe(model, data, center, args.rotations)
                )
                if ir is not None:
                    result["ir_check"] = ir
                if response is not None:
                    result["max_response"] = response
                if args.recipe:
                    result["recipe"] = str(args.recipe)
                print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
