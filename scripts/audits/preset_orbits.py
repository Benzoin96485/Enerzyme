"""Reproducible symmetry controls on matched native and recipe presets."""

import argparse
import gc
import json
import random

import numpy as np
import torch

from enerzyme.certification._witness import rotations
from enerzyme.models.ff import build_model
from enerzyme.models.presets import available_architectures, default_params, get_architecture
from scripts.check_compiled_forces import _activate_zero_matrices
from scripts.core_harness import forward, make_batch, random_molecules, role_probe_inputs


def _seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def _model(name, backend, dtype, state=None):
    _seed(105)
    params, layers = default_params(name)
    params["block_backend"] = backend
    model = build_model(name, layers, params, verbose=0).to(dtype).eval()
    if state is not None:
        model.load_state_dict(state, strict=True)
    return model


def _poses(data, count):
    n = len(data["Ra"])
    eye = torch.eye(3, dtype=torch.double)
    yield "identity", eye, None
    for q in rotations(count):
        yield "rotation", q, None
    yield "inversion", -eye, None
    yield "permutation", eye, torch.randperm(n, generator=torch.Generator().manual_seed(10))


def _run(model, data, q, order, dtype):
    inputs = role_probe_inputs(model, data)
    if order is not None:
        inverse = order.argsort()
        inputs = dict(inputs)
        for key in ("Ra", "Za", "batch_seg", "hoh_o_mask"):
            if key in inputs:
                inputs[key] = inputs[key][order]
        for key in ("idx_i", "idx_j"):
            inputs[key] = inverse[inputs[key]]
    inputs = dict(inputs, Ra=inputs["Ra"] @ q)
    if "offsets" in inputs:
        inputs["offsets"] = inputs["offsets"] @ q
    _seed(20)
    before = torch.get_rng_state()
    out = forward(model, inputs, dtype)
    e, f = out["E"].detach().double().reshape(()), out["Fa"].detach().double() @ q.T
    if not torch.isfinite(e) or not torch.isfinite(f).all():
        raise ValueError("Nonfinite prediction")
    return e, f if order is None else f[inverse], not torch.equal(before, torch.get_rng_state())


def _compare(values, key, x, y):
    for label, delta in (("E", x[0]-y[0]), ("Fa", x[1]-y[1])):
        name = key+"_"+label
        values[name] = max(values.get(name, 0.), float(delta.norm()))


def inspect(name, data, dtype, count, activation):
    state, baseline = None, []
    row = dict(model=name, dtype=str(dtype), activation=activation, rotations=count, atoms=len(data["Ra"]))
    for backend in ("native", "recipe"):
        model = _model(name, backend, dtype, state)
        if state is None:
            row["changed"] = _activate_zero_matrices(model, activation) if activation else []
            state = model.state_dict()
        metrics = row[backend] = dict(random=False)
        for i, (kind, q, order) in enumerate(_poses(data, count)):
            y = _run(model, data, q, order, dtype)
            metrics["random"] |= y[2]
            if i == 0:
                y0 = y
                metrics.update(E=float(y[0]), Fa=float(y[1].norm()))
            else:
                _compare(metrics, kind, y0, y)
            if backend == "native":
                baseline.append(y)
            else:
                _compare(row, "transfer", baseline[i], y)
        del model
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("presets", nargs="*")
    parser.add_argument("--rotations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--atoms", type=int, default=5)
    parser.add_argument("--activation", type=float, default=.02, help="Std of dormant matrices. Set 0 to leave intact.")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("INDEX", "TOTAL"))
    args = parser.parse_args()
    shard, total = args.shard
    if not (0 <= shard < total and args.rotations >= 1 and args.atoms >= 2):
        parser.error("Check shard, atom count and rotation count.")
    torch.set_num_threads(1)
    names = args.presets or [n for n in available_architectures() if n != "xpainn"
                             and get_architecture(n).family not in {"recipe", "wrapper"}]
    data = make_batch(random_molecules(args.seed, [args.atoms], density=.14))
    errors = []
    for name in names[shard::total]:
        try:
            row = inspect(name, data, getattr(torch, args.dtype), args.rotations, args.activation)
        except Exception as e:
            errors.append(name)
            row = dict(model=name, error=repr(e))
        print(json.dumps(dict(row, geometry_seed=args.seed), allow_nan=False), flush=True)
        gc.collect()
    if errors:
        raise SystemExit(f"Failed presets {errors}")


if __name__ == "__main__":
    main()
