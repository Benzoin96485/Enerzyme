"""Test each nonlocal exit on the same compact and separated structures.

This is a controlled untrained full-model intervention, including SO3LR's
physical energy terms. The JAX comparison in efa_kernel.py is kernel-only.
"""

import argparse
import json

import numpy as np
import torch

from enerzyme.certification import certify
from enerzyme.models.mp.nonlocal_ import EFABlock
from enerzyme.models.presets import default_params
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, with_core_params
from enerzyme.diagnostics.audit.orbits import _poses, _run


def make_model(name, backend, integration, count, exits):
    params, layers = default_params(name)
    layers = with_core_params(name, layers, dict(era_integration=integration, era_lebedev_num=count))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(105)
        model = build(name, layers, dict(params, block_backend=backend)).double().eval()
    stages = [m for m in model.modules() if type(m) is EFABlock]
    if len(stages) != 2:
        raise ValueError("Expected two separately addressable exits.")
    with torch.no_grad():
        for i, update in enumerate(stages):
            if exits & (1 << i):
                torch.nn.init.eye_(update.mlp_2.weight).mul_(.01)
    return model


def structures():
    yield "compact", make_batch(random_molecules(42, [5], density=.14))
    yield "separated", make_batch([dict(
        Za=np.array([8, 1, 6, 8]), N=4, Q=0., S=0.,
        Ra=np.array([[0., 0., 0.], [.96, .14, .03], [10.1, .7, .1], [10.6, 1.7, 0.]]),
    )])


def measure(model, inputs, rotations):
    return [torch.stack(items) for items in zip(*(
        _run(model, inputs, q, p, torch.double)[:2]
        for kind, q, p in _poses(inputs, rotations) if kind in ("identity", "rotation")
    ), strict=True)]


def differences(left, right):
    return {k: float((a-b).flatten(1).norm(dim=1).max()) if a.ndim > 1 else float((a-b).abs().max())
            for k, a, b in zip(("E", "Fa"), left, right, strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("efa", "so3lr_efa"))
    parser.add_argument("--exits", type=int, choices=range(4), default=3,
                        help="0 off, 1 first, 2 second, 3 both")
    parser.add_argument("--rotations", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.rotations < 1:
        parser.error("Select at least one rotation.")
    source = make_model(args.model, "native", "lebedev", 146, args.exits)
    for case, data in structures():
        reference = measure(source, data, args.rotations)
        for integration, count in (("lebedev", 146), ("lebedev", 26), ("lebedev", 6), ("isotropic", 146)):
            for backend in ("native", "recipe"):
                model = make_model(args.model, backend, integration, count, args.exits)
                model.load_state_dict(source.state_dict(), strict=True)
                output = measure(model, data, args.rotations)
                if backend == "native":
                    native = output
                row = dict(model=args.model, geometry=case, backend=backend, integration=integration, points=count,
                           exits=args.exits, poses=args.rotations+1, rotation=differences(output, (t[:1] for t in output)),
                           change=differences(output, reference), transfer=differences(output, native),
                           static=certify(model, symmetry="E(3)", permutation=True).status)
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
