"""Attribute DimeNet++ force differences to individual basis evaluations.

This is a comparison to the PyG 2.6.1 reproduction. All interventions run
on a private reference instance. The unmodified result is always retained.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

import numpy as np
import torch

from enerzyme import rebuild_precision_tables
from enerzyme.models.dimenet.triplets import directed_triplets
from enerzyme.models.mp.basis.fourier_bessel import (
    SphericalFourierBesselBasis, normalized_spherical_bessel, real_sph_harm_l0,
)
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.precision_identity import numerical_target

from .references import build, graph, read_frames


def _key(key):
    if key == "pre_sequence.2.bessel_weights":
        return "rbf.freq"
    if key == "pre_sequence.3.embedding.weight":
        return "emb.emb.weight"
    if key.startswith("post_sequence."):
        _, _, _, block, layer, param = key.split(".")
        projection = "lin" if layer == "3" else f"lins.{layer}"
        return f"output_blocks.{block}.{projection}.{param}"
    return (
        key.replace("embed.embedding.", "emb.")
        .replace("blocks.", "interaction_blocks.").replace(".interaction.", ".")
        .replace("head.readouts.", "output_blocks.").replace(".dense", ".lin")
        .replace(".final_before_skip.", ".lin.").replace(".down.", ".lin_down.").replace(".up.", ".lin_up.")
    )


def _models(device):
    from torch_geometric.nn.models.dimenet import DimeNetPlusPlus

    torch.manual_seed(123)
    # PyG's symbolic constructor still refers to np.math.
    with patch.object(np, "math", math, create=True):
        ref = DimeNetPlusPlus(128, 1, 4, 64, 8, 256, 7, 6, output_initializer="glorot_orthogonal")
    model = build("dimenetpp")
    digest = hashlib.sha256()
    src = dict(ref.named_parameters())
    for name, param in src.items():
        digest.update(name.encode())
        digest.update(param.detach().numpy().tobytes())
    with torch.no_grad():
        for k, p in model.named_parameters():
            if p.requires_grad:
                name = _key(k)
                v = src.pop(name)
                # Supplementary angles. P_l(-x) = (-1)^l P_l(x).
                if name.endswith("lin_sbf1.weight"):
                    v = v * v.new_tensor([1, -1, 1, -1, 1, -1, 1]).repeat_interleave(6)
                if p.shape != v.shape:
                    raise ValueError(name)
                p.copy_(v)
    if src:
        raise ValueError(f"Missing parameters {list(src)}")
    return (ref.to(device).eval().requires_grad_(False),
            compile_layers(model.float()).to(device).eval().requires_grad_(False), digest.hexdigest())


def _triplets(edge_index, num_nodes):
    j, i = edge_index
    kj, ji, ti, tj, tk = directed_triplets(i, j, num_nodes)
    return i, j, ti, tj, tk, kj, ji


def _pyg(ref, batch, basis, parts):
    # Use identical directed edges and integer path enumeration in both implementations.
    i, j = batch["idx_i"], batch["idx_j"]
    fn = type(ref).forward
    forward = FunctionType(fn.__code__, dict(fn.__globals__, radius_graph=lambda *a, **kw: (j, i),
                                             triplets=_triplets), fn.__name__, fn.__defaults__, fn.__closure__)
    sbf = ref.sbf
    env = basis.envelope if "window" in parts else sbf.envelope

    def radial(dist):
        x = dist[:, None] / ref.cutoff
        return env(x) * (ref.rbf.freq * x).sin()

    def spherical(dist, angle, incoming):
        x = dist / ref.cutoff
        if "bessel" in parts:
            r = normalized_spherical_bessel(x, basis.zeros, basis.normalizer, env(x))
        else:
            z = x.double() if "widen" in parts else x
            values = torch.stack([f(z) for f in sbf.bessel_funcs], dim=1).to(x)
            r = env(x).view(-1, 1, 1) * values.view(-1, 7, 6)
        if "angular" in parts:
            a = torch.stack([real_sph_harm_l0(ell, angle) for ell in range(7)], dim=-1)
        else:
            a = torch.stack([f(angle) for f in sbf.sph_funcs], dim=-1)
        return (r[incoming] * a.unsqueeze(-1)).flatten(1)

    x = batch["Ra"].detach().requires_grad_()

    def evaluate():
        e = forward(ref, batch["Za"], x, batch["batch_seg"])
        return e.detach().flatten(), -torch.autograd.grad(e.sum(), x)[0]

    if not parts:
        return evaluate()
    with patch.object(ref.sbf, "forward", spherical), patch.object(ref.rbf, "forward", radial):
        return evaluate()


def _delta(expected, actual, n):
    e, f = (t.double() for t in expected)
    de = float((e - actual[0]).abs().max()) / n
    df = (f - actual[1]).abs()
    return dict(energy_per_atom=de, force=float(df.max()), scaled=float((df / (1 + f.abs())).max()))


def check(ref, model, batch):
    results = {}
    basis = next(m for m in model.modules() if type(m) is SphericalFourierBesselBasis)
    for dtype in (torch.float32, torch.float64):
        ref.to(dtype)
        model.to(dtype)
        current = dict(batch, Ra=batch["Ra"].detach().to(dtype).requires_grad_())
        cases = {"pyg": (), "window": ("window",), "bessel": ("bessel",), "angular": ("angular",),
                 "joint": ("window", "bessel", "angular")}
        if dtype == torch.float32:
            cases["widen"] = ("widen",)
        values = {key: _pyg(ref, current, basis, parts) for key, parts in cases.items()}
        # This is the old expanded window on the same positive distances.
        with patch.object(basis.envelope, "forward", ref.sbf.envelope.forward), \
                patch.object(model.pre_sequence[2].envelope, "forward", ref.rbf.envelope.forward):
            previous = model(dict(current))
            values["expanded"] = (previous["E"].detach().flatten(), previous["Fa"].detach())
        del previous
        out = model(dict(current))
        values["recipe"] = (out["E"].detach().flatten(), out["Fa"].detach())
        if dtype == torch.float64:
            rebuilt, report = rebuild_precision_tables(model)
            out = rebuilt(dict(current))
            values["rebuilt"] = (out["E"].detach().flatten(), out["Fa"].detach())
            results["tables"] = report
        for name, value in values.items():
            results[name + str(dtype)[-2:]] = value

    tables = results.pop("tables")
    if not all(f.shape == batch["Ra"].shape and f.abs().max() > 0 for _, f in results.values()):
        raise ValueError("Expected nonzero forces in every DimeNet++ control.")
    n = len(batch["Za"])
    comparisons = {anchor: {k: _delta(results[anchor], v, n) for k, v in results.items() if k != anchor}
                   for anchor in ("pyg32", "recipe32", "pyg64", "recipe64", "rebuilt64")}
    return dict(tables=tables, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="+", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--frames", nargs="+", type=int, default=[0])
    args = parser.parse_args()
    if min(args.frames) < 0 or len(set(args.frames)) != len(args.frames):
        parser.error("Use distinct nonnegative frame indices.")
    ref, model, digest = _models(args.device)
    for path in args.data:
        with np.load(path, allow_pickle=False) as data:
            if "cell" in data:
                parser.error("Use isolated structures.")
            numbers, xyz, _ = read_frames(data)
            for frame in args.frames:
                batch = graph(numbers, xyz[frame], device=args.device)
                result = check(ref, model, batch)
                row = dict(system=path.stem, frame=frame, atoms=len(batch["Za"]), edges=len(batch["idx_i"]),
                           target=numerical_target(args.device), weights_sha256=digest, **result)
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
