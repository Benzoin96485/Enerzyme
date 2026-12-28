"""Cross-check direct graphs, a periodic image adapter and force-loss derivatives.

Use with the reference source trees documented in the benchmark notes.
"""

import argparse
import json
import numpy as np
import torch

from .references import FIXED_GRAPH_MODELS, NAMES, build, graph, prepare, reference, transfer


# Short x axis includes both periodic self images and multiple images of
# the same neighbor. The other axes have no image within the cutoff.
Z = np.array([6, 8, 1, 7])
R = np.array([[.05, .2, .1], [.9, .3, 1.4], [2., 1.8, .3], [4., .6, .1]])
CELL = np.diag([4.5, 20., 20.])


def _expanded(model, dtype, device):
    """Compute central energy on a nonperiodic strip, fold all its force contributions."""
    # At most two cell hops per layer, one for degree embedding, one
    # additional block for a possible attention head. Positions are
    # distinct leaves in the expanded graph.
    radius = 2 * (2 + len(model.blocks))
    copies = np.arange(-radius, radius + 1)
    xyz = (R[None] + copies[:, None, None] * CELL[0]).reshape(-1, 3)
    batch = graph(np.tile(Z, len(copies)), xyz, dtype=dtype, device=device)
    central = torch.as_tensor(np.repeat(copies == 0, len(Z)), device=device)

    def restrict_readout(module, args):
        values, index = args
        return values[central], index[central]

    hook = model.scale_scatter.register_forward_pre_hook(restrict_readout)
    try:
        energy, forces = prepare("equiformer", model, batch, api=True)(batch["Ra"].requires_grad_())
    finally:
        hook.remove()
    return energy, forces.view(len(copies), len(Z), 3).sum(0)


def _delta(x, y):
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch {x.shape} and {y.shape}.")
    return float((x.detach() - y.detach()).abs().max()) if x.numel() else 0.


def _outputs(e, f):
    return e.flatten(), f


def errors(ref, candidate):
    return {key: _delta(x, y) for key, x, y in zip(("E", "Fa"), _outputs(*ref), _outputs(*candidate), strict=True)}


def parameter_gradients(net, energy, forces):
    params = {k: v for k, v in net.named_parameters() if v.requires_grad}
    force_loss = forces.square().mean()
    mixed = torch.autograd.grad(force_loss, tuple(params.values()), allow_unused=True, retain_graph=True)
    total = torch.autograd.grad(force_loss + energy.square().mean(), tuple(params.values()), allow_unused=True)
    return dict(zip(params, total, strict=True)), dict(zip(params, mixed, strict=True))


def gradient_error(ref, ours):
    if set(ref) != set(ours):
        raise ValueError("Different parameter coverage.")
    errors = {}
    for key, g in ref.items():
        if (g is None) != (ours[key] is None):
            raise ValueError(f"Unmatched derivative for {key}.")
        if g is not None:
            errors[key] = _delta(g, ours[key])
    return dict(max_dloss=max(errors.values()), parameters=len(errors), worst=max(errors, key=errors.get))


def check(name, dtype, device, backend="recipe"):
    torch.manual_seed(43)
    upstream = reference(name).to(device=device, dtype=dtype)
    ours = build(name, backend).to(device=device, dtype=dtype)
    pullback = transfer(name, upstream, ours)
    result = dict(model=name, backend=backend, dtype=str(dtype), device=device)
    # TUM-DAML's GemNet-T molecular input contract has no image offsets.
    for periodic in ((False,) if name == "gemnet-t" else (False, True)):
        key = "images" if periodic else "isolated"
        batch = graph(Z, R, cell=CELL if periodic else None, dtype=dtype, device=device)
        upstream.eval()
        ours.eval()
        e, f = prepare(name, upstream, batch, api=True)(batch["Ra"].requires_grad_())
        out = ours(dict(batch))
        diff = errors((e, f), (out["E"], out["Fa"]))
        if name in ("xpainn", "gemnet-t"):
            energy, forces = prepare(name, upstream, batch)(batch["Ra"].detach().requires_grad_())
            if forces.requires_grad or not f.requires_grad:
                raise RuntimeError("Expected higher derivatives only on the upstream API force path.")
            diff["frozen_vs_api"] = errors((e, f), (energy, forces))
        if name == "equiformer" and periodic:
            diff["replicas"] = errors(_expanded(upstream, dtype, device), (e, f))

        upstream.train()
        ours.train()
        call = prepare(name, upstream, batch, training=True)
        # A common mask for matching dropout instructions.
        torch.manual_seed(912)
        expected, mixed = parameter_gradients(upstream, *call(batch["Ra"].detach().requires_grad_()))
        torch.manual_seed(912)
        out = ours(dict(batch, Ra=batch["Ra"].detach().requires_grad_()))
        actual, force_only = parameter_gradients(ours, out["E"], out["Fa"])
        diff.update(gradient_error(expected, pullback(actual)))
        diff["force_only"] = gradient_error(mixed, pullback(force_only))
        result[key] = diff
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--models", nargs="+", choices=FIXED_GRAPH_MODELS, default=NAMES)
    parser.add_argument("--backend", choices=("native", "recipe"), default="recipe")
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    parser.add_argument("--atol", type=float, help="fail if any absolute energy, force or parameter error exceeds this")
    args = parser.parse_args()
    if args.atol is not None and not 0 <= args.atol < float("inf"):
        parser.error("Use a finite nonnegative --atol.")
    passed = True
    for name in args.models:
        row = check(name, getattr(torch, args.dtype), args.device, args.backend)
        if args.atol is not None:
            worst = max(max(case["E"], case["Fa"], case["max_dloss"], case["force_only"]["max_dloss"],
                            *case.get("replicas", {}).values(), *case.get("frozen_vs_api", {}).values())
                        for case in (row[key] for key in ("isolated", "images") if key in row))
            row.update(atol=args.atol, passed=worst <= args.atol)
            passed &= row["passed"]
        print(json.dumps(row, allow_nan=False), flush=True)
    raise SystemExit(0 if passed else 1)
