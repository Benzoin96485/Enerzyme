"""PENNe isolated Drude pair kernels, SCF and complete energy/force benchmark.

python -m scripts.benchmarks.physics.bench_drude --output test/fixtures/validation/drude.json
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from enerzyme.models.layers import drude
from enerzyme.diagnostics.harness import build
from enerzyme.diagnostics.harness import hcg_batch


@contextmanager
def backend(layer, native):
    original = layer.fused_pairs
    layer.fused_pairs = not native
    try:
        yield
    finally:
        layer.fused_pairs = original


def _error(xs, ys):
    assert len(xs) == len(ys)
    errors = []
    for x, y in zip(xs, ys):
        err = float((x - y).detach().abs().max())
        scale = float(x.detach().abs().max())
        errors.append((err, err / max(1., scale)))
    return dict(max_abs=max(e[0] for e in errors), max_scaled=max(e[1] for e in errors))


def compare(layer, name, fn, repeats):
    def run(native):
        with backend(layer, native):
            return fn()

    reference = run(True)
    current = run(False)
    error = {k: _error(reference[k], current[k]) for k in reference}
    del reference, current
    times = [[], []]
    peaks = []
    for native in (True, False):
        run(native)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        run(native)
        torch.cuda.synchronize()
        peaks.append(round(torch.cuda.max_memory_allocated() / 2**20, 3))
    for _ in range(repeats):
        for j in (0, 1, 1, 0):
            torch.cuda.synchronize()
            start = perf_counter()
            run(j == 0)
            torch.cuda.synchronize()
            times[j].append(1000 * (perf_counter() - start))
    old, new = map(median, times)
    data = dict(reference_ms=round(old, 5), fused_ms=round(new, 5), speedup=round(old / new, 3),
                reference_peak_MiB=peaks[0], fused_peak_MiB=peaks[1], errors=error)
    print(name, data, flush=True)
    return data


def _inputs(model, batch):
    observed = {}

    def capture(layer, args):
        for key in ("Ra", "site_offset", "core_charge", "site_charge", "site_width", "atomic_alpha"):
            observed[key] = args[0][key].detach().contiguous()

    handle = model.post_sequence[1].register_forward_pre_hook(capture)
    try:
        with backend(model.post_sequence[1], True):
            model({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
    finally:
        handle.remove()
    return tuple(observed.values())


def _trajectory(model):
    """Check moving virtual sites and SCF iteration counts outside the timers."""
    model.eval().requires_grad_(False)
    layer = model.post_sequence[1]
    frames = []
    for frame in range(7):
        batch = hcg_batch(frame, "cuda")
        steps, predictions = {}, {}
        for dtype, native, label in ((torch.float32, True, "native32"),
                                     (torch.float32, False, "fused32"),
                                     (torch.float64, True, "native64")):
            model.to(dtype=dtype)
            inputs = {k: (v.to(dtype) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                      for k, v in batch.items()}
            with backend(layer, native), patch.object(layer, "_field", wraps=layer._field) as field:
                out = model({**inputs, "Ra": inputs["Ra"].detach().requires_grad_()})
                steps[label] = field.call_count
                predictions[label] = {k: out[k].detach() for k in ("E", "Fa", "drude_offset")}
            del out
        reference = predictions.pop("native64")
        errors = {label: {k: float((values[k] - reference[k]).abs().max()) for k in reference}
                  for label, values in predictions.items()}
        frames.append(dict(frame=frame, scf_iterations=steps, abs_error_vs_native64=errors))
    return frames


def _measure(n, frame, repeats, only_model, seed=41):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = build("penne").float().cuda().eval()
    trainable = [p.requires_grad for p in model.parameters()]
    model.requires_grad_(False)
    batch = hcg_batch(frame, "cuda")
    if n != len(batch["Ra"]):
        i, j = torch.where(~torch.eye(n, dtype=torch.bool, device="cuda"))
        batch.update(Ra=batch["Ra"][:n], Za=batch["Za"][:n], idx_i=i, idx_j=j,
                     N=[n], batch_seg=batch["batch_seg"][:n])
    layer = model.post_sequence[1]
    observed = _inputs(model, batch)
    p, v, core, q, width, alpha = observed
    charges = torch.cat((core[:, None], q[:, None].expand(-1, v.shape[1])), dim=1)
    with backend(layer, False):
        for widths in (None, width):
            output = layer._pairs(p.detach().requires_grad_(), v, charges, widths)
            if type(output.grad_fn).__name__ != "_PairEnergyBackward":
                raise RuntimeError("Fused Drude pair kernel unavailable")
        for mode in ("field", "linearized"):
            if drude._fused(layer, mode, p, v, charges) is None:
                raise RuntimeError(f"Fused Drude {mode} kernel unavailable")
    del output
    result = dict(atoms=n, sites=v.shape[1], scf_tol=layer.scf_tol, pair_chunk=layer.pair_chunk)
    if not only_model:
        def field():
            return {"field": (layer._field(p, v, charges),)}

        def solve():
            def step(x):
                solve.calls += 1
                return layer._field(p, x, charges)
            solve.calls = 0
            delta = drude._solve(step, v, q, alpha, layer.scf_depth, layer.scf_tol, layer.scf_steps)
            return {"delta": (delta,)}

        result["field"] = compare(layer, "field", field, repeats)
        result["scf"] = compare(layer, "scf", solve, repeats)
        for old, key in ((True, "reference"), (False, "fused")):
            with backend(layer, old):
                solve()
                result["scf"][key + "_steps"] = solve.calls

        def component(kind, order):
            values = [t.detach().requires_grad_(order > 0) for t in observed]
            pos, offset, c, charge, w, a = values
            if kind == "drude":
                layer.train(order == 2)
                ele, pol, delta = layer._system(*values, None, None)
                energy = ele + pol
                outputs = dict(permanent=(ele,), polarization=(pol,), delta=(delta,))
            else:
                ch = torch.cat((c[:, None], charge[:, None].expand(-1, offset.shape[1])), dim=1)
                energy = layer._pairs(pos, offset, ch, w if kind == "hard" else None)
                outputs = dict(pair=(energy,))
                values = values[:5 if kind == "hard" else 4]
            if order:
                first = torch.autograd.grad(energy.sum(), values, create_graph=order == 2)
                outputs["first"] = first
                if order == 2:
                    loss = sum(y.square().mean() for y in first)
                    outputs["mixed"] = torch.autograd.grad(loss, values)
            return outputs

        for kind in ("hard", "soft", "drude"):
            for order, label in enumerate(("energy", "first", "mixed")):
                name = f"{kind}_{label}"
                with torch.set_grad_enabled(order > 0):
                    result[name] = compare(layer, name, lambda: component(kind, order), repeats)

    def network(training, check_force_loss=False):
        model.zero_grad(set_to_none=True)
        out = model({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
        outputs = {k: (out[k].detach(),) for k in ("E", "Fa", "E_ele_a", "E_pol_a", "drude_offset")}
        if check_force_loss:
            params = tuple(t for t in model.parameters() if t.requires_grad)
            grads = torch.autograd.grad(out["Fa"].square().mean(), params, retain_graph=True, allow_unused=True)
            outputs["force_parameters"] = tuple(g for g in grads if g is not None)
        if training:
            (out["E"].square().mean() + out["Fa"].square().mean()).backward()
            outputs["parameters"] = tuple(t.grad for t in model.parameters() if t.grad is not None)
        return outputs

    for training, key in ((False, "model_forces"), (True, "model_training")):
        model.train(training)
        for param, enabled in zip(model.parameters(), trainable):
            param.requires_grad_(training and enabled)
        result[key] = compare(layer, key, lambda: network(training), repeats)
    if not only_model:
        # Cast the exact same parameters and readout to FP64. The fixed
        # readout isolates layer errors from upstream model arithmetic.
        checks = {}
        for dtype in (torch.float32, torch.float64):
            observed = tuple(t.to(dtype) for t in observed)
            model.to(dtype=dtype)
            batch = {key: (value.to(dtype) if isinstance(value, torch.Tensor) and value.is_floating_point()
                           else value) for key, value in batch.items()}
            for native in (True, False):
                precision = ("native" if native else "fused") + str(torch.finfo(dtype).bits)
                with backend(layer, native):
                    outputs = {**component("drude", 2), **network(True, check_force_loss=True)}
                    checks[precision] = {k: tuple(v.detach() for v in values) for k, values in outputs.items()}
                del outputs
                print(precision, "E", float(checks[precision]["E"][0].sum()), flush=True)
        reference = checks.pop("native64")
        result["against_native_fp64"] = {
            key: {k: _error(reference[k], values[k]) for k in reference} for key, values in checks.items()
        }
        print("against_native_fp64", result["against_native_fp64"], flush=True)
        if n == 545:
            result["trajectory"] = _trajectory(model)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--nodes", type=int, nargs="+", default=[32, 545])
    parser.add_argument("--frame", type=int, choices=range(7), default=0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--only-model", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or any(not drude.MIN_FUSED_ATOMS <= n <= 545 for n in args.nodes):
        parser.error(f"Need positive repeats and {drude.MIN_FUSED_ATOMS}..545 atoms")
    import triton
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    report = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, triton=triton.__version__, precision="FP32 eager",
                  source="HcgC 545 from enerzyme.diagnostics.harness.hcg_batch, prefix for smaller counts",
                  frame=args.frame, model="PENNe with initial random weights", seed=args.seed, repeats=args.repeats,
                  reference="Original upper-triangle checkpointed pair tiles and blocked SCF field",
                  candidate="DrudeEnergy fused_pairs=true, FP64 pair and field calculations, FP32 I/O",
                  precision_check="FP64 cast of the same model weights and fixed readout for layer-only comparisons",
                  force_parameters="Untimed parameter VJP of mean(Fa²) alone, excluding unused parameters",
                  method="Synchronized ABBA medians after 3 warmups, peak allocated MiB including inputs and model",
                  derivatives="Components use no_grad, VJP of the sum, then mean squared gradients in unscaled units",
                  model_loss="mean(E²) + mean(Fa²), including local spring adjoint, no optimizer",
                  errors="Per output max absolute and max absolute divided by max(1, max(abs(reference)))")
    report["results"] = [_measure(n, args.frame, args.repeats, args.only_model, args.seed) for n in args.nodes]
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
