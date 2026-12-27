"""Paired eager timings of explicit and factored electrostatics and dispersion.

Run with python -m scripts.benchmarks.physics.bench_physical_layers --device cuda --out physics.json.
All comparisons use the same geometry, weights and probe gradients.
"""

import argparse
import json
import statistics
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from enerzyme.models.layers import electrostatics as electro
from enerzyme.models.layers.dispersion import grimme_d3, grimme_d4
from scripts.benchmarks.dynamics.hcg_md_frames import trajectory


def original_pairs(positions, batch_seg):
    i, j = torch.triu_indices(len(positions), len(positions), offset=1, device=positions.device)
    if batch_seg is not None:
        keep = torch.where(batch_seg[i] == batch_seg[j])[0]
        i, j = i[keep], j[keep]
    return i, j


def original_scores(pair, charges, weights, left, right, *, trial=None):
    return (pair[:, None] * charges[left] * charges[right] * weights).sum(-1)


@contextmanager
def reference(enabled):
    with ExitStack() as stack:
        if enabled:
            stack.enter_context(patch.object(electro, "intramolecular_pair_indices", original_pairs))
            stack.enter_context(patch.object(electro, "_charge_pair_energy", original_scores))
            for module in (grimme_d3, grimme_d4):
                stack.enter_context(patch.object(module, "species_groups", lambda *args: None))
        yield


def measure(run, device, repeats):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    samples = [[], []]
    peaks = [0, 0]
    with reference(True):
        ref = run()
    out = run()
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
    errors = [float((x.detach() - y.detach()).abs().max()) for x, y in zip(out, ref)]
    del out, ref
    for arm in (0, 1, 1, 0):
        with reference(arm == 0):
            for _ in range(2):
                run()
            sync()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            for _ in range(repeats):
                start = time.perf_counter()
                run()
                sync()
                samples[arm].append(1000 * (time.perf_counter() - start))
            if device.type == "cuda":
                peaks[arm] = max(peaks[arm], torch.cuda.max_memory_allocated() - base)
    a, b = map(statistics.median, samples)
    result = dict(reference_ms=a, factored_ms=b, speedup=a / b, max_abs_delta=max(errors))
    if device.type == "cuda":
        result["incremental_peak_bytes"] = peaks
    return result


def layer_case(kind, size, device, repeats):
    z, frames = trajectory(545)
    numbers = torch.tensor(z[:size], dtype=torch.long, device=device)
    positions = torch.tensor(frames[0, :size], device=device).requires_grad_()
    q = (torch.randn(size, 48 if kind == "coulomb" else 1, device=device) / 8).requires_grad_()
    batch = torch.zeros_like(numbers)
    i, j = torch.where(~torch.eye(size, device=device, dtype=torch.bool))
    if kind == "coulomb":
        layer = electro.WeightedCoulombEnergyLayer(layer_weights=[1.0, 2.0, 3.0])
        fields = (positions, q)
    elif kind in ("d3", "d3_trainable"):
        layer = grimme_d3.GrimmeD3EnergyLayer(learnable=kind == "d3_trainable")
        fields = (positions,)
    else:
        layer = grimme_d4.GrimmeD4EnergyLayer()
        fields = (positions, q)
    layer.to(device=device, dtype=torch.float32)
    params = tuple(p for p in layer.parameters() if p.requires_grad)
    probe = torch.randn_like(positions) / 8
    weights = torch.randn(size, device=device) / 8

    def run(order):
        with torch.set_grad_enabled(order > 0):
            if kind == "coulomb":
                e = layer.get_E_coul_a(positions, q, batch)
            else:
                r = torch.nn.functional.pairwise_distance(positions[i], positions[j], eps=1e-15)
                if kind in ("d3", "d3_trainable"):
                    e = layer.get_E_disp_a(numbers, r, i, j)
                else:
                    e = layer.get_E_disp_a(numbers, q, r, i, j)
            if order == 0:
                return (e,)
            grad = torch.autograd.grad(e, fields, weights, create_graph=order == 2)
            if order == 1:
                return (e.detach(), *grad)
            higher = torch.autograd.grad(grad[0], (*fields, *params), probe)
            return (e.detach(), *(g.detach() for g in grad), *higher)

    result = dict(layer=kind, atoms=size, pairs=i.numel() // (2 if kind == "coulomb" else 1))
    for order, name in enumerate(("forward", "first", "mixed")):
        result[name] = measure(lambda: run(order), device, repeats)
    return result


def model_case(name, device, repeats, frame=0):
    from enerzyme.diagnostics.harness import build
    from enerzyme.diagnostics.harness import hcg_batch

    torch.manual_seed(241)
    model = build(name).float().to(device)
    trainable = [(p, p.requires_grad) for p in model.parameters()]

    batch = hcg_batch(frame, device)
    positions = batch.pop("Ra")
    n = len(positions)
    target = torch.randn_like(positions) / 8

    def step(training):
        model.zero_grad(set_to_none=True)
        out = model(dict(batch, Ra=positions.detach().requires_grad_()))
        if training:
            (out["Fa"] - target).square().mean().backward()
        return out["E"].detach(), out["Fa"].detach()

    result = dict(architecture=name, atoms=n, seed=241, frame=frame)
    for mode, training in (("energy_forces", False), ("force_loss", True)):
        model.train(training)
        for p, enabled in trainable:
            p.requires_grad_(enabled and training)
        with reference(True):
            ref = step(training)
            grads = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
        out = step(training)
        actual = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
        errors = [float((v - w).abs().max()) for v, w in zip(out, ref)]
        torch.testing.assert_close(actual, grads, rtol=1e-4, atol=1e-5)
        err = max((float((v - grads[k]).abs().max()) for k, v in actual.items()), default=0.0)
        count = len(grads)
        del actual, grads, out, ref
        stats = measure(lambda: step(training), device, repeats)
        stats.update(max_abs_energy=errors[0], max_abs_force=errors[1])
        if training:
            stats.update(gradients=count, max_abs_gradient=err)
        result[mode] = stats
        print(name, frame, mode, stats, flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    names = ("tensornet2", "physnet", "schnet", "spookynet")
    p.add_argument("--models", nargs="*", choices=names, help="benchmark full models on 545 atoms")
    p.add_argument("--frames", type=int, nargs="+", choices=range(7), default=[0], help="HcgC frames for --models")
    args = p.parse_args()
    if args.repeats < 1:
        p.error("--repeats must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(81)
    device = torch.device(args.device)
    if args.models is not None:
        report = dict(
            torch=str(torch.__version__),
            device=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
            samples=2 * args.repeats,
            precision="FP32",
            threads=1,
            source="HcgC 545. All directed candidate edges, model defaults and initialized weights.",
            protocol="Same model and inputs, toggling the explicit dispersion or Coulomb contractions only. Frozen E+F and backward of a force loss. Paired ABBA, two warmups per block, synchronized medians. Trainable D3 keeps the full pair softmax and reduces gradients by atom before species.",
            results=[
                model_case(name, device, args.repeats, frame)
                for frame in args.frames
                for name in (args.models or names)
            ],
        )
        args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        return
    report = dict(
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        precision="FP32",
        seed=81,
        threads=1,
        samples=2 * args.repeats,
        protocol="Interleaved ABBA medians. Two warmups per block. Peak bytes above block baseline. First includes forward and input gradients. Mixed adds the derivative of a coordinate VJP against all inputs and trainable parameters.",
        source="HcgC frame 0. First N atoms. Explicit directed pairs for frozen or trainable D3 and charge-dependent D4. Distinct upper pairs for weighted Coulomb with 48 channels. The pair construction sweep uses interleaved equal-size molecules.",
        pair_construction=[],
        layers=[],
    )
    for n, b in [(256, 16), (1024, 16), (2048, 128), (4096, 256), (4096, 64)]:
        positions = torch.zeros(n, 3, device=device)
        seg = torch.arange(n, device=device) % b
        stats = measure(lambda: electro.intramolecular_pair_indices(positions, seg), device, args.repeats)
        report["pair_construction"].append(dict(atoms=n, molecules=b, **stats))
    for kind in ("coulomb", "d3", "d3_trainable", "d4"):
        for n in (128, 545):
            row = layer_case(kind, n, device, args.repeats)
            print(kind, n, [round(row[k]["speedup"], 3) for k in ("forward", "first", "mixed")], flush=True)
            report["layers"].append(row)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
