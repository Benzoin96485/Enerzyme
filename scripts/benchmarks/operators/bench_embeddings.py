"""Compare embedding layers and an unchanged SO3LR stack with their previous equations.

    PYTHONHASHSEED=41 python -m scripts.benchmarks.operators.bench_embeddings --device cpu --repeats 5
    PYTHONHASHSEED=41 python -m scripts.benchmarks.operators.bench_embeddings --device cuda --repeats 10

The scalar projection experiment stays here because the wider indexed
backward can outweigh the saved graph-wise projections.
"""

import argparse
import json
import random
from statistics import median
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from enerzyme.models.layers import (
    ChargeSpinEmbeddingLayer, ElectronicEmbedding, GatherAtomEmbedding,
    GraphScalarBroadcastEmbedding, PairChemicalRadialLayer,
)
from enerzyme.models.mp.ops import scatter_sum
from enerzyme.diagnostics.harness import build, measure_energy_forces, measure_steps
from scripts.benchmarks.compiler.profile_equivariant import SEED, molecular_batch


def reference_charge(self, Za, psi, batch_seg, counts=None):
    """Original atom-wise one-hot queries and sign-dependent keys and values."""
    if batch_seg is None:
        batch_seg = torch.zeros(Za.shape[0], dtype=torch.long, device=Za.device)
    psi = psi.to(self.Wq.weight.dtype)
    z = (Za.long() - 1).clamp(0, self.num_elements - 1)
    q = self.Wq(F.one_hot(z, self.num_elements).to(psi.dtype))
    rows = torch.div(psi, psi.new_tensor(float("inf")), rounding_mode="floor").long()[batch_seg]
    k, v = self.Wk[rows], self.Wv[rows]
    y = F.softplus((q * k).sum(-1) / self.sqrt_dim)
    denom = scatter_sum(y, batch_seg, psi.shape[0]) + 1e-6
    att = psi * y / denom if psi.shape[0] == 1 else psi[batch_seg] * y / denom[batch_seg]
    state = att[:, None] * v
    return state + self.mlp(state)


def reference_electron(self, atom_embedding, Q=None, S=None, batch_seg=None):
    if batch_seg is None:
        batch_seg = torch.zeros(atom_embedding.size(0), dtype=torch.long, device=atom_embedding.device)
    q = self.linear_q(atom_embedding)
    e = F.relu(torch.stack([Q, -Q], dim=-1)) if self.attribute == "charge" else S.abs().unsqueeze(-1)
    k = self.linear_k(e / torch.maximum(e, torch.ones_like(e)))[batch_seg]
    v = self.linear_v(e)[batch_seg]
    a = F.softplus((q * k).sum(-1) / self.sqrt_dim_embedding)
    norm = scatter_sum(a, batch_seg)
    norm = norm[batch_seg] if a.device.type == "cpu" else torch.gather(norm, 0, batch_seg)
    return self.resblock((a / (norm + self.eps)).unsqueeze(-1) * v)


def reference_gather(self, **inputs):
    stacked = torch.stack(tuple(inputs.values()), dim=0)
    result = stacked.sum(dim=0)
    if self.scale_by_sqrt_count:
        result = result / (stacked.shape[0] ** 0.5)
    return {"atom_embedding": result}


def reference_pair(self, z, rbf, i, j):
    if z.numel() and int(z.max()) > self.max_Za:
        raise ValueError("invalid species")
    chem = torch.cat((self.center(z[i]), self.neighbor(z[j])), -1)
    return chem * self.basis(rbf.to(chem.dtype))


def _compare(run):
    blocks = {"before": [], "after": []}
    peak = {}
    error = 0.
    reference = None
    for name in ("before", "after", "after", "before"):
        ms, memory, outputs = run(name == "after")
        blocks[name].append(round(ms, 6))
        peak[name] = memory
        if torch.is_tensor(outputs):
            outputs = (outputs,)
        if reference is None:
            reference = outputs
        else:
            torch.testing.assert_close(outputs, reference, atol=5e-5, rtol=3e-4)
            error = max(error, *(float((x - y).abs().max()) for x, y in zip(outputs, reference)))
    before, after = (median(values) for values in blocks.values())
    stats = dict(block_medians_ms=blocks, speedup=round(before / after, 4), max_absolute_error=error)
    if memory is not None:
        stats["peak_allocated_mib"] = peak
    return stats


def _microbench(model, inputs, before, after, repeats):
    device = inputs[0].device
    model.to(device)
    args = (*inputs, *model.parameters())

    def run(candidate):
        forward = after if candidate else before

        def step():
            with torch.set_grad_enabled(training):
                out = forward()
                if training:
                    torch.autograd.grad(out.square().mean(), args)
            return out.detach()

        return measure_steps(step, device, repeats)

    result = {}
    for training in (False, True):
        result["forward_grad" if training else "forward"] = _compare(run)
    return result


def layers(n, graphs, device, repeats):
    batch = torch.arange(n, device=device) * graphs // n
    z = torch.randint(1, 10, (n,), device=device)
    q = torch.linspace(-1., 2., graphs, device=device, requires_grad=True)
    x, y, a = (torch.randn(n, 128, device=device, requires_grad=True) for _ in range(3))
    charge = ChargeSpinEmbeddingLayer(128)
    electron = ElectronicEmbedding(128, 1)
    with torch.no_grad():
        for weight in electron.resblock.parameters():
            if weight.ndim == 2:
                weight.normal_(0, 0.08)
    gather = GatherAtomEmbedding()
    scalar = GraphScalarBroadcastEmbedding(128, "flow_t", initial_weight="orthogonal")
    results = {
        "charge": _microbench(charge, (q,), lambda: reference_charge(charge, z, q, batch),
                              lambda: charge._embed(z, q, batch), repeats),
        "electron": _microbench(electron, (q, a), lambda: reference_electron(electron, a, Q=q, batch_seg=batch),
                                lambda: electron.get_electron_embedding(a, Q=q, batch_seg=batch), repeats),
        "gather": _microbench(gather, (x, y, a), lambda: reference_gather(gather, x=x, y=y, a=a)["atom_embedding"],
                              lambda: gather.get_output(x=x, y=y, a=a)["atom_embedding"], repeats),
        "scalar_experiment": _microbench(scalar, (q,),
                                         lambda: scalar.get_output(flow_t=q, batch_seg=batch)["flow_t_embedding"],
                                         lambda: scalar.embedding(q[:, None])[batch], repeats),
    }
    if device.type == "cpu" and n >= 512 and graphs == 1:
        pair = PairChemicalRadialLayer(94, 8, 64)
        i = torch.arange(n, device=device).repeat_interleave(16)
        j = torch.randint(n, i.shape, device=device)
        rbf = torch.randn(len(i), 8, device=device, requires_grad=True)
        results["pair"] = _microbench(pair, (rbf,), lambda: reference_pair(pair, z, rbf, i, j),
                                      lambda: pair.get_output(z, rbf, i, j)["edge_embedding"], repeats)
    return results


def full_model(architecture, device, repeats):
    _seed()
    batch = molecular_batch(device)
    model = build(architecture).float().to(device)

    def run(candidate):
        if candidate:
            return measure_energy_forces(model, batch, training, repeats)
        with patch.object(ChargeSpinEmbeddingLayer, "_embed", reference_charge), \
                patch.object(GatherAtomEmbedding, "get_output", reference_gather), \
                patch.object(ElectronicEmbedding, "get_electron_embedding", reference_electron):
            return measure_energy_forces(model, batch, training, repeats)

    result = {}
    for training in (False, True):
        result["force_training" if training else "energy_forces"] = _compare(run)
    return result


def _seed():
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--models", nargs="*", default=["so3lr"], choices=["so3lr", "e2former_v3", "spookynet"])
    parser.add_argument("--skip-layers", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    result = dict(device=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
                  dtype="float32", torch=torch.__version__, seed=SEED, repeats=args.repeats)
    if not args.skip_layers:
        result["layers"] = {}
        for n, graphs in ((16, 1), (6000, 1), (6000, 8)):
            _seed()
            result["layers"][f"{n}_atoms_{graphs}_graphs"] = layers(n, graphs, device, args.repeats)
    result["models"] = {name: full_model(name, device, args.repeats) for name in args.models}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
