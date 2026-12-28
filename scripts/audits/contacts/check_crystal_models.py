"""Cross-check release adapters in FP64 with independent CPU evaluations.

For EquiformerV3 use the pinned upstream fixture and an identical edge frame.
For EquFlashV2 evaluate dense Clebsch-Gordan contractions in the source ir_mul
layout, with no TensorProduct or Linear instructions from the adapter.
"""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ase.build import bulk

from scripts.audits.contacts.audit_real_contacts import CRYSTALS, Crystal, save
from scripts.audits.contacts.uno_crystal_models import MPTrj, Flash, release, init_edge_rot_mat


def transformer_reference(ck):
    fixture = Path(__file__).resolve().parents[3] / "test/fixtures/equiformer_v3_upstream"
    sys.path.insert(0, str(fixture))
    try:
        from eqv3_so3 import SO3Rotation
        from radial_function import GaussianSmearing
        from transformer_block import TransBlockV3
        from layer_norm import get_normalization_layer
        from input_block import EdgeDegreeEmbedding
        from envelope import PolynomialEnvelope
    finally:
        sys.path.pop(0)

    class Reference(nn.Module):
        def __init__(self):
            super().__init__()
            self.sphere_embedding = nn.Embedding(128, 128)
            self.distance_expansion = GaussianSmearing(0.0, 6.0, 10, 2.0)
            self.so3_rotation = SO3Rotation(4, 2, use_rotation_mask=True)
            self.edge_degree_embedding = EdgeDegreeEmbedding(
                128, 4, 2, self.so3_rotation, 128, [10, 128, 128], True, 23.395238876342773
            )
            self.blocks = nn.ModuleList(
                TransBlockV3(
                    128,
                    32,
                    8,
                    64,
                    16,
                    512,
                    128,
                    4,
                    2,
                    self.so3_rotation,
                    [14, 8],
                    [14, 14],
                    128,
                    [10, 128, 128],
                    attn_activation="sep-merge_gates2_swiglu_mem",
                    ffn_activation="sep-merge_gates2_swiglu",
                    norm_type="merge_layer_norm",
                )
                for _ in range(7)
            )
            self.norm = get_normalization_layer("merge_layer_norm", lmax=4, num_channels=128)
            self.energy_block = nn.Module()
            self.energy_block.linear_1 = nn.Linear(128, 512)
            self.energy_block.linear_2 = nn.Linear(512, 1)
            self.env = PolynomialEnvelope(6.0, 5)
            self.load_state_dict(
                {k.removeprefix("module."): v for k, v in ck["state_dict"].items()}, strict=True
            )

        def forward(self, z, edges, vec):
            d = vec.norm(dim=1)
            self.so3_rotation.set_wigner(init_edge_rot_mat(vec))
            env = self.env(d)
            r = self.distance_expansion(d)
            x = F.pad(self.sphere_embedding(z)[:, None], (0, 0, 0, 24)) + self.edge_degree_embedding(
                z, r, edges, env
            )
            for layer in self.blocks:
                x = layer(x, z[edges[0]], z[edges[1]], r, edges, env, torch.zeros_like(z))
            h = self.energy_block.linear_2(F.silu(self.energy_block.linear_1(self.norm(x)[:, 0])))
            return (
                h.sum() * ck["normalizers"]["energy"]["rmsd"].item()
                + ck["elementrefs"]["energy"]["element_references"].double()[z].sum()
            )

    return Reference().double().eval().requires_grad_(False)


def flash_reference(ck):
    from e3nn import o3
    from e3nn.nn import FullyConnectedNet

    config = ck["config"]["model"]
    s = {
        k.removeprefix("module.model."): v.double()
        for k, v in ck["state_dict"].items()
        if k.startswith("module.model.")
    }
    radial = []
    for i in range(10):
        key = f"interaction_blocks.{i}.conv.weight_nn."
        layer = FullyConnectedNet([8, 64, 64, s[key + "layer2.weight"].shape[1]], F.silu)
        layer.load_state_dict({k: s[key + k] for k in layer.state_dict()})
        radial.append(layer.double().requires_grad_(False))

    def linear(x, key):
        return [v @ s[f"{key}.weights.{degree}"] / math.sqrt(v.shape[-1]) for degree, v in enumerate(x)]

    def norm(x, key):
        y = [x[0] - x[0].mean(-1, keepdim=True), *x[1:]]
        flat = torch.cat(y, dim=1).flatten(1)
        rms = (1e-5 + (flat.square() * s[key + ".balance_degree_weight"]).sum(1)) ** (-0.5)
        out = [v * rms[:, None, None] * w for v, w in zip(y, s[key + ".affine_weight"].split(128))]
        out[0] = out[0] + s[key + ".affine_bias"]
        return out

    def products(a, b, w, count, *, gate):
        paths = [
            (i, j, k)
            for i in range(int(gate), len(a))
            for j in range(len(b))
            if not gate or j <= i
            for k in range(abs(i - j), min(i + j + 1, count), 2)
        ]
        if not gate:
            paths.sort(key=lambda p: p[2])
        out = [[] for _ in range(count)]
        for (i, j, k), weight in zip(paths, w.split(128, -1), strict=True):
            cg = o3.wigner_3j(i, j, k, dtype=torch.double) * math.sqrt(2 * k + 1)
            y = torch.einsum("bic,bjc,ijk->bkc", a[i], b[j], cg)
            out[k].append(y * weight)
        return [torch.cat(group, dim=-1) for group in out]

    def gate(x):
        scalars = F.silu(x[0])
        if len(x) == 1:
            return [scalars]
        a, b = zip(*(v.chunk(2, dim=-1) for v in x[1:]))
        unit = torch.ones_like(scalars[:, :, :128])
        out = products([None, *a], [unit, *b], scalars[:, :, :-128], 5, gate=True)
        out[0] = torch.cat([scalars[:, :, -128:], out[0]], dim=-1)
        return out

    def forward(z, edges, vec):
        src, dst = edges
        types = torch.tensor([config["type_map"][int(i)] for i in z])
        emb = s["node_embedding.input_linear.weight"].reshape(-1, 128)
        x = [emb[types, None] / math.sqrt(len(emb))]
        sph = o3.spherical_harmonics(list(range(5)), vec, normalize=True, normalization="component")
        harmonics = sph[:, :, None].split([1, 3, 5, 7, 9], dim=1)
        r = vec.norm(dim=1, keepdim=True)
        u = ((r.square() - 5.5**2) / (6**2 - 5.5**2)).clamp(0, 1)
        window = 1 - 3 * u**2 + 2 * u**3
        basis = window * torch.sin(r * s["edge_embedding.basis_function.coeffs"]) / (3 * r)
        for i, mlp in enumerate(radial):
            conv = f"interaction_blocks.{i}."
            ff = f"ff_blocks.{i}."
            a = linear(norm(x, conv + "norm1"), conv + "self_interaction_1")
            rows = products(
                [v[src] for v in a], harmonics, mlp(basis)[:, None], 1 if i == 9 else 5, gate=False
            )
            avg = [
                v.new_zeros(len(z), *v.shape[1:]).index_add_(0, dst, v) / s[conv + "conv.denominator"]
                for v in rows
            ]
            y = linear(gate(linear(avg, conv + "self_interaction_2")), conv + "self_interaction_3")
            x = [v + x[degree] if degree < len(x) else v for degree, v in enumerate(y)]
            y = linear(gate(linear(norm(x, ff + "norm2"), ff + "linear_1")), ff + "linear_2")
            x = [v + w for v, w in zip(x, y, strict=True)]
        energy = linear(linear(x, "atomic_reduce.linear_out1"), "atomic_reduce.linear_out2")[0].flatten()
        rescale = "atomic_reduce.rescale_atomic_energy."
        return (energy * s[rescale + "scale"][types] + s[rescale + "shift"][types]).sum()

    return forward


def check(name, path, output):
    ck = release(path, name)
    model = (MPTrj if name == "mptrj" else Flash)(ck).double().eval().requires_grad_(False)
    ref = (transformer_reference if name == "mptrj" else flash_reference)(ck)
    rows = []
    for formula, (phase, a) in CRYSTALS.items():
        atoms = bulk(formula, phase, a=a, cubic=name == "mptrj")
        atoms.rattle(stdev=0.025, seed=42)
        c = Crystal(model, atoms)
        ids = c.pairs.active(c.r)
        try:
            e, f, _ = c.evaluate(c.r, ids)
        finally:
            c.close()
        x = torch.tensor(c.r, requires_grad=True)
        ix, shift = c.pairs.directed(ids)
        v = x[ix[0]] - x[ix[1]] + torch.from_numpy(shift)
        # The coordinates cancel identically on fixed-cell self images.
        # Avoid undefined upstream azimuth derivatives on exact polar axes.
        v = torch.where(torch.tensor(ix[0] == ix[1])[:, None], v.detach(), v)
        original = torch.get_default_dtype()
        try:
            # The fixture allocates its Wigner matrices in the default dtype.
            torch.set_default_dtype(torch.float64)
            e2 = ref(c.z, torch.from_numpy(ix), v)
            f2 = -torch.autograd.grad(e2, x)[0]
        finally:
            torch.set_default_dtype(original)
        row = dict(
            formula=formula,
            atoms=len(atoms),
            energy=float(e),
            ref_energy=e2.item(),
            delta_E=float(abs(e - e2.item())),
            max_dF=float(np.max(abs(f - f2.numpy()))),
        )
        np.testing.assert_allclose(row["delta_E"], 0, atol=1e-7)
        np.testing.assert_allclose(row["max_dF"], 0, atol=1e-7)
        print(row, flush=True)
        rows.append(row)
    save(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("flash", "mptrj"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check(args.model, args.checkpoint, args.output)
