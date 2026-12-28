"""Molecular SO3LR-Tauri presets with Flax weights mapped to native So3krates layers."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .interaction import EuclideanAttentionBlock, FilterNet, InteractionBlock
from ..mp.basis.angular import RealSphericalHarmonics
from ..layers.dispersion.ts_qdo import TSQDODispersionEnergyLayer

# The 2606 release fixes the layer count, heads, width and radial basis per size.
TAURI_LAYOUTS = {
    "so3lr-tauri-s-2606": (2, 4, 128, 32),
    "so3lr-tauri-m-2606": (3, 4, 128, 32),
    "so3lr-tauri-l-2606": (3, 8, 256, 64),
}
KE, BOHR, HARTREE = 14.399645351950548, 0.5291772105638411, 27.211386024367243


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def switch(r, on, off):
    t = ((r - on) / (off - on)).clamp(0, 1)
    a = torch.exp(-1 / (1 - t).clamp_min(1e-12))
    b = torch.exp(-1 / t.clamp_min(1e-12))
    return a / (a + b)


def tiled(fn, *args):
    return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)


class Weights:
    def __init__(self, arrays):
        self.arrays = arrays
        self.used = set()

    def tensor(self, key):
        self.used.add(key)
        return torch.as_tensor(self.arrays[key].copy())

    def linear(self, key):
        weight = self.tensor(key + "/kernel").T.contiguous()
        bias = key + "/bias"
        layer = nn.Linear(weight.shape[1], weight.shape[0], bias=bias in self.arrays)
        layer.weight = nn.Parameter(weight)
        if layer.bias is not None:
            layer.bias = nn.Parameter(self.tensor(bias))
        return layer

    def embed(self, key):
        return nn.Embedding.from_pretrained(self.tensor(key + "/embedding"))

    def mlp(self, prefix, first, last):
        return nn.Sequential(
            self.linear(prefix + first), nn.SiLU(), self.linear(prefix + last)
        )


class ElectronicEmbedding(nn.Module):
    def __init__(self, w, path):
        super().__init__()
        self.query, self.key, self.value = [
            w.embed(path + f"Embed_{i}") for i in range(3)
        ]
        self.residual = w.mlp(path + "Residual_0/", "layers_0", "layers_1")

    def forward(self, z, total):
        sign = int(total < 0)
        scores = F.softplus(
            (self.query(z) * self.key.weight[sign]).sum(-1) / math.sqrt(self.query.embedding_dim)
        )
        x = (total * scores / scores.sum())[:, None] * self.value.weight[sign]
        return x + self.residual(F.silu(x))


class TauriLayer(nn.Module):
    def __init__(self, w, prefix, degrees, heads, width, radial, neighbors):
        super().__init__()
        p = prefix + "attention_block/"
        filters = []
        for stream in (1, 2):
            module = FilterNet(degrees, radial, width)
            module.mlp_rbf = w.mlp(
                p, f"radial_filter{stream}_layer_1", f"radial_filter{stream}_layer_2"
            )
            module.mlp_ev = w.mlp(
                p,
                f"spherical_filter{stream}_layer_1",
                f"spherical_filter{stream}_layer_2",
            )
            filters.append(module)
        self.attention = EuclideanAttentionBlock(
            degrees, heads, width, *filters, avg_num_neighbors=neighbors,
            qk_non_linearity=rms, invariant_dtype=torch.float64,
        )
        for name, source in zip(
            ("W_q_inv", "W_k_inv", "W_v_inv", "W_q_ev", "W_k_ev"),
            ("Wq1", "Wk1", "Wv1", "Wq2", "Wk2"),
        ):
            setattr(
                self.attention,
                name,
                nn.Parameter(w.tensor(p + source).transpose(-2, -1).contiguous()),
            )
        self.exchange = InteractionBlock(degrees, width, invariant_dtype=torch.float64)
        self.exchange.linear_layer = w.linear(prefix + "exchange_block/mlp_layer_2")
        self.residual = w.mlp(prefix, "res_mlp_1_layer_1", "res_mlp_1_layer_2")

    def forward(self, x, ev, rbf, sender, receiver, harmonics, cutoff):
        dx, de = self.attention(x, ev, rbf, sender, receiver, harmonics, cutoff)
        return self.update(x, ev, dx, de)

    def tabulated(self, x, ev, radius, sender, receiver, harmonics, cutoff, coefficients, spacing,
                  layout=None):
        from .tauri_tables import radial_values

        block = self.attention
        first, second = (sender, receiver) if layout is None else (layout.first, layout.second)
        radial_inv, radial_ev = radial_values(radius, coefficients, spacing).chunk(2, dim=-1)
        differences = block.so3_conv_invariants(ev[first.resolve_neg()] - ev[second.resolve_neg()])
        w_inv = radial_inv + block.filter_net_inv.mlp_ev(differences)
        w_ev = radial_ev + block.filter_net_ev.mlp_ev(differences)
        if layout is None:
            dx, de = block._attend(x, ev, w_inv, w_ev, sender, receiver, harmonics, cutoff, False)
        else:
            from .tauri_attention import PairScores
            from .tauri_messages import WeightedMessages

            heads = x.view(-1, block.inv_heads, block.inv_head_dim)
            atoms = torch.arange(len(x), device=x.device)
            qi, ki, value, qe, ke = block._get_qkv(heads, heads, atoms, atoms)
            inv = PairScores.apply(qi, ki, w_inv, sender, layout, block.att_norm_inv)
            angular = PairScores.apply(qe, ke, w_ev, sender, layout, block.att_norm_ev)
            dx, de = WeightedMessages.apply(inv * cutoff[:, None], angular * cutoff[:, None],
                                            value, sender, receiver, harmonics, layout)
        return self.update(x, ev, dx, de)

    def update(self, x, ev, dx, de):
        x, ev = rms(x + dx), ev + de
        x = x + self.residual(F.silu(x))
        dx, de = self.exchange(x, ev)
        return x + dx, ev + de


class Tauri(nn.Module):
    def __init__(self, path, lr_cutoff=100.0, rows=64, model="so3lr-tauri-m-2606"):
        super().__init__()
        if lr_cutoff <= 2 or rows < 1:
            raise ValueError(
                "Long-range cutoff must exceed 2 angstrom and tile size must be positive"
            )
        self.lr_cutoff, self.rows = float(lr_cutoff), int(rows)
        with np.load(path, allow_pickle=False) as arrays:
            # Exports predating size selection contain the M release only.
            if str(arrays.get("static/model", "so3lr-tauri-m-2606")) != model:
                raise ValueError(f"Expected numeric {model} weights")
            keys = ("num_layers", "num_heads", "num_features", "num_radial_basis_fn")
            layers, heads, width, radial = (int(arrays["static/" + key]) for key in keys)
            if (layers, heads, width, radial) != TAURI_LAYOUTS[model]:
                raise ValueError(f"Unexpected architecture for {model}")
            degrees = tuple(int(x) for x in arrays["static/degrees"])
            neighbors = float(arrays["static/avg_num_neighbors"])
            self.cutoff = float(arrays["static/cutoff"])
            # The pair kernels expect one contiguous block per degree
            # with equal multiplicity for l=1,...,4. Each copy has its
            # own attention score even though its harmonics are shared.
            self.tabulated_layout = (heads in (4, 8) and width == 32 * heads and
                                     degrees == tuple(d for d in range(1, 5) for _ in range(heads // 4)))
            w = Weights(arrays)
            self.embedding = w.embed("feature_embeddings_0/Embed_0")
            self.electronic = nn.ModuleList(
                [
                    ElectronicEmbedding(
                        w, f"feature_embeddings_{i}/ChargeSpinEmbedSparse_0/"
                    )
                    for i in (1, 2)
                ]
            )
            self.layers = nn.ModuleList(
                [TauriLayer(w, f"layers_{i}/", degrees, heads, width, radial, neighbors)
                 for i in range(layers)]
            )
            obs = "observables_0/"
            self.local = w.mlp(obs, "energy_dense_regression", "energy_dense_final")
            self.head = int(arrays["static/head_index"])
            self.heads = nn.ModuleList()
            self.shifts = nn.ModuleList()
            for prefix, first, last in [
                (
                    obs + "electrostatic_energy/partial_charges/",
                    "charge_dense_regression_vec",
                    "charge_dense_final_vec",
                ),
                (
                    "observables_2/",
                    "hirshfeld_ratios_dense_regression",
                    "hirshfeld_ratios_dense_final",
                ),
                (
                    "observables_3/",
                    "c6_ratios_dense_regression",
                    "c6_ratios_dense_final",
                ),
            ]:
                self.heads.append(w.mlp(prefix, first, last))
                self.shifts.append(w.embed(prefix + "Embed_0"))
            for name in ("atomic_scales", "energy_offset"):
                self.register_buffer(name, w.tensor(obs + name)[:, self.head])
            for name in (
                "resid_lambdas",
                "x0_lambdas",
                "rmin",
                "repulsion_a",
                "repulsion_b",
            ):
                self.register_buffer(name, w.tensor(name))
            for name in ("dispersion_alphas", "dispersion_c6"):
                self.register_buffer(name, w.tensor("static/" + name))
            unused = {k for k in arrays if not k.startswith("static/")} - w.used
            if unused:
                raise ValueError(f"Unexpected checkpoint arrays: {sorted(unused)}")
        self.sh = RealSphericalHarmonics(degrees)
        k = torch.arange(radial, dtype=torch.float64)
        self.register_buffer("k", k)
        self.register_buffer(
            "log_binomial",
            torch.tensor(
                [math.log(math.comb(radial - 1, i)) for i in range(radial)], dtype=k.dtype
            ),
        )

    def pair_energy(self, r1, r2, q1, q2, a1, a2, c1, c2, i, j):
        rc = self.lr_cutoff
        disp = r1[:, None, :] - r2
        valid = (i[:, None] != j) & (disp.square().sum(-1) < rc**2)
        r = torch.sqrt(torch.where(valid, disp.square().sum(-1), 1.0)).to(q1)
        alpha = 0.5 * (a1[:, None] + a2)
        ca, cb, aa, ab = c1[:, None], c2, a1[:, None], a2
        c6 = 2 * ca * cb * aa * ab / (aa.square() * cb + ab.square() * ca)
        root = alpha.pow(1 / 7)
        gamma = TSQDODispersionEnergyLayer._gamma_from_root(root)
        p = 5.08 * root
        R = r / BOHR
        v = (
            -c6 / (R.pow(6) + p.pow(6))
            - 5 * c6 / gamma / (R.pow(8) + p.pow(8))
            - (245 / 8) * c6 / gamma.square() / (R.pow(10) + p.pow(10))
        )
        sig = 4.0
        vc = math.erf(rc / sig) / rc
        slope = (
            2 * rc / (sig * math.sqrt(math.pi)) * math.exp(-((rc / sig) ** 2))
            - math.erf(rc / sig)
        ) / rc**2
        phi = (
            torch.erf(r / sig) / r
            - vc
            - (1 - switch(r, 0.45 * rc, rc)) * slope * (r - rc)
        )
        energy = KE * q1[:, None] * q2 * phi + HARTREE * v * switch(r, rc - 2, rc)
        return 0.5 * torch.where(valid, energy, 0.0).double().sum()

    def initial_features(self, z, charge, spin):
        return (self.embedding(z) + self.electronic[0](z, charge)
                + self.electronic[1](z, spin)) / math.sqrt(3.0)

    def forward(self, z, pos, sender, receiver, charge, spin, *, checkpoint_attention=True,
                attention_tables=None, pair_layout=None):
        if len(z) == 0 or (z < 1).any() or (z > len(self.dispersion_c6)).any():
            raise ValueError("The Tauri dispersion tables require nuclei with Z=1..86")
        if pair_layout is not None and attention_tables is None:
            raise ValueError("Paired Tauri attention requires frozen attention tables")
        z, sender, receiver = z.resolve_neg(), sender.resolve_neg(), receiver.resolve_neg()
        x0 = self.initial_features(z, charge, spin)
        first, second = (sender, receiver) if pair_layout is None else (pair_layout.first, pair_layout.second)
        first, second = first.resolve_neg(), second.resolve_neg()
        delta = (pos[first] - pos[second]).to(x0)
        r = delta.norm(dim=-1)
        sh = self.sh(delta)
        lo = torch.minimum(z[first], z[second]) - 1
        hi = torch.maximum(z[first], z[second]) - 1
        d0 = self.rmin[lo, hi] + 0.05
        rf = torch.where(r >= d0, r, d0 - 0.05 * torch.tanh((d0 - r) / 0.05))
        if attention_tables is None:
            t = torch.exp(-0.944863062918464 * rf[:, None])
            rbf = torch.exp(
                self.log_binomial + self.k * torch.log(t) + (len(self.k) - 1 - self.k) * torch.log1p(-t)
            )
        t = r / self.cutoff
        cut = 1 - 10 * t**3 + 15 * t**4 - 6 * t**5
        x, ev = x0, x0.new_zeros(len(z), self.sh.m_tot)
        filter_radius, repulsion_cutoff = rf, cut
        if pair_layout is not None:
            from .tauri_geometry import DirectedGeometry
            rf, cut, sh = DirectedGeometry.apply(rf, cut, sh, pair_layout.edges)
        for i, layer in enumerate(self.layers):
            xin = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            if attention_tables is not None and i == 0:
                dx, de = attention_tables.messages(rf, sender, receiver, sh, cut, pair_layout)
                x, ev = layer.update(xin, ev, dx, de)
                continue
            if attention_tables is None:
                fn, args = layer, (xin, ev, rbf, sender, receiver, sh, cut)
            else:
                fn = layer.tabulated
                args = (xin, ev, filter_radius, sender, receiver, sh, cut, attention_tables.radial[i - 1],
                        attention_tables.spacing, pair_layout)
            x, ev = tiled(fn, *args) if checkpoint_attention else fn(*args)
        local = (
            self.local(x)[:, self.head] * self.atomic_scales[z] + self.energy_offset[z]
        )
        q, a, c = [
            (head(x) + shift(z)).squeeze(-1)
            for head, shift in zip(self.heads, self.shifts)
        ]
        # The unconstrained head has a large common offset. Accumulate and
        # subtract it in double precision before returning mixed-precision charges.
        raw_q = q.double()
        q = (raw_q + (charge - raw_q.sum()) / len(z)).to(q.dtype)
        a = a.abs() * self.dispersion_alphas[z - 1]
        c = c.abs() * self.dispersion_c6[z - 1]
        rep = (
            self.repulsion_a[lo, hi] * torch.exp(-self.repulsion_b[lo, hi] * r[:, None])
        ).sum(-1)
        pair_factor = 0.5 if pair_layout is None else 1.0
        # Start with the floating distance so the Coulomb coefficient follows
        # the requested precision even when atomic numbers are integer tensors.
        nuclear_factor = (z[first] * z[second]) / r
        rep = (pair_factor * KE) * nuclear_factor * rep * repulsion_cutoff * switch(r, 0.0, 1.5)
        energy = local.double().sum() + rep.double().sum()
        if pos.is_cuda and q.dtype == torch.float32 and len(z) >= 256:
            from .tauri_pairs import TauriMolecularPairs

            return energy + TauriMolecularPairs.apply(pos, q, a, c, self.lr_cutoff), q
        ids = torch.arange(len(z), device=z.device)
        for j in range(0, len(z), self.rows):
            s = slice(j, j + self.rows)
            energy = energy + tiled(
                self.pair_energy, pos[s], pos, q[s], q, a[s], a, c[s], c, ids[s], ids
            )
        return energy, q


TauriM = Tauri  # Existing callers default to the M checkpoint.
