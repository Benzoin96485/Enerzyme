"""Native nonperiodic MACE-POLAR-1 presets and published state-dict mapping."""

import torch
from torch import nn
from torch.nn import functional as F
from e3nn import o3
from e3nn.nn import Gate, Activation
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from ..mp.equivariant.e3nn.construct import generated, reuse_e3nn_codegen
from ..mp.ops import one_hot
from ..layers.gto_electrostatics import (
    GaussianMultipoleEnergy,
    GaussianPotentialFeatures,
)
from .polar import PolarFieldLayer
from .blocks import GatedIrrepsMLP
from .interaction import EquivariantProductBasisBlock
from ..mp.equivariant.e3nn import reshape_irreps, tp_out_irreps_with_instructions
from ..mp.equivariant.product_sum import product_sum
from ..mp.nn.md_kernels import checkpoint_kernel_call, md_inference_kernels


def recompute(function, *args):
    if not torch.compiler.is_compiling():
        function = checkpoint_kernel_call(function)
    with set_checkpoint_early_stop(False):
        return checkpoint(
            function, *args, use_reentrant=False, preserve_rng_state=False
        )


class NormalizedMLP(nn.Module):
    def __init__(self, widths):
        super().__init__()
        layers = []
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(a, b))
            if i < len(widths) - 2:
                layers.extend([nn.LayerNorm(b), nn.SiLU()])
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DensityInteraction(nn.Module):
    """Element-conditioned interaction with the learned scalar density denominator."""

    def __init__(self, angular, nodes, species, inputs, edges):
        super().__init__()
        self.source_embedding = generated(o3.Linear, species, angular[:1])
        self.target_embedding = generated(o3.Linear, species, angular[:1])
        self.linear_up = generated(o3.Linear, inputs, edges)
        self.skip_tp = generated(o3.Linear, inputs, nodes)
        sh = o3.Irreps.spherical_harmonics(3)
        mid, instructions = tp_out_irreps_with_instructions(edges, sh, angular)
        self.conv_tp = generated(
            o3.TensorProduct,
            edges, sh, mid, instructions, shared_weights=False, internal_weights=False
        )
        self.conv_tp_weights = NormalizedMLP([1032, 64, 64, 64, self.conv_tp.weight_numel])
        self.density_fn = NormalizedMLP([1032, 64, 1])
        self.alpha = nn.Parameter(torch.empty(()))
        self.beta = nn.Parameter(torch.empty(()))
        self.gate = generated(
            Gate,
            angular[:1],
            [F.silu],
            o3.Irreps("512x0e+512x0e+512x0e"),
            [torch.sigmoid] * 3,
            angular[1:],
        )
        self.linear_res = generated(o3.Linear, edges, self.gate.irreps_in.simplify())
        self.linear_1 = generated(o3.Linear, mid, self.gate.irreps_in.simplify())
        self.linear_2 = generated(o3.Linear, angular, angular)
        self.reshape = reshape_irreps(angular)

    def forward(self, nodes, source, target, send, recv, sh, radial, cutoff, residual):
        edge = torch.cat([radial, source[send], target[recv]], dim=-1)
        density = torch.tanh(self.density_fn(edge).square()) * cutoff
        n = len(residual)
        reduced = product_sum(
            self.conv_tp, nodes, sh, self.conv_tp_weights(edge) * cutoff,
            recv, n, source=send, index_add=True,
        )
        rho = density.new_zeros(n, 1).index_add_(0, recv, density)
        h = self.linear_1(reduced) / (self.alpha + self.beta * rho) + residual
        return self.reshape(self.linear_2(self.gate(h)))


class PublishedReadout(GatedIrrepsMLP):
    def __init__(self, src, hidden, out):
        super().__init__(src, hidden, out)
        if self.gate is None:
            self.gate = generated(Activation, self.hidden_irreps, [F.silu])
        self.linear_mid = generated(
            o3.Linear,
            self.gate.irreps_out, self.gate.irreps_in, biases=True
        )
        self.linear_2 = generated(o3.Linear, self.gate.irreps_out, self.irreps_out, biases=True)


class ScalarSpinField(PolarFieldLayer):
    """The 1-S scalar node irreps produce only monopoles at every iteration.

    A linear map from the potential to the scalar node irreps consumes only
    the two radial scalar channels of each spin. Preserve the checkpoint's
    irrep layout at that interface while avoiding the unused displaced sites.
    """

    def _spin_potential(self, density, positions, batch, pairs=None):
        scalar = self.potential.md_features(density[:, :, :1], positions, batch)
        return (
            F.pad(scalar, (0, self.field_irreps.dim - scalar.shape[-1])).flatten(1)
            / self.field_feature_norms
        )


class ScalarCoulomb(GaussianMultipoleEnergy):
    def atomic_energy(self, multipoles, positions, batch, pairs=None):
        q = multipoles[:, :1]
        pair = self._md_energy(q, positions, batch)
        return pair + 0.5 * (q * self.self_overlap(q)).squeeze(-1)


class Polar1(nn.Module):
    cutoff = 6.0

    @reuse_e3nn_codegen()
    def __init__(self, path, rows=64, grouped_rows=None, model="mace-polar-1-s",
                 *, electrostatics_backend="displaced"):
        super().__init__()
        if electrostatics_backend not in ("displaced", "analytic"):
            raise ValueError("MACE-POLAR-1 requires a displaced or analytic field")
        if model == "mace-polar-1-s" and electrostatics_backend != "displaced":
            raise ValueError("Only MACE-POLAR-1-M and L support the analytic field override")
        if rows < 1:
            raise ValueError("Atom tile size must be positive")
        self.rows = rows
        self.grouped_rows = rows if grouped_rows is None else grouped_rows
        self.register_buffer("_cubic_pairs", None, persistent=False)
        self.register_buffer("_cubic_weights", None, persistent=False)
        self._cubic_key = None
        export = torch.load(path, map_location="cpu", weights_only=True)
        if export["model"] != model:
            raise ValueError(f"Expected numeric {model} weights")
        state = export["state"]
        depth = {"mace-polar-1-s": 1, "mace-polar-1-m": 2, "mace-polar-1-l": 3}[model]
        angular = o3.Irreps("512x0e+512x1o+512x2e+512x3o")
        nodes, species = angular[:depth], o3.Irreps("83x0e")
        self.sh = o3.SphericalHarmonics(list(range(4)), True, normalization="component")
        self.embed = generated(o3.Linear, species, angular[:1])
        self.interactions = nn.ModuleList()
        self.products = nn.ModuleList()
        self.readouts = nn.ModuleList()
        for i in range(depth):
            inputs = angular[:1] if i == 0 else nodes
            edges = inputs if i == 0 else o3.Irreps([(128, ir) for _, ir in nodes])
            self.interactions.append(DensityInteraction(angular, nodes, species, inputs, edges))
            self.products.append(EquivariantProductBasisBlock(angular, nodes, 3, num_elements=1))
            final_mlp = depth > 1 and i == depth - 1
            self.readouts.append(PublishedReadout(nodes, "16x0e", "0e") if final_mlp
                                 else generated(o3.Linear, nodes, "0e"))
        field_class = ScalarSpinField if depth == 1 else PolarFieldLayer
        self.field = field_class(
            82,
            feature_irreps=str(nodes),
            num_output_blocks=depth,
            field_smearing_widths=[1.5, 3.0],
            published_s_readout=True,
            electrostatics_backend=electrostatics_backend,
            field_feature_norms=state["field_feature_norms"].repeat(2).tolist(),
        )
        f = self.field
        if depth == 1:
            f.potential = GaussianPotentialFeatures(0, 1.5, 0, [1.5, 3.0], include_self=False)
            f.coulomb = ScalarCoulomb(0, 1.5, include_self=True)
        f.fukui = PublishedReadout(nodes, "16x0e", "2x0e")
        for u in f.updates:
            u.mlp = NormalizedMLP([1024, 64, 64, 64, 512])
            u.readout = PublishedReadout(
                nodes, "32x0e+32x1o", f.spin_irreps + o3.Irreps("2x0e")
            )
        h = f.nonlocal_head
        h.embed_density = generated(o3.Linear, f.spin_irreps, nodes, biases=True)
        h.embed_potential = generated(o3.Linear, f.potential_irreps, nodes, biases=True)
        h.mlp = NormalizedMLP([1024, 128, 128, 128, 1])
        for dst, src in {
            "atomic_numbers": "atomic_numbers",
            "e0": "atomic_energies_fn.atomic_energies",
            "bessel": "radial_embedding.bessel_fn.bessel_weights",
            "prefactor": "radial_embedding.bessel_fn.prefactor",
            "scale": "scale_shift.scale",
            "shift": "scale_shift.shift",
        }.items():
            self.register_buffer(dst, state[src])
        aliases = {
            "embed": "node_embedding.linear",
            "field.fukui": "fukui_source_map",
        }
        for i, readout in enumerate(self.readouts):
            aliases[f"interactions.{i}"] = f"interactions.{i}"
            aliases[f"products.{i}"] = f"products.{i}"
            aliases[f"readouts.{i}"] = f"readouts.{i}" + (".linear" if isinstance(readout, o3.Linear) else "")
            aliases[f"field.sources.linears.{i}"] = f"lr_source_maps.{i}.linear"
            aliases[f"field.mixer.linears.{i}"] = f"layer_feature_mixer.linears.{i}"
        for i in range(2):
            for dst, src in {
                "embed_potential": "potential_embedding.potential_linear",
                "embed_features": "potential_embedding.node_feats_linear",
                "embed_charges": "potential_embedding.charge_embedding",
                "species": "source_embedding",
                "mlp": "nonlinearity",
                "readout": "readout",
                "dot.tp": "dot_products",
                "modulate.tp": "tp_out",
            }.items():
                aliases[f"field.updates.{i}.{dst}"] = (
                    f"field_dependent_charges_maps.{i}.{src}"
                )
        for dst, src in {
            "embed_density": "linear_up_q",
            "embed_potential": "linear_up_v",
            "dot_density.tp": "dot_products_q",
            "dot_potential.tp": "dot_products_v",
            "mlp": "mlp",
        }.items():
            aliases["field.nonlocal_head." + dst] = "local_electron_energy." + src
        assigned = set()
        with torch.no_grad():
            for name, t in self.named_parameters():
                prefix = next(k for k in aliases if name.startswith(k + "."))
                key = aliases[prefix] + name[len(prefix) :]
                if t.shape != state[key].shape:
                    raise ValueError(f"Unexpected shape for {key}: {tuple(state[key].shape)}")
                t.copy_(state[key])
                assigned.add(key)
            # The angular basis and electrostatic constants are part of the release.
            # Reconstructing them in the current default dtype changes even
            # a subsequent FP64 calculation with identical learned weights.
            for key, buffer in self.interactions.named_buffers():
                if "._w3j_" in key:
                    buffer.copy_(state[f"interactions.{key}"])
            for i, product in enumerate(self.products):
                for key, buffer in product.named_buffers():
                    if ".U_matrix_" in key:
                        buffer.copy_(state[f"products.{i}.{key}"])
            for layer, source in ((f.potential, "electric_potential_descriptor.realspace_features"),
                                  (f.coulomb, "coulomb_energy.realspace_energy")):
                for axis in "xyz":
                    layer.get_buffer(f"shift_{axis}").copy_(state[f"{source}.{axis}"])
            for dst, src in {
                "total_width": "total_width_factors",
                "l0_factors": "l0_factors",
                "l1_factors": "l1_factors",
            }.items():
                f.potential.get_buffer(dst).copy_(
                    state["electric_potential_descriptor.realspace_features." + src]
                )
            f.coulomb.self_overlap.overlap.copy_(
                state[
                    "coulomb_energy.realspace_energy.self_interaction.overlap_constants"
                ][:f.coulomb.self_overlap.overlap.numel()]
            )
        if set(export["learned"]) != assigned:
            raise ValueError(
                f"Unmapped trainable state: {set(export['learned']) ^ assigned}"
            )

    @property
    def product(self):
        return self.products[0]

    @property
    def interaction(self):
        return self.interactions[0]

    @property
    def readout(self):
        return self.readouts[0]

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Native S state dicts saved before the multi-layer presets used
        # singular names for their sole interaction, product and readout.
        if len(self.interactions) == 1:
            for old, new in (("interaction", "interactions.0"), ("product", "products.0"),
                             ("readout", "readouts.0")):
                start = prefix + old + "."
                for key in tuple(state_dict):
                    if key.startswith(start):
                        target = prefix + new + "." + key[len(start):]
                        if target not in state_dict:
                            state_dict[target] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, z, pos, send, recv, charge, spin, *, grouped=False):
        ids = torch.searchsorted(self.atomic_numbers, z)
        if (ids >= len(self.atomic_numbers)).any() or not torch.equal(
            self.atomic_numbers[ids], z
        ):
            raise ValueError("Element missing from the pretrained species table")
        if not grouped:
            attrs = one_hot(ids, 83, pos.dtype)
            x = self.embed(attrs)
        send, recv = send.resolve_neg(), recv.resolve_neg()
        delta = pos[recv] - pos[send]
        dist = delta.norm(dim=-1, keepdim=True)
        sh = self.sh(delta[:, [1, 2, 0]])
        radial = self.prefactor * torch.sin(self.bessel * dist) / dist
        t = dist / self.cutoff
        cut = (1 - 21 * t**5 + 35 * t**6 - 15 * t**7) * (t < 1)
        if grouped:
            from .polar_grouped import grouped_features
            if len(self.products) != 1:
                raise ValueError("Grouped interaction requires MACE-POLAR-1-S")
            layers = [grouped_features(self, ids, send, recv, sh, radial, cut)]
        else:
            layers = []
            for interaction, product in zip(self.interactions, self.products):
                x = self._direct_features(interaction, product, attrs, x, pos, send, recv, sh, radial, cut)
                layers.append(x)
        features = layers[0] if len(layers) == 1 else torch.stack(layers, dim=-1)
        # The published harmonics above use (y, z, x). The displaced
        # stencil includes this permutation. Analytic Cartesian contractions
        # need the same basis explicitly, including in the coordinate VJP.
        field_pos = pos[:, [1, 2, 0]] if self.field.electrostatics_backend == "analytic" else pos
        with md_inference_kernels():
            fields = self.field.get_output(
                features, ids, field_pos, Q=pos.new_tensor([charge]), S=pos.new_tensor([spin])
            )
        local = sum(head(x).flatten() for head, x in zip(self.readouts, layers)) * self.scale + self.shift
        e = (
            self.e0[ids].sum()
            + local.sum()
            + fields["E_nonlocal_a"].sum()
            + fields["E_coulomb_a"].sum()
        )
        return e, fields["Qa"]

    def _direct_features(self, b, product, attrs, x, pos, send, recv, sh, radial, cut):
        nodes, skip = b.linear_up(x), b.skip_tp(x)
        source, target = b.source_embedding(attrs), b.target_embedding(attrs)
        res = b.linear_res(nodes)
        bounds = torch.arange(0, len(x), self.rows, device=pos.device)
        offsets = torch.searchsorted(recv, bounds).tolist() + [len(recv)]
        parts = []
        for i, start in enumerate(range(0, len(x), self.rows)):
            s = slice(start, start + self.rows)
            edges = slice(offsets[i], offsets[i + 1])
            feat = recompute(
                b,
                nodes,
                source,
                target[s],
                send[edges],
                recv[edges] - start,
                sh[edges],
                radial[edges],
                cut[edges],
                res[s],
            )
            parts.append(
                recompute(product, feat, skip[s], pos.new_ones(len(res[s]), 1))
            )
        return torch.cat(parts)


# Keep the original public constructor and its default checkpoint size.
Polar1S = Polar1
