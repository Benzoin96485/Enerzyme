"""Inference adapters for two fixed releases. No change to shipped presets.

The energy is in eV. Both models receive a directed list (source, target)
and Cartesian displacement towards the periodic image of the source.
Only the published state_dict is used, never a positional replacement by EMA.
"""

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from enerzyme.models.mp.equivariant.rotation.so3_rotation import init_edge_rot_mat
from enerzyme.models.presets.so2 import equiformer_v3

RELEASES = {
    "mptrj": (
        "https://huggingface.co/mirror-physics/equiformer_v3/resolve/main/checkpoint/mptrj_gradient.pt",
        "59c6c23573a3b05b347662f473209d1bb1ccb5b85f6624a8f87072e7c397addf",
    ),
    "flash": (
        "https://ndownloader.figshare.com/files/65435007",
        "068ce25767d5064fae41ffac352484ae59a8544ee671607a09dffdc6d62402a2",
    ),
}


def release(path, name):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != RELEASES[name][1]:
            raise ValueError(f"Unexpected checkpoint for {name}")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    checkpoint["_release_sha256"] = RELEASES[name][1]
    return checkpoint


class MPTrj(nn.Module):
    """EquiformerV3 gradient model with the original readout and Gaussian width."""

    @torch.random.fork_rng(devices=[])
    def __init__(self, checkpoint):
        super().__init__()
        self.release_sha256 = checkpoint.get("_release_sha256")
        cfg = checkpoint["config"]["model"]
        self.cutoff = cfg["max_radius"]
        self.max_neighbors = cfg["max_neighbors"]
        self.core_params = dict(
            dim_embedding=cfg["num_channels"],
            num_rbf=cfg["num_radial_basis"],
            max_Za=cfg["max_num_elements"] - 1,
            sphere_channels=cfg["num_channels"],
            avg_degree=23.395238876342773,
            cutoff_sr=self.cutoff,
            attn_grid_resolution=cfg["attn_grid_resolution_list"],
            ffn_grid_resolution=cfg["ffn_grid_resolution_list"],
            **{
                k: cfg[k]
                for k in (
                    "num_layers",
                    "num_heads",
                    "attn_hidden_channels",
                    "attn_alpha_channels",
                    "attn_value_channels",
                    "ffn_hidden_channels",
                    "edge_channels",
                    "lmax",
                    "mmax",
                    "norm_type",
                    "use_add_merge",
                    "use_rad_l_parametrization",
                    "use_grid_mlp",
                    "use_attn_renorm",
                    "attn_activation",
                    "ffn_activation",
                    "softcap",
                )
            },
        )
        core = equiformer_v3(**self.core_params)
        self.sphere_embedding = nn.Embedding(cfg["max_num_elements"], cfg["num_channels"])
        self.distance_expansion = nn.Module()
        self.distance_expansion.register_buffer("offset", torch.empty(cfg["num_radial_basis"]))
        self.so3_rotation = core.embed.rotation
        self.edge_degree_embedding = core.embed.degree
        self.envelope = core.embed.envelope
        self.blocks = nn.ModuleList(block.module for block in core.blocks)
        self.norm = core.head.norm
        self.energy_block = nn.Module()
        self.energy_block.linear_1 = nn.Linear(cfg["num_channels"], cfg["ffn_hidden_channels"])
        self.energy_block.linear_2 = nn.Linear(cfg["ffn_hidden_channels"], 1)
        state = {k.removeprefix("module."): v for k, v in checkpoint["state_dict"].items()}
        # Upstream registers the same rotation buffers under every attention layer.
        for k in list(state):
            if ".so3_rotation." in k:
                shared = "so3_rotation." + k.split(".so3_rotation.")[1]
                torch.testing.assert_close(state.pop(k), state[shared], rtol=0, atol=0)
        self.load_state_dict(state, strict=True)
        centers = self.distance_expansion.offset
        self.coeff = -0.5 / (2.0 * (centers[1] - centers[0]).item()) ** 2
        self.register_buffer("references", checkpoint["elementrefs"]["energy"]["element_references"])
        self.scale = checkpoint["normalizers"]["energy"]["rmsd"].item()
        if checkpoint["normalizers"]["energy"]["mean"].item() or cfg["avg_num_nodes"] != 1:
            raise ValueError("unexpected energy normalization")

    def named(self, *, block_backend="recipe"):
        """Map this fixed release into a complete named potential at its current dtype and device."""
        from enerzyme.certification import load_model
        from enerzyme.certification.inputs import model_digest
        from enerzyme.models.mp.fusion import compile_layers

        params = self.core_params.copy()
        build = {k: params.pop(k) for k in ("num_rbf", "dim_embedding", "max_Za", "cutoff_sr")}
        # The release's _mem suffix checkpoints the same gated grid product.
        params["attn_activation"] = params["attn_activation"].removesuffix("_mem")
        layers = [
            dict(name="RangeSeparation"),
            dict(name="GaussianRBF", params=dict(flavor="esen", apply_cutoff_fn=False)),
            dict(name="RandomAtomEmbedding"),
            dict(name="Core", params=params),
            dict(name="SimpleReadout", params=dict(output_fields=["Ea"], head_type="two_layer",
                                                    dim_hidden=params["ffn_hidden_channels"], activation_fn="silu")),
            dict(name="AtomicAffine", params=dict(
                max_Za=len(self.references) - 1, order="scale_then_shift",
                shifts=dict(Ea=dict(values=0., learnable=False)), scales=dict(Ea=dict(values=self.scale, learnable=False)),
            )),
            dict(name="EnergyReduce"),
            dict(name="Force"),
        ]
        entry = dict(architecture="equiformer_v3", build_params=dict(build, cutoff_fn="polynomial"), layers=layers)
        weight = self.sphere_embedding.weight
        net = load_model(dict(Modelhub=dict(internal_FFs=dict(FF01=entry))), init_seed=31,
                         block_backend=block_backend, device=weight.device, dtype=weight.dtype)
        # Widen just the species references. Adding them promotes the final
        # reduction while leaving the learned readout in model precision.
        net.post_sequence[1].shifts.double()
        prefixes = {
            "sphere_embedding.": "pre_sequence.3.embedding.",
            "so3_rotation.": "embed.rotation.",
            "edge_degree_embedding.": "embed.degree.",
            "norm.": "head.norm.",
            "energy_block.linear_1.": "post_sequence.0.head.0.",
            "energy_block.linear_2.": "post_sequence.0.head.1.",
            **{f"blocks.{i}.": f"blocks.{i}.module." for i in range(len(self.blocks))},
        }
        src = self.state_dict()
        dst = {
            "pre_sequence.2.center": src.pop("distance_expansion.offset"),
            "pre_sequence.2.coeff": weight.new_tensor(self.coeff),
            "pre_sequence.2.width": weight.new_tensor(-self.coeff),
            "post_sequence.1.shifts.Ea": src.pop("references").double(),
            "post_sequence.1.scales.Ea": weight.new_full((len(self.references),), self.scale),
            # The published species embedding is already in the Core basis.
            "embed.projection.weight": torch.eye(weight.shape[1], dtype=weight.dtype, device=weight.device),
            "embed.projection.bias": weight.new_zeros(weight.shape[1]),
        }
        for key, tensor in src.items():
            (name,) = [new + key[len(old):] for old, new in prefixes.items() if key.startswith(old)]
            dst[name] = tensor
        net.load_state_dict(dst, strict=True)
        for name, tensor in net.state_dict().items():
            if not torch.equal(tensor, dst[name]):
                raise ValueError(f"MPTrj tensor changed during mapping: {name}")
        net._certification_source["weights"] = "MPTrj gradient state_dict"
        if self.release_sha256 is not None:
            net._certification_source["release_sha256"] = self.release_sha256
        net._certification_tensors_sha256 = model_digest(net)
        return compile_layers(net.requires_grad_(False))

    def forward(self, z, edge_index, vector):
        # A deterministic transverse axis makes the frame of a surviving row
        # independent of how many other edges have just disappeared.
        rotation = self.so3_rotation.for_edges(init_edge_rot_mat(vector))
        r = vector.norm(dim=1)
        window = self.envelope(r)
        basis = torch.exp(self.coeff * (r[:, None] - self.distance_expansion.offset).square())
        x = self.edge_degree_embedding(z, basis, edge_index, window, rotation=rotation)
        x = x + F.pad(self.sphere_embedding(z)[:, None], (0, 0, 0, x.shape[1] - 1))
        source, target = edge_index
        for block in self.blocks:
            x = block(x, z[source], z[target], basis, edge_index, window, rotation=rotation)
        x = self.norm(x)[:, 0]
        y = self.energy_block.linear_2(F.silu(self.energy_block.linear_1(x)))
        return self.scale * y.sum() + self.references[z].sum()


def resolved_product(a, b, target, *, gate=False):
    """Keep each allowed coupling independent until the following linear map.

    In the OAM checkpoint both outputs are grouped by degree. Convolution
    weights have that order too. Gate weights retain input-pair order.
    """
    from e3nn import o3

    paths = [
        (i, j, ir)
        for i, (_, x) in enumerate(a)
        for j, (_, y) in enumerate(b)
        if not gate or x.l >= y.l
        for ir in x * y
        if ir in target
    ]
    order = sorted(range(len(paths)), key=lambda k: paths[k][2].l)
    out = o3.Irreps([(a[paths[k][0]].mul, paths[k][2]) for k in order])
    instructions = [
        (paths[k][0], paths[k][1], order.index(k), "uuu" if gate else "uvu", True)
        for k in (range(len(paths)) if gate else order)
    ]
    return o3.TensorProduct(a, b, out, instructions, shared_weights=False, internal_weights=False)


class Flash(nn.Module):
    """EquFlashV2-OAM using the individual paths and bias-free trained radial maps."""

    def __init__(self, checkpoint):
        super().__init__()
        from e3nn import o3
        from enerzyme.models.mp.equivariant.e3nn.rms_norm import EquivariantRMSNormSH
        from enerzyme.models.mp.nn.radial_mlp import e3nn_radial_mlp

        cfg = checkpoint["config"]["model"]
        self.cutoff = cfg["cutoff"]
        self.cuton = cfg["cutoff_function"]["cutoff_on"]
        self.max_neighbors = cfg["max_neighbors"]
        # Ignore the second copy stored under compiled_model. Require every
        # uncompiled key to be accounted for, including constant buffers.
        state = {
            k.removeprefix("module.model."): v
            for k, v in checkpoint["state_dict"].items()
            if k.startswith("module.model.")
        }
        types = cfg["type_map"]
        lookup = torch.full((max(types) + 1,), -1, dtype=torch.long)
        for z, index in types.items():
            lookup[z] = index
        self.register_buffer("lookup", lookup)
        self.register_buffer("coeffs", state.pop("edge_embedding.basis_function.coeffs"))
        for key in ("scale", "shift"):
            self.register_buffer(key, state.pop("atomic_reduce.rescale_atomic_energy." + key))

        def linear(prefix, left, right):
            layer = o3.Linear(left.simplify(), right.simplify(), biases=False)
            parts = []
            for k, ins in enumerate(layer.instructions):
                param = state.pop(f"{prefix}.weights.{k}")
                if param.shape != ins.path_shape:
                    raise ValueError(f"incompatible linear map {prefix}")
                parts.append(param.flatten())
            with torch.no_grad():
                layer.weight.copy_(torch.cat(parts))
            return layer

        def norm(prefix, layout):
            layer = EquivariantRMSNormSH(layout)
            for key, ref in (
                ("balance_degree_weight", layer.balance_weight),
                ("affine_bias_idx", layer.scalar_index),
            ):
                torch.testing.assert_close(state.pop(f"{prefix}.{key}").to(ref), ref, rtol=1e-6, atol=0)
            with torch.no_grad():
                for k, p in layer.named_parameters():
                    p.copy_(state.pop(f"{prefix}.{k}"))
            return layer

        schedule = [o3.Irreps(x) for x in cfg["irreps_manual"]]
        self.width = schedule[0].dim
        self.node = o3.Linear(f"{len(types)}x0e", schedule[0])
        self.node.load_state_dict(
            {k: state.pop("node_embedding.input_linear." + k) for k in self.node.state_dict()}
        )
        harmonics = o3.Irreps.spherical_harmonics(cfg["lmax"])
        self.spherical = o3.SphericalHarmonics(harmonics, normalize=True, normalization="component")
        self.products = nn.ModuleDict()
        self.blocks = nn.ModuleList()
        conv = cfg["interaction_kwargs"]["conv_kwargs"]
        for k, (left, right) in enumerate(zip(schedule, schedule[1:])):
            i, ff = f"interaction_blocks.{k}.", f"ff_blocks.{k}."
            key = f"conv_{left.dim}_{right.dim}"
            if key not in self.products:
                self.products[key] = resolved_product(left, harmonics, right)
            op = self.products[key]
            layer = nn.Module()
            layer.key = key
            layer.norm = norm(i + "norm1", left)
            layer.first = linear(i + "self_interaction_1", left, left)
            layer.register_buffer("denominator", state.pop(i + "conv.denominator"))
            layer.radial = e3nn_radial_mlp([len(self.coeffs), *conv["weight_nn_layers"], op.weight_numel])
            layer.radial.load_state_dict(
                {p: state.pop(i + "conv.weight_nn." + p) for p in layer.radial.state_dict()}
            )
            if len(right) > 1:
                if "gate" not in self.products:
                    self.products["gate"] = resolved_product(right[1:], right, right, gate=True)
                gate = self.products["gate"]
                gates = o3.Irreps(f"{gate.weight_numel}x0e")
                doubled = o3.Irreps([(2 * m, ir) for m, ir in right[1:]])
                self.layout = tuple((m, ir.dim) for m, ir in right[1:])
                mid = gates + right[:1] + doubled
                final = right[:1] + gate.irreps_out
            else:
                mid = final = right
            layer.mid = linear(i + "self_interaction_2", op.irreps_out, mid)
            layer.last = linear(i + "self_interaction_3", final, right)
            layer.ffnorm = norm(ff + "norm2", right)
            layer.up = linear(ff + "linear_1", right, mid)
            layer.down = linear(ff + "linear_2", final, right)
            self.blocks.append(layer)
        hidden = o3.Irreps(f"{self.width//2}x0e")
        self.out1 = linear("atomic_reduce.linear_out1", schedule[-1], hidden)
        self.out2 = linear("atomic_reduce.linear_out2", hidden, o3.Irreps("1x0e"))
        if state:
            raise ValueError(f"unused model tensors {list(state)}")

    def gate(self, x):
        from enerzyme.models.mp.equivariant.e3nn.channelwise import bilinear_factors

        if x.shape[-1] == self.width:
            return F.silu(x)
        op = self.products["gate"]
        offset = op.weight_numel + self.width
        a, b = bilinear_factors(x[:, offset:], self.width, self.layout, False)
        scalars = F.silu(x[:, :offset])
        y = op(a, b, scalars[:, : op.weight_numel])
        return torch.cat([scalars[:, op.weight_numel :], y], dim=-1)

    def forward(self, z, edge_index, vector):
        from enerzyme.models.mp.basis.envelope import xplor_transition

        source, target = edge_index
        idx = self.lookup[z]
        x = self.node(F.one_hot(idx, len(self.shift)).to(vector))
        sh = self.spherical(vector)
        r = vector.norm(dim=-1)
        window = xplor_transition(r, self.cutoff, self.cuton)
        basis = (2 / self.cutoff) * torch.sin(r[:, None] * self.coeffs) / r[:, None] * window[:, None]
        for layer in self.blocks:
            tp = self.products[layer.key]
            a = layer.first(layer.norm(x))
            message = tp(a[source], sh, layer.radial(basis))
            summed = message.new_zeros((len(x), message.shape[-1])).index_add_(0, target, message)
            delta = layer.last(self.gate(layer.mid(summed / layer.denominator)))
            x = F.pad(x, (0, delta.shape[1] - x.shape[1])) + delta
            x = x + layer.down(self.gate(layer.up(layer.ffnorm(x))))
        return (self.out2(self.out1(x)).flatten() * self.scale[idx] + self.shift[idx]).sum()
