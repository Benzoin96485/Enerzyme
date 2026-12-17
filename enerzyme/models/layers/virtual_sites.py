"""Species priors and a scalar/vector readout for virtual-charge force fields."""

import torch
from torch import nn

from ._base_layer import BaseFFLayer
from ..mp.nn.mlp import gelu_mlp
from ..mp.ops import batch_size_from_counts, scatter_sum
from ..mp.ops.geometry import zero_safe_norm


class VirtualSiteEmbeddingLayer(BaseFFLayer):
    """Per-species core charge, polarizability and diffuse width (S1.2).

    Q_init_a contains symmetrized formal charges, independent of the Qa target.
    The fallback distributes Q uniformly for data without molecular topology.
    """

    def __init__(self, max_Za, require_resonant=False, pack_charges=False):
        outputs = {"initial_charge", "initial_core", "initial_alpha", "site_width"}
        if pack_charges:
            outputs.add("charge_embedding")
        super().__init__(input_fields={"Za", "Q_init_a", "Q", "batch_seg"}, output_fields=outputs)
        self.require_resonant = require_resonant
        self.pack_charges = pack_charges
        self.species = nn.Embedding(max_Za + 1, 3)
        with torch.no_grad():
            self.species.weight[:] = self.species.weight.new_tensor([1., 1., 0.])

    def get_output(self, Za, Q_init_a=None, Q=None, batch_seg=None):
        core, alpha, width = self.species(Za).unbind(-1)
        if Q_init_a is None:
            if self.require_resonant:
                raise ValueError("VirtualSiteEmbedding requires per-atom resonant charges Q_init_a")
            charge = torch.zeros_like(core)
        else:
            if Q_init_a.numel() != core.numel():
                raise ValueError("Expected one Q_init_a per atom")
            charge = Q_init_a.reshape_as(core).to(core)
        if Q is not None:
            batch = torch.zeros_like(Za) if batch_seg is None else batch_seg
            if Q_init_a is None:
                q = Q.reshape(-1).to(core)
                counts = scatter_sum(torch.ones_like(core), batch, len(q))
                charge = (q / counts.clamp_min(1))[batch]
            else:
                # Accumulate before casting to model precision. Even an FP64
                # sum cannot recover the rounding of individual FP32 thirds.
                values = Q_init_a.reshape(-1).to(device=core.device, dtype=torch.float64)
                expected = Q.reshape(-1).to(values)
                total, magnitude = scatter_sum(
                    torch.stack((values, values.abs()), dim=1), batch, len(expected)
                ).unbind(1)
                tolerance = 1.e-5 * (1 + expected.abs())
                if Q_init_a.dtype == torch.float32:
                    rounding = (0.5 * torch.finfo(torch.float32).eps) * magnitude
                    tolerance = torch.maximum(tolerance, rounding)
                error = (total - expected).abs()
                valid = (torch.isfinite(error) & (error <= tolerance)).all()
                message = "Q_init_a must sum to Q in each structure"
                if torch.compiler.is_compiling():
                    torch._assert_async(valid, message)
                elif not valid:
                    raise ValueError(message)
        fields = dict(initial_charge=charge, initial_core=core, initial_alpha=alpha,
                      site_width=0.01 + 0.19 * width.sigmoid())
        if self.pack_charges:
            fields["charge_embedding"] = torch.stack((charge, core), -1)
        return fields


class VirtualSiteReadoutLayer(BaseFFLayer):
    """Predict local energies and charge-conserving K-site parameters (S1.5)."""

    def __init__(self, dim_embedding, vector_channels, num_sites, readout_hidden=(256, 128)):
        super().__init__(input_fields={"atom_feature", "atom_vector_feature", "charge_feature",
                                       "initial_core", "initial_alpha", "batch_seg", "N"},
                         output_fields={"Ea", "E_mbd_a", "Embd", "Qa", "core_charge", "site_charge",
                                        "site_offset", "atomic_alpha", "C6"})
        if min(dim_embedding, vector_channels, num_sites, *readout_hidden) < 1:
            raise ValueError("Readout dimensions must be positive")
        self.channels, self.sites = vector_channels, num_sites
        self.project = nn.Linear(vector_channels, num_sites, bias=False)
        self.network = gelu_mlp([dim_embedding + 2 * vector_channels + 1, *readout_hidden, 5])

    def get_output(self, atom_feature, atom_vector_feature, charge_feature, initial_core, initial_alpha,
                   batch_seg=None, N=None):
        # All C charges start equal and receive the same increment (S6).
        # Keeping their sum also makes the C -> K rescaling exact for any K.
        virtual = (charge_feature - initial_core)[:, None] / self.channels
        features = torch.cat((atom_feature, zero_safe_norm(atom_vector_feature, 1),
                              initial_core[:, None], virtual.expand(-1, self.channels)), -1)
        energy, mbd, f_core, f_c6, f_alpha = self.network(features).unbind(-1)
        alpha = (initial_alpha + 0.1 * f_alpha).clamp(1.e-6, 7.)
        core = 2 * f_core.square() + 1 + 0.2 * alpha
        offset = self.project(atom_vector_feature).transpose(1, 2)
        length = offset.square().sum(-1, keepdim=True).clamp_min(1.e-16).sqrt()
        total_mbd = (mbd.sum().reshape(1) if batch_seg is None else
                     scatter_sum(mbd, batch_seg, batch_size_from_counts(N)))
        return dict(Ea=energy, E_mbd_a=mbd, Embd=total_mbd, Qa=charge_feature, core_charge=core,
                    site_charge=(charge_feature - core) / self.sites,
                    site_offset=offset * (0.8 * length.tanh() / length),
                    atomic_alpha=alpha, C6=torch.exp(4.5 + 7 * f_c6.tanh()))
