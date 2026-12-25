"""SO(2)-equivariant convolution for DPA4 EMFA.

The quaternion frame and degree mixer are shared with spherical recipes.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from ..mp.equivariant.sph.gated import SO3GatedActivation
from ..mp.equivariant.indexing import (
    build_m_major_index,
    build_m_major_l_index,
    build_full_inv_rescale,
    get_so3_dim,
    project_D_to_m,
    project_Dt_from_m,
)
from ..mp.equivariant.so2.dynamic import DynamicRadialDegreeMixer
from ..mp.equivariant.so2.focus import FocusSO2Linear
from ..mp.aggregate import EnvelopeGated
from ..mp.nn.guards import can_inline
from ..mp.nn.md_kernels import allow_eager_kernels
from ..mp.ops import scatter_sum
from ..mp.ops.rotated_sum import rotated_sum
from ..mp.equivariant.rotation.wigner_quaternion import WignerDCalculator, quaternion_edge_frame


@dataclass
class EdgeCache:
    """Per-edge geometry cache created once per forward pass."""

    src: Tensor
    dst: Tensor
    edge_vec: Tensor
    edge_rbf: Tensor
    edge_env: Tensor
    deg: Tensor
    inv_sqrt_deg: Tensor
    D_full: Optional[Tensor] = None
    Dt_full: Optional[Tensor] = None
    edge_quat: Optional[Tensor] = None


def build_edge_cache(
    *,
    idx_i: Tensor,
    idx_j: Tensor,
    vij: Tensor,
    n_nodes: int,
    edge_rbf: Tensor,
    edge_env: Tensor,
    edge_len: Optional[Tensor] = None,
    wigner_calc: WignerDCalculator,
    random_gamma: bool = False,
    deg_norm_floor: float = 1e-7,
) -> EdgeCache:
    """Combine supplied edge features with a freshly sampled angular frame."""
    device = vij.device
    dtype = vij.dtype
    src = idx_i.long()
    dst = idx_j.long()

    D_full, Dt_full, edge_quat = quaternion_edge_frame(vij, edge_len, wigner_calc, random_gamma)

    deg = torch.zeros(n_nodes, device=device, dtype=dtype)
    deg.scatter_add_(0, dst, (edge_env.squeeze(-1) ** 2))
    inv_sqrt_deg = (1.0 / torch.sqrt(deg + deg_norm_floor)).reshape(n_nodes, 1, 1)

    return EdgeCache(
        src=src,
        dst=dst,
        edge_vec=vij,
        edge_rbf=edge_rbf,
        edge_env=edge_env,
        deg=deg,
        inv_sqrt_deg=inv_sqrt_deg,
        D_full=D_full,
        Dt_full=Dt_full,
        edge_quat=edge_quat,
    )


class SO2Convolution(nn.Module):
    """SO(2) convolution: the main message-passing operator in DPA4.

    Flow: pre_mix C->H -> rotate to local -> radial_feat A1 mix -> SO2Linear stack
    -> rotate back -> envelope-gated attn scatter -> post_mix H->C
    """

    def __init__(
        self,
        lmax: int,
        mmax: int,
        channels: int,
        n_focus: int = 1,
        focus_dim: int = 0,
        mixing_layers: int = 3,
        n_atten_head: int = 1,
        radial_so2_mode: str = "degree_channel",
        radial_so2_rank: int = 1,
        n_radial: int = 16,
        glu_activation: bool = True,
        activation: str = "silu",
        eps: float = 1e-7,
        message_node_so3: bool = False,
        inverse_rescale: str = "retained",
    ) -> None:
        super().__init__()
        self.lmax = lmax
        self.mmax = mmax
        self.channels = channels
        self.n_focus = n_focus
        self.focus_dim = focus_dim if focus_dim > 0 else channels
        self.Cf = self.focus_dim
        self.mixing_layers = mixing_layers
        self.n_atten_head = n_atten_head
        self.eps = eps
        self.fuse_edges = False
        self.aggregate = EnvelopeGated(ordered_sum=True)
        self.message_node_so3 = message_node_so3
        # n_radial kept for API compatibility with interaction/core builders.
        del n_radial

        self.ebed_dim = get_so3_dim(lmax)
        degree_idx_m = build_m_major_l_index(lmax, mmax)
        coeff_idx_m = build_m_major_index(lmax, mmax)
        self.register_buffer("coeff_index_m", torch.from_numpy(coeff_idx_m).long())
        self.register_buffer("degree_index_m", torch.from_numpy(degree_idx_m).long())
        self.inverse_rescale = inverse_rescale
        gain = build_full_inv_rescale(lmax, mmax, inverse_rescale)
        self.register_buffer("inv_rescale_full", torch.tensor(gain, dtype=torch.get_default_dtype()))
        self.D_m_trunc = int(coeff_idx_m.shape[0])

        H = n_focus * self.Cf
        self.hidden_channels = H

        self.pre_mix = nn.Linear(channels, H, bias=False)
        self.post_mix = nn.Linear(H, channels, bias=False)
        nn.init.zeros_(self.post_mix.weight)

        # Lift Core radial_feat (E, lmax+1, C) → hidden width H = F*Cf.
        self.radial_hidden_proj = nn.Linear(channels, H, bias=False)

        if radial_so2_mode != "none":
            self.radial_mixer = DynamicRadialDegreeMixer(
                lmax=lmax,
                mmax=mmax,
                channels=H,
                mode=radial_so2_mode,
                rank=radial_so2_rank,
            )
        else:
            self.radial_mixer = None

        self.so2_layers = nn.ModuleList()
        self.so2_acts = nn.ModuleList()
        for _ in range(mixing_layers):
            self.so2_layers.append(
                FocusSO2Linear(
                    lmax=lmax,
                    mmax=mmax,
                    in_channels=self.Cf,
                    out_channels=self.Cf * (2 if glu_activation else 1),
                    n_focus=n_focus,
                )
            )
            self.so2_acts.append(
                SO3GatedActivation(
                    lmax=lmax,
                    channels=self.Cf,
                    n_focus=n_focus,
                    mmax=mmax,
                    activation=activation,
                    layout="fndc",
                )
            )

        if n_atten_head > 0:
            # Radial l=0 bias into attention logits (E, F, H_attn).
            self.attn_radial_bias = nn.Linear(H, n_focus * n_atten_head, bias=False)
            self.z_bias = nn.Parameter(torch.zeros(n_focus, n_atten_head))
        else:
            self.attn_radial_bias = None

    @property
    def inverse_gain(self) -> Tensor:
        return self.inv_rescale_full

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # The historical state key is part of the public checkpoint format.
        # Only translate an identifiable gain from the opposite convention.
        key = prefix + "inv_rescale_full"
        table = state_dict.get(key)
        if (self.mmax < self.lmax and isinstance(table, Tensor) and table.is_floating_point()
                and not table.is_meta and table.shape == self.inv_rescale_full.shape):
            other = "degree" if self.inverse_rescale == "retained" else "retained"
            reference = torch.from_numpy(build_full_inv_rescale(self.lmax, self.mmax, other))
            saved = table.detach().cpu()
            rounded = torch.equal(saved, reference.float().to(saved.dtype))
            if rounded or torch.equal(saved, reference.to(saved.dtype)):
                warnings.warn(
                    f"DPA4 checkpoint contains a {other} inverse gain. Using configured "
                    f"inverse_rescale={self.inverse_rescale}, which can change energies and forces. "
                    f"Set inverse_rescale={other} to reproduce that gain.", UserWarning, stacklevel=3,
                )
                current = torch.from_numpy(build_full_inv_rescale(self.lmax, self.mmax, self.inverse_rescale))
                state_dict[key] = (current.float() if rounded else current).to(table)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _can_fuse_edges(self, x: Tensor) -> bool:
        score = self.attn_radial_bias
        return (
            not torch.compiler.is_compiling()
            and not torch.jit.is_tracing()
            and allow_eager_kernels()
            and x.device.type in ("cpu", "cuda")
            and x.dtype in (torch.float32, torch.float64)
            and not torch.is_autocast_enabled(x.device.type)
            and not torch.are_deterministic_algorithms_enabled()
            and can_inline(self)
            and (score is None or (type(score) is nn.Linear and can_inline(score)))
        )

    def forward(self, x: Tensor, edge_cache: EdgeCache, radial_feat: Tensor) -> Tensor:
        """
        Args:
            x: (N, D, C) node features in packed layout
            edge_cache: EdgeCache
            radial_feat: (E, lmax+1, C) per-edge radial features from the Core

        Returns:
            (N, D, C) updated features
        """
        N, D, C = x.shape
        src = edge_cache.src
        dst = edge_cache.dst
        E = src.shape[0]
        H = self.hidden_channels
        fused = getattr(self, "fuse_edges", False) and self._can_fuse_edges(x)
        mixer = self.radial_mixer
        compact = fused and type(mixer) is DynamicRadialDegreeMixer and can_inline(mixer)
        scale_source = compact and mixer.mode == "degree_channel" and mixer.rank == 1

        # Step 1: Pre-mix C → H=F*Cf
        x_h = self.pre_mix(x)
        if scale_source:
            # Rank one is a degree matrix times a channel diagonal.
            # Both rotation and degree mixing act independently per channel.
            x_h = x_h.reshape(N, D, H) * mixer.channel_basis
        x_h = x_h.reshape(N, D, self.n_focus, self.Cf)
        x_src = x_h[src]  # (E, D, F, Cf)

        # Step 2: Rotate source features into m-major local frame
        D_to_m = project_D_to_m(
            edge_cache.D_full, self.coeff_index_m, self.ebed_dim
        )
        x_local = torch.einsum("emd,edfc->emfc", D_to_m[:, :, :D], x_src)
        # (E, D_m, F, Cf) → (E, D_m, H) for A1 mixer
        x_local_flat = x_local.reshape(E, self.D_m_trunc, H)

        # Step 3: Expand Core radial_feat to hidden width and m-major layout
        if radial_feat.shape[0] != E or radial_feat.shape[1] != self.lmax + 1:
            raise ValueError(
                f"`radial_feat` must have shape (E, lmax+1, C)=({E}, {self.lmax + 1}, {C}), "
                f"got {tuple(radial_feat.shape)}"
            )
        rad = self.radial_hidden_proj(radial_feat)  # (E, lmax+1, H)

        # Step 4: A1 DynamicRadialDegreeMixer (or elementwise fallback)
        # Kernel generation and the attention score consume only m=0.
        # Keep the checkpoint's degree map, including its row ordering.
        degrees = self.degree_index_m[: self.lmax + 1] if compact else self.degree_index_m
        rad_m = rad.index_select(1, degrees)
        if compact:
            x_local_flat = mixer._mix_m0(x_local_flat, rad_m, basis_applied=scale_source)
        elif mixer is not None:
            x_local_flat = mixer(x_local_flat, rad_m)
        else:
            x_local_flat = x_local_flat * rad_m

        # Step 5: Focus-major SO(2) stack
        x_local = x_local_flat.reshape(E, self.D_m_trunc, self.n_focus, self.Cf)
        x_local = x_local.permute(2, 0, 1, 3).contiguous()  # (F, E, D_m, Cf)

        for so2_lin, so2_act in zip(self.so2_layers, self.so2_acts):
            residual = x_local
            y = so2_lin(x_local)
            if y.shape[-1] == 2 * self.Cf:
                nc = self.Cf
                x_local = so2_act(y[..., :nc], gate=y[..., nc:])
            else:
                x_local = so2_act(y)
            x_local = residual + x_local

        # Step 6: Rotate back + inverse-rotation rescale on full packed basis
        x_local = x_local.permute(1, 2, 0, 3).contiguous()  # (E, D_m, F, Cf)
        x_local_flat = x_local.reshape(E, self.D_m_trunc, H)
        Dt_from_m = project_Dt_from_m(
            edge_cache.Dt_full, self.coeff_index_m, self.ebed_dim
        )
        use_attention = self.attn_radial_bias is not None and self.n_atten_head > 0
        envelope = edge_cache.edge_env
        if (
            fused
            and x_local_flat.dtype == Dt_from_m.dtype == envelope.dtype == self.inverse_gain.dtype
            and (not use_attention or (
                type(self.aggregate) is EnvelopeGated
                and can_inline(self.aggregate)
                and "weights" not in vars(self.aggregate)
            ))
        ):
            # A scalar per focus commutes with the inverse rotation. Keep
            # both envelope factors: one inside DPA4's normalization and
            # another on the message. The diagonal rescale is node-local.
            weights = envelope
            if use_attention:
                logits = self.attn_radial_bias(rad_m[:, 0, :]).reshape(E, self.n_focus, self.n_atten_head)
                weights = envelope * self.aggregate.weights(logits, envelope, dst, N, self.z_bias, self.eps)
            out = rotated_sum(weights, x_local_flat, Dt_from_m[:, :D, :], dst, N)
            return self.post_mix(out * self.inverse_gain[:D].view(1, D, 1))

        x_global = torch.einsum("edm,emh->edh", Dt_from_m[:, :D, :], x_local_flat)
        x_global = x_global * self.inverse_gain[:D].view(1, D, 1)
        x_global = x_global.reshape(E, D, self.n_focus, self.Cf)

        # Step 7: Envelope + optional attention aggregation
        msg = x_global * edge_cache.edge_env.unsqueeze(-1).unsqueeze(-1)
        if use_attention:
            logits = self.attn_radial_bias(rad_m[:, 0, :]).reshape(
                E, self.n_focus, self.n_atten_head
            )
            out = self.aggregate(msg, logits, edge_cache.edge_env, dst, N, self.z_bias, self.eps)
        else:
            out = scatter_sum(msg, dst, N)
        return self.post_mix(out.reshape(N, D, H))
