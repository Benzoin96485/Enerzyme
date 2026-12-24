"""Helpers for EquiformerV2 numerical parity against vendored upstream fixtures."""

from __future__ import annotations

from pathlib import Path

import torch
from numpy.testing import assert_allclose
from torch import Tensor

from .equiformer_fixture import upstream_fixture

FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "equiformer_v2_upstream"
upstream = upstream_fixture(FIXTURE_ROOT)

PARITY_HPARAMS = {
    "lmax": 2,
    "mmax": 2,
    "sphere_channels": 8,
    "attn_hidden_channels": 8,
    "num_heads": 2,
    "attn_alpha_channels": 4,
    "attn_value_channels": 4,
    "ffn_hidden_channels": 16,
    "edge_channels": 8,
    "num_rbf": 8,
    "max_Za": 16,
}


def assert_close(a: Tensor, b: Tensor, atol: float = 1e-5, rtol: float = 1e-5) -> None:
    assert_allclose(
        a.detach().cpu().numpy(),
        b.detach().cpu().numpy(),
        atol=atol,
        rtol=rtol,
    )


def build_complete_graph(num_nodes: int) -> Tensor:
    idx_i, idx_j = [], []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                idx_i.append(i)
                idx_j.append(j)
    return torch.stack(
        [torch.tensor(idx_i, dtype=torch.long), torch.tensor(idx_j, dtype=torch.long)],
        dim=0,
    )


def deterministic_edge_rot_mat(edge_distance_vec: Tensor) -> Tensor:
    from enerzyme.models.mp.equivariant import init_edge_rot_mat

    return init_edge_rot_mat(edge_distance_vec)


def _is_s2_grid_buffer(key: str) -> bool:
    return key.endswith("to_grid_mat") or key.endswith("from_grid_mat")


def copy_state_dict(dst: torch.nn.Module, src: torch.nn.Module) -> None:
    """Copy overlapping parameters; skip S² grid mats (flat vs lat-long layouts)."""
    src_sd = src.state_dict()
    dst_sd = dst.state_dict()
    missing_in_src = {
        k for k in dst_sd if k not in src_sd and not _is_s2_grid_buffer(k)
    }
    if missing_in_src:
        raise AssertionError(f"dst has keys missing from src: {missing_in_src}")
    with torch.no_grad():
        for k, dst_t in dst_sd.items():
            if _is_s2_grid_buffer(k) or k not in src_sd:
                continue
            src_t = src_sd[k]
            if dst_t.shape != src_t.shape:
                raise AssertionError(
                    f"shape mismatch for {k}: dst {tuple(dst_t.shape)} vs src {tuple(src_t.shape)}"
                )
            dst_t.copy_(src_t)


def build_so2_convolution_pair(extra_m0: int | None = None):
    """Enerzyme vs upstream SO2_Convolution with shared mapping."""
    from enerzyme.models.mp.equivariant import SO2_Convolution as EZConv
    from enerzyme.models.mp.equivariant import CoefficientMapping as EZMap
    from so2_ops import SO2_Convolution as OffConv
    from eqv2_so3 import CoefficientMappingModule as OffMap

    h = PARITY_HPARAMS
    device = torch.device("cpu")
    lmax, mmax = h["lmax"], h["mmax"]
    ez_map = EZMap([lmax], [mmax], device)
    off_map = OffMap([lmax], [mmax])
    edge_channels_list = [h["num_rbf"], h["edge_channels"], h["edge_channels"]]
    kwargs = dict(
        sphere_channels=h["sphere_channels"],
        m_output_channels=h["sphere_channels"],
        lmax_list=[lmax],
        mmax_list=[mmax],
        internal_weights=False,
        edge_channels_list=edge_channels_list,
        extra_m0_output_channels=extra_m0,
    )
    ez = EZConv(mappingReduced=ez_map, **kwargs)
    off = OffConv(mappingReduced=off_map, **kwargs)
    return ez, off, ez_map, off_map, h


def build_so3_grids_v2(lmax: int, resolution: int | None = None):
    """Component-normalized grids with mmax rescale (EquiformerV2 style)."""
    from enerzyme.models.mp.equivariant import build_so3_grid_table
    from eqv2_so3 import SO3_Grid as Off_Grid

    ez = build_so3_grid_table(
        lmax,
        normalization="component",
        resolution=resolution,
        rescale_by_mmax=True,
    )
    off = torch.nn.ModuleList()
    for lval in range(lmax + 1):
        off_m = torch.nn.ModuleList()
        for mval in range(lmax + 1):
            off_m.append(
                Off_Grid(
                    lval,
                    mval,
                    resolution=resolution,
                    normalization="component",
                )
            )
        off.append(off_m)
    return ez, off


@torch.no_grad()
def match_recipe(native, recipe, *, to_native=False):
    """Copy corresponding V2 parameters for a paired evaluation in either direction."""
    pairs = []

    def copy(src, dst):
        source = src.state_dict()
        for name, value in dst.state_dict().items():
            a, b = (value, source[name]) if to_native else (source[name], value)
            b.copy_(a.reshape_as(b))
        pairs.extend((src.get_parameter(k), p) for k, p in dst.named_parameters())

    def convolution(src, dst):
        copy(src.fc_m0, dst.fc_m0)
        for conv, linear in zip(src.so2_m_conv, dst.so2_m_linear, strict=True):
            copy(conv.fc, linear.fc)

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    seed = recipe.blocks[0].fn
    copy(native.embed.sphere_proj, seed.op_projection)
    copy(native.embed.degree.source_embedding, seed.op_source_embedding)
    copy(native.embed.degree.target_embedding, seed.op_target_embedding)
    copy(native.embed.degree.rad_func, seed.op_radial)
    for layer, target in zip(native.blocks, recipe.blocks[1:], strict=True):
        m, fn = layer.module, target.fn
        copy(m.norm_1, fn.op_normalized)
        copy(m.ga.source_embedding, fn.op_source_embedding)
        copy(m.ga.target_embedding, fn.op_target_embedding)
        radial = m.ga.rad_func if m.ga.use_m_share_rad else m.ga.so2_conv_1.rad_func
        copy(radial, fn.op_radial)
        convolution(m.ga.so2_conv_1, fn.op_so2_conv_1)
        convolution(m.ga.so2_conv_2, fn.op_so2_conv_2)
        copy(m.ga.alpha_norm, fn.op_alpha_norm)
        if to_native:
            m.ga.alpha_dot.copy_(fn.op_alpha_dot.weight)
        else:
            fn.op_alpha_dot.weight.copy_(m.ga.alpha_dot)
        pairs.append((m.ga.alpha_dot, fn.op_alpha_dot.weight))
        copy(m.ga.proj, fn.op_proj)
        copy(m.norm_2, fn.op_pre)
        copy(m.ffn.gating_linear, fn.op_gate)
        copy(m.ffn.so3_linear_1, fn.op_up)
        copy(m.ffn.so3_linear_2, fn.op_down)
    copy(native.head.norm, recipe.blocks[-1].fn.op_norm)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs
