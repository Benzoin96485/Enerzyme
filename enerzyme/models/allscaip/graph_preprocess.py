"""
kNN + radius graph preprocessing and angular tensors (fairchem AllScAIP layout).

Ports logic from fairchem ``data_preprocess.py`` / ``escaip/utils/graph_utils.py`` (MIT).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence

import torch
import torch.nn.functional as F
from e3nn.o3._spherical_harmonics import _spherical_harmonics
from torch import Tensor

from ..mp.basis.radial import gaussian_expansion
from ..mp.ops import safe_normalize, scatter_sum
from .radius_utils import envelope_fn
from .radius_graph import PreparedBiKNN, biknn_radius_graph_from_batch
from .smearing import SiLUSmearing
from .types import GraphAttentionData


def get_edge_distance_expansion(
    distance_function: str,
    max_radius: float,
    edge_distance_expansion_size: int,
    edge_distance: Tensor,
    device: torch.device,
    dtype: torch.dtype,
    distance_map: SiLUSmearing | None = None,
) -> Tensor:
    if distance_function == "silu":
        if distance_map is None:
            raise ValueError("SiLU distance expansion requires an initialized SiLUSmearing distance_map")
        # CPU preprocessing can supply distances to a CUDA-resident map.
        values = distance_map(edge_distance.flatten().to(distance_map.fc1.weight))
        return values.to(device=device, dtype=dtype)
    if distance_function not in ("gaussian", "sigmoid", "linear_sigmoid"):
        raise KeyError(distance_function)
    if edge_distance_expansion_size < 2 or max_radius == 0:
        raise ValueError("Distance smearing requires two distinct centers")
    offset = torch.linspace(0.0, max_radius, edge_distance_expansion_size)
    step = offset[1] - offset[0]
    offset = offset.to(device=device, dtype=dtype)
    if distance_function == "gaussian":
        # As in gaussian_grid, square the native spacing at Python double precision.
        coeff = -0.5 / (2.0 * step).double().square()
        return gaussian_expansion(edge_distance.flatten(), offset, coeff.to(device=device))
    x = (2.0 / step).to(device=device) * (edge_distance.reshape(-1, 1) - offset)
    return torch.sigmoid(x) + 0.001 * x if distance_function == "linear_sigmoid" else torch.sigmoid(x)


def get_frequency_vectors(
    hidden_size: int,
    atten_num_heads: int,
    freequency_list: Sequence[int],
    edge_direction: Tensor,
) -> Tensor:
    head_dim = hidden_size // atten_num_heads
    sum_repeats = sum(freequency_list)
    assert sum_repeats == head_dim, (
        f"Sum of freequency_list ({sum_repeats}) must equal head_dim ({head_dim})."
    )
    lmax = len(freequency_list) - 1
    repeat_dims = list(freequency_list)
    harmonics = _spherical_harmonics(
        lmax, edge_direction[..., 0], edge_direction[..., 1], edge_direction[..., 2]
    )
    components: List[Tensor] = []
    curr_idx = 0
    for _l in range(lmax + 1):
        sh_dim = 2 * _l + 1
        curr_irrep = harmonics[:, :, curr_idx : curr_idx + sh_dim] / math.sqrt(sh_dim)
        rep_count = repeat_dims[_l]
        if rep_count > 0:
            component = curr_irrep.unsqueeze(2).expand(-1, -1, rep_count, -1)
            component = component.reshape(component.shape[0], component.shape[1], -1)
            components.append(component)
        curr_idx += sh_dim
    if components:
        return torch.cat(components, dim=-1)
    return torch.zeros(
        (edge_direction.shape[0], edge_direction.shape[1], 0),
        device=edge_direction.device, dtype=edge_direction.dtype,
    )


def get_node_direction_expansion_neighbor(
    direction_vec: Tensor,
    neighbor_mask: Tensor,
    lmax: int,
) -> Tensor:
    """BOO-style node scalars per angular momentum block, shape ``(N, lmax + 1)``."""
    neighbor_mask = neighbor_mask.to(direction_vec.dtype).unsqueeze(-1)
    edge_sh = _spherical_harmonics(
        lmax=lmax,
        x=direction_vec[:, :, 0],
        y=direction_vec[:, :, 1],
        z=direction_vec[:, :, 2],
    )
    sh_index = torch.arange(lmax + 1, device=edge_sh.device)
    sh_index = torch.repeat_interleave(sh_index, 2 * sh_index + 1, output_size=(lmax + 1) ** 2)
    edge_sh = edge_sh / torch.clamp(torch.sqrt(2 * sh_index + 1), min=1e-6).unsqueeze(0).unsqueeze(0)
    masked_sh = edge_sh * neighbor_mask
    neighbor_count = neighbor_mask.sum(dim=1)
    neighbor_count = torch.clamp(neighbor_count, min=1)
    node_boo = masked_sh.sum(dim=1) / neighbor_count
    node_boo_squared = node_boo**2
    node_boo = scatter_sum(node_boo_squared, sh_index, lmax + 1, dim=-1)
    return torch.clamp(node_boo, min=1e-6).sqrt()


def radial_frequencies(distances, n_freq, r_min=0.25, r_max=30.0, dtype=None):
    return torch.logspace(math.log10(math.pi / (4.0 * r_max)), math.log10(math.pi / r_min),
                          n_freq, device=distances.device, dtype=dtype or distances.dtype)


def radial_sinc(x):
    small = x.abs() < 1e-4
    x2 = x.square()
    denom = torch.where(small, 1.0, x)
    return torch.where(small, 1 - x2 / 6 + x2.square() / 120, torch.sin(x) / denom)


def get_node_attention_mask(
    node_batch: Tensor,
    dist_pairwise: Tensor | None,
    n_freq: int = 32,
    r_min: float = 0.25,
    r_max: float = 30.0,
    use_sincx_mask: bool = True,
    single_system_no_padding: bool = False,
    dtype: torch.dtype | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if dtype is None:
        dtype = dist_pairwise.dtype if dist_pairwise is not None else torch.get_default_dtype()
    N_pad = node_batch.size(0)
    if single_system_no_padding:
        if not use_sincx_mask:
            return None, None, None
        base_mask = None
        valid_mask = torch.ones((N_pad, N_pad), dtype=torch.bool, device=node_batch.device)
    else:
        same_graph = node_batch.unsqueeze(1) == node_batch.unsqueeze(0)
        real = node_batch.unsqueeze(0) != -1
        real2 = node_batch.unsqueeze(1) != -1
        valid_mask = same_graph & real & real2
        base_mask = torch.zeros((N_pad, N_pad), dtype=dtype, device=node_batch.device)
        neg_inf = torch.finfo(base_mask.dtype).min
        base_mask = base_mask.masked_fill(~valid_mask, neg_inf)
        base_mask = base_mask.unsqueeze(0)
    if not use_sincx_mask:
        return None, base_mask, valid_mask
    if dist_pairwise is None:
        raise ValueError("dist_pairwise required when use_sincx_mask is True")
    omega = radial_frequencies(dist_pairwise, n_freq, r_min, r_max, dtype)
    x = dist_pairwise.unsqueeze(-1) * omega.view(1, 1, -1)
    if torch.compiler.is_compiling():
        return radial_sinc(x), base_mask, valid_mask
    small = x.abs() < 1e-4
    sincx = torch.empty_like(x)
    x_small = x[small]
    x2 = x_small * x_small
    sincx[small] = 1 - x2 / 6 + (x2 * x2) / 120
    sincx[~small] = torch.sin(x[~small]) / x[~small]
    return sincx, base_mask, valid_mask


def pad_batch(
    max_atoms: int,
    max_batch_size: int,
    atomic_numbers: Tensor,
    charge: Tensor | None,
    spin: Tensor | None,
    edge_direction: Tensor,
    edge_distance: Tensor,
    neighbor_index: Tensor,
    src_mask: Tensor,
    dst_mask: Tensor,
    src_index: Tensor,
    dst_index: Tensor,
    dist_pairwise: Tensor | None,
    node_batch: Tensor,
    num_graphs: int,
) -> tuple[
    Tensor,
    Tensor | None,
    Tensor | None,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor | None,
    Tensor,
]:
    _, num_nodes, _ = neighbor_index.shape
    pad_size = max_atoms - num_nodes
    if pad_size < 0:
        raise ValueError("max_atoms smaller than num_nodes")
    if max_batch_size < num_graphs:
        raise ValueError("max_batch_size smaller than num_graphs")
    atomic_numbers = F.pad(atomic_numbers, (0, pad_size), value=0)
    edge_direction = F.pad(edge_direction, (0, 0, 0, 0, 0, pad_size), value=0)
    edge_distance = F.pad(edge_distance, (0, 0, 0, pad_size), value=0)
    neighbor_index = F.pad(neighbor_index, (0, 0, 0, pad_size), value=-1)
    node_batch = F.pad(node_batch, (0, pad_size), value=-1)
    src_mask = F.pad(src_mask, (0, 0, 0, pad_size), value=float("-inf"))
    dst_mask = F.pad(dst_mask, (0, 0, 0, pad_size), value=float("-inf"))
    src_index = F.pad(src_index, (0, 0, 0, pad_size), value=-1)
    dst_index = F.pad(dst_index, (0, 0, 0, pad_size), value=-1)
    if dist_pairwise is not None:
        dist_pairwise = F.pad(dist_pairwise, (0, pad_size, 0, pad_size), value=0)
    if charge is not None:
        charge = F.pad(charge, (0, max_batch_size - num_graphs), value=0)
    else:
        charge = edge_distance.new_zeros(max_batch_size)
    if spin is not None:
        spin = F.pad(spin, (0, max_batch_size - num_graphs), value=0)
    else:
        spin = edge_distance.new_zeros(max_batch_size)
    return (
        atomic_numbers,
        charge,
        spin,
        edge_direction,
        edge_distance,
        neighbor_index,
        src_mask,
        dst_mask,
        src_index,
        dst_index,
        dist_pairwise,
        node_batch,
    )


@dataclass
class AllScAIPGraphHParams:
    """Hyperparameters for graph preprocessing (mirrors fairchem config groups)."""

    hidden_size: int = 128
    max_radius: float = 5.0
    knn_k: int = 32
    knn_soft: bool = False
    knn_sigmoid_scale: float = 0.2
    knn_lse_scale: float = 0.1
    knn_use_low_mem: bool = False
    knn_pad_size: int | None = None
    use_envelope: bool = True
    distance_function: str = "gaussian"
    edge_distance_expansion_size: int = 8
    edge_direction_expansion_size: int = 3
    node_direction_expansion_size: int = 3
    atten_num_heads: int = 4
    freequency_list: List[int] | None = None
    use_freq_mask: bool = True
    use_node_path: bool = True
    use_sincx_mask: bool = True
    attn_num_freq: int = 32
    single_system_no_padding: bool = False
    use_padding: bool = False
    max_atoms: int | None = None
    max_batch_size: int | None = None
    preprocess_on_cpu: bool = False
    pbc: bool = False


def _default_freequency_list(head_dim: int, lmax: int) -> List[int]:
    nlev = lmax + 1
    base = head_dim // nlev
    out = [base] * nlev
    out[-1] += head_dim - sum(out)
    return out


def build_graph_attention_data(
    Ra: Tensor,
    Za: Tensor,
    batch_seg: Tensor | None,
    hparams: AllScAIPGraphHParams | None = None,
    charge: Tensor | None = None,
    spin: Tensor | None = None,
    cell: Tensor | None = None,
    prepared: PreparedBiKNN | None = None,
    distance_map: SiLUSmearing | None = None,
) -> GraphAttentionData:
    """
    Build ``GraphAttentionData`` from Enerzyme fields (positions, species, batch).

    Tensor layout matches fairchem ``data_preprocess_radius_graph`` output.
    """
    hp = hparams or AllScAIPGraphHParams()
    if batch_seg is None:
        batch_seg = torch.zeros(Ra.shape[0], dtype=torch.long, device=Ra.device)
    original_device = Ra.device
    if hp.preprocess_on_cpu and original_device.type == "cuda":
        Ra = Ra.cpu()
        Za = Za.cpu()
        batch_seg = batch_seg.cpu()
        if charge is not None:
            charge = charge.cpu()
        if spin is not None:
            spin = spin.cpu()
        if cell is not None:
            cell = cell.cpu()
        work_device = torch.device("cpu")
    else:
        work_device = original_device

    if Ra.dtype in (torch.float16, torch.bfloat16):
        Ra = Ra.float()
    Za = Za.to(device=work_device)
    batch_seg = batch_seg.to(device=work_device)
    num_graphs = len(prepared.sizes) if prepared is not None else int(batch_seg.max().item()) + 1
    num_nodes = Za.shape[0]
    if hp.single_system_no_padding and (num_graphs != 1 or hp.use_padding):
        raise ValueError("single_system_no_padding requires one unpadded system")

    head_dim = hp.hidden_size // hp.atten_num_heads
    lmax_edge = hp.edge_direction_expansion_size - 1
    lmax_node = hp.node_direction_expansion_size - 1
    freq_list = hp.freequency_list
    if freq_list is None:
        freq_list = _default_freequency_list(head_dim, lmax_edge)

    need_dist_pairwise = hp.use_node_path and hp.use_sincx_mask

    (
        dist_pairwise,
        disp,
        src_env,
        dst_env,
        src_index,
        dst_index,
        neighbor_index,
    ) = biknn_radius_graph_from_batch(
        Ra,
        batch_seg,
        hp.max_radius,
        hp.knn_k,
        knn_soft=hp.knn_soft,
        knn_sigmoid_scale=hp.knn_sigmoid_scale,
        knn_lse_scale=hp.knn_lse_scale,
        knn_use_low_mem=hp.knn_use_low_mem,
        knn_pad_size=hp.knn_pad_size,
        # pad_batch must see the real atom count so coordinates, species,
        # masks and pair distances all gain the same number of rows.
        max_atoms=None,
        compute_dist_pairwise=need_dist_pairwise,
        cell=cell,
        pbc=hp.pbc,
        prepared=prepared,
    )

    edge_direction = safe_normalize(disp, dim=-1)
    edge_distance = torch.linalg.vector_norm(disp, dim=-1)
    # Disabling the smooth envelope keeps the hard attention mask. The
    # rank tables use +inf to represent absent entries, never valid logits.
    src_mask = envelope_fn(src_env, hp.use_envelope)
    dst_mask = envelope_fn(dst_env, hp.use_envelope)

    atomic_numbers = Za.long()
    node_batch = batch_seg

    if hp.use_padding:
        if hp.max_atoms is None or hp.max_batch_size is None:
            raise ValueError("use_padding requires max_atoms and max_batch_size")
        (
            atomic_numbers,
            charge_t,
            spin_t,
            edge_direction,
            edge_distance,
            neighbor_index,
            src_mask,
            dst_mask,
            src_index,
            dst_index,
            dist_pairwise,
            node_batch,
        ) = pad_batch(
            hp.max_atoms,
            hp.max_batch_size,
            atomic_numbers,
            charge,
            spin,
            edge_direction,
            edge_distance,
            neighbor_index,
            src_mask,
            dst_mask,
            src_index,
            dst_index,
            dist_pairwise,
            node_batch,
            num_graphs,
        )
        max_num_nodes = hp.max_atoms
        max_batch_size = hp.max_batch_size
    else:
        if charge is None:
            charge_t = torch.zeros(num_graphs, dtype=Ra.dtype, device=work_device)
        else:
            charge_t = charge.to(device=work_device, dtype=Ra.dtype)
            if charge_t.dim() == 0:
                charge_t = charge_t.expand(num_graphs)
        if spin is None:
            spin_t = torch.zeros(num_graphs, dtype=Ra.dtype, device=work_device)
        else:
            spin_t = spin.to(device=work_device, dtype=Ra.dtype)
            if spin_t.dim() == 0:
                spin_t = spin_t.expand(num_graphs)
        max_num_nodes = num_nodes
        max_batch_size = num_graphs

    edge_distance_expansion = get_edge_distance_expansion(
        hp.distance_function,
        hp.max_radius,
        hp.edge_distance_expansion_size,
        edge_distance,
        work_device,
        Ra.dtype,
        distance_map,
    ).view(edge_distance.shape[0], edge_distance.shape[1], hp.edge_distance_expansion_size)

    edge_direction_expansion = _spherical_harmonics(
        lmax=lmax_edge,
        x=edge_direction[:, :, 0],
        y=edge_direction[:, :, 1],
        z=edge_direction[:, :, 2],
    )

    node_direction_expansion = get_node_direction_expansion_neighbor(
        direction_vec=edge_direction,
        neighbor_mask=src_mask != float("-inf"),
        lmax=lmax_node,
    )

    if hp.use_freq_mask:
        frequency_vectors = get_frequency_vectors(
            hp.hidden_size,
            hp.atten_num_heads,
            freq_list,
            edge_direction,
        )
    else:
        frequency_vectors = None

    # In a single unpadded system every global-attention key is valid. Delay
    # the radial features until the attention layer can consume one query tile.
    from ..mp.nn.md_kernels import md_cuda_enabled
    tiled_distances = None
    if (not torch.compiler.is_compiling() and need_dist_pairwise and num_graphs == 1
            and not hp.use_padding and not hp.single_system_no_padding and md_cuda_enabled(Ra)
            and dist_pairwise.numel() * hp.attn_num_freq * Ra.element_size() > (64 << 20)):
        tiled_distances = dist_pairwise
        sincx = base_mask = valid_mask = None
    elif hp.use_node_path:
        sincx, base_mask, valid_mask = get_node_attention_mask(
            node_batch,
            dist_pairwise,
            hp.attn_num_freq,
            use_sincx_mask=hp.use_sincx_mask,
            single_system_no_padding=hp.single_system_no_padding,
            dtype=Ra.dtype,
        )
    else:
        sincx = None
        base_mask = None
        valid_mask = None

    node_batch = node_batch.masked_fill(node_batch == -1, 0)

    node_indices = torch.arange(max_num_nodes, device=work_device)
    node_padding_mask = (node_indices < num_nodes).to(Ra.dtype)

    x = GraphAttentionData(
        atomic_numbers=atomic_numbers,
        charge=charge_t,
        spin=spin_t,
        node_direction_expansion=node_direction_expansion,
        edge_distance_expansion=edge_distance_expansion,
        edge_direction_expansion=edge_direction_expansion,
        edge_direction=edge_direction,
        src_neighbor_attn_mask=src_mask,
        dst_neighbor_attn_mask=dst_mask,
        src_index=src_index,
        dst_index=dst_index,
        frequency_vectors=frequency_vectors,
        node_base_attn_mask=base_mask,
        node_sincx_matrix=sincx,
        node_pair_distances=tiled_distances,
        node_valid_mask=valid_mask,
        neighbor_index=neighbor_index,
        node_batch=node_batch,
        node_padding_mask=node_padding_mask,
        max_batch_size=max_batch_size,
        num_graphs=num_graphs,
        max_num_nodes=max_num_nodes,
        num_nodes=num_nodes,
    )
    if hp.preprocess_on_cpu and original_device.type == "cuda":
        x = x.to(original_device)
    return x
