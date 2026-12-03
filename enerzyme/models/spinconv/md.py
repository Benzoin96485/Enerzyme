"""Tiled longitude convolution for SpinConv molecular dynamics."""
import torch
from torch import nn
from torch.nn.modules import module as nn_module
from torch.utils.checkpoint import checkpoint

from ..mp.nn.activation import Swish
from ..mp.nn.md_kernels import md_cuda_enabled
from .geometry import splat_sphere


def plain_md_tree(module, tensor, classes):
    """Rebatch only standard pointwise modules without observable callbacks."""
    return (not torch.compiler.is_compiling() and md_cuda_enabled(tensor)
            and not (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
                     or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks)
            and all(type(m) in classes and not m.training and m._compiled_call_impl is None
                    and "forward" not in vars(m)
                    and not (m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
                             or m._backward_pre_hooks) for m in module.modules()))


def use_spin_tiles(spin, messages):
    conv = spin.conv
    return (not torch.compiler.is_compiling() and messages.shape[0] >= 2048
            and plain_md_tree(spin, messages, (type(spin), nn.Conv1d, nn.AvgPool1d, nn.GroupNorm, Swish))
            and type(conv) is nn.Conv1d and conv.kernel_size == (spin.n_long,)
            and conv.padding_mode == "circular" and conv.padding == (spin.n_long // 2,)
            and conv.stride == conv.dilation == (1,) and "pool_grid" not in vars(spin))


def _longitude_filter(conv):
    # Conv1d is cross-correlation: for zero-based kernel position k, the
    # sampled longitude is (l + k - padding) % length.
    width = conv.kernel_size[0]
    k = (conv.padding[0] - torch.arange(width, device=conv.weight.device)) % width
    groups = conv.groups
    impulse = conv.weight.index_select(2, k).reshape(groups, -1, conv.weight.shape[1], width)
    return torch.fft.rfft(impulse).permute(0, 3, 2, 1).contiguous()


def _longitude_conv(grid, spectrum, bias):
    edges, _, _, width = grid.shape
    groups, frequencies, inputs, outputs = spectrum.shape
    grid = grid.reshape(edges, groups, inputs, width)
    x = torch.fft.rfft(grid).permute(1, 3, 0, 2).reshape(groups * frequencies, edges, inputs)
    y = torch.bmm(x, spectrum.view(groups * frequencies, inputs, outputs))
    y = y.view(groups, frequencies, edges, outputs).permute(2, 0, 3, 1).contiguous()
    result = torch.fft.irfft(y.view(edges, groups * outputs, frequencies), n=width)
    return result if bias is None else result + bias.view(1, -1, 1)


def tiled_spin(spin, messages, projection, *, workspace_bytes=32 << 20, save_bytes=512 << 20):
    """Paint disjoint edge spheres and apply the full periodic kernel in frequency space."""
    index, weight, source = projection
    edges = messages.shape[0]
    cells = spin.n_lat * spin.n_long
    # Bound each real grid to about 32 MiB, including for FP64 configurations.
    edge_width = max(cells * messages.shape[1], spin.n_long * spin.mid_channels)
    edge_step = max(1, workspace_bytes // (edge_width * messages.element_size()))
    query = index[0] // cells
    if query.numel() and bool((query[1:] < query[:-1]).any()):
        # User-supplied splat tables may enumerate incoming edges in a different order.
        return spin.pool_grid(splat_sphere(messages, edges, spin.n_lat, spin.n_long, *projection))
    cuts = torch.arange(0, edges, edge_step, device=index.device)
    boundaries = torch.searchsorted(query, cuts).tolist() + [source.numel()]
    # Respect a caller who gave cuDNN and matrix products different FP32
    # precision policies. The native convolution can be tiled as well.
    frequency_domain = messages.dtype != torch.float32 or torch.get_float32_matmul_precision() == "highest"
    spectrum = _longitude_filter(spin.conv) if frequency_domain else None

    # The FFT is linear, but SiLU retains one full longitude scan per
    # edge for derivatives. Repaint tiles during the VJP on large graphs,
    # reusing the original, independently sampled discrete projection.
    def pool_tile(messages, corners, weights, sources, start, size):
        grid = splat_sphere(messages, size, spin.n_lat, spin.n_long, corners - start * cells,
                            weights, sources)
        if spectrum is None:
            return spin.pool_grid(grid)
        hidden = spin.act(_longitude_conv(grid, spectrum, spin.conv.bias))
        return spin.pool(hidden).reshape(size, spin.mid_channels)

    recompute = edges * spin.mid_channels * spin.n_long * messages.element_size() > save_bytes
    pieces = []
    for start, lo, hi in zip(range(0, edges, edge_step), boundaries, boundaries[1:]):
        size = min(edge_step, edges - start)
        args = (messages, index[:, lo:hi], weight[:, lo:hi], source[lo:hi], start, size)
        if recompute and torch.is_grad_enabled():
            pieces.append(checkpoint(pool_tile, *args, use_reentrant=False, preserve_rng_state=False))
        else:
            pieces.append(pool_tile(*args))
    result = torch.cat(pieces)
    return result if spectrum is None else spin.norm(result)
