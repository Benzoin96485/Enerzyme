"""Optional CUDA tiles for the displaced Gaussian site projection."""
import torch

from ..mp.ops.triton_support import LAUNCH_ERRORS, requires_tensor_path, resolve_neg, toolchain_unavailable
from .gto_md import _check_sites

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _project(R, Q, Batch, Widths, G, Out, n, first_col,
                 IMAGES: tl.constexpr, WIDTHS: tl.constexpr, CHANNELS: tl.constexpr,
                 BACKWARD: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
        i = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        tile = tl.program_id(1)
        j = (first_col + tile) * COLS + tl.arange(0, COLS)
        valid_i = i < n
        valid_j = j < n
        same_graph = (tl.load(Batch + i // IMAGES, valid_i, -1)[:, None] ==
                      tl.load(Batch + j // IMAGES, valid_j, -2)[None, :])
        keep = valid_i[:, None] & valid_j[None, :] & same_graph & (i[:, None] // IMAGES != j[None, :] // IMAGES)
        dx = tl.load(R + i * 3, valid_i, 0)[:, None] - tl.load(R + j * 3, valid_j, 0)[None, :]
        dy = tl.load(R + i * 3 + 1, valid_i, 0)[:, None] - tl.load(R + j * 3 + 1, valid_j, 0)[None, :]
        dz = tl.load(R + i * 3 + 2, valid_i, 0)[:, None] - tl.load(R + j * 3 + 2, valid_j, 0)[None, :]
        distance = tl.sqrt(dx * dx + dy * dy + dz * dz)
        # Keep constants in the same precision as the displaced dipole
        # calculation, including on compilers that infer f32 for literals.
        denom = distance + tl.full((), 1.e-6, distance.dtype)
        if BACKWARD:
            # One partial per width. Sum widths after the site reductions.
            width_stride: tl.constexpr = 3 + CHANNELS
        else:
            width_stride: tl.constexpr = CHANNELS
        out = Out + (tile * n + i) * (WIDTHS * width_stride)
        for k in tl.static_range(WIDTHS):
            width = tl.load(Widths + k)
            t = distance * (0.5 / width)
            kernel = tl.where(keep, libdevice.erf(t) / denom, 0.)
            if BACKWARD:
                weight = tl.full((ROWS, COLS), 0., tl.float64)
            for c in tl.static_range(CHANNELS):
                qj = tl.load(Q + j * CHANNELS + c, valid_j, 0.)
                if BACKWARD:
                    qi = tl.load(Q + i * CHANNELS + c, valid_i, 0.)
                    gi = tl.load(G + (i * WIDTHS + k) * CHANNELS + c, valid_i, 0.)
                    gj = tl.load(G + (j * WIDTHS + k) * CHANNELS + c, valid_j, 0.)
                    weight += gi[:, None] * qj[None, :] + qi[:, None] * gj[None, :]
                    value = tl.sum(kernel * gj[None, :], 1)
                else:
                    value = tl.sum(kernel * qj[None, :], 1)
                tl.store(out + k * width_stride + c, value, valid_i)
            if BACKWARD:
                sqrt_pi = tl.full((), 1.7724538509055159, width.dtype)
                derivative = (libdevice.exp(-t * t) / (sqrt_pi * width) - kernel) / denom
                factor = tl.where(keep & (distance > 0), derivative / tl.where(distance > 0, distance, 1.) * weight, 0.)
                tl.store(out + k * width_stride + CHANNELS, tl.sum(dx * factor, 1), valid_i)
                tl.store(out + k * width_stride + CHANNELS + 1, tl.sum(dy * factor, 1), valid_i)
                tl.store(out + k * width_stride + CHANNELS + 2, tl.sum(dz * factor, 1), valid_i)


_unavailable = set()
_PARTIAL_BYTES = 64 << 20


def fused_projection(positions, charges, batch, widths, n_images, grad):
    """Reduce independent column tiles in a fixed order. Bound partials to 64 MiB."""
    if (triton is None or positions.device in _unavailable
            or requires_tensor_path(positions, charges, batch, widths, grad)):
        return None
    _check_sites(positions, charges, batch, widths, n_images, grad)
    n, channels = charges.shape
    n_widths = len(widths)
    # Avoid excessive compile-time specialization for custom projection widths.
    if (not n or not 1 <= n_widths <= 4 or not 1 <= channels <= 2
            or any(t is not None and t.device != positions.device for t in (charges, batch, widths, grad))):
        return None
    features = channels if grad is None else channels + 3
    cols, rows = 128, 8
    columns = triton.cdiv(n, cols)
    per_group = max(1, _PARTIAL_BYTES // (8 * n * n_widths * features))
    result = None
    inputs = resolve_neg(positions, charges, batch, widths, grad, contiguous=True)
    try:
        with torch.cuda.device(positions.device):
            for first in range(0, columns, per_group):
                tiles = min(per_group, columns - first)
                partial = charges.new_empty(tiles, n, n_widths, features)
                _project[(triton.cdiv(n, rows), tiles)](
                    *inputs, partial, n, first,
                    n_images, n_widths, channels, grad is not None, rows, cols,
                )
                # Use the first reduction as the accumulator. Release partials
                # before allocating the next group of column tiles.
                reduced = partial.squeeze_(0) if tiles == 1 else partial.sum(dim=0)
                result = reduced if result is None else result.add_(reduced)
                del partial, reduced
    except LAUNCH_ERRORS as error:
        if not toolchain_unavailable(error):
            raise
        _unavailable.add(positions.device)
        return None
    if grad is None:
        return result
    result = result.squeeze(1) if n_widths == 1 else result.sum(dim=1)
    return result[:, channels:], result[:, :channels]
