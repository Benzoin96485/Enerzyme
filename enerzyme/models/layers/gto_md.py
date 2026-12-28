"""First-derivative MD projection of Gaussian charges on displaced sites."""
import math

import torch
from torch.autograd.function import once_differentiable

from .molecular_blocks import molecular_block_rows


def _check_sites(positions, charges, batch, widths, n_images, grad):
    # Each graph ID is read once per atom, not once per displaced site.
    if (type(n_images) is not int or n_images < 1 or charges.ndim != 2
            or positions.shape != (len(charges), 3) or batch.ndim != 1
            or len(batch) * n_images != len(charges) or widths.ndim != 1
            or (grad is not None and grad.shape != (len(charges), len(widths), charges.shape[1]))):
        raise ValueError("Expected Cartesian Gaussian sites, matching charges and one batch index per atom")


def _torch_projection(positions, charges, batch, widths, n_images, grad=None):
    """Stream receiver rows; only positions and charges persist between passes."""
    _check_sites(positions, charges, batch, widths, n_images, grad)
    rows = molecular_block_rows(positions, bytes_per_pair=160)
    n_sites, channels = charges.shape
    origin = torch.arange(n_sites, device=charges.device) // n_images
    graphs = batch.index_select(0, origin)
    if grad is None:
        out = charges.new_empty(n_sites, len(widths), channels)
    else:
        # Keep hidden batch dimensions when the VJP seed is batched.
        grad_r = grad.new_zeros(positions.shape)
        grad_q = grad.new_zeros(charges.shape)

    for start in range(0, n_sites, rows):
        block = slice(start, min(n_sites, start + rows))
        delta = positions[block, None] - positions[None, :]
        distance = torch.linalg.vector_norm(delta, dim=-1)
        excluded = (origin[block, None] == origin) | (graphs[block, None] != graphs)
        denom = distance + 1.e-6
        for k, width in enumerate(widths):
            t = distance * (0.5 / width)
            kernel = (torch.erf(t) / denom).masked_fill_(excluded, 0)
            if grad is None:
                out[block, k] = kernel @ charges
            else:
                # K is symmetric. Both input and output sites move; each
                # coordinate therefore sees the adjoints in both directions.
                g = grad[:, k].contiguous()
                grad_q[block] += kernel @ g
                derivative = ((torch.exp(-t.square()) / (math.sqrt(math.pi) * width)
                               - kernel) / denom)
                radial = derivative / distance.masked_fill(distance == 0, 1)
                weight = g[block] @ charges.T + charges[block] @ g.T
                factor = (radial * weight).masked_fill_(excluded, 0)
                grad_r[block] += (delta * factor.unsqueeze(-1)).sum(1)
    return out if grad is None else (grad_r, grad_q)


def _projection(positions, charges, batch, widths, n_images, grad=None):
    if positions.is_cuda:
        from .gto_md_triton import fused_projection
        result = fused_projection(positions, charges, batch, widths, n_images, grad)
        if result is not None:
            return result
    return _torch_projection(positions, charges, batch, widths, n_images, grad)


class GaussianSiteProjection(torch.autograd.Function):
    """Apply erf(r/2σ)/(r+ε) between all sites of distinct atoms in a graph.

    Positions and charges are FP64 so the opposing charges of a displaced
    dipole can be reduced before rounding back to the model dtype.
    """
    @staticmethod
    def forward(ctx, positions, charges, batch, widths, n_images):
        """Project charges onto Gaussian sites of other atoms in the same graph."""
        positions, charges = positions.contiguous(), charges.contiguous()
        batch, widths = batch.contiguous(), widths.contiguous()
        ctx.save_for_backward(positions, charges, batch, widths)
        ctx.n_images = n_images
        return _projection(positions, charges, batch, widths, n_images)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        positions, charges, batch, widths = ctx.saved_tensors
        dr, dq = _projection(positions, charges, batch, widths, ctx.n_images, grad)
        return dr, dq, None, None, None
