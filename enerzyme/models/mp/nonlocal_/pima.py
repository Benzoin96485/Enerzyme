"""Physics-informed multipole aggregator (Cui et al., doi:10.1038/s42256-026-01367-w).

The dipole path follows AI2BMD/ViSNet-PIMA's Chignolin and MD22 model.
The charge path uses IndMatrix and InteractionMatrix from AI2BMD-PIMA_train.
Displacements point from receiver to sender in both implementations.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..basis.envelope import smoothstep_window, validate_switch_width
from ..block import Block, BlockState
from ..nn.field_norm import VecLayerNorm
from ..nn.mlp import xavier_linear
from ..ops import scatter_sum


def multipole_kernel(vij: Tensor, cutoff: float, charges: bool, switch_width: float = 0.0) -> Tensor:
    """One block per directed pair, optionally tapered as a whole. Self terms vanish."""
    switch_width = validate_switch_width(switch_width, cutoff)
    r2 = vij.square().sum(-1, keepdim=True)
    active = (r2 > 0) & (r2 < cutoff * cutoff)
    safe_r2 = torch.where(active, r2, 1.0)
    inv = safe_r2.rsqrt() * active
    unit = vij * inv
    eye = torch.eye(3, device=vij.device, dtype=vij.dtype)
    dd = (eye - 3 * unit.unsqueeze(-1) * unit.unsqueeze(1)) * inv.pow(3).unsqueeze(-1)
    kernel = dd
    if charges:
        qd = unit * inv.square()
        top = torch.cat((inv, qd), dim=1).unsqueeze(1)
        bottom = torch.cat((-qd.unsqueeze(-1), dd), dim=2)
        kernel = torch.cat((top, bottom), dim=1)
    if switch_width:
        window = smoothstep_window(safe_r2.sqrt(), cutoff, switch_width, c3=False)
        kernel = kernel * window.unsqueeze(-1)
    return kernel


def dense_operator(kernel: Tensor, i: Tensor, j: Tensor, n: int) -> Tensor:
    """Fold the two Cartesian axes into the atom axes, summing periodic images."""
    d = kernel.shape[-1]
    pairs = scatter_sum(kernel, i * n + j, n * n)
    return pairs.view(n, n, d, d).transpose(1, 2).reshape(n * d, n * d)


@dataclass(frozen=True)
class _MultipoleRows:
    """Select the original long-range pairs, before the differentiable field."""

    cutoff: float
    before_vjp = True
    force_input_fields = ("vij_lr",)

    @property
    def force_cache_key(self):
        return "multipole_rows", self.cutoff

    def prepare(self, ctx):
        return _multipole_rows(ctx.inputs["vij_lr"], self.cutoff)


def _multipole_rows(vij, cutoff):
    return (vij.square().sum(-1) < cutoff ** 2).nonzero().flatten()


def prepare_multipoles(i, j, vij, n, dtype, cutoff, charges, backend, switch_width=0.0, *, rows=None):
    """Build a reusable dipole or charge–dipole operator for one geometry."""
    # The same operator serves all response layers and integration. Bound the
    # dense workspace and avoid allocating quadratic storage on sparse graphs.
    # Count diagonal slots when estimating occupancy. For B equal full
    # molecules the resulting fraction is 1/B, independent of atom count.
    dense = backend == "dense" or (
        backend == "auto" and n <= 1024 and i.numel() > 0
        and n * n <= 8 * (i.numel() + n)
    )
    if i.ndim != 1 or j.shape != i.shape or vij.shape != (i.numel(), 3):
        raise ValueError("PIMA expects matching idx_i, idx_j and [E, 3] vij_lr")
    i, j, vij = i.long(), j.long(), vij.to(dtype)
    if not dense:
        # A full neighbor list can extend far beyond the field radius.
        # Compact it before any [edges, components, channels] gather.
        keep = _multipole_rows(vij, cutoff) if rows is None else rows
        i, j, vij = i.index_select(0, keep), j.index_select(0, keep), vij.index_select(0, keep)
    kernel = multipole_kernel(vij, cutoff, charges, switch_width)
    operator = dense_operator(kernel, i, j, n) if dense else kernel
    return operator, i, j


def apply_multipoles(source, operator, i, j, *, response=False):
    """Contract a dense operator or reduce directed interactions onto receivers."""
    if operator.ndim == 2:
        field = (operator @ source.flatten(0, 1)).view_as(source)
    else:
        rows = operator[:, -3:] if response else operator
        messages = torch.bmm(rows, source.index_select(0, j))
        field = scatter_sum(messages, i, source.shape[0])
    return field


def _projection(width, xavier=False):
    net = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))
    if xavier:
        xavier_linear(net[0])
        xavier_linear(net[2])
    return net


class _MultipoleStep(nn.Module):
    """Apply source and receiver projections once per atom, outside the edge sum."""

    def __init__(self, width, norm, trainable, response):
        super().__init__()
        self.layernorm = nn.LayerNorm(width)
        self.vec_layernorm = VecLayerNorm(width, trainable, norm)
        self.pole = _projection(width, xavier=True)
        self.q_proj = _projection(width) if response else None

    def forward(self, x, mu, charge, operator, i, j):
        norm = self.layernorm(x)
        target = self.pole(norm).unsqueeze(1)
        moments = self.vec_layernorm(mu)
        if charge is not None:
            # Normalize the scalar and vector sectors separately with shared gains.
            q = self.vec_layernorm.normalize_field(charge)
            moments = torch.cat((q, moments), dim=1)
        source = (self.q_proj(norm).unsqueeze(1) if self.q_proj is not None else target) * moments
        field = apply_multipoles(source, operator, i, j, response=self.q_proj is not None)
        if self.q_proj is not None:
            # The bottom three rows are the 3x4 induction operator. q stays fixed.
            return mu + target * field[:, -3:]
        return x + (source * field).sum(dim=1)


class PIMABlock(Block):
    """Iterative polarization and invariant integration on the full input graph."""

    input_fields = ("idx_i", "idx_j", "vij_lr")

    def __init__(self, width, num_layers, cutoff, charges=False, norm="max_min",
                 trainable=False, backend="auto", switch_width=0.0):
        super().__init__()
        if cutoff is None or not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff_lr must be finite and positive")
        if not isinstance(num_layers, int) or num_layers < 0:
            raise ValueError("ind_num_layers must be a nonnegative integer")
        if backend not in ("auto", "dense", "sparse"):
            raise ValueError("pima_backend must be auto, dense or sparse")
        self.cutoff = cutoff
        self.switch_width = validate_switch_width(switch_width, cutoff)
        self.backend = backend
        self._vjp_rows = (_MultipoleRows(cutoff),) if backend != "dense" else ()
        self.pole = _projection(width)
        self.charge = _projection(width) if charges else None
        self.responses = nn.ModuleList(
            _MultipoleStep(width, norm, trainable, True) for _ in range(num_layers)
        )
        self.integration = _MultipoleStep(width, norm, trainable, False)

    def forward(self, state, ctx):
        x, vector = state.scalar, state.equi
        i, j, vij = (ctx.inputs.get(name) for name in self.input_fields)
        if i is None or j is None or vij is None:
            raise ValueError("PIMA requires the long-range idx_i, idx_j and vij_lr")
        n = x.shape[0]
        rows = ctx.cache.get(("multipole_rows", self.cutoff))
        operator, i, j = prepare_multipoles(
            i, j, vij, n, x.dtype, self.cutoff, self.charge is not None, self.backend, self.switch_width,
            **({"rows": rows} if rows is not None else {}),
        )
        if hasattr(self, "fn"):
            from ..recipe.vector_long import polarization_step

            result = polarization_step(self, state, ctx, operator, i, j)
            if result is not None:
                return result
        initial = self.pole(x).unsqueeze(1) * vector
        charge = None if self.charge is None else (self.charge(x) * x).unsqueeze(1)
        mu = initial
        for layer in self.responses:
            mu = layer(x, mu, charge, operator, i, j)
        scalar = self.integration(x, mu, charge, operator, i, j)
        # AI2BMD-PIMA_train uses relaxed dipoles for the scalar update only.
        return BlockState(scalar, mu if charge is None else initial, state.edge, state.aux)
