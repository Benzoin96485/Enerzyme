"""Moving points attached to atoms, in explicit and channel-packed graphs.

Bond vectors point from receiver to sender including any periodic image.
Site displacements point back from the sender to the receiver.
The radial squash and C3 envelope follow TUCIP (see ../../tucip/LICENSE).
"""

from typing import NamedTuple

import torch

from ..basis.envelope import c3_cutoff_envelope
from .geometry import safe_norm


class SitePairs(NamedTuple):
    """Directed candidate pairs. Active rows retain their indices in the full list."""

    i: torch.Tensor  # receiver
    j: torch.Tensor
    size: int
    active: torch.Tensor | None = None

    def subset(self, rows):
        """Select candidate rows in a stable order. Keep the original edge ids."""
        active = rows if self.active is None else self.active.index_select(0, rows)
        return SitePairs(
            self.i.index_select(0, rows),
            self.j.index_select(0, rows),
            self.size,
            active,
        )

    def restore(self, previous, updated):
        """Dormant rows retain both their value and their gradient path."""
        if self.active is None:
            return updated
        return previous.index_copy(0, self.active, updated)

    def displacement(self, centers):
        return self.left(centers) - self.right(centers)

    def left(self, x):
        return x.index_select(0, self.i)

    def right(self, x):
        return x.index_select(0, self.j)

    def sum(self, x):
        return x.new_zeros((self.size, *x.shape[1:])).index_add(0, self.i, x)


@torch.no_grad()
def site_candidates(pos, batch, cutoff, motion=None):
    """Fixed Verlet candidates. Bound the temporary pair matrix for large systems."""
    indices = torch.arange(len(pos), device=pos.device)
    if not len(pos):
        return SitePairs(indices, indices, 0)
    rows, cols = [], []
    for start in range(0, len(pos), 512):
        stop = start + 512
        same = batch[start:stop, None] == batch[None, :]
        distinct = indices[start:stop, None] != indices[None, :]
        delta = pos[start:stop, None] - pos[None, :]
        radius = (
            cutoff
            if motion is None
            else cutoff + motion[start:stop, None] + motion[None, :]
        )
        i, j = torch.where(same & distinct & (delta.square().sum(-1) < radius * radius))
        rows.append(i + start)
        cols.append(j)
    return SitePairs(torch.cat(rows), torch.cat(cols), len(pos))


@torch.no_grad()
def split_support(graph, trajectory, radius):
    """Keep the union of pairs seen at any step of a reference trajectory.

    The subset keeps full-row indices for its edge state. A replay is
    valid only while the omitted graph stays outside the support.
    """
    keep = torch.zeros_like(graph.i, dtype=torch.bool)
    for centers in trajectory:
        keep |= graph.displacement(centers).square().sum(-1) < radius**2

    rows = keep.nonzero().flatten()
    return graph.subset(rows), SitePairs(graph.i[~keep], graph.j[~keep], graph.size)


def radial_tanh(v):
    s = v.square().sum(dim=-1, keepdim=True)
    near = s < 1e-4
    r = torch.where(near, 1.0, s + 1e-12).sqrt()
    small = 1 - s / 3 + (2 / 15) * s.square() - (17 / 315) * s**3
    return v * torch.where(near, small, r.tanh() / r)


def site_step(offset, update, radius, memory):
    """Bound each Cartesian channel relative to its fixed reference, not the last iterate."""
    raw = update + memory * offset
    return radius * radial_tanh(raw.transpose(1, -1)).transpose(1, -1)


def site_vectors(offset, bond, receiver):
    """Receiver sites relative to the sender nucleus, for an owner-cutoff graph."""
    ray = offset.index_select(0, receiver) - bond
    return ray, safe_norm(ray, dim=1)


def site_neighbors(left, right, bond, receiver, sender, cutoff):
    """Cross all site channels on the parent edges. Sender channels vary fastest."""
    ray = left.index_select(0, receiver) - bond
    other = right.index_select(0, sender)
    delta = (ray.unsqueeze(-1) - other.unsqueeze(-2)).flatten(2)
    distance = safe_norm(delta, dim=1)
    return delta, distance, c3_cutoff_envelope(distance / cutoff)
