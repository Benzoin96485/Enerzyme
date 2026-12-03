"""Receiver-local exact contractions for the GemNet-OC molecular dynamics path."""

import math
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint

from ..mp.quadruplets import _distinct_image, _reject, angle_between
from .basis import md_y_lm0
from .layers import _contract_edge_features


def _recompute(fn, *args):
    return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)


class IncomingEdges:
    """CSR edge IDs packed into neighbor slots, including periodic self images."""

    def __init__(self, graph):
        counts, self.offsets, self.edges = graph.csr()
        self.starts = self.offsets.cpu().tolist()
        self.degree = counts.cpu().tolist()
        self.counts = counts
        self.vec = graph.vec
        self.receiver = graph.receiver
        self.sender = graph.sender

    def neighbors(self, receiver, width):
        slots = self.offsets[receiver].unsqueeze(-1) + torch.arange(width, device=self.edges.device)
        valid = slots < self.offsets[receiver + 1].unsqueeze(-1)
        return self.edges[slots.masked_fill(~valid, 0)].masked_fill(~valid, -1)

    def rows(self, start, stop, width):
        receivers = torch.arange(start, stop, device=self.edges.device)
        return self.neighbors(receivers, width)


def _receiver_ranges(degrees, budget):
    """Use local maxima for padding, including the neighbors of central bonds."""
    widths = [0] * len(degrees)
    start = 0
    for node, row in enumerate(zip(*degrees)):
        outer = [max(a, b) for a, b in zip(widths, row)]
        if node > start and (node + 1 - start) * math.prod(outer) > budget:
            yield start, node, widths
            start, widths = node, list(row)
        else:
            widths = outer
    if degrees[0]:
        yield start, len(degrees[0]), widths


def _triplet_angles(left, right, ids, others, valid, order):
    left, right = left.unsqueeze(2), right.unsqueeze(1)
    active = valid & _distinct_image(ids.unsqueeze(2), left, others.unsqueeze(1), right)
    basis = md_y_lm0(angle_between(left, right), order)
    return (basis * active.unsqueeze(-1)).transpose(2, 3).flatten(1, 2).contiguous()


class OCTriplets:
    def __init__(self, dest, src, order):
        self.tiles = []
        self.dest = dest
        self.order = order
        for start, stop, (l, r) in _receiver_ranges((dest.degree, src.degree), 2_097_152 // order):
            left, right = dest.rows(start, stop, l), src.rows(start, stop, r)
            if not left.numel() or not right.numel():
                self.tiles.append((start, stop, None, None, None))
                continue
            valid = (left >= 0).unsqueeze(2) & (right >= 0).unsqueeze(1)
            basis = _recompute(_triplet_angles, dest.vec[left], src.vec[right], dest.sender[left],
                               src.sender[right], valid, order)
            self.tiles.append((start, stop, left >= 0, right, basis))

    def _tile(self, msg, basis, right, keep, radial, weight):
        neighbors = msg[right]
        summed = torch.bmm(basis, neighbors).view(*keep.shape, self.order, msg.shape[-1])[keep]
        return _contract_edge_features(radial, summed, weight)

    def aggregate(self, x, radial, layer):
        output = x.new_zeros(radial.shape[0], layer.units_out)
        ordered = radial[self.dest.edges]
        parts = []
        sizes = [self.dest.starts[stop] - self.dest.starts[start] for start, stop, *_ in self.tiles]
        for radial_tile, (start, stop, keep, right, basis) in zip(ordered.split(sizes), self.tiles):
            if basis is None:
                parts.append(x.new_zeros(radial_tile.shape[0], layer.units_out))
            else:
                parts.append(_recompute(self._tile, x, basis, right, keep, radial_tile, layer.weight))
        if parts:
            output[self.dest.edges] = torch.cat(parts)
        return output


def _quad_geometry(outer, bonds, radial, order, left, right, central, local):
    n, l = left.shape
    k, r = right.shape[1:]
    b = bonds.sender[central]
    bond = bonds.vec[central].unsqueeze(2)
    vl = outer.vec[left].unsqueeze(1)
    vr = outer.vec[right]
    cab = md_y_lm0(angle_between(vl, bond), order)
    abd = md_y_lm0(angle_between(-bond, vr), order)
    # The circular radial factor is identical for all d at a central bond.
    cbf = abd @ radial[central].transpose(-1, -2)
    a = local[:, None, None]
    c = outer.sender[left][:, None, :, None]
    d = outer.sender[right]
    valid_c = ((left[:, None, :] >= 0) & (central[:, :, None] >= 0)
               & _distinct_image(c.squeeze(-1), vl, b.unsqueeze(-1), bond))
    valid_d = (right >= 0) & _distinct_image(a, -bond, d, vr)
    active = (valid_c.unsqueeze(-1) & valid_d.unsqueeze(2)
              & _distinct_image(c, vl.unsqueeze(3), d.unsqueeze(2), (bond + vr).unsqueeze(2)))
    lp, rp = _reject(vl, bond).unsqueeze(3), _reject(vr, -bond).unsqueeze(2)
    phi = md_y_lm0(angle_between(lp, rp), order) * active.unsqueeze(-1)
    # (n, k, l, degree_phi, d) @ (n, k, d, msg)
    phi = phi.transpose(3, 4).reshape(n * k, l * order, r)
    return phi, cbf, cab

class OCQuadruplets:
    """Sum the right-neighbor messages separately for every dihedral degree.

    For each central bond, the cab factor of OC's outer Legendre basis is
    independent of d. Multiply it after contraction over the right neighbors,
    then sum central bonds before applying the destination radial projection.
    """

    def __init__(self, outer, bonds, central_radial, order):
        self.outer, self.order = outer, order
        # The checkpoint retains this callable for the force derivative. It
        # must not reference the owner of the cached geometry tensors.
        self.geometry = partial(_quad_geometry, outer, bonds, central_radial, order)
        max_right = torch.zeros_like(outer.counts).scatter_reduce_(
            0, bonds.receiver, outer.counts[bonds.sender], reduce="amax").cpu().tolist()
        layout = _receiver_ranges((outer.degree, bonds.degree, max_right), 4_194_304 // order)
        self.tiles = []
        # Small and medium systems can share the angular geometry across the
        # depth of the network; large systems recompute it in bounded slices.
        layout = list(layout)
        predicted = sum((stop - start) * l * k * r * order * central_radial.element_size()
                        for start, stop, (l, k, r) in layout)
        cache_geometry = predicted <= 512 * 1024**2
        for start, stop, (l, k, r) in layout:
            if not (l and k and r):
                self.tiles.append((start, stop, None))
                continue
            left, central = outer.rows(start, stop, l), bonds.rows(start, stop, k)
            local = torch.arange(start, stop, device=central.device)
            right = outer.neighbors(bonds.sender[central], r)
            geometry = _recompute(self.geometry, left, right, central, local) if cache_geometry else None
            self.tiles.append((start, stop, (left, right, central, local, geometry)))

    def _tile(self, x, radial, topology, layer):
        left, right, central, local, geometry = topology
        n, l = left.shape
        k, r = right.shape[1:]
        phi, cbf, cab = geometry if geometry is not None else self.geometry(left, right, central, local)
        sender = layer.scale_cbf(x[right] * layer.mlp_cbf(cbf))
        summed = torch.bmm(phi, sender.reshape(n * k, r, -1))
        summed = summed.view(n, k, l, self.order * x.shape[-1]).transpose(1, 2)
        # Contract the central bonds independently at each c->a edge.
        mixed = cab.permute(0, 2, 3, 1) @ summed
        mixed = mixed.reshape(n, l, self.order ** 2, x.shape[-1])[left >= 0]
        return _contract_edge_features(radial, mixed, layer.bilinear.weight)

    def aggregate(self, x, radial, layer):
        outer = self.outer
        output = x.new_zeros(x.shape[0], layer.bilinear.units_out)
        sizes = [outer.starts[stop] - outer.starts[start] for start, stop, _ in self.tiles]
        chunks = []
        for radial_tile, (_, _, topology) in zip(radial.split(sizes), self.tiles):
            if topology is None:
                chunks.append(x.new_zeros(radial_tile.shape[0], layer.bilinear.units_out))
            else:
                chunks.append(_recompute(partial(self._tile, layer=layer), x, radial_tile, topology))
        if chunks:
            output[outer.edges] = torch.cat(chunks)
        return output


def atom_pair_sum(nodes, radial, incoming):
    """Contract neighbor slots before combining radial and sender channels."""
    def contract(left, ids):
        valid = ids >= 0
        radial_tile = left * valid.unsqueeze(-1)
        return torch.bmm(radial_tile.transpose(1, 2), nodes[incoming.sender[ids]]).flatten(1)

    parts = []
    for start, stop, (width,) in _receiver_ranges((incoming.degree,), 2_097_152 // nodes.shape[1]):
        ids = incoming.rows(start, stop, width)
        parts.append(_recompute(contract, radial[ids], ids))
    return torch.cat(parts)
