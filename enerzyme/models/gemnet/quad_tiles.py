"""Bound GemNet-Q MD workspace by processing groups of central bond receivers."""

from functools import partial
from typing import NamedTuple

import torch
from torch.utils.checkpoint import checkpoint

from ..mp.quadruplets import _reject, angle_between
from .basis import joint_zonal, md_y_lm0, real_spherical_harmonics
from .layers import _contract_edge_features


class ReceiverTile(NamedTuple):
    first_node: int
    stop_node: int
    first_bond: int
    stop_bond: int
    left_degree: int
    right_degree: int


def _geometry(vec, sender, a, b, ca, db, vectors, radial, cbf_layer, order, polar_index):
    bond = vectors[:, None, :]
    left, right = vec[ca], vec[db]
    cab = angle_between(left, bond)
    abd = angle_between(-bond, right)
    c, d = sender[ca], sender[db]
    valid = (((ca >= 0) & (c != b[:, None]))[:, :, None]
             & ((db >= 0) & (d != a[:, None]))[:, None, :]
             & (c[:, :, None] != d[:, None, :]))
    phi = angle_between(_reject(left, bond)[:, :, None], _reject(right, -bond)[:, None, :])
    radial = radial[:, None].expand(-1, db.shape[1], -1, -1).flatten(0, 1)
    cbf = cbf_layer(joint_zonal(radial, md_y_lm0(abd.flatten(), order)))
    polar = real_spherical_harmonics(cab.flatten(), torch.zeros_like(cab).flatten(), order)
    return valid, phi, cbf, polar[:, polar_index].view(*ca.shape, -1, 1)


class QuadrupletTiles:
    """Compute the explicit sum over d → b − a ← c in receiver-local tiles.

    A real harmonic separates into a polar factor at c−a−b and a sine or
    cosine of m times the unsigned dihedral. Sum each Fourier mode over d
    before multiplying by the polar factors of the individual degrees.
    """

    def __init__(self, embedding, interaction, radial, cbf, num_spherical):
        self.outer_vector = embedding.vec
        self.outer_sender = embedding.sender
        self.cbf = cbf
        self.order = num_spherical
        counts, offsets, perm = embedding.csr()
        self.edge_order = perm
        degree = int(counts.max().item())
        self.edge_slots = torch.full((embedding.num_nodes, degree), -1, device=perm.device, dtype=perm.dtype)
        self.sorted_receiver = embedding.receiver[perm]
        self.sorted_slot = torch.arange(perm.numel(), device=perm.device) - offsets[self.sorted_receiver]
        self.edge_slots[self.sorted_receiver, self.sorted_slot] = perm
        int_counts, _, central = interaction.csr()
        self.bond_vector = interaction.vec[central]
        self.bond_receiver = interaction.receiver[central]
        self.bond_sender = interaction.sender[central]
        self.radial = radial[central]
        right_degree = torch.zeros_like(counts).scatter_reduce_(
            0, interaction.receiver, counts[interaction.sender], reduce="amax")
        layout = torch.stack((int_counts, counts, right_degree), dim=1).cpu().tolist()
        self.edge_offsets = offsets.cpu().tolist()
        # Each tile contains complete receiver neighborhoods, so each
        # destination edge is contracted once. Both sides use local padding.
        self.tiles = []
        max_quads = 4_000_000 if embedding.num_edges < 65536 else 1_000_000
        first = start = bonds = left = right = 0
        for node, (incoming, n_left, n_right) in enumerate(layout):
            work = (bonds + incoming) * max(left, n_left) * max(right, n_right)
            if bonds and work > max_quads:
                self.tiles.append(ReceiverTile(first, node, start, start + bonds, left, right))
                first, start = node, start + bonds
                bonds = left = right = 0
            bonds += incoming
            left, right = max(left, n_left), max(right, n_right)
        self.tiles.append(ReceiverTile(first, embedding.num_nodes, start, start + bonds, left, right))

        # At phi=0 the positive-m channel is the polar coefficient of
        # both the sine (-m) and cosine (+m) real harmonics.
        modes = [(ell, m) for ell in range(self.order) for m in range(-ell, ell + 1)]
        self.polar_index = perm.new_tensor([ell * ell + ell + abs(m) for ell, m in modes])
        self.phase_index = perm.new_tensor([m + self.order - 1 for _, m in modes])

        # A modest protein can share angles, the validity mask and basis
        # projections across all interactions. Larger graphs stream the tiles.
        fbytes = radial.element_size()
        cache_bytes = sum((end - start) * (left * right * (fbytes + 1)
                          + fbytes * (left * self.order**2 + right * cbf.linear.out_features))
                          for _, _, start, end, left, right in self.tiles)
        self.share_geometry = (radial.is_cuda and
                               cache_bytes <= torch.cuda.get_device_properties(radial.device).total_memory // 8)
        self.geometry = {}

    def _tile(self, x, radial_w, vectors, central_radial, layer, tile, geometry):
        first, last, start, end, n_left, n_right = tile
        a, b = self.bond_receiver[start:end], self.bond_sender[start:end]
        ca, db = self.edge_slots[a, :n_left], self.edge_slots[b, :n_right]
        if geometry is None:
            geometry = _geometry(self.outer_vector, self.outer_sender, a, b, ca, db, vectors, central_radial,
                                 self.cbf, self.order, self.polar_index)
        valid, phi, cbf, harmonics = geometry
        messages = layer.scale_cbf(x[db] * layer.mlp_cbf(cbf).view(*db.shape, -1))

        # Sum each azimuthal sine/cosine times the incoming message over d;
        # it is shared by all degrees ell >= |m|. No (quadruplets, L², F)
        # tensor is needed in the forward or the force derivative.
        phase = torch.stack(
            [torch.sin(m * phi) for m in range(self.order - 1, 0, -1)] + [torch.ones_like(phi)]
            + [torch.cos(m * phi) for m in range(1, self.order)], dim=2)
        phase = (phase * valid.unsqueeze(2)).flatten(1, 2)
        summed = torch.bmm(phase, messages).view(*ca.shape, 2 * self.order - 1, -1)
        weighted = harmonics * summed[:, :, self.phase_index]
        total = x.new_zeros(last - first, *weighted.shape[1:]).index_add_(0, a - first, weighted)
        edges = slice(self.edge_offsets[first], self.edge_offsets[last])
        angular_sum = total[self.sorted_receiver[edges] - first, self.sorted_slot[edges]]
        return _contract_edge_features(radial_w, angular_sum, layer.bilinear.weight)

    def aggregate(self, x, radial_w, layer):
        # Split once so autograd joins tile gradients instead of allocating a
        # full edge-by-harmonic gradient for every tile's indexed radial slice.
        destinations = [self.edge_offsets[t.stop_node] - self.edge_offsets[t.first_node] for t in self.tiles]
        bonds = [t.stop_bond - t.first_bond for t in self.tiles]
        pieces = []
        for tile, radial, vectors, central in zip(self.tiles, radial_w.split(destinations),
                                                   self.bond_vector.split(bonds), self.radial.split(bonds)):
            if tile.first_bond == tile.stop_bond or not tile.left_degree or not tile.right_degree:
                pieces.append(x.new_zeros(radial.shape[0], layer.bilinear.units_out))
            else:
                if self.share_geometry and tile not in self.geometry:
                    _, _, start, end, n_left, n_right = tile
                    a, b = self.bond_receiver[start:end], self.bond_sender[start:end]
                    self.geometry[tile] = checkpoint(
                        _geometry, self.outer_vector, self.outer_sender, a, b,
                        self.edge_slots[a, :n_left], self.edge_slots[b, :n_right], vectors, central,
                        self.cbf, self.order, self.polar_index, use_reentrant=False, preserve_rng_state=False,
                    )
                pieces.append(checkpoint(partial(self._tile, layer=layer, tile=tile, geometry=self.geometry.get(tile)),
                                         x, radial, vectors, central, use_reentrant=False, preserve_rng_state=False))
        result = x.new_empty(x.shape[0], layer.bilinear.units_out)
        result[self.edge_order] = torch.cat(pieces)
        return result
