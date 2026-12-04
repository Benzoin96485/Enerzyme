"""Bound GemNet-Q MD workspace by processing groups of central bond receivers."""

import math
from functools import lru_cache, partial
from typing import NamedTuple

import torch
from torch.nn.modules import module as nn_module
from torch.utils.checkpoint import checkpoint

from ..mp.quadruplets import _reject, angle_between
from .basis import joint_zonal, md_y_lm0, real_spherical_harmonics
from .layers import GemNetDense, _contract_edge_features
from .quad_phase import dihedral_phase


class ReceiverTile(NamedTuple):
    first_node: int
    stop_node: int
    first_bond: int
    stop_bond: int
    left_degree: int
    right_degree: int


def _fourier(angle, modes):
    phase = angle.unsqueeze(-1) * modes
    return torch.cat((torch.ones_like(angle).unsqueeze(-1), phase.cos(), phase.sin()), -1)


@lru_cache(maxsize=16)
def _polar_coefficients(order):
    # Each Y_lm(theta, 0) is a polynomial of total degree at most l in
    # sin(theta) and cos(theta). Its discrete Fourier transform on 2*lmax+1
    # equispaced samples therefore gives the exact finite expansion.
    n = 2 * order - 1
    samples = torch.arange(n, dtype=torch.float64, device="cpu") * (2 * math.pi / n)
    freq = torch.arange(1, order, dtype=samples.dtype, device="cpu")
    basis = _fourier(samples, freq).T * (2 / n)
    basis[0] *= 0.5
    polar = real_spherical_harmonics(samples, torch.zeros_like(samples), order)
    channels = [ell * ell + ell + abs(m) for ell in range(order) for m in range(-ell, ell + 1)]
    return basis @ polar[:, channels]


def _geometry(vec, sender, a, b, ca, db, vectors, radial, cbf_layer, order, coefficients, modes):
    bond = vectors[:, None, :]
    left, right = vec[ca], vec[db]
    cab = angle_between(left, bond)
    abd = angle_between(-bond, right)
    c, d = sender[ca], sender[db]
    c = c.masked_fill((ca < 0) | (c == b[:, None]), -1)
    d = d.masked_fill((db < 0) | (d == a[:, None]), -1)
    projections = (_reject(left, bond), _reject(right, -bond), c, d)
    zonal = md_y_lm0(abd.flatten(), order)
    if cbf_layer is None:
        cbf = torch.bmm(zonal.reshape(*db.shape, order), radial)
    else:
        expanded = radial[:, None].expand(-1, db.shape[1], -1, -1).flatten(0, 1)
        cbf = cbf_layer(joint_zonal(expanded, zonal))
    polar = _fourier(cab, modes) @ coefficients
    return projections, cbf, polar


class QuadrupletTiles:
    """Compute the explicit sum over d → b − a ← c in receiver-local tiles.

    A real harmonic separates into a polar factor at c−a−b and a sine or
    cosine of m times the unsigned dihedral. Sum each Fourier mode over d
    before multiplying by the polar factors of the individual degrees.
    """

    def __init__(self, embedding, interaction, radial, cbf, num_spherical, message_width=32):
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
        int_counts, int_offsets, central = interaction.csr()
        self.bond_offsets = int_offsets
        self.bond_vector = interaction.vec[central]
        self.bond_receiver = interaction.receiver[central]
        self.bond_sender = interaction.sender[central]
        # Project the radial frequencies once per central bond. Every sender at
        # the other end of the bond shares these factors across the MD stack.
        if (type(cbf) is GemNetDense and type(cbf.linear) is torch.nn.Linear and cbf.activation is None
                and cbf.linear.bias is None
                and not nn_module._global_forward_hooks and not nn_module._global_forward_pre_hooks
                and not nn_module._global_backward_hooks and not nn_module._global_backward_pre_hooks
                and all(not (m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
                             or m._compiled_call_impl is not None or "forward" in vars(m)) for m in cbf.modules())):
            weight = cbf.linear.weight.reshape(cbf.linear.out_features, *radial.shape[-2:])
            radial = torch.einsum("bln,fln->blf", radial, weight)
            self.cbf = None
        self.radial = radial[central]
        right_degree = torch.zeros_like(counts).scatter_reduce_(
            0, interaction.receiver, counts[interaction.sender], reduce="amax")
        layout = torch.stack((int_counts, counts, right_degree), dim=1).cpu().tolist()
        self.edge_offsets = offsets.cpu().tolist()
        self.bond_counts = [row[0] for row in layout]
        # Each tile contains complete receiver neighborhoods, so each
        # destination edge is contracted once. Both sides use local padding.
        self.tiles = []
        max_quads = 4_000_000
        if radial.is_cuda:
            free, _ = torch.cuda.mem_get_info(radial.device)
            reusable = torch.cuda.memory_reserved(radial.device) - torch.cuda.memory_allocated(radial.device)
            # A tile and its backward also hold both BMM operands, their
            # transposes, circular/polar features and parameter derivatives.
            phase_bytes = (2 * self.order - 1) * radial.element_size()
            max_quads = max(1, min(max_quads, (free + reusable) // (80 * max(phase_bytes, 16))))
        first = start = bonds = width = left = right = 0
        for node, (incoming, n_left, n_right) in enumerate(layout):
            # BMM pads the central-bond axis within each receiver tile.
            padded_bonds = (node - first + 1) * max(width, incoming)
            work = padded_bonds * max(left, n_left) * max(right, n_right, message_width, self.order)
            if bonds and work > max_quads:
                self.tiles.append(ReceiverTile(first, node, start, start + bonds, left, right))
                first, start = node, start + bonds
                bonds = width = left = right = 0
            bonds += incoming
            width = max(width, incoming)
            left, right = max(left, n_left), max(right, n_right)
        self.tiles.append(ReceiverTile(first, embedding.num_nodes, start, start + bonds, left, right))

        # At phi=0 the positive-m channel is the polar coefficient of
        # both the sine (-m) and cosine (+m) real harmonics.
        modes = [(ell, m) for ell in range(self.order) for m in range(-ell, ell + 1)]
        self.coefficients = _polar_coefficients(self.order).to(radial)
        self.modes = torch.arange(1, self.order, dtype=radial.dtype, device=radial.device)
        # Group harmonic channels by their signed Fourier mode. Unused degrees
        # below |m| are padding. Only the physical channels are read back.
        self.grouped_channels = perm.new_tensor([
            max(ell, abs(m)) * (max(ell, abs(m)) + 1) + m
            for m in range(1 - self.order, self.order) for ell in range(self.order)
        ])
        self.restore_channels = perm.new_tensor([(m + self.order - 1) * self.order + ell for ell, m in modes])

        # Account for two 3D projections and their atom IDs, circular filters
        # on the right, and all polar channels on the left.
        fbytes = radial.element_size()
        cache_bytes = sum((end - start) * ((left + right) * (3 * fbytes + perm.element_size())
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
                                 self.cbf, self.order, self.coefficients, self.modes)
        projections, cbf, harmonics = geometry
        messages = layer.scale_cbf(x[db] * layer.mlp_cbf(cbf).view(*db.shape, -1))

        # Sum each azimuthal sine/cosine times the incoming message over d;
        # it is shared by all degrees ell >= |m|. No (quadruplets, L², F)
        # tensor is needed in the forward or the force derivative.
        phase = dihedral_phase(*projections, self.order).flatten(1, 2)
        summed = torch.bmm(phase, messages).view(*ca.shape, 2 * self.order - 1, -1)
        # For each receiver, left neighbor and mode, multiply a matrix of
        # polar factors (degrees x central bonds) by the corresponding incoming
        # messages (central bonds x features). This contracts the central-bond
        # axis before allocating the full degree-by-feature result.
        width = max(self.bond_counts[first:last])
        previous = self.bond_offsets[first:last, None]
        following = self.bond_offsets[first + 1:last + 1, None]
        central = previous + torch.arange(width, device=a.device)
        valid = central < following
        central = (central - start).masked_fill(~valid, 0)
        nodes, neighbors, features = last - first, ca.size(1), messages.size(-1)
        phases = 2 * self.order - 1
        polar = harmonics[central][..., self.grouped_channels]
        polar = polar.masked_fill(~valid[:, :, None, None], 0.)
        polar = polar.reshape(nodes, width, neighbors, phases, self.order).permute(0, 2, 3, 4, 1)
        rhs = summed[central].permute(0, 2, 3, 1, 4)
        total = torch.bmm(polar.reshape(-1, self.order, width), rhs.reshape(-1, width, features))
        total = total.reshape(nodes, neighbors, phases * self.order, features)[:, :, self.restore_channels]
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
                        self.cbf, self.order, self.coefficients, self.modes, use_reentrant=False, preserve_rng_state=False,
                    )
                pieces.append(checkpoint(partial(self._tile, layer=layer, tile=tile, geometry=self.geometry.get(tile)),
                                         x, radial, vectors, central, use_reentrant=False, preserve_rng_state=False))
        result = x.new_empty(x.shape[0], layer.bilinear.units_out)
        result[self.edge_order] = torch.cat(pieces)
        return result
