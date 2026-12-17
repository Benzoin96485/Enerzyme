"""Softened harmonic-mean C6 dispersion (S10–S12)."""

import math

import torch

from .._base_layer import BaseFFLayer
from ..molecular_blocks import periodic_pairs, unique_pair_tiles, split_pair_energy, molecular_systems, prepare_molecules


def softened_c6(distance, a, b, radius):
    x2 = (distance / radius).square()
    softened = radius / 8 * (3 + x2 * (6 - x2))
    r = torch.where(distance < radius, softened, distance)
    return -(2 * a * b / (a + b)) / r.pow(6)


def _tail(c6, volume, cutoff):
    # Average harmonic-mean coefficients without an N x N matrix.
    # 1/(a+b) = integral exp(-(a+b)t) dt, with a logarithmic integration grid
    # covering the readout's full C6 range exp(-2.5) .. exp(11.5).
    log_t = torch.arange(-38, 7, 0.25, dtype=c6.dtype, device=c6.device)
    t = log_t.exp()
    basis = c6[:, None] * (-c6[:, None] * t).exp()
    total = 0.5 * (basis @ (t * basis.sum(0)))
    return -2 * math.pi / (3 * cutoff**3 * volume) * total


class SoftenedDispersionEnergyLayer(BaseFFLayer):
    _force_pair_fields = ("Ra", "batch_seg", "cell", "pbc", "N")
    _prepare_force_pairs = staticmethod(prepare_molecules)

    def __init__(self, soft_radius=6., dispersion_cutoff=9., density_tail=True,
                 pair_chunk=262144, Hartree_in_E=627.509474):
        super().__init__(input_fields={"Ra", "C6", "batch_seg", "N", "cell", "pbc", "idx_i", "idx_j", "vij_lr"},
                         output_fields={"E_disp_a"})
        if not 0 < soft_radius <= dispersion_cutoff or pair_chunk < 1:
            raise ValueError("Require 0 < soft_radius <= dispersion_cutoff and positive pair_chunk")
        self.radius, self.cutoff = soft_radius, dispersion_cutoff
        self.tail, self.pair_chunk = density_tail, pair_chunk
        self.scale = Hartree_in_E / 627.509474

    def get_output(self, Ra, C6, batch_seg=None, N=None, cell=None, pbc=None,
                   idx_i=None, idx_j=None, vij_lr=None, _pair_indices=None):
        result = torch.zeros_like(C6)
        for ids, lattice in molecular_systems(Ra, batch_seg, cell, pbc, N, _pair_indices):
            c = C6[ids]
            if lattice is None:
                pos = Ra[ids]
                energy = torch.zeros_like(c)
                for i, j in unique_pair_tiles(len(c), self.pair_chunk, Ra.device):
                    r = (pos[i] - pos[j]).norm(dim=1)
                    energy = energy + split_pair_energy(softened_c6(r, c[i], c[j], self.radius), i, j, len(c))
            else:
                i, j, vec = periodic_pairs(ids, len(Ra), idx_i, idx_j, vij_lr, self.cutoff)
                pairs = softened_c6(vec.norm(dim=1), c[i], c[j], self.radius)
                energy = split_pair_energy(pairs, i, j, len(c))
                if self.tail:
                    # S8 uses the bulk correction for energies only.
                    energy = energy + _tail(c.detach(), lattice.det().abs(), self.cutoff)
            result[ids] = self.scale * energy
        return {"E_disp_a": result}
