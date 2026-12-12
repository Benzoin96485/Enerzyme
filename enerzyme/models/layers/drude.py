"""Virtual-site electrostatics with self-consistent QMPFF Drude oscillators."""

import math

import torch
from torch.utils.checkpoint import checkpoint

from ._base_layer import BaseFFLayer
from .u_series import USeriesMesh, soft_kernel
from .molecular_blocks import periodic_pairs, unique_pair_tiles, split_pair_energy, molecular_systems


def diffuse_kernel(r2, width):
    """S9, with zero width for point pairs and r clamped at 0.1 Å."""
    r = r2.clamp_min(0.01).sqrt()
    x = r / width.clamp_min(0.01)
    polynomial = 1 + x * (11 / 16 + x * (3 / 16 + x / 48))
    return torch.where(width > 0, 1 - polynomial * (-x).exp(), 1.) / r


def _pair_width(wi, wj, sites):
    """Point-point, point-diffuse and diffuse-diffuse mixing rules."""
    mixed = ((wi.square() + wj.square()) * 0.5).sqrt()
    k = sites - 1
    first = torch.cat((torch.zeros_like(wi[:, None]), wj[:, None].expand(-1, k)), 1)
    rest = torch.cat((wi[:, None], mixed[:, None].expand(-1, k)), 1)
    return torch.cat((first[:, None], rest[:, None].expand(-1, k, -1)), 1)


def _solve(field, offset, charge, alpha, depth, tol, steps, replay=None):
    """Anderson mixing of the analytic inverse QMPFF spring response."""
    k = offset.shape[1]
    active = charge.abs() > 1.e-12
    response = torch.where(active, alpha / (k * torch.where(active, charge, 1.)), 0.)
    delta = torch.zeros_like(offset)
    predictions, residuals = [], []
    if replay is not None:
        replay.zero_()
        solution = delta
    for step in range(steps):
        drive = response[:, None, None] * field(offset + delta)
        prediction = drive * torch.rsqrt(1 + drive.square().sum(-1, keepdim=True))
        residual = prediction - delta
        converged = residual.square().sum(-1).amax() <= tol**2
        if replay is None:
            if converged:
                return prediction
        else:
            # Recorded graphs cannot branch on device data. Preserve the first
            # converged result and let the caller retry an unfinished solve.
            solution = torch.where(replay, solution, prediction)
            replay.logical_or_(converged)
            if step + 1 == steps:
                return solution
        predictions.append(prediction.flatten())
        residuals.append(residual.flatten())
        if len(predictions) > depth:
            predictions.pop(0)
            residuals.pop(0)
        if len(predictions) == 1:
            delta = prediction
            continue
        errors = torch.stack(residuals)
        gram = errors @ errors.T
        # Minimize ||sum c_i residual_i|| subject to sum c_i = 1.
        gram.diagonal().add_(gram.diagonal().max().clamp_min(1.e-24) * 1.e-6)
        weights = torch.linalg.solve_ex(gram, gram.new_ones(len(errors))).result
        delta = ((weights / weights.sum()) @ torch.stack(predictions)).view_as(offset)
    raise RuntimeError(f"Drude SCF did not converge within {steps} iterations (tol={tol})")


class DrudeEnergyLayer(BaseFFLayer):
    """S8–S9 and S13–S16 in Å and kcal/mol, with a local spring adjoint."""

    def __init__(self, polarization=True, scf_depth=8, scf_tol=1.e-4, scf_steps=64,
                 split=6., mesh_spacing=0.8, pair_chunk=16384, Hartree_in_E=627.509474):
        super().__init__(input_fields={"Ra", "core_charge", "site_charge", "site_width", "site_offset",
                                       "atomic_alpha", "batch_seg", "N", "cell", "pbc", "idx_i", "idx_j", "vij_lr"},
                         output_fields={"E_ele_a", "E_pol_a", "drude_offset"})
        if min(scf_depth, scf_steps, pair_chunk) < 1 or not all(
                math.isfinite(x) and x > 0 for x in (scf_tol, split, mesh_spacing, Hartree_in_E)):
            raise ValueError("Drude SCF, mesh and chunk parameters must be positive")
        self.polarization = polarization
        self.replay_converged = None
        self.scf_depth, self.scf_tol, self.scf_steps = scf_depth, scf_tol, scf_steps
        self.split, self.mesh_spacing, self.pair_chunk = split, mesh_spacing, pair_chunk
        self.ke = 332.06 * (Hartree_in_E / 627.509474)

    def _pair_energy(self, i, j, r, offsets, charges, width, hard):
        dr = r[:, None, None] + offsets[i, :, None] - offsets[j, None, :]
        r2 = dr.square().sum(-1)
        if width is None:
            kernel = soft_kernel(r2, self.split)
        else:
            kernel = diffuse_kernel(r2, _pair_width(width[i], width[j], charges.shape[1]))
            if hard:
                kernel = torch.where(r2 < self.split**2, kernel - soft_kernel(r2, self.split), 0.)
        pair = (charges[i, :, None] * charges[j, None, :] * kernel).sum((1, 2))
        return split_pair_energy(pair, i, j, len(charges))

    def _pairs(self, pos, v, charges, width=None, images=None):
        offsets = torch.cat((torch.zeros_like(pos[:, None]), v), 1)
        n = len(pos)
        energy = pos.new_zeros(n)
        if images is None:
            tiles = unique_pair_tiles(n, self.pair_chunk, pos.device)
            count = n * (n - 1) // 2
        else:
            tiles = zip(*(x.split(self.pair_chunk) for x in images))
            count = len(images[0])
        for tile in tiles:
            i, j = tile[:2]
            r = pos[i] - pos[j] if images is None else tile[2]
            args = (i, j, r, offsets, charges, width, images is not None)
            if count > self.pair_chunk and torch.is_grad_enabled():
                term = checkpoint(self._pair_energy, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                term = self._pair_energy(*args)
            energy = energy + term
        return energy

    def _field(self, pos, v, charges):
        # Only the virtual receivers need fields. Block their rows on large molecules.
        n = len(v)
        points = torch.cat((pos[:, None], pos[:, None] + v), 1)
        rows = max(1, self.pair_chunk // n)
        result = []
        for start in range(0, n, rows):
            part = points[start:start + rows, 1:]
            diff = part[:, :, None, None] - points[None, None]
            factor = soft_kernel(diff.square().sum(-1), self.split, field=True)
            factor[:, :, start:start + len(part)].diagonal(dim1=0, dim2=2).zero_()
            result.append((diff * (factor * charges)[..., None]).sum((2, 3)))
        return torch.cat(result, 0)

    def _system(self, pos, v, core, q, width, alpha, lattice, images):
        k = v.shape[1]
        charges = torch.cat((core[:, None], q[:, None].expand(-1, k)), 1)
        hard = self._pairs(pos, v, charges, width, images)
        if lattice is None:
            def soft(x):
                return self._pairs(pos, x, charges)

            def field(x):
                return self._field(pos, x, charges)
        else:
            mesh = USeriesMesh(lattice, self.split, self.mesh_spacing)

            def soft(x):
                return mesh.energy(torch.cat((pos[:, None], pos[:, None] + x), 1), charges)

            def field(x):
                # Differentiate the same mesh interpolation used for the energy.
                with torch.enable_grad():
                    x = x.detach().requires_grad_()
                    force, = torch.autograd.grad(-soft(x).sum(), x)
                return force / torch.where(q.abs() > 1.e-12, q, 1.)[:, None, None]

        if not self.polarization or (len(pos) == 1 and lattice is None):
            permanent = hard if lattice is None else hard + soft(v)
            return permanent, torch.zeros_like(core), torch.zeros_like(v)
        with torch.no_grad():
            delta = _solve(field, v, q, alpha, self.scf_depth, self.scf_tol, self.scf_steps,
                           self.replay_converged)
        adjoint = self.training and torch.is_grad_enabled()
        delta.requires_grad_(adjoint)
        spring = k * q.square() / alpha
        d2 = delta.square().sum(-1)
        root = (1 - d2).clamp_min(torch.finfo(delta.dtype).eps).sqrt()
        relaxed = soft(v + delta) + spring * (d2 / (1 + root)).sum(1)
        if adjoint:
            # Envelope theorem for first derivatives. The zero-valued quadratic
            # supplies -E_xd H_spring^-1 E_dy for the force-training VJP (S1.6.5).
            g, = torch.autograd.grad(relaxed.sum(), delta, create_graph=True)
            g = g - g.detach()
            inverse = root.detach() / spring.detach().clamp_min(1.e-20)[:, None]
            parallel = (g * delta.detach()).sum(-1)
            relaxed = relaxed - 0.5 * (inverse * (g.square().sum(-1) - parallel.square())).sum(1)
        initial = soft(v)
        permanent = hard if lattice is None else hard + initial
        return permanent, relaxed - initial, delta.detach()

    def get_output(self, Ra, core_charge, site_charge, site_width, site_offset, atomic_alpha,
                   batch_seg=None, N=None, cell=None, pbc=None, idx_i=None, idx_j=None, vij_lr=None):
        ele, pol = torch.zeros_like(core_charge), torch.zeros_like(core_charge)
        displacement = torch.zeros_like(site_offset)
        for ids, lattice in molecular_systems(Ra, batch_seg, cell, pbc, N):
            images = None
            if lattice is not None:
                images = periodic_pairs(ids, len(Ra), idx_i, idx_j, vij_lr, self.split + 1.6)
            args = (Ra, site_offset, core_charge, site_charge, site_width, atomic_alpha)
            e, p, d = self._system(*(x[ids] for x in args), lattice, images)
            ele[ids], pol[ids], displacement[ids] = self.ke * e, self.ke * p, d
        return dict(E_ele_a=ele, E_pol_a=pol, drude_offset=displacement)
