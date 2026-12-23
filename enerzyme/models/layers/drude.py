"""Virtual-site electrostatics with self-consistent QMPFF Drude oscillators."""

import math
from functools import lru_cache

import torch
from torch.utils.checkpoint import checkpoint

from ._base_layer import BaseFFLayer
from ..mp.fusion_cost import planned_kernel
from ..mp.nn.md_kernels import allow_eager_kernels
from ..mp.ops.response import SCFConvergenceError as _SCFConvergenceError
from ..mp.ops.response import local_spring_correction, response_recorder, solve_scf, validate_scf
from ..mp.ops.scatter import validate_accumulation_precision
from .u_series import USeriesMesh, soft_kernel
from .molecular_blocks import periodic_pairs, unique_pair_tiles, split_pair_energy, molecular_systems, prepare_molecules


MIN_FUSED_ATOMS = 32


@lru_cache(maxsize=1)
def _backend():
    try:
        from ._drude_cuda import evaluate
    except ImportError:
        return None
    return evaluate


def _fused(layer, mode, pos, v, charges, width=None):
    if pos.is_cuda and not torch.compiler.is_compiling() and not torch.jit.is_tracing() and allow_eager_kernels():
        plan = planned_kernel(layer)
        # A cell with all PBC flags off can carry a deferred mesh lookup.
        # This must never implicitly activate isolated CUDA pair kernels.
        if plan is not None and plan.choose is not None:
            plan = None
        if plan is None and (not getattr(layer, "fused_pairs", False) or len(pos) < MIN_FUSED_ATOMS):
            return None
        backend = _backend()
        if backend is not None:
            result = backend(layer, mode, pos, v, charges, width)
            if plan is not None and result is not None:
                plan.used = True
            return result
    return None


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


def _solve(field, offset, charge, alpha, depth, tol, steps, replay=None, *, residual_history=None):
    """Anderson mixing of the analytic inverse QMPFF spring response."""
    k = offset.shape[1]
    active = charge.abs() > 1.e-12
    response = torch.where(active, alpha / (k * torch.where(active, charge, 1.)), 0.)
    delta = torch.zeros_like(offset)

    def update(displacement):
        drive = response[:, None, None] * field(offset + displacement)
        return drive * torch.rsqrt(1 + drive.square().sum(-1, keepdim=True))

    return solve_scf(update, delta, depth=depth, tol=tol, steps=steps, replay=replay, name="Drude SCF",
                     residual_history=residual_history)


def _spring_energy(displacement, spring):
    square = displacement.square().sum(-1)
    root = (1 - square).clamp_min(torch.finfo(displacement.dtype).eps).sqrt()
    return spring * (square / (1 + root)).sum(1), root


def _molecular_field(pos, v, charges, split, pair_chunk):
    # Only the virtual receivers need fields. Block their rows on large molecules.
    n = len(v)
    points = torch.cat((pos[:, None], pos[:, None] + v), 1)
    rows = max(1, pair_chunk // n)
    result = []
    for start in range(0, n, rows):
        part = points[start:start + rows, 1:]
        diff = part[:, :, None, None] - points[None, None]
        factor = soft_kernel(diff.square().sum(-1), split, field=True)
        factor[:, :, start:start + len(part)].diagonal(dim1=0, dim2=2).zero_()
        result.append((diff * (factor * charges)[..., None]).sum((2, 3)))
    return torch.cat(result, 0)


@torch.library.custom_op("enerzyme::drude_equilibrium", mutates_args=())
def _molecular_equilibrium(
    pos: torch.Tensor, v: torch.Tensor, charges: torch.Tensor, q: torch.Tensor, alpha: torch.Tensor,
    split: float, pair_chunk: int, depth: int, tol: float, steps: int,
) -> torch.Tensor:
    """Run the data-dependent Anderson iterations outside the differentiable graph."""
    def field(x):
        return _molecular_field(pos, x, charges, split, pair_chunk)

    # Restore the caller's grad mode even when the SCF raises. A compiled
    # graph can skip its trailing set_grad_enabled node on an exception.
    with torch.no_grad():
        return _solve(field, v, q, alpha, depth, tol, steps)


@_molecular_equilibrium.register_fake
def _fake_equilibrium(pos, v, charges, q, alpha, split, pair_chunk, depth, tol, steps):
    return torch.empty_like(v, memory_format=torch.contiguous_format)


class DrudeEnergyLayer(BaseFFLayer):
    """S8–S9 and S13–S16 in Å and kcal/mol, with a local spring adjoint.

    The default adjoint includes the local spring response in the
    force-loss derivative. Use adjoint="frozen" for a diagnostic with
    the same converged displacements and no mixed response term.

    Set fused_pairs=True to use the optional CUDA pair and SCF kernels
    for isolated molecules with at least 32 atoms and two or four virtual
    sites per atom. Local pair arithmetic uses double precision, with FP32
    or FP64 inputs and outputs. The optimized local adjoint is equivalent
    through second order. For higher derivatives use the default path.
    For periodic systems, analytic_mesh_field=True evaluates the SCF field
    from the same particle mesh with spline derivatives and a single
    convolution per iteration. This option is independent of fused_pairs.

    accumulation_precision="float64" promotes the signed site pairs and
    their sums in the tensor implementation. It leaves the SCF field,
    mesh and public tensor dtypes unchanged.
    """

    # A fused CPU pullback can overwrite live reduction buffers. Keep
    # these constraints with the layer so user-defined Cores inherit them.
    _joint_cpu_force_inference = True
    _cpu_force_training_option = ("cpp.max_horizontal_fusion_size", "max_fusion_size")
    _cpu_force_inference_option = _cpu_force_training_option
    _force_pair_fields = ("Ra", "batch_seg", "cell", "pbc", "N")
    _prepare_force_pairs = staticmethod(prepare_molecules)
    accumulation_precision = "native"

    def __init__(self, polarization=True, scf_depth=8, scf_tol=1.e-4, scf_steps=64,
                 split=6., mesh_spacing=0.8, pair_chunk=16384, Hartree_in_E=627.509474,
                 fused_pairs=False, analytic_mesh_field=False, adjoint="local_spring",
                 accumulation_precision="native"):
        super().__init__(input_fields={"Ra", "core_charge", "site_charge", "site_width", "site_offset",
                                       "atomic_alpha", "batch_seg", "N", "cell", "pbc", "idx_i", "idx_j", "vij_lr"},
                         output_fields={"E_ele_a", "E_pol_a", "drude_offset"})
        validate_scf(scf_depth, scf_tol, scf_steps)
        if pair_chunk < 1 or not all(math.isfinite(x) and x > 0 for x in (split, mesh_spacing, Hartree_in_E)):
            raise ValueError("Drude mesh, conversion and chunk parameters must be positive")
        if adjoint not in ("local_spring", "frozen"):
            raise ValueError("adjoint must be local_spring or frozen")
        self.adjoint = adjoint
        self.accumulation_precision = validate_accumulation_precision(accumulation_precision)
        self.polarization = polarization
        self.fused_pairs = fused_pairs
        if type(analytic_mesh_field) is not bool:
            raise ValueError("analytic_mesh_field must be boolean")
        self.analytic_mesh_field = analytic_mesh_field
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
        if images is None:
            energy = _fused(self, "pairs", pos, v, charges, width)
            if energy is not None:
                return energy
        # Oppositely charged sites can nearly cancel. Widen before forming
        # separations and kernels so their coordinate pullbacks also benefit.
        dtype = pos.dtype
        if self.accumulation_precision == "float64":
            pos, v, charges = pos.double(), v.double(), charges.double()
            if width is not None:
                width = width.double()
            if images is not None:
                images = images[0], images[1], images[2].double()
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
            if (count > self.pair_chunk and torch.is_grad_enabled()
                    and not torch._C._are_functorch_transforms_active()):
                term = checkpoint(self._pair_energy, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                term = self._pair_energy(*args)
            energy = energy + term
        return energy.to(dtype)

    def _field(self, pos, v, charges):
        field = _fused(self, "field", pos, v, charges)
        if field is not None:
            return field
        return _molecular_field(pos, v, charges, self.split, self.pair_chunk)

    def _system(self, pos, v, core, q, width, alpha, lattice, images):
        # A coordinate VJP cannot mutate requires_grad on its intermediate
        # tensors. Nested pullbacks keep both the field and its derivatives
        # connected to the original weights without differentiating the SCF.
        functional = torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active()
        k = v.shape[1]
        charges = torch.cat((core[:, None], q[:, None].expand(-1, k)), 1)
        hard = self._pairs(pos, v, charges, width, images)
        analytic = lattice is not None and self.polarization and getattr(self, "analytic_mesh_field", False)
        plan = None
        if lattice is None:
            def soft(x):
                return self._pairs(pos, x, charges)

            def field(x):
                return self._field(pos, x, charges)
        else:
            mesh = USeriesMesh(lattice, self.split, self.mesh_spacing)
            if self.polarization and not analytic and not torch.compiler.is_compiling():
                plan = planned_kernel(self)
                if plan is not None and plan.choose is not None:
                    analytic = plan.choose(mesh, len(images[0]))

            def soft(x):
                return mesh.energy(torch.cat((pos[:, None], pos[:, None] + x), 1), charges)

            def reference_field(x):
                with torch.enable_grad():
                    if functional:
                        force = -torch.func.grad(lambda z: soft(z).sum())(x.detach())
                    else:
                        x = x.detach().requires_grad_()
                        force, = torch.autograd.grad(-soft(x).sum(), x)
                return force / torch.where(q.abs() > 1.e-12, q, 1.)[:, None, None]

            if analytic:
                with torch.no_grad():
                    fixed = mesh.core_density(pos, core)

                def field(x):
                    return mesh.virtual_field(pos, pos[:, None] + x, charges, fixed)
            else:
                field = reference_field

        if not self.polarization or (len(pos) == 1 and lattice is None):
            permanent = hard if lattice is None else hard + soft(v)
            return permanent, torch.zeros_like(core), torch.zeros_like(v)
        if torch.compiler.is_compiling() and lattice is None and self.replay_converged is None:
            delta = _molecular_equilibrium(
                pos.detach(), v.detach(), charges.detach(), q.detach(), alpha.detach(),
                self.split, self.pair_chunk, self.scf_depth, self.scf_tol, self.scf_steps,
            )
        else:
            with torch.no_grad():
                solver = (v, q, alpha, self.scf_depth, self.scf_tol, self.scf_steps, self.replay_converged)
                try:
                    delta = _solve(field, *solver)
                except _SCFConvergenceError:
                    if not analytic or plan is None:
                        raise
                    # A new geometry can be close to the convergence threshold.
                    # Retry the reference from scratch and decline this dispatch.
                    analytic = False
                    delta = _solve(reference_field, *solver)
                if analytic and plan is not None:
                    plan.used = True
        if not torch.compiler.is_compiling() and (recorder := response_recorder.get()) is not None:
            if lattice is not None or self.replay_converged is not None:
                raise ValueError("Response replay requires an isolated, non-captured Drude solve.")
            history = []
            tracked = _solve(field, *solver, residual_history=history)
            delta = recorder.solved(delta, tracked, history, self.scf_tol)
        adjoint = self.training and torch.is_grad_enabled() and self.adjoint == "local_spring"
        spring = k * q.square() / alpha
        if functional and adjoint:
            def energy(displacement):
                elastic, root = _spring_energy(displacement, spring)
                return soft(v + displacement) + elastic, root

            relaxed, pullback, root = torch.func.vjp(energy, delta, has_aux=True)
            g, = pullback(torch.ones_like(relaxed))
        else:
            if adjoint:
                delta.requires_grad_()
            spring_energy, root = _spring_energy(delta, spring)
            relaxed_sites = v + delta
            linear = None
            if analytic and adjoint:
                points = torch.cat((pos[:, None], pos[:, None] + relaxed_sites), 1)
                potential, local_field = mesh.energy(points, charges, with_field=True)
                linear = -q[:, None, None] * local_field
            else:
                potential = soft(relaxed_sites)
            relaxed = potential + spring_energy
            if adjoint:
                if lattice is None:
                    linear = _fused(self, "linearized", pos, relaxed_sites, charges)
                if linear is None:
                    g, = torch.autograd.grad(relaxed.sum(), delta, create_graph=True)
                else:
                    g, = torch.autograd.grad(spring_energy.sum(), delta, create_graph=True)
                    g = g + linear
        if adjoint:
            relaxed = relaxed + local_spring_correction(g, delta, spring, root)
        initial = soft(v)
        permanent = hard if lattice is None else hard + initial
        return permanent, relaxed - initial, delta.detach()

    def get_output(self, Ra, core_charge, site_charge, site_width, site_offset, atomic_alpha,
                   batch_seg=None, N=None, cell=None, pbc=None, idx_i=None, idx_j=None, vij_lr=None, _pair_indices=None):
        ele, pol = torch.zeros_like(core_charge), torch.zeros_like(core_charge)
        displacement = torch.zeros_like(site_offset)
        for ids, lattice in molecular_systems(Ra, batch_seg, cell, pbc, N, _pair_indices):
            images = None
            if lattice is not None:
                images = periodic_pairs(ids, len(Ra), idx_i, idx_j, vij_lr, self.split + 1.6)
            args = (Ra, site_offset, core_charge, site_charge, site_width, atomic_alpha)
            e, p, d = self._system(*(x[ids] for x in args), lattice, images)
            ele[ids], pol[ids], displacement[ids] = self.ke * e, self.ke * p, d
        return dict(E_ele_a=ele, E_pol_a=pol, drude_offset=displacement)
