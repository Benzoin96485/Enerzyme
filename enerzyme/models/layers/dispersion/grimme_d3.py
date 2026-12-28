import os
from typing import Optional
import numpy as np
import torch
from torch import Tensor
from torch.nn import Parameter
from torch.nn.functional import softmax
from torch.utils.checkpoint import checkpoint
from ...mp.backend_precision import full_precision_matmul
from ...mp.fusion_cost import planned_kernel
from .. import BaseFFLayer
from ..geometry import radial_distance
from ..molecular_blocks import molecular_block_rows
from .molecular_d3 import D3Coordination, D3Potential
from .interpolation import pair_coefficients, project_species, species_groups
from ...mp.basis.envelope import polynomial_transition
from ...mp.ops import scatter_sum

# parameters
# grimme_d3_tables from https://github.com/MMunibas/PhysNet/commit/e243e2c383b4ac0a9d7062e654d9b4feb76ca859
package_directory = os.path.dirname(os.path.abspath(__file__))
d3_s6 = 1.0000
d3_s8 = 0.9171
d3_a1 = 0.3385
d3_a2 = 2.8830
d3_k1 = 16.000
d3_k3 = -4.000

# original data from https://www.chemie.uni-bonn.de/grimme/de/software/dft-d3/pars.f
d3_c6ab = torch.tensor(np.load(os.path.join(package_directory, "grimme_d3_tables", "c6ab.npy")))
d3_maxc = 5 # maximum number of supporting points
d3_maxc2 = d3_maxc * d3_maxc

# original data from https://www.chemie.uni-bonn.de/grimme/de/software/dft-d3/dftd3.tgz (dftd3.f), has been scaled by k_2
d3_rcov = torch.tensor(np.load(os.path.join(package_directory, "grimme_d3_tables", "rcov.npy")))

# original data from https://www.chemie.uni-bonn.de/grimme/de/software/dft-d3/dftd3.tgz (dftd3.f)
d3_r2r4 = torch.tensor(np.load(os.path.join(package_directory, "grimme_d3_tables", "r2r4.npy")))


def _ncoord(Zi: Tensor, Zj: Tensor, Dij: Tensor, idx_i: Tensor, N: int, cutoff: float=None, k1: float=d3_k1, rcov: Tensor=d3_rcov) -> Tensor:
    r'''
    Compute coordination numbers (CN) [1] with an inverse damping function [2]

    CN^A = \sum_{B != A}^{N_{atom}} 1 / (1 + exp(-k_1 * (k_2 * (R_{A,cov} + R_{B,cov}) / r_{AB} - 1)))
    
    where the summation walks through all atom pairs, k_1 was chosen to be 16 for two reasons:
    - for many chemical reactions involving carbon, C-C bond breaks at 1.5-3 Å, for which CN should be 0-1.
    - k_1 must be large enough that very distant atoms are not counted, so that CN doesn't significantly depend on the system size.

    k_2 is a scale factor 4/3, R_{cov} is the scaled covalent (single-bond) radii of atoms,
    r_AB is the distance between the atom A and B.

    Params:
    -----
    Zi: Long tensor of the first atomic number in the pair, shape [N_pair * batch_size]

    Zj: Long tensor of the second atomic number in the pair, shape [N_pair * batch_size]

    Dij: Float tensor of distances in Bohr, shape [N_pair * batch_size]

    idx_i: Long tensor of the first pair indices, shape [N_pair * batch_size]

    N: Actually N * batchsize

    cutoff: Cutoff in Bohr for the damping function

    k1: k_1

    rcov: Float tensor of k_2 * R_{cov} in Bohr, shape [max_Za + 1, max_Za + 1]

    Returns:
    -----
    ncoord: Float tensor of coordination numbers, shape [N * batch_size]

    References:
    -----
    [1]: J. Chem. Phys. 2010, 132, 154104.

    [2]: J. Chem. Theory Comput. 2019, 15, 3678−3693.
    '''
    return scatter_sum(_coord_weights(rcov[Zi] + rcov[Zj], Dij, cutoff, k1), idx_i, N)


def _coord_weights(rco, Dij, cutoff, k1):
    rr = rco / Dij
    damp = 1.0 / (1.0 + torch.exp(-k1 * (rr - 1.0)))
    if cutoff is not None:
        damp *= polynomial_transition(Dij, cutoff, cutoff-1)
    return damp


def _getc6(Zi: Tensor, Zj: Tensor, nci: Tensor, ncj: Tensor, c6ab: Tensor=d3_c6ab, k3: float=d3_k3) -> Tensor:
    r'''
    Interpolate dispersion coefficients in specific coordination environments [1]

    C_6 coefficient between atom A and B as a function of CN of them 
    is a Gaussian distance weighted average:

    C_6^{AB}(CN^A, CN^B) = Z / W

    where

    Z = \sum_i^{N_A}\sum_j^{N_B} C_{6,ref}^{AB}(CN_i^A, CN_j^B) * L_{ij}

    W = \sum_i^{N_A}\sum_j^{N_B} L_{ij}

    L_{ij} = exp(-k_3 * ((CN^A - CN_i^A) ** 2 + (CN^B - CN_j^B) ** 2))

    C_{6,ref}^{AB}(CN_i^A, CN_j^B) are precomputed values of C_6^{AB} at supporting points CN_i^A and CN_j^B,
    N_A, N_B are the number of supporting points in reference molecules for atoms A and B,
    The choice of k_3 is guided by the basic requirement to get smooth curves that avoid “sharp” parts in the resulting potential 
        and concomitantly display clear plateaus close to integer CN values. 
    Reasonable choices for this value (between 3 and 5) do not significantly affect the results and we take k_3=4 as default.

    Params:
    -----
    Zi: Long tensor of the first atomic number in the pair, shape [N_pair * batch_size]

    Zj: Long tensor of the second atomic number in the pair, shape [N_pair * batch_size]

    nci: Float tensor of the first CN in the pair, shape [N_pair * batch_size]

    ncj: Float tensor of the second CN in the pair, shape [N_pair * batch_size]

    c6ab: Precomputed values of C_6^{AB} at supporting points, shape [max_Za + 1, max_Za + 1, d3_maxc, d3_maxc, 3], where
        [A,B,i,j,0] -> C_{6,ref}^{AB}(CN_i^A, CN_j^B), [A,B,i,j,1] -> CN_i^A, [A,B,i,j,2] -> CN_j^B
        -1 in [A,B,i,j,0] means the reference point doesn't exist

    k3: k_3

    Returns:
    -----
    c6: Float tensor of interpolated dispersion coefficients, shape [N * batch_size]

    References:
    -----
    [1]: J. Chem. Phys. 2010, 132, 154104.
    '''
    c6ab_ = c6ab[Zi, Zj].reshape(-1, d3_maxc2, 3)
    r = (c6ab_[:, :, 1] - nci[:, None]) ** 2 + (c6ab_[:, :, 2] - ncj[:, None]) ** 2
    weight = softmax(torch.where(c6ab_[:, :, 0] > 0, k3 * r, torch.full_like(c6ab_[:, :, 0], -1e15)), dim=1)
    c6 = torch.sum(weight * c6ab_[:, :, 0], dim=1)
    return c6


def edisp(Za: Tensor, Dij: Tensor, idx_i: Tensor, idx_j: Tensor, cutoff: Optional[float]=None, s6: float=d3_s6, s8: float=d3_s8, a1: float=d3_a1, a2: float=d3_a2, 
    k3: float=d3_k3, c6ab: Tensor=d3_c6ab, rcov: Tensor=d3_rcov, r2r4: Tensor=d3_r2r4, *, _trial=None) -> Tensor:
    r'''
    Compute DFT-D3(BJ) energy [1] with a cutoff [2]

    .. math::

        E_{\mathrm{disp}}^{\mathrm{BJ}} = -\frac{1}{2}\sum_{A \ne B}
        \left(\frac{s_6 C_6^{AB}}{R_{AB}^6 + f(R_{AB}^0)^6}
        + \frac{s_8 C_8^{AB}}{R_{AB}^8 + f(R_{AB}^0)^8}\right).

    For GGA and hybrid functionals, :math:`s_6` is set to 1.0, the default
    here. The parameter :math:`s_8` adapts the correction to the repulsive
    short- and medium-range behavior of the exchange-correlation functional.
    Its default is the value optimized for Hartree–Fock.

    .. math::

        C_8^{AB} = 3 C_6^{AB} \sqrt{Q^A Q^B}, \qquad
        Q^A = s_{42} \sqrt{Z_A}
              \frac{\langle r^4 \rangle^A}{\langle r^2 \rangle^A}.

    The redundant factor :math:`s_{42}` is fitted jointly with :math:`s_8`
    for different functionals. The nuclear charge :math:`Z_A` provides an
    ad hoc factor for consistent interaction energies for heavier elements.
    The multipole-type expectation values :math:`\langle r^4 \rangle^A`
    and :math:`\langle r^2 \rangle^A` are derived from atomic densities.

    .. math::

        f(R_{AB}^0) = a_1 R_{AB}^0 + a_2, \qquad
        R_{AB}^0 = \sqrt{C_8^{AB} / C_6^{AB}}.

    Becke–Johnson damping introduces the fit parameters :math:`a_1` and
    :math:`a_2`. Their defaults are the values optimized for Hartree–Fock.

    .. rubric:: Parameters

    Za: Long tensor of the first atomic number in the pair, shape [N * batch_size]

    Dij: Float tensor of distances in Bohr, shape [N_pair * batch_size]

    idx_i: Long tensor of the first pair indices, shape [N_pair * batch_size]

    idx_j: Long tensor of the second pair indices, shape [N_pair * batch_size]

    cutoff: Cutoff in Bohr for the damping function

    s6: s_6 in a.u.

    s8: s_8 in a.u.

    a1: a_1 in a.u.

    a2: a_2 in a.u.

    k3: k_3 for C_6^{AB} interpolation.

    c6ab: Precomputed values of C_6^{AB} at supporting points, shape [max_Za + 1, max_Za + 1, d3_maxc, d3_maxc, 3]

    rcov: Float tensor of k_2 * R_{cov} in Bohr, shape [max_Za + 1, max_Za + 1]

    r2r4: Float tensor of \sqrt{Q_A}, shape [max_Za + 1]

    .. rubric:: Returns

    edisp: Float tensor of atomic dispersion energy, shape [N * batch_size]

    .. rubric:: References

    [1]: J. Comput. Chem. 2011, 32(7), 1456−1465.

    [2]: J. Chem. Theory Comput. 2019, 15, 3678−3693.
    '''
    Zi = Za[idx_i]
    Zj = Za[idx_j]
    N = len(Za)
    
    # Dense CUDA force training otherwise sends many simultaneous updates to
    # the same handful of element rows. Accumulate first at the atom, then at
    # its species. Every table entry still has its own gradient.
    train_groups = None
    if Dij.is_cuda and torch.is_grad_enabled() and c6ab.requires_grad:
        train_groups = species_groups(Za, idx_i, Dij)
    if train_groups is None:
        nc = _ncoord(Zi, Zj, Dij, idx_i, N, cutoff=cutoff, rcov=rcov)
        radii = 3 * r2r4[Zi] * r2r4[Zj]
    else:
        nc = _ncoord(idx_i, idx_j, Dij, idx_i, N, cutoff=cutoff, rcov=rcov[Za])
        atomic = r2r4[Za]
        radii = 3 * atomic[idx_i] * atomic[idx_j]
        elements, types = train_groups
        c6ab = c6ab[Za[:, None], elements]
        Zi, Zj = idx_i, types[idx_j]
    projected = None
    if not c6ab.requires_grad and isinstance(k3, (int, float)) and k3 == d3_k3:
        groups = species_groups(Za, idx_i, nc)
        if groups is not None:
            projected = _atomic_interpolation(nc, Za, c6ab, groups=groups)
    if projected is None:
        c6 = _getc6(Zi, Zj, nc[idx_i], nc[idx_j], c6ab=c6ab, k3=k3)
    else:
        c6 = pair_coefficients(*projected, idx_i, idx_j, trial=_trial)
    pair_energy = _pair_energy(c6, Dij, radii, cutoff, s6, s8, a1, a2)
    return scatter_sum(pair_energy, idx_i, N)


def _pair_energy(c6, Dij, Rab2, cutoff, s6, s8, a1, a2):
    c8 = Rab2 * c6 # c8 coefficients
    
    # compute all necessary powers of the distance
    r2 = Dij ** 2
    r6 = r2 ** 3
    r8 = r6 * r2
    
    # Becke-Johnson damping
    tmp = a1 * torch.sqrt(Rab2 + 1e-10) + a2
    tmp2 = tmp ** 2
    tmp6 = tmp2 ** 3
    tmp8 = tmp6 * tmp2
    e6 = 1 / (r6 + tmp6)
    e8 = 1 / (r8 + tmp8)

    # cutoff function
    if cutoff is not None:
        cut2 = cutoff ** 2
        cut6 = cut2 ** 3
        cut8 = cut6 * cut2
        cut6tmp6 = cut6 + tmp6
        cut8tmp8 = cut8 + tmp8
        e6 += - 1 / cut6tmp6 + 6 * cut6 / cut6tmp6 ** 2 * (Dij / cutoff - 1)
        e8 += - 1 / cut8tmp8 + 8 * cut8 / cut8tmp8 ** 2 * (Dij / cutoff - 1)
        e6 = torch.where(Dij < cutoff, e6, torch.zeros_like(e6))
        e8 = torch.where(Dij < cutoff, e8, torch.zeros_like(e8))

    e6 = -0.5 * s6 * c6 * e6
    e8 = -0.5 * s8 * c8 * e8
    return e6 + e8


def _distance_rows(positions, start, stop, bohr):
    # Skip the diagonal so self distances never enter the D3 formula.
    rows = torch.arange(start, stop, device=positions.device)
    columns = torch.arange(len(positions) - 1, device=positions.device)[None, :]
    neighbors = columns + (columns >= rows[:, None])
    diff = positions[start:stop, None] - positions[neighbors]
    return neighbors, radial_distance(diff) / bohr


def _dense_distance_rows(positions, start, stop, bohr):
    diff = positions[start:stop, None] - positions[None, :]
    distances = radial_distance(diff) / bohr
    # Keep the diagonal finite throughout the reciprocal and its derivative.
    distances[:, start:stop].diagonal().fill_(1)
    return distances


def _molecular_cn_rows(positions, radii, start, stop, bohr, cutoff):
    distances = _dense_distance_rows(positions, start, stop, bohr)
    radius_sum = radii[start:stop, None] + radii
    radius_sum[:, start:stop].diagonal().fill_(1)
    counts = _coord_weights(radius_sum, distances, cutoff, d3_k1).clone()
    counts[:, start:stop].diagonal().zero_()
    return counts.sum(1)


def _molecular_energy_rows(positions, numbers, cn, c6ab, r2r4, start, stop, bohr, cutoff):
    neighbors, distances = _distance_rows(positions, start, stop, bohr)
    zi = numbers[start:stop, None].expand_as(neighbors).reshape(-1)
    nci = cn[start:stop, None].expand_as(neighbors).reshape(-1)
    c6 = _getc6(zi, numbers[neighbors].reshape(-1), nci, cn[neighbors].reshape(-1), c6ab)
    rab2 = 3 * r2r4[start:stop, None] * r2r4[neighbors]
    pair = _pair_energy(c6.reshape_as(distances), distances, rab2, cutoff, d3_s6, d3_s8, d3_a1, d3_a2)
    return pair.sum(1)


def _atomic_interpolation(cn, numbers, c6ab, *, groups=None):
    """Factor the Cartesian grids of D3 reference environments when present.

    On such a grid the normalized Gaussian for a pair is the product of
    the two atoms' normalized Gaussians. Contract the receiver's weights
    with each partner species' C6 matrix once per atom. Only a five-term
    dot product with the sender's weights remains per directed pair.
    """
    # Trained tables may have independent gradients on initially identical
    # reference centers. The general interpolation preserves those gradients.
    if c6ab.requires_grad:
        return None
    elements, types = torch.unique(numbers, return_inverse=True) if groups is None else groups
    tables = c6ab[elements[:, None], elements]
    diagonal = c6ab[elements, elements]
    centers = diagonal[:, :, 0, 1]
    active = diagonal[:, :, 0, 0] > 0
    valid = tables[..., 0] > 0
    rectangular = (active[:, None, :, None] & active[None, :, None, :]) == valid
    separate = (tables[..., 1] == centers[:, None, :, None]) & (tables[..., 2] == centers[None, :, None, :])
    logits = (d3_k3 * (cn[:, None] - centers[types]).square()).masked_fill(~active[types], -torch.inf)
    # In the explicit softmax, very large negative logits can round away
    # the smaller endpoint's contribution or reach the finite mask sentinel.
    # Defer such out-of-domain environments to the original interpolation.
    logit_floor = -64 if logits.dtype == torch.float32 else -65536
    compatible = (rectangular.all() & (~valid | separate).all() & tables.isfinite().all()
                  & (logits.amax(1) > logit_floor).all())
    if not compatible:
        return None
    weights = softmax(logits, dim=1)
    coefficients = project_species(weights, tables[..., 0], types)
    return weights, coefficients, types


def _molecular_weighted_rows(positions, weights, coefficients, types, r2r4, start, stop, bohr, cutoff):
    neighbors, distances = _distance_rows(positions, start, stop, bohr)
    rows = torch.arange(start, stop, device=positions.device)[:, None]
    c6 = (coefficients[rows, types[neighbors]] * weights[neighbors]).sum(-1)
    rab2 = 3 * r2r4[start:stop, None] * r2r4[neighbors]
    pair = _pair_energy(c6, distances, rab2, cutoff, d3_s6, d3_s8, d3_a1, d3_a2)
    return pair.sum(1)


def _molecular_matrix_rows(positions, coefficients, partner_weights, r2r4, start, stop, bohr, cutoff):
    distances = _dense_distance_rows(positions, start, stop, bohr)
    # The element axis masks all but the partner's own reference weights.
    # A tile therefore needs one C6 scalar per pair, even during backward.
    with torch.autocast(device_type=positions.device.type, enabled=False):
        c6 = coefficients[start:stop] @ partner_weights.T
    rab2 = 3 * r2r4[start:stop, None] * r2r4
    rab2[:, start:stop].diagonal().fill_(1)
    pair = _pair_energy(c6, distances, rab2, cutoff, d3_s6, d3_s8, d3_a1, d3_a2)
    pair[:, start:stop].diagonal().zero_()
    return pair.sum(1)


def _molecular_edisp(positions, numbers, c6ab, rcov, r2r4, bohr, cutoff):
    if len(positions) <= 1:
        # Keep a coordinate derivative for a standalone force request on an isolated atom.
        dtype = torch.promote_types(torch.promote_types(positions.dtype, c6ab.dtype),
                                    torch.promote_types(rcov.dtype, r2r4.dtype))
        return positions.sum(-1, dtype=dtype) * 0
    # Keep only atomic inputs between row blocks. Reference interpolation
    # couples the coordination derivatives across the whole molecule.
    dtype_bytes = max(positions.element_size(), c6ab.element_size())
    cn_rows = molecular_block_rows(positions, bytes_per_pair=16 * dtype_bytes)

    def blocked(fn, size, *inputs):
        pieces = []
        for start in range(0, len(positions), size):
            args = (positions, *inputs, start, min(start + size, len(positions)), bohr, cutoff)
            pieces.append(checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False))
        return torch.cat(pieces)

    # A trainable table needs the ordinary derivative for every independent entry.
    analytic = (positions.dtype in (torch.float32, torch.float64)
                and all(t.dtype == positions.dtype and not t.requires_grad for t in (c6ab, rcov, r2r4)))
    if analytic:
        cn = D3Coordination.apply(positions, rcov[numbers], cn_rows, bohr, cutoff, d3_k1)
    else:
        cn = blocked(_molecular_cn_rows, cn_rows, rcov[numbers])
    interpolation = _atomic_interpolation(cn, numbers, c6ab)
    if interpolation is not None:
        energy_rows = molecular_block_rows(positions, bytes_per_pair=48 * dtype_bytes)
        weights, coefficients, types = interpolation
        # A force should not change when the caller enables reduced-precision
        # matrix products for the neural network. Keep the elementwise dot in that case.
        if coefficients.dtype == torch.float64 or (
            coefficients.dtype == torch.float32 and full_precision_matmul()
        ):
            species_indices = torch.arange(coefficients.size(1), device=numbers.device)
            same_element = types[:, None] == species_indices
            partner_weights = (same_element[:, :, None] * weights[:, None, :]).flatten(1).to(coefficients.dtype)
            if analytic:
                potential = D3Potential.apply(positions, partner_weights, r2r4[numbers], energy_rows, bohr, cutoff,
                                              (d3_s6, d3_s8, d3_a1, d3_a2))
                return (coefficients.flatten(1) * potential).sum(1)
            return blocked(_molecular_matrix_rows, energy_rows, coefficients.flatten(1), partner_weights, r2r4[numbers])
        return blocked(_molecular_weighted_rows, energy_rows, *interpolation, r2r4[numbers])
    energy_rows = molecular_block_rows(positions, bytes_per_pair=(8 * d3_maxc2 + 24) * dtype_bytes)
    return blocked(_molecular_energy_rows, energy_rows, numbers, cn, c6ab, r2r4[numbers])


class GrimmeD3EnergyLayer(BaseFFLayer):
    def __init__(
        self, learnable: bool=True, Hartree_in_E: float=1, Bohr_in_R: float=0.5291772108, 
        cutoff_lr: Optional[float]=None
    ) -> None:
        '''
        DFT-D3 dispersion correction [1] with Becke-Johnson damping [2].

        .. rubric:: Parameters

        learnable: If `True`, covalent radii,  are learnable.

        Hartree_in_E: The numerical value of one Hartree in the unit of energy targets

        Bohr_in_R: The numerical value of one Bohr in the unit of position features

        .. rubric:: References

        [1]: J. Chem. Phys. 2010, 132, 154104

        [2]: J. Comput. Chem. 2011, 32(7), 1456−1465
        '''
        super().__init__(input_fields={"Za", "Dij_lr", "idx_i", "idx_j", "Ra", "_md_dense_dispersion"}, output_fields={"E_disp_a"})
        # Loading a trained checkpoint into one model must not overwrite
        # the default reference environments used to construct the next.
        self.d3_c6ab = Parameter(d3_c6ab.clone(), requires_grad=learnable)
        self.d3_rcov = Parameter(d3_rcov.clone(), requires_grad=learnable)
        self.d3_r2r4 = Parameter(d3_r2r4.clone(), requires_grad=learnable)
        self.cutoff_lr = cutoff_lr
        self.Hartree_in_E = Hartree_in_E
        self.Bohr_in_R = Bohr_in_R

    def get_E_disp_a(self, Za: Tensor, Dij_lr: Tensor, idx_i: Tensor, idx_j: Tensor,
                     Ra: Optional[Tensor] = None, _md_dense_dispersion: bool = False) -> Tensor:
        r'''
        Compute DFT-D3(BJ) energy with a cutoff with the model's parameters.

        .. rubric:: Parameters

        Za: Long tensor of the first atomic number in the pair, shape [N * batch_size]

        Dij: Float tensor of distances shape [N_pair * batch_size]

        idx_i: Long tensor of the first pair indices, shape [N_pair * batch_size]

        idx_j: Long tensor of the second pair indices, shape [N_pair * batch_size]

        cutoff: Cutoff for the damping function

        .. rubric:: Returns

        edisp: Float tensor of atomic dispersion energy, shape [N * batch_size]
        '''
        if _md_dense_dispersion:
            if self.training or Ra is None:
                raise ValueError("Molecular D3 requires eval mode and molecular coordinates")
            cutoff = None if self.cutoff_lr is None else self.cutoff_lr / self.Bohr_in_R
            return self.Hartree_in_E * _molecular_edisp(
                Ra, Za, self.d3_c6ab, self.d3_rcov, self.d3_r2r4, self.Bohr_in_R, cutoff
            )
        return self.Hartree_in_E * edisp(
            Za, Dij_lr / self.Bohr_in_R, idx_i, idx_j, 
            cutoff = self.cutoff_lr / self.Bohr_in_R if self.cutoff_lr is not None else self.cutoff_lr, 
            s6=d3_s6, s8=d3_s8, a1=d3_a1, a2=d3_a2, k3=d3_k3, 
            c6ab=self.d3_c6ab, rcov=self.d3_rcov, r2r4=self.d3_r2r4,
            _trial=None if torch.compiler.is_compiling() else planned_kernel(self),
        )
