from typing import Dict, List, Literal, NamedTuple, Optional, Sequence, Tuple
import math
import torch
from torch import Tensor
from . import BaseFFLayer
from .molecular_blocks import intramolecular_pairs, sparse_pair_tiles
from ..mp.nn.md_kernels import md_edge_limit
from .molecular_coulomb import MolecularChargePotential, MolecularCoulombTail
from ..mp.ops import batch_size_from_counts, scatter_sum, structure_sum
from ..mp.ops.attention import sparse_head_dot
from ..mp.fusion_cost import planned_kernel
from ..mp.ops.scatter import validate_accumulation_precision
from ..mp.precision_regions import affine_sources, bind_affines
from ..mp.ops.gaussian import gaussian_coulomb
from ..mp.basis.envelope import CUTOFF_KEY_TYPE, CUTOFF_REGISTER


class ChargeConservationLayer(BaseFFLayer):
    accumulation_precision = "native"
    include_affines = 0

    def __init__(self, accumulation_precision: str = "native", include_readout: bool = False,
                 built_layers=None, include_affines: int = 0) -> None:
        r"""
        Correct the atomic charges to make their summation equal to the total charge by [1]

        .. math::

            q_i^{\mathrm{corrected}} = q_i -
            \frac{1}{N}\left(\sum_{j=1}^N q_j - Q\right).

        .. rubric:: References

        [1] J. Chem. Theory Comput. 2019, 15, 3678−3693.
        """
        super().__init__()
        self.accumulation_precision = validate_accumulation_precision(accumulation_precision)
        if type(include_readout) is not bool:
            raise ValueError("include_readout must be a boolean")
        if include_readout and include_affines:
            raise ValueError("include_readout already includes AtomicAffine")
        bind_affines(built_layers, self, "Qa", include_affines)
        self.include_readout = include_readout
        if include_readout:
            self._bind_readout(built_layers)

    @staticmethod
    def _readout_projection(layers):
        from .denormalize import AtomicAffineLayer
        from ..mp.head import ReadoutHead
        from ..mp.nn.mlp import DenseLayer

        head = getattr(layers[-2], "head", None) if layers and len(layers) >= 2 else None
        if (type(head) is not ReadoutHead or head.mode != "final"
                or type(head.readout) is not torch.nn.Sequential or not len(head.readout)
                or type(head.readout[-1]) is not DenseLayer or head.readout[-1].activation_fn is not None
                or head.readout[-1].bias is None or "Qa" not in head.fields
                or type(layers[-1]) is not AtomicAffineLayer
                or layers[-1].train_only or layers[-1].eval_only or layers[-1].test_only or layers[-1].test_exclude
                or not set(head.fields).issubset(layers[-1]._output_fields)
                or any(k != v for layer in layers[-2:] for k, v in layer._name_mapping.items())):
            return None
        return head.readout[-1]

    def _bind_readout(self, layers):
        """Keep the final bias, affine adjustment and centering on one FP64 path."""
        if self.accumulation_precision != "float64":
            raise ValueError("include_readout requires accumulation_precision=float64")
        sources = list(affine_sources(layers or [], self, "Qa"))
        projection = self._readout_projection(layers[:sources[-1] + 1]) if sources else None
        if projection is None:
            raise ValueError("include_readout needs a final biased dense readout followed by private AtomicAffine producers")
        projection._wide_bias = True
        # Restore sibling channels immediately. Subsequent private affines
        # inherit the double Qa input until the correction rounds it back.
        layers[sources[-1]]._wide_charge = True
        # Track model.to(dtype) without adding a checkpoint key. The internal
        # Qa now arrives in FP64 even when the public fields are in FP32.
        self.register_buffer("_public_dtype", projection.weight.new_empty(0), persistent=False)

    def get_output(
        self, Za: Tensor, Qa: Tensor, 
        Q: Optional[Tensor]=None, batch_seg: Optional[Tensor]=None, N=None,
    ) -> Dict[Literal["Qa", "Q"], Tensor]:
        '''
        Correct the atomic charge

        .. rubric:: Parameters

        Za: Long tensor of atomic numbers, shape [N * batch_size]

        Qa: Float tensor of atomic charges, shape [N * batch_size]

        Q: Float tensor of total charges, shape [batch_size]

        batch_seg: Long tensor of batch indices, shape [N * batch_size]

        .. rubric:: Returns

        Qa_corrected: Float tensor of corrected atomic charge, shape [N * batch_size]

        raw_Q: Float tensor of total atomic charge before correction, shape [batch_size]
        '''
        if batch_seg is None:
            batch_seg = torch.zeros_like(Za, dtype=torch.long)
        #number of atoms per batch (needed for charge scaling)
        size = batch_size_from_counts(N)
        N_per_batch = scatter_sum(torch.ones_like(batch_seg), batch_seg, size)
        view_shape = (-1, ) if Qa.dim() == 1 else (-1, 1)
        promote = self.accumulation_precision == "float64"
        dtype = self._public_dtype.dtype if hasattr(self, "_public_dtype") else Qa.dtype
        if promote:
            Qa = Qa.double()
        raw_Q = structure_sum(Qa, batch_seg, size)
        if Q is None: #assume desired total charge zero if not given
            Q = torch.zeros_like(N_per_batch)
        correction = (Q.view(view_shape) - raw_Q) / N_per_batch.view(view_shape).clamp_min(1)
        # One structure has one correction for every atom. Broadcast directly so
        # its backward is a sum rather than an indexed atomic add to a scalar.
        if size != 1:
            correction = correction[batch_seg]
        corrected = Qa + correction
        if promote:
            # Keep the mean and subtraction in FP64, including their pullbacks.
            return {"Qa": corrected.to(torch.promote_types(dtype, Q.dtype)), "Q": raw_Q.to(dtype)}
        return {"Qa": corrected, "Q": raw_Q}


class VelocityConservationLayer(BaseFFLayer):
    """Per graph, subtract the mean so each channel sums to zero over atoms."""

    def __init__(self) -> None:
        super().__init__(
            input_fields={"batch_seg", "Q_vel_a", "S_vel_a"},
            output_fields={"Q_vel_a", "S_vel_a"},
        )

    def get_output(
        self, batch_seg: Tensor, Q_vel_a: Tensor, S_vel_a: Tensor
    ) -> Dict[str, Tensor]:
        ones = torch.ones(batch_seg.shape[0], dtype=Q_vel_a.dtype, device=Q_vel_a.device)
        N_per = scatter_sum(ones, batch_seg)
        mean_q = scatter_sum(Q_vel_a, batch_seg) / N_per
        mean_s = scatter_sum(S_vel_a, batch_seg) / N_per
        return {
            "Q_vel_a": Q_vel_a - mean_q[batch_seg],
            "S_vel_a": S_vel_a - mean_s[batch_seg],
        }


class ElectrostaticEnergyLayer(BaseFFLayer):
    def __init__(
        self,
        cutoff_sr: Optional[float] = None,
        cutoff_lr: Optional[float] = None,
        Bohr_in_R: float = 0.5291772108,
        Hartree_in_E: float = 1,
        dielectric_constant: float = 1,
        cutoff_fn: CUTOFF_KEY_TYPE = "smooth",
        flavor: Literal["PhysNet", "SpookyNet", "SO3LR"] = "SpookyNet",
        electrostatic_energy_scale: float = 4.0,
        neighborlist_format_lr: Literal["sparse", "ordered_sparse"] = "sparse",
    ) -> None:
        r"""
        Pairwise electrostatic energy.

        Flavors:

        - ``PhysNet`` / ``SpookyNet``: shielded Coulomb with smooth SR blend [1].
        - ``SO3LR``: erf-damped Coulomb ``erf(r/σ)/r`` (Kabylda et al., JACS 2025);
          ``electrostatic_energy_scale`` is σ (pretrained SO3LR: 4.0). With
          ``cutoff_lr``, blends energy- and force-shifted forms on
          ``[0.45·Rc, Rc]``.

        .. rubric:: Parameters

        Bohr_in_R / Hartree_in_E: unit conversion (``kehalf = 0.5 * Bohr * Hartree``).

        cutoff_sr: short-range blend cutoff (required for PhysNet/SpookyNet).

        cutoff_lr: long-range cutoff; ignored interactions beyond this distance.

        .. rubric:: References

        [1] J. Chem. Theory Comput. 2019, 15, 3678−3693.
        """
        super().__init__(input_fields={"Dij_lr", "Qa", "idx_i", "idx_j", "Ra", "_md_dense_coulomb"},
                         output_fields={"E_ele_a"})
        self.flavor = flavor
        self.cutoff_lr = cutoff_lr
        self.dielectric_constant = dielectric_constant
        self.kehalf = 0.5 * Bohr_in_R * Hartree_in_E

        if flavor == "SO3LR":
            if neighborlist_format_lr not in {"sparse", "ordered_sparse"}:
                raise ValueError(
                    "neighborlist_format_lr must be 'sparse' or 'ordered_sparse'"
                )
            self.sigma = float(electrostatic_energy_scale)
            # sparse bidirectional list → kehalf; ordered_sparse → full ke = 2*kehalf
            self.pair_kehalf = (
                self.kehalf
                if neighborlist_format_lr == "sparse"
                else 2.0 * self.kehalf
            )
            self._switch = CUTOFF_REGISTER["smooth"]
            if cutoff_lr is not None and cutoff_lr > 0:
                self.cuton = 0.45 * float(cutoff_lr)
            return

        if cutoff_sr is None:
            raise TypeError("cutoff_sr is required for PhysNet/SpookyNet electrostatics")
        if flavor == "PhysNet":
            self.cutoff = cutoff_sr / 2
            self.cuton = 0
        elif flavor == "SpookyNet":
            self.cutoff = cutoff_sr * 0.75
            self.cuton = cutoff_sr * 0.25
        else:
            raise ValueError(f"Unknown electrostatic flavor: {flavor}")
        self.cutoff_fn = CUTOFF_REGISTER[cutoff_fn]

        if cutoff_lr is not None and cutoff_lr > 0:
            self.cutoff_lr2 = self.cutoff_lr * self.cutoff_lr
            self.two_div_cut = 2.0 / self.cutoff_lr
            if flavor == "PhysNet":
                self.lr_shield = self._simple_lr_shield
            else:
                self.rcutconstant = self.cutoff_lr / (self.cutoff_lr ** 2 + 1.0) ** 1.5
                self.cutconstant = (2 * self.cutoff_lr ** 2 + 1.0) / (self.cutoff_lr** 2 + 1.0) ** 1.5
                self.lr_shield = self._smooth_lr_shield

    def _lr_ordinary(self, Dij: Tensor) -> Tensor:
        return 1.0 / Dij + Dij / self.cutoff_lr2 - self.two_div_cut

    def _shield(self, Dij: Tensor) -> Tensor:
        return torch.sqrt(Dij * Dij + 1.0)

    def _simple_lr_shield(self, Dij: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        Dij_shield = self._shield(Dij)
        zeros = torch.zeros_like(Dij)
        condition = Dij < self.cutoff_lr
        return (
            torch.where(condition, self._lr_ordinary(Dij), zeros), 
            torch.where(condition, self._lr_ordinary(Dij_shield), zeros), condition, zeros
        )

    def _smooth_lr_shield(self, Dij: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        Dij_shield = self._shield(Dij)
        zeros = torch.zeros_like(Dij)
        condition = Dij < self.cutoff_lr
        return (
            torch.where(condition, self._lr_ordinary(Dij), zeros), 
            torch.where(condition, 1.0 / Dij_shield + Dij * self.rcutconstant - self.cutconstant, zeros),
            condition, zeros
        )

    @staticmethod
    def _erf_potential(r: Tensor, sigma: float) -> Tensor:
        return gaussian_coulomb(r.square(), 1.0 / sigma)

    @staticmethod
    def _erf_shifts(r: Tensor, sigma: float) -> Tuple[Tensor, Tensor]:
        value, derivative = gaussian_coulomb(r.square(), 1.0 / sigma, with_derivative=True)
        return value, (2 * r) * derivative

    def _get_E_ele_a_so3lr(
        self, Dij_lr: Tensor, Qa: Tensor, idx_i: Tensor, idx_j: Tensor
    ) -> Tensor:
        if Qa.dim() > 1:
            Qa = Qa.squeeze(-1)
        r = Dij_lr.reshape(-1)
        qi = Qa[idx_i]
        qj = Qa[idx_j]
        pairwise = self._erf_potential(r, self.sigma)
        if self.cutoff_lr is None or self.cutoff_lr <= 0:
            edge = self.pair_kehalf * qi * qj * pairwise / self.dielectric_constant
        else:
            cutoff = float(self.cutoff_lr)
            f = self._switch(r, cutoff, self.cuton)
            shift, force_shift = self._erf_shifts(r.new_full((), cutoff), self.sigma)
            energy_shifted = pairwise - shift
            force_shifted = energy_shifted - force_shift * (r - cutoff)
            blended = f * energy_shifted + (1.0 - f) * force_shifted
            edge = self.pair_kehalf * qi * qj * blended / self.dielectric_constant
            edge = torch.where(r < cutoff, edge, torch.zeros_like(edge))
        return scatter_sum(edge, idx_i, len(Qa))

    def get_E_ele_a(self, Dij_lr: Tensor, Qa: Tensor, idx_i: Tensor, idx_j: Tensor,
                    Ra: Optional[Tensor] = None, _md_dense_coulomb: bool = False) -> Tensor:
        '''
        Compute the atomic electrostatic energy

        .. rubric:: Parameters

        Dij: Float tensor of pair distances, shape [N_pair * batch_size]

        Qa: Float tensor of atomic charges, shape [N * batch_size]

        idx_i: Long tensor of the first indices of pairs, shape [N_pair * batch_size]

        idx_j: Long tensor of the second indices of pairs, shape [N_pair * batch_size]

        .. rubric:: Returns

        Ea: Float tensor of atomic electrostatic energy, shape [N * batch_size]
        '''
        if self.flavor == "SO3LR":
            if _md_dense_coulomb and not (0 < (self.cutoff_lr or 0) < math.inf):
                raise ValueError("An untruncated SO3LR potential requires the complete pair list")
            limit = md_edge_limit(idx_i.numel())
            if limit:
                def energy(r, i, j, q):
                    return self._get_E_ele_a_so3lr(r, q, i, j)
                return sparse_pair_tiles(energy, Dij_lr.reshape(-1), idx_i, idx_j, (Qa,), limit)
            return self._get_E_ele_a_so3lr(Dij_lr, Qa, idx_i, idx_j)
        if _md_dense_coulomb:
            if self.training or Ra is None or (self.cutoff_lr or 0) > 0:
                raise ValueError("Molecular Coulomb tails require eval mode and untruncated shielded Coulomb")
            switch = self.cutoff_fn(Dij_lr, self.cutoff, self.cuton)
            near = switch / self._shield(Dij_lr) + (1 - switch) / Dij_lr
            near = near.masked_fill(Dij_lr >= self.cutoff, 0)
            near = near.reshape((-1,) + (1,) * (Qa.ndim - 1)) * Qa[idx_j]
            potential = scatter_sum(near, idx_i, len(Qa))
            if len(Qa):
                potential = potential + MolecularCoulombTail.apply(Ra, Qa, self.cutoff)
            return self.kehalf / self.dielectric_constant * Qa * potential
        if Qa.device.type == "cpu" or Qa.dim() > 1:
            fac = self.kehalf * Qa[idx_i] * Qa[idx_j] / self.dielectric_constant
        else:
            fac = self.kehalf * Qa.gather(0, idx_i) * Qa.gather(0, idx_j) / self.dielectric_constant
        switch = self.cutoff_fn(Dij_lr, self.cutoff, self.cuton)
        cswitch = 1 - switch
        view_shape = (-1, 1) if Qa.dim() > 1 else (-1,)
        if self.cutoff_lr is None or self.cutoff_lr <= 0:
            Eele_ordinary = 1.0 / Dij_lr
            Eele_shielded = 1.0 / self._shield(Dij_lr)
            Eele = fac * (switch * Eele_shielded + cswitch * Eele_ordinary).view(view_shape)
        else:
            Eele_ordinary, Eele_shielded, condition, zeros = self.lr_shield(Dij_lr)
            # combine shielded and ordinary interactions and apply prefactors
            Eele = fac * (switch * Eele_shielded + cswitch * Eele_ordinary).view(view_shape)
            Eele = torch.where(condition.view(view_shape), Eele, zeros.view(view_shape))
        return scatter_sum(Eele, idx_i, len(Qa))


def require_uniform_molecular_charge(values: Tensor, batch_seg: Optional[Tensor]) -> None:
    """Reject a per-atom total that is not constant inside one molecule.

    ``values`` is one charge per atom. ``batch_seg is None`` means every atom
    belongs to the same molecule.
    """
    flat = values.reshape(-1)
    n_atoms = int(flat.numel())
    if n_atoms <= 1:
        return
    if batch_seg is None:
        index = torch.zeros(n_atoms, dtype=torch.long, device=flat.device)
    else:
        index = batch_seg.to(device=flat.device).long().reshape(-1)
        if index.numel() != n_atoms:
            raise ValueError(
                f"batch_seg length {index.numel()} != number of charge values {n_atoms}"
            )
    # Adjacent atoms in molecule order suffice, including sparse or
    # interleaved molecule IDs. All intermediate shapes depend only on N.
    labels, order = torch.sort(index)
    ordered = flat.detach()[order]
    finite = torch.isfinite(flat).all()
    nonnegative = labels[0] >= 0
    uniform = ((labels[1:] != labels[:-1]) | (ordered[1:] == ordered[:-1])).all()
    message = ("Q must be one molecular total per molecule. A length-N Q has to "
               "repeat that total on every atom of the molecule.")
    if torch.compiler.is_compiling():
        torch._assert_async(finite, "Q must be finite")
        torch._assert_async(nonnegative, "batch_seg must be non-negative")
        torch._assert_async(uniform, message)
    else:
        if not finite:
            raise ValueError("Q must be finite")
        if not nonnegative:
            raise ValueError("batch_seg must be non-negative")
        if not uniform:
            raise ValueError(message)


def resolve_total_charge(
    n_atoms: int,
    charge: Optional[Tensor],
    batch_seg: Optional[Tensor],
    like: Tensor,
) -> Tensor:
    """Molecular total charge written on every atom. Missing ``Q`` is 0.

    A length-``N`` ``Q`` is that total already copied onto each atom. Values
    inside one molecule have to match; pass one value per molecule with
    ``batch_seg`` when the molecules differ.
    """
    if n_atoms == 0:
        return like.new_zeros(0)
    if charge is None:
        return like.new_zeros(n_atoms)
    values = charge.to(device=like.device, dtype=like.dtype).reshape(-1)
    if values.numel() == 1:
        return values.expand(n_atoms)
    if values.numel() == n_atoms:
        require_uniform_molecular_charge(values, batch_seg)
        return values
    if batch_seg is None:
        raise ValueError(
            f"Q has {values.numel()} values for {n_atoms} atoms; pass batch_seg "
            "when Q is the per-molecule total charge"
        )
    index = batch_seg.to(device=like.device).long()
    if index.numel() != n_atoms:
        raise ValueError(
            f"batch_seg length {index.numel()} != number of atoms {n_atoms}"
        )
    if torch.compiler.is_compiling():
        torch._assert_async((index < values.numel()).all(),
                            "batch_seg indexes outside the supplied molecular charges")
    elif index.numel() and int(index.max()) >= values.numel():
        raise ValueError(
            f"Q has {values.numel()} molecule values but batch_seg "
            f"indexes {int(index.max())}"
        )
    return values[index]


CHARGE_BALANCE_EPS = 1e-6
CHARGE_BALANCE_MODES = ("legacy", "damped", "uniform_prior")


def validate_charge_balance(mode: str) -> str:
    if mode not in CHARGE_BALANCE_MODES:
        raise ValueError(f"charge_balance must be one of {CHARGE_BALANCE_MODES}")
    return mode


def neutral_charge_equilibration(
    charges: Tensor,
    weights: Tensor,
    total_charge: Tensor,
    batch_seg: Optional[Tensor] = None,
    eps: float = CHARGE_BALANCE_EPS,
    *,
    mode: str = "legacy",
) -> Tensor:
    """Shift each channel toward the molecular total charge.

    ``charges`` and ``weights`` have shape ``[N, C]`` (a 1-D input is treated
    as one channel). ``weights`` are the non-negative redistribution weights;
    TensorNet2 passes the square of the network output. ``total_charge`` is
    the molecular total already written on every atom, shape ``[N]`` or
    ``[N, 1]``, and it must be the same value on every atom of a molecule.
    With ``damped`` the remaining deficit fraction is eps/(S+eps), including
    at zero total weight S (TorchMD-Net). ``legacy`` preserves Enerzyme's
    discontinuous switch to a uniform shift at S=0. ``uniform_prior`` adds
    eps/N to each numerator too, so the weights sum to one continuously
    in real arithmetic. Both continuous modes require positive eps.
    """
    validate_charge_balance(mode)
    if charges.shape != weights.shape:
        raise ValueError(
            f"charges and weights must share a shape, got {tuple(charges.shape)} "
            f"and {tuple(weights.shape)}"
        )
    squeezed = charges.ndim == 1
    if squeezed:
        charges = charges.unsqueeze(-1)
        weights = weights.unsqueeze(-1)
    n_atoms = int(charges.shape[0])
    if batch_seg is None:
        batch_seg = torch.zeros(n_atoms, dtype=torch.long, device=charges.device)
    elif batch_seg.shape[0] != n_atoms:
        raise ValueError(
            f"batch_seg length {batch_seg.shape[0]} != number of atoms {n_atoms}"
        )
    target = total_charge.to(device=charges.device, dtype=charges.dtype).reshape(-1)
    if target.numel() == 1:
        target = target.expand(n_atoms)
    elif target.numel() != n_atoms:
        raise ValueError(
            f"total_charge must have 1 or {n_atoms} values, got {target.numel()}"
        )
    require_uniform_molecular_charge(target, batch_seg)
    original = charges.dtype
    if mode != "legacy":
        if type(eps) not in (int, float) or not 0 < eps < math.inf:
            raise ValueError("Continuous charge balancing requires finite positive eps")
        valid = ((weights >= 0) & torch.isfinite(weights)).all()
        message = "Continuous charge balancing requires finite nonnegative weights"
        if torch.compiler.is_compiling():
            torch._assert_async(valid, message)
        elif not valid:
            raise ValueError(message)
        # eps/N may disappear entirely in half precision.
        if original in (torch.float16, torch.bfloat16):
            charges, weights, target = charges.float(), weights.float(), target.float()
        if not torch.finfo(weights.dtype).tiny <= eps <= torch.finfo(weights.dtype).max:
            raise ValueError("eps must be representable as a normal number in the accumulation dtype")
    raw_sum = scatter_sum(weights, batch_seg)
    # Infer the graph count once. Repeating max(batch_seg) produces unrelated
    # symbolic sizes in older compilers even for the very same segment tensor.
    size = raw_sum.shape[0]
    if mode != "damped":
        counts = scatter_sum(charges.new_ones((n_atoms, 1)), batch_seg, size)
        count = counts[batch_seg].clamp_min(1)
    if mode == "legacy":
        dead = raw_sum <= 0
        effective = torch.where(dead[batch_seg], torch.ones_like(weights) / count, weights)
        summed_weights = scatter_sum(effective, batch_seg, size)
        summed_weights = summed_weights + torch.where(
            dead,
            torch.zeros_like(summed_weights),
            summed_weights.new_full((), float(eps)),
        )
    else:
        effective = weights if mode == "damped" else weights + eps / count
        summed_weights = raw_sum + eps
    summed_charges = scatter_sum(charges, batch_seg, size)
    delta = target.unsqueeze(-1) - summed_charges[batch_seg]
    updated = charges + effective / summed_weights[batch_seg] * delta
    if mode != "legacy":
        updated = updated.to(original)
    return updated.squeeze(-1) if squeezed else updated


def aimnet_charge_damping(distance: Tensor, damping_cutoff: float = 4.6) -> Tensor:
    """AIMNet2 short-range factor: 0 at ``r = 0``, about 1 for ``r >= cutoff``.

    This removes the Coulomb singularity. It is not the message-passing cutoff.
    The constant ``exp(-1)`` is the AIMNet normalization.
    """
    if float(damping_cutoff) <= 0:
        raise ValueError(f"damping_cutoff must be positive, got {damping_cutoff}")
    # Combine the exp(-1) normalization before exponentiation. Subtracting
    # two nearly equal values loses the leading r^2 term and changes the
    # derivative of the screened 1/r kernel. Keep the upper clamp below
    # one even when the input dtype cannot represent 1 - 1e-6.
    promote = distance.dtype in (torch.float16, torch.bfloat16)
    r = distance.float() if promote else distance
    q = (r / float(damping_cutoff)).clamp(0, 1.0 - 1e-6).square()
    result = -torch.expm1(-q / (1.0 - q))
    return result.to(distance.dtype) if promote else result


def coulomb_kernel(
    distance: Tensor,
    cutoff: Optional[float] = None,
    epsilon_solvent: float = 78.3,
    reaction_field: bool = False,
) -> Tensor:
    """``1/r``, or the OpenMM reaction-field kernel when ``reaction_field`` is set."""
    inverse = 1.0 / distance.clamp_min(1e-12)
    if not reaction_field:
        return inverse
    if cutoff is None or float(cutoff) <= 0:
        raise ValueError("reaction_field requires a positive cutoff")
    if float(epsilon_solvent) <= 0:
        raise ValueError(f"epsilon_solvent must be positive, got {epsilon_solvent}")
    cutoff_f = float(cutoff)
    epsilon = float(epsilon_solvent)
    k_rf = (1.0 / cutoff_f**3) * (epsilon - 1.0) / (2.0 * epsilon + 1.0)
    c_rf = (1.0 / cutoff_f) * (3.0 * epsilon) / (2.0 * epsilon + 1.0)
    return inverse + k_rf * distance.square() - c_rf


def expand_coulomb_weights(
    layer_weights: Optional[Sequence[float]],
    n_channels: int,
    like: Tensor,
) -> Tensor:
    """Broadcast per-stage weights across charge channels and normalize.

    ``None`` gives every channel the same weight. A list whose length equals
    the channel count is used as-is. A shorter list is repeated across
    contiguous stages when it divides ``n_channels``. The result sums to 1.
    """
    if n_channels < 1:
        raise ValueError(f"n_channels must be >= 1, got {n_channels}")
    if layer_weights is None:
        weights = like.new_ones(n_channels)
    else:
        values = [float(value) for value in layer_weights]
        if len(values) < 1:
            raise ValueError("layer_weights must contain at least one value")
        if n_channels % len(values) != 0:
            raise ValueError(
                f"layer_weights has length {len(values)}, which does not divide "
                f"{n_channels} charge channels. Pass one weight per stage or one "
                "weight per channel."
            )
        stage = like.new_tensor(values)
        weights = stage.repeat_interleave(n_channels // len(values))
    total = weights.sum()
    if torch.compiler.is_compiling():
        torch._assert_async(total != 0, "layer_weights must not sum to zero")
    elif total == 0:
        raise ValueError("layer_weights must not sum to zero")
    return weights / total


def intramolecular_pair_indices(positions: Tensor, batch_seg: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
    """Distinct atom pairs in the same molecule, in upper-triangle order."""
    n_atoms = positions.shape[0]
    if (batch_seg is not None and not torch.compiler.is_compiling()
            and n_atoms >= (2048 if positions.is_cuda else 128) and batch_seg.dtype in (torch.int32, torch.int64)
            and batch_seg.ndim == 1 and batch_seg.shape[0] == n_atoms and batch_seg.device == positions.device):
        return intramolecular_pairs(batch_seg)
    left, right = torch.triu_indices(n_atoms, n_atoms, offset=1, device=positions.device)
    if batch_seg is not None:
        same_molecule = torch.where(batch_seg[left] == batch_seg[right])[0]
        left, right = left[same_molecule], right[same_molecule]
    return left, right


def intramolecular_upper_pairs(
    positions: Tensor, batch_seg: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Upper-triangle pairs that stay inside one molecule. No periodic images."""
    left, right = intramolecular_pair_indices(positions, batch_seg)
    if positions.shape[0] <= 1:
        return left, right, positions.new_zeros(0)
    distance = torch.linalg.vector_norm(positions[left] - positions[right], dim=-1)
    return left, right, distance


class WeightedCoulombEnergyLayer(BaseFFLayer):
    """Multi-channel Coulomb from AIMNet2 / TensorNet2.

    ``charge_channels`` is ``[N, C]``. Each channel contributes ``q_i q_j``
    times a damped kernel; those energies are then averaged with
    ``layer_weights``. The prefactor is ``kehalf = 0.5 * Bohr_in_R *
    Hartree_in_E``. ``pairs: all_to_all`` builds one undirected pair per
    molecule from ``Ra`` and adds that energy to both atoms, which is the
    vacuum AceFF path (no periodic images). ``pairs: directed`` reads
    ``idx_i``, ``idx_j``, and ``Dij_lr`` and adds ``kehalf`` only onto
    ``idx_i``, so a bidirectional neighbor list totals the full Coulomb.
    A positive ``cutoff`` drops longer pairs. ``reaction_field`` replaces
    ``1/r`` with the OpenMM reaction-field kernel and needs that cutoff.
    ``EnergyReduce`` adds the atomic term because the field is ``E_coul_a``.
    """

    _force_pair_fields = ("Ra", "batch_seg")

    def _prepare_force_pairs(self, Ra, batch_seg):
        if self.pairs == "all_to_all" and self.cutoff is None:
            return intramolecular_pair_indices(Ra, batch_seg)
        return None

    def __init__(
        self,
        layer_weights: Optional[List[float]] = None,
        damping_cutoff: float = 4.6,
        cutoff: Optional[float] = None,
        reaction_field: bool = False,
        epsilon_solvent: float = 78.3,
        pairs: Literal["all_to_all", "directed"] = "all_to_all",
        Bohr_in_R: float = 0.5291772105638411,
        Hartree_in_E: float = 1.0,
    ) -> None:
        if pairs not in {"all_to_all", "directed"}:
            raise ValueError("pairs must be 'all_to_all' or 'directed', got {0}".format(pairs))
        if float(damping_cutoff) <= 0:
            raise ValueError(f"damping_cutoff must be positive, got {damping_cutoff}")
        if cutoff is not None and float(cutoff) <= 0:
            raise ValueError(f"cutoff must be positive, got {cutoff}")
        if reaction_field and cutoff is None:
            raise ValueError("reaction_field requires cutoff")
        if float(Bohr_in_R) <= 0 or float(Hartree_in_E) <= 0:
            raise ValueError("Bohr_in_R and Hartree_in_E must be positive")
        super().__init__(
            input_fields={"Ra", "charge_channels", "batch_seg", "idx_i", "idx_j", "Dij_lr",
                          "_md_weighted_coulomb"},
            output_fields={"E_coul_a"},
        )
        self.layer_weights = None if layer_weights is None else [float(value) for value in layer_weights]
        self.damping_cutoff = float(damping_cutoff)
        self.cutoff = None if cutoff is None else float(cutoff)
        self.reaction_field = bool(reaction_field)
        self.epsilon_solvent = float(epsilon_solvent)
        self.pairs = pairs
        self.kehalf = 0.5 * float(Bohr_in_R) * float(Hartree_in_E)

    def _radial_kernel(self, distance):
        return aimnet_charge_damping(distance, self.damping_cutoff) * coulomb_kernel(
            distance, self.cutoff, self.epsilon_solvent, self.reaction_field
        )

    def get_E_coul_a(
        self,
        Ra: Tensor,
        charge_channels: Tensor,
        batch_seg: Optional[Tensor] = None,
        idx_i: Optional[Tensor] = None,
        idx_j: Optional[Tensor] = None,
        Dij_lr: Optional[Tensor] = None,
        _pair_indices: Optional[Tuple[Tensor, Tensor]] = None,
        _md_weighted_coulomb: bool = False,
    ) -> Tensor:
        if charge_channels.ndim == 1:
            charge_channels = charge_channels.unsqueeze(-1)
        if charge_channels.ndim != 2 or charge_channels.shape[0] != Ra.shape[0]:
            raise ValueError(
                "charge_channels must have shape [N, C] aligned with Ra, "
                f"got {tuple(charge_channels.shape)} and {tuple(Ra.shape)}"
            )
        n_atoms = int(Ra.shape[0])
        energy = Ra.new_zeros(n_atoms)
        if n_atoms == 0:
            return energy
        weights = expand_coulomb_weights(
            self.layer_weights, int(charge_channels.shape[-1]), Ra
        )
        if (
            self.pairs == "all_to_all" and _md_weighted_coulomb and not self.training
            and _pair_indices is None and torch.promote_types(Ra.dtype, charge_channels.dtype) == Ra.dtype
        ):
            if n_atoms == 1:
                return energy
            charges = charge_channels.to(Ra.dtype)
            potential = MolecularChargePotential.apply(
                Ra, charges, batch_seg, self._radial_kernel, self.cutoff
            )
            return self.kehalf * (weights * charges * potential).sum(dim=-1)
        if self.pairs == "all_to_all":
            if _pair_indices is None:
                left, right, distance = intramolecular_upper_pairs(Ra, batch_seg)
            else:
                left, right = _pair_indices
                distance = torch.linalg.vector_norm(Ra[left] - Ra[right], dim=-1)
            add_both = True
        else:
            if idx_i is None or idx_j is None or Dij_lr is None:
                raise ValueError("pairs: directed requires idx_i, idx_j, and Dij_lr")
            left = idx_i.reshape(-1).long()
            right = idx_j.reshape(-1).long()
            distance = Dij_lr.reshape(-1).to(dtype=Ra.dtype)
            add_both = False
        if self.cutoff is not None and distance.numel():
            keep = (distance < self.cutoff).nonzero(as_tuple=True)[0]
            left, right, distance = (v.index_select(0, keep) for v in (left, right, distance))
        if distance.numel() == 0:
            return energy
        damping = aimnet_charge_damping(distance, self.damping_cutoff)
        kernel = coulomb_kernel(
            distance, self.cutoff, self.epsilon_solvent, self.reaction_field
        )
        pair = self.kehalf * damping * kernel
        trial = None if torch.compiler.is_compiling() else planned_kernel(self)
        edge = _charge_pair_energy(pair, charge_channels, weights, left, right, trial=trial)
        energy = energy.index_add(0, left, edge)
        if add_both:
            energy = energy.index_add(0, right, edge)
        return energy


def _charge_pair_energy(pair, charges, weights, left, right, *, trial=None):
    """Move stage weights to the atoms and factor the scalar distance kernel out of the sum."""
    if (not torch.compiler.is_compiling() and charges.dtype == pair.dtype == weights.dtype
            and pair.dtype in (torch.float32, torch.float64) and not torch.is_autocast_enabled(pair.device.type)
            and pair.numel() >= max(charges.shape[0], 256) and charges.shape[1] > 1
            and (not pair.is_cuda or pair.numel() * charges.shape[1] >= (1 << 20)
                 or (torch.is_grad_enabled() and (charges.requires_grad or pair.requires_grad)))):
        scores = sparse_head_dot(charges * weights, charges, left, right, 1, trial=trial)
        return pair * scores.squeeze(-1)
    channel = pair.unsqueeze(-1) * charges[left] * charges[right]
    return (channel * weights.unsqueeze(0)).sum(dim=-1)


class _ConjugateModes(NamedTuple):
    """One representative of each ±k pair, including in a prepared force graph."""

    atoms: Optional[Tensor]  # None represents the complete input in a single cell.
    modes: Tensor


class _PhaseFactors(torch.autograd.Function):
    """The phase VJP reuses both structure-factor bases, including at higher orders."""

    generate_vmap_rule = True

    @staticmethod
    def forward(phase):
        return torch.cos(phase), torch.sin(phase)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*output)
        ctx.save_for_forward(*output)

    @staticmethod
    def backward(ctx, grad_cos, grad_sin):
        cosine, sine = ctx.saved_tensors
        return torch.addcmul(grad_sin * cosine, grad_cos, sine, value=-1)

    @staticmethod
    def jvp(ctx, tangent):
        cosine, sine = ctx.saved_tensors
        return -tangent * sine, tangent * cosine


class EwaldElectrostaticEnergyLayer(BaseFFLayer):
    r"""Three-dimensional, tin-foil Ewald energy for point charges in periodic cells.

    The directed real-space neighbor list must cover ``cutoff_real``, including
    periodic images of the same atom. ``k_cutoff`` is a spherical reciprocal
    cutoff in inverse position units. ``alpha`` splits the sum between real and
    reciprocal space and defaults to ``4 / cutoff_real + 1e-3``. Each row of
    ``cell`` is a direct lattice vector. Supplying a cell without ``pbc`` implies
    periodicity along all three axes.

    A charged cell includes a uniform neutralizing background. In Coulomb
    units its energy contribution is :math:`-\pi Q^2/(2 V \alpha^2)`.
    The reciprocal and background energies are distributed over atoms in
    proportion to their squared charge, with the same small offset as
    SpookyNet. Each charge channel of an ensemble is summed independently.

    With ``use_fused_ewald=True``, use conjugate symmetry of real charges to
    evaluate half the reciprocal modes. Eager derivatives reuse the sine
    and cosine factors. Apply the receiver charge once per atom after
    the real-space sum. Both branches retain cell
    gradients inside a fixed neighbor list and reciprocal shell.

    .. rubric:: References

    * P. P. Ewald, Ann. Phys. 369, 253–287 (1921).
    * O. T. Unke et al., Nat. Commun. 12, 7273 (2021).
    * B. Cheng, `Latent Ewald Summation <https://github.com/ChengUCB/les>`_,
      for the reciprocal-lattice convention.
    * T. J. Giese et al., J. Chem. Theory Comput. 11, 436–450 (2015),
      `uniform-background correction <https://doi.org/10.1021/ct5007983>`_.
    """

    _force_pair_fields = ("Ra", "cell", "batch_seg", "pbc")
    use_fused_ewald = False  # full-module checkpoints created before this option

    def __init__(
        self, cutoff_real: float, k_cutoff: float, alpha: Optional[float] = None,
        Bohr_in_R: float = 0.5291772108, Hartree_in_E: float = 1,
        dielectric_constant: float = 1, use_fused_ewald: bool = False,
    ) -> None:
        super().__init__(input_fields={"Ra", "Qa", "idx_i", "idx_j", "Dij_lr", "cell", "pbc", "batch_seg"},
                         output_fields={"E_ele_a"})
        self.cutoff_real = float(cutoff_real)
        self.k_cutoff = float(k_cutoff)
        if type(use_fused_ewald) is not bool:
            raise ValueError("use_fused_ewald must be boolean")
        self.use_fused_ewald = use_fused_ewald
        self.dielectric_constant = dielectric_constant
        if not all(math.isfinite(x) and x > 0 for x in (self.cutoff_real, dielectric_constant)):
            raise ValueError("Ewald cutoff_real and dielectric_constant must be positive and finite")
        if not math.isfinite(self.k_cutoff) or self.k_cutoff < 0:
            raise ValueError("Ewald k_cutoff must be nonnegative and finite")
        self.alpha = 4.0 / self.cutoff_real + 1e-3 if alpha is None else float(alpha)
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("Ewald alpha must be positive and finite")
        self.alpha2 = self.alpha ** 2
        self.ke = Bohr_in_R * Hartree_in_E
        if self.alpha * self.cutoff_real < 4.0:
            import warnings
            warnings.warn("Ewald alpha * cutoff_real < 4 can give an inaccurate truncated real-space sum",
                          stacklevel=2)

    def _lattices(self, Ra, cell):
        if cell is None:
            raise ValueError("EwaldElectrostaticEnergy requires a periodic cell")
        if cell.ndim == 2:
            cell = cell.unsqueeze(0)
        if cell.ndim != 3 or cell.shape[1:] != (3, 3):
            raise ValueError("Ewald cell must have shape (3, 3) or (graphs, 3, 3)")
        cell = cell.to(Ra)
        volume = torch.linalg.det(cell).abs()
        reciprocal = (2 * math.pi) * torch.linalg.inv_ex(cell).inverse.transpose(-1, -2)
        return cell, volume, reciprocal

    def _sites_and_modes(self, Ra, batch_seg, pbc, cell, volume, reciprocal):
        if not (torch.isfinite(volume) & (volume > 0)).all():
            raise ValueError("Ewald requires a finite, nonsingular cell for each periodic structure")
        if pbc is not None and (pbc.numel() != 3 * len(cell) or not pbc.all()):
            raise ValueError("Ewald requires periodicity along all three axes of every structure")
        single = self.use_fused_ewald and len(cell) == 1
        if batch_seg is None:
            if len(cell) != 1:
                raise ValueError("Ewald requires batch_seg to assign atoms to multiple cells")
            if not single:
                batch_seg = torch.zeros(Ra.shape[0], device=Ra.device, dtype=torch.long)
        elif batch_seg.shape != (Ra.shape[0],):
            raise ValueError("Ewald requires one batch_seg index per atom")
        elif batch_seg.numel() and ((batch_seg < 0) | (batch_seg >= len(cell))).any():
            raise ValueError("Ewald batch_seg must reference a cell for every structure")
        # For k = n @ reciprocal, n_i = k · cell[i] / (2 pi). This bound
        # includes cancelling reciprocal vectors even for a skewed lattice.
        bounds = (self.k_cutoff / (2 * math.pi) * cell.norm(dim=-1)).ceil().long()
        result = []
        # Read all three integer extents of all cells with a single transfer.
        # Scalar extraction also works on storage-less torch.func wrappers.
        if self.use_fused_ewald:
            bounds = bounds.cpu()
        for graph, row in enumerate(bounds.unbind()):
            extents = [int(n.item()) for n in row.unbind()]
            atoms = None if single else (batch_seg == graph).nonzero(as_tuple=True)[0]
            axes = [torch.arange(-n, 1 if self.use_fused_ewald and axis == 0 else n + 1, device=cell.device)
                    for axis, n in enumerate(extents)]
            modes = torch.cartesian_prod(*axes)
            if self.use_fused_ewald:
                # Lexicographic order pairs row j with row -1-j. The origin is
                # the middle row of the original symmetric integer box.
                modes = modes[:math.prod(2 * n + 1 for n in extents) // 2]
            k2 = (modes.to(Ra.dtype) @ reciprocal[graph]).square().sum(dim=1)
            modes = modes[(k2 > 0) & (k2 <= self.k_cutoff ** 2)]
            result.append(_ConjugateModes(atoms, modes) if self.use_fused_ewald else (atoms, modes))
        return tuple(result)

    @torch.no_grad()
    def _prepare_force_pairs(self, Ra, cell, batch_seg, pbc):
        # Prepare only discrete membership before the coordinate VJP. Lattice
        # vectors, volumes, structure factors and charges remain differentiable.
        return self._sites_and_modes(Ra, batch_seg, pbc, *self._lattices(Ra, cell))

    def _reciprocal_graph(self, positions, charges, volume, k, multiplicity=1):
        k2 = k.square().sum(dim=1)
        phase = positions @ k.T
        if self.use_fused_ewald and not torch.compiler.is_compiling() and phase.requires_grad:
            cosine, sine = _PhaseFactors.apply(phase)
        else:
            cosine, sine = torch.cos(phase), torch.sin(phase)
        real = cosine.T.to(charges.dtype) @ charges
        imag = sine.T.to(charges.dtype) @ charges
        kernel = torch.exp(-k2 / (4 * self.alpha2)) / k2
        prefactor = (multiplicity * 2 * math.pi) / volume
        reciprocal = prefactor * (kernel[:, None] * (real.square() + imag.square())).sum(0)
        background = -math.pi * charges.sum(0).square() / (2 * volume * self.alpha2)
        weights = charges.square() + 1e-8
        return weights / weights.sum(0).clamp_min(1e-8) * (reciprocal + background)

    def get_E_ele_a(self, Ra: Tensor, Qa: Tensor, idx_i: Tensor, idx_j: Tensor, Dij_lr: Tensor,
                    cell: Optional[Tensor] = None, batch_seg: Optional[Tensor] = None,
                    pbc: Optional[Tensor] = None, _pair_indices=None) -> Tensor:
        """Return the real, reciprocal, self and background energies per atom."""
        if Qa.ndim not in (1, 2) or Qa.shape[0] != Ra.shape[0]:
            raise ValueError("Ewald charges must have shape (atoms,) or (atoms, channels)")
        cell, volumes, lattices = self._lattices(Ra, cell)
        if _pair_indices is None:
            with torch.no_grad():
                _pair_indices = self._sites_and_modes(Ra, batch_seg, pbc, cell, volumes, lattices)
        charges = Qa[:, None] if Qa.ndim == 1 else Qa
        charges = charges.to(torch.promote_types(Ra.dtype, Qa.dtype))
        r = Dij_lr.clamp_min(1e-12)
        kernel = torch.where(Dij_lr < self.cutoff_real, torch.erfc(self.alpha * r) / r, 0.0)
        if self.use_fused_ewald:
            source = kernel[:, None] * charges.index_select(0, idx_j)
            real = 0.5 * charges * scatter_sum(source, idx_i, Ra.shape[0])
        else:
            pairs = 0.5 * kernel[:, None] * charges[idx_i] * charges[idx_j]
            real = scatter_sum(pairs, idx_i, Ra.shape[0])
        if len(_pair_indices) == 1 and _pair_indices[0][0] is None:
            # Avoid a dynamic nonzero, two gathers and a scatter for one cell.
            k = _pair_indices[0].modes.to(Ra.dtype) @ lattices[0]
            reciprocal = self._reciprocal_graph(Ra, charges, volumes[0], k, 2)
        else:
            reciprocal = torch.zeros_like(charges)
            for graph, prepared in enumerate(_pair_indices):
                atoms, modes = prepared
                k = modes.to(Ra.dtype) @ lattices[graph]
                multiplicity = 2 if isinstance(prepared, _ConjugateModes) else 1
                atomic = self._reciprocal_graph(Ra[atoms], charges[atoms], volumes[graph], k, multiplicity)
                reciprocal.index_copy_(0, atoms, atomic)
        energy = (self.ke / self.dielectric_constant) * (
            real + reciprocal - self.alpha / math.sqrt(math.pi) * charges.square()
        )
        return energy[:, 0] if Qa.ndim == 1 else energy


class AtomicCharge2DipoleLayer(BaseFFLayer):
    def __init__(self) -> None:
        super().__init__(input_fields={"Qa", "Ra", "batch_seg", "N"}, output_fields={"M2"})

    def get_M2(self, Qa: Tensor, Ra: Tensor, batch_seg: Optional[Tensor]=None, N=None) -> Tensor:
        Pa = Qa.unsqueeze(1) * Ra.view((-1, 3, 1) if Qa.dim() > 1 else (-1, 3))
        return structure_sum(Pa, batch_seg, batch_size_from_counts(N))
