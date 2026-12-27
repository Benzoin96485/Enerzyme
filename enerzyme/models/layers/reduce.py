import math
from typing import Dict, List, Set
import torch
from torch import Tensor
from ..mp.nn.guards import needs_device_check
from . import BaseFFLayer
from ..mp.ops import batch_size_from_counts, structure_sum
from ..mp.ops.scatter import validate_accumulation_precision
from ..mp.precision_regions import bind_affines


def _fixed_scalar(name, value):
    if value is None:
        return None
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real scalar.")
    # Preserve YAML precision until the model is cast. A zero-dimensional
    # tensor follows the dtype of the energy rows in ordinary arithmetic.
    return torch.tensor(value, dtype=torch.float64)


class EnergyReduceLayer(BaseFFLayer):
    """Scale Ea, add physical terms, sum by structure and add a fixed offset.

    Optional FP64 accumulation includes both constants before the final cast.
    The molecular offset is never distributed over atoms.
    """

    accumulation_precision = "native"
    include_affines = 0

    def __init__(self, accumulation_precision: str = "native", include_affines: int = 0,
                 built_layers=None, *, atomic_scale: float | None = None,
                 molecular_shift: float | None = None) -> None:
        super().__init__(input_fields={"Ea", "batch_seg", "Za", "N"}, output_fields={"E", "Ea"})
        self.accumulation_precision = validate_accumulation_precision(accumulation_precision)
        bind_affines(built_layers, self, "Ea", include_affines)
        self.register_buffer("atomic_scale", _fixed_scalar("atomic_scale", atomic_scale))
        self.register_buffer("molecular_shift", _fixed_scalar("molecular_shift", molecular_shift))

    def get_relevant_input_fields(self, net_input_fields: Set[str]) -> Set[str]:
        relevant_input_fields = set()
        for k in net_input_fields:
            if k[0] == "E" and k[-1] == "a" and len(k) > 2:
                relevant_input_fields.add(k)
        return relevant_input_fields

    def get_output(self, **relevant_input: Dict[str, Tensor]) -> Dict[str, Tensor]:
        Ea = relevant_input["Ea"]
        promote = self.accumulation_precision == "float64"
        dtype = self._public_dtype.dtype if hasattr(self, "_public_dtype") else Ea.dtype
        if promote:
            Ea = Ea.double()
        # Older serialized modules predate the two optional buffers.
        scale = getattr(self, "atomic_scale", None)
        if scale is not None:
            Ea = Ea * scale
        # Field discovery uses sets. Sum additional physical terms in
        # lexical order so hash randomization cannot change the rounding.
        for k in sorted(relevant_input):
            if k[0] == "E" and k[-1] == "a" and len(k) > 2:
                v = relevant_input[k]
                # Atom is the leading axis; a shared atomic term applies to every head.
                if Ea.ndim == 2 and v.ndim == 1:
                    v = v.unsqueeze(-1)
                elif Ea.ndim == 1 and v.ndim == 2:
                    Ea = Ea.unsqueeze(-1)
                if promote:
                    dtype = torch.promote_types(dtype, v.dtype)
                Ea = Ea + v
        size = batch_size_from_counts(relevant_input.get("N"))
        total = structure_sum(Ea, relevant_input["batch_seg"], size)
        shift = getattr(self, "molecular_shift", None)
        if shift is not None:
            total = total + shift
        if promote:
            # Round after the molecular shift, including all physical terms.
            return {"E": total.to(dtype), "Ea": Ea.to(dtype)}
        return {"E": total, "Ea": Ea}


class EdgeEnergyReduceLayer(BaseFFLayer):
    """Sum directed pair energies onto the center atom.

    ``idx_i_sr`` is the center. The result is divided by
    ``sqrt(avg_num_neighbors)``. ``pair_symmetry`` also divides by ``sqrt(2)``,
    the Allegro normalization for a graph that stores both ``ij`` and ``ji``:
    each endpoint contributes, and the factor keeps ``dE/dr`` from double-counting
    that pair of directions. Isolated atoms stay at zero so their reference
    energy can sit in ``AtomicAffine``.
    """

    accumulation_precision = "native"

    def __init__(
        self,
        avg_num_neighbors: float = 1.0,
        pair_symmetry: bool = True,
        accumulation_precision: str = "native",
    ) -> None:
        super().__init__(
            input_fields={"Eij", "idx_i_sr", "Za", "Ra"},
            output_fields={"Ea"},
        )
        if float(avg_num_neighbors) <= 0:
            raise ValueError(
                f"avg_num_neighbors must be positive, got {avg_num_neighbors}"
            )
        self.avg_num_neighbors = float(avg_num_neighbors)
        self.pair_symmetry = bool(pair_symmetry)
        self.accumulation_precision = validate_accumulation_precision(accumulation_precision)

    def get_output(self, Eij: Tensor, idx_i_sr: Tensor, Za: Tensor, Ra: Tensor | None = None) -> Dict[str, Tensor]:
        n_atoms = Za.shape[0]
        if Eij.shape[0] != idx_i_sr.shape[0]:
            raise ValueError(
                f"Eij has {Eij.shape[0]} edges but idx_i_sr has {idx_i_sr.shape[0]}"
            )
        dtype = Eij.dtype
        promote = self.accumulation_precision == "float64"
        if promote:
            Eij = Eij.double()
        out = Eij.new_zeros((n_atoms,) + tuple(Eij.shape[1:]))
        if idx_i_sr.numel():
            centers = idx_i_sr.long()
            if needs_device_check(centers):
                torch._assert_async(((centers >= 0) & (centers < n_atoms)).all(), "idx_i_sr is outside the atom axis")
            elif int(centers.max()) >= n_atoms or int(centers.min()) < 0:
                raise ValueError(
                    f"idx_i_sr must lie in 0..{n_atoms - 1}, "
                    f"got {int(centers.min())}..{int(centers.max())}"
                )
            out.index_add_(0, centers, Eij)
        elif Ra is not None:
            # A frozen atomic reference still needs a coordinate VJP. Reading
            # no positions gives zero force and keeps unused weights at grad=None.
            out = out + Ra[:0].sum().to(out.dtype)
        scale = 1.0 / math.sqrt(self.avg_num_neighbors)
        if self.pair_symmetry:
            scale /= math.sqrt(2.0)
        energy = out * scale
        return {"Ea": energy.to(dtype) if promote else energy}


class ShallowEnsembleReduceLayer(BaseFFLayer):
    def __init__(self, 
        reduce_mean: List[str]=[], 
        var: List[str]=[], 
        std: List[str]=[], 
        relative_energy: bool=False, 
        train_only: bool=False, 
        eval_only: bool=False,
        test_only: bool=False,
        test_exclude: bool=False
    ) -> None:
        super().__init__(
            input_fields=set(reduce_mean) | set(var) | set(std), 
            output_fields=set(reduce_mean) | set(
                [name + "_var" for name in var]
            ) | set(
                [name + "_std" for name in std]
            ),
            train_only=train_only,
            eval_only=eval_only,
            test_only=test_only,
            test_exclude=test_exclude
        )
        self.var = var
        self.std = std
        self.reduce_mean = reduce_mean
        self.relative_energy = relative_energy

    def get_output(self, mean_force_only: bool=False, **relevant_input: Dict[str, Tensor]) -> Dict[str, Tensor]:
        output = dict()
        for name in self.var:
            if mean_force_only and name == "Fa":
                continue
            if self.relative_energy and name.startswith("E"):
                output[name + "_var"] = (relevant_input[name] - relevant_input[name].mean(dim=0)).var(dim=-1, unbiased=True)
            else:
                output[name + "_var"] = relevant_input[name].var(dim=-1, unbiased=True)
        for name in self.std:
            if mean_force_only and name == "Fa":
                continue
            if self.relative_energy and name.startswith("E"):
                output[name + "_std"] = (relevant_input[name] - relevant_input[name].mean(dim=0)).std(dim=-1, unbiased=True)
            else:
                output[name + "_std"] = relevant_input[name].std(dim=-1, unbiased=True)
        for name in self.reduce_mean:
            output[name] = relevant_input[name].mean(dim=-1)
        return output
