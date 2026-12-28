import math
from contextvars import ContextVar
from typing import Optional, Dict, Literal
import torch
from torch import Tensor
from . import BaseFFLayer
from ..mp.basis.envelope import CUTOFF_KEY_TYPE, CUTOFF_REGISTER, Envelope


# Bind only the private snapshot during CUDA capture. Replacing an
# instance method would invalidate direct-range and precision checks.
_CAPTURE_ROWS = ContextVar("captured_short_range_rows", default=None)


def radial_distance(displacement: Tensor, reduction: str = "sum_squares") -> Tensor:
    """Smooth Cartesian length with the historical contact value sqrt(3) * 1e-15.

    A fixed offset on each coordinate selects a direction and can split
    opposite edges at a strict cutoff. Regularize the squared length instead.
    """
    work = displacement.float() if displacement.dtype in (torch.float16, torch.bfloat16) else displacement
    if reduction == "vector_norm":
        # A padded reduction can round differently from a length taken
        # over three Cartesian lanes. Recover that order via
        # d = r + 3e-30 / (d + r) for d² = r² + 3e-30. Both branches
        # compute the same function. Near contact use a single lifted
        # norm, masking *before* the singular unregularized operation.
        lifted = torch.nn.functional.pad(work, (0, 1), value=math.sqrt(3e-30))
        d = torch.linalg.vector_norm(lifted, dim=-1)
        near = d < 1e-6  # Beyond this the correction is below one FP64 ulp.
        r = torch.linalg.vector_norm(torch.where(near.unsqueeze(-1), 1., work), dim=-1)
        return torch.where(near, d, r + 3e-30 / (d + r)).to(displacement.dtype)
    if reduction != "sum_squares":
        raise ValueError("Unknown distance reduction")
    return (work.square().sum(dim=-1) + 3e-30).sqrt().to(displacement.dtype)


def _cpu_coordinate_rows(positions: Tensor, index: Tensor) -> Tensor:
    # Parallel advanced-index backward can accumulate repeated atoms in a
    # different order on each call. Keep the existing graph for CPU Inductor,
    # which can fuse the two index_select pullbacks incorrectly.
    if (torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.jit.is_scripting()
            or not isinstance(index, Tensor) or index.ndim != 1 or index.dtype not in (torch.int32, torch.int64)):
        return positions[index]
    # Wrap once so indices below -N still fail the bounds check.
    rows = torch.where(index < 0, index + positions.size(0), index)
    return positions.index_select(0, rows)


class DistanceLayer(BaseFFLayer):
    '''
    Compute the distance between atoms
    '''
    # The class default also covers previously serialized distance layers.
    distance_reduction = "sum_squares"

    def __init__(self, distance_reduction: Literal["sum_squares", "vector_norm"] = "sum_squares") -> None:
        super().__init__(input_fields={"Ra", "idx_i", "idx_j", "offsets"}, output_fields={"Dij", "vij"})
        self._with_vector = False
        self._set_reduction(distance_reduction)

    def _set_reduction(self, reduction: str) -> None:
        """Construction only, before compilation or calibration."""
        if reduction not in ("sum_squares", "vector_norm"):
            raise ValueError("distance_reduction must be 'sum_squares' or 'vector_norm'")
        if reduction == "sum_squares":
            # Keep the option digest of existing default configurations.
            vars(self).pop("distance_reduction", None)
        else:
            self.distance_reduction = reduction

    def with_vector_on(self, vij_name: str="vij") -> None:
        self._with_vector = True
        self.reset_field_name(vij=vij_name)

    def get_output(self, Ra: Tensor, idx_i: Tensor, idx_j: Tensor, offsets: Optional[Tensor]=None) -> Dict[str, Tensor]:
        '''
        Compute the distance with atom pair indices

        .. rubric:: Parameters

        Ra: Float tensor of atom positions, shape [N * batch_size]

        idx_i: Long tensor of the first pair indices, shape [N_pair * batch_size]

        idx_j: Long tensor of the second pair indices, shape [N_pair * batch_size]

        offsets: Float tensor of distance offsets, shape [N_pair * batch_size]

        .. rubric:: Returns

        Dij: Float tensor of distances, shape [N_pair * batch_size]
        '''
        if Ra.device.type == "cpu":
            Ri = _cpu_coordinate_rows(Ra, idx_i)
            Rj = _cpu_coordinate_rows(Ra, idx_j)
        else:
            Ri = Ra.gather(0, idx_i.view(-1, 1).expand(-1, 3))
            Rj = Ra.gather(0, idx_j.view(-1, 1).expand(-1, 3))
        # Match the neighbor builder. Reversing a pair now negates both
        # addends exactly, even for unwrapped coordinates far from zero.
        # Shifting a single endpoint first can admit just one direction
        # at a strict cutoff. Keep any wider input precision.
        if offsets is not None and offsets.dtype != Ri.dtype:
            dtype = torch.promote_types(Ri.dtype, offsets.dtype)
            Ri, Rj = Ri.to(dtype), Rj.to(dtype)
        vij = Rj - Ri
        if offsets is not None:
            vij = vij + offsets
        # Promote both operands before a CUDA autocast subtraction.
        if vij.dtype in (torch.float16, torch.bfloat16) and vij.is_cuda and torch.is_autocast_enabled():
            work = Rj.float() - Ri.float()
            distance = radial_distance(work if offsets is None else work + offsets.float(), self.distance_reduction)
        else:
            distance = radial_distance(vij, self.distance_reduction)
        return {"Dij": distance, "vij": vij} if self._with_vector else {"Dij": distance}


class RangeSeparationLayer(BaseFFLayer):
    def __init__(
        self,
        cutoff_sr,
        cutoff_fn: Optional[CUTOFF_KEY_TYPE]=None,
        cuton: float=0.0,
        include_self: bool=False,
    ) -> None:
        super().__init__(input_fields={"Dij_lr", "idx_i_lr", "idx_j_lr", "vij_lr"})
        self.include_self = False
        if include_self:
            self.enable_self_pairs()
        self.cutoff_sr = cutoff_sr
        self.cuton = float(cuton)
        if self.cuton < 0:
            raise ValueError(f"cuton must be >= 0, got {self.cuton}")
        if cutoff_fn is not None:
            self.cutoff_fn = CUTOFF_REGISTER[cutoff_fn]
        else:
            self.cutoff_fn = None

    def enable_self_pairs(self):
        """Include isolated atoms before the window and basis see the graph."""
        self.include_self = True
        self._joint_cpu_force_inference = True
        self._input_fields.add("Ra")
        self._output_fields.add("idx_added_self_sr")
        self._relevant_fields.update(("Ra", "idx_added_self_sr"))
        self._name_mapping.update(Ra="Ra", idx_added_self_sr="idx_added_self_sr")

    def _edge_indices(self, Dij_lr, idx_i_lr, idx_j_lr, vij_lr, Ra):
        if not torch.compiler.is_compiling():
            capture = _CAPTURE_ROWS.get()
            if capture is not None and capture[0] is self:
                return capture[1](Dij_lr)
        # Search once for all fields. Self membership is also discrete and
        # can be prepared before differentiating continuous coordinates.
        edges = (Dij_lr < self.cutoff_sr).nonzero(as_tuple=True)[0]
        if not self.include_self:
            return edges
        from ..mp.ops.self_pairs import self_pair_mask

        if Ra is None:
            raise ValueError("RangeSeparation with include_self requires Ra")
        # A periodic self-image is still a neighbor when only lengths
        # are available. A single zero component then means zero length.
        displacement = vij_lr if vij_lr is not None else Dij_lr.reshape(-1, 1)
        present = self_pair_mask(len(Ra), idx_i_lr[edges], idx_j_lr[edges], displacement[edges])
        return edges, (~present).nonzero(as_tuple=True)[0]

    def get_output(self, Dij_lr: Tensor, idx_i_lr: Tensor, idx_j_lr: Tensor, vij_lr: Optional[Tensor]=None,
                   Ra: Optional[Tensor]=None) -> Dict[
        Literal["Dij_sr", "idx_i_sr", "idx_j_sr", "vij_sr", "cutoff_values_sr"], Tensor
    ]:
        edges = self._edge_indices(Dij_lr, idx_i_lr, idx_j_lr, vij_lr, Ra)
        return self._select_edges(edges, Dij_lr, idx_i_lr, idx_j_lr, vij_lr)

    def _select_edges(self, edges, Dij_lr, idx_i_lr, idx_j_lr, vij_lr, Ra=None):
        if self.include_self:
            edges, added = edges
        relevant_output = {
            "Dij_sr": Dij_lr.index_select(0, edges),
            "idx_i_sr": idx_i_lr.index_select(0, edges),
            "idx_j_sr": idx_j_lr.index_select(0, edges),
        }
        if vij_lr is not None:
            relevant_output["vij_sr"] = vij_lr.index_select(0, edges)
        if self.include_self:
            for key, value in relevant_output.items():
                tail = added.to(value.dtype) if key.startswith("idx_") else value.new_zeros((added.numel(), *value.shape[1:]))
                relevant_output[key] = torch.cat((value, tail), dim=0)
            relevant_output["idx_added_self_sr"] = added
        if self.cutoff_fn is not None:
            relevant_output["cutoff_values_sr"] = self.cutoff_fn(
                relevant_output["Dij_sr"], self.cutoff_sr, self.cuton
            )
        return relevant_output


class RadiusGraphLayer(BaseFFLayer):
    def __init__(self, cutoff: float, max_num_neighbors: int) -> None:
        super().__init__(input_fields={"Ra", "batch_seg"}, output_fields={"idx_i_sr", "idx_j_sr"})
        self.cutoff = cutoff
        self.max_num_neighbors = max_num_neighbors

    def get_output(self, Ra: Tensor, batch_seg: Tensor) -> Dict[str, Tensor]:
        from torch_geometric.nn import radius_graph
        edge_index = radius_graph(Ra, r=self.cutoff, batch=batch_seg, max_num_neighbors=self.max_num_neighbors)
        return {"idx_i_sr": edge_index[0], "idx_j_sr": edge_index[1]}


class EdgeEnvelopeLayer(BaseFFLayer):
    """Publish the cutoff independently of the radial basis and angular features."""

    def __init__(self, cutoff_sr: float, kind: str = "cosine", exponent: int = 5, cuton: float = 0.0):
        if not 0 <= float(cuton) < float(cutoff_sr) < math.inf:
            raise ValueError("EdgeEnvelope requires 0 <= cuton < cutoff_sr")
        super().__init__(input_fields={"Dij_sr"}, output_fields={"edge_envelope_weight"})
        self.cutoff_sr = float(cutoff_sr)
        self.window = Envelope(kind, cutoff_sr, cuton, exponent)

    def get_edge_envelope_weight(self, Dij_sr):
        return self.window(Dij_sr.reshape(-1))
