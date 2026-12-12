"""Plan the nonperiodic ASE neighbor list from the unified model's field dependencies."""
import math

import torch
from torch.nn.modules import module as nn_module

from ..models.alignn.stages import ALIGNNCore
from ..models.layers import (
    AtomicAffineLayer, AtomicCharge2DipoleLayer, ChargeConservationLayer,
    DrudeEnergyLayer, SoftenedDispersionEnergyLayer,
    DistanceLayer, ElectrostaticEnergyLayer, EnergyReduceLayer, ForceLayer,
    GatherAtomEmbedding, GrimmeD3EnergyLayer, GrimmeD4EnergyLayer, RangeSeparationLayer,
    HirshfeldReadout, ShallowEnsembleReduceLayer, SimpleReadout, TSQDODispersionEnergyLayer,
    WeightedCoulombEnergyLayer, ZBLRepulsionEnergyLayer,
)
from ..models.layers.molecular_blocks import molecular_block_rows
from ..models.layers._base_layer import BaseFFLayer, BaseFFModule
from ..models.mp.basis.envelope import smooth_transition
from ..models.mp.core import ComposableCore, DelegatingCore


_DISPERSION = (GrimmeD3EnergyLayer, GrimmeD4EnergyLayer)
MOLECULAR_TAIL_HEADS = (ElectrostaticEnergyLayer, WeightedCoulombEnergyLayer, *_DISPERSION)
# These fields change when the complete molecular pair list is pruned.
_FULL_FIELDS = {"idx_i", "idx_j", "offsets", "N_pair", "Dij_lr", "vij_lr"}


def _names(layer, fields):
    return {layer._name_mapping.get(key, key) for key in fields}


def molecular_pair_cutoff(model):
    """Return a sufficient pair radius for a single molecule, or None for full pairs."""
    if (type(model) not in (ComposableCore, DelegatingCore, ALIGNNCore) or model.training
            or model.requires.edge_set not in ("sr", "internal")):
        return None
    if (model._compiled_call_impl is not None
            or any(name in vars(model) for name in ("forward", "_forward", "_run_layers"))):
        return None
    if (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
            or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks):
        return None
    stages = (*model.pre_sequence, *model.post_sequence)
    for stage in (model, *stages):
        if (stage._forward_hooks or stage._forward_pre_hooks or stage._backward_hooks
                or stage._backward_pre_hooks or "forward" in vars(stage) or "get_output" in vars(stage)):
            return None
    if _names(model, model._input_fields) & _FULL_FIELDS:
        return None
    # An internal-graph core builds its topology from node fields independently.
    # Use the standard directed molecular geometry and retain the SR filter in
    # the model, so the additional Verlet edges can never enter message passing.
    geometry = [layer for layer in model.pre_sequence if type(layer) is DistanceLayer]
    ranges = [layer for layer in model.pre_sequence if type(layer) is RangeSeparationLayer]
    if len(geometry) != 1 or len(ranges) != 1:
        return None
    geometry, separation = geometry[0], ranges[0]
    if (geometry._name_mapping['Dij'] != 'Dij_lr'
            or any(geometry._name_mapping[k] != k for k in geometry._input_fields)
            or geometry._with_vector and geometry._name_mapping['vij'] != 'vij_lr'):
        return None
    if any(separation._name_mapping[k] != k for k in separation._output_fields):
        return None
    if any(separation._name_mapping[k] != v for k, v in (
            ('idx_i_lr', 'idx_i'), ('idx_j_lr', 'idx_j'),
            ('Dij_lr', 'Dij_lr'), ('vij_lr', 'vij_lr'))):
        return None
    # The memory-bounded tails differentiate coordinates and charges
    # once. Only enable it for ordinary energy/force heads. Response heads
    # and extensions can require Hessians or member-specific derivatives.
    if any(type(layer) in MOLECULAR_TAIL_HEADS for layer in stages):
        energy_heads = (AtomicAffineLayer, AtomicCharge2DipoleLayer, ChargeConservationLayer,
                        *MOLECULAR_TAIL_HEADS, EnergyReduceLayer, ForceLayer,
                        HirshfeldReadout, ShallowEnsembleReduceLayer, SimpleReadout,
                        TSQDODispersionEnergyLayer, ZBLRepulsionEnergyLayer)
        if any(type(layer) not in energy_heads or any(k != v for k, v in layer._name_mapping.items())
               for layer in model.post_sequence):
            return None
        if any(type(layer) in MOLECULAR_TAIL_HEADS for layer in model.pre_sequence):
            return None
    cutoff = separation.cutoff_sr
    for layer in stages:
        if layer is geometry or layer is separation:
            continue
        if (not isinstance(layer, BaseFFLayer) or not type(layer).__module__.startswith("enerzyme.models.")
                or type(layer).forward is not BaseFFLayer.forward
                or type(layer)._forward is not BaseFFModule._forward):
            return None
        # Custom dynamic field resolution can discover pair consumers after
        # the first call. These two reducers only discover atomic energies or embeddings.
        if (type(layer).get_relevant_input_fields is not BaseFFModule.get_relevant_input_fields
                and type(layer) not in (EnergyReduceLayer, GatherAtomEmbedding)):
            return None
        if _names(layer, layer._output_fields) & _FULL_FIELDS:
            return None
        if (type(layer) is TSQDODispersionEnergyLayer
                or type(layer) is ElectrostaticEnergyLayer and layer.flavor == "SO3LR"):
            # Both SO3LR pair potentials vanish at their own long-range cutoff.
            # Keep the farthest physical cutoff even when it exceeds the core radius.
            limit = layer.cutoff_lr
            method = "get_E_ele_a" if type(layer) is ElectrostaticEnergyLayer else "get_E_disp_a"
            if (limit is None or not math.isfinite(limit) or limit <= 0 or method in vars(layer)
                    or any(k != v for k, v in layer._name_mapping.items())):
                return None
            if type(layer) is TSQDODispersionEnergyLayer:
                width = layer.cutoff_lr_damping
                if (width is None or not math.isfinite(width) or width <= 0
                        or layer._switch is not smooth_transition):
                    return None
            elif "_get_E_ele_a_so3lr" in vars(layer):
                return None
            cutoff = max(cutoff, limit)
        elif type(layer) is WeightedCoulombEnergyLayer:
            if (layer.training or layer.pairs != "all_to_all" or "get_E_coul_a" in vars(layer)
                    or "_md_weighted_coulomb" not in layer._input_fields):
                return None
        elif type(layer) is ElectrostaticEnergyLayer:
            if (not {"Ra", "_md_dense_coulomb"}.issubset(layer._input_fields)
                    or layer.flavor not in ("SpookyNet", "PhysNet") or (layer.cutoff_lr or 0) > 0 or layer.training
                    or any(layer._name_mapping[k] != k for k in layer._input_fields)):
                return None
            cutoff = max(cutoff, layer.cutoff)
        elif type(layer) in _DISPERSION:
            # A model unpickled from an older release may not route these
            # optional inputs to its dispersion layer. Keep its explicit graph.
            if (layer.training or "get_E_disp_a" in vars(layer)
                    or not {"Ra", "_md_dense_dispersion"}.issubset(layer._input_fields)):
                return None
            limit = layer.cutoff_lr if type(layer) is GrimmeD3EnergyLayer else layer.cutoff
            if limit is not None and (not math.isfinite(limit) or limit <= 0):
                return None
        elif type(layer) in (DrudeEnergyLayer, SoftenedDispersionEnergyLayer):
            # For open systems these layers rebuild all pairs directly from Ra.
            if any(k != v for k, v in layer._name_mapping.items()):
                return None
        elif _names(layer, layer._input_fields) & _FULL_FIELDS:
            return None
    return cutoff if math.isfinite(cutoff) and cutoff > 0 else None


class MolecularNeighborList:
    """Receiver-major radius pairs on the coordinate device, optionally cached with a skin."""
    def __init__(self, cutoff, skin=0.0):
        if not math.isfinite(cutoff) or cutoff <= 0 or not math.isfinite(skin) or skin < 0:
            raise ValueError("cutoff must be positive and skin must be finite and nonnegative")
        self.cutoff = float(cutoff)
        self.skin = float(skin)
        self.reference = None
        self.pairs = None

    @torch.no_grad()
    def __call__(self, positions):
        previous = self.reference
        if (self.skin > 0 and previous is not None and previous.shape == positions.shape
                and previous.dtype == positions.dtype and previous.device == positions.device):
            if not positions.numel() or (positions - previous).square().sum(-1).amax() < (self.skin * 0.5) ** 2:
                return self.pairs

        size = len(positions)
        # A small outward margin covers squared-distance rounding at the
        # boundary. The model's own strict cutoff still selects the final pairs.
        radius = self.cutoff + self.skin
        margin = max(4e-15, 8 * torch.finfo(positions.dtype).eps * radius)
        block_rows = molecular_block_rows(positions)
        blocks = []
        for start in range(0, size, block_rows):
            end = min(start + block_rows, size)
            diff = positions[start:end, None] - positions[None, :]
            mask = diff.square_().sum(-1) <= (radius + margin) ** 2
            mask[:, start:end].diagonal().fill_(False)
            rows, cols = torch.nonzero(mask, as_tuple=True)
            blocks.append((rows + start if start else rows, cols))
        if len(blocks) == 1:
            pairs = blocks[0]
        elif blocks:
            pairs = tuple(torch.cat(indices) for indices in zip(*blocks))
        else:
            empty = positions.new_empty(0, dtype=torch.long)
            pairs = (empty, empty)
        if self.skin > 0:
            self.pairs = pairs
            self.reference = positions.detach().clone()
        return pairs
