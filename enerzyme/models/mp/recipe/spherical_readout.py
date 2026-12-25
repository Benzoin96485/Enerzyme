"""Local scalar readout contracts on a single full degree-major node field."""

import torch
from torch import nn

from ..equivariant.s2.lebedev import LEBEDEV_PRECISION_TO_NPOINTS
from ..equivariant.s2.sample_readout import _sample_tables, SphereSampleReadout
from ..nn.mlp import DenseLayer
from .ir import Port


def _matches(table, reference):
    if table is None or table.requires_grad or table.dtype not in (torch.float32, torch.float64):
        return False
    current = table.detach().cpu()
    return torch.equal(current, reference.to(current)) or torch.equal(current, reference.float().to(current))


def _samples(layer, scalar_maps):
    fields = layer.ordered_scalar_fields
    count, degree = layer.num_sphere_samples, layer.lmax
    head = layer.scalar_head
    if (layer.ordered_vector_fields or len(layer.vector_heads) or not fields
            or layer._output_fields != set(fields) or len(fields) != len(set(fields))
            or head is None or not scalar_maps(head)
            or "_sample" in vars(layer) or "_integrate" in vars(layer)
            or degree < 0 or count < 1 or layer.num_coefficients != (degree+1)**2
            or layer.sphharm_weights.shape != (count, layer.num_coefficients)
            or layer.sphere_points.shape != (count, 3)):
        return
    if type(head) is nn.Sequential:
        if ([type(m) for m in head] != [nn.Linear, nn.SiLU, nn.Linear, nn.SiLU, nn.Linear]
                or head[0].in_features != layer.sphere_channels or head[-1].out_features != len(fields)):
            return
    elif type(head) is DenseLayer:
        if (head.dim_feature_in != layer.sphere_channels or head.dim_feature_out != len(fields)
                or head.shallow_ensemble_size != 1):
            return
    else:
        return
    if layer.quadrature == "fibonacci" and layer.integration_weights is None:
        return "invariant" if degree == 0 else "finite"
    if layer.quadrature != "lebedev":
        return
    order = next((p for p, n in LEBEDEV_PRECISION_TO_NPOINTS.items() if n == count), None)
    if order is None:
        return
    tables = (layer.sphere_points, layer.integration_weights, layer.sphharm_weights)
    canonical = _sample_tables(layer.quadrature, count, degree)
    if not all(_matches(t, r) for t, r in zip(tables, canonical)):
        return
    # The ideal antipodal rule integrates a linear map of harmonics of
    # degree <= order. SiLU generally generates an infinite angular spectrum.
    affine = type(head) is DenseLayer and head.activation_fn is None
    return "invariant" if degree == 0 or (affine and degree <= order) else "antipodal"


def _feed_forward(layer):
    from ...equiformer_v2.interaction import (
        FeedForwardNetwork, GateActivation, S2Activation, SeparableS2Activation,
        SO3_Embedding, SO3_LinearV2,
    )
    from ..equivariant.s2.grid import SO3Grid

    ffn = layer.ffn
    if (type(ffn) is not FeedForwardNetwork or layer._SO3_Embedding is not SO3_Embedding
            or len(layer.lmax_list) != 1 or ffn.lmax_list != layer.lmax_list
            or ffn.max_lmax != layer.lmax_list[0] or ffn.sphere_channels != layer.sphere_channels
            or layer._output_fields != set(layer.ordered_output_fields)
            or len(layer._output_fields) != layer.dim_feature_out
            or ffn.output_channels != layer.dim_feature_out * layer.shallow_ensemble_size):
        return
    for module in ffn.modules():
        if type(module) not in (FeedForwardNetwork, nn.ModuleList, SO3Grid, nn.Linear, SO3_LinearV2,
                                nn.SiLU, nn.Sigmoid, nn.Sequential, GateActivation,
                                SeparableS2Activation, S2Activation):
            return
        if any(name in vars(module) for name in ("to_grid", "from_grid", "gate")):
            return
    for linear, inputs, outputs in ((ffn.so3_linear_1, ffn.sphere_channels, ffn.hidden_channels),
                                    (ffn.so3_linear_2, ffn.hidden_channels, ffn.output_channels)):
        if (type(linear) is not SO3_LinearV2 or linear.lmax != ffn.max_lmax
                or linear.weight.shape != (ffn.max_lmax+1, outputs, inputs)
                or linear.expand_index.shape != ((ffn.max_lmax+1)**2,)
                or (linear.bias is not None and linear.bias.shape != (outputs,))):
            return
    if ffn.use_grid_mlp:
        if type(ffn.grid_mlp) is not nn.Sequential:
            return
        if ffn.use_sep_s2_act:
            if (type(ffn.scalar_mlp) is nn.Sequential
                    and [type(m) for m in ffn.scalar_mlp] == [nn.Linear, nn.SiLU]):
                return "invariant"
            return
    elif ffn.use_gate_act:
        if (type(ffn.gating_linear) is nn.Linear and type(ffn.gate_act) is GateActivation
                and type(ffn.gate_act.scalar_act) is nn.SiLU):
            return "invariant"
        return
    elif ffn.use_sep_s2_act:
        if (type(ffn.gating_linear) is nn.Linear and type(ffn.s2_act) is SeparableS2Activation
                and type(ffn.s2_act.scalar_act) is nn.SiLU and type(ffn.s2_act.s2_act) is S2Activation):
            return "invariant"
        return
    elif type(ffn.s2_act) is not S2Activation:
        return
    return "finite"


def contract(layer, scalar_maps):
    if (layer._input_fields != {"atom_sphere_feature"} or layer.keep_feature
            or not layer._output_fields or not layer._output_fields <= {"Ea", "Qa"}):
        return
    if type(layer) is SphereSampleReadout:
        return _samples(layer, scalar_maps)
    return _feed_forward(layer)


def input_port(layer):
    degree = layer.lmax if type(layer) is SphereSampleReadout else layer.lmax_list[0]
    return Port("node", "sphere", layer.sphere_channels, (degree+1)**2)
