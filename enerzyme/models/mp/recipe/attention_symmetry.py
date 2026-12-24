"""Live owner checks for rescaled irreps products and signed-order attention."""

import math

import torch
from e3nn import o3
from e3nn.math import normalize2mom

from ..equivariant.e3nn.activation import Activation
from ..equivariant.e3nn.norm import EquivariantLayerNormV2
from ..equivariant.e3nn.tensor_product import (
    FullyConnectedTensorProductRescale, LinearRS, TensorProductRescale, depthwise_paths,
)
from ..equivariant.so2.gate import SO2Gate
from ..equivariant.so2.ops import uvSO2Linear, uvSO2MLinear
from ..equivariant.so2.product import ComplexProductBasis
from ..equivariant.so2.utils import so2_expand_index
from ..nn.activation import SmoothLeakyReLU, get_scaled_activation
from ..nonlocal_.attention import EuclideanAttentionAggregate, EuclideanFastAttention
from .irreps import _layout
from .rotary import _BoundedScale, _OrderModulation
from .sparse_symmetry import _linear


_PRODUCTS = {"irreps_depthwise", "irreps_depthwise_shared", "irreps_fc_rs", "irreps_linear_rs"}
_BOUND = _PRODUCTS | {"euclidean_attention", "irreps_layer_norm", "normalized_smooth_leaky_relu", "so2_uv", "so2_modulate",
                      "so2_gate", "so2_product", "bounded_scale", "scaled_activation"}


def _product(layer, op, program, named):
    left = _layout(program.ports[op.inputs[0]])
    right = o3.Irreps("1x0e") if op.kind == "irreps_linear_rs" else _layout(program.ports[op.inputs[1]])
    out = _layout(program.ports[op.name])
    shared = op.kind != "irreps_depthwise"
    if op.kind.startswith("irreps_depthwise"):
        target, paths = depthwise_paths(left, right, o3.Irreps(op.literal))
        if type(layer) is not TensorProductRescale or target != out:
            return False
        bias = False
    else:
        if op.kind == "irreps_linear_rs":
            cls = LinearRS
        elif named and op.name == "fctp_1":
            # bind_equiformer calls the affine part before the explicit gate.
            from ...equiformer.interaction import FullyConnectedTensorProductRescaleSwishGate
            cls = FullyConnectedTensorProductRescaleSwishGate
        else:
            cls = FullyConnectedTensorProductRescale
        if type(layer) is not cls:
            return False
        if op.literal.get("merge", True):
            left, right = left.simplify(), right.simplify()
        bias = op.literal.get("bias", True)
        paths = [(i, j, k, "uvw", True) for i, (_, a) in enumerate(left)
                 for j, (_, b) in enumerate(right) for k, (_, c) in enumerate(out) if c in a * b]
    scalar = [s for s, (_, ir) in zip(out.simplify().slices(), out.simplify())
              if bias and ir == o3.Irrep("0e")]
    tp = layer.tp
    return (type(tp) is o3.TensorProduct and tp.internal_weights == tp.shared_weights == shared
            and (tp.irreps_in1, tp.irreps_in2, tp.irreps_out) == (left, right, out)
            and [tuple(p[:5]) for p in tp.instructions] == paths
            and layer.bias_slices == scalar and len(layer.bias_slice_idx) == len(scalar) and layer.use_bias == bias
            and "forward_tp_rescale_bias" not in vars(layer)
            and [tuple(b.shape) for b in layer.bias] == [(s.stop - s.start,) for s in scalar])


def _uv(layer, opt, mmax, lmax):
    a, b, weight = opt["incoming"], opt["outgoing"], opt["weight_type"]
    rows = [lmax + 1 - (0 if opt["uniform_in"] else m) for m in range(mmax + 1)]
    cols = [lmax + 1 - (0 if opt["uniform_out"] else m) for m in range(mmax + 1)]
    cols[0] += opt["extra"]
    if not (type(layer) is uvSO2Linear and (layer.num_channel_in, layer.num_channel_out) == (a, b)
            and (layer.num_components_in, layer.num_components_out) == (rows, cols)
            and layer.weight_type == weight and len(layer.ms_clinear) == mmax
            and _linear(layer.m0_rlinear, rows[0] * a, cols[0] * b)):
        return False
    for m, sub in enumerate(layer.ms_clinear, 1):
        if not (type(sub) is uvSO2MLinear and sub.m == m and sub.weight_type == weight
                and not {"_w1_forward", "_w1_w1_forward", "_w1_w2_forward"}.intersection(vars(sub))
                and (sub.num_components_in, sub.num_components_out) == (rows[m], cols[m])
                and (sub.num_channel_in, sub.num_channel_out, sub._Cout) == (a, b, cols[m] * b)
                and _linear(sub.fc, rows[m] * a, cols[m] * b * (2 if weight == "w1_w2" else 1), bias=False)):
            return False
    return True


def _activation(layer, kind):
    expected = get_scaled_activation(kind)
    return type(layer) is type(expected) and layer.scale_factor == expected.scale_factor


def _valid(layer, op, program, named):
    kind, opt = op.kind, op.literal
    if kind == "euclidean_attention":
        width = program.ports[op.inputs[0]].width
        if not (type(layer) is (EuclideanFastAttention if named else EuclideanAttentionAggregate)
                and layer.num_features_qk == width and layer.frequencies.shape == (width//2,)
                and layer.integration == opt.get("integration", "lebedev")
                and "_aggregate" not in vars(layer) and bool(torch.isfinite(layer.frequencies).all())):
            return False
        # Loading a checkpoint can silently replace a zero frequency buffer.
        # Only the continuous kernel remains radial for every such replacement.
        return (layer.integration == "isotropic" or opt.get("max_frequency") != 0
                or not bool(layer.frequencies.count_nonzero()))
    if kind in _PRODUCTS:
        return _product(layer, op, program, named)
    if kind == "irreps_layer_norm":
        layout = _layout(program.ports[op.inputs[0]])
        blocks = tuple((mul, ir.dim, ir == o3.Irrep("0e")) for mul, ir in layout)
        return (type(layer) is EquivariantLayerNormV2 and layer.blocks == blocks and layer.eps == 1e-5
                and layer.normalization == "component" and layer.affine
                and layer.affine_weight.shape == (layout.num_irreps,)
                and layer.affine_bias.shape == (layout.count(o3.Irrep("0e")),))
    if kind == "normalized_smooth_leaky_relu":
        if named:
            if type(layer) is not Activation or len(layer.acts) != 1:
                return False
            layer = layer.acts[0]
        return (type(layer) is normalize2mom and type(layer.f) is SmoothLeakyReLU
                and layer.f.alpha == 0.2 and math.isfinite(layer.cst))
    if kind == "scaled_activation":
        return _activation(layer, opt)
    if kind == "bounded_scale":
        if not named:
            if not (type(layer) is _BoundedScale and layer.lower == opt["lower"]
                    and layer.span == opt["upper"] - opt["lower"]):
                return False
            layer = layer.logit
        return type(layer) is torch.nn.Parameter and layer.shape == (opt["width"],)
    order, degree = program.sphere.mmax, program.sphere.lmax
    if kind == "so2_modulate":
        rows, expected = so2_expand_index(order, degree)
        if not named or type(layer) is _OrderModulation:
            if type(layer) is not _OrderModulation or (layer.rows, layer.width) != (rows, opt):
                return False
            layer = layer.index
        return torch.equal(layer.cpu(), expected)
    if (layer.mmax, layer.lmax) != (order, degree):
        return False
    if kind == "so2_uv":
        return _uv(layer, opt, order, degree)
    if kind == "so2_gate":
        expected = SO2Gate(order, degree, opt["width"], None, None, opt["uniform"], opt["gate_m0"])
        return (type(layer) is SO2Gate and layer.num_channel == opt["width"] and layer.gate_m0 == opt["gate_m0"]
                and layer.num_m0_components == degree + 1 and layer.num_components == expected.num_components
                and torch.equal(layer.expand_index.cpu(), expected.expand_index)
                and all(_activation(getattr(layer, k + "_act"), opt[k]) for k in ("scalar", "tensor")))
    if kind == "so2_product":
        expected = ComplexProductBasis(order, degree, opt["width"], opt["order"]).tp
        tp = layer.tp
        # A model initialized in FP32 may subsequently be evaluated in
        # FP64. Do not rebuild its table at the ambient default dtype.
        scales = torch.tensor([1.0 / math.sqrt(len(paths))
                               for m, paths in enumerate(expected.instructions)
                               for _ in range((degree+1) * (2 if m else 1))], dtype=torch.float64, device="cpu")
        return (type(layer) is ComplexProductBasis and type(tp) is type(expected)
                and not {"cmul", "rmul", "to_list"}.intersection(vars(tp))
                and (tp.mmax, tp.lmax, tp.num_channels) == (order, degree, opt["width"]) and not tp.internal_weights
                and tp.instructions == expected.instructions and tp.weight_numel == expected.weight_numel
                and any(torch.equal(tp.output_scales.cpu(), table.to(tp.output_scales.dtype))
                        for table in (scales, scales.float())))
    return False


def check(program, pipeline, name, index):
    for op in program.ops:
        if op.kind in _BOUND:
            if op.kind == "so2_modulate" and pipeline.polar_provider is not None:
                if not _valid(pipeline.polar_provider.radial, op, program, True):
                    raise ValueError(f"Unverified polar radial orders at {op.name}.")
                continue
            if (op.kind == "so2_modulate" and pipeline.named
                    and pipeline.named["backend"] == "native"
                    and pipeline.binding["bindings"][name].get(op.name) == "modulation"):
                # The native SO2_Convolution splits radial channels inside
                # _forward_orders. Only the adapter owns a gather table.
                continue
            try:
                layer = pipeline.bound_operand(name, index, op, parameter=op.kind == "bounded_scale")
            except AttributeError:
                if op.kind != "so2_modulate" or pipeline.named is None:
                    raise
                layer = pipeline.bound_operand(name, index, op, buffer=True)
            if not _valid(layer, op, program, pipeline.named is not None):
                raise ValueError(f"Unverified {op.kind} layout or binding at {op.name}.")
