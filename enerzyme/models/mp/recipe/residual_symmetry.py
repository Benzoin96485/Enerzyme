"""Live scalar, nonlocal, multi-tap and charge-dependent dispersion contracts."""

import math

import torch
from torch import nn

from ... import layers as L
from ...special import get_berstein_coefficient
from ..head import ReadoutHead
from ..nn.activation import ACTIVATION_REGISTER
from ..nn.mlp import DenseLayer, ResidualLayer, ResidualMLP, ResidualStack
from ..nonlocal_ import Performer
from .polynomial import LearnedSum


def _check(ok, name):
    if not ok:
        raise ValueError(f"Unverified {name}.")


def _finite(tensor, shape):
    return (isinstance(tensor, torch.Tensor) and tensor.shape == shape and not tensor.is_meta
            and tensor.is_floating_point() and tensor.layout == torch.strided
            and bool(torch.isfinite(tensor.detach()).all()))


def layer_contract(layer):
    if type(layer) is L.GrimmeD4EnergyLayer:
        helpers = {"_coordination", "_coordination_weights", "_charge_weights", "_explicit_c6",
                   "_damping", "_reference_table", "_reference_key", "_refresh_refc6", "_compute_refc6"}
        return (not helpers.intersection(vars(layer))
                and all(type(x) in (float, int) and 0 < x < math.inf for x in (layer.Hartree_in_E, layer.Bohr_in_R))
                and ((layer.cutoff is None and layer.cuton is None)
                     or (type(layer.cutoff) in (float, int) and type(layer.cuton) in (float, int)
                         and 0 < layer.cutoff < math.inf and -math.inf < layer.cuton < layer.cutoff))
                and layer.refc6.shape == (layer.Zmax, layer.Zmax, layer.max_nref, layer.max_nref)
                and layer.refq.shape == (layer.Zmax, layer.max_nref))
    if {"_cutoff_column", "inner_fn"}.intersection(vars(layer)):
        return False
    if type(layer) is not L.BernsteinRBFLayer and not _finite(layer.alpha, ()):
        return False
    if type(layer) is L.ExponentialGaussianRBFLayer:
        return (_finite(layer.centers, (layer.num_rbf,)) and layer.widths.shape in ((), (1,), (layer.num_rbf,))
                and _finite(layer.widths, layer.widths.shape))
    # An exponential bank can omit its last channel at infinity.
    count = layer.num_rbf
    size = count - int(getattr(layer, "no_basis_at_infinity", False))
    if size <= 0 or layer.v.shape != (size,) or layer.n.shape != (size,) or not _finite(layer.logc, (size,)):
        return False
    v, n, logc = get_berstein_coefficient(count)
    # Ordinary banks store exponents in the model dtype, exponential banks
    # in int64. A widened checkpoint can retain rounded log coefficients.
    coefficients = torch.from_numpy(logc[:size])
    return (all((t.is_floating_point() or t.dtype == torch.long) and not t.requires_grad and not t.is_meta
                and torch.equal(t.cpu(), torch.from_numpy(ref[:size])) for t, ref in ((layer.v, v), (layer.n, n)))
            and not layer.logc.requires_grad
            and any(torch.equal(layer.logc.cpu(), coefficients.to(dtype).to(layer.logc.dtype))
                    for dtype in (layer.logc.dtype, torch.float32, torch.float16, torch.bfloat16)))


def _dense(module, width, output, activation, bias=True, ensemble=1):
    return (type(module) is DenseLayer and type(module.activation_fn) is activation
            and module.shallow_ensemble_size == ensemble
            and module.weight.shape == (output * ensemble, width)
            and (module.bias is not None) == bias and (not bias or module.bias.numel() == output * ensemble))


def _residual(module, opt, width, name, *, output=None, ensemble=1):
    activation = ACTIVATION_REGISTER[opt["activation"]] if opt["activation"] else type(None)
    if output is not None:
        _check(type(module) is ResidualMLP and module.num_residual == opt["depth"]
               and type(module.activation_fn) is activation
               and _dense(module.output, width, output, type(None), opt.get("bias", True), ensemble), name + " MLP")
        module = module.stack
    _check(type(module) is ResidualStack and type(module.stack) is nn.Sequential
           and len(module.stack) == module.num_residual == opt["depth"], name + " stack")
    for stage in module.stack:
        _check(type(stage) is ResidualLayer and stage.use_residual is True and type(stage.residual) is nn.Sequential
               and type(stage.activation_fn) is activation, name + " skip")
        layers = list(stage.residual)
        if opt["activation"]:
            _check(layers and layers.pop(0) is stage.activation_fn, name + " preactivation")
        _check(len(layers) == 3 and type(layers[0]) is nn.Dropout and layers[0].p == opt.get("dropout", 0)
               and _dense(layers[1], width, width, activation)
               and _dense(layers[2], width, width, type(None)), name + " transform")


def check_head(pipeline):
    spec, head = pipeline.spec, pipeline.core.head
    opt = spec.get("readout")
    if not opt or opt["mode"] not in ("per_block", "sum_taps"):
        return
    source = spec.get("output_state", "x")
    _check(type(head) is ReadoutHead and head.mode == opt["mode"] and head.needs_taps
           and head.source == ("scalar" if source == "x" else source)
           and head.fields == tuple(opt["fields"]) and head.ensemble_size == opt.get("ensemble_size", 1)
           and head.block_keep_prob == opt.get("block_keep_prob", 1)
           and not {"_split", "_shape"}.intersection(vars(head)), "tap readout")
    if head.mode == "per_block":
        _check(type(head.readouts) is nn.ModuleList and len(head.readouts) == len(spec["schedule"]), "tap count")
        heads = head.readouts
    else:
        heads = [head.readout]
    for projection in heads:
        size, ensemble = len(head.fields), head.ensemble_size
        if opt["type"] == "residual_mlp":
            _residual(projection, opt, projection.dim_feature_in, "readout", output=size, ensemble=ensemble)
        elif type(projection) is nn.Linear:
            _check(projection.out_features == size and ensemble == 1
                   and (projection.bias is not None) == opt.get("bias", True), "tap linear")
        else:
            _check(_dense(projection, projection.dim_feature_in, size, type(None),
                          opt.get("bias", True), ensemble), "tap dense")


def check(program, pipeline, name, index):
    for op in program.ops:
        kind, opt = op.kind, op.literal
        if kind not in ("residual_stack", "residual_mlp", "performer", "learned_sum"):
            continue
        layer = pipeline.bound_operand(name, index, op, parameter=kind == "learned_sum")
        width = program.ports[op.inputs[0]].width
        if kind == "learned_sum":
            if pipeline.named is None:
                _check(type(layer) is LearnedSum, op.name)
                layer = layer.weight
            _check(type(layer) is nn.Parameter and opt == len(op.inputs) and _finite(layer, (opt,)), op.name + " weights")
        elif kind == "performer":
            _check(type(layer) is Performer and layer.num_random_features == opt
                   and not {"_phi", "_approximate_attention"}.intersection(vars(layer))
                   and not layer.omega.requires_grad and _finite(layer.omega, (width, opt)), op.name + " Performer")
        else:
            _residual(layer, opt, width, op.name, output=width if kind == "residual_mlp" else None)
