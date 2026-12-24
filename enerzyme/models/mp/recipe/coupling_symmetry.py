"""Validate the tensors used by angular and symmetric product rules."""

import torch
from e3nn import o3

from ...gemnet.layers import BasisDownProjection, BilinearAggregate, VarianceScale
from .irreps import _layout, _SymmetricProduct


PRODUCTS = {
    "variance_scale": VarianceScale, "basis_projection": BasisDownProjection,
    "angular_bilinear": BilinearAggregate, "irreps_symmetric": _SymmetricProduct,
}


def _canonical(table, inputs, output, degree, cache):
    from ..equivariant.e3nn.tools import U_matrix_real

    if not table.is_floating_point() or table.requires_grad or table.is_meta:
        return False
    actual = table.detach().cpu()
    # .double() also widens the rounded buffers of a model built in float32.
    # Match a full construction exactly, never accept a small arbitrary edit.
    for dtype in (torch.float32, torch.float64):
        key = inputs, output, degree, dtype
        if key not in cache:
            with torch.device("cpu"):
                cache[key] = U_matrix_real(inputs, o3.Irreps(str(output)), degree, dtype=dtype)[-1]
        if torch.equal(actual, cache[key].to(dtype=actual.dtype)):
            return True
    return False


def _symmetric(layer, reshape, program, op, cache):
    from ..equivariant.e3nn.symmetric_contraction import Contraction, SymmetricContraction
    from ..equivariant.e3nn.tools import reshape_irreps

    left = _layout(program.ports[op.inputs[0]])
    target = _layout(program.ports[op.outputs[0]])
    order = op.literal["correlation"]
    if not (type(reshape) is reshape_irreps and reshape.irreps == left
            and reshape.muls == [m for m, _ in left] and reshape.dims == [ir.dim for _, ir in left]
            and type(layer) is SymmetricContraction and layer.irreps_in == left
            and layer.irreps_out == target and len(layer.contractions) == len(target)):
        return False
    inputs = o3.Irreps([ir for _, ir in left])
    for (_, output), part in zip(target, layer.contractions):
        if not (type(part) is Contraction and part.coupling_irreps == inputs
                and part.correlation == order and "U_tensors" not in vars(part)
                and "_species_contraction" not in vars(part)
                and len(part.weights) == len(part.contractions_features)
                == len(part.contractions_weighting) == order - 1):
            return False
        attrs = program.ports[op.inputs[1]].width
        for degree, weight in enumerate((*reversed(part.weights), part.weights_max), 1):
            table = part.U_tensors(degree)
            if (not _canonical(table, inputs, output, degree, cache)
                    or weight.shape != (attrs, table.size(-1), left.count("0e"))):
                return False
    return True


def check_products(program, owner, cache, paths=None, *, head=None, taps=None):
    """Match the layout on every owner, including a reused named block."""
    for op in program.ops:
        if op.kind not in PRODUCTS:
            continue
        label = op.outputs[0]
        if taps and label in taps:
            layer = head.get_submodule(taps[label])
        else:
            layer = owner.get_submodule("op_" + label.lstrip("_") if paths is None else paths[label])
        if op.kind == "irreps_symmetric":
            if paths is None:
                if type(layer) is not _SymmetricProduct:
                    raise ValueError(f"{label} needs the standard symmetric product.")
                layer, reshape = layer.product, layer.reshape
            else:
                reshape = owner.get_submodule(paths["reshape"])
            if not _symmetric(layer, reshape, program, op, cache):
                raise ValueError(f"{label} needs the declared layout and canonical coupling tables.")
            continue
        if type(layer) is not PRODUCTS[op.kind]:
            raise ValueError(f"{label} needs the standard {op.kind} implementation.")
        if op.kind == "variance_scale":
            if layer.scale.ndim or layer.scale.requires_grad:
                raise ValueError(f"{label} needs a frozen scalar scale.")
        elif tuple(layer.weight.shape) != op.literal[:3]:
            raise ValueError(f"{label} has inconsistent channel or angular dimensions.")
