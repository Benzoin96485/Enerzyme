"""Sparse four-index form of row-local irreducible channel products."""

from dataclasses import dataclass
from functools import lru_cache
import math

import torch
from e3nn import o3

from ._packed_cg import _channels
from .e3nn.channel_product import ChannelTensorProduct
from .e3nn.dispatch import _GeneratedKernel
from ..backend_precision import full_precision_matmul
from ..fusion_cost import backend_workspace
from ..nn.guards import can_inline
from ..nn.md_kernels import staged_tables
from ..ops.triton_support import LAUNCH_ERRORS, toolchain_unavailable


@lru_cache(maxsize=64)
def _structure(axes, instructions, specialized):
    """Bound the work of constructing and compiling a static program."""
    if not 0 < len(instructions) <= 384 or not all(axes):
        return
    u = axes[0][0].mul
    if (u <= 0 or u > 256 or u & (u - 1)
            or any(m != u or ir.dim > 15 for axis in axes for m, ir in axis)
            or any(t.connection_mode != "uuu" or not t.has_weight or t.path_shape != (u,)
                   or not math.isfinite(t.path_weight) for t in instructions)):
        return
    widths = tuple(tuple(ir.dim for _, ir in axis) for axis in axes)
    if max(map(sum, widths)) > 256:
        return
    paths = [(t.i_in1, t.i_in2, t.i_out) for t in instructions]
    if any(not 0 <= i < len(w) for path in paths for w, i in zip(widths, path, strict=True)):
        return
    shapes = [tuple(w[i] for w, i in zip(widths, path, strict=True)) for path in paths]
    dense = sum(math.prod(shape) for shape in shapes)
    if dense > 32768:
        return
    names, scales = _channels(widths, instructions, specialized, torch.float32)
    if any(t.path_weight and not scale for t, scale in zip(instructions, scales.tolist(), strict=True)):
        return
    return u, paths, shapes, names, scales


@dataclass(eq=False, frozen=True)
class _Columns:
    """Identity key for immutable terms shared by equal coupling tables."""

    values: tuple

    def __iter__(self):
        return iter(self.values)


# Intern by value once. The four contractions and their generated kernels
# then look up the same handles without rehashing every scalar each step.
_columns = lru_cache(maxsize=64)(_Columns)


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _prepare(axes, instructions, specialized, stamp):
    """Each term names one (first column, channel stride) pair in X, Y, W, Z."""
    u, paths, _, names, scales = _structure(axes, instructions, specialized)
    live = {key: value.detach().cpu() for key, value, *_ in stamp}
    spans = [axis.slices() for axis in axes]
    terms = []
    for p, (path, name, scale) in enumerate(zip(paths, names, scales, strict=True)):
        table = live[name] if isinstance(name, str) else name
        values = table * scale
        # A folded constant must not erase an active term or depend on
        # device-specific treatment of subnormal coefficients.
        if (not torch.isfinite(values).all()
                or (scale != 0 and ((table != 0) & (values.abs() < torch.finfo(values.dtype).tiny)).any())):
            return
        offsets = tuple(s[k].start for s, k in zip(spans, path, strict=True))
        for i, j, k in values.nonzero().tolist():
            terms.append(((offsets[0] + i, table.size(0)), (offsets[1] + j, table.size(1)),
                          (p * u, 1), (offsets[2] + k, table.size(2)), float(values[i, j, k])))
            if len(terms) > 1024:
                return
    return _columns(tuple(terms)) if terms else None


def _plan(tp, x, budget, shared_grad):
    axes = tp.irreps_in1, tp.irreps_in2, tp.irreps_out
    key = axes, tuple(tp.instructions), tp._specialized_code
    spec = _structure(*key)
    if spec is None:
        return
    channels, paths, shapes, names, _ = spec
    # The weight operand uses tp.weight_numel but the four programs index
    # one U-vector per instruction. Never trust mutable module metadata
    # to keep those two bounds in sync.
    if tp.weight_numel != channels * len(paths):
        return
    if budget is not None:
        # All forward inputs and the output are contiguous along columns.
        # A strided cotangent can require a copy. Each weight row has its
        # own adjoint before autograd reduces a shared weight expansion.
        cols = sum(axis.dim for axis in axes) + tp.weight_numel
        workspace = x.element_size() * (cols + int(shared_grad) * tp.weight_numel) * len(x)
        backend_workspace("recipe_contractions", workspace)
        if workspace > budget:
            return
    kernel = tp._compiled_main_left_right
    stamp = {}
    for name, shape in zip(names, shapes, strict=True):
        if not isinstance(name, str) or name in stamp:
            continue
        buf = getattr(kernel, name, None)
        if (type(buf) is not torch.Tensor or buf.requires_grad or buf.is_inference()
                or buf.layout != torch.strided or buf.shape != shape
                or buf.dtype != x.dtype or buf.device != x.device
                or buf.untyped_storage().nbytes() > 65536):
            return
        stamp[name] = (name, buf, buf._version, buf.data_ptr(), buf.stride(), buf.is_neg())
    key += (tuple(stamp.values()),)
    tables = staged_tables()
    capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
    if tables is None:
        if not capturing:
            return _prepare(*key)
        return
    label = ("polynomial", key)
    if label not in tables:
        if capturing:
            return
        tables[label] = _prepare(*key)
    return tables[label]


def _operands(layer, x, y, weight, index=None):
    """Bind either a shared path vector or independent differentiable edge weights."""
    per_path = False
    if type(layer) is ChannelTensorProduct:
        tp = layer.tp
        per_path = not layer.path_channel_coupling
        if (type(tp) is not o3.TensorProduct or weight is not None or not tp.shared_weights
                or tp.internal_weights == per_path or "_shared_channel_weight" in vars(layer)
                or layer.num_paths != len(tp.instructions) or layer.mul * layer.num_paths != tp.weight_numel
                or (layer.irreps_in1, layer.irreps_in2, layer.irreps_out)
                != (tp.irreps_in1, tp.irreps_in2, tp.irreps_out)):
            return
        weight = layer.path_weight if per_path else tp.weight
    else:
        tp = layer
        if (type(tp) is not o3.TensorProduct or tp.shared_weights != (weight is None)
                or tp.internal_weights != tp.shared_weights):
            return
        if weight is None:
            weight = tp.weight
    if (not isinstance(tp._compiled_main_left_right, (torch.fx.GraphModule, torch.jit.ScriptModule, _GeneratedKernel))
            or not all(can_inline(m) for m in layer.modules()) or x.dtype != torch.float32
            or x.ndim != 2 or not 0 < len(x) < 2**31 or x.shape[1] != tp.irreps_in1.dim
            or y.ndim != 2 or not 0 < len(y) < 2**31 or y.shape[1] != tp.irreps_in2.dim
            or (index is None and len(x) != len(y))
            or (index is not None and (index.layout != torch.strided or index.device != x.device
                or index.dtype not in (torch.int32, torch.int64) or index.shape != (len(x),)
                or not index.is_contiguous() or index.is_neg()))
            or weight.ndim not in (1, 2)
            or any(t.dtype != x.dtype or t.layout != torch.strided or t.device != x.device or t.is_neg()
                   or t.stride(-1) != 1 for t in (x, y, weight))):
        return
    if per_path:
        if weight.shape != (layer.num_paths,):
            return
        weight = weight.repeat_interleave(layer.mul)
    if weight.shape != ((tp.weight_numel,) if tp.shared_weights else (len(x), tp.weight_numel)):
        return
    return tp, weight


def polynomial(layer, x, y, weights, budget, index, python_index):
    """Optional schedule for row-local products with coefficients beyond scalar and vector identities."""
    if not x.is_cuda or not full_precision_matmul():
        return
    inputs = _operands(layer, x, y, weights, index)
    if inputs is None:
        return
    try:
        from ._analytic_cuda import _Triple
    except ImportError:
        return
    tp, weight = inputs
    with torch.cuda.device_of(x):
        plan = _plan(tp, x, budget, tp.shared_weights and weight.requires_grad)
        if plan is None:
            return
        if tp.shared_weights:
            weight = weight.expand(len(x), -1)
        sizes = (x.shape, y.shape, weight.shape, (len(x), tp.irreps_out.dim))
        spec = plan, tp.irreps_in1[0].mul, sizes, python_index and index is not None, True
        try:
            return _Triple.apply(x, y, weight, index, spec, 3)
        except LAUNCH_ERRORS as exc:
            if not toolchain_unavailable(exc):
                raise
