"""Gating, invariants and contractions of flat direct sums of O(3) tensors."""

import torch

from .ir import Port, _require

PLAIN = {"irreps_scale": 2, "irreps_dot": 2, "irreps_batch_norm": 1}
LITERAL = {"irreps_norm": 1, "irreps_shifted_layer_norm": 1}


def infer(kind, args, opt):
    import math
    from ..equivariant.e3nn.moments import valid_smoothing
    from .irreps import _layout

    a = args[0]
    _require(a.irrep.startswith("irreps:"), f"{kind} requires packed irreps")
    layout = _layout(a)
    count = layout.num_irreps
    scalar = Port(a.domain, "0e", count)
    if kind == "irreps_batch_norm":
        return [a], None
    if kind == "irreps_scale":
        _require(args[1] in (scalar, Port(a.domain, "0e", 1)),
                 f"irreps_scale needs one scalar or {count} gates on the same domain")
        return [a], None
    if kind == "irreps_dot":
        _require(args[1] == a, "irreps_dot needs matching layouts on the same domain")
        return [scalar], None
    _require(
        isinstance(opt, dict) and set(opt) <= {"component_shift", "offset", "smoothing"}
        and all(type(x) in (int, float) and math.isfinite(x) for x in opt.values()),
        f"{kind} accepts finite component_shift, offset and smoothing",
    )
    _require("smoothing" not in opt or valid_smoothing(opt["smoothing"]),
             f"{kind} smoothing needs a positive radius with a finite normal float32 square")
    return [scalar if kind == "irreps_norm" else a], opt


class ShiftedLayerNorm(torch.nn.Module):
    """Center even scalars, then normalize all copies jointly by their shifted RMS norm."""

    def __init__(self, layout, component_shift=0.0, offset=0.0, smoothing=None):
        super().__init__()
        from e3nn import o3

        from ..equivariant.e3nn.tools import prune_e3nn_fx

        indices = [k for (_, ir), sl in zip(layout, layout.slices()) if ir.is_scalar() for k in range(sl.start, sl.stop)]
        self.register_buffer("scalar_index", torch.tensor(indices, dtype=torch.long), persistent=False)
        self.affine_weight = torch.nn.Parameter(torch.ones(layout.num_irreps))
        self.affine_bias = torch.nn.Parameter(torch.zeros(len(indices)))
        self.norm = prune_e3nn_fx(o3.Norm(layout, squared=smoothing is not None and not offset))
        self.smoothing = smoothing
        self.scale = prune_e3nn_fx(o3.ElementwiseTensorProduct(layout, f"{layout.num_irreps}x0e"))
        self.component_shift = component_shift
        self.offset = offset

    def forward(self, x):
        from ..equivariant.e3nn.moments import normalize_copies

        return normalize_copies(x, self.scalar_index, self.norm, self.scale, self.affine_weight,
                                self.affine_bias, self.smoothing, self.component_shift, self.offset)


def emit(graph, module, op, inputs, args):
    from e3nn import o3

    from ..equivariant.e3nn.tools import prune_e3nn_fx, traceable_e3nn_kernels
    from .irreps import _layout

    layout = _layout(args[0])
    with traceable_e3nn_kernels():
        if op.kind == "irreps_batch_norm":
            from e3nn.nn import BatchNorm

            return module(lambda: BatchNorm(layout), *inputs)
        if op.kind == "irreps_shifted_layer_norm":
            return module(lambda: ShiftedLayerNorm(layout, **op.literal), *inputs)
        if op.kind == "irreps_scale":
            if args[1].width == 1:
                return graph.call_function(torch.mul, tuple(inputs))
            return module(lambda: prune_e3nn_fx(o3.ElementwiseTensorProduct(layout, f"{layout.num_irreps}x0e")), *inputs)
        if op.kind == "irreps_dot":
            out = o3.Irreps([(mul, "0e") for mul, _ in layout])
            paths = [(k, k, k, "uuu", False, ir.dim) for k, (_, ir) in enumerate(layout)]
            return module(lambda: prune_e3nn_fx(o3.TensorProduct(layout, layout, out, paths,
                                                           irrep_normalization="component")), *inputs)
        x = inputs[0]
        if shift := op.literal.get("component_shift"):
            x = graph.call_function(torch.add, (x, shift))
        smoothing = op.literal.get("smoothing")
        result = module(lambda: prune_e3nn_fx(o3.Norm(layout, squared=smoothing is not None)), x)
        if smoothing is not None:
            from ..equivariant.e3nn.moments import smooth_sqrt

            result = graph.call_function(smooth_sqrt, (result, smoothing))
        if offset := op.literal.get("offset"):
            result = graph.call_function(torch.add, (result, offset))
        return result
