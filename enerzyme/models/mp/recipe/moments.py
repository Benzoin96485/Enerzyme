"""Gating, invariants and contractions of flat direct sums of O(3) tensors."""

import torch

from .ir import Port, _require

PLAIN = {"irreps_scale": 2, "irreps_dot": 2, "irreps_batch_norm": 1}
LITERAL = {"irreps_norm": 1, "irreps_shifted_layer_norm": 1}


def infer(kind, args, opt):
    import math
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
        isinstance(opt, dict) and set(opt) <= {"component_shift", "offset"}
        and all(type(x) in (int, float) and math.isfinite(x) for x in opt.values()),
        f"{kind} accepts finite component_shift and offset",
    )
    return [scalar if kind == "irreps_norm" else a], opt


class ShiftedLayerNorm(torch.nn.Module):
    """Center even scalars, then normalize all copies jointly by their shifted RMS norm."""

    def __init__(self, layout, component_shift=0.0, offset=0.0):
        super().__init__()
        from e3nn import o3

        from ..equivariant.e3nn.tools import prune_e3nn_fx

        indices = [k for (_, ir), sl in zip(layout, layout.slices()) if ir.is_scalar() for k in range(sl.start, sl.stop)]
        self.register_buffer("scalar_index", torch.tensor(indices, dtype=torch.long), persistent=False)
        self.affine_weight = torch.nn.Parameter(torch.ones(layout.num_irreps))
        self.affine_bias = torch.nn.Parameter(torch.zeros(len(indices)))
        self.norm = prune_e3nn_fx(o3.Norm(layout))
        self.scale = prune_e3nn_fx(o3.ElementwiseTensorProduct(layout, f"{layout.num_irreps}x0e"))
        self.component_shift = component_shift
        self.offset = offset

    def forward(self, x):
        idx = self.scalar_index
        if idx.numel():
            scalars = x.index_select(1, idx)
            x = x.index_add(1, idx, -scalars.mean(1, keepdim=True).expand_as(scalars))
        lengths = self.norm(x + self.component_shift) + self.offset
        mean_square = lengths.square().mean(1, keepdim=True)
        # The optional shifts can both be zero. Leave a zero-norm row
        # unscaled and keep its derivatives finite through the square root.
        safe = torch.where(mean_square == 0, torch.ones_like(mean_square), mean_square)
        normalized = x * safe.sqrt().reciprocal()
        scaled = self.scale(normalized, self.affine_weight.unsqueeze(0))
        return scaled.index_add(1, idx, self.affine_bias.expand(x.shape[0], -1))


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
        result = module(lambda: prune_e3nn_fx(o3.Norm(layout)), x)
        if offset := op.literal.get("offset"):
            result = graph.call_function(torch.add, (result, offset))
        return result
