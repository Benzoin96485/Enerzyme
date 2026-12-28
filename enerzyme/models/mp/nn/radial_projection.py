"""Project one edge basis through independent linear maps."""

import math
from typing import NamedTuple, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..backend_precision import full_precision_matmul
from .guards import can_inline


class WindowedSlice(NamedTuple):
    """An unevaluated row and output-channel slice of a radial filter bank."""

    rbf: Tensor
    window: Tensor
    weight: Tensor
    bias: Tensor | None

    def materialize(self):
        return F.linear(self.rbf, self.weight, self.bias) * self.window

    def tiles(self, split):
        return tuple(self._replace(rbf=x, window=w) for x, w in
                     zip(split(self.rbf), split(self.window), strict=True))


def plain_affine(layer):
    """A single affine tensor with no widening, ensemble view or activation."""
    from .mlp import DenseLayer

    return type(layer) is nn.Linear or (type(layer) is DenseLayer and layer.shallow_ensemble_size == 1
                                        and layer.activation_fn is None and not layer._wide_bias)


def windowed_slices(layer, ctx, window, width):
    """Keep the original projection unless every consumer runs complete receiver tiles."""
    window = window.reshape(-1, 1)
    if not torch.compiler.is_compiling() and getattr(ctx, "cache", {}).get("tile_radial") is layer:
        if plain_affine(layer) and can_inline(layer):
            weights = layer.weight.split(width)
            biases = layer.bias.split(width) if layer.bias is not None else (None,) * len(weights)
            return tuple(WindowedSlice(ctx.rbf, window, w, b) for w, b in zip(weights, biases, strict=True))
    return (layer(ctx.rbf) * window).split(width, dim=-1)


def projection_key(layer, source):
    """A shared affine map can read several equally wide basis fields."""
    if source == "rbf":
        return ("radial_projection", layer)
    return ("radial_projection", layer, source)


def linear_prefix(net):
    """Identify an uninstrumented affine prefix with a safe, out-of-place tail."""
    if type(net) is not nn.Sequential or not net or type(net[0]) is not nn.Linear or not can_inline(net):
        return None
    # A projection is a view into the joint output. In-place activations and
    # hooks on later layers must continue to receive independent tensors.
    for layer in net:
        if (type(layer) not in (nn.Linear, nn.SiLU, nn.LayerNorm)
                or getattr(layer, "inplace", False) or not can_inline(layer)):
            return None
    return net[0]


def projected_tail(net, value):
    """Run the rest of a checked sequence without constructing a slice module."""
    for index, layer in enumerate(net):
        if index:
            value = layer(value)
    return value


def cached_projection(owner, ctx):
    """Recheck a single RBF read before consuming its graph-local projection."""
    if not torch.jit.is_scripting() and not torch.compiler.is_compiling() and "_projection_group" in ctx.cache:
        first = owner.radial_projection()
        if first is not None:
            return ctx.cache.get(projection_key(first, "rbf"))
    return None


def reciprocal_projection_bytes(rbf: Tensor, width: int, *, bias: bool) -> int:
    """Bound explicit forward storage for a reciprocal projection of total width."""
    edges, channels = rbf.shape
    half = edges // 2
    # Eight int64 vectors cover endpoints, sorted keys, permutation and inverse.
    # Both basis halves are live for comparison, only one during projection.
    packed = (channels + int(bias)) * width
    projection = packed + half * channels + (edges + half) * width
    return 64 * edges + rbf.element_size() * max(edges * channels, projection)


@torch.no_grad()
def _reciprocal_rows(rbf, graph, params):
    """Prove a bijection of reverse edges and equal finite basis rows per call."""
    if not isinstance(graph, tuple) or len(graph) != 3:
        return None
    receiver, sender, nodes = graph
    edges = len(rbf)
    if (
        rbf.device.type != "cpu"
        or edges % 2
        or type(nodes) is not int
        or not 0 < nodes < 2**31
        or any(
            not isinstance(index, Tensor) or index.device != rbf.device or index.dtype != torch.long
            or index.layout != torch.strided or index.shape != (edges,)
            for index in (receiver, sender)
        )
    ):
        return None

    lo, hi = torch.minimum(receiver, sender), torch.maximum(receiver, sender)
    if lo.min() < 0 or hi.max() >= nodes:
        return None
    keys, order = lo.mul_(nodes).add_(hi).sort()
    if not torch.equal(keys[::2], keys[1::2]) or (keys[1:-1:2] == keys[2::2]).any():
        return None
    left, right = order[::2], order[1::2]
    # Equal unordered keys with different receivers must be reverse edges.
    if (receiver.index_select(0, left) == receiver.index_select(0, right)).any():
        return None

    half = rbf.index_select(0, left)
    bits = torch.int32 if rbf.dtype == torch.float32 else torch.int64
    if not torch.equal(half.view(bits), rbf.index_select(0, right).view(bits)):
        return None  # Includes opposite signs of zero.
    # A shorter GEMM can reorder partial sums. Bound every dot product even
    # without cancellation, and reject nonfinite operands (including NaN).
    limit = math.sqrt(torch.finfo(rbf.dtype).max / (2 * rbf.shape[1]))
    for operand in (half, *params):
        low, high = torch.aminmax(operand)
        if not (-limit <= low.item() and high.item() <= limit):
            return None
    inverse = torch.empty_like(order)
    inverse.scatter_(0, order, torch.arange(edges, device=order.device) // 2)
    return half, inverse


def _joint_linear(rbf, weights, biases, rows):
    weight = torch.cat(weights)
    bias = torch.cat(biases) if biases else None
    if rows is None:
        return F.linear(rbf, weight, bias)
    half, inverse = rows
    return F.linear(half, weight, bias).index_select(0, inverse)


def _weight_gradient(x, dy):
    # Gaussian tails contain subnormals. On CPU put the narrow basis on
    # the left so fewer output tiles repeatedly process the same values.
    return (x.T @ dy).T if x.device.type == "cpu" else dy.T @ x


class _Project(torch.autograd.Function):
    """Keep unused branches disconnected, including under weight decay."""

    @staticmethod
    def forward(ctx, rbf, plan, *params):
        # Only the primal values coincide. Keep every independent input row for
        # the VJP and mixed derivatives, including gradients through the weights.
        n, rows = plan
        weights, biases = params[:n], params[n:]
        ctx.save_for_backward(rbf, *weights)
        ctx.biased = bool(biases)
        ctx.set_materialize_grads(False)
        y = _joint_linear(rbf, weights, biases, rows)
        outputs = y.split([len(w) for w in weights], dim=-1)
        if not rbf.requires_grad:
            ctx.mark_non_differentiable(
                *(
                    out
                    for i, out in enumerate(outputs)
                    if not weights[i].requires_grad and not (biases and biases[i].requires_grad)
                )
            )
        return outputs

    @staticmethod
    def backward(ctx, *grads):
        rbf, *weights = ctx.saved_tensors
        live = [i for i, grad in enumerate(grads) if grad is not None]
        if not live:
            return (None,) * len(ctx.needs_input_grad)
        dy = torch.cat([grads[i] for i in live], dim=-1)
        dx = dy @ torch.cat([weights[i] for i in live]) if ctx.needs_input_grad[0] else None
        n = len(grads)
        other = [None] * (2 * n if ctx.biased else n)
        # A penalty on just one weight gradient must not connect it to
        # another branch via a concatenation of output cotangents. A zero
        # gradient instead of None can trigger a weight decay update.
        if torch.is_grad_enabled() and dy.requires_grad:
            for i in live:
                if ctx.needs_input_grad[2 + i]:
                    other[i] = _weight_gradient(rbf, grads[i])
                if ctx.biased and ctx.needs_input_grad[2 + n + i]:
                    other[n + i] = grads[i].sum(0)
        else:
            cols = [len(weights[i]) for i in live]
            if any(ctx.needs_input_grad[2 : 2 + n]):
                for i, gw in zip(live, _weight_gradient(rbf, dy).split(cols)):
                    other[i] = gw
            if ctx.biased and any(ctx.needs_input_grad[2 + n :]):
                for i, gb in zip(live, dy.sum(0).split(cols)):
                    other[n + i] = gb
        return dx, None, *other


def projection_budget(rbf: Tensor) -> int:
    return (32 if rbf.is_cuda else 8) * 1024**2


def project_radial_group(
    rbf: Tensor,
    weights: Sequence[Tensor],
    *,
    biases: Sequence[Tensor] | None = None,
    max_output_bytes: int | None = None,
    reciprocal: tuple[Tensor, Tensor, int] | None = None,
) -> tuple[Tensor, ...] | None:
    """Return channel views of one GEMM, or None to keep per-block evaluation.

    Callers verify module semantics and instrumentation. The combined output
    stays live across blocks, so bound it before concatenating any parameters.
    With reciprocal=(receiver, sender, num_nodes), require verified CPU pairs
    and bound the additional workspace. Decline if either check fails.
    """
    if (
        torch.compiler.is_compiling()
        or len(weights) < 2
        or rbf is None
        or rbf.ndim != 2
        or not rbf.numel()
        or rbf.device.type not in ("cpu", "cuda")
        or rbf.dtype not in (torch.float32, torch.float64)
        or torch.is_autocast_enabled(rbf.device.type)
        or torch._C._are_functorch_transforms_active()
        or getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0
        or rbf.layout != torch.strided
        or (rbf.dtype == torch.float32 and not full_precision_matmul())
    ):
        return None
    if any(
        w.ndim != 2
        or not w.shape[0]
        or w.shape[1] != rbf.shape[1]
        or w.dtype != rbf.dtype
        or w.device != rbf.device
        or w.layout != torch.strided
        for w in weights
    ):
        return None
    widths = [w.shape[0] for w in weights]
    budget = max_output_bytes if max_output_bytes is not None else projection_budget(rbf)
    if rbf.shape[0] * sum(widths) * rbf.element_size() > budget:
        return None
    if biases is not None and (
        len(biases) != len(widths)
        or any(
            b.shape != (width,) or b.device != rbf.device or b.dtype != rbf.dtype or b.layout != torch.strided
            for b, width in zip(biases, widths)
        )
    ):
        return None
    biases = tuple(biases) if biases is not None else ()
    params = (*weights, *biases)
    rows = None
    if reciprocal is not None:
        if reciprocal_projection_bytes(rbf, sum(widths), bias=bool(biases)) > budget:
            return None
        rows = _reciprocal_rows(rbf, reciprocal, params)
        if rows is None:
            return None
    if torch.is_grad_enabled() and any(t.requires_grad for t in (rbf, *params)):
        # A multi-output Function may notify a hook on an unused branch
        # with None. Preserve independent backward edges for these tensors.
        if any(t._backward_hooks or getattr(t, "_post_accumulate_grad_hooks", None) for t in params):
            return None
        return _Project.apply(rbf, (len(weights), rows), *params)
    return _joint_linear(rbf, tuple(weights), biases, rows).split(widths, dim=-1)


def parallel_linear(x: Tensor, *layers: nn.Linear) -> tuple[Tensor, ...]:
    """Project a shared matrix, keeping gradients of unused branches absent."""
    if len(layers) > 1 and all(type(m) is nn.Linear and can_inline(m) for m in layers):
        biases = tuple(m.bias for m in layers)
        if all(b is not None for b in biases) or all(b is None for b in biases):
            result = project_radial_group(
                x, tuple(m.weight for m in layers),
                biases=biases if biases[0] is not None else None,
                max_output_bytes=x.size(0) * sum(m.out_features for m in layers) * x.element_size(),
            )
            if result is not None:
                return result
    return tuple(m(x) for m in layers)
