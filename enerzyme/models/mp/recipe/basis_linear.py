"""Evaluate a shared real affine contraction in the orientation of each derivative.

The three slots are X[e,d], G[e,h] and W[h,d] in sum(X * G * W).
Any two determine the contraction for the missing slot. Differentiating
that operation replaces one of its operands by the new cotangent.
"""

from copy import deepcopy
from dataclasses import replace

import torch
from torch import fx
from torch.nn import functional as F

from ..backend_precision import full_precision_matmul
from ..equivariant.product_sum import decline_product
from ..fusion_cost import backend_workspace
from ..nn.guards import can_inline
from ..nn.radial_projection import plain_affine
from .lower import _project_or_read, projection_owner


RULE = "cpu_basis_linear"
LAYOUT = "cpu_basis_layout"
_INPUT, _OUTPUT, _WEIGHT = range(3)


def _scale_range(t, *, down):
    """Require a subnormal to lift, but only zeros or normals after shrinking."""
    f = torch.finfo(t.dtype)
    # aminmax may otherwise materialize a second full copy for a
    # transposed layout. A lazy negative view can do the same in abs().
    values = t.abs() if t.is_contiguous() and not t.is_neg() else t.clone(memory_format=torch.contiguous_format).abs_()
    low, high = map(float, torch.aminmax(values))
    if not high <= (f.max if down else f.max * f.eps):
        return False
    if low == 0:
        # In positive IEEE bits the open interval (0, 2**p) contains
        # exactly the subnormals. Before dividing by 2**p the upper
        # endpoint is (p + 1) * 2**p. Center it in the copy to ignore zeros.
        bits, p = (torch.int32, 23) if t.dtype == torch.float32 else (torch.int64, 52)
        center = (p + 1 if down else 1) << (p - 1)
        small = values.view(bits).sub_(center).abs_().amin().item() < center
    else:
        small = low < (f.tiny / f.eps if down else f.tiny)
    return not small if down else small


def basis_probe(x, budget) -> tuple[bool | None, int] | None:
    """Classify CPU basis values for cost matching without keeping the scratch.

    Return an unknown class when only a workspace rejection can be reported.
    This observation never changes the values used in the contraction.
    """
    if (x.device.type != "cpu" or x.dtype not in (torch.float32, torch.float64)
            or x.layout != torch.strided or x.is_nested or not x.numel()
            or torch._is_zerotensor(x) or torch._C._functorch.is_legacy_batchedtensor(x)
            or torch.compiler.is_compiling() or torch.jit.is_tracing()
            or torch._C._are_functorch_transforms_active() or getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0):
        return None
    size = (x.numel() + 2) * x.element_size()
    return (_scale_range(x.detach(), down=False) if size <= budget else None), size


def _balanced(x, other):
    # Scale only inside an unrecorded matrix product. Rescaling through
    # autograd can overflow a weight gradient even when it is representable.
    # Non-contiguous derivatives are legitimate. Keep the ordinary operands
    # for any storage that cannot be checked bit for bit.
    if any(t.layout != torch.strided or t.is_nested or t.is_neg() or torch._is_zerotensor(t)
           or not t.is_contiguous() for t in (x, other)):
        return x, other
    if not _scale_range(x, down=False) or not _scale_range(other, down=True):
        return x, other
    f = torch.finfo(x.dtype)
    bits = torch.int32 if x.dtype == torch.float32 else torch.int64
    up = x * (1 / f.eps)
    if not torch.equal((up * f.eps).view(bits), x.view(bits)):
        return x, other
    return up, other * f.eps


def _product(a, b, slot, bias=None, *, balance=True):
    if slot == _INPUT:
        return a @ b
    if balance:
        a, b = _balanced(a, b)
    if slot == _OUTPUT:
        return F.linear(a, b, bias)
    # The narrow basis goes on the left in both weight pullbacks.
    return (a.T @ b).T


def _contract(a, b, slot, bias=None):
    # A caller can start batching or tracing derivatives after the forward.
    # A custom autograd node inside a legacy batched VJP loses its history.
    if (torch.is_autocast_enabled("cpu") or torch.compiler.is_compiling() or torch.jit.is_tracing()
            or torch._C._are_functorch_transforms_active()
            or getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0
            or any(torch._C._functorch.is_legacy_batchedtensor(t) for t in (a, b))
            or (a.dtype == torch.float32 and not full_precision_matmul())):
        return _product(a, b, slot, bias, balance=False)
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad or bias is not None and bias.requires_grad):
        return _Affine.apply(a, b, slot, bias)
    return _product(a, b, slot, bias)


class _Affine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, slot, bias):
        # Each input's derivative only reads its partner. Saving both
        # unconditionally would reject inference inputs for bias-only fits
        # and add version checks on tensors the native product never reads.
        ctx.save_for_backward(a if ctx.needs_input_grad[1] else None, b if ctx.needs_input_grad[0] else None)
        ctx.slot = slot
        return _product(a, b, slot, bias)

    @staticmethod
    def backward(ctx, grad):
        slots = list(ctx.saved_tensors)
        slots.insert(ctx.slot, grad)

        def derivative(index):
            if ctx.needs_input_grad[index]:
                target = index + int(index >= ctx.slot)
                return _contract(*(v for i, v in enumerate(slots) if i != target), target)
            return None

        return derivative(0), derivative(1), None, grad.sum(0) if ctx.needs_input_grad[3] else None


class _CheckWeight(torch.autograd.Function):
    """Keep the native version check when an input gradient needs the live weight."""

    @staticmethod
    def forward(ctx, result, weight):
        ctx.save_for_backward(weight)
        return result

    @staticmethod
    def backward(ctx, grad):
        # Unpacking also honors saved tensor hooks and mutation contexts.
        _ = ctx.saved_tensors
        return grad, None


def _project(layer, x, cache, source, *, budget, packed=None):
    if (not plain_affine(layer) or not can_inline(layer) or x.device.type != "cpu"
            or x.dtype not in (torch.float32, torch.float64) or x.ndim != 2 or not x.numel()
            or x.layout != torch.strided or x.is_nested
            or layer.weight.ndim != 2 or not layer.weight.numel() or layer.weight.shape[1] != x.shape[1]
            or (layer.bias is not None and layer.bias.shape != (len(layer.weight),))
            or any(t.device != x.device or t.dtype != x.dtype or t.layout != torch.strided
                   or t._backward_hooks or getattr(t, "_post_accumulate_grad_hooks", None)
                   for t in (layer.weight, layer.bias) if t is not None)
            or torch.is_autocast_enabled("cpu") or (x.dtype == torch.float32 and not full_precision_matmul())):
        decline_product()
    if packed is not None:
        # Keep native autograd's pruning of unused derivatives. A contiguous
        # D-by-H right operand lets mm form dW.T = X.T @ G when it is needed.
        # The copy can live until backward, so reserve every scheduled use
        # together in Execution.fixed, even when a block is shared.
        if tuple(layer.weight.shape) != packed or not layer.weight.requires_grad:
            decline_product()
        y = F.linear(x, layer.weight.T.contiguous().T, layer.bias)
        # mm saves the copy, which can hide a parameter update between
        # forward and backward. Check the original without creating a
        # second derivative path from the output to that parameter.
        if torch.is_grad_enabled() and x.requires_grad:
            return _CheckWeight.apply(y, layer.weight.detach())
        return y
    # One site at a time. The saved tensors are always the original inputs.
    # The input round trip, then both shifted operands. Include the extrema.
    other = layer.weight.numel()
    if torch.is_grad_enabled() and layer.weight.requires_grad:
        other = max(other, len(x) * len(layer.weight))
    size = (x.numel() + max(x.numel(), other) + 2) * x.element_size()
    backend_workspace("recipe_contractions", size)
    if size > budget:
        decline_product()
    return _contract(x, layer.weight, _OUTPUT, layer.bias)


def basis_choice(reference, budget, model, *, uses=None):
    """Match actual basis reads in the lowered graph."""
    rule = RULE if uses is None else LAYOUT
    fixed = reference.fixed
    binding = getattr(model, "block_recipe", {})
    if "stages" in binding:
        owners = [model.get_submodule(s["owner"]) for s in binding["stages"].values()]
    else:
        owners = list(model.blocks)
        if "embedding_program" in binding:
            owners.append(model.embed)
    code, sites = [], []
    for index, block in enumerate(reference.blocks):
        updates = {}
        for attr in ("fn", "radial"):
            module = getattr(block, attr)
            if module is None:
                continue
            # A bound block borrows native layers. An independent recipe
            # borrows the corresponding module of the original FX graph.
            owner = owners[index] if binding else getattr(owners[index], attr)
            sites_here = {}
            for n in module.graph.nodes:
                if n.target is not _project_or_read or n.args[-1] != "rbf":
                    continue
                layer = projection_owner(owner, module, n.args[0])
                if plain_affine(layer):
                    if uses is None:
                        sites_here[n.name] = None
                    elif layer.weight.requires_grad and layer.weight.ndim == 2 and min(layer.weight.shape) > 1:
                        sites_here[n.name] = tuple(layer.weight.shape)
                        fixed += max(1, uses[index]) * layer.weight.numel()
            if not sites_here:
                continue
            graph = deepcopy(module.graph)
            for node in graph.nodes:
                if node.name in sites_here:
                    node.target = _project
                    node.kwargs = dict(budget=budget, packed=sites_here[node.name])
                    node.meta["is_wrapped"] = True
                    sites.append(f"block{index}.{attr}.{node.name}:{rule}")
            updates[attr] = fx.GraphModule(module, graph)
        code.append(replace(block, **updates) if updates else block)
    if sites:
        return replace(reference, fixed=fixed).rewrite(code, rule, sites, edge_kernel=True)
