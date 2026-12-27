"""Checkpoint a deterministic receiver tile and its coordinate pullback."""

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
from torch.utils.checkpoint import checkpoint

from .guards import recompute_grad
from .md_kernels import checkpoint_kernel_call


class _Recompute(torch.autograd.Function):
    """Apply the same storage rule to f and (x, g) -> Df(x)^T g."""

    @staticmethod
    def forward(ctx, fn, nparams, *inputs):
        ctx.fn, ctx.nparams = fn, nparams
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*inputs)
        # The local partials treat each input and each incoming adjoint
        # as independent. The outer engine sums through any shared parents.
        # Module parameters stay live leaves, read by fn and passed once.
        rows = (x.detach().requires_grad_(x.requires_grad) if x is not None else None for x in inputs[nparams:])
        return fn(*rows)

    @staticmethod
    def backward(ctx, *adjoints):
        fn, nparams, inputs = ctx.fn, ctx.nparams, ctx.saved_tensors
        params, n = inputs[:nparams], len(inputs) - nparams

        def pullback(*rows):
            with recompute_grad():
                outputs = fn(*rows[:n])
            pairs = [(y, g) for y, g in zip(outputs, rows[n:], strict=True)
                     if g is not None and y is not None and y.requires_grad]
            variables = {k: x for k, x in enumerate((*params, *rows[:n])) if x is not None and x.requires_grad}
            result = [None] * (nparams + n)
            if variables and pairs:
                y, g = zip(*pairs)
                grads = torch.autograd.grad(y, tuple(variables.values()), g, allow_unused=True,
                                            create_graph=torch.is_grad_enabled())
                for k, grad in zip(variables, grads, strict=True):
                    result[k] = grad
            return tuple(result)

        # Force training records this call in place of all intermediate
        # activations of the first pullback. Only one tile is live during
        # the subsequent parameter derivative.
        return None, None, *_Recompute.apply(pullback, nparams, *inputs, *adjoints)


def tile_checkpoint(fn, owner):
    """Bind an invocation, keeping the usual checkpoint for first derivatives."""
    evaluate = checkpoint_kernel_call(fn)
    params = tuple(p for p in owner.parameters() if p.requires_grad)
    identity = tuple(map(id, params))
    if (not owner.training or getattr(owner, "_is_replica", False)
            or any(t.requires_grad for t in owner.buffers())
            or any(type(p) is not torch.nn.Parameter or not p.is_leaf or p._backward_hooks
                   or getattr(p, "_post_accumulate_grad_hooks", None) for p in params)):
        return lambda data: checkpoint(evaluate, data, use_reentrant=False, preserve_rng_state=False)

    def apply(data):
        # Expose all tensor operands, including the pending radial slices.
        # Never capture an edge tensor via a closure over the input mapping.
        constants, structure = tree_flatten(data)
        slots = [k for k, value in enumerate(constants) if torch.is_tensor(value)]
        operands = [constants[k] for k in slots]
        device = operands[0].device.type
        for index in slots:
            constants[index] = None

        def tile(*inputs):
            # A replacement parameter would be a different partial
            # derivative, even with the same shape and value.
            if tuple(id(p) for p in owner.parameters() if p.requires_grad) != identity:
                raise RuntimeError("Receiver parameters changed during recomputation.")
            fields = constants.copy()
            for k, value in zip(slots, inputs, strict=True):
                fields[k] = value
            if torch.is_autocast_enabled(device):
                with torch.autocast(device, enabled=False):
                    return evaluate(tree_unflatten(fields, structure))
            return evaluate(tree_unflatten(fields, structure))

        return _Recompute.apply(tile, len(params), *params, *operands)

    return apply
