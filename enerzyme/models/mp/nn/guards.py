"""Guards on module calls shared by eager execution plans."""

from itertools import chain

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true as _known_true
from torch.nn.modules import module as nn_module


if torch.__version__ < (2, 6):
    def statically_known_true(condition):
        # Dynamo 2.5 skips symbolic_shapes helpers, even on static sizes.
        if torch.compiler.is_compiling():
            return condition is True
        return _known_true(condition)
else:
    statically_known_true = _known_true


class FrozenState(tuple):
    """Only these identity stamps can be translated on internal model copies."""


def _version(t):
    return (id(t), None if t.is_inference() else t._version, t.requires_grad, t.dtype, t.device)


def frozen_state(*modules):
    return FrozenState(
        (name, *_version(t)) for m in modules
        for name, t in chain(m.named_parameters(remove_duplicate=False), m.named_buffers(remove_duplicate=False))
    )


def rebind_frozen_state(model, replica, plans, memo, shared):
    """Translate valid stamps on internal copies. Never revalidate a stale plan."""
    wanted = {row[1] for _, _, state in plans for row in state}
    versions = {}
    copied = dict(chain(replica.named_parameters(), replica.named_buffers()))
    for name, t in chain(model.named_parameters(), model.named_buffers()):
        if id(t) not in wanted:
            continue
        other = copied.get(name)
        if other is None or t.is_inference() or other.is_inference():
            continue
        old, new = _version(t), _version(other)
        if old[2:] != new[2:]:
            continue
        # e3nn serializes some generated subgraphs outside deepcopy's memo.
        if memo.get(id(t)) is not other and not torch.equal(t, other):
            continue
        if shared and id(t) in shared and (not other.is_set_to(t) or other.is_neg() != t.is_neg()):
            continue
        versions[old] = new
    for layer, key, state in plans:
        target = memo.get(id(layer))
        if target is not None and target is not layer and all(r[1:] in versions for r in state):
            setattr(target, key, FrozenState((r[0], *versions[r[1:]]) for r in state))


def recompute_grad():
    """Rebuild a local graph even if its caller entered inference mode after forward."""
    return torch.inference_mode(False) if torch.is_inference_mode_enabled() else torch.enable_grad()


def recompute_vjp(fn, inputs, probes):
    """Differentiate a local tuple of outputs, preserving absent partials and aliases."""
    with recompute_grad():
        # Keep independent edges even if two arguments coincide or depend on
        # each other. Detaching here would sever higher derivatives.
        views = tuple(t.view_as(t) for t in inputs)
        pairs = [(y, g) for y, g in zip(fn(*views), probes, strict=True) if g is not None and y.requires_grad]
    if not pairs:
        return (None,) * len(views)
    outputs, seeds = zip(*pairs)
    active = tuple(t for t in views if t.requires_grad)
    grads = iter(torch.autograd.grad(outputs, active, seeds, allow_unused=True, create_graph=torch.is_grad_enabled()))
    return tuple(next(grads) if t.requires_grad else None for t in views)


def needs_device_check(x):
    """Avoid synchronizing a value to Python in a compiled or captured graph."""
    return torch.compiler.is_compiling() or (x.is_cuda and torch.cuda.is_current_stream_capturing())


def has_forward_override(module):
    """TorchScript caches its own bound method on first use. Reject replacements."""
    if "forward" not in vars(module):
        return False
    forward = vars(module)["forward"]
    return not (
        isinstance(module, torch.jit.ScriptModule) and isinstance(forward, torch.ScriptMethod)
        and forward.name == "forward" and forward.owner == module._c
    )


def generated_signature(module):
    """Capture an FX program, including edits to its generated class method.

    FX can rename locals on deepcopy. Compare executable instructions, not
    generated text. This also sees replacements of type(module).forward
    which do not update the graph.
    """
    if isinstance(module, torch.fx.GraphModule):
        code = getattr(type(module).forward, "__code__", None)
        if code is not None:
            return type(module).__base__, code.co_code, code.co_names, code.co_consts, code.co_freevars
    return None


def can_inline(module):
    """Do not bypass or change the outputs seen by instrumented layers."""
    return (
        not torch.compiler.is_compiling()
        and module._compiled_call_impl is None
        and not has_forward_override(module)
        and not has_hooks(module)
    )


def check_parameter_hooks(params):
    # Parameter deepcopy drops both kinds. With captured training the
    # Python callbacks would also be bypassed on subsequent steps.
    if any(p._backward_hooks or getattr(p, "_post_accumulate_grad_hooks", None) for p in params if p is not None):
        raise ValueError("Remove parameter gradient hooks before measuring or replaying training.")


def has_hooks(module):
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or nn_module._global_forward_hooks
        or nn_module._global_forward_pre_hooks
        or nn_module._global_backward_hooks
        or nn_module._global_backward_pre_hooks
    )
