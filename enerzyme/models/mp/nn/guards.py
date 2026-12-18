"""Guards on module calls shared by eager execution plans."""

import torch
from torch.nn.modules import module as nn_module


def has_forward_override(module):
    """TorchScript caches its own bound method on first use. Reject replacements."""
    if "forward" not in vars(module):
        return False
    forward = vars(module)["forward"]
    return not (
        isinstance(module, torch.jit.ScriptModule) and isinstance(forward, torch.ScriptMethod)
        and forward.name == "forward" and forward.owner == module._c
    )


def can_inline(module):
    """Do not bypass or change the outputs seen by instrumented layers."""
    return (
        not torch.compiler.is_compiling()
        and module._compiled_call_impl is None
        and not has_forward_override(module)
        and not has_hooks(module)
    )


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
