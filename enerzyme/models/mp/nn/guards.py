"""Guards on module calls shared by eager execution plans."""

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
