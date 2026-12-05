"""Eager molecular dynamics kernels for evaluating energies and coordinate forces."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import torch
from torch.nn.modules import module as nn_module

_nvrtc_unavailable = set()
_edge_limit = ContextVar("enerzyme_md_edge_limit", default=0)
_enabled = ContextVar("enerzyme_md_kernels", default=False)


@contextmanager
def md_inference_kernels(enabled=True, edge_limit=0):
    """Scope first-coordinate-derivative inference to this calculator call."""
    token = _enabled.set(enabled)
    budget = _edge_limit.set(edge_limit)
    try:
        yield
    finally:
        _edge_limit.reset(budget)
        _enabled.reset(token)


def md_edge_limit(edge_count):
    """Return the requested budget only for a graph large enough to split."""
    if torch.compiler.is_compiling():
        return 0
    limit = _edge_limit.get()
    return limit if limit and edge_count > limit else 0


def md_cuda_enabled(x):
    return (_enabled.get() and x.is_cuda and torch.version.cuda is not None
            and x.dtype in (torch.float32, torch.float64) and not torch.is_autocast_enabled()
            and getattr(torch.autograd.forward_ad, "_current_level", 0) < 0
            and not torch._C._are_functorch_transforms_active())


def plain_md_tree(module, tensor, classes):
    """Rebatch only standard pointwise modules without observable callbacks."""
    return (not torch.compiler.is_compiling() and md_cuda_enabled(tensor)
            and not (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
                     or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks)
            and all(type(m) in classes and not m.training and m._compiled_call_impl is None
                    and "forward" not in vars(m)
                    and not (m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
                             or m._backward_pre_hooks) for m in module.modules()))


@lru_cache(maxsize=1)
def _swish_kernels():
    try:
        make_kernel = torch.cuda.jiterator._create_jit_fn
        make_multi = torch.cuda.jiterator._create_multi_output_jit_fn
    except AttributeError:
        return None
    forward = make_kernel("""
        template <typename T> T scaled_swish(T x, T a, T b) {
            return (a * x) * (T(1) / (T(1) + exp(-(b * x))));
        }""")
    backward = make_kernel("""
        template <typename T> T scaled_swish_grad(T g, T x, T a, T b) {
            T z = b * x;
            T s = T(1) / (T(1) + exp(-z));
            return g * a * s * (T(1) + z * (T(1) - s));
        }""")
    backward_all = make_multi("""
        template <typename T> void scaled_swish_full_grad(T g, T x, T a, T b,
                                                         T& dx, T& da, T& db) {
            T z = b * x;
            T s = T(1) / (T(1) + exp(-z));
            dx = g * a * s * (T(1) + z * (T(1) - s));
            da = g * x * s;
            db = da * a * x * (T(1) - s);
        }""", num_outputs=3)
    return forward, backward, backward_all


def compiler_unavailable(error):
    message = str(error).lower()
    return any(part in message for part in ("nvrtc", "invalid device function", "no kernel image",
                                             "no cuda-capable", "ptx was compiled with"))


class _FusedSwish(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha, beta):
        ctx.save_for_backward(x, alpha, beta)
        return _swish_kernels()[0](x, alpha, beta)

    @staticmethod
    def backward(ctx, grad):
        x, alpha, beta = ctx.saved_tensors
        if not torch.is_grad_enabled() and x.device not in _nvrtc_unavailable:
            try:
                if not any(ctx.needs_input_grad[1:]):
                    return _swish_kernels()[1](grad, x, alpha, beta), None, None
                return tuple(_swish_kernels()[2](grad, x, alpha, beta))
            except RuntimeError as error:
                if not compiler_unavailable(error):
                    raise
                _nvrtc_unavailable.add(x.device)
        z = beta * x
        s = torch.sigmoid(z)
        da = grad * x * s
        return grad * alpha * s * (1 + z * (1 - s)), da, da * alpha * x * (1 - s)


def md_swish(x, alpha, beta):
    if x.device not in _nvrtc_unavailable and alpha.dtype == x.dtype == beta.dtype:
        if _swish_kernels() is not None:
            try:
                return _FusedSwish.apply(x, alpha, beta)
            except RuntimeError as error:
                if not compiler_unavailable(error):
                    raise
                _nvrtc_unavailable.add(x.device)
    return alpha * x * torch.sigmoid(beta * x)
