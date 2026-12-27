"""Reuse e3nn programs while building repeated layers of a single model."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy

import e3nn
from e3nn import o3
from e3nn.nn import Activation, Gate
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module

from ...._e3nn_codegen import construction_lock


_templates = ContextVar("e3nn_templates", default=None)


@contextmanager
def reuse_e3nn_codegen():
    """Keep private templates for one build, even in nested contexts."""
    cache = {"defaults": getattr(e3nn, "get_optimization_defaults", dict)()}
    token = _templates.set(cache)
    try:
        yield
    finally:
        # Copied contexts may outlive the constructor.
        with construction_lock:
            cache.clear()
        _templates.reset(token)


def _key(value):
    if type(value) in (tuple, list):
        return type(value), tuple(map(_key, value))
    if (type(value) in (o3.Irreps, str, int, float, bool) or value is None
            or value is F.silu or value is F.sigmoid or value is torch.sigmoid):
        return type(value), value
    raise TypeError  # A custom callable or mutable option needs a fresh constructor.


def _snapshot(layer):
    # Save an independent copy before the first owner can edit it. Keep only
    # the shape of a random internal weight, since the next draw must be fresh.
    if type(layer) is not Activation:
        programs = [m._modules.get(name) for m in layer.modules()
                    for name in vars(m).get("__codegen__", ())]
        if not programs or any(not isinstance(p, torch.jit.ScriptModule) for p in programs):
            return None
    weight = layer._parameters.get("weight")
    memo = {id(weight): weight.shape} if weight is not None else {}
    return deepcopy(nn.Module.__getstate__(layer), memo)


def _instantiate(cls, template):
    state = deepcopy(template)
    params = state["_parameters"]
    if "weight" in params:
        params["weight"] = nn.Parameter(torch.randn(params["weight"]))
    layer = object.__new__(cls)
    nn.Module.__setstate__(layer, state)
    return layer


def generated(cls, *args, **kwargs):
    """Construct an independent native layer, optionally reusing its program."""
    if torch.compiler.is_compiling() or torch.jit.is_tracing():
        return cls(*args, **kwargs)
    cache = _templates.get()
    if not cache or cls not in (o3.Linear, o3.TensorProduct, Activation, Gate):
        return cls(*args, **kwargs)
    with construction_lock:
        options = getattr(e3nn, "get_optimization_defaults", dict)()
        hooks = ("parameter_registration", "module_registration", "buffer_registration",
                 "forward", "forward_pre", "backward", "backward_pre")
        if (not options.get("jit_script_fx") or options != cache.get("defaults")
                or any(getattr(module, f"_global_{kind}_hooks", True) for kind in hooks)):
            return cls(*args, **kwargs)
        try:
            key = (cls, torch.get_default_dtype(), torch.empty(0).device,
                   torch.is_inference_mode_enabled(), _key(args), _key(tuple(kwargs.items())))
        except TypeError:
            return cls(*args, **kwargs)
        template = cache.get(key)
        if template is not None:
            return _instantiate(cls, template)
        layer = cls(*args, **kwargs)
        cache[key] = _snapshot(layer)
        return layer
