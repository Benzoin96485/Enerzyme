"""Stable identities for offline precision reports and replay."""

from dataclasses import fields, is_dataclass
from enum import Enum
from functools import cache, partial
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from numbers import Integral, Real
import os
import platform
import sys
from types import ModuleType

import torch

from .backend_precision import cudnn_precision, mkldnn_overrides


@cache
def _distribution_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _version(package):
    # A source checkout earlier on sys.path can shadow the installed wheel.
    # Do not import optional kernels or cache answers from before their import.
    module = sys.modules.get(package.replace("-", "_"))
    if isinstance(module, ModuleType):
        loaded = vars(module).get("__version__")
        if isinstance(loaded, str) and loaded.strip():
            return str(loaded)
    return _distribution_version(package)


def _versions():
    packages = ("enerzyme", "numpy", "scipy", "ase", "e3nn", "torch-scatter", "torch-geometric")
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                **{key: _version(key) for key in packages})


def runtime():
    """Record numerical dependencies and defaults without importing optional backends."""
    return {**_versions(), "default_dtype": str(torch.get_default_dtype())}


def backend_controls(device):
    """Dispatch settings shared by performance calibration and numerical reports."""
    from .nn.md_kernels import md_kernel_settings

    common = dict(
        e3nn=_version("e3nn"),
        torch_scatter=_version("torch-scatter"),
        md_kernels=md_kernel_settings(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    # CPU SDPA also honours PyTorch's global Flash/Math switches.
    sdp = torch.backends.cuda
    if not sdp.flash_sdp_enabled():
        common["flash_sdp"] = False
    if not sdp.math_sdp_enabled():
        common["math_sdp"] = False
    if device == "cpu":
        # PyTorch's CPU capability does not identify the BLAS or oneDNN
        # path. Keep older profiles valid when no override is present.
        env = {key: os.environ[key] for key in (
            "MKL_CBWR", "MKL_ENABLE_INSTRUCTIONS", "OPENBLAS_CORETYPE",
            "ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA",
            "ONEDNN_DEFAULT_FPMATH_MODE", "DNNL_DEFAULT_FPMATH_MODE",
        ) if key in os.environ}
        if env:
            common["cpu_environment"] = env
        # Thread-local underflow handling can dominate CPU projections.
        # Probe a real operation without mutating the caller's FP state.
        if sys.float_info.min * 0.5 == 0.0:
            common["flush_denormal"] = True
        overrides = mkldnn_overrides()
        if overrides:
            common["mkldnn_precision"] = overrides
        return dict(common, instruction_set=torch.backends.cpu.get_cpu_capability(),
                    mkldnn=torch.backends.mkldnn.enabled)
    if device != "cuda":
        return common
    if not sdp.mem_efficient_sdp_enabled():
        common["mem_efficient_sdp"] = False
    if hasattr(sdp, "cudnn_sdp_enabled") and not sdp.cudnn_sdp_enabled():
        common["cudnn_sdp"] = False
    return dict(
        common,
        triton=_version("triton"),
        cudnn=torch.backends.cudnn.version(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_tf32=cudnn_precision(),
        cuda_environment={name: os.environ.get(name) for name in (
            "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"
        )},
    )


def numerical_target(device):
    """Include execution controls relevant to replay alongside the hardware."""
    from .fusion_cost import target

    return target(device)


def _name(obj):
    return f"{obj.__module__}.{obj.__qualname__}"


def _dump(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _option(value):
    """Canonicalize published layout, numerical options and operator choices."""
    if isinstance(value, Enum):
        return [_name(type(value)), value.name]
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return ["real", float(value).hex()]
    if isinstance(value, torch.dtype):
        return ["dtype", str(value)]
    if isinstance(value, dict):
        return ["dict", sorted(([_option(k), _option(v)] for k, v in value.items()), key=_dump)]
    if isinstance(value, (set, frozenset)):
        return ["set", sorted(map(_option, value), key=_dump)]
    if isinstance(value, (list, tuple)):
        return [_name(type(value)), list(map(_option, value))]
    if isinstance(value, partial):
        return ["partial", _option(value.func), _option(value.args), _option(value.keywords)]
    if is_dataclass(value) and not isinstance(value, type):
        return [_name(type(value)), [[f.name, _option(getattr(value, f.name))] for f in fields(value) if f.init]]
    if callable(value) and hasattr(value, "__qualname__") and hasattr(value, "__module__"):
        return ["function", _name(value)]
    # Parameters, registered buffers and module types have separate identities.
    # Do not use repr, which can include process addresses or device ordinals.
    return [_name(type(value))]


def _module_options(module):
    from .nn.guards import has_forward_override

    options = {name: _option(value) for name, value in vars(module).items()
               if not name.startswith("_") and name != "adapted_relevant_fields"}
    # TorchScript caches its own bound method on first use. A fresh
    # deepcopy of exactly the same module does not contain that cache.
    if "forward" in options and not has_forward_override(module):
        del options["forward"]
    # Some reduction layers add identity aliases lazily on first use.
    if hasattr(module, "_name_mapping"):
        options["_aliases"] = {k: v for k, v in module._name_mapping.items() if k != v}
    return options


def options_digest(model):
    """Include non-tensor choices such as cutoffs, activations and smoothing."""
    options = {key: _module_options(layer) for key, layer in model.named_modules()}
    return sha256(_dump(options).encode()).hexdigest()


def source_options(layer):
    """Non-tensor settings that define a module before policy installation."""
    values = _module_options(layer)
    values.pop("training", None)
    values.pop("layer_plan", None)
    return values


def calibration_source_digest(model):
    """Bind calibration evidence to the program and its non-tensor options."""
    from .fusion_cost import program_signature

    # Source checks run in eval even when the calibrated loss uses training.
    # Workload keys already check the live mode and parameter gradients.
    # Installing the measured LayerPlan must not change the source identity.
    options = {key: source_options(layer) for key, layer in model.named_modules()}
    return sha256(_dump([program_signature(model), options]).encode()).hexdigest()


def dispatch_digest(model):
    """Bind precision evidence to actual replay settings, measured choices and vetoes."""
    from .fusion import LayerPlan

    plans = {}
    for name, layer in model.named_modules():
        plan = getattr(layer, "layer_plan", None)
        if not isinstance(plan, LayerPlan):
            continue
        if (policy := plan.policy) is not None:
            plans[name, "fusion"] = (policy.replay_settings(), policy.records, policy.rejections, policy._trial)
        if plan.receiver_plan is not None:
            plans[name, "receivers"] = plan.receiver_plan.describe()
    if plans:
        return sha256(_dump(_option(plans)).encode()).hexdigest()


def policy_digest(report):
    """Detect incomplete records or accidental edits on JSON round trips."""
    keys = ("format", "status", "source", "design", "candidates", "selected", "selected_model")
    return sha256(_dump({key: report.get(key) for key in keys}).encode()).hexdigest()
