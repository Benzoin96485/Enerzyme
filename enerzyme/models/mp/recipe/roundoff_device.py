"""Measure fixed-device outputs against the same real CPU reference.

These observations never enter the CPU rounding proof. A second backend
can dispatch different kernels or even choose a different discrete path.
"""

from copy import deepcopy

import torch


def comparison_target(device, repeats=None):
    """Resolve the target for both execution and report resumption."""
    from ..fusion_cost import target

    if not isinstance(device, (str, torch.device)):
        raise ValueError("Use cpu or cuda with an optional CUDA device index for compare_device.")
    try:
        dev = torch.device(device)
    except (RuntimeError, ValueError):
        raise ValueError("Expected cpu or cuda for compare_device.") from None
    if repeats is not None and (type(repeats) is not int or repeats <= 0):
        raise ValueError("Use a positive integer for compare_repeats.")
    if dev.type == "cuda":
        if not torch.cuda.is_available() or (dev.index is not None and dev.index >= torch.cuda.device_count()):
            raise ValueError("The requested CUDA comparison device is unavailable.")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
    elif dev != torch.device("cpu"):
        raise ValueError("Use cpu or cuda with an optional CUDA device index for compare_device.")
    if torch.is_autocast_enabled(dev.type):
        raise ValueError("Compare devices outside autocast.")
    info = dict(target(dev), location=str(dev))
    if dev.type == "cuda":
        info.update(cudnn=torch.backends.cudnn.version(), cudnn_benchmark=torch.backends.cudnn.benchmark,
                    cudnn_deterministic=torch.backends.cudnn.deterministic,
                    cudnn_tf32=torch.backends.cudnn.allow_tf32)
    return info


def _state(model):
    from ....certification.inputs import tensor_digest

    return tensor_digest([*model.named_parameters(), *model.named_buffers()])


def execute(model, data, device, repeats):
    """Keep source and target inputs identical down to the stored bits."""
    from ..calibration import _copy_model
    from .precision_report import _fixed_execution

    info = comparison_target(device, repeats)
    dev = torch.device(info["location"])
    fingerprint = _state(model)
    outputs = []
    with _fixed_execution((dev, data["Ra"].dtype)):
        replica = _copy_model(model).to(device=dev)
        if (any(t.device != dev for t in (*replica.parameters(), *replica.buffers()))
                or _state(replica) != fingerprint):
            raise ValueError("Device transfer changed model tensors.")
        for _ in range(repeats or 1):
            inputs = {k: v.detach().to(device=dev, copy=True) if torch.is_tensor(v) else deepcopy(v)
                      for k, v in data.items()}
            inputs["Ra"].requires_grad_()
            prediction = replica(inputs)
            pair = []
            for field in ("E", "Fa"):
                out = prediction[field]
                if (not torch.is_tensor(out) or out.device != dev or out.dtype != data["Ra"].dtype
                        or not torch.isfinite(out).all()):
                    raise ValueError(f"Expected finite {field} in the requested device and format.")
                pair.append(out.detach().to(device="cpu", copy=True))
            outputs.append(tuple(pair))
        if _state(replica) != fingerprint or _state(model) != fingerprint:
            raise ValueError("Model tensors changed during device comparison.")
    return dict(target=info, repeats=len(outputs), tensors_sha256=fingerprint), outputs


def summarize(info, comparison, cpu, observed):
    """Enclose each observed gap and their maximum without extrapolating."""
    from ....certification.inputs import tensor_digest
    from .roundoff import _compare
    from .roundoff_fx import balls

    def gap(left, right):
        return {k: _compare(balls(u), balls(v), observed=True)
                for k, u, v in zip(("E", "Fa"), left, right, strict=True)}

    runs = []
    for values, reference in zip(comparison, observed, strict=True):
        runs.append(dict(vs_real=reference, vs_cpu=gap(cpu, values), vs_first=gap(comparison[0], values),
                         outputs_sha256=tensor_digest(zip(("E", "Fa"), values, strict=True))))
    maxima = {}
    for what in ("vs_real", "vs_cpu", "vs_first"):
        maxima[what] = {k: {key: max(r[what][k][key] for r in runs)
                            for key in ("frobenius", "frobenius_lower", "max_abs", "max_abs_lower")}
                        for k in ("E", "Fa")}
    resolved = all(x["resolved"] for pair in observed for x in pair.values())
    return dict(info, status="observed" if resolved else "undetermined",
                scope="Recorded outputs vs real CPU trace, CPU execution and first comparison. "
                      "No bound on future runs or on device kernels.",
                runs=runs, maxima=maxima)
