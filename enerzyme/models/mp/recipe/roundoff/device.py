"""Measure fixed-device outputs against the same real CPU reference.

These observations never enter the CPU rounding proof. A second backend
can dispatch different kernels or even choose a different discrete path.
"""

from copy import deepcopy

import torch

from ....layers.gradient import energy_force_outputs


def comparison_target(device, repeats=None):
    """Resolve the target for both execution and report resumption."""
    from ...precision_identity import numerical_target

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
    return dict(numerical_target(dev), location=str(dev))


def _state(model):
    from .....certification.inputs import tensor_digest

    return tensor_digest([*model.named_parameters(), *model.named_buffers()])


def execute(model, data, device, repeats):
    """Keep source and target inputs identical down to the stored bits."""
    from .....certification.inputs import model_digest
    from ...calibration import _copy_model
    from ...precision_tables import _pin_lookups
    from ..precision_report import _fixed_execution

    info = comparison_target(device, repeats)
    dev = torch.device(info["location"])
    original = _state(model)
    fingerprint = model_digest(model)
    outputs = []
    with _fixed_execution((dev, data["Ra"].dtype)):
        replica = _copy_model(model).to(device=dev)
        lookups = _pin_lookups(replica, model)
        if (any(t.device != dev for t in (*replica.parameters(), *replica.buffers()))
                or _state(replica) != fingerprint):
            raise ValueError("Device transfer changed model tensors.")
        for _ in range(repeats or 1):
            inputs = {k: v.detach().to(device=dev, copy=True) if torch.is_tensor(v) else deepcopy(v)
                      for k, v in data.items()}
            inputs["Ra"].requires_grad_()
            energy, force = energy_force_outputs(replica(inputs), data["Ra"].shape, data.get("N"), segment=data.get("batch_seg"))
            pair = []
            # The caller verifies the energy format against the CPU trace.
            for field, out, allowed in (("E", energy, (torch.float32, torch.float64)),
                                        ("Fa", force, (data["Ra"].dtype,))):
                if out.device != dev or out.dtype not in allowed or not torch.isfinite(out).all():
                    raise ValueError(f"Expected finite {field} in the requested device and format.")
                pair.append(out.detach().to(device="cpu", copy=True))
            outputs.append(tuple(pair))
        if _state(replica) != fingerprint or _state(model) != original:
            raise ValueError("Model tensors changed during device comparison.")
    return dict(target=info, repeats=len(outputs), tensors_sha256=fingerprint, fixed_lookups=lookups), outputs


def promoted_observation(model, data):
    """Measure a promoted CPU run on the actual bits of the trace inputs."""
    from ..precision_report import _fixed_execution, _promoted, _promoted_inputs

    with _fixed_execution():
        copy, info = _promoted(model)
        fingerprint = _state(copy)
        out = energy_force_outputs(copy(_promoted_inputs(data)), data["Ra"].shape, data.get("N"), segment=data.get("batch_seg"))
        values = tuple(t.detach().clone() for t in out)
        if any(t.dtype != torch.float64 or t.device.type != "cpu" or not torch.isfinite(t).all() for t in values):
            raise ValueError("Expected finite FP64 energies and forces from the promoted CPU control.")
        if _state(copy) != fingerprint:
            raise ValueError("Model tensors changed during FP64 comparison.")
    return dict(info, tensors_sha256=fingerprint), values


def gap(left, right):
    """Enclose the difference between two observed floating-point outputs."""
    from .analysis import _compare
    from .fx import balls

    return {k: _compare(balls(u), balls(v), observed=True)
            for k, u, v in zip(("E", "Fa"), left, right, strict=True)}


def summarize(info, comparison, cpu, observed):
    """Enclose each observed gap and their maximum without extrapolating."""
    from .....certification.inputs import tensor_digest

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
