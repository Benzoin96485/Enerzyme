"""Single-cell strain derivatives for energy-based force fields."""

import torch


def _validate_stress_batch(batch):
    """A single system with Cartesian positions, lattice and periodic image vectors."""
    cell, pbc = batch.get("cell"), batch.get("pbc")
    x, shifts = batch.get("Ra"), batch.get("offsets")
    if (not torch.is_tensor(x) or x.ndim != 2 or x.shape[1] != 3 or not len(x)
            or x.dtype not in (torch.float32, torch.float64) or not torch.isfinite(x).all()):
        raise ValueError("stress calibration expects finite Cartesian Ra in FP32 or FP64.")
    n = torch.as_tensor(batch.get("N")) if batch.get("N") is not None else None
    segment = torch.as_tensor(batch.get("batch_seg")) if batch.get("batch_seg") is not None else None
    periodic = torch.as_tensor(pbc) if pbc is not None else None
    if (
        not torch.is_tensor(cell)
        or cell.shape not in ((3, 3), (1, 3, 3))
        or cell.dtype != x.dtype
        or cell.device != x.device
        or not torch.isfinite(cell).all()
        or (periodic is not None and (periodic.shape not in ((), (1,), (3,), (1, 3)) or periodic.ne(1).any()))
        or (n is not None and (n.numel() != 1 or n.ne(len(x)).any()))
        or (segment is not None and (segment.shape != (len(x),) or segment.ne(0).any()))
    ):
        raise ValueError("stress calibration requires one fully periodic system with a nonsingular cell")
    volume = torch.linalg.det(cell.reshape(3, 3)).abs()
    if not torch.isfinite(volume) or not volume > 0:
        raise ValueError("stress calibration requires a nonsingular cell with finite volume")
    if shifts is not None and (
        not torch.is_tensor(shifts)
        or shifts.ndim != 2
        or shifts.shape[1] != 3
        or shifts.dtype != x.dtype
        or shifts.device != x.device
        or not torch.isfinite(shifts).all()
        or any(batch.get(k) is not None and torch.as_tensor(batch[k]).shape != (len(shifts),)
               for k in ("idx_i", "idx_j"))
    ):
        raise ValueError("stress calibration expects Cartesian offsets with shape [edges, 3]")


def _lattice_inputs(fields):
    return (fields["cell"],) if fields.get("offsets") is None else (fields["cell"], fields["offsets"])


def _strain(fields, forces, inputs, gradients):
    # A common right deformation R → R(I + ε) acts on all three row arrays.
    virial = -(fields["Ra"].T @ forces)
    for value, grad in zip(inputs, gradients, strict=True):
        if grad is not None:
            virial = virial + value.reshape(-1, 3).T @ grad.reshape(-1, 3)
    return virial / torch.linalg.det(fields["cell"].reshape(3, 3)).abs()


def _stress(fields, out, training):
    """Separate reverse pass for a model that already returned its forces."""
    if out["E"].numel() != 1 or out["Fa"].shape != fields["Ra"].shape:
        raise ValueError("stress requires one energy and one force vector per atom")
    inputs = _lattice_inputs(fields)
    gradients = (None,) * len(inputs)
    if out["E"].requires_grad:
        gradients = torch.autograd.grad(
            out["E"].sum(), inputs, retain_graph=training, create_graph=training, allow_unused=True
        )
    return _strain(fields, out["Fa"], inputs, gradients)


def _stress_output(model, fields):
    """Run on prepared independent leaves, with a shared VJP when possible."""
    from ..layers.gradient import _terminal_force

    force = _terminal_force(model)
    x = fields["Ra"]
    stress = None

    def joint(data):
        nonlocal stress
        energy = data["E"]
        if (data.get("Ra") is not x or energy.ndim > 1 or energy.numel() != 1
                or not energy.requires_grad):
            return force(data)
        inputs = _lattice_inputs(fields)
        dx, *gradients = torch.autograd.grad(
            energy.sum(), (x, *inputs), create_graph=model.training, allow_unused=True,
        )
        forces = -dx if dx is not None else torch.zeros_like(x)
        stress = _strain(fields, forces, inputs, gradients)
        return dict(data, Fa=forces)

    if force is None or torch.is_autocast_enabled(x.device.type):
        out = model(fields)
    else:
        out = model(fields, _readout=(force, len(model.post_sequence) - 1, joint, "stress"))
    if stress is None:
        stress = _stress(fields, out, model.training)
    return dict(out, stress=stress)


def energy_forces_stress(model, batch):
    """Return the ordinary outputs plus the right-strain derivative per volume.

    Supply one fully periodic structure with Cartesian row coordinates, a
    nonsingular cell and, if used, Cartesian image offsets. These inputs are
    treated as independent variables, even if offsets came from the cell.
    The caller owns the neighbor list. Stress is the full 3×3 derivative in
    energy per input volume, positive for tension. Set the model to training
    mode to differentiate a loss through the forces and stress.
    """
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        raise ValueError("Computing stress needs autograd enabled.")
    _validate_stress_batch(batch)
    fields = dict(batch)
    for key in ("Ra", "cell", "offsets"):
        if fields.get(key) is not None:
            fields[key] = fields[key].detach().requires_grad_()
    return _stress_output(model, fields)
