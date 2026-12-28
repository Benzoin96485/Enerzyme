from collections.abc import Mapping

import torch
from torch import Tensor
from torch.autograd import grad
from ._base_layer import BaseFFCore, BaseFFLayer
from .reduce import ShallowEnsembleReduceLayer


def energy_force_outputs(out, positions, counts=None, *, segment=None):
    """Reject missing or partial outputs before tracing or computing error norms."""
    from ..mp.ops.scatter import batch_size_from_counts

    if not isinstance(out, Mapping) or not all(
            torch.is_tensor(out.get(k)) and out[k].is_floating_point() for k in ("E", "Fa")):
        raise ValueError("Expected E and Fa tensor predictions with floating-point energy and force outputs.")
    e, f = out["E"], out["Fa"]
    structures = batch_size_from_counts(counts)
    if structures is None:
        # A scalar N can be the total atom count of a packed batch.
        # A vector of counts avoids reading segment IDs on the device.
        structures = int(segment.max()) + 1 if segment is not None and len(segment) else 1
    single = f.shape == positions and (e.shape in ((structures,), (structures, 1))
                                       or (structures == 1 and e.ndim == 0))
    ensemble = (e.ndim == 2 and e.shape[0] == structures and e.shape[1]
                and f.shape == (*positions, e.shape[1]))
    if not structures or not f.numel() or not (single or ensemble):
        raise ValueError("Expected one molecular energy and one force vector per atom per member.")
    return e, f


def _terminal_force(model, trailing=0):
    """A canonical force with no observable callback or custom readout."""
    from ..mp.nn.guards import can_inline

    if (not isinstance(model, BaseFFCore) or not can_inline(model)
            or type(model).__call__ is not BaseFFCore.__call__
            or getattr(model.forward, "__func__", None) is not BaseFFCore.forward
            or getattr(model._run_layers, "__func__", None) is not BaseFFCore._run_layers
            or getattr(model._execute_layers, "__func__", None) is not BaseFFCore._execute_layers
            or len(model.post_sequence) <= trailing):
        return None
    layer = model.post_sequence[-1 - trailing]
    if (type(layer) is not ForceLayer or not can_inline(layer)
            or layer.training != model.training or layer.train_only or layer.eval_only
            or (layer.test_only and not model.test_mode) or (layer.test_exclude and model.test_mode)
            or any(k != v for k, v in layer._name_mapping.items())
            or any(k in vars(layer) for k in ("get_output", "get_Fa", "_forward", "_neg_coordinate_grad",
                                             "_coordinate_vjp", "reduce_mean_force"))):
        return None
    return layer


def single_force_output(model, net_input):
    """Consume a terminal energy derivative for inference with no later backward.

    A regular model call keeps the energy graph for later differentiation.
    Here the last force computation may release saved activations as it
    traverses the graph. Call the model again for any further derivatives.
    """
    if (torch.compiler.is_compiling() or model.training or not torch.is_grad_enabled()
            or type(net_input) is not dict):
        return model(net_input)
    from .compiled_grad import has_module_hooks

    force = _terminal_force(model)
    # Observers of earlier layers may keep an energy for another derivative.
    if force is None or has_module_hooks(model):
        return model(net_input)

    def finish(data):
        # A custom Core can change the output mapping or append another head.
        if model.training or _terminal_force(model) is not force:
            return NotImplemented
        energy, positions = data["E"], data["Ra"]
        if (energy.ndim > 1 or not energy.requires_grad
                or torch.is_autocast_enabled(positions.device.type)):
            return force(data)
        forces = force._coordinate_vjp(energy.sum(), positions, retain_graph=False)
        return dict(data, E=energy.detach(), Fa=forces)

    return model(net_input, _readout=(force, len(model.post_sequence) - 1, finish, "single"))


def observed_force_output(model, fields, *, consume=None):
    """Match the force request in detached E/F probes, timers and their controls.

    Both sides of an MD kernel comparison request the same one-shot
    derivative. The kernel switch alone does not change model.forward.
    Keep member outputs for diagnostics, including ensemble checks.
    """
    if consume is None:
        from ..mp.nn.md_kernels import md_kernel_settings

        consume = md_kernel_settings()["enabled"] is not None
    if consume:
        return single_force_output(model, fields)
    return model(fields)


def molecular_dynamics_output(model, net_input, *, mean_forces):
    """Compute only the force statistics consumed by an ordinary ASE request.

    xPaiNN can stream its embedding and messages for ASE. For an ensemble,
    combine only a terminal canonical force/mean pair so custom consumers can
    still observe the individual forces.
    """
    if mean_forces and getattr(model, "architecture", None) == "xpainn":
        from ..presets.xpainn import XPaiNNCore
        if type(model) is XPaiNNCore:
            output = model.ase_energy_forces(net_input)
            if output is not None:
                return output
    if not mean_forces or not isinstance(model, BaseFFCore) or model.training:
        return model(net_input)
    force = _terminal_force(model, trailing=1)
    if force is None:
        return single_force_output(model, net_input)
    from ..mp.nn.guards import can_inline

    reduce = model.post_sequence[-1]
    if (type(reduce) is not ShallowEnsembleReduceLayer or "Fa" not in reduce.reduce_mean
            or not can_inline(reduce) or reduce.training or reduce.train_only
            or (reduce.test_only and not model.test_mode) or (reduce.test_exclude and model.test_mode)
            or any(k != v for k, v in reduce._name_mapping.items())
            or "get_output" in vars(reduce) or "_forward" in vars(reduce)):
        return model(net_input)

    def mean(data):
        return force.reduce_mean_force(data, reduce)

    return model(net_input, _readout=(force, len(model.post_sequence) - 2, mean, "mean"))


class ForceLayer(BaseFFLayer):
    def __init__(self) -> None:
        super().__init__(input_fields={"E", "Ra"}, output_fields={"Fa"})

    def get_Fa(self, E: Tensor, Ra: Tensor) -> Tensor:
        # A position-independent energy (an isolated atom whose head is only a
        # species baseline) has no ``Ra`` in the graph. The force is zero.
        if E.dim() > 1:
            columns = [
                self._neg_coordinate_grad(torch.sum(E[:, i]), Ra)
                for i in range(E.shape[-1])
            ]
            return torch.stack(columns, dim=-1)
        return self._neg_coordinate_grad(torch.sum(E), Ra)

    def reduce_mean_force(self, net_input, reducer):
        energy = net_input["E"]
        if energy.ndim != 2 or energy.shape[-1] <= 1:
            return reducer(self(net_input))
        # Differentiate the mean once. Keep the original ensemble energies in
        # the output dictionary so energy statistics remain well-defined.
        result = self._forward(net_input, extra_inputs={"E": energy.mean(-1, keepdim=True)})
        return reducer._forward(result, extra_inputs={"mean_force_only": True})

    def _neg_coordinate_grad(self, energy: Tensor, Ra: Tensor) -> Tensor:
        if not self.training and not energy.requires_grad and torch.is_grad_enabled():
            return torch.zeros_like(Ra)
        # A force is a backward pass nested in the model's forward call.
        # Ambient autocast can otherwise downcast even the backward of a
        # deliberately FP32 projection. Keep the dtypes saved by the forward.
        if torch.is_autocast_enabled(Ra.device.type):
            with torch.autocast(Ra.device.type, enabled=False):
                return self._coordinate_vjp(energy, Ra)
        return self._coordinate_vjp(energy, Ra)

    def _coordinate_vjp(self, energy: Tensor, Ra: Tensor, retain_graph: bool = True) -> Tensor:
        coordinate_grad = grad(
            energy,
            Ra,
            retain_graph=retain_graph,
            create_graph=self.training,
            allow_unused=True,
        )[0]
        if coordinate_grad is None:
            return torch.zeros_like(Ra)
        return -coordinate_grad

class EnergyVarianceGradientLayer(BaseFFLayer):
    def __init__(self) -> None:
        super().__init__(input_fields={"E_var", "Ra"}, output_fields={"E_var_grad"})

    def get_E_var_grad(self, E_var: Tensor, Ra: Tensor) -> Tensor:
        return grad(torch.sum(E_var), Ra, retain_graph=True, create_graph=self.training)[0]
