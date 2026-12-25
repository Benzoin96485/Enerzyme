import torch
from torch import Tensor
from torch.autograd import grad
from ._base_layer import BaseFFCore, BaseFFLayer
from .reduce import ShallowEnsembleReduceLayer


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
    if (not mean_forces or not isinstance(model, BaseFFCore) or model.training
            or getattr(model.forward, "__func__", None) is not BaseFFCore.forward
            or getattr(model, "_compiled_call_impl", None) is not None
            or model._forward_hooks or model._forward_pre_hooks
            or getattr(model._run_layers, "__func__", None) is not BaseFFCore._run_layers
            or len(model.post_sequence) < 2):
        return model(net_input)
    force, reduce = model.post_sequence[-2], model.post_sequence[-1]
    if (type(force) is not ForceLayer or type(reduce) is not ShallowEnsembleReduceLayer
            or "Fa" not in reduce.reduce_mean):
        return model(net_input)
    from .compiled_grad import has_force_hooks
    if has_force_hooks(model):
        return model(net_input)
    for layer in (force, reduce):
        if (layer.training or layer.train_only
                or (layer.test_only and not model.test_mode)
                or (layer.test_exclude and model.test_mode)
                or any(k != v for k, v in layer._name_mapping.items())
                or "forward" in layer.__dict__ or "get_output" in layer.__dict__
                or layer._forward_hooks or layer._forward_pre_hooks
                or layer._backward_hooks or layer._backward_pre_hooks):
            return model(net_input)
    return model(net_input, _ase_force=force)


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

    def _coordinate_vjp(self, energy: Tensor, Ra: Tensor) -> Tensor:
        coordinate_grad = grad(
            energy,
            Ra,
            retain_graph=True,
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
