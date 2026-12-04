from unittest.mock import patch

import pytest
import torch

from enerzyme.models.layers import BaseFFCore, BaseFFLayer, ForceLayer, ShallowEnsembleReduceLayer
from enerzyme.models.layers.gradient import molecular_dynamics_output


class Ensemble(BaseFFCore):
    def __init__(self, isolated=False):
        super().__init__(input_fields={"Ra"}, output_fields={"E"})
        self.weights = torch.nn.Parameter(torch.tensor([0.5, 2., -3., 1.], dtype=torch.float64))
        self.isolated = isolated
        self.build([ForceLayer(), ShallowEnsembleReduceLayer(
            reduce_mean=["Fa", "E"], var=["Fa", "E"], std=["Fa"]
        )])

    def build(self, layers):
        self.post_sequence.extend(layers)

    def get_output(self, Ra):
        values = self.weights if self.isolated else self.weights * Ra.square().sum()
        return {"E": values.unsqueeze(0)}


class ForceVarianceConsumer(BaseFFLayer):
    def __init__(self):
        super().__init__(input_fields={"Fa_var"}, output_fields={"Fa_bias"})

    def get_Fa_bias(self, Fa_var):
        return Fa_var.sqrt()


def evaluate(model, inputs, mean_forces):
    with patch("enerzyme.models.layers.gradient.grad", wraps=torch.autograd.grad) as grad:
        out = molecular_dynamics_output(model, inputs, mean_forces=mean_forces)
        return out, grad.call_count


@pytest.mark.parametrize("isolated", [False, True])
def test_mean_force_matches_member_forces_with_one_backward(isolated):
    model = Ensemble(isolated=isolated).eval()
    inputs = {"Ra": torch.ones(3, 3, dtype=torch.float64, requires_grad=True)}
    ref, n_ref = evaluate(model, inputs, False)
    result, n = evaluate(model, inputs, True)
    assert (n_ref, n) == (4, 1)
    assert set(result) == set(ref) - {"Fa_var", "Fa_std"}
    for key in ("E", "Fa", "E_var"):
        torch.testing.assert_close(result[key], ref[key])
    if isolated:
        assert torch.count_nonzero(result["Fa"]) == 0
    # A plain call sharing the model still returns every requested statistic.
    out = model(inputs)
    torch.testing.assert_close(out["Fa_var"], ref["Fa_var"])


def test_mean_force_only_applies_to_reduced_output_with_no_other_consumers():
    model = Ensemble().eval()
    inputs = {"Ra": torch.ones(2, 3, dtype=torch.float64, requires_grad=True)}
    model.post_sequence.append(ForceVarianceConsumer())
    result, n = evaluate(model, inputs, True)
    assert n == 4
    torch.testing.assert_close(result["Fa_bias"], result["Fa_var"].sqrt())
    model.post_sequence = model.post_sequence[:1]
    result, n = evaluate(model, inputs, True)
    assert n == 4 and result["Fa"].shape == (2, 3, 4)


def test_training_preserves_all_force_derivatives():
    model = Ensemble().train()
    inputs = {"Ra": torch.ones(2, 3, dtype=torch.float64, requires_grad=True)}
    result, n = evaluate(model, inputs, True)
    assert n == 4
    loss = result["Fa"].square().sum() + result["Fa_var"].sum()
    loss.backward()
    assert torch.isfinite(model.weights.grad).all()


def test_live_force_hook_observes_and_can_change_each_member():
    model = Ensemble().eval()
    inputs = {"Ra": torch.ones(2, 3, dtype=torch.float64, requires_grad=True)}
    called = []

    def correct_first_member(module, args, output):
        called.append(output["Fa"].shape)
        forces = output["Fa"].clone()
        forces[..., 0] *= 2
        return {**output, "Fa": forces}

    with model.post_sequence[0].register_forward_hook(correct_first_member):
        ref, _ = evaluate(model, inputs, False)
        result, n = evaluate(model, inputs, True)
    assert n == 4 and called == [(2, 3, 4)] * 2
    torch.testing.assert_close(result["Fa"], ref["Fa"])
    torch.testing.assert_close(result["Fa_var"], ref["Fa_var"])
