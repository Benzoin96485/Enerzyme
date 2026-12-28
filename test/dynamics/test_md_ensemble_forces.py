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


class ScalarPotential(Ensemble):
    def __init__(self, isolated=False):
        super().__init__(isolated)
        del self.post_sequence[-1]

    def get_output(self, Ra):
        return {"E": self.weights.sum().reshape(1) if self.isolated else self.weights[0] * Ra.square().sum(-1)}


@pytest.mark.parametrize("isolated", [False, True])
def test_final_coordinate_derivative_can_release_the_energy_graph(isolated):
    model = ScalarPotential(isolated).eval()
    x = torch.arange(6, dtype=torch.double).view(2, 3).requires_grad_()
    with patch("enerzyme.models.layers.gradient.grad", wraps=torch.autograd.grad) as grad:
        result = molecular_dynamics_output(model, {"Ra": x}, mean_forces=True)
    assert grad.call_count == 1 and grad.call_args.kwargs["retain_graph"] is False
    assert not result["E"].requires_grad and not result["Fa"].requires_grad
    ordinary = model({"Ra": x})
    torch.testing.assert_close(result["E"], ordinary["E"])
    torch.testing.assert_close(result["Fa"], ordinary["Fa"])
    # Ordinary calls, even in eval mode, still support a subsequent VJP.
    assert torch.isfinite(torch.autograd.grad(ordinary["E"].sum(), model.weights)[0]).all()


@pytest.mark.parametrize("kernels", [None, False, True])
def test_both_md_controls_consume_the_same_terminal_derivative(kernels):
    from contextlib import nullcontext

    from enerzyme.certification.controls import _pose
    from enerzyme.diagnostics.harness import force_step
    from enerzyme.models.mp.calibration import _force_step
    from enerzyme.models.mp.nn.md_kernels import md_inference_kernels

    model = ScalarPotential().eval().requires_grad_(False)
    x = torch.ones((1, 3), dtype=torch.double, requires_grad=True)
    fields = {"Ra": x}
    with md_inference_kernels(kernels) if kernels is not None else nullcontext():
        ordinary = model(fields.copy())
        with patch("enerzyme.models.layers.gradient.grad", wraps=torch.autograd.grad) as grad:
            result = _force_step(model, fields.copy(), False)
            force_step(model, fields.copy())
            _pose(model, fields.copy(), torch.eye(3, dtype=x.dtype), stress=False)
        assert [call.kwargs["retain_graph"] for call in grad.call_args_list] == [kernels is None] * 3
        for key in ("E", "Fa"):
            torch.testing.assert_close(result[key], ordinary[key])
        assert result["E"].requires_grad == (kernels is None)
        torch.testing.assert_close(torch.autograd.grad(ordinary["E"].sum(), x)[0], -ordinary["Fa"])
        # Captured replay can request a single derivative without a kernel context.
        with patch("enerzyme.models.layers.gradient.grad", wraps=torch.autograd.grad) as grad:
            force_step(model, fields.copy(), consume=True)
        assert not grad.call_args.kwargs["retain_graph"]


def test_final_coordinate_derivative_preserves_observers_and_training():
    model = ScalarPotential().eval()
    x = torch.linspace(.2, .7, 6, dtype=torch.double).reshape(2, 3).requires_grad_()
    inputs = {"Ra": x}
    ordinary, _ = evaluate(model, inputs, False)
    assert ordinary["E"].requires_grad
    with model.post_sequence[-1].register_forward_hook(
        lambda mod, args, out: dict(out, Fa=out["Fa"] + 1)
    ):
        observed, _ = evaluate(model, inputs, True)
        torch.testing.assert_close(observed["Fa"], ordinary["Fa"] + 1)
    with torch.autocast("cpu"):
        autocast, _ = evaluate(model, inputs, True)
        assert autocast["E"].requires_grad
    trained, _ = evaluate(model.train(), inputs, True)
    assert trained["Fa"].requires_grad
    (trained["E"].sum() + trained["Fa"].square().sum()).backward()
    assert model.weights.grad[0] > 0


def test_ase_preserves_derivatives_seen_by_an_earlier_energy_hook():
    from ase import Atoms
    from ase.units import Hartree

    from enerzyme.models.ff import build_model
    from enerzyme.tasks.calculator import ASECalculator

    model = build_model("schnet", verbose=0).double().eval()
    atoms = Atoms("H2", positions=[[0., 0., 0.], [.74, 0., 0.]])
    atoms.calc = ASECalculator(model=model, device=torch.device("cpu"), dtype=torch.double,
                               Hartree_in_E=Hartree, use_fused_kernels=False)
    observed = []

    def record(layer, args, out):
        observed.append((out["E"], out["Ra"]))

    with model.post_sequence[-2].register_forward_hook(record):
        forces = torch.as_tensor(atoms.get_forces())
    (energy, positions), = observed
    torch.testing.assert_close(forces, -torch.autograd.grad(energy.sum(), positions)[0])


@pytest.mark.parametrize("append", [False, True])
def test_single_force_rechecks_the_live_readout_after_the_core(append):
    class Scale(BaseFFLayer):
        def __init__(self):
            super().__init__(input_fields={"Fa"}, output_fields={"Fa"})

        def get_Fa(self, Fa):
            return 2 * Fa

    class Changed(ScalarPotential):
        def get_output(self, Ra):
            if append:
                self.post_sequence.append(Scale().eval())
            else:
                self.post_sequence[-1].reset_field_name(E="other")
            return super().get_output(Ra)

    x = torch.ones(2, 3, dtype=torch.double, requires_grad=True)
    inputs = {"Ra": x, "other": 3 * x.square().sum().view(1)}
    expected = Changed().eval()(inputs)
    actual = molecular_dynamics_output(Changed().eval(), inputs, mean_forces=True)
    torch.testing.assert_close(actual["Fa"], expected["Fa"])


def test_single_force_preserves_a_custom_call_signature():
    class Wrapped(ScalarPotential):
        def __call__(self, inputs):
            return super().__call__(inputs)

    inputs = {"Ra": torch.ones(2, 3, dtype=torch.double, requires_grad=True)}
    model = Wrapped().eval()
    actual = molecular_dynamics_output(model, inputs, mean_forces=True)
    torch.testing.assert_close(actual["Fa"], model(inputs)["Fa"])
