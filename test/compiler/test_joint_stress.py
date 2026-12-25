"""Periodic strain and force losses share one reverse pass on ordinary heads."""

from unittest.mock import patch

import pytest
import torch

from enerzyme.certification import load_model
from enerzyme.models.layers import BaseFFCore, ForceLayer
from enerzyme.models.layers import gradient as heads
from enerzyme.models.mp.calibration import _step_fields, _stress
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.stress import energy_forces_stress

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]


def batch(device="cpu"):
    cell = torch.tensor([[7., .25, -.4], [.3, 7.2, .15], [0., -.2, 8.]], dtype=torch.double, device=device)
    i = torch.tensor([0, 1, 0, 2, 1, 2], device=device)
    pos = cell.new_tensor([[6.2, .3, .1], [.1, .6, .35], [.4, .05, .7]])
    images = cell.new_tensor([[1., 0, 0], [-1., 0, 0]] * 2 + [[0., 0, 0]] * 2)
    return dict(Ra=pos, Za=i.new_tensor([6, 8, 1]), idx_i=i, idx_j=i.new_tensor([1, 0, 2, 0, 2, 1]),
                N=[3], cell=cell, pbc=True, batch_seg=i.new_zeros(3), offsets=images @ cell)


def separate(net, data):
    fields = _step_fields(data, True)
    out = net(fields)
    return dict(out, stress=_stress(fields, out, net.training))


def backward(net, output):
    net.zero_grad(set_to_none=True)
    sum(output[k].square().mean() for k in ("E", "Fa", "stress")).backward()
    return {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["schnet", "painn"])
@pytest.mark.parametrize("bound", [True, False])
def test_fused_stress_and_parameter_derivatives(name, bound, device):
    data = batch(device)
    net = load_model(name, init_seed=91, dtype=torch.double, device=device,
                     block_backend="recipe" if bound else "native")
    if bound:
        compile_layers(net)
    for training in (False, True):
        net.train(training).requires_grad_(training)
        ref = separate(net, data)
        if training:
            expected = backward(net, ref)
        with (patch.object(heads, "grad", wraps=heads.grad) as coord,
              patch.object(torch.autograd, "grad", wraps=torch.autograd.grad) as joint):
            out = energy_forces_stress(net, data)
        assert joint.call_count == 1 and len(joint.call_args.args[1]) == 3
        coord.assert_not_called()
        for key in ("E", "Fa", "stress"):
            torch.testing.assert_close(out[key], ref[key], rtol=1e-9, atol=1e-10)
        if training:
            torch.testing.assert_close(backward(net, out), expected, rtol=1e-8, atol=1e-9)
    assert not any(data[key].requires_grad for key in ("Ra", "cell", "offsets"))


class CellPotential(BaseFFCore):
    def __init__(self):
        super().__init__(input_fields={"Ra", "cell", "offsets"}, output_fields={"E"})
        self.build([ForceLayer()])

    def build(self, layers):
        self.post_sequence.extend(layers)

    def get_output(self, Ra, cell, offsets):
        vec = Ra[1] - Ra[0]
        if offsets is not None:
            vec = vec + offsets[0]
        return dict(E=(vec.square().sum() + .4 * cell.square().sum()).view(1))


@pytest.mark.parametrize("images", [False, True])
def test_strain_uses_all_independent_inputs_once(images):
    model = CellPotential().eval()
    data = batch()
    if images:
        data["cell"].requires_grad_()
        data["offsets"] = data["cell"][0].expand(6, 3)
    else:
        del data["offsets"]
    data["cell"] = data["cell"][None]
    stress = energy_forces_stress(model, data)["stress"]
    slope = torch.tensor([[.4, .6, .7], [.2, -.3, -.2], [0., .1, .7]], dtype=torch.double)

    def energy(t):
        deformation = torch.eye(3, dtype=torch.double) + t * slope
        inputs = {k: v @ deformation for k, v in data.items() if k in ("Ra", "cell", "offsets")}
        return model.get_output(**dict({"offsets": None}, **inputs))["E"].item()

    volume = torch.linalg.det(data["cell"][0]).abs()
    estimate = (energy(1e-5) - energy(-1e-5)) / 2e-5
    assert float((stress * slope).sum() * volume.detach()) == pytest.approx(estimate, abs=1e-8)


def test_stress_preserves_custom_force_and_hooks_and_rejects_partial_periodicity():
    model = CellPotential().eval()
    data = batch()
    force = model.post_sequence[-1]
    calls = []

    def modify(layer, args, result):
        calls.append(layer)
        return dict(result, Fa=result["Fa"] + .25)

    with force.register_forward_hook(modify):
        reference = separate(model, data)
        actual = energy_forces_stress(model, data)
        assert calls == [force, force]
        torch.testing.assert_close(actual, reference)
    with patch.object(force, "get_Fa", return_value=torch.zeros_like(data["Ra"])):
        assert not energy_forces_stress(model, data)["Fa"].count_nonzero()
    with pytest.raises(ValueError, match="fully periodic"):
        energy_forces_stress(model, dict(data, pbc=[1, 0, 1]))
    with torch.no_grad(), pytest.raises(ValueError, match="autograd"):
        energy_forces_stress(model, data)


@pytest.mark.parametrize("change", [
    dict(N=[2]), dict(pbc=[1, 1]), dict(pbc=[1, 1, 2]), dict(batch_seg=[0, 0]),
    dict(cell=torch.eye(3, dtype=torch.double) * 1e200), dict(idx_j=[0]),
    dict(offsets=torch.full((6, 3), float("nan"), dtype=torch.double)),
])
def test_stress_rejects_inconsistent_single_cell_fields(change):
    with pytest.raises(ValueError, match="stress calibration"):
        energy_forces_stress(CellPotential().eval(), dict(batch(), **change))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("name", ["schnet", "equflashv2"])
def test_periodic_replay_tracks_cell_positions_offsets_and_fallback(name):
    from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
    from enerzyme.models.mp.replay import PeriodicStressReplay

    net = load_model(name, init_seed=31, block_backend="recipe", device="cuda", dtype=torch.float32)
    net = compile_layers(net.eval().requires_grad_(False))
    first = {k: x.float() if torch.is_tensor(x) and x.is_floating_point() else x for k, x in batch("cuda").items()}
    with md_inference_kernels():
        replay = PeriodicStressReplay(net, first)
        for scale, count in ((1., 6), (.93, 6), (1., 4), (1.04, 6)):
            graph = dict(first, Ra=first["Ra"] * scale, cell=first["cell"] * scale)
            for k in ("offsets", "idx_i", "idx_j"):
                graph[k] = graph[k][:count]
            graph["offsets"] = graph["offsets"] * scale
            expected = energy_forces_stress(net, graph)
            values = replay(*(graph[k] for k in ("Ra", "idx_i", "idx_j", "offsets", "cell")))
            torch.testing.assert_close(values, tuple(expected[k] for k in ("E", "Fa", "stress")),
                                       atol=5e-5, rtol=2e-4)
        assert replay.hits >= 2 and replay.misses >= 1
        with pytest.raises(ValueError, match="nonsingular"):
            replay(first["Ra"], first["idx_i"], first["idx_j"], first["offsets"], first["cell"] * 0)
        for key in ("Ra", "offsets"):
            invalid = dict(first)
            invalid[key] = first[key].clone()
            invalid[key][0, 0] = float("nan")
            with pytest.raises(ValueError, match="stress calibration"):
                replay(*(invalid[k] for k in ("Ra", "idx_i", "idx_j", "offsets", "cell")))
        replay(first["Ra"], first["idx_i"], first["idx_j"], first["offsets"], first["cell"])


@pytest.mark.parametrize("device", DEVICES)
def test_calibration_differentiates_supervised_stress_in_model_units(device):
    from enerzyme.models.mp.calibration import _step_timer

    net = load_model("schnet", device=device, init_seed=12, dtype=torch.double).train()
    fields = batch(device)
    out = separate(net, fields)
    weights = {"E": .2, "Fa": 1., "stress": .1}
    labels = {k: torch.arange(v.numel(), dtype=torch.double).reshape(v.shape) + .25
              for k, v in out.items() if k in weights}
    loss = sum(w * (out[k] - labels[k].to(device)).square().mean() for k, w in weights.items())
    loss.backward()
    expected = {k: p.grad.cpu().clone() for k, p in net.named_parameters() if p.grad is not None}
    labels["E"].requires_grad_()
    step = _step_timer(dict(fields, **labels), True, loss_weights=weights)
    _, _, (_, observed) = step(net)
    torch.testing.assert_close(observed, expected)
    assert labels["E"].grad is None
