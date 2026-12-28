"""Periodic strain and force losses share one reverse pass on ordinary heads."""

from pathlib import Path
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

    net = _periodic_recipe(name, "cuda", torch.float32)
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


def _periodic_recipe(name, device, dtype):
    if name == "harmonic_sum":
        # An edge-derived scalar fed through a node gather can carry
        # padding into every physical receiver before any block runs.
        spec = dict(schema=2, channels=12, num_rbf=6, cutoff=5., edge_convention="receiver_i", vectors=False,
                    sphc=dict(degrees=[1, 2, 3], edge_sign=-1, init="weighted_sum"),
                    blocks=dict(exchange=dict(ops=[
                        ["a", "sphc_invariants", "chi"], ["b", "linear", "a", "C"],
                        ["h", "add", "x", "b"], ["s", "sender", "h"], ["m", "mul", "s", "window"],
                        ["z1", "sum_receiver", "m"], ["out", "add", "h", "z1"],
                    ], returns=dict(x="out", chi="chi"))), schedule=["exchange"])
        net = load_model(spec, init_seed=91, device=device, dtype=dtype)
    elif name == "mean_seed":
        from functools import partial

        from enerzyme.models.equiformer_v3 import input_block

        # Bind the alternative reducer at construction. Changing the
        # aggregation on a previously bound model must invalidate it.
        with patch.object(input_block, "Aggregate", partial(input_block.Aggregate, mode="mean")):
            net = load_model("equiformer_v3", init_seed=31, block_backend="recipe", device=device, dtype=dtype)
        assert net.embed.degree.aggregate.mode == "mean"
    elif name.endswith(".yaml"):
        net = load_model(Path(__file__).resolve().parents[2] / "enerzyme/config" / name,
                         init_seed=31, device=device, dtype=dtype)
    else:
        net = load_model(name, init_seed=31, block_backend="recipe", device=device, dtype=dtype)
    return compile_layers(net.eval().requires_grad_(False))


@pytest.mark.parametrize("name", ["painn", "equflashv2", "recipes/sparse_attention.yaml",
                                  "recipes/cluster_correlation.yaml", "equiformer_v3"])
def test_periodic_self_images_have_a_virial_without_a_net_force(name):
    from dataclasses import replace
    from enerzyme.models.mp.recipe.receivers import MaskedReceivers

    net = _periodic_recipe(name, "cpu", torch.double)
    cell = torch.tensor([[3.91, .25, -.31], [.13, 4.11, -.27], [.36, -.21, 4.23]], dtype=torch.double)
    images = torch.cat((cell, -cell))
    ids = torch.zeros(6, dtype=torch.long)
    data = dict(Ra=cell.new_tensor([[.83, .56, .17]]), Za=ids.new_tensor([14]), cell=cell, pbc=True,
                idx_i=ids, idx_j=ids, offsets=images, N=[1], batch_seg=ids[:1])

    # Differentiate all nine deformations independently of the force head.
    h = 2e-5

    def energy(strain):
        warped = {k: data[k] + data[k] @ strain for k in ("Ra", "cell", "offsets")}
        return energy_forces_stress(net, dict(data, **warped))["E"].item()

    basis = torch.eye(9, dtype=cell.dtype).reshape(9, 3, 3)
    delta = cell.new_tensor([energy(h * e) - energy(-h * e) for e in basis])
    expected = delta.view(3, 3) / (2 * h * cell.det().abs())

    schedule = MaskedReceivers(net)
    net.layer_plan = replace(net.layer_plan, receiver_plan=schedule, projections=(),
                             projection_fields=(), boundary_projection=False)
    schedule.active = torch.arange(17) < 6
    padded = dict(data, idx_i=ids.new_zeros(17), idx_j=ids.new_zeros(17), offsets=images.repeat(3, 1)[:17])
    actual = energy_forces_stress(net, padded)
    assert schedule.calls == schedule.expected
    assert actual["Fa"].abs().max() < 1e-14 and expected.abs().max() > 1e-10
    torch.testing.assert_close(actual["stress"], expected, atol=1e-8, rtol=1e-5)


@pytest.mark.parametrize("name", ["escn", "equiformer_v2", "equiformer_v3", "esen"])
def test_bound_spherical_receiver_tiles_keep_global_gathers(name):
    from enerzyme.models.mp.fusion import FusionPolicy
    from enerzyme.models.mp.recipe import analyze_rewrites

    net = _periodic_recipe(name, "cpu", torch.double)
    data = batch()
    expected = energy_forces_stress(net, data)
    compile_layers(net, policy=FusionPolicy(receiver_tile_edges=2))
    assert analyze_rewrites(net, layers=net.layer_plan)["status"] == "certified"
    for _, region in net.layer_plan.receiver_plan.regions:
        assert "read_i" in region.body.fields
    actual = energy_forces_stress(net, data)
    for key in ("E", "Fa", "stress"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-9, atol=1e-10)


def test_bound_spherical_masks_reject_overridden_degree_reduction():
    from enerzyme.models.mp.recipe.receivers import MaskedReceivers

    net = _periodic_recipe("equiformer_v3", "cpu", torch.double)
    net.embed.degree.aggregate.reduce = lambda *args: None
    with pytest.raises(ValueError, match="spherical embedding"):
        MaskedReceivers(net)
    del net.embed.degree.aggregate.reduce
    net.embed.degree.aggregate.mode = "mean"
    with pytest.raises(ValueError, match="settings changed"):
        MaskedReceivers(net)


@pytest.mark.parametrize("name", [
    "painn", "equflashv2", "recipe_equiformer_v3.yaml", "harmonic_sum",
    "escn", "equiformer_v2", "equiformer_v3", "esen", "mean_seed",
])
def test_masked_periodic_virial_is_independent_of_padding(name):
    from dataclasses import replace
    from enerzyme.models.mp.recipe.receivers import MaskedReceivers

    net = _periodic_recipe(name, "cpu", torch.double)
    first = batch()
    expected = energy_forces_stress(net, first)
    schedule = MaskedReceivers(net)
    net.layer_plan = replace(net.layer_plan, receiver_plan=schedule, projections=(),
                             projection_fields=(), boundary_projection=False)
    ids = torch.tensor([2, 0, 1, 2, 3, 1, 4, 5])
    schedule.active = torch.tensor([False, True, True, True, True, False, True, True])
    padded = dict(first, **{k: first[k][ids] for k in ("offsets", "idx_i", "idx_j")})
    actual = energy_forces_stress(net, padded)
    assert schedule.calls == schedule.expected
    for key in ("E", "Fa", "stress"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-9, atol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("name", [
    "painn", "equflashv2", "recipe_equiformer_v3.yaml", "harmonic_sum",
    "escn", "equiformer_v2", "equiformer_v3", "esen",
])
def test_periodic_capacity_survives_image_changes_and_retries(name):
    from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
    from enerzyme.models.mp.replay import PeriodicStressReplay

    net = _periodic_recipe(name, "cuda", torch.float32)
    first = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in batch("cuda").items()}
    keys = ("Ra", "idx_i", "idx_j", "offsets", "cell")

    def check(data, hit):
        old = replay.hits, replay.misses
        expected = energy_forces_stress(net, data)
        got = replay(*(data[key] for key in keys))
        assert (replay.hits, replay.misses) == (old[0] + hit, old[1] + (not hit))
        torch.testing.assert_close(got, tuple(expected[k] for k in ("E", "Fa", "stress")), atol=5e-5, rtol=2e-4)

    with md_inference_kernels():
        replay = PeriodicStressReplay(net, first, edge_capacity=7)
        check(first, True)
        malformed = dict(first, offsets=first["offsets"].clone())
        malformed["offsets"][-1, 0] = float("nan")
        with pytest.raises(ValueError, match="stress calibration"):
            replay(*(malformed[key] for key in keys))
        small = dict(first, **{k: first[k][:4] for k in ("offsets", "idx_i", "idx_j")})
        check(small, True)
        shifted = dict(first, offsets=first["offsets"].clone())
        shifted["offsets"][:2] = 20.
        check(shifted, True)
        check(dict(first, **{k: first[k].repeat((2, 1) if k == "offsets" else 2)
                              for k in ("idx_i", "idx_j", "offsets")}), False)
        check(dict(first, Ra=first["Ra"] * .94, cell=first["cell"] * .94, offsets=first["offsets"] * .94), True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("name", ["painn", "equflashv2", "equiformer_v3"])
def test_packed_short_range_rows_change_order_and_overflow_inside_capacity(name):
    from enerzyme.models.mp.replay import PeriodicStressReplay

    net = _periodic_recipe(name, "cuda", torch.double)
    first = batch("cuda")
    keys = ("Ra", "idx_i", "idx_j", "offsets", "cell")
    if name == "painn":
        for bound in (False, 0, 1, 9, 6.5):
            with pytest.raises(ValueError, match="active_capacity"):
                PeriodicStressReplay(net, first, edge_capacity=8, active_capacity=bound)
        with pytest.raises(ValueError, match="active_capacity"):
            PeriodicStressReplay(net, first, active_capacity=6)
    replay = PeriodicStressReplay(net, first, edge_capacity=8, active_capacity=6)
    # Rearrange the active subset, change images, exceed the inner bound
    # with valid pairs and recover without recapturing.
    for count, masked, hit in ((8, [0, 4], True), (8, [1, 3, 5], True), (7, [], False), (4, [], True)):
        ids = torch.arange(count, device="cuda").flip(0) % 6
        data = dict(first, **{k: first[k][ids] for k in ("idx_i", "idx_j", "offsets")})
        if masked:
            data["offsets"][masked] += 3 * first["cell"][0]
        expected = energy_forces_stress(net, data)
        old = replay.hits, replay.misses
        got = replay(*(data[key] for key in keys))
        assert (replay.hits, replay.misses) == (old[0] + hit, old[1] + (not hit))
        torch.testing.assert_close(got, tuple(expected[k] for k in ("E", "Fa", "stress")), rtol=1e-8, atol=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_periodic_readonly_sharing_guards_both_hits_and_retries():
    from enerzyme.models.mp.replay import PeriodicStressReplay

    model = _periodic_recipe("painn", "cuda", torch.double)
    fields = batch("cuda")
    shared = PeriodicStressReplay(model, fields, share_frozen_weights=True)
    private = PeriodicStressReplay(model, fields)
    args = tuple(fields[k] for k in ("Ra", "idx_i", "idx_j", "offsets", "cell"))
    value = private(*args)
    torch.testing.assert_close(shared(*args), value)
    short = (args[0], *(x[:4] for x in args[1:4]), args[-1])
    torch.testing.assert_close(shared(*short), private(*short))
    assert (shared.hits, shared.misses) == (1, 1)

    next(model.parameters()).zero_()
    for query in (args, short):
        with pytest.raises(ValueError, match="Shared frozen weights"):
            shared(*query)
    assert (shared.hits, shared.misses) == (1, 1)
    torch.testing.assert_close(private(*args), value)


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
