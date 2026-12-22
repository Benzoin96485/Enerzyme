"""Endpoint-gated mixtures on a symmetry-preserving capped sphere graph."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from ..helpers.recipe_forces import fullgraph_forces
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config"


@torch.no_grad()
def _map(native, recipe):
    pairs = []

    def copy(src, dst):
        dst.load_state_dict(src.state_dict())
        for key, p in src.named_parameters():
            pairs.append((p, dst.get_parameter(key)))

    def mix(block, fn, prefix=""):
        copy(block.mixture, getattr(fn, "op_" + prefix + "gate"))
        for name in ("fc1", "fc2", "fc3"):
            if getattr(block, name) is not None:
                copy(getattr(block, name), getattr(fn, "op_" + prefix + name))

    for a, b in zip(native.pre_sequence[-2:], recipe.pre_sequence[-2:], strict=True):
        copy(a, b)
    fn = recipe.blocks[0].fn
    copy(native.embed.distance_map, fn.op_distance)
    copy(native.embed.init_fc1, fn.op_first)
    copy(native.embed.init_fc2, fn.op_second)
    mix(native.embed.init_mix, fn)
    for block, program in zip(native.blocks, recipe.blocks[1:-1], strict=True):
        m, fn = block.message, program.fn
        copy(m.spin, fn.op_spin)
        copy(m.dist1, fn.op_dist1)
        copy(m.dist2, fn.op_dist2)
        mix(m.mix_spin, fn, "sp_")
        mix(m.mix_out, fn)
    mix(native.head.mixture, recipe.blocks[-1].fn)
    copy(native.post_sequence, recipe.post_sequence)
    assert len(pairs) == len(set(native.parameters())) == len(set(recipe.parameters()))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


def _models(cap=40):
    layers, params = recipe_pipeline(CONFIG / "recipe_spinconv.yaml")
    spec = params["recipe"]
    _, defaults, preset = get_ff_core("spinconv")
    preset = deepcopy(preset)
    next(layer for layer in preset if layer["name"] == "Core")["params"]["max_num_neighbors"] = cap
    spec["spin_grid"]["max_neighbors"] = cap
    spec["blocks"]["pool"]["ops"][1][-1] = cap / 2 + 1
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(81)
        native = build("spinconv", preset, defaults).double()
        # Make endpoint orientation and species-dependent scale observable.
        with torch.no_grad():
            native.embed.pair_scale.gain.weight.uniform_(-0.2, 0.2)
            native.embed.pair_scale.offset.weight.uniform_(-0.1, 0.1)
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            variants.append((recipe, _map(native, recipe)))
        return native, variants


def _evaluate(model, batch, compiled=False):
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, batch) if compiled else forward(model, batch, torch.double, train=True)
    assert "scaled_rbf" not in out
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("atom_feature", "E", "Fa")}


@pytest.mark.parametrize("case", ("mixed", "capped", "empty"))
def test_spin_models(case):
    native, variants = _models(1 if case == "capped" else 40)
    batch = make_batch(random_molecules(107, [1] if case == "empty" else [5, 4, 1], density=0.12))
    if case == "capped":
        offsets = torch.zeros((len(batch["idx_i"]), 3), dtype=torch.double)
        offsets[0, 0] = 0.23
        batch["offsets"] = offsets
    expected = _evaluate(native, batch)
    for recipe, pairs in variants:
        actual = _evaluate(compile_layers(recipe), batch)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        for p, q in pairs:
            torch.testing.assert_close(q.grad, p.grad, atol=1e-9, rtol=1e-9)
    if case == "capped":
        torch.compiler.reset()
        try:
            result = _evaluate(recipe, batch, compiled=True)
            torch.testing.assert_close(result, expected, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                torch.testing.assert_close(q.grad, p.grad, atol=1e-9, rtol=1e-9)
        finally:
            torch.compiler.reset()


def test_scaled_basis_checkpoint_and_override():
    model = build("spinconv").double()
    state = model.state_dict()
    assert not any("pair_scale" in name for name, _ in model.embed.named_parameters())
    for old, (field, path) in model._legacy_radial_keys.items():
        state[old] = state.pop(f"pre_sequence.{model._direct_inputs[field]}.{path}")
    restored = build("spinconv").double()
    restored.load_state_dict(state, strict=True)
    torch.testing.assert_close(restored.state_dict(), model.state_dict())
    data = make_batch(random_molecules(107, [4], density=0.12))
    fields = model.pre_sequence(data)
    i, j = fields["idx_i_sr"], fields["idx_j_sr"]
    d = model.embed.pair_scale(fields["Dij_sr"], fields["Za"][j], fields["Za"][i])
    torch.testing.assert_close(fields["scaled_rbf"], torch.exp(
        model.embed.gaussian_coeff * (d[:, None] - model.embed.gaussian_center).square()
    ))
    reference = model.get_output(**fields)
    scaled = fields.pop("scaled_rbf")
    torch.testing.assert_close(model.get_output(**fields), reference)
    different = model.get_output(**fields, scaled_rbf=torch.zeros_like(scaled))
    assert not torch.equal(reference["atom_feature"], different["atom_feature"])


def test_spin_frames_follow_schedule(monkeypatch):
    from enerzyme.models.spinconv import geometry

    layers, params = recipe_pipeline(CONFIG / "recipe_spinconv.yaml")
    # Repeat a tied update and leave the seed and readout outside the frame count.
    params["recipe"]["schedule"].insert(-1, "third")
    model = build("recipe", layers, params).double()
    samples = []
    original = geometry.SpinProjectionRequest.for_step

    def record(request, edges, frames, index):
        samples.append((index, frames.receiver_sums.shape[0]))
        return original(request, edges, frames, index)

    monkeypatch.setattr(geometry, "_independent_frames", lambda _: True)
    monkeypatch.setattr(geometry.SpinProjectionRequest, "for_step", record)
    batch = make_batch(random_molecules(107, [4], density=0.12))
    forward(model, batch, torch.double, train=True)
    assert samples == [(i, 4) for i in range(4)]


@pytest.mark.parametrize("sizes", ([1], [5, 4, 1]))
def test_radial_experts_without_grid(sizes):
    layers, params = recipe_pipeline(CONFIG / "recipes" / "degree_normalized.yaml")
    a, b = [build("recipe", layers, dict(params, optimize=opt)).double() for opt in (False, True)]
    b.load_state_dict(a.state_dict())
    batch = make_batch(random_molecules(107, sizes, density=0.12))
    expected = _evaluate(a, batch)
    actual = _evaluate(compile_layers(b), batch)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    for name, parameter in a.named_parameters():
        torch.testing.assert_close(parameter.grad, b.get_parameter(name).grad, atol=1e-9, rtol=1e-9)


def test_spin_types():
    schema = json.loads((CONFIG / "recipes" / "recipe.schema.json").read_text())
    _, params = recipe_pipeline(CONFIG / "recipe_spinconv.yaml")
    spec = dict(params["recipe"], channels=32, num_rbf=512, cutoff=6.)
    pytest.importorskip("jsonschema").Draft202012Validator(schema).validate(spec)
    check_recipe(spec)
    spec["spin_grid"]["latitude"] = 1
    with pytest.raises(ValueError, match="latitude"):
        check_recipe(spec)
    spec["spin_grid"]["latitude"] = 6
    op = spec["blocks"]["update"]["ops"][0]["sequence"][0]
    op[-1]["group_channels"] = 5
    with pytest.raises(ValueError, match="group_channels"):
        check_recipe(spec)
    op[-1]["group_channels"] = 8
    spec["blocks"]["seed"]["ops"][5][-1]["experts"] = 7
    with pytest.raises(ValueError, match="expert_sum"):
        check_recipe(spec)
