"""Directed angular aggregation, reverse bonds and per-depth GemNet-T readouts."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch
from ..helpers.recipe_forces import fullgraph_forces

from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

RECIPE = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_gemnet.yaml"


def _copy_residual(copy, residual, fn, prefix):
    for k, layer in enumerate(residual.layers, 1):
        copy(layer.linear, getattr(fn, f"op_{prefix}{k}"))


def _copy_readout(copy, atom_update, fn, prefix="read"):
    copy(atom_update.dense_rbf.linear, getattr(fn, f"op_{prefix}_gate"))
    copy(atom_update.scale, getattr(fn, f"op_{prefix}_scale"))
    copy(atom_update.dense.linear, getattr(fn, f"op_{prefix}_dense"))
    _copy_residual(copy, atom_update.residuals[0], fn, prefix)


def _copy_triplet(copy, triplet, fn):
    copy(triplet.dense_ba.linear, fn.op_ba)
    copy(triplet.mlp_rbf.linear, fn.op_radial_filter)
    copy(triplet.scale_rbf, fn.op_filtered_scale)
    copy(triplet.down.linear, fn.op_down)
    copy(triplet.bilinear, fn.op_bilinear)
    copy(triplet.scale_cbf, fn.op_triplet_scale)
    copy(triplet.up_ca.linear, fn.op_up_ca)
    copy(triplet.up_ac.linear, fn.op_up_ac)


def _copy_update(copy, edges, fn):
    copy(edges.dense_ca.linear, fn.op_edge_skip)
    _copy_residual(copy, edges.layers_before_skip[0], fn, "before")
    _copy_residual(copy, edges.layers_after_skip[0], fn, "after")
    _copy_readout(copy, edges.atom_update, fn, "atom")
    copy(edges.concat.dense.linear, fn.op_edge_proj)
    _copy_residual(copy, edges.residual_m[0], fn, "edge")


def _match(native, recipe, quad=None):
    pairs = []

    def copy(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        pairs.extend((p, dst.get_parameter(name)) for name, p in src.named_parameters())

    copy(native.pre_sequence[2], recipe.pre_sequence[2])
    copy(native.pre_sequence[3], recipe.pre_sequence[-1])
    copy(native.embed.triplet_radial, recipe.pre_sequence[3].basis)
    copy(native.post_sequence, recipe.post_sequence)
    seed = recipe.blocks[0].fn
    copy(native.embed.edge_emb.dense.linear, seed.op_edge_proj)
    copy(native.embed.mlp_rbf3.linear, seed.op_triplet_basis)
    copy(native.embed.mlp_cbf3, seed.op_angular_basis)
    copy(native.embed.mlp_rbf_h.linear, seed.op_atom_basis)
    copy(native.embed.mlp_rbf_out.linear, seed.op_output_basis)
    for readout, program in zip(native.head.readouts, recipe.blocks, strict=True):
        _copy_readout(copy, readout, program.fn)
    for block, program in zip(native.blocks, recipe.blocks[1:], strict=True):
        _copy_triplet(copy, block.interaction.trip, program.fn)
        _copy_update(copy, block.interaction.edges, program.fn)
    if quad is not None:
        quad(native, recipe, copy, pairs)
    assert len(pairs) == len(set(native.parameters())) == len(set(recipe.parameters()))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


def _models(path=RECIPE, architecture="gemnet", quad=None, **overrides):
    layers, params = recipe_pipeline(path)
    _, native_params, native_layers = deepcopy(get_ff_core(architecture))
    native_params["dim_embedding"] = params["dim_embedding"]
    options = next(layer["params"] for layer in native_layers if layer["name"] == "Core")
    options.update(num_blocks=2, num_spherical=3, emb_size_edge=16, emb_size_trip=8,
                   emb_size_rbf=4, emb_size_cbf=4, emb_size_bil_trip=8, num_atom=1)
    options.update(overrides)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(16)
        native = build(architecture, native_layers, native_params).double()
        # Exercise fitted, non-unit scales as well as trainable parameters.
        from enerzyme.models.gemnet.layers import VarianceScale

        for module in native.modules():
            if isinstance(module, VarianceScale):
                module.scale.uniform_(0.8, 1.2)
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            assert recipe.feature_spec == native.feature_spec
            variants.append((recipe, _match(native, recipe, quad)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _evaluate(model, batch, *, compiled=False):
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, batch) if compiled else forward(model, batch, torch.float64, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("rbf", "atom_feature", "Ea", "E", "Fa")}


def _gradients(pairs):
    for p, q in pairs:
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(q.grad, p.grad, atol=1.e-9, rtol=1.e-9)


def test_recipe_gemnet():
    native, variants = _models()
    for sizes in ([6, 4, 1], [2], [1]):
        batch = make_batch(random_molecules(136, sizes))
        expected = _evaluate(native, batch)
        assert expected["atom_feature"].shape == (sum(sizes), 16, 3)
        triplet = native.blocks[0].interaction.trip
        if max(sizes) < 3:
            assert triplet.bilinear.weight.grad is None
        else:
            assert triplet.bilinear.weight.grad.norm() > 0
            assert triplet.up_ac.linear.weight.grad.norm() > 0
        for recipe, pairs in variants:
            for enabled in (False, True):
                compile_layers(recipe, enabled=enabled)
                actual = _evaluate(recipe, batch)
                torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
                _gradients(pairs)


def test_reverse_images_do_not_create_a_triplet_with_the_same_sender():
    native, variants = _models()
    batch = make_batch(random_molecules(136, [2]))
    batch["idx_i"] = torch.tensor([0, 1, 0, 1])
    batch["idx_j"] = torch.tensor([1, 0, 1, 0])
    batch["Ra"] = torch.tensor([[0., 0., 0.], [1.2, 0.3, -0.2]], dtype=torch.float64)
    batch["offsets"] = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 3, 0], [0, -3, 0]], dtype=torch.float64)
    expected = _evaluate(native, batch)
    assert expected["rbf"].shape[0] == 4
    assert native.blocks[0].interaction.trip.bilinear.weight.grad is None
    torch.testing.assert_close(expected["Fa"].sum(0), torch.zeros(3, dtype=torch.float64))
    for recipe, pairs in variants:
        actual = _evaluate(recipe, batch)
        torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
        _gradients(pairs)


def test_gemnet_recipe_compiles():
    _, variants = _models()
    model = variants[1][0]
    batch = make_batch(random_molecules(136, [5, 3, 1]))
    expected = _evaluate(model, batch)
    grads = [p.grad for p in model.parameters()]
    actual = _evaluate(model, batch, compiled=True)
    torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
    torch.testing.assert_close([p.grad for p in model.parameters()], grads, atol=1.e-9, rtol=1.e-9)


def test_gemnet_recipe_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((RECIPE.parent / "recipes" / "recipe.schema.json").read_text())
    validator = jsonschema.Draft202012Validator(schema)
    _, params = recipe_pipeline(RECIPE)
    spec = dict(params["recipe"], channels=16, num_rbf=6, cutoff=5.0)
    validator.validate(spec)
    projection = next(op for op in spec["blocks"]["seed"]["ops"] if isinstance(op, list) and op[1] == "basis_projection")
    projection[-1]["orders"] = 0
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="basis_projection"):
        check_recipe(spec)
    projection[-1]["orders"] = 3
    ops = spec["blocks"]["update"]["ops"]
    bilinear = next(op for op in ops if isinstance(op, list) and op[1] == "angular_bilinear")
    bilinear[-2] = "angular"
    with pytest.raises(ValueError, match="angular_bilinear"):
        check_recipe(spec)
    bilinear[-2] = "triplet_target"
    reverse = next(op for op in ops if isinstance(op, list) and op[1] == "edge_reverse")
    reverse[2] = "x"
    with pytest.raises(ValueError, match="edge_reverse"):
        check_recipe(spec)


@pytest.mark.parametrize("quad", [False, True])
def test_native_directional_radials_are_supplied_before_core(quad):
    if quad:
        from .test_recipe_gemnet_q import _variants

        model, _ = _variants()
    else:
        model, _ = _models()

    # Old state dicts owned the Fourier-Bessel tables under embed.
    old = dict(model.state_dict())
    for previous, (field, suffix) in model._legacy_radial_keys.items():
        old[previous] = old.pop(f"pre_sequence.{model._direct_inputs[field]}.{suffix}")
    assert len(model._legacy_radial_keys) == (7 if quad else 2)
    restored = deepcopy(model)
    restored.load_state_dict(old, strict=True)
    assert restored.embed.triplet_radial is restored.pre_sequence[restored._direct_inputs["triplet_rbf"]].basis
    assert not any(k.startswith("embed.triplet_radial.") for k in restored.state_dict())

    batch = make_batch(random_molecules(23, [6, 3], density=0.022))
    fields = restored.pre_sequence(batch)
    names = {"atom_embedding", "rbf", "Dij_sr", "vij_sr", "idx_i_sr", "idx_j_sr"}
    direct = {k: fields[k] for k in names}
    supplied = {k: fields[k] for k in restored._direct_inputs}
    torch.testing.assert_close(restored.get_output(**direct), restored.get_output(**direct, **supplied))
    for k, value in supplied.items():
        cutoff = restored.embed.int_cutoff if k == "central_rbf" else restored.emb_cutoff
        assert value.shape[0] == int((fields["Dij_sr"] < cutoff).sum())
    expected = _evaluate(restored, batch)
    grads = [p.grad for p in restored.parameters()]
    try:
        torch.compiler.reset()
        actual = _evaluate(restored, batch, compiled=True)
        torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
        torch.testing.assert_close([p.grad for p in restored.parameters()], grads, atol=1.e-9, rtol=1.e-9)
    finally:
        torch.compiler.reset()
