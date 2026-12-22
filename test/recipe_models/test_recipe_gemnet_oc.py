"""GemNet-OC with independently capped bond, angle, bridge and pair neighborhoods."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline
from .test_recipe_gemnet import (
    _copy_readout,
    _copy_residual,
    _copy_triplet,
    _copy_update,
    _evaluate,
    _gradients,
)

RECIPE = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_gemnet_oc.yaml"


def _match(native, recipe):
    pairs = []

    def copy(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        pairs.extend((p, dst.get_parameter(name)) for name, p in src.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    seed = recipe.blocks[0].fn
    embed = native.embed
    copy(embed.edge_emb.dense.linear, seed.op_edge_proj)
    for key, projection in (
        ("tint", "triplet"),
        ("h", "atom"),
        ("out", "output"),
        ("qint", "quad"),
        ("aeint", "a2e"),
        ("eaint", "e2a"),
        ("aint", "pair"),
    ):
        copy(getattr(embed, f"mlp_rbf_{key}").linear, getattr(seed, f"op_{projection}_basis"))
    copy(embed.mlp_cbf_tint, seed.op_angular_basis)
    copy(embed.mlp_cbf_aeint, seed.op_a2e_angular_basis)
    copy(embed.mlp_cbf_eaint, seed.op_e2a_angular_basis)
    copy(embed.mlp_cbf_qint, seed.op_quad_angular_basis)
    copy(embed.mlp_sbf_qint, seed.op_spherical_basis)
    for readout, program in zip(native.head.readouts, recipe.blocks, strict=True):
        _copy_readout(copy, readout.update, program.fn)
        _copy_residual(copy, readout.after[0], program.fn, "read_after")
    for block, program in zip(native.blocks, recipe.blocks[1:], strict=True):
        interaction, fn = block.interaction, program.fn
        _copy_triplet(copy, interaction.trip, fn)
        _copy_update(copy, interaction, fn)
        _copy_residual(copy, interaction.atom_emb_layers[0], fn, "atom_emb")
        quad = interaction.quad
        copy(quad.dense_db.linear, fn.op_db)
        copy(quad.mlp_cbf.linear, fn.op_central_gate)
        copy(quad.scale_cbf, fn.op_central_scale)
        copy(quad.scale_sbf, fn.op_quad_scale)
        for component, name in (
            (quad, "quad"),
            (interaction.atom_edge, "a2e"),
            (interaction.edge_atom, "e2a"),
        ):
            if component is not quad:
                copy(component.dense.linear, getattr(fn, f"op_{name}_dense"))
                copy(component.scale_cbf, getattr(fn, f"op_{name}_scale"))
            copy(component.mlp_rbf.linear, getattr(fn, f"op_{name}_filter"))
            copy(component.scale_rbf, getattr(fn, f"op_{name}_filtered_scale"))
            copy(component.down.linear, getattr(fn, f"op_{name}_down"))
            copy(component.bilinear, getattr(fn, f"op_{name}_bilinear"))
            if name == "e2a":
                copy(component.up.linear, fn.op_e2a_up)
            else:
                copy(component.up_ca.linear, getattr(fn, f"op_{name}_up_ca"))
                copy(component.up_ac.linear, getattr(fn, f"op_{name}_up_ac"))
        pair = interaction.pair
        copy(pair.down.linear, fn.op_pair_down)
        copy(pair.bilinear.linear, fn.op_pair_bilinear)
        copy(pair.scale, fn.op_pair_scale)
        copy(pair.up.linear, fn.op_pair_up)
    assert len(pairs) == len(set(native.parameters())) == len(set(recipe.parameters()))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


def _models(capped=False):
    from enerzyme.models.gemnet.layers import VarianceScale

    layers, params = recipe_pipeline(RECIPE)
    _, _, native_layers = deepcopy(get_ff_core("gemnet-oc"))
    native_params = {k: v for k, v in params.items() if k != "recipe"}
    options = next(layer["params"] for layer in native_layers if layer["name"] == "Core")
    views = params["recipe"]["edge_views"]
    if capped:
        for name, limit in (("main", 3), ("aux", 2), ("bridge", 1), ("pair", 4)):
            views[name]["limit"] = limit
    options.update(
        num_blocks=2,
        num_spherical=3,
        emb_size_edge=16,
        emb_size_trip_in=4,
        emb_size_trip_out=4,
        emb_size_quad_in=4,
        emb_size_quad_out=4,
        emb_size_aint_in=4,
        emb_size_aint_out=4,
        emb_size_rbf=4,
        emb_size_cbf=4,
        emb_size_sbf=4,
        num_before_skip=1,
        num_after_skip=1,
        num_concat=1,
        num_atom=1,
        num_atom_emb_layers=1,
        num_output_afteratom=1,
    )
    for name, suffix in (("main", ""), ("aux", "_aeaint"), ("bridge", "_qint"), ("pair", "_aint")):
        options["max_neighbors" + suffix] = views[name]["limit"]
        options["cutoff" + suffix] = views[name]["cutoff"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(16)
        native = build("gemnet-oc", native_layers, native_params).double()
        for module in native.modules():
            if isinstance(module, VarianceScale):
                module.scale.uniform_(0.8, 1.2)
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            assert recipe.feature_spec == native.feature_spec
            assert recipe.feature_spec.num_taps == 3
            assert recipe.head.output_mode == "layers" and recipe.head.source == "prediction"
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(case):
    sizes = {"isolated": [1], "dimer": [2], "triangle": [3]}.get(case, [7, 4, 1])
    batch = make_batch(random_molecules(136, sizes, density=0.16))
    if case == "images":
        # A second, displaced occurrence of the same pair and its reverse.
        batch["idx_i"] = torch.cat((batch["idx_i"], torch.tensor([0, 1])))
        batch["idx_j"] = torch.cat((batch["idx_j"], torch.tensor([1, 0])))
        batch["offsets"] = torch.zeros(batch["idx_i"].shape[0], 3, dtype=torch.double)
        batch["offsets"][-2] = torch.tensor([0.2, -0.7, 1.5])
        batch["offsets"][-1] = -batch["offsets"][-2]
    return batch


@pytest.mark.parametrize("capped", [False, True])
def test_native_gemnet_oc(capped):
    native, variants = _models(capped)
    for case in ("mixed", "images", "triangle", "dimer", "isolated"):
        batch = _batch(case)
        expected = _evaluate(native, batch)
        if case == "mixed":
            assert expected["atom_feature"].shape == (12, 8, 3)
            interaction = native.blocks[0].interaction
            for branch in ("trip", "quad", "atom_edge", "edge_atom", "pair"):
                assert any(
                    p.grad is not None and p.grad.norm() > 0
                    for p in getattr(interaction, branch).parameters()
                )
        for recipe, pairs in variants:
            for enabled in (False, True):
                compile_layers(recipe, enabled=enabled)
                actual = _evaluate(recipe, batch)
                torch.testing.assert_close(actual, expected, atol=1.0e-10, rtol=1.0e-10)
                _gradients(pairs)


def test_gemnet_oc_prepared_force_graph():
    _, variants = _models(capped=True)
    model = variants[1][0]
    try:
        torch.compiler.reset()
        batch = _batch("mixed")
        expected = _evaluate(model, batch)
        grads = [p.grad for p in model.parameters()]
        actual = _evaluate(model, batch, compiled=True)
        torch.testing.assert_close(actual, expected, atol=1.0e-9, rtol=1.0e-9)
        torch.testing.assert_close([p.grad for p in model.parameters()], grads, atol=1.0e-9, rtol=1.0e-9)
    finally:
        torch.compiler.reset()


def test_gemnet_oc_views_schema():
    _, params = recipe_pipeline(RECIPE)
    spec = dict(params["recipe"], channels=8, num_rbf=8, cutoff=6.0)
    check_recipe(spec)
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(
        json.loads((RECIPE.parent / "recipes/recipe.schema.json").read_text())
    )
    validator.validate(spec)
    main = spec["edge_views"]["main"]
    main["limit_mode"] = "symmetric"
    validator.validate(spec)
    cap = main.pop("limit")
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="limit_mode"):
        check_recipe(spec)
    main.update(limit=cap, limit_mode="invalid")
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="limit_mode"):
        check_recipe(spec)
    del main["limit_mode"]
    spec["edge_views"]["main"]["limit"] = 0
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="edge_views"):
        check_recipe(spec)
    spec["edge_views"]["main"]["limit"] = 30
    spec["torsion_views"]["quad"]["bridge"] = "unknown"
    with pytest.raises(ValueError, match="torsion_views"):
        check_recipe(spec)
    spec["torsion_views"]["quad"]["bridge"] = "bridge"
    # Distinct edge sets can have identical sizes in small graphs.
    ops = spec["blocks"]["update"]["ops"]
    next(op for op in ops if op[0] == "a2e_neighbors")[-1] = "e2a_source"
    with pytest.raises(ValueError, match="row_gather"):
        check_recipe(spec)


def test_shared_gaussian_training_option_depends_on_views():
    native, variants = _models(capped=True)
    for model in (native, *(m for m, _ in variants)):
        assert model._cpu_force_training_option == {"max_fusion_size": 1}
        assert not getattr(model, "_cpu_force_inference_option", None)

    # The same set of consumers can use another pre-Core expansion.
    layers, params = recipe_pipeline(RECIPE)
    radial = next(layer for layer in layers if layer["name"] == "GaussianRBF")
    radial["params"] = {"flavor": "SchNet", "apply_cutoff_fn": False}
    other = build("recipe", layers, params)
    assert not getattr(other, "_cpu_force_training_option", None)


def test_precomputed_gaussian_for_capped_views(monkeypatch):
    model, _ = _models(capped=True)
    batch = _batch("images")
    cutoff = model.embed.precomputed_cutoff
    assert cutoff == model.embed.cutoff
    # Compare with independent expansions on each image-qualified graph.
    model.embed.precomputed_cutoff = None
    expected = _evaluate(model, batch)
    gradients = [p.grad for p in model.parameters()]
    model.embed.precomputed_cutoff = cutoff
    monkeypatch.setattr(model.embed, "_basis", lambda *args: pytest.fail("duplicate Gaussian expansion"))
    torch.testing.assert_close(_evaluate(model, batch), expected, atol=1.e-10, rtol=1.e-10)
    torch.testing.assert_close([p.grad for p in model.parameters()], gradients, atol=1.e-9, rtol=1.e-9)
