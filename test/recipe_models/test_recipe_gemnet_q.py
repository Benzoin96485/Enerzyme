"""Two edge radii, dihedral harmonics and factored radial maps in GemNet-Q."""

import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.diagnostics.harness import make_batch, random_molecules, recipe_pipeline
from .test_recipe_gemnet import _evaluate, _models

RECIPE = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_gemnet_q.yaml"


def _factored(matrix):
    # Native [out, degree * radial] becomes [degree, radial, out].
    return matrix.unflatten(1, (3, 6)).permute(1, 2, 0)


@torch.no_grad()
def _quadruplets(native, recipe, copy, pairs):
    seed = recipe.blocks[0].fn
    copy(native.embed.quad_cbf_radial, recipe.pre_sequence[4].basis)
    copy(native.embed.quad_sbf_radial, recipe.pre_sequence[5].basis)
    copy(native.embed.mlp_rbf4.linear, seed.op_quad_basis)
    copy(native.embed.mlp_sbf4, seed.op_spherical_basis)
    source, target = native.embed.mlp_cbf4.linear.weight, seed.op_central_map.weight
    target.copy_(_factored(source))
    pairs.append((source, target))
    for block, program in zip(native.blocks, recipe.blocks[1:], strict=True):
        quad, fn = block.interaction.quad, program.fn
        copy(quad.dense_db.linear, fn.op_db)
        copy(quad.mlp_rbf.linear, fn.op_quad_filter)
        copy(quad.scale_rbf, fn.op_db_scale)
        copy(quad.down.linear, fn.op_db_down)
        copy(quad.mlp_cbf.linear, fn.op_center_gate)
        copy(quad.scale_cbf, fn.op_quad_scale)
        copy(quad.bilinear, fn.op_quad_aggregate)
        copy(quad.scale_sbf, fn.op_spherical_scale)
        copy(quad.up_ca.linear, fn.op_quad_up_ca)
        copy(quad.up_ac.linear, fn.op_quad_up_ac)


def _variants():
    return _models(RECIPE, "gemnet-q", _quadruplets, emb_size_quad=8, emb_size_sbf=4, emb_size_bil_quad=8)


def _long_bridge():
    # Two disconnected outer pairs, joined only by a bridge longer than 5 Å.
    # The final atom is outside the 10 Å range even of the bridge graph.
    batch = make_batch(random_molecules(7, [5]))
    batch["Ra"] = batch["Ra"].new_tensor([
        [0., 0., 0.], [6.7, .1, -.1], [.2, 1.6, .1], [7.1, .4, 1.5], [17., 16., 16.]
    ])
    return batch


def test_gemnet_q_recipe_two_cutoffs_and_force_gradients():
    native, variants = _variants()
    batches = [
        _long_bridge(), make_batch(random_molecules(136, [6, 4, 1])),
        make_batch(random_molecules(59, [3, 2])), make_batch(random_molecules(12, [1])),
    ]
    for index, batch in enumerate(batches):
        expected = _evaluate(native, batch)
        bridge = native.embed.mlp_cbf4.linear.weight
        assert (bridge.grad is None) == (index >= 2)
        if index == 0:
            assert native.blocks[0].interaction.trip.bilinear.weight.grad is None
            assert native.blocks[0].interaction.quad.bilinear.weight.grad.norm() > 0
            assert bridge.grad.norm() > 0
        for recipe, pairs in variants:
            for enabled in (False, True):
                compile_layers(recipe, enabled=enabled)
                torch.testing.assert_close(_evaluate(recipe, batch), expected, atol=1.e-10, rtol=1.e-10)
                for p, q in pairs:
                    assert (p.grad is None) == (q.grad is None)
                    if p.grad is not None:
                        target = _factored(p.grad) if p is bridge else p.grad
                        torch.testing.assert_close(q.grad, target, atol=1.e-9, rtol=1.e-9)


def test_gemnet_q_recipe_compiled_coordinate_vjp():
    _, variants = _variants()
    model = variants[1][0]
    batch = _long_bridge()
    expected = _evaluate(model, batch)
    grads = [p.grad for p in model.parameters()]
    actual = _evaluate(model, batch, compiled=True)
    torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
    torch.testing.assert_close([p.grad for p in model.parameters()], grads, atol=1.e-9, rtol=1.e-9)


def test_gemnet_q_schema_distinguishes_the_two_edge_sets():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((RECIPE.parent / "recipes" / "recipe.schema.json").read_text())
    validator = jsonschema.Draft202012Validator(schema)
    _, params = recipe_pipeline(RECIPE)
    spec = dict(params["recipe"], channels=16, num_rbf=6, cutoff=10.0)
    validator.validate(spec)
    spec["edge_views"]["main"]["mirror"] = True
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="mirror"):
        check_recipe(spec)
    del spec["edge_views"]["main"]["mirror"]
    seed = spec["blocks"]["seed"]["ops"]
    central = next(op for op in seed if isinstance(op, list) and op[0] == "central_rows")
    central[-1] = "quad_source"
    with pytest.raises(ValueError, match="row_gather"):
        check_recipe(spec)
