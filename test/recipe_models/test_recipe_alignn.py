"""Atom and line graph updates, including the reverse-image convention."""

import pytest
import torch

from ..helpers.recipe_line import check_values, images, models, schema
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.diagnostics.harness import make_batch, random_molecules


def _map(native, recipe, copy):
    seed = recipe.blocks[0].fn
    for name, layer in (
        ("atom", native.embed.atom_mlp),
        ("bond1", native.embed.edge_mlp[0]), ("bond2", native.embed.edge_mlp[1]),
        ("angle1", native.embed.angle_mlp[0]), ("angle2", native.embed.angle_mlp[1]),
    ):
        copy(layer.linear, getattr(seed, f"op_{name}_linear"))
        copy(layer.norm, getattr(seed, f"op_{name}_norm"))

    def update(layer, fn, prefix):
        for name in ("src_gate", "dst_gate", "edge_gate", "src_update", "dst_update", "norm_nodes", "norm_edges"):
            copy(getattr(layer, name), getattr(fn, "op_" + prefix + name))

    for block, program in zip(native.blocks, recipe.blocks[1:], strict=True):
        if hasattr(block.module, "node_update"):
            update(block.module.node_update, program.fn, "")
            update(block.module.edge_update, program.fn, "line_")
        else:
            update(block.module, program.fn, "")
    for name in ("angle_centers", "angle_coeff"):
        torch.testing.assert_close(getattr(native.embed, name), getattr(recipe.embed.geometry, name))


def _models(backtracking=None):
    return models("alignn", _map, backtracking=backtracking)


@pytest.mark.parametrize("backtracking", [True, False])
def test_alignn_recipe(backtracking):
    native, variants = _models(backtracking)
    for sizes in ([5, 3, 1], [2], [1]):
        batch = make_batch(random_molecules(23, sizes))
        out = check_values(native, variants, batch)
        assert out["atom_feature"].shape == (sum(sizes), 64)
        grad = native.embed.angle_mlp[0].linear.weight.grad
        if max(sizes) > 2 or (backtracking and max(sizes) == 2):
            assert grad.norm() > 0
        else:
            assert grad is None
    check_values(native, variants, images())
    # Distinct periodic images still form valid angles without backtracking.
    assert native.embed.angle_mlp[0].linear.weight.grad.norm() > 0


def test_alignn_recipe_compiles():
    native, variants = _models()
    check_values(native, variants[1:], make_batch(random_molecules(23, [5, 3, 1])), compiled=True)


def test_alignn_recipe_schema():
    validator, spec = schema("alignn")
    spec["triplets"]["basis"]["width"] = 1
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="gaussian_cosine"):
        check_recipe(spec)
    spec["triplets"]["basis"]["width"] = 40
    ops = spec["blocks"]["layer0"]["ops"]
    mean = next(op for op in ops if isinstance(op, list) and op[1] == "divide_offset")
    mean[-1] = 0.0
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="divide_offset"):
        check_recipe(spec)
