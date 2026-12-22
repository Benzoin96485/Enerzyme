"""The DPA3 default and a deeper RepFlow stack built from schema-2 instructions."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.graph import GraphContext
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

RECIPE = Path(__file__).resolve().parents[1] / "enerzyme/config/recipe_dpa3.yaml"


def _models(depth=2, optimize=True):
    _, native_params, native_layers = deepcopy(get_ff_core("dpa3"))
    layers, params = recipe_pipeline(RECIPE)
    spec = params["recipe"]
    if depth == 3:
        # A third step makes the first angle update visible to the energy.
        spec["blocks"]["layer2"] = deepcopy(spec["blocks"]["layer0"])
        spec["schedule"].append("layer2")
        next(layer for layer in native_layers if layer["name"] == "Core")["params"]["nlayers"] = depth
    native = build("dpa3", native_layers, native_params).double()
    recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
    return native, recipe


@torch.no_grad()
def _map_parameters(native, recipe):
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(name)) for name, p in source.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    copy(native.embed.angle_embed, recipe.blocks[0].fn.op_angle_embed)
    for block, lowered in zip(native.blocks, recipe.blocks[1:], strict=True):
        src, fn = block.module, lowered.fn
        for key in (
            "node_self", "node_sym", "node_edge", "edge_self", "angle_to_edge", "edge_from_angle", "angle_self"
        ):
            copy(getattr(src, key), getattr(fn, f"op_{key}"))
        for group, targets in (
            (src.node_residual, ("r_self", "r_sym", "r_edge")),
            (src.edge_residual, ("r_direct", "r_indirect")),
            (src.angle_residual, ("r_angle",)),
        ):
            for p, name in zip(group, targets, strict=True):
                q = getattr(fn, f"op_{name}").weight
                torch.testing.assert_close(q, p)
                # Break the symmetry of the constant residual initialization.
                p.uniform_(0.05, 0.15)
                q.copy_(p)
                pairs.append((p, q))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.float64, train=True)
    (out["E"].square().sum() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("rbf", "atom_feature", "Ea", "E", "Fa")}


@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("optimize", [False, True])
def test_repflow_energy_forces_and_training_gradients(depth, optimize):
    torch.manual_seed(70)
    native, recipe = _models(depth, optimize)
    pairs = _map_parameters(native, recipe)
    directed = make_batch(random_molecules(81, [5, 2, 1]))
    keep = directed["idx_i"] < directed["idx_j"]
    for key in ("idx_i", "idx_j"):
        directed[key] = directed[key][keep]
    for batch in (directed, make_batch(random_molecules(142, [5, 4], density=0.06))):
        reference = _evaluate(native, batch)
        assert reference["Fa"].norm() > 0
        if depth == 3:
            assert native.blocks[0].module.angle_self.weight.grad.norm() > 0
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            actual = _evaluate(recipe, batch)
            torch.testing.assert_close(actual, reference, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


def test_repflow_compiled_triplets_and_empty_angles():
    torch.manual_seed(29)
    native, recipe = _models()
    pairs = _map_parameters(native, recipe)
    # Supply exact lengths to test both the diagonal and the strict boundary.
    ctx = GraphContext(torch.tensor([0, 0, 0]), torch.tensor([1, 2, 3]), 4, dist=torch.tensor([3.75, 4.0, 4.5]))
    first, second = recipe.requires.topology[0].prepare(ctx)
    assert first.tolist() == second.tolist() == [0]
    # Every lowered graph must be traceable independently of topology selection.
    for block in recipe.blocks:
        block.fn = torch.compile(block.fn, backend="eager", fullgraph=True)
    for distance in (3.75, 4.25, 6.25):
        batch = make_batch(random_molecules(291, [2]))
        batch["Ra"] = batch["Ra"].new_tensor([[0, 0, 0], [distance, 0, 0]])
        torch.testing.assert_close(
            _evaluate(recipe, batch), _evaluate(native, batch), atol=1e-10, rtol=1e-10
        )
        torch.testing.assert_close([q.grad for _, q in pairs], [p.grad for p, _ in pairs], atol=1e-10, rtol=1e-10)


def _spec():
    _, params = recipe_pipeline(RECIPE)
    return dict(
        params["recipe"], channels=params["dim_embedding"], num_rbf=params["num_rbf"], cutoff=params["cutoff_sr"]
    )


def test_repflow_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((RECIPE.parent / "recipes/recipe.schema.json").read_text())
    spec = _spec()
    jsonschema.validate(spec, schema)
    for invalid in (dict(kind="path", include_self=True), dict(kind="receiver", strict=1)):
        bad = dict(spec, triplets=invalid)
        with pytest.raises(ValueError, match="triplet"):
            check_recipe(bad)
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(bad, schema)


@pytest.mark.parametrize("op, reason", [
    (["bad", "clamp", "x", {"min": 1, "max": -1}], "ordered finite"),
    (["bad", "clamp", "h", {"min": 0}], "scalar features"),
    (["bad", "channel_scale", "bond", True], "finite initial value"),
    (["bad", "normalize_moment", "h", "joint_window"], "same domain"),
    (["bad", "cross_gram", "moment_edge", "bond"], "same domain"),
    (["bad", "cross_gram", "moment_edge", "x"], "polar vector"),
])
def test_repflow_invalid_instruction(op, reason):
    spec = _spec()
    spec["blocks"]["layer0"]["ops"].append(op)
    with pytest.raises(ValueError, match=reason):
        check_recipe(spec)
