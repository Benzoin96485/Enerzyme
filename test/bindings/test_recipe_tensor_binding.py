"""Mixed-parity tensor updates and charge taps on the original parameter tree."""

from copy import deepcopy
import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import build_recipe, check_recipe, explain_rewrites, load_recipe
from ..helpers.recipe_basis import assert_basis_search
from ..helpers.recipe_line import CONFIG, binding_pair, check_values, images, schema
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline
from ..recipe_models.test_recipe_tensornet import _batch, _evaluate, _match


def _pair(name, *, q_dim=3, **options):
    params = dict(dim_embedding=8, num_rbf=6)
    if name == "tensornet2":
        params["q_dim"] = q_dim
    native, model = binding_pair(name, build_params=params, **options)
    # A cached copy of the original gate would be invisible with the identical seeded weights.
    with torch.no_grad():
        for block in native.blocks:
            block.interaction.linears_scalar[0].weight.mul_(0.9)
            if block.charge_head is not None:
                block.charge_head.mlp[-1].weight.mul_(1.1)
    model.load_state_dict(deepcopy(native.state_dict()), strict=True, assign=True)
    return native, model


def _standalone(native, model):
    info = json.loads(json.dumps(model.block_recipe))
    name, spec = info["preset"], info["template"]
    schema(name)[0].validate(spec)
    layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    params.update(dim_embedding=native.dim_embedding, num_rbf=native.num_rbf, recipe=spec)
    next(layer for layer in layers if layer["name"] == "RangeSeparation")["params"]["include_self"] = (
        native.include_self
    )
    recipe = build("recipe", layers, params).double()
    return recipe, _match(native, recipe)


@pytest.mark.parametrize(
    "name,options",
    [
        ("tensornet", {}),
        ("tensornet", dict(num_interactions=0)),
        ("tensornet", dict(num_interactions=0, equivariance_group="SO(3)")),
        ("tensornet", dict(num_interactions=1, charge_scale=0.0, include_self=False)),
        ("tensornet", dict(num_interactions=4, charge_scale=-0.25)),
        ("tensornet", dict(equivariance_group="SO(3)", charge_scale=0.2)),
        ("tensornet2", {}),
        ("tensornet2", dict(num_interactions=0)),
        ("tensornet2", dict(num_interactions=1, include_self=False)),
        ("tensornet2", dict(q_dim=1)),
        ("tensornet2", dict(q_dim=2, charge_balance="damped")),
        ("tensornet2", dict(q_dim=2, charge_balance="uniform_prior")),
        ("tensornet2", dict(num_interactions=3, q_dim=6)),
        ("tensornet2", dict(equivariance_group="SO(3)")),
    ],
)
def test_bound_and_exported_tensor_program(name, options):
    native, model = _pair(name, **options)
    if not native.blocks:
        assert model.block_recipe["template"]["schedule"] == ["seed", "project"]
        assert model.block_recipe["bound_blocks"] == []
    assert all(isinstance(block.fn, torch.fx.GraphModule) and not block.fn.state_dict() for block in model.blocks)
    pairs = list(zip(native.parameters(), model.parameters(), strict=True))
    standalone = _standalone(native, model)
    assert standalone[0].is_parity == (native.equivariance_group == "O(3)")
    data = _batch()
    keep = data["idx_i"] < data["idx_j"]
    for key in ("idx_i", "idx_j"):
        data[key] = data[key][keep]
    expected = _evaluate(native, data)
    for alternative, weights in ((model, pairs), standalone):
        for enabled in (False, True):
            compile_layers(alternative, enabled=enabled)
            torch.testing.assert_close(_evaluate(alternative, data), expected, atol=1e-10, rtol=1e-10)
            torch.testing.assert_close([p.grad for p, _ in weights], [q.grad for _, q in weights], atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("name", ["tensornet", "tensornet2"])
def test_binding_hooks_and_empty_edges(name):
    native, model = _pair(name, include_self=False)
    pairs = list(zip(native.parameters(), model.parameters(), strict=True))
    for data in (images(), make_batch(random_molecules(9, [1]))):
        check_values(native, [(model, pairs)], data)
    calls = []
    block = model.blocks[0]
    watched = [block.interaction]
    if block.charge_head is not None:
        watched.append(block.charge_head.mlp)
    with block.fn.register_forward_hook(lambda *_: calls.append("fx")):
        for layer in watched:
            with layer.register_forward_hook(lambda *_: calls.append("native")):
                _evaluate(model, _batch())
        _evaluate(model, _batch())
    assert calls == ["native"] * len(watched) + ["fx"]


@pytest.mark.parametrize("name,options", [
    ("tensornet", {}), ("tensornet2", {}), ("tensornet2", {"charge_balance": "uniform_prior"}),
])
def test_tensor_fullgraph(name, options):
    native, model = _pair(name, **options)
    torch.compiler.reset()
    try:
        pairs = list(zip(native.parameters(), model.parameters(), strict=True))
        check_values(native, [(model, pairs)], _batch(), compiled=True)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize(
    "name,operation,depth",
    [
        ("tensornet", "radial_projection", 0),
        ("tensornet", "radial_projection", 2),
        ("tensornet", "gather_weighted_sum", 2),
        ("tensornet2", "radial_projection", 0),
        ("tensornet2", "radial_projection", 2),
        ("tensornet2", "gather_concat_projection", 2),
    ],
)
def test_tensor_replay(name, operation, depth):
    native, model = _pair(name, num_interactions=depth)
    data = _batch()
    expected = _evaluate(native, data)
    report = explain_rewrites(model, algebra=True)
    compile_layers(model, policy=FusionPolicy(algebra=True))
    assert_basis_search(model.layer_plan.recipe_search.describe(), report, range(depth) if name == "tensornet" else ())
    with trace_fusions() as events:
        _evaluate(model, data)
    row = next(r for r in events if r["workload"].get("operations") == [operation])
    record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as events:
        actual = _evaluate(model, data)
    assert any(r["selected"] and r["workload"] == row["workload"] for r in events)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(
        [q.grad for q in model.parameters()], [p.grad for p in native.parameters()], atol=1e-9, rtol=1e-9
    )


@pytest.mark.parametrize("group", [None, "O(3)", "SE(3)"])
def test_ordered_matrix_products_require_an_explicit_rotation_group(group):
    spec = load_recipe(CONFIG / "recipes/chiral_moment.yaml")
    if group is None:
        del spec["equivariance_group"]
    else:
        spec["equivariance_group"] = group
    validator, _ = schema("tensornet")
    for sequence in (False, True):
        if sequence:
            ops = spec["blocks"]["volume"]["ops"]
            spec["blocks"]["volume"]["ops"] = [dict(sequence=ops)]
        assert not validator.is_valid(spec)
        with pytest.raises(ValueError, match="equivariance_group"):
            check_recipe(spec)


@pytest.mark.parametrize("optimize", [False, True])
def test_signed_volume_preserves_rotations_and_detects_reflections(optimize):
    spec = load_recipe(CONFIG / "recipes/chiral_moment.yaml")
    schema("tensornet")[0].validate(spec)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        core = build_recipe(spec, optimize=optimize).double()
        assert core.is_parity is False
        x = torch.randn(5, spec["channels"], dtype=torch.double)
        basis = torch.randn(4, spec["num_rbf"], dtype=torch.double)
        vectors = torch.randn(4, 3, dtype=torch.double)
    receiver = torch.zeros(4, dtype=torch.long)
    sender = torch.arange(1, 5)

    def volume(v):
        v = v.detach().requires_grad_()
        y = core.get_output(
            atom_embedding=x, idx_i_sr=receiver, idx_j_sr=sender, vij_sr=v, Dij_sr=v.norm(dim=-1), rbf=basis
        )["atom_feature"]
        return y, torch.autograd.grad(y.sum(), v)[0]

    ref, grad = volume(vectors)
    assert ref.norm() > 0 and grad.norm() > 0
    for sign in (1, -1):
        rot = x.new_tensor([[2, -1, 2], [2, 2, -1], [-sign, 2 * sign, 2 * sign]]) / 3
        y, derivative = volume(vectors @ rot)
        torch.testing.assert_close(y, sign * ref)
        torch.testing.assert_close(derivative, sign * (grad @ rot))
