"""CHGNet's two radial fields, undirected bonds, ordered angles and magnetic head."""

import json
from pathlib import Path

import pytest
import torch
from ..helpers.recipe_forces import fullgraph_forces

from enerzyme.models.chgnet.compile import compile_magnetic_moments
from enerzyme.models.layers.rbf import BaseRBF
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.graph import GraphContext
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline


RECIPE = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_chgnet.yaml"


def _match(native, recipe):
    pairs = []

    def copy(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        pairs.extend((p, dst.get_parameter(name)) for name, p in src.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    for key in ("bond_embed", "atom_weight", "bond_weight", "fourier", "angle_embed"):
        copy(getattr(native.embed, key), getattr(recipe.blocks[0].fn, "op_" + key))
    for block, program in zip(native.blocks, recipe.blocks[1:], strict=True):
        fn = program.fn
        copy(block.atom.message, fn.op_atom_message)
        copy(block.atom.mlp_out, fn.op_atom_delta)
        if not block.last:
            copy(block.bond.message, fn.op_bond_message)
            copy(block.bond.mlp_out, fn.op_bond_delta)
            copy(block.angle.message, fn.op_angle_delta)
    copy(native.head.norm, recipe.blocks[-1].fn.op_normalized)
    assert len(pairs) == len(set(native.parameters())) == len(set(recipe.parameters()))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


def _models():
    layers, params = recipe_pipeline(RECIPE)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(32)
        native = build("chgnet").double()
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            assert recipe.feature_spec == native.feature_spec
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _evaluate(model, batch, *, magnetic=True, fullgraph=False):
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, batch) if fullgraph else forward(model, batch, torch.float64, train=True)
    loss = out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()
    if magnetic:
        loss = loss + out["Ma"].square().mean()
    loss.backward()
    return {k: out[k].detach() for k in ("rbf", "atom_feature_charge", "atom_feature", "Ma", "Ea", "E", "Fa")}


def _compare(actual, expected, pairs):
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    for p, q in pairs:
        torch.testing.assert_close(q.grad, p.grad, atol=1e-9, rtol=1e-9)


def test_recipe_chgnet():
    native, variants = _models()
    for model in (native, *(recipe for recipe, _ in variants)):
        bases = [layer for layer in model.pre_sequence if isinstance(layer, BaseRBF)]
        assert [layer.basis_cutoff for layer in bases] == [5., 3.]
        assert all(not isinstance(m, BaseRBF) for m in model.embed.modules())
    for sizes in ([5, 4, 1], [2], [1]):
        batch = make_batch(random_molecules(107, sizes, density=0.12))
        expected = _evaluate(native, batch)
        assert (expected["Ma"] >= 0).all()
        if max(sizes) > 2:
            assert native.embed.fourier.frequencies.grad.norm() > 0
            assert native.blocks[0].bond.mlp_out.weight.grad.norm() > 0
            assert native.blocks[0].angle.message.value_net[0].weight.grad.norm() > 0
        else:
            assert native.embed.fourier.frequencies.grad is None
            assert native.blocks[0].bond.mlp_out.weight.grad is None
            assert all(p.grad is None for p in native.bond_basis.parameters())
        for recipe, pairs in variants:
            for enabled in (False, True):
                compile_layers(recipe, enabled=enabled)
                _compare(_evaluate(recipe, batch), expected, pairs)


def test_recipe_chgnet_periodic_bonds():
    native, variants = _models()
    batch = make_batch(random_molecules(103, [2]))
    batch.update(
        idx_i=torch.tensor([1, 0, 1, 0]), idx_j=torch.tensor([0, 1, 0, 1]),
        Ra=torch.tensor([[0., 0., 0.], [1.2, 0.3, -0.2]], dtype=torch.float64),
        offsets=torch.tensor([[0., -2., 0.], [0., 0., 0.], [0., 0., 0.], [0., 2., 0.]], dtype=torch.float64),
    )
    expected = _evaluate(native, batch)
    assert native.embed.fourier.frequencies.grad.norm() > 0
    for recipe, pairs in variants:
        _compare(_evaluate(recipe, batch), expected, pairs)


def test_bond_rows_at_the_cutoff():
    _, variants = _models()
    geometry = variants[1][0].embed.geometry
    receiver = torch.tensor([0, 1, 0, 2])
    sender = torch.tensor([1, 0, 2, 0])
    vec = torch.tensor([[3., 0., 0.], [-3., 0., 0.], [0., 2., 0.], [0., -2., 0.]])
    # Explicit distances avoid the tiny epsilon added by the distance layer.
    ctx = GraphContext(receiver, sender, 3, vec=vec, dist=vec.norm(dim=1),
                       inputs={"recipe_bond_rbf": torch.zeros(4, 9)})
    geometry(ctx)
    directed = ctx.cache["recipe_input", "edge_bond"]
    assert directed[0] == directed[1] and directed[2] == directed[3] and directed[0] != directed[2]
    torch.testing.assert_close(ctx.cache["recipe_input", "angle_left"], directed[:1])
    torch.testing.assert_close(ctx.cache["recipe_input", "angle_right"], directed[2:3])
    torch.testing.assert_close(ctx.cache["recipe_input", "angle_center"], receiver[:1])
    torch.testing.assert_close(ctx.cache["recipe_input", "angle_radians"], torch.tensor([[torch.pi / 2]]))
    with pytest.raises(ValueError, match="both directions"):
        geometry(GraphContext(receiver[:3], sender[:3], 3, vec=vec[:3], dist=ctx.dist[:3],
                              inputs={"recipe_bond_rbf": torch.zeros(3, 9)}))


def test_bond_messages_without_an_angular_basis(monkeypatch):
    from enerzyme.models.mp.recipe import bonds

    layers, params = recipe_pipeline(RECIPE)
    # Keep just one radial projection per shared bond and sum its two
    # directed copies onto the atoms without constructing angle features.
    layers = [layer for layer in layers if layer["name"] != "AbsoluteLinearReadout"]
    spec = params["recipe"]
    del spec["state"], spec["output_features"]
    spec["schedule"] = ["pool"]
    spec["blocks"] = {"pool": {"ops": [
        ["rows", "row_gather", "rbf", "bond_representative"],
        ["bonds", "linear_no_bias", "rows", "C"],
        ["directed", "row_gather", "bonds", "edge_bond"],
        ["summed", "sum_receiver", "directed"],
        ["updated", "add", "x", "summed"],
    ], "returns": ["updated"]}}
    monkeypatch.setattr(bonds, "directed_bond_angle", lambda *args: pytest.fail("unused angles"))
    model = build("recipe", layers, params).double()
    out = forward(model, make_batch(random_molecules(107, [5])), torch.float64, train=True)
    assert torch.isfinite(out["Fa"]).all()


def test_recipe_chgnet_compiles():
    native, variants = _models()
    recipe, pairs = variants[1]
    batch = make_batch(random_molecules(107, [5, 4], density=0.12))
    expected = _evaluate(native, batch)
    _compare(_evaluate(recipe, batch, fullgraph=True), expected, pairs)
    runner = torch.compile(recipe, backend="aot_eager")
    for magnetic in (False, True):
        expected = _evaluate(native, batch, magnetic=magnetic)
        _compare(_evaluate(runner, batch, magnetic=magnetic), expected, pairs)
        assert (recipe.post_sequence[0].head.weight.grad is not None) == magnetic
    # The same runner must preserve absent gradients when no angles remain.
    for sizes in ([2], [1]):
        sparse = make_batch(random_molecules(107, sizes))
        _compare(_evaluate(runner, sparse), _evaluate(native, sparse), pairs)


def test_compiled_magnetic_only():
    """Select Ma inside the compiled graph to keep energy-only gradients absent.

    Selecting model(data)["Ma"] after the joint force trace leaves AOT free
    to materialize zeros for unused energy parameters. For moment supervision
    alone, stop the standard post-stack after AbsoluteLinearReadout.
    """
    native, variants = _models()
    recipe, pairs = variants[1]

    runner = compile_magnetic_moments(recipe, backend="aot_eager")
    batch = make_batch(random_molecules(109, [5, 4], density=0.16))
    expected = forward(native, batch, torch.float64, train=True)
    expected["Ma"].square().sum().backward()
    batch["Ra"].requires_grad_()
    actual = runner(batch)
    actual.square().sum().backward()
    _compare(actual, expected["Ma"], pairs)
    torch.testing.assert_close(batch["Ra"].grad, expected["Ra"].grad)
    assert all(p.grad is None for p in recipe.post_sequence[1].parameters())
    assert all(p.grad is None for p in recipe.blocks[-1].parameters())


def test_recipe_chgnet_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((RECIPE.parent / "recipes" / "recipe.schema.json").read_text())
    validator = jsonschema.Draft202012Validator(schema)
    _, params = recipe_pipeline(RECIPE)
    spec = dict(params["recipe"], channels=64, num_rbf=9, cutoff=5.)
    validator.validate(spec)
    spec["bond_graph"]["cutoff"] = 5.1
    with pytest.raises(ValueError, match="bond_graph"):
        check_recipe(spec)
    spec["bond_graph"]["cutoff"] = 3.
    ops = spec["blocks"]["update1"]["ops"]
    reduce = next(op for op in ops if isinstance(op, list) and op[1] == "row_sum")
    reduce[3] = "angle_center"
    with pytest.raises(ValueError, match="row_sum"):
        check_recipe(spec)
    reduce[3] = "angle_left"
    order = next(op for op in spec["blocks"]["seed"]["ops"] if op[1] == "fourier_basis")[-1]
    order["order"] = -1
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="fourier_basis"):
        check_recipe(spec)
