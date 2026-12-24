"""Geodite as editable node, polynomial, attention and edge operations."""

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

RECIPE = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_geodite.yaml"


def _match(native, recipe):
    pairs = []

    def copy(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        pairs.extend((p, dst.get_parameter(name)) for name, p in src.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    seed = recipe.blocks[0].fn
    node = native.embed.node_init
    copy(node.neighbor_embedding, seed.op_neighbor)
    copy(node.radial_proj.linear, seed.op_radial)
    copy(node.density.linear, seed.op_node_density)
    copy(node.update[0].linear, seed.op_update)
    copy(node.update[1].linear, seed.op_initial)
    copy(native.embed.edge_init.radial_proj.linear, seed.op_edge_radial)
    for block, program in zip(native.blocks, recipe.blocks, strict=True):
        fn, msg, coupling = program.fn, block.message, block.coupling
        copy(msg.norm, fn.op_s)
        copy(msg.query.linear, fn.op_query)
        copy(msg.key.linear, fn.op_key)
        copy(msg.edge_attention.linear, fn.op_edge_logits)
        copy(msg.edge_filter.linear, fn.op_edge_filter)
        copy(msg.scalar_filter[0].linear, fn.op_filter_hidden)
        copy(msg.scalar_filter[1].linear, fn.op_filter_out)
        copy(msg.value[0].linear, fn.op_value_hidden)
        copy(msg.value[1].linear, fn.op_value)
        copy(msg.density.linear, fn.op_density)
        if msg.update_edges:
            copy(msg.value_query.linear, fn.op_value_query)
            copy(msg.value_key[0].linear, fn.op_value_key1)
            copy(msg.value_key[1].linear, fn.op_value_key2)
            copy(msg.edge_gate[0], fn.op_edge_norm)
            copy(msg.edge_gate[1].linear, fn.op_edge_gate)
            copy(msg.edge_mlp[0].linear, fn.op_edge_hidden)
            copy(msg.edge_mlp[1].linear, fn.op_edge_out)
        copy(coupling.mix.linear, fn.op_mixed)
        copy(coupling.gate[0].linear, fn.op_gate_hidden)
        copy(coupling.gate[1].linear, fn.op_gate_out)
    assert len(pairs) == len(set(native.parameters())) == len(set(recipe.parameters()))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


def _models(heads=4):
    layers, params = recipe_pipeline(RECIPE)
    _, native_params, native_layers = deepcopy(get_ff_core("geodite"))
    native_params["dim_embedding"] = params["dim_embedding"]
    core = next(layer for layer in native_layers if layer["name"] == "Core")
    core["params"] = dict(num_layers=2, num_heads=heads, attn_dropout=0.0)
    if heads != 4:
        # Edit the attention expression shared by both independent blocks.
        seed = params["recipe"]["blocks"]["seed"]["ops"]
        sequence = next(item["sequence"] for item in seed if isinstance(item, dict))
        next(op for op in sequence if op[1] == "head_dot")[-1] = heads
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(32)
        native = build("geodite", native_layers, native_params).double()
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            assert recipe.feature_spec == native.feature_spec
            assert recipe.embed.isolated_nodes
            for block in recipe.recipe_plan["blocks"].values():
                assert ("transport_sum tensor_sum" in block["rewrites"]) is optimize
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _evaluate(model, batch, reference_only=False, *, compiled=False):
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, batch) if compiled else forward(model, batch, torch.float64, train=True)
    if reference_only:
        loss = out["isolated_atom_feature"].square().sum()
    else:
        loss = out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()
    loss.backward()
    fields = ("rbf", "atom_feature", "isolated_atom_feature", "atom_steerable_feature", "Ea", "E", "Fa")
    return {k: out[k].detach() for k in fields}


def _gradients(pairs):
    for p, q in pairs:
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(q.grad, p.grad, atol=1.e-9, rtol=1.e-9)


@pytest.mark.parametrize("heads", [4, 2])
def test_recipe_geodite(heads):
    native, variants = _models(heads)
    for case in ("batch", "asymmetric", "isolated", "reference_only"):
        batch = make_batch(random_molecules(38, [1] if case == "isolated" else [5, 4, 1]))
        if case == "asymmetric":
            keep = batch["idx_i"] < batch["idx_j"]
            for key in ("idx_i", "idx_j"):
                batch[key] = batch[key][keep]
        expected = _evaluate(native, batch, case == "reference_only")
        assert expected["atom_steerable_feature"].shape == (len(batch["Za"]), 8, 16)
        assert expected["isolated_atom_feature"].shape == (len(batch["Za"]), 16, 2)
        if case == "reference_only":
            assert native.embed.node_init.neighbor_embedding.weight.grad is None
            assert native.blocks[0].message.query.linear.weight.grad is None
            assert native.blocks[0].coupling.mix.linear.weight.grad.count_nonzero() == 0
        elif case == "isolated":
            assert expected["E"].count_nonzero() == 0
        else:
            assert native.blocks[0].message.value_key[1].linear.weight.grad.norm() > 0
        for recipe, pairs in variants:
            for enabled in (False, True):
                compile_layers(recipe, enabled=enabled)
                actual = _evaluate(recipe, batch, case == "reference_only")
                torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
                _gradients(pairs)


def test_geodite_recipe_compiles():
    _, variants = _models()
    model = variants[1][0]
    batch = make_batch(random_molecules(39, [5, 3, 1]))
    expected = _evaluate(model, batch)
    grads = [p.grad for p in model.parameters()]
    actual = _evaluate(model, batch, compiled=True)
    torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
    torch.testing.assert_close([p.grad for p in model.parameters()], grads, atol=1.e-9, rtol=1.e-9)


def test_isolated_reference_fallback_exposes_only_physical_angular_rows():
    layers, params = recipe_pipeline(RECIPE)
    # A local operation outside the specialization leaves two sets of nodes.
    seed = params["recipe"]["blocks"]["seed"]["ops"]
    next(op for op in seed if isinstance(op, list) and op[0] == "activated")[1] = "sigmoid"
    model = build("recipe", layers, params).double()
    assert not model.embed.isolated_nodes
    batch = make_batch(random_molecules(38, [4, 1]))
    empty = dict(batch, idx_i=batch["idx_i"][:0], idx_j=batch["idx_j"][:0])
    mixed = forward(model, batch, torch.float64)
    isolated = forward(model, empty, torch.float64)
    torch.testing.assert_close(mixed["isolated_atom_feature"], isolated["isolated_atom_feature"])
    assert mixed["atom_steerable_feature"].shape == (5, 8, 16)
    assert isolated["atom_steerable_feature"].count_nonzero() == 0


def test_geodite_recipe_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((RECIPE.parent / "recipes" / "recipe.schema.json").read_text())
    validator = jsonschema.Draft202012Validator(schema)
    _, params = recipe_pipeline(RECIPE)
    spec = dict(params["recipe"], channels=16, num_rbf=12, cutoff=6.0)
    validator.validate(spec)
    ops = spec["blocks"]["seed"]["ops"]
    for kind in ("polynomial_harmonics", "tensor_rms"):
        op = next(line for line in ops if isinstance(line, list) and line[1] == kind)
        previous, op[-1] = op[-1], 0
        assert not validator.is_valid(spec)
        with pytest.raises(ValueError, match=kind):
            check_recipe(spec)
        op[-1] = previous
    op = next(line for line in ops if isinstance(line, list) and line[0] == "score2")
    op[-1] = "axis1"
    with pytest.raises(ValueError, match="rejection_inner"):
        check_recipe(spec)
    op[-1] = "axis2"
    with pytest.raises(ValueError, match="isolated_references"):
        check_recipe(dict(spec, output_features={"isolated_atom_feature": "steerable"}))
