"""Declarative factorized scalar attention and coupled tensor updates."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

RECIPE = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_facto.yaml"


def _match(native, recipe):
    pairs = []

    def copy(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        pairs.extend((p, dst.get_parameter(name)) for name, p in src.named_parameters())

    copy(native.embed.linear, recipe.pre_sequence[2].projection.linear)
    copy(native.pre_sequence[native._direct_rbf_index], recipe.pre_sequence[3])
    copy(native.post_sequence, recipe.post_sequence)
    for block, program in zip(native.blocks, recipe.blocks, strict=True):
        fn = program.fn
        copy(block.norm, fn.op_s)
        copy(block.attention.query, fn.op_query)
        copy(block.attention.key, fn.op_key)
        copy(block.attention.value, fn.op_value)
        copy(block.attention.mix, fn.op_mixed)
        copy(block.feedback.mix, fn.op_feedback)
        copy(block.feedback.to_gate, fn.op_gate)
        copy(block.feedback.to_residual, fn.op_residual)
        for k in range(len(block.feedback.left)):
            copy(block.feedback.left[k], getattr(fn, f"op_left{k+1}"))
            copy(block.feedback.right[k], getattr(fn, f"op_right{k+1}"))
            if block.injection is not None:
                copy(block.injection.project[k], getattr(fn, f"op_project{k+1}"))
            if block.transport is not None:
                copy(block.transport.align[k], getattr(fn, f"op_align{k+1}"))
                copy(block.transport.message[k], getattr(fn, f"op_payload{k+1}"))
                copy(block.transport.gate[k], getattr(fn, f"op_transport_gate{k+1}"))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


def _models(transport=True):
    _, native_params, native_layers = deepcopy(get_ff_core("facto"))
    native_options = next(layer for layer in native_layers if layer["name"] == "Core")["params"]
    native_options.update(preset="custom", num_blocks=3, tensor_transport=transport)
    layers, params = recipe_pipeline(RECIPE)
    if not transport:
        # Remove the transport subgraph. Send injected tensors straight to the residual.
        for name in ("seed", "refine"):
            block = params["recipe"]["blocks"][name]
            ops = block["ops"]
            block["ops"] = [op for op in ops if not isinstance(op, dict) or op is ops[0]]
            for line in block["ops"][1:]:
                if line[0] in ("inc1", "inc2"):
                    line[2] = "injection" + line[0][-1]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(57)
        native = build("facto", native_layers, native_params).double()
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            assert recipe.feature_spec == native.feature_spec
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    fields = ("rbf", "edge_envelope_weight", "atom_feature", "isolated_atom_feature", "Ea", "E", "Fa")
    return {k: out[k].detach() for k in fields}


@pytest.mark.parametrize("transport", [False, True])
def test_recipe_facto(transport):
    native, variants = _models(transport)
    for case in ("batch", "asymmetric", "isolated"):
        batch = make_batch(random_molecules(108, [1] if case == "isolated" else [5, 4, 1]))
        if case == "asymmetric":
            keep = batch["idx_i"] < batch["idx_j"]
            for key in ("idx_i", "idx_j"):
                batch[key] = batch[key][keep]
        expected = _evaluate(native, batch)
        assert expected["atom_feature"].shape == (len(batch["Za"]), 32, 3)
        if case == "isolated":
            torch.testing.assert_close(expected["atom_feature"], expected["isolated_atom_feature"])
        elif transport:
            assert native.blocks[1].transport.align[0].weight.grad.norm() > 0
        for recipe, pairs in variants:
            for enabled in (False, True):
                compile_layers(recipe, enabled=enabled)
                actual = _evaluate(recipe, batch)
                torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
                for p, q in pairs:
                    assert (p.grad is None) == (q.grad is None)
                    if p.grad is not None:
                        torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


@torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
def test_facto_recipe_compiles():
    _, variants = _models()
    model = variants[1][0]
    batch = make_batch(random_molecules(109, [5, 3]))
    expected = _evaluate(model, batch)
    gradients = [p.grad for p in model.parameters()]
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    actual = _evaluate(compiled, batch)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close([p.grad for p in model.parameters()], gradients, atol=1e-10, rtol=1e-10)


def test_facto_recipe_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((RECIPE.parent / "recipes" / "recipe.schema.json").read_text())
    validator = jsonschema.Draft202012Validator(schema)
    _, params = recipe_pipeline(RECIPE)
    spec = dict(params["recipe"], channels=32, num_rbf=44, cutoff=6.0)
    validator.validate(spec)
    with pytest.raises(ValueError, match="isolated_references"):
        check_recipe(dict(spec, output_mode="feature"))
    scalar = spec["blocks"]["seed"]["ops"][0]["sequence"]
    for kind in ("repeat_channels", "coupled_rms"):
        op = next(line for line in scalar if line[1] == kind)
        previous, op[-1] = op[-1], 0
        assert not validator.is_valid(spec)
        with pytest.raises(ValueError, match=kind):
            check_recipe(spec)
        op[-1] = previous
    norm = next(line for line in scalar if line[1] == "coupled_rms")
    norm[3] = "x"
    with pytest.raises(ValueError, match="coupled_rms"):
        check_recipe(spec)


def test_isolated_branch_preserves_absent_gradients_on_a_mixed_graph():
    native, variants = _models()
    batch = make_batch(random_molecules(109, [5, 1]))

    def isolated(model):
        values = forward(model, batch, torch.float64, train=True)["isolated_atom_feature"]
        values.square().sum().backward()
        return values.detach()

    expected = isolated(native)
    assert native.blocks[0].attention.key.weight.grad is None
    assert native.blocks[0].attention.query.weight.grad.count_nonzero() == 0
    for model, pairs in variants:
        assert model.embed.shared_shift
        torch.testing.assert_close(isolated(model), expected)
        for p, q in pairs:
            assert (p.grad is None) == (q.grad is None)
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, atol=1.e-11, rtol=1.e-11)


def test_species_dependent_reference_keeps_disconnected_nodes():
    layers, params = recipe_pipeline(RECIPE)
    # A per-node residual makes the reference depend on the embedding.
    scalar = params["recipe"]["blocks"]["seed"]["ops"][0]["sequence"]
    next(op for op in scalar if op[0] == "gated")[3] = "x"
    # The pooled edge sum must remain live as well.
    position = next(i for i, op in enumerate(scalar) if op[0] == "mixed")
    scalar.insert(position, ["with_neighbors", "add", "gated", "pooled"])
    scalar[position + 1][2] = "with_neighbors"
    model = build("recipe", layers, params).double()
    assert not model.embed.shared_shift
    batch = make_batch(random_molecules(109, [5, 1]))
    output = forward(model, batch, torch.float64, train=True)
    empty = dict(batch, idx_i=batch["idx_i"][:0], idx_j=batch["idx_j"][:0])
    expected = forward(model, empty, torch.float64, train=True)
    torch.testing.assert_close(output["isolated_atom_feature"], expected["atom_feature"])
