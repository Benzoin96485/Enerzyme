"""Full-edge message passing with independently configurable O(3) multiplicities."""

import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.recipe import check_recipe
from ..helpers.recipe_forces import fullgraph_forces
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config"


@torch.no_grad()
def _map(native, recipe):
    pairs = []

    def copy(src, dst):
        for name, p in src.named_parameters():
            q = dst.get_parameter(name)
            q.copy_(p)
            pairs.append((p, q))

    recipe.pre_sequence.load_state_dict(native.pre_sequence.state_dict())
    copy(native.pre_sequence, recipe.pre_sequence)
    for block, program in zip(native.blocks, recipe.blocks, strict=True):
        m, u, fn = block.message, block.update, program.fn
        copy(m.scalar_mlp[0], fn.op_project)
        copy(m.scalar_mlp[2], fn.op_filters)
        copy(m.rbf_lin, fn.op_distance)
        copy(u.update_U, fn.op_u)
        copy(u.update_V, fn.op_v_map)
        copy(u.update_mlp[0], fn.op_update)
        copy(u.update_mlp[2], fn.op_values)
        copy(u.dot_lin, fn.op_dot_lin)
    copy(native.head.output.out_mlp[0], recipe.post_sequence[0].head[0])
    copy(native.head.output.out_mlp[2], recipe.post_sequence[0].head[1])
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    assert len(pairs) == len(list(recipe.parameters())) == len(list(native.parameters()))
    return pairs


def _models():
    pytest.importorskip("xequinet.nn.model")
    layers, params = recipe_pipeline(CONFIG / "recipe_xpainn.yaml")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(62)
        native = build("xpainn").double()
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            variants.append((recipe, _map(native, recipe)))
        return native, variants


def _evaluate(model, batch, compiled=False):
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, batch) if compiled else forward(model, batch, torch.double, train=True)
    loss = out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()
    loss.backward()
    return {k: out[k].detach() for k in ("rbf", "edge_harmonics", "edge_envelope_weight", "E", "Fa")}


@pytest.fixture(scope="module")
def stack():
    return _models()


@pytest.mark.parametrize("case", ("mixed", "periodic", "empty"))
def test_full_edge_graph(stack, case):
    native, variants = stack
    batch = make_batch(random_molecules(107, [1] if case == "empty" else [5, 4, 1], density=0.12))
    if case == "periodic":
        offsets = torch.zeros((len(batch["idx_i"]), 3), dtype=torch.double)
        offsets[:2, 0] = torch.tensor([9., -0.8])
        batch["offsets"] = offsets
    expected = _evaluate(native, batch)
    assert len(expected["rbf"]) == len(batch["idx_i"])
    if case == "periodic":
        # The upstream cosine is periodic. Retain the edge and evaluate
        # its literal window even beyond cutoff, without an implicit mask.
        z = batch["Ra"][batch["idx_j"][0]] - batch["Ra"][batch["idx_i"][0]] + offsets[0]
        assert z.norm() > 5.
        torch.testing.assert_close(expected["edge_envelope_weight"][0, 0], (torch.cos(torch.pi * z.norm() / 5.) + 1) / 2)
    for recipe, pairs in variants:
        plan = explain_layers(recipe)
        assert [len(g) for g in plan["projections"]] == ([3] if recipe.recipe_plan["optimize"] else [])
        for enabled in (False, True):
            result = _evaluate(compile_layers(recipe, enabled=enabled), batch)
            torch.testing.assert_close(result, expected, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                torch.testing.assert_close(p.grad, q.grad, atol=1e-9, rtol=1e-9)


def test_full_graph(stack):
    native, variants = stack
    model, pairs = variants[-1]
    batch = make_batch(random_molecules(107, [5, 4], density=0.12))
    try:
        torch.compiler.reset()
        expected = _evaluate(native, batch)
        result = _evaluate(model, batch, compiled=True)
        torch.testing.assert_close(result, expected, atol=1e-10, rtol=1e-10)
        for p, q in pairs:
            torch.testing.assert_close(p.grad, q.grad, atol=1e-9, rtol=1e-9)
    finally:
        torch.compiler.reset()


def test_original_edges_require_matching_basis():
    layers, params = recipe_pipeline(CONFIG / "recipe_xpainn.yaml")
    layers[1] = {"name": "GaussianRBF", "params": {"apply_cutoff_fn": False}}
    with pytest.raises(ValueError, match="short-range RBF"):
        build("recipe", layers, params)


def test_packed_ports():
    schema = json.loads((CONFIG / "recipes" / "recipe.schema.json").read_text())
    _, params = recipe_pipeline(CONFIG / "recipe_xpainn.yaml")
    spec = dict(params["recipe"], channels=128, num_rbf=20, cutoff=5.)
    pytest.importorskip("jsonschema").Draft202012Validator(schema).validate(spec)
    state, _ = check_recipe(spec)
    assert state["moments"].shape == (480,)
    with pytest.raises(ValueError, match="short-range"):
        check_recipe(dict(spec, window_input="cutoff_values_sr"))
    spec["embedding_inputs"]["edge_harmonics"]["irreps"] = "128x0e + 64x1o"
    with pytest.raises(ValueError, match="gates"):
        check_recipe(spec)
