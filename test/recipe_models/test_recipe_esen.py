"""eSEN with shared endpoint features, polynomial taper and spectral gates."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.esen.native import DEFAULT_LAYER_PARAMS
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from ..helpers.recipe_forces import fullgraph_forces
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config"


@torch.no_grad()
def _match(native, recipe):
    pairs = []

    def copy(source, target):
        state = source.state_dict()
        target.load_state_dict({k: state[k].reshape_as(v) for k, v in target.state_dict().items()}, strict=True)
        pairs.extend((source.get_parameter(name), p) for name, p in target.named_parameters())

    def convolution(source, target):
        copy(source.fc_m0, target.fc_m0)
        for a, b in zip(source.so2_m_conv, target.so2_m_linear, strict=True):
            copy(a.fc, b.fc)

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    seed = recipe.blocks[0].fn
    copy(native.embed.projection, seed.op_projection)
    copy(native.embed.source, seed.op_source)
    copy(native.embed.target, seed.op_target)
    copy(native.embed.degree.rad_func, seed.op_radial)
    for layer, target in zip(native.blocks, recipe.blocks[1:], strict=True):
        m, fn = layer.module, target.fn
        copy(m.norm_1, fn.op_normalized)
        copy(m.edge_wise.so2_conv_1.rad_func, fn.op_radial)
        convolution(m.edge_wise.so2_conv_1, fn.op_so2_conv_1)
        convolution(m.edge_wise.so2_conv_2, fn.op_so2_conv_2)
        copy(m.norm_2, fn.op_pre)
        if hasattr(m.atom_wise, "mlp"):
            copy(m.atom_wise.mlp[0], fn.op_up)
            copy(m.atom_wise.mlp[2], fn.op_hidden)
            copy(m.atom_wise.mlp[4], fn.op_down)
        else:
            copy(m.atom_wise.scalar_mlp[0], fn.op_projected)
            copy(m.atom_wise.linear_1, fn.op_up)
            copy(m.atom_wise.linear_2, fn.op_down)
    copy(native.head.norm, recipe.blocks[-1].fn.op_norm)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    assert len(pairs) == len(list(native.parameters())) == len(list(recipe.parameters()))
    return pairs


def _models(mmax=2, *, grid=False):
    layers, params = recipe_pipeline(CONFIG / "recipe_esen.yaml")
    defaults = deepcopy(DEFAULT_LAYER_PARAMS)
    if mmax == 1:
        defaults[3]["params"]["mmax"] = mmax
        spec = params["recipe"]
        spec["sphere"]["mmax"] = mmax
        # Five retained (degree, absolute order) groups per endpoint.
        # eSEN uses a literal transpose without the truncated-order rescaling.
        seed = spec["blocks"]["seed"]["ops"]
        next(op for op in seed if op[1] == "rotate_inv")[1] = "rotate_transpose"
        flow = spec["blocks"]["first"]["ops"][0]["sequence"]
        next(op for op in flow if op[1] == "rotate_inv")[1] = "rotate_transpose"
        next(op for op in flow if op[1] == "radial_mlp")[-1][-1] = "10C"
    if grid:
        defaults[3]["params"].update(act_type="s2", mlp_type="grid")
        edge, atom = [part["sequence"] for part in params["recipe"]["blocks"]["first"]["ops"]]
        first = next(i for i, op in enumerate(edge) if op[1] == "so2_linear")
        edge[first][-1]["extra"] = ["C"]
        edge[first + 1:first + 2] = [
            ["scalars", "silu", "gates"],
            ["grid", "s2_grid", "so2_conv_1", {"normalization": "component", "rescale_by_mmax": True}],
            ["edge_act", "silu", "grid"],
            ["edge_out", "s2_project", "edge_act"],
            ["activated", "replace_scalar", "edge_out", "scalars"],
        ]
        atom[1:-1] = [
            ["node_grid", "s2_grid", "pre", {"normalization": "component"}],
            ["up", "linear_no_bias", "node_grid", {"width": "C", "init": "torch"}],
            ["act", "silu", "up"],
            ["hidden", "linear_no_bias", "act", {"width": "C", "init": "torch"}],
            ["activated_node", "silu", "hidden"],
            ["down", "linear_no_bias", "activated_node", {"width": "C", "init": "torch"}],
            ["node_out", "s2_project", "down"],
        ]
        atom[-1][-1] = "node_out"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(39)
        native = build("esen", defaults).double()
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            assert recipe.feature_spec == native.feature_spec
            if mmax == 2:
                plan = recipe.recipe_plan["blocks"]
                assert ("zonal_inverse global_value" in plan["seed"]["rewrites"]) == optimize
                for name in ("first", "second"):
                    assert ("rotated_sum aggregate" in plan[name]["rewrites"]) == optimize
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(case):
    mols = random_molecules(108, [1] if case == "isolated" else [5, 4, 1])
    if case == "sparse":
        for mol in mols:
            mol["Ra"] *= 2.5
    batch = make_batch(mols)
    if case == "directed":
        keep = batch["idx_i"] < batch["idx_j"]
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][keep]
    return batch


def _evaluate(model, batch, *, compiled=False):
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, batch) if compiled else forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {
        k: out[k].detach()
        for k in ("atom_embedding", "rbf", "atom_feature", "atom_sphere_feature", "Ea", "E", "Fa")
    }


def _check(expected, actual, pairs):
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    for p, q in pairs:
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(q.grad.reshape_as(p), p.grad, atol=1e-9, rtol=1e-9)


@pytest.fixture(scope="module")
def models():
    return _models()


@pytest.mark.parametrize("case", ["mixed", "directed", "sparse", "isolated"])
def test_esen_recipe(models, case):
    native, variants = models
    batch = _batch(case)
    expected = _evaluate(native, batch)
    assert expected["atom_sphere_feature"].shape == (len(batch["Ra"]), 9, 16)
    if case == "isolated":
        assert native.embed.source.weight.grad is None
        assert native.blocks[0].module.edge_wise.so2_conv_1.rad_func.net[0].weight.grad is None
    else:
        assert expected["Fa"].norm() > 0
        assert native.embed.source.weight.grad.norm() > 0
    for model, pairs in variants:
        for enabled in (False, True):
            _check(expected, _evaluate(compile_layers(model, enabled=enabled), batch), pairs)


@pytest.mark.parametrize("mmax,grid", [(1, False), (1, True), (2, True)])
def test_esen_order_and_activation_edits(mmax, grid):
    native, variants = _models(mmax=mmax, grid=grid)
    batch = _batch("directed")
    expected = _evaluate(native, batch)
    for model, pairs in variants:
        _check(expected, _evaluate(model, batch), pairs)


def test_esen_prepared_graph(models):
    native, variants = models
    batch = _batch("mixed")
    expected = _evaluate(native, batch)
    model, pairs = variants[-1]
    try:
        torch.compiler.reset()
        _check(expected, _evaluate(model, batch, compiled=True), pairs)
    finally:
        torch.compiler.reset()


def test_esen_schema():
    jsonschema = pytest.importorskip("jsonschema")
    _, params = recipe_pipeline(CONFIG / "recipe_esen.yaml")
    spec = dict(params["recipe"], channels=16, num_rbf=8, cutoff=6.)
    schema = json.loads((CONFIG / "recipes" / "recipe.schema.json").read_text())
    jsonschema.Draft202012Validator(schema).validate(spec)
    edge = spec["blocks"]["first"]["ops"][0]["sequence"]
    next(op for op in edge if op[1] == "so2_linear")[-1]["extra"] = ["C"]
    with pytest.raises(ValueError, match="sphere_gate needs"):
        check_recipe(spec)
