"""Export bounded attention, rebind its weights and exercise coordinate derivatives."""

import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites
from ..helpers.recipe_forces import fullgraph_forces
from ..helpers.recipe_line import CONFIG, binding_pair, schema
from ..helpers.recipe_polynomial import copy_module
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

NAMES = ("e2former", "e2former_lsr", "e2former_v2")


def _pair(name, **options):
    settings = dict(
        num_layers=1,
        max_neighbors=2,
        num_attn_heads=2,
        attn_scalar_head=6,
        ffn_hidden_channels=14,
        irreps_node_embedding="8x0e+8x1e+8x2e",
        irreps_head="4x0e+4x1e+4x2e",
        grid_resolution=8,
    )
    if name == "e2former_lsr":
        settings.update(fragment_mode="precomputed", long_layers=2, long_max_neighbors=3)
    native, bound = binding_pair(
        name, build_params=dict(dim_embedding=11, num_rbf=7, e3nn_codegen="fx"), **{**settings, **options}
    )
    with torch.no_grad():
        alpha = native.blocks[0].module.ga.alpha_module
        if hasattr(alpha, "query_linear"):
            alpha.query_linear.weight.add_(0.2)
    bound.load_state_dict(native.state_dict(), strict=True, assign=True)
    assert all(isinstance(b.fn, torch.fx.GraphModule) and not b.fn.state_dict() for b in bound.blocks)
    return native, bound


def _batch(isolated=False):
    if isolated:
        data = make_batch(random_molecules(108, [1]))
        data["cluster_ids"] = torch.zeros(1, dtype=torch.long)
        return data
    data = make_batch(random_molecules(108, [5, 4, 1]))
    data["cluster_ids"] = torch.tensor([0, 1, 0, 2, 2, 1, 1, 0, 0, 0])
    # More than K neighbors, a directed list and shifted periodic images.
    keep = data["idx_i"] < data["idx_j"]
    for k in ("idx_i", "idx_j"):
        data[k] = data[k][keep]
    data["offsets"] = torch.zeros(len(data["idx_i"]), 3, dtype=torch.double)
    data["offsets"][::3, 0] = 0.25
    return data


def _evaluate(model, data, *, compiled=False):
    model.zero_grad(set_to_none=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(23)
        out = fullgraph_forces(model, data) if compiled else forward(model, data, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - data["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("atom_embedding", "rbf", "atom_sphere_feature", "atom_feature", "E", "Fa")}


def _compare(native, other, pairs, data, compiled=False):
    expected = _evaluate(native, data)
    actual = _evaluate(other, data, compiled=compiled)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    for p, q in pairs:
        if p.grad is None:
            assert q.grad is None
        else:
            torch.testing.assert_close(q.grad.reshape_as(p), p.grad, atol=1e-9, rtol=1e-9)


@torch.no_grad()
def _export(native, bound):
    info = bound.block_recipe
    name = info["preset"]
    spec = json.loads(json.dumps(info["template"]))
    schema(name)[0].validate(spec)
    check_recipe(spec)
    layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    params.update(recipe=spec, dim_embedding=spec["channels"], num_rbf=spec["num_rbf"], cutoff_sr=spec["cutoff"])
    recipe = build("recipe", layers, params).double()
    assert recipe.feature_spec == native.feature_spec
    pairs = copy_module(native.pre_sequence, recipe.pre_sequence) + copy_module(
        native.post_sequence, recipe.post_sequence
    )
    owners = [(native.embed, info["embedding_bindings"]), *zip(native.blocks, info["bindings"].values(), strict=True)]
    for block, (owner, paths) in zip(recipe.blocks, owners, strict=True):
        for key, op in block.fn.named_children():
            label = key.removeprefix("op_")
            if label in info["head_bindings"]:
                original = native.head.get_submodule(info["head_bindings"][label])
            elif label in paths:
                if paths[label].endswith(".alpha_dot"):
                    source = owner.get_parameter(paths[label])
                    op.weight.copy_(source)
                    pairs.append((source, op.weight))
                    continue
                original = owner.get_submodule(paths[label])
            else:
                assert not list(op.parameters())
                continue
            source = original.state_dict()
            op.load_state_dict({k: source[k].reshape_as(v) for k, v in op.state_dict().items()}, strict=True)
            pairs.extend((original.get_parameter(k), p) for k, p in op.named_parameters())
    dormant = {
        b.module.ga.alpha_module.alpha_dot
        for b in native.blocks
        if hasattr(b, "module") and b.module.ga.tp_type == "QK_alpha"
    }
    if name == "e2former_lsr":
        inactive = (
            (native.head.norm,)
            if native.long_layers
            else (native.head.norm_short, native.head.norm_long, native.head.fuse)
        )
        for module in inactive:
            dormant.update(module.parameters())
    if native.embed.use_frames:
        for b in native.blocks:
            table = b.module.ga.attention_order_module.first_order_tp.so2_tp
            dormant.update((table.selected_idx, table.CG_weight))
            torch.testing.assert_close(table.selected_idx, recipe.embed.axial.index)
            torch.testing.assert_close(table.CG_weight, recipe.embed.axial.weight)
    assert {p for p, _ in pairs} == set(native.parameters()) - dormant
    assert {q for _, q in pairs} == set(recipe.parameters())
    return recipe, pairs


@pytest.mark.parametrize(
    "name,options",
    [
        ("e2former", dict(num_layers=2, use_atom_edge_embedding=False, norm_layer="layer_norm_sh")),
        ("e2former", dict(attn_type="zero-order", use_gate_act=True, alpha_drop=0.12)),
        ("e2former", dict(attn_type="second-order", use_grid_mlp=True)),
        ("e2former", dict(tp_type="dot_alpha")),
        ("e2former_lsr", dict(tp_type="dot_alpha_small")),
        # At least two non-self fragments must compete for a nonzero logit gradient.
        ("e2former_lsr", dict(fragment_mode="single_linkage", min_nodes_per_group=2)),
        ("e2former_v2", dict(tp_type="dot_alpha")),
        ("e2former_lsr", {}),
        ("e2former_lsr", dict(long_layers=0, use_sep_s2_act=False)),
        ("e2former_v2", dict(num_layers=2, irreps_node_embedding="8x0e+8x1e", irreps_head="3x0e+3x1e")),
    ],
)
def test_export(name, options):
    native, bound = _pair(name, **options)
    data = _batch()
    backends = getattr(bound, "_force_training_backends", {})
    for dtype in (torch.float32, torch.float64):
        assert backends.get(("cpu", dtype)) == ("aot_eager" if getattr(native, "long_layers", 0) else None)
    recipe, pairs = _export(native, bound)
    compile_layers(bound)
    _compare(native, bound, zip(native.parameters(), bound.parameters(), strict=True), data)
    _compare(native, recipe, pairs, data)
    if name == "e2former_lsr" and native.long_layers:
        alpha = native.blocks[-1].module.ga.alpha_module
        parameter = alpha.key_linear.weight if hasattr(alpha, "key_linear") else alpha.alpha_dot
        assert parameter.grad.norm() > 0


@pytest.mark.parametrize("name", NAMES)
def test_hook_and_isolated(name):
    native, bound = _pair(name)
    _compare(native, bound, zip(native.parameters(), bound.parameters(), strict=True), _batch(True))
    calls = []
    layer = bound.blocks[0]
    with layer.fn.register_forward_hook(lambda *_: calls.append("recipe")):
        with layer.module.ga.alpha_module.query_linear.register_forward_hook(lambda *_: calls.append("native")):
            _evaluate(bound, _batch())
        _evaluate(bound, _batch())
    assert calls == ["native", "recipe"]


@pytest.mark.parametrize("name", NAMES)
def test_replay_and_fullgraph(name):
    native, bound = _pair(name)
    data = _batch()
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    assert bound.layer_plan.recipe_search.describe() == explain_rewrites(bound, algebra=True)
    with trace_fusions() as events:
        _evaluate(bound, data)
    sites = [e for e in events if e["workload"]["rule"] == "recipe_contractions"]
    assert {e["workload"]["architecture"] for e in sites} == {name}
    event = max(sites, key=lambda e: len(e["workload"]["sites"]))
    assert any("neighbor_qk" in site for site in event["workload"]["sites"])
    if name == "e2former_v2":
        assert any("paired_neighbor_sum" in site for site in event["workload"]["sites"])
        assert bound._cuda_force_training_option == {"force_pointwise_cat": True}
        assert bound._cuda_force_training_option_dtype == torch.float32
    record = dict(event, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(bound, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as replay:
        _compare(native, bound, pairs, data)
    assert [r["workload"] for r in replay if r["selected"]] == [record["workload"]]
    try:
        torch.compiler.reset()
        _compare(native, bound, pairs, data, compiled=True)
    finally:
        torch.compiler.reset()


def test_directional_fragment_checks_and_fullgraph():
    native, bound = _pair("e2former_lsr", long_layers=1, tp_type="dot_alpha_small")
    try:
        torch.compiler.reset()
        _compare(native, bound, zip(native.parameters(), bound.parameters(), strict=True), _batch(), compiled=True)
    finally:
        torch.compiler.reset()
    spec = bound.block_recipe["template"]
    validator = schema("e2former_lsr")[0]
    ops = spec["blocks"]["long1"]["ops"]
    projection = next(line for line in ops if line[1] == "so3_linear")
    assert projection[0] == ["qmap", "kmap"]
    second = projection.pop(3)
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="so3_linear needs 1 output"):
        check_recipe(spec)
    projection.insert(3, "fragment_scalar")
    with pytest.raises(ValueError, match="matching global spherical"):
        check_recipe(spec)
    projection[3] = second
    harmonics = next(line for line in ops if line[1] == "neighbor_harmonics")
    harmonics[-1] = "invalid"
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="invalid neighbor_harmonics"):
        check_recipe(spec)


def test_unsupported_options_are_explicit():
    with pytest.raises(ValueError, match="proj_drop=0"):
        _pair("e2former", proj_drop=0.2)
