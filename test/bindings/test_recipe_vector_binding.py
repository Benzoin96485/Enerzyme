"""Native checkpoint, standalone vector programs and interaction-only replay."""

import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites, load_recipe
from ..helpers.recipe_basis import assert_basis_search
from ..helpers.recipe_line import CONFIG, binding_pair, schema
from ..helpers.recipe_polynomial import batch_for, check_graph, check_initial_vectors, check_parity, evaluate, exported_attention

NAMES = ("et", "visnet", "quinnet", "freecg")


def _pair(name, **options):
    defaults = dict(num_layers=2, num_heads=4)
    if name == "freecg":
        defaults["num_groups"] = 4
    native, bound = binding_pair(name, build_params=dict(dim_embedding=16, num_rbf=6), **{**defaults, **options})
    if name == "quinnet":
        with torch.no_grad():
            for block in native.blocks:
                block.module.ratio.uniform_(-0.4, 1.3)
    bound.load_state_dict(native.state_dict(), strict=True, assign=True)
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    return native, (bound, pairs)


@pytest.mark.parametrize(
    "name,options",
    [
        ("et", {}),
        ("et", dict(distance_influence="keys", vector_cutoff=False)),
        ("et", dict(distance_influence="values", include_self=False)),
        ("et", dict(num_layers=1, distance_influence="none", neighbor_embedding=False)),
        ("visnet", {}),
        ("visnet", dict(vertex_type="node", vecnorm_type="rms", trainable_vecnorm=True, lmax=1)),
        ("visnet", dict(vertex_type="edge", vecnorm_type="max_min", neighbor_embedding=False)),
        ("quinnet", {}),
        ("quinnet", dict(distance_influence="none", num_layers=1)),
        ("freecg", {}),
        ("freecg", dict(attention_enhancer="none", vertex_type="edge", shuffle_scale=0.0)),
        ("freecg", dict(attention_enhancer="max", vertex_type="node", num_groups=2)),
    ],
)
def test_exported(name, options):
    native, pair = _pair(name, **options)
    model, _ = pair
    spec = json.loads(json.dumps(model.block_recipe["template"]))
    schema(name)[0].validate(spec)
    check_recipe(spec)
    assert all(isinstance(block.fn, torch.fx.GraphModule) and not block.fn.state_dict() for block in model.blocks)
    variants = [pair, exported_attention(native, model)]
    check_parity(native, variants, "vectors")
    check_parity(native, variants, "directed")
    check_initial_vectors(native, variants)


@pytest.mark.parametrize("name", NAMES)
def test_hook_and_isolated_atom(name):
    native, pair = _pair(name, include_self=False)
    model, _ = pair
    check_parity(native, [pair], "isolated")
    check_parity(native, [pair], "images")
    compile_layers(model, enabled=False)
    data = batch_for("mixed")
    calls = []
    layer = model.blocks[0]
    with layer.fn.register_forward_hook(lambda *_: calls.append("bound")):
        with layer.module.register_forward_hook(lambda *_: calls.append("native")):
            evaluate(model, data)
        evaluate(model, data)
    assert calls == ["native", "bound"]


@pytest.mark.parametrize("name", NAMES)
def test_replay(name):
    native, (model, pairs) = _pair(name)
    data = batch_for("directed")
    expected = evaluate(native, data, vectors=True)
    compile_layers(model, policy=FusionPolicy(algebra=True))
    assert_basis_search(model.layer_plan.recipe_search.describe(), explain_rewrites(model, algebra=True),
                        range(2) if name == "et" else (), reads=2)
    with trace_fusions() as events:
        evaluate(model, data, vectors=True)
    event = next(row for row in events if row["workload"].get("sites") == ["layer0.transported:transport_sum"])
    row = dict(event, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, records=[row], algebra=True)))
    with trace_fusions() as replay:
        actual = evaluate(model, data, vectors=True)
    assert [r["workload"] for r in replay if r["selected"]] == [row["workload"]]
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close([q.grad for _, q in pairs], [p.grad for p, _ in pairs], atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("name", NAMES)
def test_fullgraph(name):
    _, variant = _pair(name)
    check_graph([variant])


def test_alignment_requires_scalar_channels():
    spec = load_recipe(CONFIG / "recipes/alignment_attention.yaml")
    ops = spec["blocks"]["attention"]["ops"]
    next(op for op in ops if op[1] == "channel_max")[2] = "carried"
    with pytest.raises(ValueError, match="channel_max"):
        check_recipe(spec)
