"""Native Allegro taps, standalone pair programs and receiver-sum replay."""

import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites
from enerzyme.models.mp.recipe.optimize import subprogram
from ..helpers.recipe_line import CONFIG, _match, binding_pair, check_values, images, schema
from enerzyme.diagnostics.harness import build, recipe_pipeline
from ..recipe_models.test_recipe_allegro import _batch, _evaluate


def _pair(**options):
    native, bound = binding_pair(
        "allegro",
        build_params=dict(dim_edge=8, num_rbf=5, avg_num_neighbors=3.7, cutoff_sr=4.7, e3nn_codegen="fx"),
        num_scalar_features=7, num_tensor_features=3, scalar_embed_mlp_width=9, latent_mlp_width=11,
        **options,
    )
    for block in bound.blocks:
        assert isinstance(block.fn, torch.fx.GraphModule) and not block.fn.state_dict()
        assert sum(node.target is torch.cat for node in block.fn.graph.nodes) == 1
    return native, bound


def _export(native, bound):
    info = bound.block_recipe
    spec = json.loads(json.dumps(info["template"]))
    schema("allegro")[0].validate(spec)
    check_recipe(spec)
    assert spec["num_rbf"] == 5 and spec["cutoff"] == 4.7
    layers, params = recipe_pipeline(CONFIG / "recipe_allegro.yaml")
    params.update(recipe=spec, dim_embedding=spec["channels"], dim_edge=native.dim_edge,
                  num_rbf=spec["num_rbf"], cutoff_sr=spec["cutoff"])
    for layer in layers:
        if layer["name"] == "EdgeReadout":
            layer["params"]["hidden_layers_width"] = native.readout_hidden_width
        if layer["name"] == "EdgeEnergyReduce":
            layer["params"]["avg_num_neighbors"] = native.avg_num_neighbors
    model = build("recipe", layers, params).double()

    def transfer(source, target, copy):
        fn = target.blocks[0].fn
        roots = [source.embed, *source.blocks]
        paths = [info["embedding_bindings"], *info["bindings"].values()]
        for root, group in zip(roots, paths, strict=True):
            for label, path in group.items():
                if hasattr(fn, f"op_{label}"):
                    copy(root.get_submodule(path), getattr(fn, f"op_{label}"))

    return model, _match(native, model, transfer)


@pytest.mark.parametrize("options", [
    dict(num_layers=1, l_max=0, scalar_embed_mlp_depth=0, latent_mlp_depth=0),
    dict(num_layers=3, l_max=2, nonlinearity="mish", tp_path_channel_coupling=False,
         weight_individual_irreps=False, scalar_embed_mlp_depth=2, latent_mlp_depth=2),
    dict(num_layers=3, parity=False, nonlinearity="gelu"),
    dict(num_layers=2, l_max=5),
    dict(nonlinearity="ssp"), dict(nonlinearity="tanh"), dict(nonlinearity="none"),
])
def test_pair_history_and_export(options):
    native, bound = _pair(**options)
    variants = [(bound, list(zip(native.parameters(), bound.parameters(), strict=True))), _export(native, bound)]
    check_values(native, variants, images())


def test_partial_split_boundary_can_drop_only_dead_siblings():
    _, bound = _pair()
    _, programs = check_recipe(bound.block_recipe["template"])
    program = programs["local"]
    # Pair 2 still reads x0 but does not need its sibling w0 from pair 1.
    inputs, outputs = bound.block_recipe["interaction_ports"]["pair2"]
    part = subprogram(program, outputs, inputs=inputs)
    assert "x0" in inputs and "w0" not in inputs
    assert not any("w0" in op.outputs for op in part.ops)
    with pytest.raises(ValueError, match="cannot split"):
        subprogram(program, ("x0", "w0"), inputs=("x0",))


def _compare(native, bound, data):
    torch.testing.assert_close(_evaluate(bound, data), _evaluate(native, data), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close([p.grad for p in bound.parameters()], [p.grad for p in native.parameters()],
                               atol=1e-9, rtol=1e-9)


def test_live_normalizer_hooks_and_fullgraph():
    native, bound = _pair()
    for model in (native, bound):
        model.embed.neighbor_scale.mul_(0.43)
    block, calls = bound.blocks[0], []
    with block.fn.register_forward_hook(lambda *_: calls.append("recipe")):
        with block.latent.net.register_forward_hook(lambda *_: calls.append("native")):
            _compare(native, bound, images())
        _compare(native, bound, _batch("asymmetric", "cpu"))
    assert calls == ["native", "recipe"]
    _compare(native, bound, _batch("isolated", "cpu"))
    try:
        torch.compiler.reset()
        check_values(native, [(bound, list(zip(native.parameters(), bound.parameters(), strict=True)))],
                     images(), compiled=True)
    finally:
        torch.compiler.reset()


def test_replay_weights_before_center_reduction_without_core_rbf():
    native, bound = _pair(num_layers=3)
    data = _batch("asymmetric", "cpu")
    assert not bound.requires.rbf
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    assert bound.layer_plan.recipe_search.describe() == explain_rewrites(bound, algebra=True)
    with trace_fusions() as events:
        _evaluate(bound, data)
    row = next(r for r in events if r["workload"].get("operations") == ["weighted_channels_sum"] * 3)
    # Three temporary banks of three channels each, with one scalar and a vector.
    assert row["workspace_bytes"] == len(data["Za"]) * 3 * 3 * 4 * data["Ra"].element_size()
    record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(bound, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as replay:
        _compare(native, bound, data)
    assert any(r["selected"] and r["workload"] == row["workload"] for r in replay)


def test_channel_product_rejects_invalid_sharing():
    validator, spec = schema("allegro")
    product = next(op for op in spec["blocks"]["local"]["ops"] if op[1] == "channel_product")
    product[-1] = dict(out=product[-1], path_channel_coupling=1)
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="path_channel_coupling"):
        check_recipe(spec)


def test_direct_pairs_without_species_use_receiver_extent():
    native, bound = _pair()
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    # Two edges whose center labels do not fit on the edge axis.
    args = (torch.arange(16, dtype=torch.double).view(2, 8) / 16,
            torch.tensor([3, 5]), torch.tensor([5, 3]),
            torch.tensor([[0.4, 0.3, 0.5], [-0.4, -0.3, -0.5]], dtype=torch.double))
    with trace_fusions() as events:
        actual = bound.get_output(*args)
    torch.testing.assert_close(actual, native.get_output(*args), atol=1e-10, rtol=1e-10)
    assert not any(r["workload"]["rule"] == "recipe_contractions" for r in events)
