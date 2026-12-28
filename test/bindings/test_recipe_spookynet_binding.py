"""SpookyNet interactions on the native tree and as an independent exported program."""

import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites
from ..helpers.recipe_basis import assert_basis_search
from ..helpers.recipe_line import CONFIG, _match, binding_pair, check_values, schema
from enerzyme.diagnostics.harness import build, recipe_pipeline
from ..recipe_models.test_recipe_spookynet import _activate_branches, _batch, _evaluate


def _pair(**options):
    params = dict(dim_embedding=8, num_rbf=5, cutoff_sr=4.8, activation_fn=options.pop("activation_fn", "swish"))
    native, bound = binding_pair("spookynet", build_params=params, num_modules=2, **options)
    _activate_branches(native)
    bound.load_state_dict(native.state_dict(), strict=True)
    return native, bound, params


def _export(native, bound, params):
    info = bound.block_recipe
    spec = json.loads(json.dumps(info["template"]))
    schema("spookynet")[0].validate(spec)
    layers, defaults = recipe_pipeline(CONFIG / "recipe_spookynet.yaml")
    recipe = build("recipe", layers, dict(defaults, **params, recipe=spec)).double()

    def map_blocks(source, target, copy):
        for key, block, step in zip(spec["blocks"], source.blocks, target.blocks, strict=True):
            for op, path in info["bindings"][key].items():
                layer = block.get_submodule(path)
                exported = step.fn.get_submodule("op_" + op)
                if op == "nl" and block.use_efa:
                    # The three native EFA projections have their own exported operations.
                    exported.load_state_dict({"frequencies": layer.frequencies}, strict=True)
                else:
                    copy(layer, exported)
        copy(source.head, target.head)

    return recipe, _match(native, recipe, map_blocks)


@pytest.mark.parametrize(
    "options",
    [
        dict(num_residual_local_s=0, num_residual_local_p=2, num_residual_nonlocal_v=2, dropout_rate=0.35),
        dict(use_efa=True, efa_integration="isotropic", efa_num_features_qk=6, efa_num_features_v=3),
        dict(
            use_irreps=False,
            use_efa=True,
            efa_num_features_qk=5,
            efa_num_features_v=3,
            efa_max_length=7.5,
            activation_fn="shifted_softplus",
            num_residual_output=0,
        ),
    ],
)
def test_spookynet_bound_and_exported(options):
    native, bound, params = _pair(**options)
    recipe, pairs = _export(native, bound, params)
    assert recipe._match_training_dropout == bound._match_training_dropout == (bound.module_keep_prob < 1)
    assert all(not list(block.fn.parameters()) for block in bound.blocks)
    batch = _batch("batch", "cpu")
    calls = []
    with bound.blocks[0].fn.register_forward_hook(lambda *_: calls.append(1)):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(84)
            random = torch.get_rng_state()
            expected = _evaluate(native, batch)
            end = torch.get_rng_state()
            for model, mapping in (
                (bound, list(zip(native.parameters(), bound.parameters(), strict=True))),
                (recipe, pairs),
            ):
                for enabled in (False, True):
                    compile_layers(model, enabled=enabled)
                    torch.set_rng_state(random)
                    actual = _evaluate(model, batch)
                    assert torch.equal(torch.get_rng_state(), end)
                    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
                    torch.testing.assert_close(
                        [q.grad for _, q in mapping], [p.grad for p, _ in mapping], atol=1e-9, rtol=1e-9
                    )
    assert calls == [1, 1]


def test_spookynet_hook_and_empty_edges():
    native, bound, _ = _pair()
    variants = [(bound, list(zip(native.parameters(), bound.parameters(), strict=True)))]
    calls = []
    with bound.blocks[0].local_interaction.register_forward_hook(lambda *_: calls.append(1)):
        check_values(native, variants, _batch("single", "cpu"))
    assert calls == [1, 1]
    check_values(native, variants, _batch("isolated", "cpu"))


@pytest.mark.parametrize("use_efa", [False, True])
def test_spookynet_fullgraph(use_efa):
    native, bound, _ = _pair(use_efa=use_efa)
    variants = [(bound, list(zip(native.parameters(), bound.parameters(), strict=True)))]
    check_values(native, variants, _batch("batch", "cpu"), compiled=True)


def test_spookynet_checkpoint_swap_while_in_eval():
    native, bound = binding_pair("spookynet", build_params=dict(dim_embedding=8, num_rbf=5), num_modules=2)
    bound.eval()
    _activate_branches(native)
    native.eval()
    bound.load_state_dict(native.state_dict(), strict=True)
    batch = _batch("batch", "cpu")

    def infer(model):
        # Avoid an extra eval() after loading. It would rebuild a stale nuclear table.
        result = model({**batch, "Ra": batch["Ra"].clone().requires_grad_()})
        return {key: result[key] for key in ("atom_embedding", "Qa", "E", "Fa")}

    torch.testing.assert_close(infer(compile_layers(bound)), infer(native), atol=1e-10, rtol=1e-10)


def test_spookynet_replay():
    native, bound, _ = _pair(use_irreps=False)
    data = _batch("single", "cpu")
    expected = _evaluate(native, data)
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    assert_basis_search(bound.layer_plan.recipe_search.describe(), explain_rewrites(bound, algebra=True),
                        range(2), reads=3)
    with trace_fusions() as events:
        _evaluate(bound, data)
    row = next(r for r in events if r["workload"].get("operations") == ["gather_weighted_sum"])
    record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(bound, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as events:
        actual = _evaluate(bound, data)
    assert any(r["selected"] and r["workload"] == row["workload"] for r in events)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(
        [q.grad for q in bound.parameters()], [p.grad for p in native.parameters()], atol=1e-9, rtol=1e-9
    )


@pytest.mark.parametrize(
    "options",
    [
        dict(output_mode="feature", num_residual_pre=0, activation_fn="tanh_like"),
        dict(shallow_ensemble_size=3, dropout_rate=0.25, num_residual_post=0, activation_fn="relu_like"),
    ],
)
def test_spookynet_readout_variants(options):
    native, bound, params = _pair(**options)
    spec = bound.block_recipe["template"]
    if bound.output_mode == "feature":
        assert spec["output_mode"] == "sum" and spec["output_state"] == "y" and "readout" not in spec
    else:
        assert spec["readout"]["ensemble_size"] == 3 and spec["readout"]["block_keep_prob"] == 0.75
    recipe, _ = _export(native, bound, params)
    data = _batch("single", "cpu")
    i, j = data["idx_i"], data["idx_j"]
    vec = data["Ra"][i] - data["Ra"][j]
    fields = dict(
        idx_i_sr=i,
        idx_j_sr=j,
        vij_sr=vec,
        Dij_sr=vec.norm(dim=-1),
        rbf=vec.new_ones(len(i), 5),
        atom_embedding=vec.new_ones(4, 8),
    )
    expected = native.eval().get_output(**fields)
    for model in (bound, recipe):
        torch.testing.assert_close(model.eval().get_output(**fields), expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("mode,keep", [("sum_taps", -0.1), ("sum_taps", True), ("per_block", 0.5)])
def test_invalid_keep_probability(mode, keep):
    validator, spec = schema("spookynet")
    spec["readout"].update(mode=mode, block_keep_prob=keep)
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="block_keep_prob"):
        check_recipe(spec)
