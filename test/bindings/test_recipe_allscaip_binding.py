"""Shared BiKNN embedding, reversible attention and independently exported programs."""

import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites, load_recipe
from ..helpers.recipe_line import CONFIG, binding_pair, schema
from enerzyme.diagnostics.audit.forces import _activate_zero_matrices
from enerzyme.diagnostics.harness import build, clone_batch, recipe_pipeline
from ..recipe_models.test_recipe_allscaip import _batch, _check, _evaluate


def _pair(**options):
    native, bound = binding_pair("allscaip", **options)
    assert _activate_zero_matrices(native, 0.04)
    bound.load_state_dict(native.state_dict(), strict=True, assign=True)
    assert all(not block.fn.state_dict() for block in (bound.embed, *bound.blocks))
    return native, bound


@torch.no_grad()
def _export(native, info):
    spec = json.loads(json.dumps(info["template"]))
    schema("allscaip")[0].validate(spec)
    layers, params = recipe_pipeline(CONFIG / "recipe_allscaip.yaml")
    params.update(recipe=spec, num_rbf=spec["num_rbf"], cutoff_sr=spec["cutoff"])
    recipe = build("recipe", layers, params).double()
    pairs = []

    def copy(source, target):
        # The node residual and norm live on the same native module as
        # radial attention. The program owns them as separate operations.
        data = source.state_dict()
        target.load_state_dict({key: data[key] for key in target.state_dict()}, strict=True)
        pairs.extend((source.get_parameter(k), p) for k, p in target.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    roots = [native.embed, *native.blocks]
    bindings = [info["embedding_bindings"], *info["bindings"].values()]
    for source, mapping, block in zip(roots, bindings, recipe.blocks, strict=True):
        for name, path in mapping.items():
            if path.endswith("_res_scale"):
                scale = source.get_parameter(path)
                if not scale.requires_grad:
                    continue
                dest = getattr(block.fn, "op_" + name).weight
                dest.copy_(scale)
                pairs.append((scale, dest))
            else:
                copy(source.get_submodule(path), getattr(block.fn, "op_" + name))
    assert {p for p, _ in pairs if p.requires_grad} == {p for p in native.parameters() if p.requires_grad}
    assert {q for _, q in pairs} == set(recipe.parameters())
    return recipe, pairs


@pytest.mark.parametrize("options", [
    {},
    dict(num_layers=0),
    dict(num_layers=1, use_freq_mask=False, use_sincx_mask=False, activation="gelu",
         ffn_hidden_layer_multiplier=0, use_residual_scaling=False),
    dict(num_layers=3, use_node_path=False, activation="relu", atten_num_heads=2, freequency_list=[28, 36],
         knn_k=3, knn_pad_size=6, edge_direction_expansion_size=2, node_direction_expansion_size=4,
         edge_distance_expansion_size=5, distance_function="silu", use_envelope=False),
    dict(num_layers=1, ffn_hidden_layer_multiplier=1, mlp_dropout=0.25, atten_dropout=0.15, activation="tanh"),
    dict(num_layers=2, ffn_hidden_layer_multiplier=0, mlp_dropout=0.25, knn_soft=True),
    dict(num_layers=1, equivariant_mode=True, equivariant_tp_hidden=5, equivariant_tp_mul=3),
])
def test_bound_and_standalone_slots(options):
    native, bound = _pair(**options)
    recipe, pairs = _export(native, bound.block_recipe)
    for model in (native, bound, recipe):
        if options.get("equivariant_mode"):
            assert model._cuda_force_inference_option == {"force_pointwise_cat": True}
            assert model._cuda_force_inference_option_dtype == torch.float32
        else:
            assert not getattr(model, "_cuda_force_inference_option", None)
    data = _batch([5, 4, 1])
    with torch.random.fork_rng(devices=[]):
        state = torch.get_rng_state()
        expected = _evaluate(native, data)
        final = torch.get_rng_state()
        for model, mapping in [(bound, list(zip(native.parameters(), bound.parameters(), strict=True))), (recipe, pairs)]:
            torch.set_rng_state(state)
            _check(expected, _evaluate(compile_layers(model), data), mapping)
            assert torch.equal(final, torch.get_rng_state())


def _invariant_cuda_backend():
    from torch._functorch import config as autograd_config
    from torch._inductor import config

    if hasattr(config, "force_pointwise_cat") and hasattr(autograd_config, "force_non_lazy_backward_lowering"):
        return "inductor"
    return "aot_eager"


def test_invariant_slots_only_override_joint_cuda_fp32_inference():
    from enerzyme.models.layers.compiled_grad import force_backend_for

    native, bound = _pair(num_layers=1, equivariant_mode=True)
    expected = None if _invariant_cuda_backend() == "inductor" else "aot_eager"
    assert force_backend_for(bound, "cuda", torch.float32, training=False) == expected
    assert force_backend_for(bound, "cpu", torch.float32, training=False) is None
    assert force_backend_for(bound, "cuda", torch.float64, training=False) is None
    assert force_backend_for(bound, "cuda", torch.float32, training=True) is None
    assert force_backend_for(native, "cuda", torch.float32, training=False) is None
    bound._joint_cuda_force_inference = False
    assert force_backend_for(bound, "cuda", torch.float32, training=False) is None


def test_slot_projection_replay_and_hooks():
    native, bound = _pair(num_layers=2)
    data = _batch([6, 2, 1])
    expected = _evaluate(native, data)
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    assert bound.layer_plan.recipe_search.describe() == explain_rewrites(bound, algebra=True)
    with trace_fusions() as events:
        _check(expected, _evaluate(bound, data), pairs)
    row = next(r for r in events if r["workload"]["operations"] == ["gather_concat_projection"])
    record = dict(row, verified=True, plain_ms=[2.] * 3, candidate_ms=[1.] * 3, first_ms=1.)
    compile_layers(bound, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as events:
        _check(expected, _evaluate(bound, data), pairs)
    assert any(e["selected"] and e["workload"] == row["workload"] for e in events)
    modules = [bound.embed.input_block, bound.blocks[0].neighborhood_attention, bound.blocks[1].node_attention]
    calls = []
    handles = [module.register_forward_hook(lambda *args: calls.append(args[0])) for module in modules]
    try:
        _check(expected, _evaluate(bound, data), pairs)
        assert calls == modules
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("equivariant", [False, True])
def test_prepared_graph_and_isolated_atom(equivariant):
    native, bound = _pair(num_layers=2, equivariant_mode=equivariant)
    assert not native._scripted_force_kernels and not bound._scripted_force_kernels
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    data = _batch([1])
    _check(_evaluate(native, data), _evaluate(bound, data), pairs)
    data = _batch([5, 4, 1])
    torch.compiler.reset()
    try:
        _check(_evaluate(native, data), _evaluate(bound, data, compiled=True), pairs)
    finally:
        torch.compiler.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA compiled coordinate derivatives")
def test_invariant_slots_return_the_energy_gradient_on_cuda():
    # The joint VJP can differ from a subsequent backward through the same
    # energy. Exercise the electronic branches and compare both with eager.
    from enerzyme.diagnostics.audit.forces import check

    torch.compiler.reset()
    try:
        actual = check(
            "allscaip", torch.float32, 5e-4, 5e-4, torch.device("cuda"), mode="inference",
            block_backend="recipe", activate_zero_matrices=0.04, probe_charge_spin=True,
            core_params=dict(num_layers=1, equivariant_mode=True, equivariant_tp_hidden=5, equivariant_tp_mul=3),
        )
        assert actual["backend"] == _invariant_cuda_backend()
        assert actual["projection_graphs"]
        assert not actual["changed_gradient_participation"]
        assert not actual["outside_tolerance"], actual["errors"]
    finally:
        torch.compiler.reset()


def test_bound_periodic_cell_gradient():
    native, bound = _pair(num_layers=1, pbc=True)
    recipe, _ = _export(native, bound.block_recipe)
    batch = _batch([3])
    batch["Ra"] = torch.tensor([[0.1, 0.2, 0.0], [6.7, 0.4, 0.0], [1.3, 0.6, 0.4]], dtype=torch.double)
    batch["cell"] = (7 * torch.eye(3, dtype=torch.double)).unsqueeze(0)

    def features(model):
        data = clone_batch(batch, torch.double)
        pos, cell = data["Ra"].requires_grad_(True), data["cell"].requires_grad_(True)
        x = model.get_output(**model.pre_sequence(data))["atom_feature"]
        return x, *torch.autograd.grad(x.square().mean(), (pos, cell))

    expected = features(native)
    assert expected[-1].norm() > 0
    for model in (bound, recipe):
        torch.testing.assert_close(features(model), expected, atol=1e-10, rtol=1e-10)


def test_independent_slot_invariants():
    path = CONFIG / "recipes" / "slot_invariants.yaml"
    spec = load_recipe(path)
    schema("allscaip")[0].validate(spec)
    model = build("recipe", *recipe_pipeline(path)).double()
    assert model.is_parity and not model._scripted_force_kernels
    batch = _batch([5, 3])
    transform = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., -1.]], dtype=torch.double)
    first = model(dict(batch, Ra=batch["Ra"].clone().requires_grad_()))
    second = model(dict(batch, Ra=(batch["Ra"] @ transform).requires_grad_()))
    torch.testing.assert_close(first["E"], second["E"], atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(first["Fa"] @ transform, second["Fa"], atol=1e-9, rtol=1e-9)
    spec["biknn"].update(use_freq_mask=True, frequency_repeats=[1, 1])
    with pytest.raises(ValueError, match="frequency_repeats"):
        check_recipe(spec)


def test_silu_distance_map_owns_weights_and_reads_old_state():
    native, bound = _pair(num_layers=1, distance_function="silu", edge_distance_expansion_size=6)
    data = _batch([5, 2])
    index = bound._direct_inputs["biknn_graph"]
    projection = bound.pre_sequence[index].distance_map.fc1
    first = _evaluate(bound, data)
    assert projection.weight.grad.norm() > 0 and projection.bias.grad.norm() > 0
    torch.testing.assert_close(_evaluate(bound, data), first, rtol=0, atol=0)

    state = native.state_dict()
    prefix = f"pre_sequence.{index}"
    del state[prefix + ".distance_map.fc1.weight"]
    with pytest.raises(RuntimeError, match="distance_map.fc1.weight"):
        bound.load_state_dict(state, strict=True)
    del state[prefix + ".distance_map.fc1.bias"]
    state._metadata[prefix]["version"] = 1
    with pytest.warns(UserWarning, match="did not store the SiLU"):
        bound.load_state_dict(state, strict=True)
    torch.testing.assert_close(_evaluate(bound, data), first, rtol=0, atol=0)


def test_default_attention_ignores_the_padding_sentinel():
    native, bound = _pair()
    data = _batch([6, 3, 1])

    def restore_old_index(module, inputs, result):
        graph = result["biknn_graph"]
        index = graph.neighbor_index
        assert (index == -1).any()
        centers = torch.arange(index.shape[1])[None, :, None]
        graph.neighbor_index = torch.where(index >= 0, index, centers)

    with native.pre_sequence[native._direct_inputs["biknn_graph"]].register_forward_hook(restore_old_index):
        expected = _evaluate(native, data)
    _check(expected, _evaluate(bound, data), list(zip(native.parameters(), bound.parameters(), strict=True)))


@pytest.mark.parametrize("mode", ["directional", "equivariant"])
def test_logits_and_invariants_ignore_spare_slots(mode):
    native, bound = _pair(num_layers=1, use_envelope=False, equivariant_mode=mode == "equivariant")
    bound.embed.graph_params.knn_pad_size = 9
    data = _batch([4, 1])
    padding = bound.pre_sequence(data)["biknn_graph"]
    invalid = padding.neighbor_index[0] < 0
    assert invalid.any() and torch.isneginf(padding.src_neighbor_attn_mask[invalid]).all()
    _check(_evaluate(native, data), _evaluate(bound, data), list(zip(native.parameters(), bound.parameters(), strict=True)))


def test_single_system_sinc_mask():
    native, bound = _pair(num_layers=1, single_system_no_padding=True)
    recipe, pairs = _export(native, bound.block_recipe)
    data = _batch([4])
    _check(_evaluate(native, data), _evaluate(recipe, data), pairs)
    with pytest.raises(ValueError, match="one unpadded system"):
        bound.pre_sequence(_batch([3, 2]))


@pytest.mark.parametrize("size", [1, 4])
def test_independent_slot_force_gradients_without_batch_indices(size):
    path = CONFIG / "recipes" / "slot_invariants.yaml"
    model = build("recipe", *recipe_pipeline(path)).double()
    batch = _batch([size])
    batch.pop("batch_seg")
    batch["Ra"].requires_grad_()
    out = model(batch)
    (out["E"].square().sum() + out["Fa"].square().sum()).backward()
    assert torch.isfinite(out["Fa"]).all()
    tp = model.blocks[0].fn.op_angular
    assert tp.weight.grad is not None and torch.isfinite(tp.weight.grad).all()
    if size == 1:
        assert not torch.count_nonzero(out["Fa"])


@pytest.mark.parametrize("equivariant", [False, True])
def test_fixed_atom_capacity(equivariant):
    native, bound = _pair(num_layers=1, use_padding=True, max_atoms=9, max_batch_size=4,
                          equivariant_mode=equivariant, knn_pad_size=7)
    recipe, pairs = _export(native, bound.block_recipe)
    data = _batch([3, 2, 1])
    graph = native.pre_sequence(data)["biknn_graph"]
    assert graph.neighbor_index.shape == (2, 9, 7)
    assert graph.node_sincx_matrix.shape[:2] == (9, 9)
    assert graph.node_padding_mask.sum() == 6
    native.embed.graph_params.use_padding = False
    reference = _evaluate(native, data)
    _check(reference, _evaluate(bound, data), list(zip(native.parameters(), bound.parameters(), strict=True)))
    _check(reference, _evaluate(recipe, data), pairs)
    with pytest.raises(ValueError, match="max_atoms"):
        bound.pre_sequence(_batch([5, 5]))
