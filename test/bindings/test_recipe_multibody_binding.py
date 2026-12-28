"""Native ownership across CACE, M3GNet and MatterSim program boundaries."""

from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from enerzyme.models.cace.presets import PAPER_PRESETS
from enerzyme.models.mp import fusion
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.models.mp.recipe.bind import _template
from enerzyme.models.mp.recipe.optimize import subprogram
from enerzyme.models.presets import default_params
from ..helpers.recipe_forces import fullgraph_forces
from enerzyme.diagnostics.harness import build, forward
from ..recipe_models.test_recipe_materials import _batch, _match


def _pair(name, **options):
    architecture = "cace" if name in PAPER_PRESETS else name
    params, layers = default_params(architecture)
    core = next(layer["params"] for layer in layers if layer["name"] == "Core")
    if architecture == "cace":
        settings = PAPER_PRESETS[name]
        params.update(dim_embedding=settings["dim_embedding"], num_rbf=settings["num_rbf"], cutoff_sr=settings["cutoff"])
        core.update(preset=name)
    for key in list(options):
        if key in params:
            params[key] = options.pop(key)
    core.update(options)
    if architecture == "mattersim":
        gaussian = next(layer for layer in layers if layer["name"] == "GaussianRBF")
        if core["use_centrality"] or core["num_attn_layers"]:
            gaussian["params"]["num_rbf"] = core["graphormer_num_basis"]
        else:
            layers.remove(gaussian)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(731)
        native = build(architecture, layers, params).double()
        rng = torch.get_rng_state()
        torch.random.default_generator.manual_seed(731)
        bound = build(architecture, layers, dict(params, block_backend="recipe")).double()
        assert torch.equal(torch.get_rng_state(), rng)
    assert not hasattr(native, "block_recipe")
    assert list(native.state_dict()) == list(bound.state_dict())
    torch.testing.assert_close(native.state_dict(), bound.state_dict(), atol=0, rtol=0)
    assert list(dict(native.named_parameters())) == list(dict(bound.named_parameters()))
    assert native.requires == bound.requires and native.feature_spec == bound.feature_spec
    assert native.schedule == bound.schedule == bound.block_recipe["schedule"]
    assert fusion.explain_layers(native)["projections"] == fusion.explain_layers(bound)["projections"]
    assert json.loads(json.dumps(bound.block_recipe))["preset"] == architecture
    native.load_state_dict(bound.state_dict(), strict=True)
    bound.load_state_dict(native.state_dict(), strict=True)
    return native, bound


def _train(model, batch, *, fullgraph=False):
    torch.manual_seed(95)
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, batch) if fullgraph else forward(model, batch, torch.float64, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    fields = {key: out[key].detach() for key in ("E", "Ea", "Fa", "atom_feature")}
    return fields, {k: p.grad for k, p in model.named_parameters()}


def _compare(native, bound, data):
    expected = _train(native, data)
    actual = _train(bound, data)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("name", ["water", "ethanol", "m3gnet", "mattersim"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_shipped_program_and_native_taps(name, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    native, bound = _pair(name)
    native.to(device)
    bound.to(device)
    template = _template({"water": "cace", "ethanol": "cace_ethanol"}.get(name, name))
    assert {k: bound.block_recipe["template"][k] for k in template} == template
    if name in PAPER_PRESETS:
        for block in bound.blocks:
            assert block.mix is bound.embed.mix and block.symmetrizer is bound.embed.symmetrizer
    for case in ("batch", "pairs", "images", "empty"):
        data = {k: v.to(device) if torch.is_tensor(v) else v for k, v in _batch(case).items()}
        calls, taps = [], [[], []]
        with ExitStack() as stack:
            for index, model in enumerate((native, bound)):
                for layer in (model.embed, *model.blocks):
                    def record(_, args, state, target=taps[index]):
                        target.append((state.scalar, state.equi, state.edge))
                    stack.enter_context(layer.register_forward_hook(record))
            for layer in (bound.embed, *bound.blocks):
                for key in ("fn", "pair_fn"):
                    fn = getattr(layer, key, None)
                    if fn is not None:
                        assert isinstance(fn, torch.fx.GraphModule) and not list(fn.state_dict())
                        stack.enter_context(fn.register_forward_hook(lambda *_, key=key: calls.append(key)))
            _compare(native, bound, data)
        torch.testing.assert_close(*taps, atol=1e-10, rtol=1e-10)
        if name in ("m3gnet", "mattersim"):
            step = "pair_fn" if case == "pairs" else "fn"
            if case == "empty":
                assert calls == ([] if name == "mattersim" else ["fn"])
            else:
                assert calls == ["fn"] + [step if i < bound.num_blocks else "fn" for i in bound.schedule]
            assert (bound.blocks[0].atom_to_basis.weight.grad is None) == (case in ("pairs", "empty"))
            if name == "mattersim":
                assert (bound.embed.centrality.linear.weight.grad is None) == (case == "empty")
                assert (bound.blocks[3].qkv.weight.grad is None) == (case == "empty")
                assert bound.blocks[3].ffn[0].weight.grad is not None
        else:
            assert calls == (["fn", "fn"] if case != "empty" else [])
        _compare(native, fusion.compile_layers(bound), data)
        fusion.compile_layers(bound, enabled=False)


@pytest.mark.parametrize("name", list(PAPER_PRESETS))
def test_density_presets_and_shared_parameters(name):
    native, bound = _pair(name)
    _compare(native, bound, _batch("batch"))
    assert len(bound.blocks) == PAPER_PRESETS[name]["num_message_passing"]
    calls = []
    with bound.embed.mix.register_forward_hook(lambda *args: calls.append("mix")):
        _compare(native, bound, _batch("images"))
    assert len(calls) == 1 + len(bound.blocks)


@pytest.mark.parametrize("messages,kwargs", [
    ("a", {"separate_receiver": False}), ("memory", {}), ("ab", {"shared_l": True}),
    ("full", {"shared_channels": True, "bchi_layers": 2}),
    ("b", {"shared_channels": True, "shared_l": True}), (["b", "memory"], {"lmax": 0}),
])
def test_density_multiple_updates_and_gate_sharing(messages, kwargs):
    native, bound = _pair("custom", dim_embedding=2, num_message_passing=2, messages=messages,
                          avg_num_neighbors=3.7, **kwargs)
    for case in ("images", "empty"):
        _compare(native, bound, _batch(case))


def test_subprogram_boundaries_do_not_split_a_multi_output_operation():
    _, bound = _pair("custom", num_message_passing=1, messages="b", shared_channels=True, shared_l=False, lmax=2)
    _, programs = check_recipe(bound.block_recipe["template"])
    program = programs["density"]
    with pytest.raises(ValueError, match="cannot split"):
        subprogram(program, ("final",), inputs=("shell0",))
    with pytest.raises(ValueError, match="unknown subprogram ports"):
        subprogram(program, ("unknown",))


@pytest.mark.parametrize("name,options", [
    ("m3gnet", dict(num_rbf=1, max_l=1, dim_embedding=5)),
    ("custom", dict(num_rbf=1, dim_embedding=2, lmax=5, n_radial=2, num_message_passing=1)),
])
def test_single_radial_channel_and_custom_degree(name, options):
    native, bound = _pair(name, **options)
    spec = bound.block_recipe["template"]
    check_recipe(spec)
    with pytest.raises(ValueError, match="invalid recipe dimensions"):
        check_recipe(dict(spec, num_rbf=0))
    _compare(native, bound, _batch("images"))


@pytest.mark.parametrize("name,options", [
    ("m3gnet", dict(max_l=1, units=7, dim_edge_embedding=9, n_conv_hidden=3, num_blocks=2)),
    ("custom", dict(lmax=5, n_radial=2, num_message_passing=2, messages="full", bchi_layers=2, shared_channels=True)),
])
def test_exported_template_builds_independently(name, options):
    jsonschema = pytest.importorskip("jsonschema")
    _, bound = _pair(name, dim_embedding=2, num_rbf=1, **options)
    spec = json.loads(json.dumps(bound.block_recipe["template"]))
    path = Path(__file__).resolve().parents[2] / "enerzyme/config/recipes/recipe.schema.json"
    jsonschema.validate(spec, json.loads(path.read_text()))
    params, _ = default_params("recipe")
    params.update(dim_embedding=spec["channels"], num_rbf=spec["num_rbf"], cutoff_sr=spec["cutoff"], recipe=spec)
    independent = build("recipe", build_params=params).double()
    assert independent._joint_cpu_force_inference and independent._joint_cuda_force_inference
    fields, gradients = _train(independent, _batch("images"))
    assert fields["atom_feature"].shape[1] == bound.dim_feature_out
    assert all(t is None or torch.isfinite(t).all() for t in (*fields.values(), *gradients.values()))


def test_default_recipe_accepts_a_single_radial_channel():
    params, _ = default_params("recipe")
    spec = dict(schema=2, edge_convention="receiver_i", vectors=False, schedule=["one"],
                blocks={"one": dict(ops=[["w", "linear", "rbf", "C"], ["y", "sum_receiver", "w"]],
                                    returns={"x": "y"})})
    model = build("recipe", build_params=dict(params, recipe=spec, num_rbf=1)).double()
    values, _ = _train(model, _batch("images"))
    assert all(torch.isfinite(x).all() for x in values.values())


def test_density_uses_supplied_distances_and_cutoff_values():
    native, bound = _pair("ethanol")
    x = torch.randn(4, native.dim_embedding, dtype=torch.double, requires_grad=True)
    rbf = torch.randn(5, native.num_rbf, dtype=torch.double, requires_grad=True)
    vectors = torch.randn(5, 3, dtype=torch.double, requires_grad=True)
    distance = torch.linspace(1.4, 3.2, 5, dtype=torch.double, requires_grad=True)
    window = torch.linspace(0.1, 0.7, 5, dtype=torch.double, requires_grad=True)
    inputs = dict(atom_embedding=x, rbf=rbf, vij_sr=vectors, Dij_sr=distance,
                  cutoff_values_sr=window[:, None], idx_i_sr=torch.tensor([0, 1, 1, 3, 0]),
                  idx_j_sr=torch.tensor([1, 0, 3, 2, 2]))

    def evaluate(model):
        features = model.get_output(**inputs)["atom_feature"]
        grads = torch.autograd.grad(features.square().mean(), (x, rbf, vectors, distance, window))
        return features, grads

    torch.testing.assert_close(evaluate(bound), evaluate(native), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("hidden", [0, 1, 3])
def test_material_widths_and_dropout_order(hidden):
    native, bound = _pair("m3gnet", dim_embedding=12, num_rbf=4, max_l=2, dim_edge_embedding=9, units=7,
                          num_blocks=2, n_conv_hidden=hidden, threebody_cutoff=3.2,
                          envelope_exponent=5, dropout=0.2)
    for case in ("images", "pairs", "empty"):
        _compare(native, fusion.compile_layers(bound), _batch(case))


@pytest.mark.parametrize("centrality,attention,blocks", [
    (False, 0, 2), (True, 0, 1), (False, 1, 3), (True, 3, 1), (True, 2, 2),
])
def test_mattersim_schedule_and_masked_dropout(centrality, attention, blocks):
    native, bound = _pair(
        "mattersim", use_centrality=centrality, num_attn_layers=attention, num_blocks=blocks,
        num_heads=3, max_l=2, num_rbf=4, dim_embedding=12, dim_edge_embedding=9, units=7,
        ffn_dim=19, graphormer_num_basis=8, attention_cutoff=2.2, threebody_cutoff=3.6, dropout=0.2,
    )
    spec = bound.block_recipe["template"]
    names = [*(f"material{i+1}" for i in range(blocks)), *(f"attention{i+1}" for i in range(attention))]
    assert spec["schedule"] == ["init", *(names[i] for i in native.schedule)]
    assert bound.block_recipe.get("attention_blocks", []) == list(range(blocks, blocks + attention))
    assert ("radial_inputs" in spec) == bool(centrality or attention)
    assert ("centrality" in bound.block_recipe["embedding_bindings"]) == centrality
    if attention:
        assert {"sparse_head_dot score", "sparse_weighted_sum pooled"} <= set(bound.block_recipe["rewrites"])
    for case in ("batch", "images", "pairs", "empty"):
        data = _batch(case)
        expected = _train(native, data)
        after = torch.get_rng_state()
        actual = _train(fusion.compile_layers(bound), data)
        assert torch.equal(torch.get_rng_state(), after)
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)


def _short_window_pair():
    return _pair("mattersim", attention_cutoff=2.2, dim_embedding=12, num_heads=3,
                 num_blocks=1, num_attn_layers=2, ffn_dim=9, dropout=0.15)


def test_mattersim_compiled_dropout_preserves_last_bond_draw():
    from torch._inductor import config
    from enerzyme.diagnostics.audit.forces import GraphRecorder, projection_graphs, step
    from enerzyme.diagnostics.harness import make_batch, random_molecules

    # The final bonds have no downstream consumer. CPU Inductor can otherwise
    # remove their dropout and shift all five subsequent masks in this stack.
    native, bound = _short_window_pair()
    native.float()
    bound.float()
    batch = make_batch(random_molecules(107, [5, 4], density=0.12), torch.float32)
    # An explicit custom backend owns the options of its lazy backward.
    from functools import partial
    from enerzyme.models.layers.compiled_grad import _DROPOUT_CPU_OPTIONS

    compiler = torch._inductor.compile
    if torch.__version__ < (2, 6):
        compiler = partial(compiler, options=_DROPOUT_CPU_OPTIONS)
    recorder = GraphRecorder(compiler)
    torch.compiler.reset()
    try:
        with config.patch(fallback_random=False):
            expected = step(native, native, batch, torch.float32)
            rng = torch.get_rng_state()
            actual = step(bound, torch.compile(bound, backend=recorder.lower), batch, torch.float32)
            assert torch.equal(torch.get_rng_state(), rng)
            assert not config.fallback_random
            assert projection_graphs(recorder.graphs)
            torch.testing.assert_close(actual, expected, atol=5e-4, rtol=5e-4)
    finally:
        torch.compiler.reset()


def test_exported_mattersim_keeps_edges_beyond_attention_window():
    jsonschema = pytest.importorskip("jsonschema")
    native, bound = _short_window_pair()
    spec = json.loads(json.dumps(bound.block_recipe["template"]))
    path = Path(__file__).resolve().parents[2] / "enerzyme/config/recipes/recipe.schema.json"
    jsonschema.validate(spec, json.loads(path.read_text()))
    assert spec["cutoff"] == 5 and spec["window_cutoff"] == 2.2
    # Use the same external radial providers and readout as the original stack.
    _, layers = default_params("mattersim")
    next(layer for layer in layers if layer["name"] == "Core").pop("params")
    params = dict(dim_embedding=spec["channels"], cutoff_sr=spec["cutoff"], max_l=3,
                  num_rbf=spec["num_rbf"], max_Za=94, recipe=spec)
    standalone = build("recipe", layers, params).double()
    pairs = _match(native, standalone)
    for case in ("images", "pairs", "empty"):
        data = _batch(case)
        expected, _ = _train(native, data)
        rng = torch.get_rng_state()
        actual, _ = _train(standalone, data)
        assert torch.equal(torch.get_rng_state(), rng)
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
        for source, target in pairs:
            torch.testing.assert_close(target.grad, source.grad, atol=1e-9, rtol=1e-9)
    for invalid in (0.0, -1, 5.1, True):
        with pytest.raises(ValueError, match="window_cutoff"):
            check_recipe(dict(spec, window_cutoff=invalid))
    attention = spec["blocks"]["attention1"]["ops"]
    softmax = next(op for op in attention if op[1] == "softmax_receiver")
    original = softmax[-1]
    for invalid in ({"eps": 1e-12, **original}, {"clamp_min": 0, "detach_max": False}):
        softmax[-1] = invalid
        with pytest.raises(ValueError, match="softmax_receiver"):
            check_recipe(spec)
    softmax[-1] = original
    drop = next(op for op in attention if op[1] == "dropout")
    # The named preset restricts its shared dropout setting to [0, 1).
    # An independent schema-2 dropout op can also zero its whole branch.
    with pytest.raises(ValueError, match="dropout"):
        _pair("mattersim", dropout=1.0)
    validator = jsonschema.Draft202012Validator(json.loads(path.read_text()))
    for valid in (1.0, {"p": 1.0, "skip_empty": True}):
        drop[-1] = valid
        validator.validate(spec)
        check_recipe(spec)
    for invalid in (1.01, -0.2, False, {"p": 0.2, "skip_empty": 1}, {"p": 0.2, "typo": True}):
        drop[-1] = invalid
        with pytest.raises(ValueError, match="dropout"):
            check_recipe(spec)


def test_mattersim_embedding_hook_order():
    native, bound = _pair("mattersim")
    calls = []
    with ExitStack() as stack:
        for model in (native, bound):
            for layer in (model.embed.centrality.linear, model.embed.edge_embed[0]):
                stack.enter_context(layer.register_forward_hook(lambda m, *_: calls.append(m)))
        _compare(native, fusion.compile_layers(bound), _batch("images"))
    assert calls == [layer for model in (native, bound)
                     for layer in (model.embed.centrality.linear, model.embed.edge_embed[0])]


@pytest.mark.parametrize("target", ["centrality", "aggregate", "ffn", "distance_bias"])
def test_mattersim_late_hooks(target):
    native, bound = _pair("mattersim")
    fusion.compile_layers(bound)
    data = _batch("images")
    seen = []

    def perturb(layer, args, result):
        seen.append(layer)
        return 1.3 * result

    with ExitStack() as stack:
        for model in (native, bound):
            owner = model.embed if target == "centrality" else model.blocks[model.num_blocks]
            stack.enter_context(getattr(owner, target).register_forward_hook(perturb))
        _compare(native, bound, data)
    assert len(seen) == 2
    _compare(native, bound, data)


@pytest.mark.parametrize("name", ["m3gnet", "mattersim"])
def test_material_reuses_group_and_observes_late_embedding_hook(name):
    native, bound = _pair(name)
    fusion.compile_layers(bound)
    with (
        patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as projected,
        patch.object(F, "linear", wraps=F.linear) as linear,
    ):
        _compare(native, bound, _batch("batch"))
    assert sorted(len(call.args[1]) for call in projected.call_args_list) == ([2, 6] if name == "mattersim" else [6])
    calls = {id(call.args[1]) for call in linear.call_args_list if len(call.args) > 1}
    assert all(id(w) not in calls for call in projected.call_args_list for w in call.args[1])
    calls = []
    with bound.embed.fn.register_forward_hook(lambda *_: calls.append("fn")):
        with bound.embed.edge_embed.register_forward_hook(lambda *_: calls.append("sequential")):
            _compare(native, bound, _batch("batch"))
        _compare(native, bound, _batch("batch"))
    assert calls == ["sequential", "fn"]


def test_density_observes_late_gate_hook():
    native, bound = _pair("custom", messages="b", num_message_passing=1, bchi_layers=2)
    block = bound.blocks[0]
    calls = []
    with block.fn.register_forward_hook(lambda *_: calls.append("fn")):
        with block.gate.h.register_forward_hook(lambda *_: calls.append("sequential")):
            _compare(native, bound, _batch("batch"))
        _compare(native, bound, _batch("batch"))
    assert calls == ["sequential", "fn"]


@pytest.mark.parametrize("name", ["water", "ethanol", "m3gnet", "mattersim"])
def test_joint_coordinate_and_parameter_gradients(name):
    native, bound = _pair(name)
    torch.compiler.reset()
    try:
        data = _batch("images")
        torch.testing.assert_close(_train(bound, data, fullgraph=True), _train(native, data), atol=1e-9, rtol=1e-9)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("name", ["water", "m3gnet", "mattersim"])
@pytest.mark.parametrize("backend", ["native", "recipe"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_joint_inference_retains_energy_gradients(name, backend, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    native, bound = _pair(name)
    native.to(device)
    bound.to(device)
    model = bound if backend == "recipe" else native
    assert getattr(model, f"_joint_{device}_force_inference")
    graphs = []

    def capture(graph, inputs):
        graphs.append({getattr(node.target, "__name__", "") for node in graph.graph.nodes})
        return graph.forward

    torch.compiler.reset()
    try:
        compiled = torch.compile(model, backend=capture)
        for case in ("images", "pairs", "empty"):
            data = {k: v.to(device) if torch.is_tensor(v) else v for k, v in _batch(case).items()}
            expected = forward(native, data, torch.double)
            actual = forward(compiled, data, torch.double)
            for key in ("E", "Fa"):
                torch.testing.assert_close(actual[key], expected[key])
            assert not actual["Fa"].requires_grad
            for retain in (True, False):
                gradient, = torch.autograd.grad(actual["E"].sum(), actual["Ra"], retain_graph=retain, allow_unused=True)
                if case == "empty":
                    assert gradient is None
                else:
                    torch.testing.assert_close(gradient, -expected["Fa"])
        from torch._functorch import config as autograd_config
        if (getattr(model, f"_{device}_force_inference_option", None)
                and not hasattr(autograd_config, "force_non_lazy_backward_lowering")):
            # Unrecognized backends may lower to Inductor. Check the fallback above,
            # then run the same retained joint graph with an explicitly FX-only backend.
            from enerzyme.models.layers.compiled_grad import retained_inference
            assert not graphs
            sample = {k: v.to(device) if torch.is_tensor(v) else v for k, v in _batch("images").items()}
            expected = forward(native, sample, torch.double)
            sample["Ra"].requires_grad_()
            actual = retained_inference(model, sample, joint=True, backend=capture)
            for key in ("E", "Fa"):
                torch.testing.assert_close(actual[key], expected[key])
            for retain in (True, False):
                grad, = torch.autograd.grad(actual["E"].sum(), sample["Ra"], retain_graph=retain)
                torch.testing.assert_close(grad, -expected["Fa"])
        assert any({"linear", "embedding"} <= ops for ops in graphs)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("name", ["water", "ethanol", "m3gnet", "mattersim"])
def test_adam_resume_with_replaced_parameters(name):
    native, bound = _pair(name)
    data = _batch("batch")
    optimizer = torch.optim.Adam(native.parameters())
    _train(native, data)
    optimizer.step()
    bound.load_state_dict(deepcopy(native.state_dict()), strict=True, assign=True)
    bound = deepcopy(bound)
    other = torch.optim.Adam(bound.parameters())
    other.load_state_dict(deepcopy(optimizer.state_dict()))
    _compare(native, bound, data)
    optimizer.step()
    other.step()
    torch.testing.assert_close(native.state_dict(), bound.state_dict(), rtol=1e-9, atol=1e-9)
