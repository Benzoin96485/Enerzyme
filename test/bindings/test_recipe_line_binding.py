"""Contracts for native parameters shared with directed and undirected line programs."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.layers.rbf import BaseRBF
from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.models.mp.recipe.bind import _template
from enerzyme.models.mp.recipe.optimize import plan
from enerzyme.models.presets import default_params
from ..helpers.recipe_forces import fullgraph_forces
from ..helpers.recipe_line import images
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules


def _pair(name, **options):
    defaults, layers = default_params(name)
    core = next(layer["params"] for layer in layers if layer["name"] == "Core")
    for k, v in options.items():
        (defaults if k in defaults else core)[k] = v
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(72)
        native = build(name, layers, defaults).double()
        rng = torch.get_rng_state()
        torch.random.default_generator.manual_seed(72)
        bound = build(name, layers, dict(defaults, block_backend="recipe")).double()
        assert torch.equal(torch.get_rng_state(), rng)
    assert list(native.state_dict()) == list(bound.state_dict())
    assert list(dict(native.named_parameters())) == list(dict(bound.named_parameters()))
    torch.testing.assert_close(native.state_dict(), bound.state_dict(), rtol=0, atol=0)
    assert native.feature_spec == bound.feature_spec and native.requires == bound.requires
    assert native._joint_cuda_force_inference == bound._joint_cuda_force_inference
    if "cuda_force_inference" not in options:
        assert bound._joint_cuda_force_inference == (name == "chgnet")
    assert native.schedule == bound.schedule == bound.block_recipe["schedule"]
    assert explain_layers(native)["projections"] == explain_layers(bound)["projections"]
    assert json.loads(json.dumps(bound.block_recipe))["preset"] == name
    native.load_state_dict(bound.state_dict(), strict=True)
    bound.load_state_dict(native.state_dict(), strict=True)
    return native, bound


def _batch(case, device="cpu"):
    if case == "images":
        data = images()
        # Both images must lie inside CHGNet's smaller angle cutoff.
        data["offsets"] *= 0.6
    else:
        sizes = {"mixed": [5, 4, 1], "pairs": [2, 2], "empty": [1]}[case]
        data = make_batch(random_molecules(107, sizes, density=0.12))
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in data.items()}


def _train(model, batch, *, fullgraph=False, magnetic=True):
    torch.manual_seed(28)
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, batch) if fullgraph else forward(model, batch, torch.float64, train=True)
    loss = out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()
    if magnetic and "Ma" in out:
        loss = loss + out["Ma"].square().mean()
    loss.backward()
    fields = ("E", "Ea", "Fa", "Ma", "atom_feature", "atom_feature_charge")
    return {k: out[k].detach() for k in fields if k in out}, {k: v.grad for k, v in model.named_parameters()}


def _compare(native, bound, batch, *, fullgraph=False, magnetic=True):
    expected = _train(native, batch, magnetic=magnetic)
    rng = torch.get_rng_state()
    actual = _train(bound, batch, fullgraph=fullgraph, magnetic=magnetic)
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(dict(native.named_buffers()), dict(bound.named_buffers()))


@pytest.mark.parametrize("name", ["alignn", "chgnet"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_line_programs_and_taps(name, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    native, bound = (model.to(device) for model in _pair(name))
    template = _template(name)
    assert {k: bound.block_recipe["template"][k] for k in template} == template
    assert not any(isinstance(m, BaseRBF) for m in bound.embed.modules())
    assert sum(isinstance(m, BaseRBF) for m in bound.pre_sequence) == (2 if name == "chgnet" else 1)
    fns = [bound.embed.fn, *(getattr(b, "module", b).fn for b in bound.blocks)]
    for fn in fns:
        assert isinstance(fn, torch.fx.GraphModule) and not fn.state_dict()
    for case in ("mixed", "images", "pairs", "empty"):
        data = _batch(case, device)
        calls, taps = [], [[], []]
        with ExitStack() as hooks:
            for fn in fns:
                hooks.enter_context(fn.register_forward_hook(lambda module, *_: calls.append(module)))
            for i, model in enumerate((native, bound)):
                for layer in (model.embed, *model.blocks):
                    def record(_, inputs, state, store=taps[i]):
                        store.append((state.scalar, state.edge, state.equi, state.aux))
                    hooks.enter_context(layer.register_forward_hook(record))
            _compare(native, bound, data)
        torch.testing.assert_close(*taps, rtol=1e-10, atol=1e-10)
        if case in ("mixed", "images"):
            assert calls == fns
        if name == "chgnet":
            assert (bound.embed.fourier.frequencies.grad is None) == (case in ("pairs", "empty"))
            assert bound.blocks[-1].atom.mlp_out.weight.grad is not None
            assert bound.post_sequence[0].head.weight.grad is not None
        _compare(native, compile_layers(bound), data, magnetic=False)
        if name == "chgnet":
            assert bound.post_sequence[0].head.weight.grad is None
        compile_layers(bound, enabled=False)


@pytest.mark.parametrize("name,options", [
    ("alignn", dict(alignn_layers=0, gcn_layers=0)),
    ("alignn", dict(alignn_layers=0, gcn_layers=1, dim_embedding=8, hidden_features=13)),
    ("alignn", dict(alignn_layers=1, gcn_layers=0, norm="batch", backtracking=False)),
    ("alignn", dict(dim_embedding=6, embedding_features=7, hidden_features=10, num_angle_rbf=5, norm=None,
                    update_order="paper", residual=False, backtracking=False, gate_eps=1e-4,
                    multiply_envelope=True, envelope_exponent=4)),
    ("chgnet", dict(num_blocks=1, num_angular=1)),
    ("chgnet", dict(update_angle=False, update_bond=False)),
    ("chgnet", dict(update_angle=False, learnable_frequency=False)),
    ("chgnet", dict(dim_embedding=8, dim_bond=7, dim_angle=4, num_angular=5, dropout=0.15, atom_hidden=[6, 7],
                    bond_hidden=0, angle_hidden=5, conv_norm="layer", readout_norm=None, gmlp_norm=None,
                    mlp_out_bias=True)),
    ("chgnet", dict(gmlp_norm="batch", readout_norm="batch", conv_norm="batch")),
])
def test_line_specialization(name, options):
    native, bound = _pair(name, **options)
    spec = json.loads(json.dumps(bound.block_recipe["template"]))
    check_recipe(spec)
    _check_standalone(native, bound.block_recipe, spec)
    bound.load_state_dict(native.state_dict(), strict=True)
    for case in ("mixed", "images", "pairs", "empty"):
        if case == "empty" and "batch" in options.values():
            continue  # BatchNorm in training requires more than one atom.
        _compare(native, compile_layers(bound), _batch(case))


@pytest.mark.parametrize("name", ["alignn", "chgnet"])
def test_line_export_and_resume(name):
    jsonschema = pytest.importorskip("jsonschema")
    options = (dict(update_order="paper", dim_embedding=8, hidden_features=12, embedding_features=7,
                    residual=False, multiply_envelope=True, backtracking=False)
               if name == "alignn" else
               dict(dim_bond=7, dim_angle=6, num_angular=5, conv_norm="layer", atom_hidden=[6, 7],
                    dropout=0.15, readout_norm=None, mlp_out_bias=True))
    native, bound = _pair(name, **options)
    spec = json.loads(json.dumps(bound.block_recipe["template"]))
    schema = Path(__file__).resolve().parents[2] / "enerzyme/config/recipes/recipe.schema.json"
    jsonschema.validate(spec, json.loads(schema.read_text()))
    _check_standalone(native, bound.block_recipe, spec)
    data = _batch("mixed")
    adam = torch.optim.Adam(native.parameters())
    _train(native, data)
    adam.step()
    bound.load_state_dict(deepcopy(native.state_dict()), strict=True, assign=True)
    bound = deepcopy(bound)
    resumed = torch.optim.Adam(bound.parameters())
    resumed.load_state_dict(deepcopy(adam.state_dict()))
    _compare(native, bound, data)
    adam.step()
    resumed.step()
    torch.testing.assert_close(native.state_dict(), bound.state_dict(), rtol=1e-9, atol=1e-9)


def _check_standalone(native, plan, spec):
    # Reconstruct a free-standing network from the serialized template and
    # copy its weights by the paths recorded by the binder.
    _, layers = default_params(native.architecture)
    next(layer for layer in layers if layer["name"] == "Core").pop("params")
    recipe = build("recipe", layers, dict(recipe=spec, dim_embedding=spec["channels"],
                                          num_rbf=spec["num_rbf"], cutoff_sr=spec["cutoff"], max_Za=94)).double()
    pairs, buffers = [], []

    def transfer(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        pairs.extend((p, dst.get_parameter(k)) for k, p in src.named_parameters())
        buffers.extend((b, dst.get_buffer(k)) for k, b in src.named_buffers())

    def copy_ops(owner, fn, paths):
        for label, path in paths.items():
            transfer(owner.get_submodule(path), getattr(fn, "op_" + label))

    transfer(native.pre_sequence, recipe.pre_sequence)
    transfer(native.post_sequence, recipe.post_sequence)
    copy_ops(native.embed, recipe.blocks[0].fn, plan["embedding_bindings"])
    for owner, block in zip(native.blocks, recipe.blocks[1:], strict=True):
        if native.architecture == "alignn":
            family = "layer" if hasattr(owner.module, "node_update") else "gcn"
            owner = owner.module
        else:
            family = "update" if owner.bond is not None else "atom"
        copy_ops(owner, block.fn, plan["bindings"][family])
    if "head_bindings" in plan:
        copy_ops(native.head, recipe.blocks[-1].fn, plan["head_bindings"])
    assert len(pairs) == len(list(native.parameters())) == len(list(recipe.parameters()))
    for case in ("mixed", "pairs", "empty"):
        data = _batch(case)
        if case == "empty" and any(isinstance(m, torch.nn.BatchNorm1d) for m in native.modules()):
            data = make_batch(random_molecules(107, [1, 1], density=0.12))
        expected, _ = _train(native, data)
        rng = torch.get_rng_state()
        actual, _ = _train(recipe, data)
        assert torch.equal(torch.get_rng_state(), rng)
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
        for p, q in pairs:
            torch.testing.assert_close(q.grad, p.grad, atol=1e-9, rtol=1e-9)
        for b, c in buffers:
            torch.testing.assert_close(b, c, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("name,path", [
    ("alignn", "embed.edge_mlp"), ("alignn", "blocks.0.module.node_update"),
    ("alignn", "blocks.2.module"), ("chgnet", "blocks.1.bond"), ("chgnet", "blocks.2.atom"),
    ("chgnet", "blocks.0.angle"), ("chgnet", "head.norm"),
])
def test_line_late_hooks(name, path):
    native, bound = _pair(name)
    compile_layers(bound)
    calls = []

    def modify(layer, inputs, out):
        calls.append(layer)
        return tuple(v * 1.2 for v in out) if isinstance(out, tuple) else 1.2 * out

    with ExitStack() as hooks:
        for model in (native, bound):
            hooks.enter_context(model.get_submodule(path).register_forward_hook(modify))
        _compare(native, bound, _batch("mixed"))
    assert len(calls) == 2
    _compare(native, bound, _batch("mixed"))


@pytest.mark.parametrize("name", ["alignn", "chgnet"])
def test_line_force_training(name):
    native, bound = _pair(name)
    torch.compiler.reset()
    try:
        _compare(native, bound, _batch("mixed"), fullgraph=True)
    finally:
        torch.compiler.reset()


def test_line_md_path_and_hooks(monkeypatch):
    from enerzyme.models.alignn import md, interaction

    native, bound = _pair("alignn", update_order="paper")
    native.eval()
    bound.eval()
    monkeypatch.setattr(md, "md_cuda_enabled", lambda vec: True)

    class Context:
        num_edges = 2048
        vec = torch.ones(1, 3)

    assert md.use_line_tiles(bound, Context)
    with bound.blocks[0].module.fn.register_forward_hook(lambda *_: None):
        assert not md.use_line_tiles(bound, Context)
    batch = _batch("mixed")
    expected = forward(native, batch, torch.float64)
    monkeypatch.setattr(interaction, "checkpoint_inference", lambda layer, node: isinstance(layer, interaction.ALIGNNConv))
    with bound.blocks[0].module.fn.register_forward_hook(lambda *_: pytest.fail("expected native recomputation")):
        actual = forward(bound, batch, torch.float64)
    torch.testing.assert_close(actual["Fa"], expected["Fa"], atol=1e-9, rtol=1e-9)
    monkeypatch.setattr(md, "use_line_tiles", lambda *args: True)
    actual = forward(bound, batch, torch.float64)
    for field in ("E", "Fa", "atom_feature"):
        torch.testing.assert_close(actual[field], expected[field], atol=1e-9, rtol=1e-9)


def test_gated_concat_respects_shared_and_exported_values():
    _, bound = _pair("chgnet")
    _, programs = check_recipe(bound.block_recipe["template"])
    def concatenations(optimize):
        return sum(op.kind in ("concat", "concat_many")
                   for p in programs.values() for op in plan(p, optimize)[0].ops)

    assert (concatenations(False), concatenations(True)) == (23, 13)
    p = programs["update1"]
    optimized, edits = plan(p, True)
    assert edits and not plan(p, True, fuse_edges=False)[1]
    assert {op.name: op.inputs for op in optimized.ops if op.kind == "concat_many"} == {
        "atom_inputs": ("dst", "directed", "src"),
        "bond_inputs": ("left", "right", "vertex"),
        "angle_inputs": ("new_left", "new_right", "vertex"),
    }
    assert any(op.name == "vertex" and op.kind == "concat" for op in optimized.ops)
    observed, _ = plan(replace(p, returns=(*p.returns, "dst_bond")), True)
    assert any(op.name == "atom_inputs" and op.kind == "concat" for op in observed.ops)


@pytest.mark.parametrize("name", ["alignn", "chgnet"])
@pytest.mark.parametrize("backend", ["native", "recipe"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_line_joint_inference_retains_energy_gradients(name, backend, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    native, bound = (model.to(device) for model in _pair(name, cuda_force_inference="joint"))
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
            data = _batch(case, device)
            expected = forward(native, data, torch.double)
            actual = forward(compiled, data, torch.double)
            for key in ("E", "Fa", "Ma"):
                if key in expected:
                    torch.testing.assert_close(actual[key], expected[key])
            assert not actual["Fa"].requires_grad
            for retain in (True, False):
                def gradient(out):
                    return torch.autograd.grad(out["E"].sum(), out["Ra"], retain_graph=retain, allow_unused=True)[0]
                torch.testing.assert_close(gradient(actual), gradient(expected))
        assert any({"linear", "embedding"} <= ops for ops in graphs)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("name", ["alignn", "chgnet"])
def test_cuda_force_inference_selection(name):
    from enerzyme.diagnostics.audit.forces import recipe_pipeline

    params, layers = default_params(name)
    with pytest.raises(ValueError, match="cuda_force_inference"):
        build(name, layers, dict(params, cuda_force_inference="invalid"))
    model = build(name, layers, dict(params, cuda_force_inference="joint"))
    assert model._joint_cuda_force_inference
    path = Path(__file__).resolve().parents[2] / f"enerzyme/config/recipe_{name}.yaml"
    layers, params = recipe_pipeline(path)
    assert build("recipe", layers, params)._joint_cuda_force_inference == (name == "chgnet")
    assert not build("recipe", layers, dict(params, cuda_force_inference="split"))._joint_cuda_force_inference
    assert build("recipe", layers, dict(params, cuda_force_inference="joint"))._joint_cuda_force_inference


def test_cuda_force_inference_unavailable():
    params, layers = default_params("painn")
    with pytest.raises(ValueError, match="cuda_force_inference"):
        build("painn", layers, dict(params, cuda_force_inference="joint"))


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_compiled_moments_skip_unused_adamw_parameters(backend):
    from enerzyme.models.chgnet.compile import compile_magnetic_moments

    reference, bound = _pair("chgnet", dim_embedding=16, dim_bond=8, dim_angle=8)
    model = bound if backend == "recipe" else deepcopy(reference)
    predict = compile_magnetic_moments(model, backend="aot_eager")
    optimizers = [torch.optim.AdamW(m.parameters(), weight_decay=0.2) for m in (reference, model)]
    for case in ("mixed", "images", "pairs", "empty"):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        data = _batch(case)
        expected = forward(reference, data, torch.float64, train=True)
        expected["Ma"].square().mean().backward()
        data["Ra"] = data["Ra"].detach().requires_grad_()
        moments = predict(data)
        moments.square().mean().backward()
        torch.testing.assert_close(moments, expected["Ma"])
        torch.testing.assert_close(data["Ra"].grad, expected["Ra"].grad)
        assert all(p.grad is None for m in (model.blocks[-1], model.head, model.post_sequence[1])
                   for p in m.parameters())
        for p, q in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-9, rtol=1e-9)
        for opt in optimizers:
            opt.step()
        torch.testing.assert_close(model.state_dict(), reference.state_dict(), atol=1e-9, rtol=1e-9)


def test_compiled_moments_respect_live_hooks_and_head_contract():
    from enerzyme.models.chgnet.compile import compile_magnetic_moments

    native, model = _pair("chgnet")
    predict = compile_magnetic_moments(model, backend="eager")
    data = _batch("mixed")
    data["Ra"].requires_grad_()
    expected = forward(native, data, torch.float64, train=True)["Ma"]
    torch.testing.assert_close(predict(data), expected)
    with model.post_sequence[0].head.register_forward_hook(lambda _, args, out: out * 2):
        torch.testing.assert_close(predict(data), expected * 2)
    model.post_sequence[1].reset_field_name(atom_feature="Ma")
    with pytest.raises(ValueError, match="standard CHGNet"):
        predict(data)


def test_moment_cache_limit_preserves_output_and_unused_gradients():
    from torch._dynamo import config
    from enerzyme.models.chgnet.compile import compile_magnetic_moments

    native, model = _pair("chgnet")
    torch.compiler.reset()
    try:
        predict = compile_magnetic_moments(model, backend="aot_eager")
        limit = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
        with config.patch({limit: 1}):
            for case in ("mixed", "pairs"):
                data = _batch(case)
                expected = forward(native, data, torch.float64, train=True)["Ma"]
                data["Ra"].requires_grad_()
                model.zero_grad(set_to_none=True)
                actual = predict(data)
                torch.testing.assert_close(actual, expected)
                actual.square().sum().backward()
                assert model.post_sequence[0].head.weight.grad is not None
                assert all(p.grad is None for m in (model.blocks[-1], model.post_sequence[1])
                           for p in m.parameters())
    finally:
        torch.compiler.reset()


def test_line_options_are_checked_by_schema_and_ir():
    jsonschema = pytest.importorskip("jsonschema")
    schema = Path(__file__).resolve().parents[2] / "enerzyme/config/recipes/recipe.schema.json"
    validator = jsonschema.Draft202012Validator(json.loads(schema.read_text()))
    spec = _template("chgnet")
    spec.update(channels=64, num_rbf=9, cutoff=5.0)
    sequence = spec["blocks"]["update1"]["ops"][0]["sequence"]
    options = next(op[-1] for op in sequence if op[1] == "gated_mlp")
    for key, value in (("dropout", 1.0), ("dropout", True), ("norm", "group")):
        saved = dict(options)
        options[key] = value
        assert not validator.is_valid(spec)
        with pytest.raises(ValueError, match="gated_mlp"):
            check_recipe(spec)
        options.clear()
        options.update(saved)
    spec = _template("alignn")
    spec.update(channels=64, num_rbf=8, cutoff=5.0)
    op = next(op for op in spec["blocks"]["seed"]["ops"] if op[1] == "feature_norm")
    op[-1] = "group"
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="feature_norm"):
        check_recipe(spec)
