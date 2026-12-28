"""Check native weight ownership and directional paths through force training."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.models.mp.recipe.optimize import plan
from ..helpers.recipe_line import binding_pair, check_values, evaluate, images, schema
from enerzyme.diagnostics.harness import build, make_batch, random_molecules


def _mixed():
    return make_batch(random_molecules(107, [5, 4, 1], density=0.12))


def test_endpoint_concat_preserves_live_values_and_column_order():
    _, spec = schema("dimenet")
    _, programs = check_recipe(spec)
    init = programs["init"]
    fused, _ = plan(init, True)
    assert [op.inputs for op in fused.ops if op.kind == "concat_many"] == [("h_i", "h_j", "radial")]
    assert all(op.name != "pair" for op in fused.ops)
    for output in ("pair", "features"):
        observed, _ = plan(replace(init, returns=(*init.returns, output)), True)
        assert all(op.kind != "concat_many" for op in observed.ops)
    assert not plan(init, True, fuse_edges=False)[1]


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cpu":
        yield "cpu"
        return
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    # Atomic reductions alone can move these mixed derivatives, even
    # between two calls to the very same native model.
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        yield "cuda"
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


@pytest.mark.parametrize("name", ["dimenet", "dimenet++"])
def test_path_programs_and_taps(name, device):
    native, bound = (m.to(device) for m in binding_pair(name))
    _, expected = schema(name.replace("++", "pp"))
    info = json.loads(json.dumps(bound.block_recipe))
    assert info["template"] == expected
    assert info["bindings"]["readout"]["read_rbf"] == "dense_rbf"
    assert bound.embed.basis is bound.pre_sequence[bound._direct_inputs["triplet_rbf"]].basis
    assert not any(k.startswith("embed.basis.") for k in bound.state_dict())
    programs = [bound.embed.fn, *(block.fn for block in bound.blocks),
                *(readout.fn for readout in bound.head.readouts)]
    assert all(isinstance(fn, torch.fx.GraphModule) and not fn.state_dict() for fn in programs)
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    for case, batch in (("mixed", _mixed()), ("images", images()),
                        ("pairs", make_batch(random_molecules(107, [2, 2]))),
                        ("empty", make_batch(random_molecules(107, [1])))):
        data = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        calls = []
        with ExitStack() as hooks:
            for fn in programs:
                hooks.enter_context(fn.register_forward_hook(lambda module, *_: calls.append(module)))
            check_values(native, [(bound, pairs)], data)
        if case == "mixed":
            assert set(calls) == set(programs)
        else:
            # The two-atom image graph also has k == i for every path.
            assert not set(calls).intersection(block.fn for block in bound.blocks)
            assert all(block.radial_projection().weight.grad is None for block in bound.blocks)


@pytest.mark.parametrize("name,options", [
    ("dimenet", dict(num_before_skip=2, num_after_skip=0, num_bilinear=4)),
    ("dimenetpp", dict(num_before_skip=0, num_after_skip=1, basis_emb_size=5,
                       int_emb_size=12, out_emb_size=17, activation_fn="shifted_softplus")),
])
def test_path_specialization_and_optimizer_resume(name, options):
    native, bound = binding_pair(name, num_blocks=2, num_spherical=3, envelope_exponent=4, **options)
    spec = bound.block_recipe["template"]
    check_recipe(spec)
    validator, _ = schema(name)
    validator.validate(spec)
    assert spec["schedule"] == ["init", "layer0", "layer1"]
    batch = _mixed()
    opt = torch.optim.AdamW(native.parameters(), lr=1e-4)
    evaluate(native, batch)
    opt.step()
    bound.load_state_dict(native.state_dict(), strict=True)
    resumed = torch.optim.AdamW(bound.parameters())
    resumed.load_state_dict(deepcopy(opt.state_dict()))
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    check_values(native, [(bound, pairs)], batch)
    opt.step()
    resumed.step()
    torch.testing.assert_close(native.state_dict(), bound.state_dict(), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("name", ["dimenet", "dimenet++"])
def test_path_late_hooks(name):
    native, bound = binding_pair(name, num_blocks=2)
    compile_layers(bound)
    calls = []

    def change(module, args, result):
        calls.append(module)
        return result * 0.93

    for path in ("embed.embedding", "blocks.0.interaction", "blocks.1.interaction.layers_before_skip.0",
                 "head.readouts.2", "blocks.1.interaction.dense_kj"):
        modules = [model.get_submodule(path) for model in (native, bound)]
        with modules[0].register_forward_hook(change), modules[1].register_forward_hook(change):
            calls.clear()
            torch.testing.assert_close(evaluate(native, _mixed()), evaluate(bound, _mixed()), atol=1e-9, rtol=1e-9)
            assert calls == modules
            torch.testing.assert_close([p.grad for p in native.parameters()], [p.grad for p in bound.parameters()],
                                       atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("name,dtype", [
    ("dimenet", torch.float32), ("dimenet", torch.float64), ("dimenet++", torch.float32),
])
def test_path_force_training_with_default_compiler(name, dtype, monkeypatch):
    from torch._dynamo.exc import TorchRuntimeError
    from enerzyme.diagnostics.audit.forces import compare_fields, step

    def unexpected_lowering(*args, **kwargs):
        raise AssertionError("Force-loss derivatives require ATen reductions here")

    # Use the ordinary entry point. A graph-recording backend is a custom
    # backend and intentionally retains control of its own kernel selection.
    monkeypatch.setattr(torch._inductor, "compile", unexpected_lowering)
    native, bound = (m.float().to(dtype) for m in binding_pair(name))
    batch = make_batch(random_molecules(107, [5, 4], density=0.12), torch.float32)
    torch.compiler.reset()
    try:
        runner = torch.compile(bound)
        tol = 5e-4 if dtype == torch.float32 else 1e-8
        # Reuse the same compiled module on a dimer and a completely empty
        # edge list. Unused gradients affect weight decay even when E and Fa match.
        for data in (batch, make_batch(random_molecules(107, [2]), torch.float32),
                     make_batch(random_molecules(107, [1]), torch.float32)):
            expected = step(native, native, data, dtype)
            actual = step(bound, runner, data, dtype)
            _, changed, failed = compare_fields(expected, actual, tol, tol)
            assert not changed and not failed
        # A cached non-strict trace can otherwise be reused across modes.
        torch.compiler.reset()
        old_cpu = name == "dimenet" and dtype == torch.float32 and torch.__version__ < (2, 6)
        backend = "eager" if old_cpu else "aot_eager"
        assert bound._force_training_backends["cpu", dtype] == backend
        with pytest.raises((AssertionError, TorchRuntimeError), match=f"backend='{backend}'"):
            step(bound, torch.compile(bound, fullgraph=True), batch, dtype)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("name,kind,width", [("dimenet", "swish", 128), ("dimenetpp", "shifted_softplus", 1)])
def test_path_activation_export(name, kind, width):
    from ..helpers.recipe_line import CONFIG, _match
    from enerzyme.diagnostics.harness import recipe_pipeline

    params = dict(dim_feature=width, initial_alpha=0.9, initial_beta=1.15, learnable=True)
    native, bound = binding_pair(name, num_blocks=2, activation_fn=kind, activation_params=params)
    info = json.loads(json.dumps(bound.block_recipe))
    spec = info["template"]
    validator, _ = schema(name)
    validator.validate(spec)
    layers, args = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    exported = build("recipe", layers, dict(args, recipe=spec)).double()

    def match(source, target, copy):
        for i, (key, block) in enumerate(zip(spec["schedule"], target.blocks, strict=True)):
            owner = source.blocks[i - 1] if i else source.embed
            paths = info["bindings"]["update"] if i else info["embedding_bindings"]
            for op, path in paths.items():
                dest = getattr(block.fn, "op_" + op)
                if path == "interaction.W":
                    copy(owner.interaction.W, dest.weight)
                    continue
                dense = owner.get_submodule(path)
                copy(dense.weight, dest.weight)
                if dense.bias is not None:
                    copy(dense.bias, dest.bias)
            for op, activation, prev, *_ in spec["blocks"][key]["ops"]:
                if activation == "tempered":
                    copy(owner.get_submodule(paths[prev]).activation_fn, getattr(block.fn, "op_" + op))
            for op, path in info["bindings"]["readout"].items():
                copy(source.head.readouts[i].get_submodule(path), getattr(block.fn, "op_" + op))

    pairs = _match(native, exported, match)
    check_values(native, [(bound, list(zip(native.parameters(), bound.parameters(), strict=True))),
                          (exported, pairs)], _mixed())
    assert bound.embed.embedding.dense.activation_fn.beta.grad is not None
    activation = next(op for op in spec["blocks"]["init"]["ops"] if op[1] == "tempered")
    activation[3]["params"]["dim_feature"] = 3
    with pytest.raises(ValueError, match="channel-wise"):
        check_recipe(spec)
    activation[3]["fan"] = 4
    assert not validator.is_valid(spec)
