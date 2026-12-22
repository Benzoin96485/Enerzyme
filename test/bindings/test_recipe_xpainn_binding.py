"""Exercise the borrowed and independent xPaiNN programs on the full supplied graph."""

from copy import deepcopy
import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import build_recipe, check_recipe, explain_rewrites
from ..helpers.recipe_line import CONFIG, binding_pair, images, schema
from enerzyme.diagnostics.audit.forces import step
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline
from ..recipe_models.test_recipe_xpainn import _evaluate


def _pair(**kwargs):
    pytest.importorskip("xequinet.nn.model")
    options = dict(node_dim=11, edge_irreps="4x0e+3x1o+2x2e", num_basis=7, action_blocks=2, hidden_dim=7)
    native, bound = binding_pair("xpainn", **{**options, **kwargs})
    # Include a nontrivial scalar shift in the packed normalization.
    with torch.no_grad():
        for block in native.blocks:
            for norm in (block.message.o3norm, block.update.o3norm):
                if hasattr(norm, "affine_bias"):
                    norm.affine_bias.add_(0.03)
                    norm.affine_weight.mul_(1.07)
    bound.load_state_dict(native.state_dict(), strict=True)
    assert all(isinstance(block.fn, torch.fx.GraphModule) and not block.fn.state_dict() for block in bound.blocks)
    return native, bound


@torch.no_grad()
def _export(native, bound):
    info = bound.block_recipe
    spec = json.loads(json.dumps(info["template"]))
    schema("xpainn")[0].validate(spec)
    check_recipe(spec)
    layers, params = recipe_pipeline(CONFIG / "recipe_xpainn.yaml")
    params.update(recipe=spec, dim_embedding=spec["channels"], num_rbf=spec["num_rbf"], cutoff_sr=spec["cutoff"])
    layers[1]["params"]["edge_irreps"] = spec["state"]["moments"]["irreps"]
    layers[3]["params"]["dim_hidden"] = native.head.output.out_mlp[0].out_features
    recipe = build("recipe", layers, params).double()
    pairs = []

    def copy(src, dst):
        for name, p in src.named_parameters():
            q = dst.get_parameter(name)
            q.copy_(p)
            pairs.append((p, q))

    recipe.pre_sequence.load_state_dict(native.pre_sequence.state_dict(), strict=True)
    copy(native.pre_sequence, recipe.pre_sequence)
    for source, target, paths in zip(native.blocks, recipe.blocks, info["bindings"].values(), strict=True):
        for key, op in target.fn.named_children():
            label = key.removeprefix("op_")
            if label in paths:
                copy(source.get_submodule(paths[label]), op)
    copy(native.head.output.out_mlp[0], recipe.post_sequence[0].head[0])
    copy(native.head.output.out_mlp[2], recipe.post_sequence[0].head[1])
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return recipe, pairs


def _compare(native, other, data, *, pairs=None, compiled=False):
    expected = _evaluate(native, data)
    actual = _evaluate(other, data, compiled=compiled)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    if pairs is None:
        pairs = zip(native.parameters(), other.parameters(), strict=True)
    for p, q in pairs:
        torch.testing.assert_close(q.grad, p.grad, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("norm", ["nonorm", "layer", "batch"])
def test_full_edge_normalization_and_export(norm):
    native, bound = _pair(norm_type=norm)
    recipe, pairs = _export(native, bound)
    batch = make_batch(random_molecules(42, [5, 4, 1]))
    batch["offsets"] = torch.zeros((len(batch["idx_i"]), 3), dtype=torch.double)
    batch["offsets"][:2, 0] = 9.0
    for enabled in (False, True):
        _compare(native, compile_layers(bound, enabled=enabled), batch)
        _compare(native, compile_layers(recipe, enabled=enabled), batch, pairs=pairs)


@pytest.mark.parametrize("activation", ["relu", "leakyrelu", "sigmoid", "softplus", "tanh", "identity"])
def test_activations_and_one_gate(activation):
    native, bound = _pair(activation=activation, edge_irreps="1x1o")
    schema("xpainn")[0].validate(bound.block_recipe["template"])
    _compare(native, bound, images())


def test_hooks_empty_edges_and_native_md():
    native, bound = _pair()
    _compare(native, bound, make_batch(random_molecules(93, [1])))
    calls = []
    block = bound.blocks[0]
    data = images()
    with block.fn.register_forward_hook(lambda *_: calls.append("recipe")):
        with block.update.invariant.register_forward_hook(lambda *_: calls.append("native")):
            _compare(native, bound, data)
        _compare(native, bound, data)
    assert calls == ["native", "recipe"]

    def replace_sender(module, inputs, state):
        rbf, window, harmonics, index = state.edge
        changed = torch.stack((index[0], index[1].flip(0)))
        return state._replace(edge=(rbf, window, harmonics, changed))

    with native.blocks[0].register_forward_hook(replace_sender), block.register_forward_hook(replace_sender):
        _compare(native, bound, data)
    expected = forward(native, data, torch.double)
    data["Ra"].requires_grad_(True)
    actual = bound.eval().ase_energy_forces(data)
    assert actual is not None
    for key in ("E", "Fa"):
        torch.testing.assert_close(actual[key], expected[key], atol=1e-10, rtol=1e-10)


def test_replay_and_fullgraph():
    native, bound = _pair()
    data = images()
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    assert bound.layer_plan.recipe_search.describe() == explain_rewrites(bound, algebra=True)
    with trace_fusions() as events:
        _evaluate(bound, data)
    row = next(r for r in events if r["workload"].get("operations") == ["radial_projection"])
    record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(bound, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as replay:
        _compare(native, bound, data)
    assert any(event["selected"] and event["workload"] == row["workload"] for event in replay)
    try:
        torch.compiler.reset()
        _compare(native, bound, data, compiled=True)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batch_norm_force_training_updates_statistics_once(dtype):
    native, bound = _pair(norm_type="batch")
    exported, _ = _export(native, bound)
    data = make_batch(random_molecules(57, [5, 4]))

    def train(model, runner):
        result = step(model, runner, data, dtype)
        counts = [b.item() for name, b in model.named_buffers() if name.endswith("num_batches_tracked")]
        assert counts == [1] * (2 * len(model.blocks))
        for name, buf in model.named_buffers():
            if name.endswith(("running_mean", "running_var")):
                result[name] = buf.clone()
        return result

    try:
        torch.compiler.reset()
        for model in (native, bound, exported):
            assert dtype in model._native_force_training_dtypes
            model.to(dtype=dtype)
            state = deepcopy(model.state_dict())
            expected = train(model, model)
            model.load_state_dict(state, strict=True)
            actual = train(model, torch.compile(model, backend="eager"))
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    finally:
        torch.compiler.reset()


def test_initial_node_layout_and_shift_are_checked():
    _, bound = _pair(norm_type="layer")
    spec = bound.block_recipe["template"]
    ops = spec["blocks"]["step1"]["ops"]
    first = next(op for op in ops if op[0] == "atoms")
    first[-1] = "moments"
    with pytest.raises(ValueError, match="matching initial node features"):
        check_recipe(spec)
    first[-1] = "x"
    shift = next(op[-1] for op in ops if op[1] == "irreps_shifted_layer_norm")
    shift["component_shift"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        check_recipe(spec)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zero_shifted_norm_and_force_derivatives(dtype):
    # Standalone recipes allow zero shifts and can begin with zero moments.
    spec = dict(
        schema=2,
        channels=3,
        num_rbf=4,
        cutoff=5.0,
        edge_convention="receiver_i",
        vectors=False,
        state={"moments": dict(domain="node", irreps="2x0e+1x1o")},
        blocks={
            "norm": dict(
                ops=[["out", "irreps_shifted_layer_norm", "moments", {}]], returns={"x": "x", "moments": "out"}
            )
        },
        schedule=["norm"],
    )
    layer = build_recipe(spec).blocks[0].fn.op_out.to(dtype=dtype)
    x = torch.tensor([[0, 0, 0, 0, 0], [2, 0, 2, -1, 0]], dtype=dtype, requires_grad=True)
    y = layer(x)
    expected = x.new_tensor([[0, 0, 0, 0, 0], [1, -1, 2, -1, 0]]) * (3 / 7) ** 0.5
    torch.testing.assert_close(y, expected)
    dx = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
    torch.testing.assert_close(dx[0], x.new_tensor([0, 0, 1, 1, 1]))
    grads = torch.autograd.grad(dx.square().sum() + y.square().sum(), (x, *layer.parameters()))
    assert all(grad.isfinite().all() for grad in grads)
