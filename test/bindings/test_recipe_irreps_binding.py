"""Flat O(3) states, prepared native weights and measured tensor-product rewrites."""

from copy import deepcopy
import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites
from ..helpers.recipe_basis import assert_basis_search
from ..helpers.recipe_line import CONFIG, binding_pair, check_values, evaluate, images, schema
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline


_TP = {
    "mace": "interaction.conv_tp",
    "mace_polar": "interaction.conv_tp",
    "botnet": "module.conv_tp",
    "nequip": "module.interaction.tp",
    "nequix": "module.tp",
    "eqnorm": "module.tensor_conv.tp",
    "equflash": "module.conv.tp",
}


def _models(name, **options):
    if name == "equflash":
        options = dict({"num_layers": 3, "lmax": 2, "radial_hidden": [8]}, **options)
        options["build_params"] = dict(dim_embedding=16, e3nn_codegen="dual")
    return binding_pair(name, **options)


def _batch():
    return make_batch(random_molecules(107, [5, 4, 1], density=0.12))


@pytest.mark.parametrize("name", [*_TP, "windowed", "rotation"])
def test_native_layout_and_replay(name):
    options = {}
    if name == "windowed":
        name, options = "eqnorm", dict(normalization="degree", message_envelope=True)
    if name == "rotation":
        name, options = "equflash", dict(parity=False, normalize_sph=False)
    native, model = _models(name, **options)
    assert model.block_recipe["preset"] == name
    assert all(isinstance(b.fn, torch.fx.GraphModule) and not b.fn.state_dict() for b in model.blocks)
    pairs = list(zip(native.parameters(), model.parameters(), strict=True))
    for batch in (images(), make_batch(random_molecules(17, [1]))):
        check_values(native, [(model, pairs)], batch)
    batch = _batch()
    expected = evaluate(native, batch)
    report = explain_rewrites(model, algebra=True)
    # Keep one extra slot for the channel schedule before the ordinary CPU basis and source choices.
    compile_layers(model, policy=FusionPolicy(algebra=True, max_variants=17))
    lowered = model.layer_plan.recipe_search.describe()
    assert lowered["candidates"].pop(0)["operations"] == ["bmm_channel_products"]
    assert_basis_search(lowered, report, range(4) if name == "nequip" else ())
    with trace_fusions() as events:
        evaluate(model, batch)
    # Select the fused alternative without relying on timing noise in CI.
    operations = ["scalar_tp_sum"]
    if name == "nequip":
        operations.append("radial_projection")
    for choice in (operations, ["bmm_channel_products"]):
        row = next(r for r in events if sorted(r["workload"].get("operations", [])) == sorted(choice))
        record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
        policy = FusionPolicy(dict(format=FORMAT, records=[record], algebra=True, max_variants=17))
        compile_layers(model, policy=policy)
        with trace_fusions() as replay:
            actual = evaluate(model, batch)
        assert any(r["selected"] and r["workload"] == row["workload"] for r in replay)
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close([q.grad for _, q in pairs], [p.grad for p, _ in pairs], atol=1e-9, rtol=1e-9)

    block = model.blocks[0]
    tp = _TP[name]
    calls = []
    with block.get_submodule(tp).register_forward_hook(lambda *_: calls.append("tp")):
        with block.fn.register_forward_hook(lambda *_: calls.append("graph")):
            evaluate(model, batch)
    assert calls == ["tp"]
    with block.fn.register_forward_hook(lambda *_: calls.append("graph")):
        evaluate(model, batch)
    assert calls == ["tp", "graph"]


@pytest.mark.parametrize(
    "name,options",
    [
        ("mace", dict(interaction_cls_first="RealAgnosticInteractionBlock", correlation=[1, 3], radial_MLP=[24])),
        ("mace", dict(interaction_cls_first="RealAgnosticAttResidualInteractionBlock")),
        ("mace", dict(max_ell=0, additional_hidden_irreps=None)),
        ("botnet", dict(variant="element", max_ell=1, additional_hidden_irreps="16x1o+16x1e")),
        ("botnet", dict(variant="residual_element", avg_num_neighbors=3.5)),
        ("nequip", dict(num_layers=3, sc_first=True, nonlinearity_type="norm", l_max=2, radial_mlp_depth=0)),
        (
            "nequip",
            dict(
                parity=False,
                resnet=True,
                avg_num_neighbors=2.7,
                radial_mlp_depth=2,
                nonlinearity_scalars={"e": "tanh"},
                nonlinearity_gates={"e": "sigmoid"},
            ),
        ),
        ("nequip", dict(l_max=0, resnet=True, resnet_first=True)),
        ("mace_polar", dict(correlation=[1, 2])),
        ("nequix", dict(num_layers=3, mlp_init_scale=2.1, radial_mlp_layers=1)),
        ("nequix", dict(layer_norm=False, avg_num_neighbors=5.7)),
        ("eqnorm", dict(normalization="degree", message_envelope=True, polynomial_p=4)),
        ("eqnorm", dict(lmax=0, hidden_irreps="8x0e", invariant_layers=0)),
        ("equflash", dict(train_denominator=True, conv_denominator=2.75, feed_forward=True, use_bias=True)),
        ("equflash", dict(parity=False, normalize_sph=False, act_scalar_even="tanh", act_radial="tanh")),
        ("equflash", dict(irreps_schedule="closure", num_layers=4)),
        ("equflash", dict(lmax=0, radial_hidden=[])),
    ],
)
def test_export_packed_state(name, options):
    native, bound = _models(name, **options)
    info = json.loads(json.dumps(bound.block_recipe))
    spec = info["template"]
    validator, _ = schema(name)
    validator.validate(spec)
    layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    recipe = build("recipe", layers, dict(params, recipe=spec)).double()
    assert str(native.feature_irreps) == str(recipe.feature_irreps)

    mapped = {}

    def copy(owner, target):
        target.load_state_dict(owner.state_dict(), strict=True)
        for path, p in owner.named_parameters():
            mapped[p] = target.get_parameter(path)

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    for op, path in info.get("embedding_bindings", {}).items():
        copy(native.embed.get_submodule(path), getattr(recipe.blocks[0].fn, "op_" + op))
    permuted = set()
    for key, block, dst in zip(spec["schedule"], native.blocks, recipe.blocks, strict=True):
        for op, path in info["bindings"][key].items():
            if op in ("scaled", "reshape"):
                continue
            layer = getattr(dst.fn, "op_" + op)
            if name == "equflash" and op == "normalized":
                param = block.get_parameter(path)
                assert torch.equal(param, layer.denominator) and param.requires_grad == layer.denominator.requires_grad
                mapped[param] = layer.denominator
                continue
            module = block.get_submodule(path)
            if name == "nequix" and op == "activated":
                assert not list(module.parameters()) and not list(layer.parameters())
                continue
            if op in ("weights", "scalar_weights") and name not in ("nequip", "nequix"):
                if hasattr(module, "weights"):
                    # Element-dependent BOTNet stores [species, radial, output].
                    with torch.no_grad():
                        layer.weight.copy_(module.weights.permute(2, 0, 1))
                    mapped[module.weights] = layer.weight
                    permuted.add(module.weights)
                    continue
                layer = layer.net
            if op == "contracted":
                layer = layer.product
            if op in ("message", "scalar_message"):
                assert layer.instructions == module.instructions
            copy(module, layer)

    assert set(mapped) == set(native.parameters())
    assert set(mapped.values()) == set(recipe.parameters())
    batch = _batch()
    expected = check_values(native, [(bound, list(zip(native.parameters(), bound.parameters(), strict=True)))], batch)
    actual = evaluate(recipe, batch)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    for p, q in mapped.items():
        grad = p.grad.permute(2, 0, 1) if p in permuted else p.grad
        torch.testing.assert_close(q.grad, grad, atol=1e-9, rtol=1e-9)


def test_packed_output_and_gate_types():
    _, bound = binding_pair("nequip")
    spec = deepcopy(bound.block_recipe["template"])
    spec["output_mode"] = "concat"
    with pytest.raises(ValueError, match="output_state"):
        check_recipe(spec)
    spec["output_mode"] = "feature"
    options = spec["blocks"]["layer0"]["ops"][-1][-1]
    options["odd"] = "relu"
    with pytest.raises(ValueError, match="parity"):
        check_recipe(spec)
    options["odd"] = "tanh"
    options["mode"] = "norm"
    with pytest.raises(ValueError, match="norm accepts"):
        check_recipe(spec)


@pytest.mark.parametrize("name", _TP)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_joint_inference(name, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from enerzyme.diagnostics.harness import forward

    native, bound = (m.to(device) for m in _models(name))
    assert all(getattr(m, f"_joint_{device}_force_inference") for m in (native, bound))
    graphs = []

    def capture(graph, inputs):
        graphs.append(graph)
        return graph.forward

    one = make_batch(random_molecules(23, [2]))
    one.update(idx_i=torch.tensor([0]), idx_j=torch.tensor([1]))
    one["Ra"] = torch.tensor([[0.0, 0.0, 0.0], [0.8, 0.8, 0.8]], dtype=torch.double)
    torch.compiler.reset()
    try:
        run = torch.compile(bound, backend=capture)
        for batch in (images(), one, make_batch(random_molecules(23, [1]))):
            data = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            expected = forward(native, data, torch.double)
            actual = forward(run, data, torch.double)
            for key in ("E", "Fa"):
                torch.testing.assert_close(actual[key], expected[key])
            for retain in (True, False):

                def grad(out):
                    return torch.autograd.grad(out["E"].sum(), out["Ra"], retain_graph=retain, allow_unused=True)[0]

                torch.testing.assert_close(grad(actual), grad(expected))
        # One-hot atom features have no embedding table. Check the learned
        # contractions inside the interaction for every input representation.
        assert any(node.target in (torch.einsum, torch.tensordot) for graph in graphs for node in graph.graph.nodes)
    finally:
        torch.compiler.reset()


def test_scalar_density_is_a_polynomial():
    from e3nn.o3 import Irreps
    from enerzyme.models.mp.equivariant.e3nn.symmetric_contraction import Contraction

    layer = Contraction(Irreps("2x0e"), Irreps("1x0e"), 3, num_elements=2).double()
    x = torch.tensor([[0.4, -0.3], [0.6, 0.2]], dtype=torch.double, requires_grad=True)
    z = torch.tensor([1, 0])
    attrs = torch.nn.functional.one_hot(z, 2).double()
    weights = [layer.weights_max, *layer.weights]
    expected = sum(x.pow(3 - k) * w[z, 0] for k, w in enumerate(weights))

    def mixed_gradients(y):
        (dx,) = torch.autograd.grad(y.sum(), x, create_graph=True)
        return torch.autograd.grad(dx.square().sum(), weights)

    gradients = mixed_gradients(expected)
    for labels in (z, None):
        result = layer(x.unsqueeze(-1), attrs, labels)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(mixed_gradients(result), gradients)


@pytest.mark.parametrize("name", ["mace", "botnet", "nequip"])
def test_force_inference_selection(name):
    from enerzyme.models.presets import default_params

    params, layers = default_params(name)
    recipe_layers, recipe_params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    for arch, stack, settings in ((name, layers, params), ("recipe", recipe_layers, recipe_params)):
        model = build(arch, stack, settings)
        assert model._joint_cpu_force_inference and model._joint_cuda_force_inference
        separate = build(arch, stack, dict(settings, cuda_force_inference="split"))
        assert not separate._joint_cuda_force_inference


def test_window_fusion_requires_a_private_product_and_one_gate_per_edge():
    from dataclasses import replace
    from enerzyme.models.mp.recipe.rules import matches

    _, model = _models("eqnorm", message_envelope=True)
    spec = model.block_recipe["template"]
    _, programs = check_recipe(spec)
    block = programs["layer0"]

    def candidates(program):
        return [edit.replacement for rule, edit in matches(program, True, algebra=True) if rule.name == "scalar_tp_sum"]

    (fused,) = candidates(block)
    assert fused.inputs == ("neighbor", "sh", "weights", "window")
    for shared in ("message", "windowed"):
        assert not candidates(replace(block, returns=(*block.returns, shared)))
    # A valid per-multiplicity gate cannot distribute as one common scalar.
    ops = spec["blocks"]["layer0"]["ops"]
    index = next(i for i, op in enumerate(ops) if op[0] == "windowed")
    ops[index][-1] = "gates"
    ops.insert(index, ["gates", "repeat_channels", "window", 16])
    assert not candidates(check_recipe(spec)[1]["layer0"])


def test_equflash_export_checks_angular_and_radial_options():
    _, model = _models("equflash")
    spec = model.block_recipe["template"]
    with pytest.raises(ValueError, match="normalize_harmonics"):
        check_recipe(dict(spec, normalize_harmonics=0))
    weights = next(op for op in spec["blocks"]["layer0"]["ops"] if op[0] == "weights")
    weights[-1]["activation"] = "unknown"
    with pytest.raises(ValueError, match="activation"):
        check_recipe(spec)


def test_scripted_equflash_keeps_rewrites_after_warmup():
    from enerzyme.models.mp.calibration import calibrate_layers

    _, bound = binding_pair("equflash", build_params=dict(dim_embedding=8), num_layers=2, lmax=1, radial_hidden=[8])
    if bound._scripted_force_kernels:
        assert not bound._joint_cuda_force_inference
    batch = _batch()
    evaluate(bound, batch)
    snapshot = deepcopy(bound.state_dict())
    report = calibrate_layers(bound, batch, repeats=3, algebra=True, reference="float64")
    first = [["bmm_channel_products"], ["scalar_tp_sum"]]
    assert [c["operations"] for c in report["search"]["candidates"][:2]] == first
    assert [r["workload"]["operations"] for r in report["records"][:2]] == first
    assert all(r["verified"] for r in report["records"][:2])
    torch.testing.assert_close(bound.state_dict(), snapshot, rtol=0, atol=0)
