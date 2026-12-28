"""Native tensor and edge cluster expansions, their exported programs and measured alternatives."""

import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites, load_recipe
from enerzyme.models.mp.recipe.lower import lower
from ..helpers.recipe_basis import assert_basis_search
from ..helpers.recipe_line import CONFIG, binding_pair, check_values, evaluate, images, schema
from enerzyme.diagnostics.audit.forces import _activate_zero_matrices
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline


def _pair(name, **options):
    params = dict(dim_embedding=8, num_rbf=5, e3nn_codegen="fx")
    core = dict(num_channel=6, radial_mlp=[9, 7])
    native, model = binding_pair(name, build_params=params, **{**core, **options})
    _activate_zero_matrices(native, 0.08)
    # The native density slope starts at zero and would hide the entire MLP.
    with torch.no_grad():
        for block in native.blocks:
            if hasattr(block.interaction, "edge_density"):
                block.interaction.beta.fill_(0.35)
    model.load_state_dict(native.state_dict(), strict=True, assign=True)
    return native, model


def _batch():
    data = make_batch(random_molecules(113, [5, 4, 1]))
    # A single orientation per pair exposes a reversed sender convention.
    keep = data["idx_i"] < data["idx_j"]
    for key in ("idx_i", "idx_j"):
        data[key] = data[key][keep]
    return data


def _exported(native, bound):
    info = json.loads(json.dumps(bound.block_recipe))
    name, spec = info["preset"], info["template"]
    schema(name)[0].validate(spec)
    layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    params.update(dim_embedding=native.dim_embedding, num_rbf=native.num_rbf, recipe=spec)
    recipe = build("recipe", layers, params).double()
    assert native.feature_spec == recipe.feature_spec
    pairs = []
    with torch.no_grad():
        for path, dst in recipe.named_parameters():
            if path.startswith("blocks."):
                _, index, _, op, tail = path.split(".", 4)
                label = op.removeprefix("op_")
                i = int(index)
                if i:
                    target = info["bindings"][spec["schedule"][i]][label]
                    path = f"blocks.{i-1}.{target}"
                else:
                    path = "embed." + info["embedding_bindings"][label]
                if label != "tempered":
                    path += "." + tail
            src = native.get_parameter(path)
            dst.copy_(src)
            pairs.append((src, dst))
    assert {p for p, _ in pairs} == set(native.parameters())
    return recipe, pairs


@pytest.mark.parametrize(
    "name,options",
    [
        ("tace", {}),
        ("tace", dict(num_layers=3, correlation=[1, 2, 1], radial_bias=True, avg_num_neighbors=5.5, bias=False)),
        ("tace", dict(num_layers=1, Lmax=1, lmax=2, nonlinear="silu_gate", edge_update="identity")),
        ("tace", dict(num_layers=1, Lmax=1, lmax=2, correlation=3, use_first_resnet=True)),
        ("tace", dict(num_layers=2, Lmax=1, lmax=2, correlation=[3, 2], l1l2="<=")),
        ("tace", dict(num_layers=1, num_channel=8, edge_embedding="identity", edge_update="identity")),
        ("tece", {}),
        ("tece", dict(num_layers=1, Lmax=1, lmax=1, mmax=1, correlation=4)),
        ("tece", dict(num_layers=1, mmax=0)),
        ("tece", dict(num_layers=1, mmax=0, use_so2_edge_ace=False, use_graph_softmax=False)),
        (
            "tece",
            dict(
                num_layers=1,
                mmax=1,
                num_head=2,
                gate_m0=True,
                scalar_act="silu",
                tensor_act="sigmoid",
                edge_ace_hidden=7,
                edge_wise_hidden=4,
                use_temperature=False,
            ),
        ),
        (
            "tece",
            dict(
                num_layers=3,
                correlation=[1, 1, 2],
                num_head=2,
                use_radial_phase=False,
                use_so2_edge_ace=False,
                edge_embedding="identity",
                agnostic_product=True,
            ),
        ),
        ("tece", dict(use_graph_softmax=False, use_first_resnet=True, resnet_linear_type="agnostic")),
    ],
)
def test_exported_program(name, options):
    native, model = _pair(name, **options)
    assert all(isinstance(b.fn, torch.fx.GraphModule) and not b.fn.state_dict() for b in model.blocks)
    pairs = list(zip(native.parameters(), model.parameters(), strict=True))
    standalone = _exported(native, model)
    check_values(native, [(model, pairs), standalone], _batch())
    for block in model.blocks:
        layer = block.interaction.rejector
        if hasattr(layer, "radial_proj") and layer.use_radial_phase:
            radial = layer.radial_proj
            # A phase can affect a score only through nonzero orders.
            active_phase = radial.weight.grad[radial.out_features // 2 :].count_nonzero()
            assert bool(active_phase) == (layer.mmax > 0)
        for coefficient in block.product.coefs[1:]:
            assert coefficient.weight.grad.count_nonzero()


@pytest.mark.parametrize("name,operation", [("tace", "scalar_tp_sum"), ("tece", "rotated_sum")])
def test_cluster_replay(name, operation):
    native, model = _pair(name)
    pairs = list(zip(native.parameters(), model.parameters(), strict=True))
    for data in (images(), make_batch(random_molecules(34, [1]))):
        check_values(native, [(model, pairs)], data)
    data = _batch()
    expected = evaluate(native, data)
    report = explain_rewrites(model, algebra=True)
    compile_layers(model, policy=FusionPolicy(algebra=True))
    assert_basis_search(model.layer_plan.recipe_search.describe(), report, range(2) if name == "tece" else ())
    with trace_fusions() as events:
        evaluate(model, data)
    row = next(r for r in events if r["workload"].get("operations") == [operation])
    record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as events:
        actual = evaluate(model, data)
    assert any(r["selected"] and r["workload"] == row["workload"] for r in events)
    torch.testing.assert_close(actual, expected, atol=1.0e-9, rtol=1.0e-9)
    torch.testing.assert_close([q.grad for _, q in pairs], [p.grad for p, _ in pairs], atol=1.0e-9, rtol=1.0e-9)

    compile_layers(model, enabled=False)
    calls = []
    block = model.blocks[0]
    with block.fn.register_forward_hook(lambda *_: calls.append("fx")):
        with block.product.register_forward_hook(lambda *_: calls.append("native")):
            evaluate(model, data)
        evaluate(model, data)
    assert calls == ["native", "fx"]


@pytest.mark.parametrize(
    "name,options",
    [
        ("tace", {}),
        ("tece", {}),
        ("tace", dict(scatter_norm="density")),
        ("tece", dict(use_graph_softmax=False, scatter_norm="no_cutoff_density")),
    ],
)
def test_fullgraph(name, options):
    native, model = _pair(name, **options)
    torch.compiler.reset()
    try:
        pairs = list(zip(native.parameters(), model.parameters(), strict=True))
        check_values(native, [(model, pairs)], _batch(), compiled=True)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("name", ["tace", "tece", "freecg"])
def test_joint_inference_requires_traceable_tensor_products(name):
    from enerzyme.models.presets import default_params

    defaults, layers = default_params(name)
    params = dict(defaults, block_backend="recipe")
    default = build(name, layers, params)
    assert default._joint_cuda_force_inference == (not default._scripted_force_kernels)
    dual = build(name, layers, dict(params, e3nn_codegen="dual"))
    assert dual._joint_cpu_force_inference and dual._joint_cuda_force_inference
    separate = build(name, layers, dict(params, e3nn_codegen="dual", cuda_force_inference="split"))
    assert separate._joint_cpu_force_inference and not separate._joint_cuda_force_inference


@pytest.mark.parametrize("name", ["tace", "tece"])
@pytest.mark.parametrize("norm", ["density", "no_cutoff_density"])
def test_density_normalization(name, norm):
    options = {"use_graph_softmax": False} if name == "tece" else {}
    native, model = _pair(name, scatter_norm=norm, radial_bias=True, **options)
    pairs = list(zip(native.parameters(), model.parameters(), strict=True))
    check_values(native, [(model, pairs), _exported(native, model)], _batch())
    for block in model.blocks:
        layer = block.interaction
        assert layer.alpha.grad != 0 and layer.beta.grad != 0
        assert layer.edge_density.net[0].weight.grad.count_nonzero()


@pytest.mark.parametrize("alpha,beta", [(float("nan"), 0.0), (True, 0.0), (1.0, float("inf"))])
def test_invalid_density_parameters(alpha, beta):
    spec = load_recipe(CONFIG / "recipes/cluster_correlation.yaml")
    ops = spec["blocks"]["correlation"]["ops"]
    op = next(row for row in ops if row[1] == "density_normalize")
    op[-1] = dict(alpha=alpha, beta=beta)
    with pytest.raises(ValueError, match="finite initial values"):
        check_recipe(spec)


def test_density_handles_exact_cancellation_without_clamping_signed_values():
    from enerzyme.models.mp.nn.norm import DensityNormalize

    norm = DensityNormalize(alpha=-1, beta=2).double()
    density = torch.tensor([[0.0], [0.5], [1.5]], dtype=torch.double, requires_grad=True)
    out = norm(torch.ones_like(density), density)
    torch.testing.assert_close(out.flatten(), density.new_tensor([-1.0, 1e9, 0.5]))
    out.sum().backward()
    torch.testing.assert_close(density.grad.flatten(), density.new_tensor([-2.0, 0.0, -0.5]))


def test_density_rejects_non_scalar_normalizer():
    spec = load_recipe(CONFIG / "recipes/cluster_correlation.yaml")
    ops = spec["blocks"]["correlation"]["ops"]
    next(row for row in ops if row[1] == "density_normalize")[3] = "x"
    with pytest.raises(ValueError, match="one scalar per atom"):
        check_recipe(spec)


def _product_recipe(op):
    return dict(
        schema=2,
        channels=3,
        num_rbf=4,
        cutoff=5.0,
        edge_convention="swap",
        vectors=True,
        state=dict(other=dict(domain="node", irrep="1o", width="C"), result=dict(domain="node", irreps="Cx1e")),
        blocks={"step": {"ops": [op], "returns": dict(x="x", v="v", other="other", result="z")}},
        schedule=["step"],
    )


@pytest.mark.parametrize("types", [["1e"], {"out": ["1e"], "width": "C"}])
def test_independent_operands_keep_antisymmetric_paths(types):
    spec = _product_recipe(["z", "irreps_uuu", "v", "other", types])
    schema("tace")[0].validate(spec)
    _, programs = check_recipe(spec)
    product = lower(programs["step"], ["other", "result"], False).op_z
    x = torch.eye(3).flatten().unsqueeze(0)
    y = torch.eye(3).roll(1, 0).flatten().unsqueeze(0)
    assert product(x, y).norm() > 0
    torch.testing.assert_close(product(x, y), -product(y, x))


@pytest.mark.parametrize(
    "op,error",
    [
        (["z", "irreps_square", "v", ["1e"]], "unreachable"),
        (["z", "irreps_uuu", "v", "other", ["0o"]], "unreachable"),
        (["z", "irreps_uuu", "v", "other", {"out": ["1e"], "width": 2}], "must divide"),
        (["z", "irreps_uuu", "v", "other", {"out": ["1e"], "width": 0}], "invalid channel width"),
        (["z", "irreps_uuu", "v", "other", {"out": ["1e"], "l1l2": "!"}], "comparison"),
        (["z", "irreps_uuu", "v", "other", {"out": ["1e"], "l1l2": "<"}], "unreachable"),
        (["z", "irreps_affine", "x", {"out": "Cx1o", "allow_missing": True}], "no matching"),
        (["z", "irreps_conditioned", "x", "x", {"out": "Cx1o", "allow_missing": 1}], "boolean"),
    ],
)
def test_product_types(op, error):
    with pytest.raises(ValueError, match=error):
        check_recipe(_product_recipe(op))


def test_channelwise_multiplicities_checked_before_lowering():
    spec = _product_recipe(["z", "irreps_uuu", "v", "other", ["1e"]])
    spec["state"]["other"]["width"] = 2
    with pytest.raises(ValueError, match="matching path multiplicities"):
        check_recipe(spec)


@pytest.mark.parametrize("mmax,source", [(0, "s"), (0, "global_edge"), (1, "local"), (2, "uniform")])
def test_scaled_activation_rejects_non_scalar_spectra(mmax, source):
    spec = dict(
        schema=2,
        channels=3,
        num_rbf=4,
        cutoff=5.0,
        edge_convention="swap",
        vectors=False,
        sphere=dict(lmax=2, mmax=mmax, edge_sign=-1),
        blocks={
            "step": dict(
                ops=[
                    ["global_edge", "sender", "s"],
                    ["local", "rotate", "global_edge"],
                    ["uniform", "so2_uv", "local", dict(width="C", layout="uniform", weight_type="w1")],
                    ["z", "scaled_activation", source, "sigmoid"],
                ],
                returns=dict(x="x", s="s"),
            )
        },
        schedule=["step"],
    )
    with pytest.raises(ValueError, match="scaled_activation needs scalar"):
        check_recipe(spec)
