"""Match both nonlinear attention blocks and the full Equiformer feature pipeline."""

from contextlib import ExitStack
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.recipe import check_recipe, load_recipe
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules


CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_equiformer.yaml"


@torch.no_grad()
def _match(native, recipe):
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(key)) for key, p in source.named_parameters())

    def parameter(source, target):
        target.copy_(source.view_as(target))
        pairs.append((source, target))

    def radial(profile, fn):
        copy(profile.net[0], fn.op_r1)
        copy(profile.net[1], fn.op_rn1)
        copy(profile.net[3], fn.op_r2)
        copy(profile.net[4], fn.op_rn2)
        parameter(profile.net[6].weight, fn.op_weights.weight)
        parameter(profile.offset, fn.op_weights.bias)

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    degree = native.embed.degree
    first = recipe.blocks[0].fn
    copy(degree.exp, first.op_exp)
    radial(degree.rad, first)
    copy(degree.dw, first.op_dw)
    copy(degree.proj, first.op_proj)
    for block, target in zip(native.blocks, recipe.blocks[1:], strict=True):
        layer, fn = block.module, target.fn
        copy(layer.norm_1, fn.op_norm_1)
        ga = layer.ga
        copy(ga.merge_src, fn.op_merge_src)
        copy(ga.merge_dst, fn.op_merge_dst)
        radial(ga.sep_act.dtp_rad, fn)
        copy(ga.sep_act.dtp, fn.op_dw)
        copy(ga.sep_alpha, fn.op_sep_alpha)
        parameter(ga.alpha_dot, fn.op_score.weight)
        copy(ga.sep_act.lin, fn.op_value_in)
        copy(ga.sep_value.dtp, fn.op_value_dw)
        copy(ga.sep_value.lin, fn.op_value)
        copy(ga.proj, fn.op_proj)
        copy(layer.norm_2, fn.op_norm_2)
        # The recipe separates the parameter-free sigmoid gate.
        copy(layer.ffn.fctp_1.tp, fn.op_fctp_1.tp)
        copy(layer.ffn.fctp_1.bias, fn.op_fctp_1.bias)
        copy(layer.ffn.fctp_2, fn.op_fctp_2)
        if layer.ffn_shortcut is not None:
            copy(layer.ffn_shortcut, fn.op_shortcut)
    copy(native.head.norm, recipe.blocks[-1].fn.op_output)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(24)
        native = build("equiformer").double().to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
            params = dict(ff.build_params, optimize=optimize)
            recipe = build(ff.architecture, ff.layers, params).double().to(device)
            assert recipe.schedule == [0, 1, 2]
            assert not recipe._scripted_force_kernels
            assert not recipe.is_parity
            assert recipe._native_cpu_inductor_forces is True
            assert [len(g) for g in explain_layers(recipe)["projections"]] == ([3] if optimize else [])
            for name in ("hidden", "final"):
                rewrites = recipe.recipe_plan["blocks"][name]["rewrites"]
                assert ("irreps_weighted_sum pooled" in rewrites) == optimize
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(case, device):
    mols = random_molecules(108, [1] if case == "isolated" else [5, 4, 1])
    if case == "sparse":
        for mol in mols:
            mol["Ra"] *= 2
    batch = make_batch(mols)
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    force_error = (out["Fa"] - batch["Ra"].cos()).square().mean()
    (out["E"].square().mean() + force_error + out["Qa"].square().mean()).backward()
    return {k: out[k].detach() for k in ("atom_embedding", "rbf", "atom_feature", "Ea", "Qa", "M2", "E", "Fa")}


@pytest.mark.parametrize("case", ["batch", "sparse", "isolated"])
def test_equiformer_recipe(models, case):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    expected = _evaluate(native, batch)
    if case == "isolated":
        assert not expected["rbf"].numel() and not expected["Fa"].count_nonzero()
        assert native.embed.degree.rad.net[0].weight.grad is None
    else:
        assert expected["Fa"].norm() > 0
        for layer in native.blocks:
            assert layer.module.ga.alpha_dot.grad.norm() > 0
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            actual = _evaluate(recipe, batch)
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad, p.grad.reshape_as(q.grad), atol=1e-10, rtol=1e-10)


def test_equiformer_attention_heads(models):
    """Probe the vectors before scalar readout can hide a head or parity error."""
    native, variants = models
    recipe = variants[-1][0]
    batch = _batch("batch", next(native.parameters()).device)
    # An asymmetric graph exposes accidental sender/receiver transposes.
    for key in ("idx_i", "idx_j"):
        batch[key] = batch[key][1:]

    def capture(model, modules):
        values = {}

        def record(module, args, result):
            values[module] = result.detach()

        with ExitStack() as stack:
            for module in modules:
                stack.enter_context(module.register_forward_hook(record))
            forward(model, batch, torch.double)
        return [values[module] for module in modules]

    left, right = [], []
    for block, target in zip(native.blocks, recipe.blocks[1:], strict=True):
        ga, fn = block.module.ga, target.fn
        left.extend((ga.sep_alpha, ga.sep_value.lin, ga.proj))
        right.extend((fn.op_sep_alpha, fn.op_value, fn.op_proj))
    reference = capture(native, left)
    actual = capture(recipe, right)
    assert all(t.norm() > 0 for t in reference)
    torch.testing.assert_close(actual, reference, atol=1e-10, rtol=1e-10)


def test_equiformer_rotation(models):
    _, variants = models
    recipe = variants[-1][0]
    batch = _batch("batch", next(recipe.parameters()).device)
    rotation = batch["Ra"].new_tensor([[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
    direct = forward(recipe, batch, torch.double)
    rotated = forward(recipe, {**batch, "Ra": batch["Ra"] @ rotation}, torch.double)
    for key in ("E", "Qa", "Fa", "M2"):
        expected = direct[key] @ rotation if key in ("Fa", "M2") else direct[key]
        torch.testing.assert_close(rotated[key], expected, atol=1e-6, rtol=1e-6)


def _spec():
    params = load_recipe(CONFIG)["Modelhub"]["internal_FFs"]["FF01"]["build_params"]
    return dict(
        params["recipe"],
        channels=params["dim_embedding"],
        cutoff=params["cutoff_sr"],
        num_rbf=params["num_rbf"],
    )


@pytest.mark.parametrize(
    "instruction, error",
    [
        (["irreps_so3_harmonics", True], "lmax"),
        (["irreps_layer_norm", "direction"], "flat features"),
        (["irreps_linear_rs", "x", {"out": "Cx0e", "merge": 1}], "boolean"),
        (["irreps_fc_rs", "x", "x", "Cx1o"], "no tensor-product paths"),
        (["irreps_depthwise", "src", "basis", "rbf", ["0e", "1e", "2e"]], "240 scalar weights"),
        (["irreps_depthwise_shared", "src", "basis", ["1o"]], "unreachable"),
        (["irreps_sigmoid_gate", "x", "1x1e + 1x0e"], "leading 0e"),
        (["irreps_sigmoid_gate", "x", "32x0e + 16x1e + 8x2e"], "needs input"),
        (["head_score", "rbf", {"heads": 2, "init": "unknown"}], "glorot"),
        # H=3 divides the flat dimension (120), but none of the three multiplicities.
        (["irreps_head_mul", "three", "src"], "dividing each irrep"),
        (["irreps_head_mul", "three", "x"], "same domain"),
    ],
)
def test_equiformer_type_errors(instruction, error):
    spec = _spec()
    spec["blocks"]["degree"]["ops"][:0] = [
        ["src", "sender", "x"],
        ["basis", "irreps_so3_harmonics", 2],
        ["three", "linear", "rbf", 3],
        ["invalid", *instruction],
    ]
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)


@pytest.mark.parametrize(
    "options, error",
    [
        ({"embedding_inputs": {"atom_embedding": {"irreps": "32x0e", "width": 32}}}, "embedding width"),
        ({"output_state": "x"}, "scalar node state"),
        ({"sphere": {"lmax": 2, "mmax": 1, "edge_sign": 1}}, "scalar atom_embedding"),
    ],
)
def test_packed_embedding_options(options, error):
    with pytest.raises(ValueError, match=error):
        check_recipe({**_spec(), **options})


def test_mixed_embedding_and_scalar_state_have_independent_widths():
    spec = _spec()
    spec.update(
        channels=4,
        vectors=True,
        embedding_inputs={"atom_embedding": {"irreps": "Cx0e + 2x1o"}},
        blocks={
            "update": {
                "ops": [["scalars", "irreps_linear_rs", "x", "Cx0e"]],
                "returns": {"x": "x", "v": "v", "out": "scalars"},
            },
        },
        schedule=["update"],
    )
    params = dict(recipe=spec, dim_embedding=4, num_rbf=16, cutoff_sr=5.0, max_Za=86, e3nn_codegen="fx")
    model = build("recipe", build_params=params).double()
    out = forward(model, _batch("batch", "cpu"), torch.double)
    assert out["atom_embedding"].shape == (10, 10)
    assert out["atom_vector_feature"].shape == (10, 3, 4)
    assert out["atom_feature"].shape == (10, 4)
    assert not out["atom_vector_feature"].count_nonzero()


def test_equal_width_embedding_with_wrong_parity_is_rejected():
    ff = load_recipe(CONFIG)["Modelhub"]["internal_FFs"]["FF01"]
    layer = next(layer for layer in ff["layers"] if layer["name"] == "EquiformerNodeEmbedding")
    layer["params"]["irreps_node_embedding"] = "32x0e + 16x1o + 8x2e"
    with pytest.raises(ValueError, match="atom_embedding layout"):
        build("recipe", ff["layers"], ff["build_params"])


@pytest.mark.parametrize("heads", [1, 2, 4])
def test_all_irrep_terms_receive_their_own_head_weights(heads):
    from enerzyme.models.mp.recipe.irreps import _head_mul, _weighted_sum

    # No zero slots. All magnetic components of a channel must move together.
    widths = (2, 3, 10)
    index = torch.tensor([0, 1, 1, 0])
    values = torch.randn(4, heads * sum(widths), dtype=torch.double, requires_grad=True)
    weights = torch.randn(4, heads, dtype=torch.double, requires_grad=True)
    columns = torch.cat([torch.arange(heads).repeat_interleave(width) for width in widths])
    message = values * weights[:, columns]
    reference = values.new_zeros(3, values.shape[1]).index_add(0, index, message)
    torch.testing.assert_close(_head_mul(weights, values, widths), message)

    def backward(x):
        first = torch.autograd.grad(x.square().sum(), (values, weights), create_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in first), (values, weights))
        return x, first, second

    torch.testing.assert_close(backward(_weighted_sum(weights, values, widths, index, 3)), backward(reference))


@pytest.mark.parametrize("bias, keep", [(True, (True, True, False)), (False, (False, True, False))])
def test_pruning_keeps_trainable_scalar_offsets(bias, keep):
    from enerzyme.models.mp.recipe.irreps import active_terms

    spec = _spec()
    spec["embedding_inputs"]["atom_embedding"] = {"irreps": "4x1o"}
    spec["blocks"] = {
        "probe": {
            "ops": [
                ["src", "sender", "x"],
                ["value", "irreps_linear_rs", "src", {"out": "2x0e + 4x1o + 2x1e", "bias": bias}],
                ["pooled", "sum_receiver", "value"],
                ["scalars", "irreps_linear_rs", "pooled", "Cx0e"],
            ],
            "returns": {"x": "x", "out": "scalars"},
        }
    }
    spec["schedule"] = ["probe"]
    program = check_recipe(spec)[1]["probe"]
    assert active_terms(program.ops[1], program.ports) == keep


@pytest.mark.parametrize("override, expected", [(None, "fx"), ("default", "default"), ("dual", "dual")])
def test_force_check_respects_recipe_codegen(override, expected, monkeypatch):
    from enerzyme.diagnostics.audit import forces as check_compiled_forces
    from enerzyme.diagnostics.harness import recipe_pipeline

    layers, params = recipe_pipeline(CONFIG.parent / "recipes/scalar.yaml")
    assert layers is None and params["dim_embedding"] == params["recipe"]["channels"]

    class Checked(Exception):
        pass

    def inspect(architecture, layers, params):
        assert architecture == "recipe"
        assert params["e3nn_codegen"] == expected
        assert any(layer["name"] == "EquiformerNodeEmbedding" for layer in layers)
        raise Checked

    monkeypatch.setattr(check_compiled_forces, "build", inspect)
    with torch.random.fork_rng(devices=[]), pytest.raises(Checked):
        check_compiled_forces.check(
            "recipe", torch.double, 1e-8, 1e-8, torch.device("cpu"), recipe_config=CONFIG, e3nn_codegen=override
        )


def test_modelhub_search_and_cli_options(monkeypatch, capsys):
    import json

    import yaml

    from enerzyme.models.mp.recipe.__main__ import main

    monkeypatch.setattr("sys.argv", ["recipe", str(CONFIG), "--variants", "--algebra", "--max-variants", "128"])
    main()
    variants = json.loads(capsys.readouterr().out)
    assert not variants["truncated"]
    # The 17 original alternatives plus the reference have three uvu
    # choices and two uvw choices. Prefixes and hybrids are offered on
    # the reference and greedy roots without multiplying all descendants.
    schedules = {"project_uvu", "factor_uvu", "project_uvw"}
    # The CPU reverse-edge schedule is an isolated alternative on the
    # reference, independent of the choices inside the two blocks.
    paired = [c for c in variants["candidates"] if "reciprocal_projection" in c["operations"]]
    assert len(paired) == 1 and paired[0]["operations"] == ["reciprocal_projection"]
    candidates = [c for c in variants["candidates"] if c not in paired]
    assert len([c for c in candidates if schedules.isdisjoint(c["operations"])]) == 17
    assert len(candidates) == 18 * 3 * 2 - 1 + 2 * 4
    assert any({"project_uvu", "factor_uvu"} <= set(c["operations"]) for c in candidates)
    assert any({"project_uvu", "project_uvw"} <= set(c["operations"]) for c in candidates)
    assert any(c["operations"].count("prune_irreps_sum") == 2 for c in variants["candidates"])

    monkeypatch.setattr("sys.argv", ["recipe", str(CONFIG), "--modelhub", "--reference"])
    main()
    result = yaml.safe_load(capsys.readouterr().out)["Modelhub"]["internal_FFs"]["FF01"]
    assert not result["build_params"]["optimize"]
    assert result["build_params"]["e3nn_codegen"] == "fx"
    core = next(layer for layer in result["layers"] if layer["name"] == "Core")
    assert not core["params"]["optimize"]
    assert any(layer["name"] == "ChargeConservation" for layer in result["layers"])


def test_reachable_vector_heads_disable_pruning():
    """Changing just the value paths creates a different trainable SO(3) model."""
    from enerzyme.models.mp.recipe import explain_rewrites

    ff = load_recipe(CONFIG)["Modelhub"]["internal_FFs"]["FF01"]
    blocks = ff["build_params"]["recipe"]["blocks"]
    for name in ("hidden", "final"):
        operations = {line[0]: line for line in blocks[name]["ops"]}
        operations["value_dw"][-1] = ["0e", "1e", "2e"]
        operations["value"][-1] = "32x0e + 16x1e + 8x2e"

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(410)
        model = build("recipe", ff["layers"], ff["build_params"]).double()
    search = explain_rewrites(model, algebra=True, max_variants=64)
    assert not search["truncated"]
    assert not any("prune_irreps_sum" in row["operations"] for row in search["candidates"])
    vectors = []

    def observe(module, args, result):
        vectors.append(result[:, 32:80].detach())

    with ExitStack() as hooks:
        for block in model.blocks[1:]:
            hooks.enter_context(block.fn.op_value.register_forward_hook(observe))
        result = _evaluate(model, _batch("batch", "cpu"))
    assert len(vectors) == 2 and all(v.norm() > 0 for v in vectors)
    assert result["Fa"].isfinite().all()
    for block in model.blocks[1:]:
        assert block.fn.op_value_dw.tp.weight.grad.norm() > 0
