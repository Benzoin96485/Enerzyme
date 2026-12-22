"""Strictly local pair features, per-edge energies and force gradients."""

import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import build_recipe, check_recipe, explain_rewrites, load_recipe
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_allegro.yaml"


def _match(native, recipe):
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(name)) for name, p in source.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    fn = recipe.blocks[0].fn
    copy(native.embed.scalar_mlp.net[0], fn.op_embedding)
    copy(native.embed.scalar_mlp.net[2], fn.op_scalar)
    copy(native.embed.tensor_weight.net[0], fn.op_tensor_weight)
    copy(native.embed.pair_projection.net[0], fn.op_projected)
    for i, (product, updated) in enumerate(((fn.op_tensor1, fn.op_updated1), (fn.op_s2, fn.op_x2))):
        layer = native.blocks[i]
        assert product.tp.instructions == layer.product.tp.instructions
        copy(layer.product, product)
        copy(layer.latent.net[0], getattr(fn, f"op_hidden{i+1}"))
        copy(layer.latent.net[2], updated)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(34)
        native = build("allegro").double().to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
            params = dict(ff.build_params, optimize=optimize)
            recipe = build(ff.architecture, ff.layers, params).double().to(device)
            assert recipe.feature_spec == native.feature_spec
            assert recipe.dim_feature_out == native.dim_feature_out == 192
            assert recipe.feature_irreps == native.feature_irreps == "192x0e"
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(case, device):
    mols = random_molecules(108, [1] if case == "isolated" else [5, 4, 1])
    if case == "sparse":
        for mol in mols:
            mol["Ra"] *= 2
    batch = make_batch(mols)
    if case == "asymmetric":
        keep = batch["idx_i"] < batch["idx_j"]
        for k in ("idx_i", "idx_j"):
            batch[k] = batch[k][keep]
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    output = forward(model, batch, torch.double, train=True)
    assert "atom_feature" not in output
    (output["E"].square().mean() + (output["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: output[k].detach() for k in ("rbf", "edge_embedding", "edge_feature", "Eij", "Ea", "E", "Fa")}


@pytest.mark.parametrize("case", ["batch", "sparse", "asymmetric", "isolated"])
def test_recipe_allegro(models, case):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    expected = _evaluate(native, batch)
    assert expected["edge_feature"].shape == (len(expected["Eij"]), 192)
    if case == "sparse":
        assert 0 < len(expected["Eij"]) < len(batch["idx_i"])
    if case == "isolated":
        assert not expected["Eij"].numel() and not expected["Fa"].count_nonzero()
        assert native.embed.scalar_mlp.net[0].weight.grad is None
    else:
        assert expected["Fa"].norm() > 0
        assert all(p.grad is not None and p.grad.norm() > 0 for p in native.parameters() if p.requires_grad)
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            actual = _evaluate(recipe, batch)
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


def _spec():
    params = load_recipe(CONFIG)["Modelhub"]["internal_FFs"]["FF01"]["build_params"]
    return dict(
        params["recipe"], channels=params["dim_embedding"], num_rbf=params["num_rbf"], cutoff=params["cutoff_sr"]
    )


def test_pair_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((CONFIG.parent / "recipes/recipe.schema.json").read_text())
    validator = jsonschema.Draft202012Validator(schema)
    spec = _spec()
    validator.validate(spec)
    ops = spec["blocks"]["local"]["ops"]
    product = next(op for op in ops if op[0] == "tensor1")
    product[-1] = ["0e", "0e"]
    assert not validator.is_valid(spec)


@pytest.mark.parametrize(
    "line,error",
    [
        (["bad", "weighted_channels", "initial", "w0", 32], "multiplicity one"),
        (["bad", "weighted_channels", "sh", "w0", 31], "31 or 62 scalar weights"),
        (["bad", "weighted_channels", "sh", "x", 32], "same domain"),
        (["bad", "channel_product", "initial", "sh", ["0e"]], "equal multiplicities"),
        (["bad", "channel_product", "initial", "env0", ["0e", "0e"]], "distinct output types"),
        (["bad", "channel_product", "initial", "env0", ["0e", "2o"]], "unreachable"),
        (["bad", "channel_product", "initial", "sum0", ["0e"]], "same domain"),
    ],
)
def test_pair_types(line, error):
    spec = _spec()
    spec["blocks"]["local"]["ops"].append(line)
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)


def test_single_harmonic_and_mixed_layout_product():
    spec = _spec()
    spec["channels"] = 4
    spec["state"]["pairs"]["width"] = "C"
    spec["blocks"]["local"]["ops"] = [
        ["basis", "harmonics", 1],
        ["packed", "weighted_channels", "basis", "edge_embedding", "C"],
        ["vector", "irreps_unpack", "packed"],
        ["result", "channel_product", "packed", "vector", ["0e"]],
    ]
    model = build_recipe(spec).double()
    weights = torch.arange(1, 9, dtype=torch.double).reshape(2, 4).requires_grad_()
    vectors = torch.tensor([[1, -2, 3], [2, 1, 2]], dtype=torch.double)
    features = model.get_output(
        Za=torch.tensor([1, 6, 8]),
        idx_i_sr=torch.tensor([0, 0]),
        idx_j_sr=torch.tensor([1, 2]),
        edge_embedding=weights,
        vij_sr=vectors,
        Dij_sr=vectors.norm(dim=-1),
        rbf=vectors.new_zeros(2, spec["num_rbf"]),
    )["edge_feature"]
    # Component-normalized Y_1 has norm sqrt(3). The scalar coupling
    # contracts the vector with itself and divides by sqrt(3).
    scale = model.blocks[0].fn.op_result.tp.weight * 3**0.5
    torch.testing.assert_close(features, scale * weights.square())
    torch.testing.assert_close(torch.autograd.grad(features.sum(), weights)[0], scale * 2 * weights)


@pytest.mark.parametrize("case", ["asymmetric", "isolated"])
def test_weighted_channel_sum_replay(models, case):
    _, variants = models
    model = variants[-1][0]
    batch = _batch(case, next(model.parameters()).device)

    def step(policy):
        compile_layers(model, policy=policy)
        with trace_fusions() as events:
            output = _evaluate(model, batch)
        return output, [p.grad for p in model.parameters()], events

    try:
        expected, gradients, events = step(FusionPolicy(algebra=True))
        sites = ("weighted_channels_sum",) * 2
        row = next(r for r in events if tuple(r["workload"]["operations"]) == sites)
        # Two temporary banks on nodes, each with 32 copies of 0e + 1o.
        assert row["workspace_bytes"] == 2 * len(batch["Za"]) * 32 * 4 * batch["Ra"].element_size()
        record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
        actual, got, trace = step(FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
        assert any(r["selected"] and r["workload"] == row["workload"] for r in trace)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(got, gradients, atol=1e-10, rtol=1e-10)
    finally:
        compile_layers(model, enabled=False)


def test_multiuser_environment_is_not_eliminated():
    spec = _spec()
    ops = spec["blocks"]["local"]["ops"]
    product = next(op for op in ops if op[0] == "tensor1")
    # Use env0 on the pair track too and drop the unused initial lift.
    product[2] = "env0"
    ops[:] = [op for op in ops if op[0] not in ("initial", "tensor_weight")]
    rewrites = explain_rewrites(build_recipe(spec), algebra=True)
    sites = {site for variant in rewrites["candidates"] for site in variant["sites"]}
    assert "local.sum0:weighted_channels_sum" not in sites
    assert "local.sum1:weighted_channels_sum" in sites


@pytest.mark.parametrize("individual", [False, True])
def test_channel_sum_layout_and_derivatives(individual):
    from enerzyme.models.mp.equivariant.e3nn.channel_product import WeightedSphericalChannels

    lift = WeightedSphericalChannels("1x2e + 1x0e + 1x1o", mul=4, weight_individual_irreps=individual)
    receiver = torch.tensor([1, 0, 2, 1, 0, 1])
    rng = torch.Generator().manual_seed(47)
    x = torch.randn(6, 9, generator=rng, dtype=torch.double, requires_grad=True)
    w = torch.randn(6, lift.weight_numel, generator=rng, dtype=torch.double, requires_grad=True)
    actual = lift(x, w, receiver, 5)
    weights = w.view(6, 4, -1).expand(-1, -1, 3)
    parts = [
        torch.einsum("ec,em->ecm", weights[:, :, k], values).flatten(1)
        for k, values in enumerate(x.split((5, 1, 3), dim=1))
    ]
    expected = x.new_zeros(5, 36).index_add(0, receiver, torch.cat(parts, -1))
    torch.testing.assert_close(actual, expected)

    def derivatives(out):
        first = torch.autograd.grad(out.square().sum(), (x, w), create_graph=True)
        mixed = torch.autograd.grad(first[0].square().sum(), w)[0]
        return first, mixed

    torch.testing.assert_close(derivatives(actual), derivatives(expected))
    empty = lift(x[:0], w[:0], receiver[:0], 5)
    assert empty.shape == (5, 36) and not empty.requires_grad and not empty.count_nonzero()


def test_edge_output_rejects_node_states_and_taps():
    spec = _spec()
    for invalid in (dict(output_state="x"), dict(output_mode="layers")):
        with pytest.raises(ValueError, match="edge_feature"):
            check_recipe(dict(spec, **invalid))
