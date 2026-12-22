"""MACE assembled from explicit convolutions and channelwise symmetric products."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import build_recipe, check_recipe, explain_rewrites, load_recipe
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

CONFIG = Path(__file__).resolve().parents[1] / "enerzyme" / "config" / "recipe_mace.yaml"


def _match(native, recipe):
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(name)) for name, p in source.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    for block, target in zip(native.blocks, recipe.blocks, strict=True):
        interaction, fn = block.interaction, target.fn
        copy(interaction.linear_up, fn.op_up)
        copy(interaction.conv_tp_weights, fn.op_weights.net)
        assert interaction.conv_tp.instructions == fn.op_message.instructions
        copy(interaction.conv_tp, fn.op_message)
        copy(interaction.linear, fn.op_mixed)
        copy(interaction.skip_tp, fn.op_skip)
        copy(block.product.symmetric_contractions, fn.op_contracted.product)
        copy(block.product.linear, fn.op_projected)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(48)
        native = build("mace").double().to(device)
        layers, params = recipe_pipeline(CONFIG)
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double().to(device)
            assert recipe.feature_spec == native.feature_spec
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
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][keep]
    if case == "electronic":
        index = torch.arange(32 * len(batch["Za"]), dtype=torch.double).reshape(-1, 32)
        batch.update(charge_embedding=index.sin(), spin_embedding=index.cos())
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("atom_embedding", "rbf", "atom_feature", "Ea", "E", "Fa")}


def _check_gradients(pairs):
    for p, q in pairs:
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("case", ["batch", "sparse", "asymmetric", "isolated", "electronic"])
def test_recipe_mace(models, case):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    ref = _evaluate(native, batch)
    assert ref["atom_feature"].shape == (len(batch["Za"]), 128, 2)
    if case == "isolated":
        assert not ref["rbf"].numel() and not ref["Fa"].count_nonzero()
        assert native.blocks[0].interaction.linear_up.weight.grad is None
        assert native.blocks[0].interaction.linear.weight.grad.norm() == 0
    else:
        assert ref["Fa"].norm() > 0
        for block in native.blocks:
            assert block.product.symmetric_contractions.contractions[0].weights_max.grad.norm() > 0
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            got = _evaluate(recipe, batch)
            torch.testing.assert_close(got, ref, atol=1e-10, rtol=1e-10)
            _check_gradients(pairs)


def test_vector_contractions_and_coordinate_gradients(models):
    # The final vector channels do not contribute directly to the energy.
    native, variants = models
    batch = _batch("asymmetric", next(native.parameters()).device)

    def evaluate(model):
        model.zero_grad(set_to_none=True)
        out = forward(model, batch, torch.double, train=True)
        vectors = out["atom_feature"][:, 32:, :]
        assert (vectors.square().sum((0, 1)) > 0).all()
        vectors.square().sum().backward()
        return out["Ra"].grad

    ref = evaluate(native)
    assert ref.norm() > 0
    assert native.blocks[-1].product.symmetric_contractions.contractions[1].weights_max.grad.norm() > 0
    for recipe, pairs in variants:
        torch.testing.assert_close(evaluate(recipe), ref, atol=1e-10, rtol=1e-10)
        _check_gradients(pairs)


def test_mixed_correlation_orders():
    # The per-layer expansion degree can vary independently of the
    # spherical harmonic limit and the set of degrees in the state.
    native_layers = deepcopy(get_ff_core("mace")[2])
    next(layer for layer in native_layers if layer["name"] == "Core")["params"]["correlation"] = [1, 3]
    layers, params = recipe_pipeline(CONFIG)
    for name, order in (("first", 1), ("second", 3)):
        ops = params["recipe"]["blocks"][name]["ops"]
        ops[-1] = deepcopy(ops[-1])
        ops[-1]["sequence"][0][-1]["correlation"] = order
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        native = build("mace", native_layers).double()
        recipe = build("recipe", layers, params).double()
    pairs = _match(native, recipe)
    batch = _batch("asymmetric", "cpu")
    expected = _evaluate(native, batch)
    torch.testing.assert_close(_evaluate(recipe, batch), expected, atol=1e-10, rtol=1e-10)
    _check_gradients(pairs)


def test_fourth_order_product_keeps_channel_layout():
    # A small scalar-vector input exercises the fourth-order basis.
    spec = _spec()
    ops = [
        ["fields", "sphere_to_irreps", "s"],
        ["features", "irreps_symmetric", "fields", "attributes", dict(out="Cx0e + Cx1o", correlation=4)],
        ["out", "irreps_to_sphere", "features"],
    ]
    block = dict(ops=ops, returns=dict(x="x", s="out"))
    spec.update(channels=2, element_types=3, blocks={"update": block}, schedule=["update"])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1)
        layer = build_recipe(spec).double().blocks[0].fn.op_features
        x = torch.randn(5, 8, dtype=torch.double, requires_grad=True)
    labels = torch.tensor([0, 1, 1, 2, 2])
    attrs = torch.nn.functional.one_hot(labels, 3).double()

    def evaluate(indices):
        y = layer(x, attrs, indices)
        assert y.shape == x.shape
        dx = torch.autograd.grad(y.square().mean(), x, create_graph=True)[0]
        dw = torch.autograd.grad(dx.square().mean(), tuple(layer.parameters()))
        return y, dx, dw

    torch.testing.assert_close(evaluate(labels), evaluate(None), rtol=1e-10, atol=1e-10)


def test_indexed_contraction_replay(models, monkeypatch):
    from enerzyme.models.mp.equivariant.e3nn.symmetric_contraction import Contraction

    model = deepcopy(models[1][1][0])
    batch = _batch("batch", next(model.parameters()).device)
    original = Contraction._species_contraction
    labels = []

    def observed(self, x, species):
        labels.append(species)
        return original(self, x, species)

    monkeypatch.setattr(Contraction, "_species_contraction", observed)
    compile_layers(model, policy=FusionPolicy(algebra=True))
    with trace_fusions() as events:
        expected = _evaluate(model, batch)
    gradients = [p.grad for p in model.parameters()]
    assert not labels
    row = next(r for r in events if r["workload"]["operations"] == ["indexed_contraction"] * 2)
    # Exercise this particular alternative independently of the measured timings.
    record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as events:
        actual = _evaluate(model, batch)
    assert any(r["selected"] and r["workload"] == row["workload"] for r in events)
    assert len(labels) == 4  # Two output irreps in each layer.
    for ids in labels:
        torch.testing.assert_close(ids, batch["Za"].long().flatten())
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close([p.grad for p in model.parameters()], gradients, atol=1e-10, rtol=1e-10)


def _spec():
    params = load_recipe(CONFIG)["Modelhub"]["internal_FFs"]["FF01"]["build_params"]
    return dict(
        params["recipe"], channels=params["dim_embedding"], num_rbf=params["num_rbf"], cutoff=params["cutoff_sr"]
    )


def _contract(spec):
    return spec["blocks"]["first"]["ops"][-1]["sequence"][0]


def test_optional_embedding_inputs_cannot_broadcast(models):
    model = models[1][0][0]
    batch = _batch("batch", next(model.parameters()).device)
    for name in ("charge_embedding", "spin_embedding"):
        with pytest.raises(ValueError, match=f"{name} must have the same shape"):
            _evaluate(model, dict(batch, **{name: batch["Ra"].new_ones(1, 32)}))
    for fields in (["edge_embedding"], ["charge_embedding"] * 2, ["spin"]):
        with pytest.raises(ValueError, match="add_embeddings"):
            check_recipe(dict(_spec(), add_embeddings=fields))


def test_symmetric_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((CONFIG.parent / "recipes" / "recipe.schema.json").read_text())
    spec = _spec()
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(spec)
    options = _contract(spec)[-1]
    options["correlation"] = 4
    validator.validate(spec)
    for order in (0, 5, True):
        options["correlation"] = order
        assert not validator.is_valid(spec)


@pytest.mark.parametrize(
    "options, error",
    [
        ({"correlation": 0}, "correlation"),
        ({"correlation": True}, "correlation"),
        ({"correlation": 5}, "correlation"),
        ({"out": "Cx0e + 2Cx1o"}, "multiplicity"),
        ({"out": "Cx1e"}, "input types"),
    ],
)
def test_symmetric_options(options, error):
    spec = _spec()
    _contract(spec)[-1].update(options)
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)


def test_symmetric_input_types():
    spec = _spec()
    _contract(spec)[3] = "density"
    with pytest.raises(ValueError, match="scalar conditioning"):
        check_recipe(spec)
    spec = _spec()
    spec["blocks"]["first"]["ops"][-2]["sequence"][-2][-1] = "Cx0e + 2Cx1o + Cx2e"
    with pytest.raises(ValueError, match="common multiplicity"):
        check_recipe(spec)


def test_learned_conditioning_does_not_use_species_labels():
    spec = _spec()
    for block in spec["blocks"].values():
        block["ops"][-1]["sequence"][0][3] = "x"
    with torch.random.fork_rng(devices=[]):
        plan = explain_rewrites(build_recipe(spec), algebra=True)
    assert not any("indexed_contraction" in row["operations"] for row in plan["candidates"])


def test_radial_attributes_are_not_the_element_table():
    ops = [
        ["sh", "irreps_harmonics", 1],
        ["products", "irreps_symmetric", "sh", "attributes", dict(out="Cx0e", correlation=2)],
        ["scalar", "irreps_unpack", "products"],
        ["out", "sum_receiver", "scalar"],
    ]
    spec = dict(
        schema=2,
        channels=1,
        num_rbf=2,
        cutoff=4.0,
        vectors=False,
        edge_convention="receiver_i",
        radial_inputs=[dict(name="attributes", width=3)],
        blocks=dict(block=dict(ops=ops, returns=["out"])),
        schedule=["block"],
    )
    assert check_recipe(spec)[1]["block"].fixed_inputs == ("attributes",)
    assert not explain_rewrites(build_recipe(spec), algebra=True)["candidates"]
