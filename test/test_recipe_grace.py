"""One-body inputs and independently replaceable products in GRACE 1L and FS."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import get_ff_core
from enerzyme.models.grace.radial import RadialEmbedding
from enerzyme.models.layers.grace_radial import GRACERadialLayer
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.models.presets.cartesian_tensor import grace
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

CONFIG = Path(__file__).resolve().parents[1] / "enerzyme" / "config"
PRESETS = {"1L": CONFIG / "recipe_grace.yaml", "FS": CONFIG / "recipe_grace_fs.yaml"}


def _native(preset, *, legacy=False):
    _, params, layers = deepcopy(get_ff_core("grace"))
    next(layer for layer in layers if layer["name"] == "Core")["params"]["preset"] = preset
    if preset == "FS":
        params.update(dim_embedding=64, cutoff_sr=7.0)
    if legacy:
        layers = [layer for layer in layers if layer["name"] != "GRACERadial"]
    return build("grace", layers, params).double()


def _match(native, recipe):
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(name)) for name, p in source.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    block, fn = native.blocks[0], recipe.blocks[0].fn
    copy(block.atomic.embed, fn.op_chemical)
    for name, component in block.ladder.named_children():
        copy(component, getattr(fn, "op_" + name.removeprefix("prod_")))
    copy(native.head.density.linear, fn.op_projected)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return request.param


@pytest.fixture(scope="module", params=PRESETS)
def models(request, device):
    preset = request.param
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        native = _native(preset).to(device)
        layers, params = recipe_pipeline(PRESETS[preset])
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
            mol["Ra"] *= 3
    batch = make_batch(mols)
    if case == "asymmetric":
        keep = batch["idx_i"] < batch["idx_j"]
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][keep]
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("atom_embedding", "rbf", "atom_feature", "Ea", "E", "Fa")}


@pytest.mark.parametrize("case", ["batch", "sparse", "asymmetric", "isolated"])
def test_recipe_grace(models, case, device):
    native, variants = models
    batch = _batch(case, device)
    ref = _evaluate(native, batch)
    assert ref["atom_feature"].shape == (len(batch["Za"]), native.n_densities)
    assert ref["rbf"].shape[1] == native.num_rbf
    if case == "isolated":
        assert not ref["rbf"].numel() and not ref["Fa"].count_nonzero()
        assert native.blocks[0].atomic.embed.weight.grad is None
        assert all(p.grad is None for p in native.pre_sequence[native._direct_rbf_index].parameters())
    else:
        assert ref["Fa"].norm() > 0
        assert native.blocks[0].ladder.prod_quad.path_weight.grad.norm() > 0
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            got = _evaluate(recipe, batch)
            torch.testing.assert_close(got, ref, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


def test_degree_modulate_sum_replay(models, device):
    model = deepcopy(models[1][1][0])
    batch = _batch("asymmetric", device)
    compile_layers(model, policy=FusionPolicy(algebra=True))
    with trace_fusions() as events:
        expected = _evaluate(model, batch)
    gradients = [p.grad for p in model.parameters()]
    row = next(r for r in events if r["workload"]["operations"] == ["degree_modulate_sum"])
    # Force a replay independent of local timings, including the borrowed FX modules.
    record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as events:
        actual = _evaluate(model, batch)
    assert any(r["selected"] and r["workload"] == row["workload"] for r in events)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close([p.grad for p in model.parameters()], gradients, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    "name,option,error",
    [
        ("chemical", {"width": 31, "init": "torch"}, "radial channels"),
        ("harmonics", 3, "radial channels"),
        ("mix_triple_left", {"width": 24}, "equal channel widths"),
        ("mix_pair", {"width": 32, "lmax": 5}, "degree_mix lmax"),
        ("mix_quad", {"width": 32, "epsilon": 0}, "positive epsilon"),
        ("quad", 6, "output lmax"),
        ("projected", {"width": 13, "elements": 0}, "species_linear needs"),
    ],
)
def test_reject_invalid_products(name, option, error):
    _, params = recipe_pipeline(PRESETS["1L"])
    spec = dict(params["recipe"], channels=params["dim_embedding"], num_rbf=params["num_rbf"], cutoff=6.0)
    ops = spec["blocks"]["products"]["ops"]
    next(line for line in ops if line[0] == name)[-1] = option
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)


@pytest.mark.parametrize("preset", ["1L", "2L-L", "FS"])
def test_radial_gates_share_one_expansion(preset, monkeypatch):
    from enerzyme.models.layers import grace_radial

    core = _native(preset)
    assert all(not hasattr(block, "radial") for block in core.blocks)
    layer = core.pre_sequence[core._direct_rbf_index]
    assert isinstance(layer, GRACERadialLayer)
    assert len(layer.networks) == len(core.blocks)
    distances = torch.tensor([0.0, 0.8, 2.4, 4.0, core.cutoff_sr, 8.0], dtype=torch.double, requires_grad=True)
    expected = []
    originals = []
    for network, block in zip(layer.networks, core.blocks, strict=True):
        original = RadialEmbedding(
            core.n_rad_base,
            block.n_rad,
            block.lmax,
            core.cutoff_sr,
            core.cutoff_order,
            core.basis_type,
            core.radial_hidden,
            core.radial_activation,
        ).double()
        original.network.load_state_dict(network.state_dict(), strict=True)
        expected.append(original(distances).flatten(1))
        originals.extend(original.network.parameters())
    expected = torch.cat(expected, dim=-1)
    calls = []

    def observe(name):
        operation = getattr(grace_radial, name)

        def wrapper(*args):
            calls.append(name)
            return operation(*args)

        monkeypatch.setattr(grace_radial, name, wrapper)

    basis = "chebyshev_basis" if preset != "FS" else "spherical_bessel_basis"
    observe(basis)
    observe("powered_cosine_window")
    actual = layer({"Dij_sr": distances})["rbf"]
    assert calls == [basis, "powered_cosine_window"]
    assert not actual[-2:].count_nonzero()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def gradients(output, parameters):
        (force,) = torch.autograd.grad(output.square().sum(), distances, create_graph=True)
        return force, torch.autograd.grad(force.square().sum(), parameters)

    torch.testing.assert_close(
        gradients(actual, list(layer.parameters())), gradients(expected, originals), atol=1e-10, rtol=1e-10
    )


def _old_state_dict(model):
    state = model.state_dict()
    prefix = f"pre_sequence.{model._direct_rbf_index}.networks."
    for key in tuple(state):
        if key.startswith(prefix):
            index, suffix = key[len(prefix) :].split(".", 1)
            state[f"blocks.{index}.radial.network.{suffix}"] = state.pop(key)
    return state


@pytest.mark.parametrize("preset", ["1L", "custom-2L", "FS"])
def test_legacy_stack_and_checkpoint(preset):
    current = _native(preset)
    legacy = _native(preset, legacy=True)
    assert sum(isinstance(layer, GRACERadialLayer) for layer in legacy.pre_sequence) == 1
    legacy.load_state_dict(_old_state_dict(current), strict=True)
    torch.testing.assert_close(current.state_dict(), legacy.state_dict(), atol=0, rtol=0)
    batch = _batch("batch", "cpu")
    torch.testing.assert_close(_evaluate(legacy, batch), _evaluate(current, batch), atol=0, rtol=0)
    for a, b in zip(current.parameters(), legacy.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)


def test_direct_grace_accepts_distances_or_precomputed_gates():
    core = grace(preset="custom-2L", dim_embedding=8).double()
    reference = grace(preset="custom-2L", dim_embedding=8).double()
    core.load_state_dict(_old_state_dict(reference), strict=True)
    radial = core.pre_sequence[core._direct_rbf_index]
    args = (
        torch.randn(3, 8, dtype=torch.double),
        torch.tensor([1, 6, 8]),
        torch.tensor([1.0, 2.0], dtype=torch.double),
        torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=torch.double),
        torch.tensor([0, 0]),
        torch.tensor([1, 2]),
    )
    calls = []
    with radial.register_forward_hook(lambda _, inputs, out: calls.append(out["rbf"])):
        computed = core.get_output(*args)
        assert len(calls) == 1
        supplied = core.get_output(*args, rbf=calls[0])
        with pytest.raises(ValueError, match="requires rbf"):
            core.get_output(*args, rbf=calls[0][:, :-1])
        assert len(calls) == 1
    torch.testing.assert_close(supplied, computed)
    torch.testing.assert_close(supplied, reference.get_output(*args))


def test_native_accepts_an_alternate_radial_layer():
    _, params, layers = deepcopy(get_ff_core("grace"))
    next(layer for layer in layers if layer["name"] == "Core")["params"]["preset"] = "custom"
    radial = next(layer for layer in layers if layer["name"] == "GRACERadial")
    radial.update(name="BesselRBF", params=dict(flavor="default", num_rbf=12, trainable=True))
    model = build("grace", layers, params).double()
    assert not any(isinstance(m, GRACERadialLayer) for m in model.modules())
    out = _evaluate(model, _batch("batch", "cpu"))
    assert out["rbf"].shape[1] == model.num_rbf == 12
    assert out["Fa"].norm() > 0
    assert any(p.grad.norm() > 0 for p in model.pre_sequence[model._direct_rbf_index].parameters())


@pytest.mark.parametrize("preset", ["1L", "FS"])
def test_radial_layer_matches_model_precision_and_keeps_coordinate_gradients(preset):
    radial = GRACERadialLayer(6.0, preset=preset).double()
    distances = torch.tensor([0.75, 1.25, 2.5], dtype=torch.float32, requires_grad=True)
    reference = distances.detach().double().requires_grad_()
    gates = radial({"Dij_sr": distances})["rbf"]
    expected = radial.get_rbf(reference)
    torch.testing.assert_close(gates, expected, atol=0, rtol=0)
    (grad,) = torch.autograd.grad(gates.square().sum(), distances)
    (ref,) = torch.autograd.grad(expected.square().sum(), reference)
    torch.testing.assert_close(grad, ref.float(), atol=0, rtol=0)
    assert radial.get_rbf(distances[:0]).dtype == torch.double


def test_fractional_density_training_guard():
    for preset in ("1L", "FS"):
        layers, params = recipe_pipeline(PRESETS[preset])
        for model in (_native(preset), build("recipe", layers, params)):
            expected = torch.float32 if preset == "FS" else None
            assert getattr(model, "_native_cpu_inductor_forces", None) == expected
            assert model._cpu_force_inference_option == "cpp.simdlen"
    # The same sparse product graph with integer powers remains compilable.
    head = next(layer for layer in layers if layer["name"] == "GRACEEnergyReadout")
    head["params"]["fs_terms"] = [[1.0, 2.0]] * 4
    assert not getattr(build("recipe", layers, params), "_native_cpu_inductor_forces", False)


def test_reject_inconsistent_projection_and_readout_options():
    with pytest.raises(ValueError, match="sum to num_rbf"):
        GRACERadialLayer(6.0, widths=[16], n_basis=4, num_rbf=17)
    with pytest.raises(ValueError, match="projection widths and cutoff"):
        grace(built_layers=[GRACERadialLayer(6.0, preset="FS")])
    layers, params = recipe_pipeline(PRESETS["FS"])
    terms = next(layer for layer in layers if layer["name"] == "GRACEEnergyReadout")["params"]["fs_terms"]
    terms.pop()
    with pytest.raises(ValueError, match="3 terms"):
        build("recipe", layers, params)
