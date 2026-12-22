"""Compare explicit uvu and uuu products against both EquFlashV2 gate layouts."""

from contextlib import ExitStack
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.recipe import build_recipe, check_recipe, load_recipe
from enerzyme.models.presets import default_params
from enerzyme.utils.config_handler import YamlHandler
from scripts.core_harness import build, forward, make_batch, random_molecules


CONFIG = Path(__file__).resolve().parents[1] / "enerzyme" / "config" / "recipe_equflashv2.yaml"
LEGACY = CONFIG.parent / "legacy/equflashv2_biased.yaml"


def _match(native, recipe):
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(key)) for key, p in source.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    constants = set()
    for block, target in zip(native.blocks, recipe.blocks, strict=True):
        layer, ff, fn = block.interaction, block.feedforward, target.fn
        copy(layer.norm, fn.op_norm)
        copy(layer.linear_in, fn.op_mix)
        conv = layer.conv
        assert conv.denominator.item() == 1.0 and not conv.denominator.requires_grad
        constants.add(conv.denominator)
        if conv.legacy:
            copy(conv.radial.net[0], fn.op_r1)
            copy(conv.radial.net[2], fn.op_r2)
            copy(conv.radial.net[4], fn.op_weights)
        else:
            copy(conv.radial, fn.op_weights)
        copy(conv.tp, fn.op_message)
        copy(layer.linear_mid, fn.op_mid)
        copy(layer.linear_out, fn.op_project)
        copy(ff.norm, fn.op_ff_norm)
        copy(ff.linear_1, fn.op_ff_mid)
        copy(ff.linear_2, fn.op_ff_project)
        if layer.nonlinear.tp is not None:
            copy(layer.nonlinear.tp, fn.op_higher)
            copy(ff.nonlinear.tp, fn.op_ff_higher)
    assert {p for p, _ in pairs} == set(native.parameters()) - constants
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


def _models(device, copy_major=True):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(24)
        params, layers = default_params("equflashv2")
        core = next(layer["params"] for layer in layers if layer["name"] == "Core")
        for key in ("nonlinear_kwargs", "ff_nonlinear_kwargs"):
            assert core[key] == {"copy_major": True}
            if not copy_major:
                del core[key]
        native = build("equflashv2", layers, params).double().to(device)
    return _variants(native, device, CONFIG, True)


def _variants(native, device, config, copy_major):
    with torch.random.fork_rng(devices=[]):
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(config).read_yaml().Modelhub.internal_FFs.FF01
            params = dict(ff.build_params, optimize=optimize)
            if not copy_major:
                for op in params["recipe"]["blocks"]["hidden"]["ops"]:
                    if op[1] == "irreps_bilinear_split":
                        op[-1]["copy_major"] = False
            recipe = build(ff.architecture, ff.layers, params).double().to(device)
            assert recipe.schedule == [0, 1]
            assert not recipe._scripted_force_kernels
            assert recipe.is_parity == copy_major
            assert [len(g) for g in explain_layers(recipe)["projections"]] == ([2] if optimize and config == LEGACY else [])
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _legacy_models(device, copy_major):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(24)
        params, layers = default_params("equflashv2")
        core = next(layer["params"] for layer in layers if layer["name"] == "Core")
        core.update(
            legacy=True, nonlinear_kwargs={"copy_major": copy_major}, ff_nonlinear_kwargs={"copy_major": copy_major}
        )
        native = build("equflashv2", layers, params).double().to(device)
    return _variants(native, device, LEGACY, copy_major)


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    return _models(request.param)


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def legacy(request):
    return _legacy_models(request.param, copy_major=False)


def test_legacy_copy_major():
    _compare(_legacy_models("cpu", True), "asymmetric")


def test_current_gate_defaults():
    _compare(_models("cpu", copy_major=False), "asymmetric")


def _batch(case, device):
    mols = random_molecules(108, [1] if case == "isolated" else [5, 4, 1])
    if case == "sparse":
        for mol in mols:
            mol["Ra"] *= 2
    batch = make_batch(mols)
    if case == "mirror":
        batch["Ra"] = -batch["Ra"]
    if case == "asymmetric":
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][1:]
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    force_error = (out["Fa"] - batch["Ra"].cos()).square().mean()
    (out["E"].square().mean() + force_error).backward()
    return {k: out[k].detach() for k in ("atom_embedding", "rbf", "atom_feature", "Ea", "E", "Fa")}


def _compare(models, case):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    expected = _evaluate(native, batch)
    if case == "isolated":
        assert not expected["rbf"].numel() and not expected["Fa"].count_nonzero()
        assert native.blocks[0].interaction.conv.radial.net[0].weight.grad is None
    else:
        assert expected["Fa"].norm() > 0
        for layer in native.blocks:
            assert layer.interaction.conv.radial.net[0].weight.grad.norm() > 0
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            actual = _evaluate(recipe, batch)
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("case", ["batch", "mirror", "sparse", "asymmetric", "isolated"])
def test_equflashv2_recipe(models, case):
    _compare(models, case)


@pytest.mark.parametrize("case", ["batch", "asymmetric", "isolated"])
def test_equflashv2_legacy_gate(legacy, case):
    _compare(legacy, case)


def test_equflashv2_bilinear_inputs(models):
    """Inspect both factors before the final scalar projection hides their ordering."""
    native, variants = models
    recipe = variants[-1][0]
    batch = _batch("asymmetric", next(native.parameters()).device)

    def capture(model, modules):
        values = []

        def collect(module, args):
            values.append(tuple(x.detach() for x in args))

        with ExitStack() as hooks:
            for module in modules:
                hooks.enter_context(module.register_forward_pre_hook(collect))
            forward(model, batch, torch.double)
        return values

    block, fn = native.blocks[0], recipe.blocks[0].fn
    reference = capture(native, (block.interaction.nonlinear.tp, block.feedforward.nonlinear.tp))
    actual = capture(recipe, (fn.op_higher, fn.op_ff_higher))
    assert len(reference) == 2
    for left, right, weights in reference:
        assert left.shape[1] == 8 * 32 and right.shape[1] == 9 * 32
        assert weights.shape[1] == 7 * 32 and weights.norm() > 0
        assert (right[:, :32] == 1).all()
    torch.testing.assert_close(actual, reference, atol=1e-10, rtol=1e-10)


def test_equflashv2_copy_major_symmetry(models):
    _, variants = models
    recipe = variants[-1][0]
    batch = _batch("batch", next(recipe.parameters()).device)
    axis = batch["Ra"].new_tensor([0.29, -0.69, 0.17])
    identity = torch.eye(3, dtype=axis.dtype, device=axis.device)
    rotation = torch.linalg.matrix_exp(torch.linalg.cross(axis.expand(3, -1), identity))
    direct = forward(recipe, batch, torch.double)
    for transform in (rotation, -rotation):
        rotated = forward(recipe, {**batch, "Ra": batch["Ra"] @ transform}, torch.double)
        for key in ("atom_feature", "E", "Fa"):
            expected = direct[key] @ transform if key == "Fa" else direct[key]
            torch.testing.assert_close(rotated[key], expected, atol=1e-6, rtol=1e-6)


def _spec():
    params = load_recipe(LEGACY)["Modelhub"]["internal_FFs"]["FF01"]["build_params"]
    return dict(
        params["recipe"],
        channels=params["dim_embedding"],
        cutoff=params["cutoff_sr"],
        num_rbf=params["num_rbf"],
    )


@pytest.mark.parametrize(
    "name, replacement, error",
    [
        ("norm", ["irreps_rms_norm", "polar"], "flat features"),
        ("skip", ["irreps_embed", "x", "2Cx0e + Cx1o"], "multiplicities"),
        ("skip", ["irreps_embed", "x", "Cx1o"], "no matching terms"),
        ("skip", ["irreps_unpack", "x"], "packed direct sum"),
        ("weights", ["linear", "a2", "C"], "needs 96 scalar weights"),
        ("message", ["irreps_channelwise", "x", "sh", "weights", {}], "same domain"),
        ("message", ["irreps_channelwise", "src", "sh", "weights", {"mode": "uvw", "out": "Cx0e"}], "mode uvu"),
        (
            "message",
            ["irreps_channelwise", "src", "sh", "weights", {"mode": "uvu", "out": "Cx0e", "min_dim": True}],
            "min_dim for uuu",
        ),
        (
            "message",
            ["irreps_channelwise", "src", "sh", "weights", {"mode": "uvu", "out": "Cx0o"}],
            "no path",
        ),
        (
            "message",
            ["irreps_channelwise", "src", "sh", "weights", {"mode": "uuu", "out": "Cx0e"}],
            "uuu path",
        ),
        ("raw", ["irreps_bilinear_split", "mid", {"out": "Cx0e", "copy_major": 1}], "boolean copy_major"),
        ("raw", ["irreps_bilinear_split", "mid", {"out": "Cx0o + Cx1o"}], "leading 0e"),
        ("raw", ["irreps_bilinear_split", "mid", {"out": "Cx0e + Cx1o"}], "two copies"),
        ("mid", ["irreps_linear", "conv", "5Cx0e + Cx1o + Cx2e + Cx1o + Cx2e"], "needs 160 scalar weights"),
        (
            "higher",
            ["irreps_channelwise", "left", "right", "coeff", {"out": "Cx1o + Cx2e", "mode": "uuu"}],
            "needs 192 scalar weights",
        ),
    ],
)
def test_equflashv2_type_errors(name, replacement, error):
    spec = _spec()
    for op in spec["blocks"]["hidden"]["ops"]:
        if (op[0][0] if isinstance(op[0], list) else op[0]) == name:
            op[1:] = replacement
            break
    else:
        raise AssertionError(name)
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)


def test_unpack_requires_one_output_per_irrep_term():
    spec = _spec()
    spec["blocks"]["hidden"]["ops"][-1][0] = ["s", "p"]
    with pytest.raises(ValueError, match="needs 3 output names"):
        check_recipe(spec)


def test_channelwise_scalar_filters_with_nontrivial_multiplicity():
    """A two-channel filter distinguishes uvu mixing from diagonal uuu weighting."""
    ops = [
        ["src", "sender", "x"],
        ["dst", "receiver", "x"],
        [["matrix", "diagonal"], "split_widths", "rbf", [4, 2]],
        ["mixed", "irreps_channelwise", "src", "dst", "matrix", {"out": "Cx0e", "mode": "uvu"}],
        ["direct", "irreps_channelwise", "src", "dst", "diagonal", {"out": "Cx0e", "mode": "uuu"}],
        ["message", "add", "mixed", "direct"],
        ["pooled", "sum_receiver", "message"],
        ["out", "irreps_unpack", "pooled"],
    ]
    spec = dict(
        schema=2,
        channels=2,
        num_rbf=6,
        cutoff=5.0,
        edge_convention="receiver_i",
        vectors=False,
        blocks={"product": dict(ops=ops, returns=["out"])},
        schedule=["product"],
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(410)
        model = build_recipe(spec).double()
        x = torch.randn(4, 2, dtype=torch.double, requires_grad=True)
        w = torch.randn(3, 6, dtype=torch.double, requires_grad=True)
    i, j = torch.tensor([0, 0, 2]), torch.tensor([1, 2, 3])
    actual = model.get_output(atom_embedding=x, idx_i_sr=i, idx_j_sr=j, rbf=w, Dij_sr=x.new_ones(3))[
        "atom_feature"
    ]
    mixed = torch.einsum("euv,ev->eu", w[:, :4].reshape(-1, 2, 2), x[i]) / 2**0.5
    reference = torch.zeros_like(x).index_add(0, i, x[j] * (mixed + w[:, 4:] * x[i]))
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), (x, w)),
        torch.autograd.grad(reference.square().sum(), (x, w)),
    )
