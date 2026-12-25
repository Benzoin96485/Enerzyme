"""Map the native NequIP stack to independent tensor-product instructions."""

from contextlib import ExitStack
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import build_recipe, check_recipe, load_recipe
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules


CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_nequip.yaml"


def _match(native, recipe):
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(key)) for key, p in source.named_parameters())

    for source, target in zip(
        [*native.pre_sequence, *native.post_sequence],
        [*recipe.pre_sequence, *recipe.post_sequence],
        strict=True,
    ):
        assert type(source) is type(target)
        copy(source, target)
    for source, block in zip(native.blocks, recipe.blocks, strict=True):
        interaction = source.module.interaction
        copy(interaction.linear_1, block.fn.op_mix)
        copy(interaction.radial_mlp.net[0], block.fn.op_hidden)
        copy(interaction.radial_mlp.net[2], block.fn.op_weights)
        copy(interaction.tp, block.fn.op_message)
        copy(interaction.linear_2, block.fn.op_conv)
        if interaction.sc is not None:
            copy(interaction.sc, block.fn.op_skip)
        copy(source.module.nonlin, block.fn.op_s)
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
        native = build("nequip").double().to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
            params = dict(ff.build_params, optimize=optimize)
            recipe = build(ff.architecture, ff.layers, params).double().to(device)
            assert not recipe._scripted_force_kernels
            assert recipe.schedule == [0, 1, 2, 3]
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(case, device):
    batch = make_batch(random_molecules(107, [1] if case == "isolated" else [5, 4]))
    if case == "mirror":
        batch["Ra"] = -batch["Ra"]
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("atom_embedding", "rbf", "atom_feature", "Ea", "E", "Fa")}


@pytest.mark.parametrize("case", ["batch", "mirror", "isolated"])
def test_nequip_recipe(models, case):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    expected = _evaluate(native, batch)
    if case == "isolated":
        assert not expected["rbf"].numel() and not expected["Fa"].count_nonzero()
        assert native.blocks[0].module.interaction.linear_1.weight.grad is None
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


def test_nequip_gate_parity(models):
    # The last block reads scalar energy channels only. Check intermediates
    # as well, including the 0o and 1e channels invisible in a final scalar.
    native, variants = models
    recipe = variants[-1][0]
    device = next(native.parameters()).device

    def capture(model, case):
        outputs = []

        def save(_, args, result):
            outputs.append(result.detach())

        with ExitStack() as stack:
            for block in model.blocks:
                gate = block.module.nonlin if model is native else block.fn.op_s
                stack.enter_context(gate.register_forward_hook(save))
            forward(model, _batch(case, device), torch.double)
        return outputs

    ref = capture(native, "batch")
    direct = capture(recipe, "batch")
    mirror = capture(recipe, "mirror")
    torch.testing.assert_close(direct, ref, atol=1e-10, rtol=1e-10)
    for block, before, after in zip(native.blocks, direct, mirror, strict=True):
        irreps = block.module.irreps_out
        for (_, ir), section in zip(irreps, irreps.slices()):
            assert before[:, section].norm() > 0
            torch.testing.assert_close(after[:, section], ir.p * before[:, section], atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    "name, replacement, error",
    [
        ("sh", ["irreps_harmonics", True], "lmax"),
        ("mix", ["irreps_linear", "x", "Cx0o"], "introduce a new type"),
        ("mix", ["irreps_linear", "x", "Cx5e"], "invalid irreps term"),
        ("source", ["linear_no_bias", "mix", "C"], "cannot mix packed irreps"),
        ("weights", ["linear_no_bias", "act", "C"], "needs 64 scalar weights"),
        ("message", ["irreps_tp", "mix", "sh", "weights", ["0e", "1o"]], "same domain"),
        ("message", ["irreps_tp", "source", "sh", "weights", ["0o", "1o"]], "unreachable"),
        ("message", ["irreps_tp", "source", "sh", "weights", ["1o", "1o"]], "distinct"),
        ("conv", ["irreps_linear", "pooled", "Cx0e + Cx1o"], "irreps_gate needs input"),
    ],
)
def test_nequip_type_errors(name, replacement, error):
    params = load_recipe(CONFIG)["Modelhub"]["internal_FFs"]["FF01"]["build_params"]
    spec = dict(params["recipe"], channels=params["dim_embedding"], cutoff=params["cutoff_sr"], num_rbf=8)
    line = next(op for op in spec["blocks"]["first"]["ops"] if op[0] == name)
    line[1:] = replacement
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)


def test_unequal_multiplicities_and_quadrupoles():
    # A custom two-step contraction. Tensor products take two input channels
    # per harmonic, then repack differently sized order-one and order-two fields.
    ops = [
        ["sh", "irreps_harmonics", 2],
        ["basis", "irreps_linear", "sh", "2x0e + 2x1o + 2x2e"],
        ["src", "sender", "x"],
        ["weights", "linear_no_bias", "rbf", "6C"],
        ["edge", "irreps_tp", "src", "basis", "weights", ["0e", "1o", "2e"]],
        ["pooled", "sum_receiver", "edge"],
        ["mixed", "irreps_linear", "pooled", "6x0e + 2x1o + 1x2e"],
        [["s", "p", "d"], "irreps_gate", "mixed", "Cx0e + 2x1o + 1x2e"],
        ["pd", "irreps_pack", "p", "d"],
        ["scalars", "irreps_fc", "pd", "pd", "Cx0e"],
        ["self", "irreps_gate", "scalars", "Cx0e"],
        ["out", "add", "s", "self"],
    ]
    spec = dict(
        schema=2,
        channels=3,
        num_rbf=2,
        cutoff=5.0,
        edge_convention="receiver_i",
        vectors=False,
        blocks={"custom": dict(ops=ops, returns=["out"])},
        schedule=["custom"],
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(108)
        model = build_recipe(spec).double()
        i, j = torch.where(~torch.eye(4, dtype=torch.bool))
        pos = torch.randn(4, 3, dtype=torch.double)
        x = torch.randn_like(pos)
        rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=pos.dtype))

    def features(coords):
        vector = coords[j] - coords[i]
        d = vector.norm(dim=-1)
        basis = torch.stack((d.sin(), d.cos()), -1)
        return model.get_output(
            atom_embedding=x,
            idx_i_sr=i,
            idx_j_sr=j,
            vij_sr=vector,
            Dij_sr=d,
            rbf=basis,
        )["atom_feature"]

    result = features(pos)
    assert result.norm() > 0
    torch.testing.assert_close(features(pos @ rotation), result, atol=1e-10, rtol=1e-10)
