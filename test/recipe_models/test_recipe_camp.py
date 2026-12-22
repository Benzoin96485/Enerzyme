"""Editable ordered Cartesian moments and independent radial path weights."""

from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.models.mp.recipe.cartesian_moments import contract
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

RECIPE = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_camp.yaml"


def _match(native, recipe):
    pairs = []

    def copy(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        pairs.extend((p, dst.get_parameter(name)) for name, p in src.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    for block, program in zip(native.blocks, recipe.blocks):
        for name, modules in (
            ("pre", block.pre_mix),
            ("mix", block.atomic.path_mix),
            ("m", block.atomic.channel_mix),
            ("hyper", block.hyper.path_mix),
            ("post", block.post_mix),
            ("skip", block.residual_mix),
        ):
            for rank, mix in (modules or {}).items():
                copy(mix, getattr(program.fn, f"op_{name}{rank}"))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(51)
        layers, params = recipe_pipeline(RECIPE)
        native = (
            build(
                "camp",
                [
                    {"name": "RangeSeparation"},
                    {"name": "RandomAtomEmbedding"},
                    {
                        "name": "Core",
                        "params": {
                            "preset": "custom",
                            "max_v": 2,
                            "num_layers": 2,
                            "max_chebyshev_degree": 3,
                            "atomic_numbers": [1, 6, 7, 8],
                        },
                    },
                    {"name": "CAMPEnergyReadout"},
                    {"name": "EnergyReduce"},
                    {"name": "Force"},
                ],
                {key: params[key] for key in ("dim_embedding", "max_Za", "cutoff_sr")},
            )
            .double()
            .to(device)
        )
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double().to(device)
            assert recipe.feature_spec == native.feature_spec
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants, device


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("atom_embedding", "rbf", "atom_feature", "Ea", "E", "Fa")}


def _batch(case, device):
    batch = make_batch(random_molecules(108, [1] if case == "isolated" else [5, 4, 1]))
    if case == "asymmetric":
        keep = batch["idx_i"] < batch["idx_j"]
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][keep]
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@pytest.mark.parametrize("case", ["batch", "asymmetric", "isolated"])
def test_recipe_camp(models, case):
    native, variants, device = models
    batch = _batch(case, device)
    expected = _evaluate(native, batch)
    assert expected["atom_feature"].shape == (len(batch["Za"]), 4, 2)
    assert expected["rbf"].shape[1] == 36
    radial = native.pre_sequence[native._direct_rbf_index]
    if case == "isolated":
        assert not expected["rbf"].numel() and not expected["Fa"].count_nonzero()
        assert all(p.grad is None for p in radial.parameters())
    else:
        assert expected["Fa"].norm() > 0
        assert all(bank.radial.coeff.grad.norm() > 0 for bank in radial.banks)
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            actual = _evaluate(recipe, batch)
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    "name,arguments,error",
    [
        ("c12", ["d2", "s1"], "smaller rank"),
        ("c12", ["s1", "tensor"], "same domain"),
        ("mix0", ["atomic0", 5], "positive path count"),
        ("mix0", ["atomic0", True], "positive path count"),
        ("d2", ["bond_vector", 7], "rank in 0..6"),
        ("d2", ["bond_vector", False], "rank in 0..6"),
        ("d2", ["x", 2], "one polar vector"),
    ],
)
def test_invalid_cartesian_paths(name, arguments, error):
    _, params = recipe_pipeline(RECIPE)
    spec = dict(params["recipe"], channels=4, num_rbf=36, cutoff=5.0)
    ops = spec["blocks"]["refine"]["ops"]
    instructions = (op for line in ops for op in (line["sequence"] if isinstance(line, dict) else [line]))
    op = next(line for line in instructions if line[0] == name)
    op[2:] = arguments
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)


def test_contract_rank_three_uses_leading_axes():
    feature = torch.arange(36, dtype=torch.double).view(2, 9, 2)
    sink = torch.arange(54, dtype=torch.double).view(2, 27, 1)
    expected = torch.einsum("nijc,nijk->nkc", feature.view(2, 3, 3, 2), sink.view(2, 3, 3, 3))
    torch.testing.assert_close(contract(feature, sink, 2, 3), expected)
