"""Check the complete DimeNet++ YAML against the native architecture."""

from pathlib import Path

import numpy as np
import pytest
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.basis.fourier_bessel import SphericalFourierBesselBasis
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules


CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_dimenetpp.yaml"


def _copy_weights(native, recipe):
    """Map each declared linear to its checkpoint path, including all five taps."""
    pairs = []

    def match(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        for name, param in source.named_parameters():
            pairs.append((param, target.get_parameter(name)))

    for step, block in enumerate(recipe.recipe_plan["blocks"].values()):
        paths = {
            "read_rbf": f"head.readouts.{step}.dense_rbf",
            "read_up": f"head.readouts.{step}.up",
        }
        if step == 0:
            paths.update(dense_rbf="embed.embedding.dense_rbf", dense="embed.embedding.dense")
        else:
            prefix = f"blocks.{step - 1}.interaction."
            for name in (
                "dense_ji",
                "dense_kj",
                "dense_rbf1",
                "dense_rbf2",
                "dense_sbf1",
                "dense_sbf2",
                "down",
                "up",
                "final_before_skip",
            ):
                paths[name] = prefix + name
            for path, keys in (
                ("layers_before_skip.0", ("before1", "before2")),
                ("layers_after_skip.0", ("after1", "after2")),
                ("layers_after_skip.1", ("after3", "after4")),
            ):
                for i, key in enumerate(keys, 1):
                    paths[key] = f"{prefix}{path}.dense{i}"
        for key, path in paths.items():
            target = block["parameters"][key + ".weight"].rsplit(".", 1)[0]
            match(native.get_submodule(path), recipe.get_submodule(target))
    for source, target in zip(
        [*native.pre_sequence, *native.post_sequence], [*recipe.pre_sequence, *recipe.post_sequence], strict=True
    ):
        assert type(source) is type(target)
        match(source, target)
    assert len(pairs) == len(set(native.parameters())) == len(set(recipe.parameters()))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    # The native semi-orthogonal initializer uses NumPy, the recipe also uses torch.
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            np.random.seed(61)
            torch.manual_seed(19)
            native = build("dimenet++").double().to(request.param)
            variants = []
            for optimize in (False, True):
                ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
                params = dict(ff.build_params, optimize=optimize)
                recipe = build_model(ff.architecture, ff.layers, params, verbose=0).double().to(request.param)
                assert recipe.schedule == [0, 1, 2, 3, 4]
                assert recipe.dim_feature_out == native.dim_feature_out == 256
                assert recipe.num_output_blocks == native.num_output_blocks == 5
                variants.append((recipe, _copy_weights(native, recipe)))
    finally:
        np.random.set_state(numpy_state)
    return native, variants


def _evaluate(model, batch, target):
    model.zero_grad(set_to_none=True)
    angular = []
    values = {}

    def capture(_, args, out):
        # The recipe's first scheduled block replaces the native embedding tap.
        edges = [tap.edge for tap in args[2]]
        if isinstance(edges[0], dict):
            edges = [edge["bond"] for edge in edges[1:]]
        values["bonds"] = torch.stack([edge.detach() for edge in edges], dim=-1)
        values["taps"] = out["atom_feature"].detach()

    (basis,) = [m for m in model.modules() if isinstance(m, SphericalFourierBesselBasis)]
    with (
        basis.register_forward_hook(lambda _, args, out: angular.append(out.detach())),
        model.head.register_forward_hook(capture),
    ):
        out = forward(model, batch, torch.float64, train=True)
    (out["E"].square().mean() + (out["Fa"] - target).square().mean()).backward()
    assert len(angular) == 1
    assert values["bonds"].shape[1:] == (128, 5)
    assert values["taps"].shape == (len(target), 256, 5)
    values["angular"] = angular[0]
    values.update({key: out[key].detach() for key in ("Ea", "E", "Fa")})
    return values


@pytest.mark.parametrize("case", ["batch", "pairs", "images", "empty"])
def test_dimenetpp_recipe(models, case):
    native, variants = models
    device = next(native.parameters()).device
    sizes = {"batch": (5, 3), "pairs": (2, 2), "images": (2,), "empty": (1,)}[case]
    batch = make_batch(random_molecules(21, sizes, density=0.18))
    if case == "images":
        # Two distinct bonds per endpoint. DimeNet++ excludes k == i by
        # atom id even when k is a different image, unlike the line graph.
        batch.update(
            idx_i=torch.tensor([0, 1, 0, 1]),
            idx_j=torch.tensor([1, 0, 1, 0]),
            offsets=torch.tensor([[0, 0, 0], [0, 0, 0], [-2, 0, 0], [2, 0, 0]], dtype=torch.double),
        )
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    target = torch.randn(batch["Ra"].shape, dtype=torch.double, generator=torch.Generator().manual_seed(17)).to(
        device
    )
    reference = _evaluate(native, batch, target)
    # Each pair has two directed edges. Excluding backtracking leaves no paths.
    empty = case != "batch"
    assert reference["angular"].shape[1] == 42
    assert (len(reference["angular"]) == 0) == empty
    if case == "images":
        assert len(reference["bonds"]) == 4
    if case != "empty":
        assert reference["E"].norm() > 0 and reference["Fa"].norm() > 0
    assert (native.blocks[0].interaction.dense_sbf1.weight.grad is None) == empty
    for recipe, pairs in variants:
        actual = _evaluate(recipe, batch, target)
        torch.testing.assert_close(actual, reference, atol=1e-10, rtol=1e-10)
        for source, dest in pairs:
            assert (source.grad is None) == (dest.grad is None)
            if source.grad is not None:
                torch.testing.assert_close(dest.grad, source.grad, atol=1e-10, rtol=1e-10)
