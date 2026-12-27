"""MACE's compiled kernels preserve the eager checkpoint and its derivatives."""
import copy

import pytest
import torch

from enerzyme.models import pipeline
from enerzyme.models.ff import build_model, get_ff_core


@pytest.fixture(scope="module", autouse=True)
def isolate_fullgraph_compilations():
    # Earlier tests compile the same BaseFFCore.forward with different
    # backends. Keep Dynamo's ordinary specialization budget for this suite.
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _mace_models(codegen):
    constructor, defaults, layer_params = get_ff_core("mace")
    params = {**defaults, "dim_embedding": 4, "num_rbf": 3, "max_Za": 8, "cutoff_sr": 2.0}
    layers = copy.deepcopy(layer_params)
    core = next(layer["params"] for layer in layers if layer["name"] == "Core")
    core.update(additional_hidden_irreps="4x1o", radial_MLP=[8], MLP_irreps="4x0e")
    torch.manual_seed(61)
    reference = pipeline._build_layers(constructor, layers, params, verbose=0)
    model = build_model("mace", layers, {**params, "e3nn_codegen": codegen}, verbose=0)
    assert reference._scripted_force_kernels and not model._scripted_force_kernels
    assert set(model.state_dict()) == set(reference.state_dict())
    model.load_state_dict(reference.state_dict(), strict=True)
    model = copy.deepcopy(model)
    return reference, model, params


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("codegen", ["default", "fx"])
# Use the production VJP capture options also on 2.5, where fullgraph
# does not enable data-dependent cutoff lengths by default.
@torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True, capture_scalar_outputs=True)
def test_mace_fx_checkpoint_sparse_edges_and_derivatives(dtype, codegen):
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        reference, model, params = _mace_models(codegen)
        compiled = torch.compile(model, fullgraph=True, backend="eager")
        features = dict(
            Za=torch.tensor([1, 8]), batch_seg=torch.zeros(2, dtype=torch.long),
            N=[2],
        )
        for pair_count, distance in ((1, 1.1), (1, 3.0), (0, 1.1)):
            # Exercise a directed pair, a filtered pair, and an empty input list.
            features["idx_i"] = torch.tensor([0], dtype=torch.long)[:pair_count]
            features["idx_j"] = torch.tensor([1], dtype=torch.long)[:pair_count]
            positions = torch.tensor([[0.1, -0.2, 0.2], [distance, 0.1, -0.3]], requires_grad=True)
            expected = reference({**features, "Ra": positions})
            actual = compiled({**features, "Ra": positions})
            for field in ("E", "Fa"):
                torch.testing.assert_close(actual[field], expected[field])
            for net, outputs in ((reference, expected), (model, actual)):
                net.zero_grad(set_to_none=True)
                (outputs["E"].square().sum() + outputs["Fa"].square().sum()).backward()
            for (name, p), (reference_name, q) in zip(model.named_parameters(), reference.named_parameters()):
                assert name == reference_name
                if q.grad is None:
                    if p.grad is not None:
                        # A traced cutoff can empty a previously nonempty edge batch.
                        assert pair_count == 1 and distance > params["cutoff_sr"]
                        torch.testing.assert_close(p.grad, torch.zeros_like(p.grad), atol=0, rtol=0)
                    continue
                assert p.grad is not None
                torch.testing.assert_close(p.grad, q.grad, msg=name)

            def force_jacobian(net):
                return torch.autograd.functional.jacobian(
                    lambda xyz: net({**features, "Ra": xyz})["Fa"], positions,
                )

            torch.testing.assert_close(force_jacobian(compiled), force_jacobian(reference))
    finally:
        torch.set_default_dtype(old_dtype)


@pytest.mark.parametrize("codegen", ["default", "fx"])
def test_ordinary_mace_fx_leaves_isolated_coordinates_unused(codegen):
    reference, model, _ = _mace_models(codegen)
    compiled = torch.compile(model, backend="aot_eager")
    for pairs, distance in [(1, 1.1), (1, 3.0), (0, 1.1), (1, 1.1)]:
        features = {
            "Za": torch.tensor([1, 8]), "batch_seg": torch.zeros(2, dtype=torch.long), "N": [2],
            "idx_i": torch.tensor([0])[:pairs], "idx_j": torch.tensor([1])[:pairs],
        }

        def coordinate_gradient(runner):
            positions = torch.tensor([[0.1, -0.2, 0.2], [distance, 0.1, -0.3]], requires_grad=True)
            outputs = runner({**features, "Ra": positions})
            loss = outputs["E"].square().sum() + outputs["Fa"].square().sum()
            return torch.autograd.grad(loss, positions, allow_unused=True)[0]

        expected = coordinate_gradient(reference)
        actual = coordinate_gradient(compiled)
        if pairs == 0 or distance > 2:
            assert expected is None and actual is None
        else:
            torch.testing.assert_close(actual, expected)
