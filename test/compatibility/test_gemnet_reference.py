"""Offline graph checks and optional matched-weight GemNet-T regression."""

import os

import numpy as np
import pytest
from scipy.special import spherical_jn
import torch

from enerzyme.certification.inputs import tensor_digest
from enerzyme.models.mp.fusion import compile_layers
from scripts.benchmarks.architectures import gemnet_reference as gemnet
from scripts.benchmarks.architectures.check_references import R, Z, parameter_gradients
from scripts.benchmarks.architectures.references import graph


def test_gemnet_reference_indices():
    # Unsorted directed edges, unequal degrees and a pair exactly on the cutoff.
    batch = dict(Ra=torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [5., 0., 0.]]),
                 Za=torch.tensor([8, 1, 1, 7]), batch_seg=torch.zeros(4, dtype=torch.long),
                 idx_i=torch.tensor([0, 3, 2, 1, 1, 2, 0, 0, 1, 3]),
                 idx_j=torch.tensor([2, 0, 1, 0, 2, 0, 1, 3, 3, 1]))
    args = gemnet._indices(batch)
    i, j, swap = args["id_a"], args["id_c"], args["id_swap"]
    assert list(zip(i.tolist(), j.tolist())) == [(0, 2), (2, 1), (1, 0), (1, 2), (2, 0), (0, 1), (1, 3), (3, 1)]
    assert torch.equal(i[swap], j) and torch.equal(j[swap], i)
    assert torch.equal(args["id_undir"][swap], args["id_undir"])
    edge, other = torch.where((i[:, None] == i) & (j[:, None] != j))
    assert torch.equal(args["id3_reduce_ca"], edge)
    assert torch.equal(args["id3_expand_ba"], other)
    assert args["Kidx3"].tolist() == [0, 0, 0, 1, 0, 1, 0, 0, 0, 1]
    with pytest.raises(ValueError, match="nonperiodic"):
        gemnet._indices(dict(batch, offsets=torch.zeros(10, 3)))
    with pytest.raises(ValueError, match="Z"):
        gemnet._indices(dict(batch, Za=batch["Za"] + 93))
    with pytest.raises(ValueError, match="reverse"):
        gemnet._indices(dict(batch, idx_i=batch["idx_i"][1:], idx_j=batch["idx_j"][1:]))


@pytest.mark.skipif(not os.getenv("GEMNET_PYTORCH_ROOT"), reason="requires a local TUM-DAML/gemnet_pytorch checkout")
def test_gemnet_reference_weights_and_derivatives():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        ref = gemnet.reference(os.environ["GEMNET_PYTORCH_ROOT"]).double()
        batch = graph(Z, R, dtype=torch.float64)
        x = batch["Ra"].requires_grad_()
        e, f = gemnet.prepare(ref, batch, training=True)(x)
        total, mixed = parameter_gradients(ref, e, f)
        assert len(total) == len(mixed) == 122
        assert sum(k.endswith(".scale_factor") for k, _ in ref.named_parameters()) == 17
        original = tensor_digest(ref.state_dict().items())
        tables = {"pre_sequence.2.prefactor", "pre_sequence.4.basis.zeros", "pre_sequence.4.basis.normalizer"}

        def other_tensors(model):
            # named_buffers deduplicates the radial_basis_function.prefactor alias.
            tensors = (*model.named_parameters(), *model.named_buffers())
            return tensor_digest((k, v) for k, v in tensors if k not in tables)

        for backend in ("native", "recipe"):
            model = gemnet.build(backend).double()
            defaults = {k: v.clone() for k, v in model.named_buffers() if k in tables}
            pullback = gemnet.transfer(ref, model)
            compile_layers(model, enabled=backend == "recipe")
            assert defaults.keys() == tables
            assert all(torch.equal(model.get_buffer(k), v) for k, v in defaults.items())
            for matched in (False, True):
                if matched:
                    other = other_tensors(model)
                    gemnet.match_basis_constants(ref, model)
                    # SciPy must see the float32 roots, even for an FP64 model.
                    basis = model.pre_sequence[4].basis
                    roots = defaults["pre_sequence.4.basis.zeros"].float()
                    assert torch.equal(basis.zeros, roots.double())
                    normalizer = np.sqrt(2.) / np.abs(spherical_jn(np.arange(1, 8)[:, None], roots.numpy()))
                    np.testing.assert_allclose(basis.normalizer.numpy(), normalizer, rtol=1e-13)
                    assert model.pre_sequence[2].prefactor.item() == (2. / 5.) ** .5
                    assert other == other_tensors(model)
                tol = 1e-9 if matched else 1e-6
                out = model(dict(batch))
                torch.testing.assert_close(out["E"].flatten(), e, atol=tol, rtol=tol)
                torch.testing.assert_close(out["Fa"], f, atol=tol, rtol=tol)
                gradients = parameter_gradients(model, out["E"], out["Fa"])
                for expected, actual in zip((total, mixed), gradients, strict=True):
                    torch.testing.assert_close(pullback(actual), expected, atol=tol, rtol=tol)
            with pytest.raises(ValueError, match="float64"):
                gemnet.match_basis_constants(ref, model.float())
        assert tensor_digest(ref.state_dict().items()) == original
        ref.eval().requires_grad_(False)
        _, api = gemnet.prepare(ref, batch, api=True)(x)
        _, frozen = gemnet.prepare(ref, batch)(x)
        assert x.requires_grad and api.requires_grad and not frozen.requires_grad
        torch.testing.assert_close(api, frozen)
