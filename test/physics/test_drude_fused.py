"""Isolated Drude kernel comparisons including mixed derivatives and replay."""

import pytest
import torch

from enerzyme.models.layers import drude
from enerzyme.models.layers.drude import DrudeEnergyLayer


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _data(n, k, dtype):
    torch.manual_seed(254)
    p = torch.arange(n, device="cuda", dtype=dtype)
    p = torch.stack((p % 4, p // 4 % 4, p // 16), dim=1) * 1.35
    v = p.new_empty(n, k, 3).uniform_(-.17, .17)
    q = p.new_empty(n, k + 1).normal_(0., .4)
    width = p.new_empty(n).uniform_(.06, .17)
    return p, v, q, width


def test_fused_option_leaves_cpu_and_checkpoint_unchanged():
    layer = DrudeEnergyLayer(fused_pairs=True).double()
    assert not DrudeEnergyLayer().fused_pairs
    layer.load_state_dict(DrudeEnergyLayer().state_dict(), strict=True)
    p = torch.randn(32, 3, dtype=torch.float64)
    v = p.new_zeros((32, 4, 3))
    q = p.new_ones((32, 5))
    torch.testing.assert_close(layer._pairs(p, v, q), DrudeEnergyLayer()._pairs(p, v, q))


@cuda
@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("hard", [True, False])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_pair_pullbacks(k, hard, dtype):
    pytest.importorskip("triton")
    p, v, q, width = _data(36, k, dtype)
    # Coincident cores, a clamped diffuse width, and an exact split.
    p[1] = p[0]
    p[2, 0] = 6.
    width[0] = .005
    inputs = [z.requires_grad_() for z in ((p, v, q, width) if hard else (p, v, q))]
    grad = torch.randn_like(width, requires_grad=True)
    probes = [torch.randn_like(z) for z in inputs]

    def run(fused):
        out = DrudeEnergyLayer(fused_pairs=fused, split=6. + (0.137 if k == 2 else 0.))._pairs(*inputs)
        if fused:
            assert type(out.grad_fn).__name__ == "_PairEnergyBackward"
        first = torch.autograd.grad(out, inputs, grad, create_graph=True)
        second = torch.autograd.grad(first, (*inputs, grad), probes)
        return out, *first, *second

    tol = 3.e-4 if dtype == torch.float32 else 3.e-10
    for actual, expected in zip(run(True), run(False)):
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_moving_sites_and_local_spring_adjoint(dtype):
    pytest.importorskip("triton")
    p, v, charges, width = _data(39, 4, dtype)
    q = -.30 + charges[:, 0] * .01
    core = -4 * q + charges[:, 1] * .1
    alpha = torch.full_like(q, .7)
    inputs = tuple(t.contiguous().requires_grad_() for t in (p, v, core, q, width, alpha))
    probe = torch.randn_like(p)
    tol = 3.e-5 if dtype == torch.float32 else 3.e-10

    def run(fused):
        layer = DrudeEnergyLayer(fused_pairs=fused, scf_tol=1.e-4 if dtype == torch.float32 else 1.e-10)
        with torch.no_grad():
            field = layer._field(p, v, charges)
            moved = layer._field(p, v + .2 * probe[:, None, :], charges)
            assert (field - moved).abs().max() > 1.e-4
        hard, pol, delta = layer._system(*inputs, None, None)
        g = torch.autograd.grad((hard + pol).sum(), inputs, create_graph=True)
        mixed = torch.autograd.grad((g[0] * probe).sum(), inputs)
        return field, moved, hard, pol, delta, *g, *mixed

    for actual, expected in zip(run(True), run(False)):
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


@cuda
def test_graph_retry_and_skin_expiry():
    pytest.importorskip("triton")
    from enerzyme.models.ff import build_model
    from enerzyme.models.penne.inference import MolecularReplay
    from enerzyme.models.presets import default_params
    from enerzyme.diagnostics.harness import hcg_batch

    torch.manual_seed(41)
    params, layers = default_params("penne")
    next(layer for layer in layers if layer["name"] == "DrudeEnergy")["params"]["fused_pairs"] = True
    model = build_model("penne", layers, params, 0).float().cuda().eval().requires_grad_(False)
    n = 40
    batch = hcg_batch(0, "cuda")
    pos = batch["Ra"][:n]
    i, j = torch.where(~torch.eye(n, device="cuda", dtype=torch.bool))
    batch.update(Ra=pos, idx_i=i, idx_j=j, Za=batch["Za"][:n], N=[n], batch_seg=batch["batch_seg"][:n])
    for steps in (1, 9):
        replay = MolecularReplay(model, batch, scf_steps=steps)
        for shift in (0., .04, .35, 0.):
            r = pos.clone()
            r[1, 0] += shift
            out = model({**batch, "Ra": r.requires_grad_()})
            current = replay(r)
            assert replay.done.item() == (steps > 1)
            torch.testing.assert_close(current, (out["E"], out["Fa"]), rtol=2.e-4, atol=5.e-4)


@cuda
def test_no_soft_pair_acceleration_for_periodic_images(monkeypatch):
    p, v, q, width = _data(34, 4, torch.float32)
    i, j = torch.triu_indices(len(p), len(p), 1, device="cuda")
    images = (i, j, p[i] - p[j] + p.new_tensor([5., 1., .2]))
    args = (p, v, q, width, images)
    expected = DrudeEnergyLayer()._pairs(*args)
    monkeypatch.setattr(drude, "_fused", lambda *args: pytest.fail("periodic pair reached isolated kernel"))
    torch.testing.assert_close(DrudeEnergyLayer(fused_pairs=True)._pairs(*args), expected)
