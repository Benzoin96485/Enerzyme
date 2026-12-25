"""Masked global attention agrees with a dense per-head computation."""

import math
import pytest
import torch
from enerzyme.models.mp.nonlocal_ import GlobalAttention, Performer


def test_global_attention_values_and_gradients():
    layer = GlobalAttention(6, 2, 0).double()
    q, k, v = [
        torch.randn(2, n, 6, dtype=torch.float64, requires_grad=True) for n in (4, 5, 5)
    ]
    valid = torch.tensor([True, False, True, True, False])
    mask = valid.expand(2, 2, 4, -1)
    out = layer(q, k, v, mask)
    a, b, c = layer.qkv_projection(q, k, v)
    scores = (a @ b.transpose(-1, -2)) / math.sqrt(a.shape[-1])
    mix = scores.masked_fill(~mask, float("-inf")).softmax(-1) @ c
    expected = layer.attn_out_proj(mix.transpose(1, 2).reshape(2, 4, 6))
    probe = torch.randn_like(out)
    torch.testing.assert_close(out, expected)
    variables = (q, k, v, *layer.parameters())
    for actual, ref in zip(
        torch.autograd.grad(out, variables, probe),
        torch.autograd.grad(expected, variables, probe),
    ):
        torch.testing.assert_close(actual, ref)


def test_performer_exact_masks_other_molecules():
    layer = Performer(3)
    q, k, v = [torch.randn(4, 3, dtype=torch.float64) for _ in range(3)]
    batch = torch.tensor([0, 0, 1, 1])
    blocks = []
    for i in range(2):
        group = batch == i
        dots = q[group] @ k[group].T
        kernel = ((dots - dots.max()) / math.sqrt(3)).exp()
        blocks.append((kernel / (kernel.sum(-1, keepdim=True) + 1e-8)) @ v[group])
    expected = torch.cat(blocks)
    torch.testing.assert_close(layer(q, k, v, 2, batch), expected)


@pytest.mark.parametrize("approximate", [False, True])
def test_spookynet_three_row_witness(approximate):
    from scripts.audits.check_spookynet_batch import probe

    result = probe(approximate)
    assert max(result[k] for k in ("value_error", "vjp_error", "cross_vjp")) < 1.e-12


@pytest.mark.parametrize("features", [None, 2])
@pytest.mark.parametrize("ties", [False, True])
def test_molecular_attention_respects_isolation_through_second_derivatives(features, ties):
    torch.manual_seed(8)
    layer = Performer(2, features)
    if features:
        layer.omega.copy_(torch.eye(2))
    batch = torch.tensor([2, 0, 2, 0, 2])  # interleaved, one empty molecule
    q, k, v = [torch.randn(5, 2, dtype=torch.double) for _ in range(3)]
    if ties:
        q.fill_(1.)
        k.fill_(-2.)
        k[0, 1] = -4.
        k[1] = 0.
    else:
        k[batch == 2] = -k[batch == 2].abs() - 2
        q[1, 1] = -12.
    inputs = [a.requires_grad_() for a in (q, k, v)]
    valid = batch[:, None] == batch[None, :]
    actual = layer(q, k, v, 3, batch, valid)
    expected = torch.empty_like(actual)
    for b in (0, 2):
        rows = batch == b
        expected[rows] = layer(q[rows], k[rows], v[rows], 1, torch.zeros_like(batch[rows]))
    torch.testing.assert_close(actual, expected)

    def derivatives(y):
        grads = torch.autograd.grad(y.square().sum(), inputs, create_graph=True)
        return grads, torch.autograd.grad(sum(g.square().sum() for g in grads), inputs)

    torch.testing.assert_close(derivatives(actual), derivatives(expected), atol=1.e-10, rtol=1.e-9)


def test_force_loss_differentiates_attention_weights_twice():
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        layer = GlobalAttention(16, 2, 0).to(device).train()
        x = torch.randn(2, 4, 16, device=device, requires_grad=True)
        energy = layer(x, x, x).square().sum()
        force, = torch.autograd.grad(energy, x, create_graph=True)
        grad, = torch.autograd.grad(force.square().sum(), layer.attn_in_proj_q.weight)
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
