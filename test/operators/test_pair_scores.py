"""Single-head rectangular pair contraction, with directed and repeated rows."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.mp.ops import attention


def _trial():
    return SimpleNamespace(choose=lambda *args: True, used=False)


def _inputs(dtype):
    gen = torch.Generator().manual_seed(141)
    q, k = (torch.randn(n, 16, generator=gen, dtype=dtype)[:, ::2].requires_grad_() for n in (104, 76))
    i, j = (torch.randint(n, (5000, 2), generator=gen)[:, 0] for n in (98, 71))
    return q, k, i, j


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dense_directed_rows_and_mixed_derivatives(dtype):
    q, k, i, j = _inputs(dtype)
    v = torch.linspace(-.1, .1, len(i), dtype=dtype)[:, None].requires_grad_()

    def run(optimize):
        z = attention.sparse_head_dot(q, k, i, j, 1, gate=v, scale=.25, trial=_trial(), optimize=optimize)
        grads = torch.autograd.grad(z.square().sum(), (q, k, v), create_graph=True)
        higher = torch.autograd.grad(grads[0].sin().sum(), (q, k, v))
        return z, grads, higher

    literal = run(False)
    with patch.object(attention, "_coo", side_effect=AssertionError("unexpected fallback")):
        result = run(True)
    tol = 2e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(result, literal, atol=tol, rtol=tol)


def test_dense_scores_missing_gradients_and_late_autocast():
    q, k, i, j = _inputs(torch.float32)
    for x, y in ((q, k), (q, k.detach()), (q.detach(), k)):
        z = attention.sparse_head_dot(x, y, i.int(), j, 1, trial=_trial())
        active = tuple(t for t in (x, y) if t.requires_grad)
        grads = torch.autograd.grad(z.sum(), active, create_graph=True, retain_graph=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            again = torch.autograd.grad(z.sum(), active)
        torch.testing.assert_close(grads, again, rtol=0, atol=0)
        if len(active) == 2:
            assert torch.autograd.grad(grads[0].sum(), q, allow_unused=True) == (None,)
        else:
            assert not grads[0].requires_grad


def test_dense_scores_delayed_vjp_uses_original_banks():
    q, k, i, j = _inputs(torch.float64)
    expected = attention.sparse_head_dot(q, k, i, j, 1, optimize=False)
    with patch.object(attention, "_coo", side_effect=AssertionError("unexpected fallback")):
        value = attention.sparse_head_dot(q, k, i, j, 1, trial=_trial())
    with torch.no_grad():
        q.zero_()
        k[0].add_(1)
    baseline = torch.autograd.grad(expected.sum(), (q, k))
    torch.testing.assert_close(torch.autograd.grad(value.sum(), (q, k)), baseline)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dense_scores_strong_cancellation_defers_to_original(dtype):
    q = torch.zeros(100, 32, dtype=dtype)
    k = torch.ones_like(q)
    q[:, [0, 1, 4]] = q.new_tensor([1e20, 1, -1e20])
    i, j = torch.triu_indices(100, 100, 1)
    assert attention._dense_cpu_scores(q, k, i, j, _trial()) is None
    actual = attention.sparse_head_dot(q, k, i, j, 1, trial=_trial())
    torch.testing.assert_close(actual, attention.sparse_head_dot(q, k, i, j, 1, optimize=False), atol=0, rtol=0)


def test_dense_scores_guards_and_unused_nan():
    q, k, i, j = _inputs(torch.float32)
    dense = partial(attention._dense_cpu_scores, trial=_trial())
    assert dense(q, k, i, j) is not None
    assert dense(q, k, i[:0], j[:0]) is None
    assert dense(q.repeat(10, 1), k, i, j) is None
    assert dense(q, k, -i, j) is None
    assert dense(q * 1e30, k * 1e20, i, j) is None
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert dense(q, k, i, j) is None
    with patch("torch.are_deterministic_algorithms_enabled", return_value=True):
        assert dense(q, k, i, j) is None
    with patch("enerzyme.models.mp.backend_precision.full_precision_matmul", return_value=False):
        assert dense(q, k, i, j) is None
    with md_inference_kernels(False):
        assert dense(q, k, i, j) is None
    with torch.no_grad():
        k[-1, 0] = float("nan")
    assert dense(q, k, i, j) is None
    values = attention.sparse_head_dot(q, k, i, j, 1, trial=_trial())
    assert all(g.isfinite().all() for g in torch.autograd.grad(values.sum(), (q, k)))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
def test_dense_scores_alias_and_empty_vjps(device):
    q, _, i, j = _inputs(torch.float64)
    q, i, j = (t.to(device) for t in (q, i, j))

    def run(optimize, n):
        trial = _trial()
        values = attention.sparse_head_dot(q, q, i[:n], j[:n], 1, trial=trial, optimize=optimize)
        assert trial.used == (optimize and n > 0 and device == "cpu")
        grad, = torch.autograd.grad(values.sin().sum(), q, create_graph=True)
        second, = torch.autograd.grad(grad.sum(), q)
        return values, grad, second

    for n in (0, len(i)):
        torch.testing.assert_close(run(True, n), run(False, n), atol=5e-11, rtol=5e-11)


def test_unmeasured_dot_keeps_edge_order_even_when_eager_kernels_are_enabled():
    # Benign forward products can still have an ill-conditioned adjoint.
    # The dense sum groups by source, whereas COO sees the input order.
    q = torch.ones(100, 8, dtype=torch.float64, requires_grad=True)
    k = torch.ones_like(q)
    i, j = torch.triu_indices(100, 100, 1)
    j[1:3] = j[1:3].flip(0)
    dy = q.new_zeros(len(i), 1)
    dy[:3, 0] = q.new_tensor([1e20, 1, -1e20])
    with md_inference_kernels():
        expected = attention.sparse_head_dot(q, k, i, j, 1, optimize=False)
        with patch.object(attention, "_dense_cpu_scores", side_effect=AssertionError("unmeasured")):
            actual = attention.sparse_head_dot(q, k, i, j, 1)
    torch.testing.assert_close(torch.autograd.grad(actual, q, dy), torch.autograd.grad(expected, q, dy),
                               atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_grouped_pair_scores_live_types_and_delayed_gradients(dtype):
    from enerzyme.models.layers.dispersion.interpolation import pair_coefficients

    gen = torch.Generator().manual_seed(342)
    n, groups, width = 91, 5, 7
    q = torch.rand(n, groups, 2 * width, dtype=dtype, generator=gen)[:, :, ::2].requires_grad_()
    k = torch.rand(n, 2 * width, dtype=dtype, generator=gen)[:, ::2].requires_grad_()
    i = torch.randint(n, (8023, 3), dtype=torch.int32, generator=gen)[:, 1]
    j = torch.randint(n - 1, (len(i), 3), generator=gen)[:, 2]
    tags = torch.arange(n) % groups
    pending = []
    for t in (tags, tags.roll(1)):
        trial = _trial()
        with patch.object(trial, "choose", wraps=trial.choose) as select:
            got = pair_coefficients(k, q, t, i, j, trial=trial)
        assert trial.used and select.call_count == 1
        assert select.call_args.args[0] is q  # preserve the 3D shape in the measured key
        assert select.call_args.args[-1] >= 8 * (2 * n * n + len(i) + q.numel() + k.numel())
        pending.append((got, pair_coefficients(k, q, t, i, j)))

    def derivatives(output):
        first = torch.autograd.grad(output.sin().mean(), (q, k), create_graph=True)
        second = torch.autograd.grad(first[0].sum() + first[1].cos().sum(), (q, k))
        return output, first, second

    tol = 2e-5 if dtype == torch.float32 else 1e-12
    for got, ref in reversed(pending):
        torch.testing.assert_close(derivatives(got), derivatives(ref), atol=tol, rtol=tol)
    trial = SimpleNamespace(choose=lambda *args: False, used=False)
    torch.testing.assert_close(pair_coefficients(k, q, tags, i, j, trial=trial), pending[0][1], atol=0, rtol=0)
    assert not trial.used
    with torch.no_grad():
        k[-1, 0] = float("nan")
    trial = _trial()
    result = pair_coefficients(k, q, tags, i, j, trial=trial)
    assert not trial.used and all(t.isfinite().all() for t in torch.autograd.grad(result.sum(), (q, k)))
