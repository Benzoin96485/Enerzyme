"""Receiver moment scheduling, independent of any model or checkpoint."""

from unittest.mock import patch

import pytest
import torch

from enerzyme.models.mp.equivariant.e3nn.channel_product import WeightedSphericalChannels
from enerzyme.models.mp.ops import _receiver_moments as moments
from enerzyme.models.mp.ops._receiver_moments import receiver_moments
from enerzyme.models.mp.ops.moments import scalar_tp_sum
from enerzyme.models.mp.ops.scatter import scatter_sum


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


@pytest.mark.parametrize("kind", ["individual", "shared", "modulated"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_receiver_moments_pullbacks(kind, device, dtype):
    # Noncontiguous inputs, unordered repeated slots and an empty receiver.
    i = torch.tensor([2, 1, 0, 1, 2, 0, 0, 1], device=device)[::2]
    n, c = 3, 5
    modulated = kind == "modulated"
    individual = kind != "shared"
    irreps = "0e + 1o + 2e + 3o + 4e" if modulated else "4e + 0e + 1o + 1e"
    layer = WeightedSphericalChannels(irreps, c, individual)
    widths = tuple(s.stop - s.start for s in layer.component_slices)

    def tensor(size):
        return torch.randn(len(i), size * 2, dtype=dtype, device=device)[:, ::2].requires_grad_()

    y, w = tensor(sum(widths)), tensor(layer.weight_numel)
    x = tensor(c) if modulated else None
    if modulated:
        ref = scalar_tp_sum(x, y, w, i, n, tuple(range(len(widths))), True)
    else:
        ref = scatter_sum(layer(y, w), i, n)
    args = (y, w, x) if modulated else (y, w)
    probe = torch.randn_like(ref)
    direction = tuple(torch.randn_like(t) for t in args)

    def check(out):
        grads = torch.autograd.grad((out * probe).square().mean(), args, create_graph=True)
        return out, grads, torch.autograd.grad(grads, args, direction)

    out = receiver_moments(y, w, i, n, widths, c, individual=individual, features=x, budget=None)
    tol = 2e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(check(out), check(ref), atol=tol, rtol=tol)
    assert out[1].count_nonzero() == 0


def test_cache_shares_basis_only_and_tracks_versions_and_grad_mode():
    i = torch.tensor([0, 0, 1, 1, 1])
    y, w = (torch.randn(5, size, requires_grad=True) for size in (4, 6))
    cache = {}
    layer = WeightedSphericalChannels("0e + 1o", 3)

    def call(weights):
        return receiver_moments(y, weights, i, 2, (1, 3), 3, budget=None, cache=cache)

    with torch.no_grad():
        torch.testing.assert_close(call(w), layer(y, w, i, 2))
    with patch.object(moments, "_pack", wraps=moments._pack) as pack:
        actual = call(w) + call(2 * w)
        assert pack.call_count == 3  # basis once, two live gates
    ref = layer(y, w, i, 2) + layer(y, 2 * w, i, 2)
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), (y, w)), torch.autograd.grad(ref.sum(), (y, w)))
    with torch.no_grad():
        y.add_(2)
        torch.testing.assert_close(call(w), layer(y, w, i, 2))
        i[1] = 1
        torch.testing.assert_close(call(w), layer(y, w, i, 2))
    with torch.inference_mode():
        y, i = y.clone(), i.clone()
        call(w)
        y.neg_()
        torch.testing.assert_close(call(w), layer(y, w, i, 2))
    assert call(w) is None  # an inference basis and a trainable weight


def test_budget_before_packing_includes_padding_gates_and_multiple_calls():
    i = torch.tensor([1, 1, 1, 0])
    y, w, x = (torch.randn(4, size, requires_grad=True) for size in (4, 6, 3))

    def call(budget, cache=None):
        return receiver_moments(y, w, i, 3, (1, 3), 3, features=x,
                                budget=budget, cache=cache, rule="recipe_contractions")

    with patch("enerzyme.models.mp.fusion_cost.backend_workspace") as record:
        assert call(None) is not None
        rule, size = record.call_args.args
        assert rule == "recipe_contractions"
        assert size >= y.element_size() * (9 * (4 + 6) + 4 * 6 + 3 * 6 * 4)
        cache = {}
        assert call(size, cache) is not None
        with patch.object(moments, "_pack", side_effect=AssertionError):
            assert call(size, cache) is None
            assert call(size - 1) is None
            assert call(1) is None


def test_unsupported_receiver_moments_decline_without_changing_eager_semantics():
    y, w = torch.randn(3, 4), torch.randn(3, 6)
    i = torch.tensor([0, 1, 1])

    def call(basis=y, gates=w, receiver=i, n=2, **kwargs):
        return receiver_moments(basis, gates, receiver, n, (1, 3), 3, budget=None, **kwargs)

    assert call() is not None
    assert call(gates=None) is None
    assert call(gates=w.double()) is None
    assert call(y.half(), w.half()) is None
    assert call(gates=w[:, :-1]) is None
    assert call(features=w[:, :2]) is None
    assert call(y[:0], w[:0], i[:0]) is None
    assert call(receiver=i.int()) is None
    assert call(receiver=i.to("meta")) is None
    assert call(receiver=torch.tensor([-1, 1, 1])) is None
    assert call(receiver=torch.tensor([0, 1, 2])) is None
    assert call(n=2**35) is None
    assert call(receiver=torch.zeros_like(i), n=4) is None
    assert call(y.to_sparse()) is None
    assert call(gates=torch.full_like(w, float("inf"))) is None
    assert call(gates=torch.full_like(w, torch.finfo(w.dtype).max)) is None
    assert call(basis=torch.full_like(y, float("nan"))) is None
    assert call(features=torch.full((3, 3), float("inf"))) is None
    with torch.autocast("cpu"):
        assert call() is None
    with patch("enerzyme.models.mp.ops._receiver_moments.full_precision_matmul", return_value=False):
        assert call() is None
        assert call(y.double(), w.double()) is not None

    def fallback(basis):
        return basis + 1 if call(basis) is None else basis - 1

    torch.testing.assert_close(torch.compile(fallback, backend="eager", fullgraph=True)(y), y + 1)
    torch.testing.assert_close(torch.vmap(fallback)(y[None]), y[None] + 1)


@CUDA
def test_receiver_moments_decline_capture_and_mixed_devices():
    y, w = torch.randn(3, 4, device="cuda"), torch.randn(3, 6, device="cuda")
    i = torch.tensor([0, 0, 1], device="cuda")
    assert receiver_moments(y, w.cpu(), i, 2, (1, 3), 3, budget=None) is None
    with patch("torch.cuda.is_current_stream_capturing", return_value=True):
        assert receiver_moments(y, w, i, 2, (1, 3), 3, budget=None) is None
