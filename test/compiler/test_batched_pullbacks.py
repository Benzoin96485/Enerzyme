"""A batched VJP can follow an ordinary unbatched forward."""

import pytest
import torch

from enerzyme.models.mp.ops.rotated_sum import _gated_rotation_vjp


@pytest.mark.parametrize("probes", [(0,), (1,), (2,), (0, 1, 2)])
def test_head_and_degree_pullbacks_keep_the_same_dependencies(probes):
    torch.manual_seed(19)
    fields = tuple(
        torch.randn(*shape, dtype=torch.double, requires_grad=True)
        for shape in ((4, 7, 8), (4, 7, 8), (4, 9, 7))
    )
    x, w, a = fields
    v = torch.randn(4, 9, 8, dtype=x.dtype, requires_grad=True)
    y = a @ (x * w)
    gradients = torch.autograd.grad(y, fields, v, create_graph=True)
    torch.testing.assert_close(_gated_rotation_vjp(*fields, v), (None, *gradients))

    seeds = [torch.randn_like(t) if j in probes else None for j, t in enumerate(fields)]
    actual = _gated_rotation_vjp(*fields, v, seeds)
    expected = torch.autograd.grad(
        [gradients[j] for j in probes], (v, *fields), [seeds[j] for j in probes], allow_unused=True
    )
    torch.testing.assert_close(actual, expected)
    if len(probes) == 1:
        assert actual[1 + probes[0]] is None


def _run_batched(y, inputs):
    probes = tuple(torch.randn(2, *x.shape, device=x.device) / 4 for x in inputs)
    v = torch.randn(2, *y.shape, device=y.device, requires_grad=True)

    def compare(outputs, variables, seeds):
        # The unbatched reference operates on the identical forward and graph.
        expected = [
            torch.autograd.grad(outputs, variables, list(row), retain_graph=True) for row in zip(*seeds)
        ]
        actual = torch.autograd.grad(outputs, variables, seeds, is_grads_batched=True, retain_graph=True)
        torch.testing.assert_close(actual, tuple(map(torch.stack, zip(*expected))), atol=4e-5, rtol=4e-5)

    compare([y], inputs, [v])
    first = torch.autograd.grad(y, inputs, v[0], create_graph=True)
    compare(first, (*inputs, v), probes)


def test_streamed_product_replays_inference_and_batched_partials():
    from e3nn import o3
    from enerzyme.models.mp.message.tensor_product_tiles import streamed_tensor_product

    tp = o3.TensorProduct("0e", "0e", "0e", [(0, 0, 0, "uvu", True)],
                          shared_weights=False, internal_weights=False).double().eval()
    sender, receiver = torch.tensor([1, 0, 0]), torch.tensor([0, 1, 1])
    x, h, w, c = fields = tuple(torch.randn(n, 1, dtype=torch.double, requires_grad=True) for n in (2, 3, 3, 3))
    expected = torch.zeros_like(x).index_add(0, receiver, tp(x[sender], h, w * c))
    y = streamed_tensor_product(tp, x, h, w, sender, receiver, 1, cutoff=c)
    probes = torch.randn(2, *x.shape, dtype=x.dtype)
    reference = torch.autograd.grad(expected, fields, probes, is_grads_batched=True)
    with torch.inference_mode():
        actual = torch.autograd.grad(y, fields, probes, is_grads_batched=True)
    torch.testing.assert_close(actual, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
@pytest.mark.parametrize("operation", ["degree", "grid", "score", "merge", "inverse", "rejection", "phase"])
def test_batched_upstreams_use_tensor_derivatives(operation):
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant.s2._gate_merge_cuda import _GateMerge
    from enerzyme.models.mp.equivariant.s2._product_cuda import _Product
    from enerzyme.models.mp.ops._degree_cuda import _DegreeDot
    from enerzyme.models.mp.ops._head_score_cuda import _HeadScore
    from enerzyme.models.mp.ops._rotated_sum_cuda import _RotatedSum

    torch.manual_seed(644)

    def values(*sizes):
        return (torch.randn(*sizes, device="cuda") / 4).requires_grad_()

    if operation == "degree":
        fields = values(9, 17, 128), values(1, 1, 64)
        y = _DegreeDot.apply(*fields)
    elif operation == "rejection":
        from enerzyme.models.mp.ops.md_rejection import _RejectionInner
        fields = values(7, 3, 8), values(7, 3, 8), values(7, 3)
        y = _RejectionInner.apply(*fields)
    elif operation == "phase":
        from enerzyme.models.gemnet.quad_phase import _DihedralPhase
        left, right = values(3, 2, 3), values(3, 2, 3)
        fields = left + left.new_tensor([1, 0, 0]), right + right.new_tensor([0, 1, 0])
        idx = torch.arange(6, device="cuda").view(3, 2)
        y = _DihedralPhase.apply(*fields, idx, idx + 6, 2)
    elif operation == "grid":
        fields = values(29, 19, 32), values(29, 19, 32)
        a = values(112, 19).detach()
        y = _Product.apply(*fields, a, a, a.T)
    elif operation == "score":
        fields = values(19, 4, 13), values(4, 13)
        y = _HeadScore.apply(*fields, 0.2)
    elif operation == "merge":
        fields = values(19, 9, 13), values(19, 1, 39)
        y = _GateMerge.apply(*fields)
    else:
        fields = values(31, 4), values(31, 7, 64), values(31, 9, 7)
        y = _RotatedSum.apply(*fields, torch.arange(31, device="cuda") % 6, 8)
    _run_batched(y, fields)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_inverse_rotation_does_not_decay_parameters_on_an_absent_path():
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops._rotated_sum_cuda import _RotatedSum

    torch.manual_seed(214)
    fields = tuple(torch.nn.Parameter(torch.randn(*s, device="cuda") / 4)
                   for s in ((31, 4), (31, 7, 64), (31, 9, 7)))
    i = torch.arange(31, device="cuda") % 6
    for index, p in enumerate(fields):
        before = p.detach().clone()
        y = _RotatedSum.apply(*fields, i, 8)
        dx, = torch.autograd.grad(y.sum(), p, create_graph=True)
        gradients = torch.autograd.grad(dx.square().sum(), fields, allow_unused=True)
        assert all((grad is None) == (x is p) for x, grad in zip(fields, gradients))
        p.grad = gradients[index]
        torch.optim.AdamW([p], lr=.1, weight_decay=.1).step()
        assert torch.equal(p, before)

        # A nonlinear loss still has its genuine dependency through dy.
        one = [x if x is p else x.detach() for x in fields]
        y = _RotatedSum.apply(*one, i, 8)
        dx, = torch.autograd.grad(y.sum(), p, create_graph=True, retain_graph=True)
        assert not dx.requires_grad
        dx, = torch.autograd.grad(y.square().sum(), p, create_graph=True)
        assert torch.autograd.grad(dx.sum(), p)[0].abs().max() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_degree_bias_dependencies():
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops._degree_cuda import _DegreeDot

    z = torch.randn(9, 3, 128, device="cuda", requires_grad=True)
    b = torch.randn(1, 1, 64, device="cuda", requires_grad=True)
    y = _DegreeDot.apply(z.detach(), b)
    assert not torch.autograd.grad(y.sum(), b, create_graph=True)[0].requires_grad

    y = _DegreeDot.apply(z, b)
    dz, db = torch.autograd.grad(y.sum(), (z, b), create_graph=True)
    zb, bb = torch.autograd.grad(db.sum(), (z, b), allow_unused=True, retain_graph=True)
    expected = torch.zeros_like(z)
    expected[0, :, 64:] = 1
    torch.testing.assert_close(zb, expected)
    assert bb is None

    # Only the derivative in z sees the incoming bias direction.
    v = torch.randn_like(b, requires_grad=True)
    hz, hb = torch.autograd.grad((dz, db), (z, b), (torch.ones_like(z), v), create_graph=True)
    assert not hb.requires_grad
    torch.testing.assert_close(torch.autograd.grad(hz.sum(), v)[0], torch.full_like(v, z.shape[1]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_degree_shared_projection_and_bias():
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops._degree_cuda import _DegreeDot

    torch.manual_seed(408)
    p = (torch.randn(9, 3, 64, device="cuda", dtype=torch.double) / 8).requires_grad_()
    bias = p[:1, :1]
    y = _DegreeDot.apply(torch.cat((p, p), -1), bias)
    terms = torch.cat((p[:1] + bias, p[1:])) * p
    ref = torch.cat([t.sum(0) for t in terms.split((1, 3, 5))], -1)
    for order in range(4):
        torch.testing.assert_close(y, ref, rtol=1e-10, atol=1e-10)
        if order < 3:
            y, ref = (torch.autograd.grad(v.square().sum(), p, create_graph=order < 2)[0] for v in (y, ref))


def test_degree_and_rotation_launch_limits(monkeypatch):
    """Check CUDA grid bounds without allocating the enormous operands."""
    from contextlib import nullcontext

    pytest.importorskip("triton")
    from enerzyme.models.mp.ops import _degree_cuda as degree, _rotated_sum_cuda as rotation

    marker = object()
    monkeypatch.setattr(torch.version, "cuda", "test")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda x: x.is_meta))
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(degree._DegreeDot, "apply", lambda *_: marker)
    monkeypatch.setattr(rotation._RotatedSum, "apply", lambda *_: marker)

    for limit, expected in ((65535, marker), (65536, None)):
        width = 64 * limit
        z = torch.empty(9, 1, 2 * width, device="meta")
        b = torch.empty(1, 1, width, device="meta")
        assert degree.fused_degree_dot(z, b) is expected

    for edges, expected in ((2**31 - 1, marker), (2**31, None)):
        # The edge and row strides are independent of the CUDA launch limit.
        w = torch.empty(edges, 4, device="meta")
        x = torch.empty_strided((edges, 9, 64), (0, 2**28, 1), device="meta")
        a = torch.empty_strided((edges, 9, 9), (0, 1, 2**28), device="meta")
        i = torch.empty(edges, dtype=torch.long, device="meta")
        assert rotation.fused(w, x, a, i, 1) is expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_rotation_does_not_sum_padded_nonfinite_products():
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops._rotated_sum_cuda import _RotatedSum, fused

    k = 7
    w, x, a = fields = tuple(
        torch.ones(*shape, device="cuda", requires_grad=True) for shape in ((1, 4), (1, k, 64), (1, 9, k))
    )
    i = torch.zeros(1, device="cuda", dtype=torch.long)
    assert fused(w, x, a.to_sparse(), i, 1) is None
    y = _RotatedSum.apply(*fields, i, 1)
    g = torch.ones_like(y)
    g[0, 0, 0] = torch.inf
    first = torch.autograd.grad(y, fields, g.requires_grad_(), create_graph=True)
    expected = torch.full_like(w, 9 * k * 16)
    expected[0, 0] = torch.inf
    torch.testing.assert_close(first[0], expected)
    probes = tuple(torch.ones_like(t) for t in fields)
    probes[0][0, 0] = torch.inf
    dg, = torch.autograd.grad(first, g, probes)
    expected = torch.full_like(g, 3 * k)
    expected[..., :16] = torch.inf
    torch.testing.assert_close(dg, expected)
