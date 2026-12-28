"""Protect the storage and indices consumed by raw CUDA kernels."""

from types import SimpleNamespace

import pytest
import torch


def test_indexed_kernel_entry_points_keep_device_assertions():
    # Triton 3.1 takes debug from the entry point even when the launch
    # specifies it. Check that binding without aborting a shared CUDA context.
    pytest.importorskip("triton")
    from enerzyme.models.layers import _zbl_cuda
    from enerzyme.models.mp.equivariant import _analytic_cuda, _product_sum_cuda, _triton_polynomial
    from enerzyme.models.mp.equivariant.so2 import _radial_cuda
    from enerzyme.models.mp.message.filtered_sender import _sender_weight, _sender_weight_grad
    from enerzyme.models.mp.ops import _attention_cuda, _gated_vector_cuda, _rotated_sum_cuda

    entries = ((0, 1, 0, 1, 0, 1, 0, 1, 1., True),)
    for kernel in (
        _zbl_cuda._screened_pair, _radial_cuda._radial,
        _gated_vector_cuda._forward(torch.float32, 16), _gated_vector_cuda._forward(torch.float64, 16),
        _rotated_sum_cuda._rotate, _rotated_sum_cuda._pullback,
        _attention_cuda._weighted, _attention_cuda._dot, _sender_weight, _sender_weight_grad,
        _product_sum_cuda._segment_sum, _product_sum_cuda._contract, _analytic_cuda._contract,
        _triton_polynomial._kernel(entries, 4, 1, False),
    ):
        assert kernel.debug is True, kernel.__name__


@pytest.mark.parametrize("order", [1, 2])
@torch.no_grad()
def test_implicit_zero_cotangents_use_tensor_pullbacks(order, monkeypatch):
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant import _product_sum_cuda as product
    from enerzyme.models.mp.equivariant.s2 import _gate_merge_cuda as gate, _product_cuda as grid
    from enerzyme.models.mp.equivariant.so2 import _radial_cuda as rotate
    from enerzyme.models.mp.fusion_cost import BackendTrial
    from enerzyme.models.mp.ops import _degree_cuda as degree, _head_score_cuda as head
    from enerzyme.models.mp.ops import _rotated_sum_cuda as inverse, _weighted_lift_cuda as lift
    from enerzyme.models.mp.ops.triton_support import requires_tensor_path

    def forbid_launch(*args):
        pytest.fail("A zero without storage reached a raw kernel")

    monkeypatch.setattr(type(lift._lift), "__getitem__", forbid_launch)

    def lazy(shape):
        return torch._efficientzerotensor(*shape, dtype=torch.get_default_dtype())

    assert requires_tensor_path(lazy((7, 9)))
    assert not requires_tensor_path(None, torch.zeros(7, 9))

    # Start at the pullback boundary so CPU builders exercise the guards
    # without staging any CUDA forward. The native VJPs must all be zero.
    def check(primal, reverse, shapes, output, *constants, **kwargs):
        fields = tuple(torch.ones(*s, requires_grad=True) for s in shapes)
        grad = torch.ones(*output, requires_grad=True)
        saved = (*fields, *constants)
        counts = {}
        trial = BackendTrial(None, counts=counts)
        ctx = SimpleNamespace(audit=trial, trial=trial, needs_input_grad=(True,) * (len(fields) + 1), **kwargs)
        if order == 1:
            ctx.saved_tensors = saved
            grads = primal.backward(ctx, lazy(output))
        else:
            ctx.saved_tensors = (grad, *saved) if primal is rotate._GatherRotate else (*saved, grad)
            grads = reverse.backward(ctx, *(lazy(s) for s in shapes))
        if primal in (lift.Lift, product._ProductSum):
            assert counts["backward_fallback"] > 0
        assert len([g for g in grads if g is not None]) == len(fields) + order - 1
        for g in grads:
            if g is not None:
                assert not torch.count_nonzero(g.clone())

    index = torch.arange(7) % 3
    check(lift.Lift, lift._Pullback, [(7, 4), (7, 32)], (7, 64))
    check(degree._DegreeDot, degree._DegreeVJP, [(9, 7, 128), (1, 1, 64)], (7, 192))
    check(head._HeadScore, head._Pullback, [(7, 4, 13), (4, 13)], (7, 4), slope=0.2)
    check(gate._GateMerge, gate._Pullback, [(7, 9, 13), (7, 1, 39)], (7, 9, 13))
    check(inverse._RotatedSum, inverse._Pullback, [(7, 4), (7, 7, 64), (7, 9, 7)], (3, 9, 64), index)
    check(rotate._GatherRotate, rotate._Pullback, [(3, 25, 8), (7, 5, 8), (7, 19, 25)], (7, 19, 8),
          torch.arange(25) % 5, index, None)
    layout = SimpleNamespace(order=None, inverse=None, paths=((0, 0, 0, 1, 1, 32, 0, 1),))
    check(product._ProductSum, product._VJP, [(3, 32), (7, 1), (7, 32)], (3, 32),
          index, torch.ones(1, 1), index, layout=layout)
    if order == 1:
        # S2 uses the same backward recursively, including for the mixed VJP.
        a = torch.ones(112, 19)
        check(grid._Product, None, [(7, 19, 8)] * 2, (7, 19, 8), a, a, a.T)

        from enerzyme.models.gemnet.quad_phase import _DihedralPhase
        from enerzyme.models.mp.ops._attention_cuda import _SparseContraction
        from enerzyme.models.spookynet.fused import FusedLocalMessage

        ends = torch.arange(6).view(3, 2)
        check(_DihedralPhase, None, [(3, 2, 3)] * 2, (3, 2, 3, 2), ends, ends + 6, order=2)
        for dot in (False, True):
            first, output = ((3, 6), (7, 2)) if dot else ((7, 2), (3, 6))
            check(_SparseContraction, None, [first, (3, 6)], output, index, index, dot=dot)

        fields = tuple(torch.randn(*s, requires_grad=True) for s in
                       [(7, 12), (7, 3), (7, 5), (3, 4), (3, 4), (3, 4)])
        ctx = SimpleNamespace(saved_tensors=(*fields, index, torch.tensor([0, 3, 5, 7])))
        grads = FusedLocalMessage.backward(ctx, lazy((3, 4)), lazy((3, 3, 4)), lazy((3, 5, 4)))
        for value in grads[:6]:
            assert value is not None and not torch.count_nonzero(value.clone())
