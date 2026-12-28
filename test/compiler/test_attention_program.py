"""Receiver attention programs and their sparse contractions."""

import pytest
import torch
from torch import nn

from enerzyme.models.e2former.roles import padded_neighbors
from enerzyme.models.mp.ops import attention
from enerzyme.models.mp.ops.attention import (
    attention_weights, head_dot, head_mul, sparse_head_dot, sparse_weighted_sum, weighted_sum,
)
from enerzyme.models.mp.ops.softmax import GraphSoftmax, segment_envelope_gated_softmax


def test_attention_rejects_accidental_broadcasts_and_invalid_tables():
    x = torch.ones(4, 8)
    weights = torch.ones(4, 2)
    i = torch.arange(4)
    with pytest.raises(ValueError, match="equal shape"):
        head_dot(x[:1], x, 2)
    with pytest.raises(ValueError, match="divisible"):
        head_mul(torch.ones(4, 3), x)
    with pytest.raises(ValueError, match="integer index"):
        weighted_sum(weights, x, i[:1], 4)
    with pytest.raises(ValueError, match="integer index"):
        sparse_head_dot(x, x, i[:1], i, 2)
    with pytest.raises(ValueError, match="head weights"):
        sparse_weighted_sum(weights[:1], x, i, i, 4)
    with pytest.raises(ValueError, match="cutoff"):
        attention_weights(weights, i, 4, cutoff=torch.ones(1, 2))
    invalid = padded_neighbors(i, i + 1, 4)
    with pytest.raises(RuntimeError, match="outside source bank"):
        sparse_head_dot(x, x, i, i + 1, 2, table=invalid)


@pytest.mark.parametrize("components", [(), (3,), (2, 3)])
def test_heads_on_irregular_bipartite_graph(components):
    torch.manual_seed(23)
    i = torch.tensor([1, 3, 0, 1, 1, 0])
    j = torch.tensor([2, 5, 3, 2, 0, 2])
    q = torch.randn(4, 15, dtype=torch.float64)
    k = torch.randn(6, 15, dtype=torch.float64)
    gate = torch.randn(6, 3, dtype=torch.float64)
    v = torch.randn(6, *components, 21, dtype=torch.float64)
    dot = torch.einsum("ehc,ehc->eh", q[i].reshape(6, 3, 5), k[j].reshape(6, 3, 5))
    torch.testing.assert_close(head_dot(q[i], k[j], 3), dot)
    weights = gate * dot * 0.25
    messages = torch.cat([v[j, ..., h*7:(h+1)*7] * weights[:, h].view(6, *([1] * (1 + len(components))))
                          for h in range(3)], dim=-1)
    expected = v.new_zeros(4, *v.shape[1:]).index_add_(0, i, messages)
    torch.testing.assert_close(head_mul(weights, v[j]), messages)
    torch.testing.assert_close(weighted_sum(weights, v[j], i, 4), expected)
    for table in (None, padded_neighbors(i, j, 4)):
        got = sparse_head_dot(q, k, i, j, 3, gate=gate, scale=.25, table=table)
        torch.testing.assert_close(got, weights)
        torch.testing.assert_close(sparse_weighted_sum(got, v, i, j, 4, table=table), expected)
    empty = sparse_weighted_sum(weights[:0], v, i[:0], j[:0], 4)
    assert empty.shape == expected.shape and torch.count_nonzero(empty) == 0


def test_graph_softmax_cutoff_and_dropout_order():
    torch.manual_seed(901)
    i = torch.tensor([1, 0, 1, 2, 2, 2])
    logits = torch.randn(6, 3, requires_grad=True)
    window = torch.tensor([.8, .4, .1, 0., .5, 0.], requires_grad=True)
    graph = GraphSoftmax(eps=.07, exp_dropout=.25, softcap=1.5)
    drop = nn.Dropout(.3)
    torch.manual_seed(12)
    alpha = graph(logits, i, num_nodes=4, exp_rescale=window[:, None]) * window[:, None]
    reference = drop(alpha[:, None, :, None]).flatten(1)
    for options in (dict(graph_softmax=graph),
                    dict(eps=.07, exp_dropout=graph.dropout, softcap=1.5)):
        torch.manual_seed(12)
        actual = attention_weights(logits, i, 4, normalization="graph_softmax", cutoff=window,
                                   weight_dropout=drop, **options)
        torch.testing.assert_close(actual, reference)
        inputs = (logits, window)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs),
                                   torch.autograd.grad(reference.sum(), inputs, retain_graph=True))


def test_null_mass_and_flash_cutoff():
    i = torch.tensor([0, 1, 0, 1, 2])
    logits = torch.tensor([[.2, .5], [1., -.4], [.3, .9], [-.2, .6], [1e3, -1e3]], dtype=torch.float64)
    cutoff = logits.new_tensor([.5, .8, .25, .4, 0.])
    mass = logits[:4].exp() * cutoff[:4, None]
    total = logits.new_zeros(3, 2).index_add_(0, i[:4], mass) + 1e-3
    weights = attention_weights(logits, i, 3, cutoff=cutoff, null_mass=1e-3)
    torch.testing.assert_close(weights[:4], mass / total[i[:4]])
    assert torch.count_nonzero(weights[4]) == 0
    eta = torch.randn_like(logits)
    actual = attention_weights(logits, i, 3, normalization="softplus", eta=eta, cutoff=cutoff)
    torch.testing.assert_close(actual, nn.functional.softplus(logits) * eta * cutoff[:, None])


def test_dpa4_focus_and_null_bias():
    i = torch.tensor([1, 0, 1, 0, 2])
    logits = torch.randn(5, 2, 3, dtype=torch.float64, requires_grad=True)
    cutoff = logits.new_tensor([.2, .6, .1, 0., .9], requires_grad=True)
    bias = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    extra = dict(src_weight=logits.new_tensor([1., .5, 0., 2., .4], requires_grad=True),
                 edge_mask=torch.tensor([1, 1, 1, 1, 0]), ordered_sum=True)
    weights = attention_weights(logits, i, 4, normalization="dpa4", cutoff=cutoff, null_mass=bias, **extra)
    expected = segment_envelope_gated_softmax(logits, cutoff, i, 4, bias, **extra)
    torch.testing.assert_close(weights, expected)
    inputs = (logits, cutoff, bias, extra["src_weight"])
    torch.testing.assert_close(torch.autograd.grad(weights.sum(), inputs),
                               torch.autograd.grad(expected.sum(), inputs))


@pytest.mark.parametrize("edges", [0, 7])
def test_compiled_scalar_head_broadcast(edges):
    # Include noncontiguous inputs, as produced by a split or a transpose.
    weights = torch.randn(3, edges, dtype=torch.double).T.requires_grad_()
    values = torch.randn(edges, 30, dtype=torch.double)[:, ::2].requires_grad_()
    compiled = torch.compile(head_mul, fullgraph=True, backend="eager")

    def derivatives(run):
        result = run(weights, values)
        dw = torch.autograd.grad(result.square().sum(), weights, create_graph=True)[0]
        mixed = torch.autograd.grad(dw.sum(), values)[0]
        return result, dw, mixed

    torch.testing.assert_close(derivatives(compiled), derivatives(head_mul))


def test_cpu_compiled_attention_and_mixed_derivatives():
    torch.manual_seed(117)
    i = torch.tensor([0, 1, 2, 2, 0])
    j = torch.tensor([2, 1, 1, 2, 3])
    args = [torch.randn(*shape, dtype=torch.float64, requires_grad=True)
            for shape in ((3, 4), (4, 4), (4, 3, 6))]
    args.append((.2 + torch.rand(5, 1, dtype=torch.float64)).requires_grad_())

    def run(q, k, v, cutoff):
        scores = sparse_head_dot(q, k, i, j, 2)
        weights = attention_weights(scores, i, 3, cutoff=cutoff, null_mass=.001)
        return sparse_weighted_sum(weights, v, i, j, 3)

    torch.testing.assert_close(torch.compile(run, fullgraph=True, backend="eager")(*args), run(*args))
    assert torch.autograd.gradgradcheck(run, args, fast_mode=True)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_coo_batched_vjps(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops import _attention_cuda as cuda

    # Exercise the actual pullback on CPU with only the raw forward replaced.
    if device == "cpu":
        def forward(ctx, x, y, i, j, size, dot):
            ctx.save_for_backward(x, y, i, j)
            ctx.dot = dot
            return attention._coo(x, y, i, j, size, dot=dot, optimize=False)

        def apply(x, y, i, j, size, *, dot, optimize=True):
            return cuda._SparseContraction.apply(x, y, i, j, size, dot)

        monkeypatch.setattr(cuda._SparseContraction, "forward", staticmethod(forward))
        monkeypatch.setattr(cuda, "_coo", apply)
    monkeypatch.setattr(attention, "MIN_COO_BYTES", 0)
    edges, heads, channels = (11, 3, 6) if device == "cpu" else (1025, 3, 66)
    torch.manual_seed(17)
    i = torch.randint(17, (edges,), device=device)
    j = torch.randint(21, (edges,), device=device)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.double, device=device, requires_grad=True)

    def check(outputs, inputs):
        dirs = tuple(rand(2, *t.shape) for t in outputs)
        both = torch.autograd.grad(outputs, inputs, dirs, is_grads_batched=True, retain_graph=True)
        single = [torch.autograd.grad(outputs, inputs, v, retain_graph=True) for v in zip(*dirs)]
        torch.testing.assert_close(both, tuple(torch.stack(row) for row in zip(*single)), atol=1e-10, rtol=1e-10)

    for dot in (True, False):
        if dot:
            x, y, size = rand(18, channels), rand(22, channels), heads
        else:
            x, y, size = rand(edges, heads), rand(22, 3, channels), 18
        if device == "cpu":
            z = apply(x, y, i, j, size, dot=dot)
        else:
            z = (sparse_head_dot if dot else sparse_weighted_sum)(x, y, i, j, size)
        assert type(z.grad_fn).__name__ == "_SparseContractionBackward"
        check((z,), (x, y))
        g = rand(*z.shape)
        first = torch.autograd.grad(z, (x, y), g, create_graph=True)
        check(first, (x, y, g))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("edge_values", [False, True])
@pytest.mark.parametrize("heads,width", [(3, 33), (4, 36)])
def test_coo_value_and_force_gradients(dtype, edge_values, heads, width, monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setattr(attention, "MIN_COO_BYTES", 0)
    torch.manual_seed(133)
    device = "cuda"
    # A tile can straddle an edge (3 heads) or reuse each endpoint across
    # a complete group (4 heads). Both require padding and a partial last tile.
    edges, nodes, sources = 2051, 79, 101

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=dtype, requires_grad=True)

    i = torch.randint(nodes - 1, (edges,), device=device)
    j = torch.randint(sources - 1, (edges,), device=device)
    q, k = rand(nodes, width), rand(sources, width)
    v = rand(edges if edge_values else sources, 4, width)[:, 1:]
    inputs = q, k, v
    upstream = rand(nodes, width, 3).transpose(1, 2)
    probes = tuple(torch.randn_like(field) for field in inputs)

    def evaluate(optimize):
        logits = sparse_head_dot(q, k, i, j, heads, optimize=optimize)
        alpha = attention_weights(logits * .15, i, nodes, null_mass=.001)
        if edge_values:
            result = weighted_sum(alpha, v, i, nodes, optimize=optimize)
        else:
            result = sparse_weighted_sum(alpha, v, i, j, nodes, optimize=optimize)
        for field in (logits, result):
            assert (type(field.grad_fn).__name__ == "_SparseContractionBackward") == optimize
        first = torch.autograd.grad(result, inputs, upstream, create_graph=True)
        mixed = torch.autograd.grad(first, inputs, probes)
        return logits, result, first, mixed

    tolerance = 1e-5 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(evaluate(True), evaluate(False), rtol=tolerance, atol=tolerance)
