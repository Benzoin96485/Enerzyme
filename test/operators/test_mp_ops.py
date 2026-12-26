import pytest
import torch

from enerzyme.models.mp.ops import (
    GraphSoftmax,
    safe_norm,
    safe_normalize,
    scatter_max,
    scatter_mean,
    scatter_sum,
    segment_softmax,
    segment_sum_csr,
)
from enerzyme.models.mp.ops import scatter as scatter_mod


@pytest.fixture(params=[torch.float32, torch.float64])
def dtype(request):
    return request.param


def _edges(n_nodes=7, n_edges=40, width=5, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    index = torch.randint(0, n_nodes, (n_edges,), generator=g)
    src = torch.randn(n_edges, 3, width, generator=g, dtype=dtype)
    return src, index


@pytest.mark.parametrize("reduce, sign", [("amax", 1.), ("amin", -1.)])
@pytest.mark.parametrize("fill", [0., 2.])
def test_scatter_extrema_exclude_initial_from_tie_count(dtype, reduce, sign, fill):
    index = torch.tensor([0, 0, 2, 2])
    offsets = torch.tensor([[0., -1., 0., 0.], [-1., -2., 1., 0.]], dtype=dtype)
    src = (fill + sign * offsets).requires_grad_()
    out = scatter_mod.scatter_reduce(src, index, 3, dim=-1, reduce=reduce, fill=fill)
    torch.testing.assert_close(out, fill + sign * src.new_tensor([[0., 0., 0.], [-1., 0., 1.]]))
    grad, = torch.autograd.grad(out.sum(), src)
    torch.testing.assert_close(grad, src.new_tensor([[1., 0., .5, .5], [1., 0., 1., 0.]]))

    # An explicitly included floor is a real competitor.
    out = scatter_mod.scatter_reduce(src, index, 3, dim=-1, reduce=reduce, fill=fill, include_self=True)
    grad, = torch.autograd.grad(out.sum(), src)
    torch.testing.assert_close(grad, src.new_tensor([[.5, 0., 1/3, 1/3], [0., 0., 1., 0.]]))


def test_scatter_extrema_masked_segments_and_double_backward():
    index = torch.tensor([0, 0, 2])
    x = torch.tensor([0., -1., -torch.inf], dtype=torch.double, requires_grad=True)
    y = scatter_max(x, index, 3)
    torch.testing.assert_close(y, x.new_tensor([0., 0., -torch.inf]))
    grad, = torch.autograd.grad(y[0].square(), x, create_graph=True)
    hess, = torch.autograd.grad(grad.sum(), x)
    torch.testing.assert_close(hess, x.new_tensor([2., 0., 0.]))


@pytest.mark.parametrize("with_null", [False, True])
def test_segment_softmax_with_envelope_matches_dense_values_and_gradients(with_null):
    logits = torch.tensor([[5., -2., 1., 3.], [-4., 2., 1., 1.]], dtype=torch.float64, requires_grad=True)
    envelope = torch.tensor([0.25, 0., 0.75, 0.], dtype=logits.dtype, requires_grad=True)
    index = torch.tensor([1, 0, 1, 2])
    null = torch.tensor([0.3, -0.4], dtype=logits.dtype, requires_grad=True) if with_null else None
    weights = segment_softmax(logits, index, 4, dim=1, envelope=envelope, null_logit=null)
    active = envelope > 0
    numer = logits.exp() * torch.where(active, envelope, 0.)
    denom = torch.stack([numer[:, index == group].sum(1) for group in range(4)], dim=1)
    if null is not None:
        denom = denom + null.exp().unsqueeze(1)
    expected = numer / denom.masked_fill(denom == 0, 1.)[:, index]
    torch.testing.assert_close(weights, expected)
    direction = torch.arange(weights.numel(), dtype=weights.dtype).reshape_as(weights)
    inputs = (logits, envelope, null) if with_null else (logits, envelope)
    actual_grad = torch.autograd.grad(weights, inputs, direction)
    expected_grad = torch.autograd.grad(expected, inputs, direction)
    for actual, reference in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("detach_max", [False, True])
@pytest.mark.parametrize("with_null", [False, True])
def test_positive_mass_has_finite_curvature_at_a_small_window(dtype, device, detach_max, with_null):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    # One surviving edge and an optional null logit of zero. The selected
    # probability is w / (a + w), a = 1 or 2. The masked row remains inactive.
    tiny = 1.e-10 if dtype == torch.float32 else 1.e-22
    w = torch.tensor([tiny, 1., 0.], dtype=dtype, device=device, requires_grad=True)
    index = torch.tensor([0, 0, 0], device=device)
    logits = w.new_zeros((3, 1)).requires_grad_()
    p = segment_softmax(logits, index, 2, envelope=w, detach_max=detach_max,
                        null_logit=w.new_zeros(()) if with_null else None)
    first, = torch.autograd.grad(p[0, 0], w, create_graph=True)
    second, cross = torch.autograd.grad(first[0], (w, logits))
    a = 1 + int(with_null)
    expected = [-2 * a / (a + tiny)**3, (tiny - a) / (a + tiny)**3, 0.]
    torch.testing.assert_close(first[0], w.new_tensor(a / (a + tiny)**2), rtol=5.e-6, atol=0.)
    torch.testing.assert_close(second, w.new_tensor(expected), rtol=5.e-6, atol=0.)
    torch.testing.assert_close(cross[0, 0], w.new_tensor(a * (a - tiny) / (a + tiny)**3), rtol=5.e-6, atol=0.)
    assert p[2].item() == first[2].item() == cross[2].item() == 0.


def test_scatter_sum_backends_bitwise(dtype, monkeypatch):
    torch_scatter = pytest.importorskip("torch_scatter")
    src, index = _edges(dtype=dtype)
    fast = scatter_sum(src, index, 9)
    monkeypatch.setattr(scatter_mod, "TORCH_SCATTER_MAX_NUMEL", -1)
    native = scatter_sum(src, index, 9)
    reference = torch_scatter.scatter_sum(src, index, dim=0, dim_size=9)
    assert torch.equal(fast, native)
    assert torch.equal(fast, reference)


@pytest.mark.parametrize("dim", [0, 1, -1])
def test_scatter_sum_any_dim(dim):
    torch_scatter = pytest.importorskip("torch_scatter")
    src = torch.randn(6, 8, 4, dtype=torch.float64)
    size = src.shape[dim]
    index = torch.randint(0, 3, (size,))
    out = scatter_sum(src, index, 3, dim=dim)
    assert torch.equal(out, torch_scatter.scatter_sum(src, index, dim=dim, dim_size=3))


def test_scatter_sum_empty_and_inferred_size():
    src = torch.zeros(0, 4)
    out = scatter_sum(src, torch.zeros(0, dtype=torch.long), 5)
    assert out.shape == (5, 4) and not out.any()
    src, index = _edges(n_nodes=4)
    assert scatter_sum(src, index).shape[0] == int(index.max()) + 1


@pytest.mark.parametrize("shape, dim", [((0,), 0), ((0, 3), 0), ((3, 0, 9), -2)])
@pytest.mark.parametrize("size", [None, 4])
def test_compiled_static_empty_scatter_is_an_independent_zero(shape, dim, size):
    values = torch.empty(shape, requires_grad=True)
    index = torch.empty(0, dtype=torch.long)
    compiled = torch.compile(scatter_sum, backend="eager", fullgraph=True)
    expected = scatter_sum(values, index, size, dim=dim)
    actual = compiled(values, index, size, dim=dim)
    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad and actual.grad_fn is None


@pytest.mark.parametrize("size", [None, 4])
def test_compiled_scatter_with_masked_edges_tracks_values_and_gradients(size):
    values = torch.tensor([1., -2., 3., 4.], requires_grad=True)
    index = torch.tensor([1, 3, 1, 2])
    def reduce(mask):
        return scatter_sum(values[mask], index[mask], size)

    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True, capture_scalar_outputs=True):
        compiled = torch.compile(reduce, backend="eager", fullgraph=True)
        for selected in ([True, False, True, False], [False, True, False, True], [False] * 4):
            mask = torch.tensor(selected)
            actual = compiled(mask)
            expected = reduce(mask)
            torch.testing.assert_close(actual, expected)
            if any(selected):
                torch.testing.assert_close(
                    torch.autograd.grad(actual.square().sum(), values)[0],
                    torch.autograd.grad(expected.square().sum(), values)[0],
                )


def test_scatter_mean_max():
    torch_scatter = pytest.importorskip("torch_scatter")
    src, index = _edges()
    assert torch.allclose(scatter_mean(src, index, 9), torch_scatter.scatter_mean(src, index, dim=0, dim_size=9))
    ref_max = torch_scatter.scatter_max(src, index, dim=0, dim_size=9)[0]
    assert torch.equal(scatter_max(src, index, 9), ref_max)


def test_segment_sum_csr_matches_scatter():
    src, index = _edges()
    order = torch.argsort(index, stable=True)
    sorted_src, sorted_index = src[order], index[order]
    counts = torch.bincount(sorted_index, minlength=9)
    ptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    assert torch.allclose(segment_sum_csr(sorted_src, ptr), scatter_sum(sorted_src, sorted_index, 9))


def test_scatter_sum_compiles():
    src, index = _edges(dtype=torch.float32)

    def fn(x):
        return scatter_sum(x * 2.0, index, 9)

    compiled = torch.compile(fn, fullgraph=True, backend="eager")
    assert torch.allclose(compiled(src), fn(src))


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_self_pair_mask_has_static_output_and_counts_only_on_site_pairs(device):
    from enerzyme.models.mp.ops.self_pairs import self_pair_mask

    # Duplicate self edges, a periodic image, two different atoms at the
    # same point and an isolated atom. A later off-site edge cannot erase
    # an earlier self edge.
    i = torch.tensor([0, 0, 1, 2, 0, 3], dtype=torch.int32, device=device)
    j = torch.tensor([0, 0, 1, 3, 2, 3], dtype=torch.int32, device=device)
    vectors = torch.zeros(6, 3, device=device)
    vectors[2, 0] = 1
    expected = torch.tensor([True, False, False, True, False], device=device)
    graphs = []

    def capture(graph, inputs):
        graphs.append(graph)
        return graph.forward

    # Exercise the ordinary capture path. In newer PyTorch versions
    # fullgraph=True can implicitly enable dynamic output shapes.
    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=False):
        compiled = torch.compile(self_pair_mask, backend=capture)
        for run in (self_pair_mask, compiled):
            assert torch.equal(run(5, i, j, vectors), expected)
            assert not run(5, i, j, torch.ones_like(vectors)).any()
        assert len(graphs) == 1
        for run in (self_pair_mask, compiled):
            assert not run(5, i[:0], j[:0], vectors[:0]).any()


def test_inductor_cpu_single_destination_scalar_sum():
    compiled = torch.compile(scatter_sum, backend="inductor")
    values = torch.tensor([1., -2., 0.5, 3., 4.], dtype=torch.float64, requires_grad=True)
    for index in (torch.zeros(5, dtype=torch.long), torch.tensor([1, 0, 0, 1, 0])):
        expected = torch.stack([values[index == i].sum() for i in range(index.max().item() + 1)])
        for size in (None, len(expected)):
            result = compiled(values, index, dim_size=size)
            torch.testing.assert_close(result, expected)
            probe = torch.arange(1, len(result) + 1, dtype=values.dtype)
            torch.testing.assert_close(torch.autograd.grad(result, values, probe)[0], probe[index])


@pytest.mark.parametrize("dim", [0, 1])
def test_inductor_cpu_vector_sum_into_single_or_multiple_structures(dim):
    # Atom-contiguous storage and enough rows to vectorize reproduce the
    # singleton failure in the fused charge-times-position scatter.
    n_atoms = 16384
    coords = torch.linspace(-1., 1., 3 * n_atoms, dtype=torch.float64).reshape(3, n_atoms).movedim(1, dim)
    coords.requires_grad_(True)
    charges = torch.linspace(-1., 1., n_atoms, dtype=coords.dtype, requires_grad=True)

    def reduce(x, q, index, count):
        dipoles = (q[:, None] * x.movedim(dim, 0)).movedim(0, dim)
        return scatter_sum(dipoles, index, count, dim)

    compiled = torch.compile(reduce, fullgraph=True)
    for size in (1, 3):
        index = torch.arange(n_atoms) % size
        dipoles = charges[:, None] * coords.movedim(dim, 0)
        expected = torch.stack([dipoles[index == i].sum(0) for i in range(size)], dim=dim)
        actual = compiled(coords, charges, index, size)
        torch.testing.assert_close(actual, expected)
        assert actual.is_contiguous()
        gradients = torch.autograd.grad(actual.square().sum(), (coords, charges))
        reference = torch.autograd.grad(expected.square().sum(), (coords, charges))
        for gradient, target in zip(gradients, reference):
            torch.testing.assert_close(gradient, target)
    empty = compiled(coords.narrow(dim, 0, 0), charges[:0], torch.empty(0, dtype=torch.long), 1)
    torch.testing.assert_close(empty, torch.zeros_like(coords.narrow(dim, 0, 1)))
    assert not empty.requires_grad


def test_compiled_singleton_scatter_preserves_out_of_bounds_errors():
    values = torch.ones(4, 3)
    invalid = torch.tensor([0, 0, 1, 0])
    compiled = torch.compile(lambda x, index: scatter_sum(x, index, 1), backend="eager", fullgraph=True)
    with pytest.raises((IndexError, RuntimeError), match="out of|index"):
        compiled(values, invalid)


@pytest.mark.parametrize("shape, dim", [((33, 32, 3), 1), ((9, 16), -1)])
def test_inductor_cpu_nonleading_scatter_gradients(shape, dim):
    generator = torch.Generator().manual_seed(107)
    values = torch.randn(shape, dtype=torch.float64, generator=generator)
    direction = torch.randn(shape, dtype=values.dtype, generator=generator)
    index = torch.randint(0, 7, (shape[dim],), generator=generator)
    incidence = torch.nn.functional.one_hot(index, num_classes=7).to(values.dtype)

    def scatter(x):
        return scatter_sum(x, index, 7, dim=dim)

    def dense(x):
        edges = x.movedim(dim, 0)
        total = incidence.T @ edges.flatten(1)
        return total.unflatten(1, edges.shape[1:]).movedim(0, dim)

    def outputs(reduce, x):
        def loss(z):
            return reduce(z.sin()).square().sum()

        gradient = torch.func.grad(loss)
        curvature = torch.func.grad(lambda z: (gradient(z) * direction).sum())
        return reduce(x.sin()), gradient(x), curvature(x)

    expected = outputs(dense, values)
    compiled = torch.compile(lambda x: outputs(scatter, x), fullgraph=True)
    for result, reference in zip(compiled(values), expected):
        torch.testing.assert_close(result, reference, atol=1e-12, rtol=1e-12)


def test_segment_softmax_normalises_and_matches_pyg_style():
    logits = torch.randn(30, 4, dtype=torch.float64)
    index = torch.randint(0, 6, (30,))
    weights = segment_softmax(logits, index, 6)
    totals = scatter_sum(weights, index, 6)
    present = torch.bincount(index, minlength=6) > 0
    assert torch.allclose(totals[present], torch.ones_like(totals[present]))
    graph = GraphSoftmax(eps=1e-16)(logits, index, num_nodes=6)
    assert torch.allclose(graph, weights, atol=1e-14)


def test_segment_softmax_exp_rescale_and_grad():
    logits = torch.randn(20, dtype=torch.float64, requires_grad=True)
    index = torch.randint(0, 4, (20,))
    rescale = torch.rand(20, dtype=torch.float64)
    a = segment_softmax(logits, index, 4, eps=1e-16, exp_rescale=rescale)
    b = segment_softmax(logits, index, 4, eps=1e-16, exp_rescale=rescale, detach_max=True)
    assert torch.allclose(a, b, atol=1e-15)
    ga, = torch.autograd.grad(a.square().sum(), logits)
    gb, = torch.autograd.grad(b.square().sum(), logits)
    assert torch.allclose(ga, gb, atol=1e-13)


@pytest.mark.parametrize("mode", ["sqrt_eps2", "clamp", "clamp_zero", "norm_clamp"])
def test_safe_norm_modes(mode):
    x = torch.randn(10, 3, dtype=torch.float64)
    x[0] = 0.0
    norm = safe_norm(x, mode=mode, eps=1e-12)
    assert torch.allclose(norm[1:], x[1:].norm(dim=-1), atol=1e-6)
    unit = safe_normalize(x, mode=mode, eps=1e-12)
    assert torch.isfinite(unit).all()
    assert torch.allclose(unit[1:].norm(dim=-1), torch.ones(9, dtype=torch.float64), atol=1e-6)
    if mode == "clamp_zero":
        assert norm[0] == 0 and not unit[0].any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_quaternion_norm_matches_values_and_coordinate_derivatives(dtype):
    from enerzyme.models.mp.equivariant.rotation.wigner_quaternion import safe_norm as quaternion_norm

    x = torch.tensor([[0.0, 0.0, 0.0], [2e-8, -1e-7, 0.0], [-1.0, 2.0, 3.0]],
                     dtype=dtype, requires_grad=True)
    eps = 1e-7

    def derivatives(value):
        grad, = torch.autograd.grad(value.sum(), x, create_graph=True)
        second, = torch.autograd.grad(grad.sum(), x)
        return value, grad, second

    reference = derivatives(torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps * eps))
    for value in (quaternion_norm(x, eps), safe_norm(x, keepdim=True, eps=eps, mode="sqrt_eps2")):
        for actual, expected in zip(derivatives(value), reference):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
