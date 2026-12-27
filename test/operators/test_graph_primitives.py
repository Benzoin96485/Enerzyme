"""Fixed-graph message operators with no model or upstream package dependency."""

import pytest
import torch

from enerzyme.models.mp.basis.hybrid import HybridExpSincRBF
from enerzyme.models.mp.ops.csr import (
    FrozenCSR,
    HeadBanks,
    anchored_weights,
    edge_swiglu,
)
from enerzyme.models.mp.ops.gaussian import gaussian_overlap
from enerzyme.models.mp.ops.sites import SitePairs


@pytest.fixture(autouse=True)
def reproducible_inputs():
    with torch.random.fork_rng():
        torch.manual_seed(137)
        yield


def _compare(fn, reference, *inputs, tuple_kernel=None):
    plain = tuple(x.detach().resolve_neg().requires_grad_() for x in inputs)
    expected = reference(*plain)
    actual = fn(*inputs)
    if tuple_kernel:
        import triton.language as tl

        # Verify the fast path is still exercised on a capable frontend.
        selected = type(actual[0].grad_fn).__name__ == tuple_kernel + "Backward"
        assert selected == hasattr(tl, "tuple")
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    # Seed the reverse pass with lazy signs too. Saved tensors and
    # cotangents cross distinct raw-pointer boundaries.
    weights = tuple(torch.randn_like(x)._neg_view() for x in expected)

    grad = torch.autograd.grad(actual, inputs, weights)
    oracle = torch.autograd.grad(expected, plain, tuple(w.resolve_neg() for w in weights))
    torch.testing.assert_close(grad, oracle, atol=3e-5, rtol=2e-4)


def test_lazy_sign_is_not_a_contiguity_or_type_check():
    from enerzyme.models.mp.ops.triton_support import resolve_neg, row_input

    # A conjugated complex feature is a public way to obtain a strided
    # lazy sign. Even an already contiguous view can carry one.
    z = torch.tensor([[1+2j, 3-4j], [5-6j, 7+8j]], requires_grad=True)
    x = z.conj().imag
    index = torch.tensor([0, -1])._neg_view()
    assert x.is_neg() and index.is_neg() and index.is_contiguous()
    for dense in (False, True):
        a, b, c = resolve_neg(x, index, None, contiguous=dense)
        assert not a.is_neg() and not b.is_neg() and c is None
        torch.testing.assert_close(a, -z.imag)
        assert b.tolist() == [0, 1]
        torch.testing.assert_close(torch.autograd.grad(a.sum(), z, retain_graph=True)[0], -1j * torch.ones_like(z))
    plain = torch.randn(4, 5)[:, :3]
    assert row_input(plain).data_ptr() == plain.data_ptr()
    assert resolve_neg(plain)[0].data_ptr() == plain.data_ptr()
    assert row_input(x).stride(-1) == 1


def test_invalid_layouts():
    x = torch.tensor([1, 0])
    with pytest.raises(ValueError, match="receiver order"):
        FrozenCSR(x, x, 2)
    with pytest.raises(ValueError, match="valid node"):
        FrozenCSR(x.flip(0), x + 1, 2)
    graph = FrozenCSR(x.flip(0), x, 2)
    with pytest.raises(ValueError, match="channel scale"):
        graph.rms(torch.ones(2), torch.ones(2), 1e-6, 0.0)
    basis = HybridExpSincRBF(10)
    coeff = HybridExpSincRBF(8).requires_grad_(False).frozen_coefficients()
    with pytest.raises(ValueError, match="radial width"):
        basis.pairs(graph, torch.zeros(2, 3), torch.ones(2), coefficients=coeff)
    with pytest.raises(ValueError, match="radius per edge"):
        basis.pairs(graph, torch.zeros(2, 3), torch.ones(2, 1))
    with pytest.raises(ValueError, match="evenly"):
        HeadBanks(((11,), (6,)), 3)


def test_prebuilt_csr_checks_determinism_only_for_atomic_paths():
    from enerzyme._execution import execution

    x = torch.tensor([0, 1])
    graph = FrozenCSR(x, x, 2)
    graph.backend = object()  # inspect dispatch without executing a CUDA kernel
    values = x.float()
    assert graph.use_triton(values, atomic=True) == (not torch.are_deterministic_algorithms_enabled())
    with execution(deterministic=True):
        assert not graph.use_triton(values, atomic=True)
        assert graph.use_triton(values)
        with pytest.raises(ValueError, match="FP32"):
            graph.use_triton(values.double(), atomic=True)


def test_csr_gates_tuple_kernels_independently_of_atomics_and_device_model():
    from types import SimpleNamespace

    x = torch.tensor([0, 1])
    graph = FrozenCSR(x, x, 2)
    graph.backend = SimpleNamespace(DEVICE_TUPLES=False)
    assert graph.use_triton(x.float())
    assert not graph.use_triton(x.float(), tuples=True)
    graph.backend.DEVICE_TUPLES = True
    assert graph.use_triton(x.float(), tuples=True)


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton CUDA")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
@pytest.mark.parametrize("empty,signed", [(True, False), (False, False), (False, True)])
def test_csr_operations(device, empty, signed):
    if device == "cuda":
        pytest.importorskip("triton")
    # Receiver 1 is isolated. There are repeated pairs and a self edge.
    i = torch.tensor([0, 0, 0, 2, 3, 3], device=device)[: 0 if empty else 6]
    j = torch.tensor([3, 2, 2, 3, 0, 3], device=device)[: len(i)]
    inputs = ((-i)._neg_view(), (-j)._neg_view()) if signed else (i, j)
    g = FrozenCSR(*inputs, 4, triton=device == "cuda")
    ref = SitePairs(i, j, 4)
    n = len(i)

    def x(*shape):
        y = torch.randn(shape, device=device, requires_grad=True)
        return y._neg_view() if signed else y

    _compare(lambda z: (g.sum(z),), lambda z: (ref.sum(z),), x(n, 3, 7))
    _compare(
        lambda a, b: (g.head_dot(a, b, 3),),
        lambda a, b: ((a[i] * b[j]).view(n, 3, 5).sum(-1),),
        x(4, 15),
        x(4, 15),
    )
    _compare(
        lambda a, b, f: (g.head_dot(a, b, 3, features=f),),
        lambda a, b, f: (((a[i] * b[j]) * f).view(n, 3, 5).sum(-1),),
        x(4, 15),
        x(4, 15),
        x(n, 30)[:, ::2],
    )
    if not empty:
        _compare(
            lambda w, v: (g.weighted_sum(w, v),),
            lambda w, v: (ref.sum((w[..., None] * v[j].view(n, 3, 5)).flatten(1)),),
            x(n, 3),
            x(4, 15),
        )
    for left in [False, True]:

        def args(a, b, c, d, e, *extra):
            return a, b, c, d, extra[0] if left else None, e

        _compare(
            lambda *xs: (g.swiglu(*args(*xs)),),
            lambda *xs: (edge_swiglu(ref, *args(*xs)),),
            x(n, 15),
            x(n, 15),
            *(x(4, 15) for _ in range(3 + left)),
        )
    gamma = torch.rand(7, device=device)
    _compare(
        lambda v: (g.rms(v, gamma, 1e-4, 0.1),),
        lambda v: (
            v
            * (0.9 * (v.square().mean((1, 2), keepdim=True) + 1e-4).rsqrt() + 0.1)
            * gamma,
        ),
        x(n, 3, 7),
    )
    groups = ((9,), (6, 12), (3, 6))
    banks = HeadBanks(groups, 3, device)

    def weights(raw, a):
        parts = raw.split(sum(groups, ()), dim=-1)
        out = [
            (p.unflatten(-1, (3, p.size(1) // 3)) * a.unsqueeze(-1)).flatten(1)
            for p in parts
        ]
        return torch.cat(out, -1).split((9, 18, 9), -1)

    _compare(lambda z, a: banks.scale(z, a, triton=True), weights, x(n, 36), x(n, 3))
    fields = (x(n, 3), x(n, 3), x(n), x(n), x(3), x(4, 3))
    _compare(
        lambda *a: (anchored_weights(g, *a),),
        lambda *a: (anchored_weights(ref, *a),),
        *fields,
    )


@CUDA
def test_gaussian_and_hybrid_fields():
    pytest.importorskip("triton")
    from enerzyme.models.mp.basis._hybrid_cuda import HybridPairs

    i, j = torch.tensor([[0, 0, 0, 2], [3, 2, 2, 1]], device="cuda")
    g = FrozenCSR(i, j, 4, triton=True)
    ref = SitePairs(i, j, 4)
    basis = HybridExpSincRBF(10).cuda().requires_grad_(False)
    coeff = basis.frozen_coefficients()
    r0 = torch.tensor([0.25, 0.06, 0.06, 0.06], device="cuda")
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.0, 2.0, 0.3], [0.0, 0.0, 0.0]],
        device="cuda",
        requires_grad=True,
    )

    def pairs(mu):
        d = ref.displacement(mu)
        r2 = d.square().sum(-1)
        soft = (r2 + r0.square()).sqrt()
        unit = d / soft[:, None]
        return d, r2, soft, soft - r0, unit, unit.square().sum(-1), *basis(r2)

    _compare(lambda x: HybridPairs.apply(x, g, r0, coeff), pairs, pos)
    a = torch.randn(4, 3, 3, device="cuda")
    shape = (a @ a.transpose(1, 2) + torch.eye(3, device="cuda")).requires_grad_()

    _compare(
        lambda *x: gaussian_overlap(g, *x),
        lambda *x: gaussian_overlap(ref, *x),
        shape,
        torch.randn(4, 3, device="cuda", requires_grad=True),
        torch.randn(4, 3, device="cuda", requires_grad=True),
        tuple_kernel="GaussianPairs",
    )


@CUDA
@pytest.mark.parametrize("ev,eq,db", [(7, 5, 3), (24, 16, 16)])
def test_cartesian_sums(ev, eq, db):
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant.cartesian import symmetric_traceless
    from enerzyme.models.mp.ops.cartesian_messages import projected_sum

    i, j = torch.tensor([[0, 0, 0, 2, 2, 2], [3, 2, 2, 1, 0, 1]], device="cuda")
    graph = FrozenCSR(i, j, 4, triton=True)
    ref = SitePairs(i, j, 4)

    def x(*shape):
        return torch.randn(*shape, device="cuda", requires_grad=True)

    n = len(i)
    u = x(n, 3)
    b = x(n, 3, db)
    v = x(4, 3, ev + 2)[:, :, :ev]

    def vector(u, p, v, q, b, g):
        q = torch.cat((q, q[:, :, : ev - eq]), -1)
        basis = (u[:, :, None], p[:, :, None], v[j], q, b)
        return (
            ref.sum(
                torch.cat(
                    [
                        basis[k] * w[:, None]
                        for k, w in enumerate(g.split([ev] * 4 + [db], -1))
                    ],
                    -1,
                )
            ),
        )

    def quad(u, q, v, b, g):
        def outer(left):
            return symmetric_traceless(left.unsqueeze(2) * u[:, None, :, None])

        basis = (outer(u[:, :, None]), q[j], outer(v[j]), outer(b))
        return (
            ref.sum(
                torch.cat(
                    [
                        part * w[:, None, None]
                        for part, w in zip(basis, g.split([eq] * 3 + [db], -1))
                    ],
                    -1,
                )
            ),
        )

    def separate(u, p, v, q, qu, b, fv, fq):
        return vector(u, p, v, qu, b, fv) + quad(u, q, v[:, :, :eq], b, fq)

    _compare(
        lambda *a: projected_sum(graph, *a),
        separate,
        u,
        x(n, 3),
        v,
        x(4, 3, 3, eq),
        x(n, 3, eq),
        b,
        x(n, 4 * ev + db),
        x(n, 3 * eq + db),
        tuple_kernel="VectorSum",
    )


@CUDA
@pytest.mark.parametrize(
    "t,s,ev,eq,db,triple",
    [(3, 2, 7, 5, 3, True), (5, 7, 6, 4, 1, False), (16, 8, 24, 16, 16, True)],
)
def test_pair_moments(t, s, ev, eq, db, triple):
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops.cartesian_messages import pair_moments, projected_moments
    from enerzyme.models.mp.equivariant.cartesian import symmetric_traceless

    i, j = torch.tensor([[0, 0, 0, 2, 2, 2], [3, 2, 2, 1, 0, 1]], device="cuda")
    graph = FrozenCSR(i, j, 4, triton=True)
    ref = SitePairs(i, j, 4)

    def x(*shape):
        return torch.randn(*shape, device="cuda", requires_grad=True)

    def native(v, q, bn, b, u):
        t2 = symmetric_traceless(u[:, :, None, None] * u[:, None, :, None])
        angular, moments, _, _, qi, qj, _, _ = pair_moments(
            ref, v, q, u, t2, b, bn, t, s, triple
        )
        return angular, moments, qi, qj

    # This input is a softened direction. The transverse quadrupole
    # difference scales as |u|^4, so use its physical domain [0, 1] and
    # include both an exact contact and an unsoftened unit direction.
    ray = torch.nn.functional.normalize(torch.randn(len(i), 3, device="cuda"), dim=-1)
    ray = ray * torch.linspace(0, 1, len(i), device="cuda")[:, None]
    _compare(
        lambda *xs: projected_moments(graph, *xs, t, s, triple),
        native,
        x(4, 3, 4 * t + 2 * db + s + ev),
        x(4, 3, 3, 2 * eq + s),
        x(len(i), 3, db),
        x(len(i), 3, db),
        ray.requires_grad_(),
        tuple_kernel="PairMoments",
    )


@CUDA
@pytest.mark.parametrize("width,qwidth", [(3, 5), (16, 16), (19, 21)])
def test_vector_memory(width, qwidth):
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops.cartesian_messages import projected_update

    i, j = torch.tensor([[0, 0, 0, 2, 2, 2], [3, 2, 2, 1, 0, 1]], device="cuda")
    g = FrozenCSR(i, j, 4, triton=True)
    n = len(i)
    w = torch.randn((width, 4 * width), device="cuda") * 0.1
    projection = torch.nn.Linear(4 * width, width, bias=False, device="meta")
    projection.weight = torch.nn.Parameter(w, requires_grad=False)

    def x(*shape):
        return torch.randn(*shape, device="cuda", requires_grad=True)

    def native(b, gates, env, u, vi, vj, qi, qj):
        bases = (u[:, :, None], vi[i], vj[j], (qi + qj)[:, :, :width])
        z = torch.cat(
            [
                base * r[:, None]
                for base, r in zip(bases, (gates * env[:, None]).chunk(4, -1))
            ],
            -1,
        )
        return (b + z @ w.T,)

    _compare(
        lambda *xs: (projected_update(g, *xs, projection),),
        native,
        x(n, 3, width),
        x(n, 4 * width + 3)[:, : 4 * width],
        x(n),
        x(n, 3),
        x(4, 3, width),
        x(4, 3, width),
        x(n, 3, qwidth),
        x(n, 3, qwidth),
        tuple_kernel="VectorMemory",
    )


def test_hybrid_basis_in_named_schnet():
    from enerzyme.models.presets import default_params
    from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules

    params, layers = default_params("schnet")
    params.update(dim_embedding=16, num_rbf=10)
    layers[1] = {"name": "HybridExpSincRBF", "params": {"r0": 0.12}}
    layers[3]["params"].update(hidden_channels=16, num_interactions=2)
    native = build("schnet", layers, params).double()
    bound = build("schnet", layers, dict(params, block_backend="recipe")).double()
    bound.load_state_dict(native.state_dict())
    data = make_batch(random_molecules(42, [4, 3], density=0.14))

    def step(model):
        out = forward(model, data, torch.double, train=True)
        basis = next(x for x in model.modules() if isinstance(x, HybridExpSincRBF))
        grads = torch.autograd.grad(out["Fa"].square().sum(), tuple(basis.parameters()))
        assert all(torch.isfinite(g).all() and g.abs().max() > 0 for g in grads)
        return out["E"], out["Fa"], grads

    torch.testing.assert_close(step(bound), step(native))


@CUDA
def test_gaussian_shells():
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops._gaussian_cuda import GaussianShells
    from enerzyme.models.mp.ops.gaussian import gaussian_shells

    width = torch.linspace(0.1, 2, 7, device="cuda")
    fields = (
        torch.randn(21, 35, device="cuda", requires_grad=True),
        *((torch.rand(21, device="cuda") + 0.2).requires_grad_() for _ in range(5)),
    )
    _compare(
        lambda *x: (GaussianShells.apply(*x, width),),
        lambda *x: (gaussian_shells(*x, width),),
        *fields,
    )
