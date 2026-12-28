"""Logical signs must survive raw-pointer radial and electrostatic kernels."""
from contextlib import nullcontext

import pytest
import torch


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_logical_species_and_pair_indices(dtype):
    from ase.units import Bohr
    from enerzyme.models.layers.covalent import pair_covalent_radius
    from enerzyme.models.layers.screened_zbl import StandardZBLRepulsionEnergyLayer
    from enerzyme.models.layers.zbl import ZBLRepulsionEnergyLayer

    orb = StandardZBLRepulsionEnergyLayer(max_Za=8)
    metal = StandardZBLRepulsionEnergyLayer(max_Za=8, flavor="lammps_metal", cutoff_sr=4.)
    spooky = ZBLRepulsionEnergyLayer()
    d = torch.tensor([.7, .7, .8, .8], requires_grad=True)
    graph = [torch.tensor(x, dtype=dtype) for x in ([1, 6, 8], [0, 1, 1, 2], [1, 0, 2, 1])]

    def values(z, i, j):
        radius = pair_covalent_radius(orb.covalent_radii, z, i, j, Bohr)
        energy = (orb.get_E_zbl_a(z, d, i, j), metal.get_E_zbl_a(z, d, i, j),
                  spooky.get_E_zbl_a(z, d, i, j, torch.ones_like(d)))
        return radius, energy, torch.autograd.grad(sum(y.sum() for y in energy), d)

    torch.testing.assert_close(values(*(torch._neg_view(-x) for x in graph)), values(*graph))


def test_zbl_native_higher_pullback_resolves_reloaded_indices():
    pytest.importorskip("triton")
    from enerzyme.models.layers._zbl_cuda import _higher_derivatives

    z = torch.tensor([1., 6., 8.])
    d = torch.tensor([.6, .6, .75, .75], requires_grad=True)
    i, j = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])

    def higher(i, j):
        inputs = (z, z.pow(.3), d, z / 10, i, j, None, torch.ones(4), torch.ones(4), z)
        probes = (None, torch.ones_like(d), None, None, None, None)
        result = _higher_derivatives(inputs, (1., 1., 6), probes)
        return result[3], result[-1], torch.autograd.grad(result[3].sum(), d)

    torch.testing.assert_close(higher(torch._neg_view(-i), torch._neg_view(-j)), higher(i, j))


def test_dense_launches_resolve_views_and_reloaded_gradients(monkeypatch):
    pytest.importorskip("triton")
    from enerzyme.models.layers import _drude_cuda, _zbl_cuda, gto_md_triton
    from enerzyme.models.mp.basis import _gaussian_cuda, _hybrid_cuda
    from enerzyme.models.mp.ops.csr import FrozenCSR

    calls = []

    def watch(module, name, expected):
        class Kernel:
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    calls.append(name)
                    for t in args:
                        if torch.is_tensor(t):
                            assert t.is_contiguous() and not t.is_neg()
                    for k, x in enumerate(expected):
                        if x is not None:
                            torch.testing.assert_close(args[k], x)

                return launch

        monkeypatch.setattr(module, name, Kernel())

    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())

    def view(*shape, dtype=torch.float32):
        return torch._neg_view(torch.ones(shape, dtype=dtype))

    i = torch._neg_view(torch.tensor([0, -1]))
    j = torch._neg_view(torch.tensor([-1, 0]))
    scalar = torch.tensor([2j]).conj().imag
    assert i.is_neg() and scalar.is_neg() and scalar.is_contiguous()
    node, edge, coeff = view(2), view(2, 1), view(4)
    zbl = (node, node, node, node, i, j, scalar, coeff, coeff, node)
    probes = (node, node, node, scalar, coeff, coeff)
    watch(_zbl_cuda, "_screened_pair", (*zbl, *([None] * 5), *probes))
    _zbl_cuda._evaluate(zbl, (1., 0., None), 2, probes)

    xyz, sites, q, width = (view(*shape, dtype=torch.float64) for shape in ((2, 3), (2, 3, 3), (2, 3), (2,)))
    watch(_drude_cuda, "_pairs", (xyz, sites, q, width, width, sites, q, width))
    _drude_cuda._evaluate(xyz, sites, q, width, 6., 2, width, sites, q, width)
    gto = (xyz, q[:, :1], i, width, sites[:, :2, :1])
    watch(gto_md_triton, "_project", gto)
    gto_md_triton.fused_projection(*gto[:4], 1, gto[-1])

    gaussian = (edge, view(4).requires_grad_(), scalar, edge, view(2, 4), edge, edge, coeff, scalar)
    watch(_gaussian_cuda, "_gaussian", gaussian)
    with torch.no_grad():
        result = _gaussian_cuda._launch(2, *gaussian)
    assert result[2] is not None  # A materialized view must not hide the learned-shape branch.

    graph = FrozenCSR(i, j, 2)
    mu = view(2, 3).requires_grad_()
    watch(_hybrid_cuda, "_edge_kinematics_rbf_fwd_kernel", (mu, graph.i, graph.j, node, coeff, coeff, coeff))
    monkeypatch.setattr(_hybrid_cuda, "reduce_rows", lambda x, *args: x)

    def reload(t):
        view = t.T.contiguous().T if t.ndim == 2 else t
        return torch._neg_view(-view)

    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, reload):
        out = _hybrid_cuda.HybridPairs.apply(mu, graph, node, (1., coeff, coeff, coeff, 1., .25))
    grads = tuple(view(*x.shape) for x in out)
    watch(_hybrid_cuda, "_edge_kinematics_rbf_bwd_kernel", grads)
    torch.autograd.grad(out, mu, grads)
    assert len(calls) == 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("third", [False, True])
def test_signed_gaussian_learned_shapes_and_mixed_derivatives(third):
    pytest.importorskip("triton")
    from enerzyme.models.mp.basis._gaussian_cuda import fused_gaussian

    generator = torch.Generator(device="cuda").manual_seed(13)

    def view(*shape):
        data = torch.rand(shape, device="cuda", dtype=torch.double, generator=generator)
        return torch._neg_view(data).requires_grad_()

    x, center, coeff, window = inputs = view(7, 1), view(5), view(1), view(7, 1)
    g = view(7, 5)
    probes = tuple(view(*t.shape) for t in inputs)

    def evaluate(out):
        first = torch.autograd.grad(out, inputs, g, create_graph=True)
        second = torch.autograd.grad(first, (*inputs, g), probes, create_graph=third)
        higher = torch.autograd.grad(sum(t.square().sum() for t in second), inputs) if third else ()
        return out, first, second, higher

    result = fused_gaussian(*inputs, learned_shapes=True)
    ref = window * torch.exp(coeff * (x - center).square())
    torch.testing.assert_close(evaluate(result), evaluate(ref), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("kind", ["zbl", "drude", "soft"])
def test_physical_pullbacks_with_storage_free_seeds(monkeypatch, kind):
    pytest.importorskip("triton")
    from enerzyme.models.layers import _drude_cuda as drude, _zbl_cuda as zbl
    from enerzyme.models.layers.drude import DrudeEnergyLayer

    # Exercise real autograd edges on CPU. Only ordinary forward and the
    # first unbatched VJP can launch. Values from these stubs are never used.
    launches = []

    def lazy(t):
        return torch._efficientzerotensor(*t.shape, dtype=t.dtype)

    if kind == "zbl":
        from enerzyme.models.layers._zbl import _native

        def launch(inputs, settings, order, probes=None):
            launches.append(order)
            return torch.zeros_like(z), (None, torch.zeros_like(d), torch.zeros_like(d), None, None, None)

        monkeypatch.setattr(zbl, "_evaluate", launch)
        z = torch.tensor([1., 6., 8.])
        d = torch.tensor([.5, .5, .7, .7], requires_grad=True)
        i, j = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
        p, c = z.pow(.3), torch.ones(4)
        assert zbl.fused(z, p, d, lazy(d), i, j, 1., c, c, 1., None) is None
        expected = _native(z, p, d, d * .7, i, j, 1., c, c, 1., False)
        actual = zbl._ZBL.apply((1., 1., None), z, p, d, d * .7, i, j, None, c, c)
        x = d
    else:
        def launch(p, x, q, w, split, order, *args):
            launches.append(order)
            return q.new_zeros(len(q)), torch.zeros_like(x), torch.zeros_like(q), None

        monkeypatch.setattr(drude, "_evaluate", launch)
        layer = DrudeEnergyLayer()
        p = torch.eye(3, dtype=torch.double)
        q = p.clone().requires_grad_()
        x = p.new_zeros(3, 3, 3, requires_grad=True)
        i, j = torch.triu_indices(3, 3, 1)
        assert drude.evaluate(layer, "pairs", p, x[:, 1:], lazy(q)) is None
        # A single isolated atom has no pair graph to replay.
        assert drude.evaluate(layer, "pairs", p[:1], x[:1, 1:], q[:1]) is None
        expected = layer._pair_energy(i, j, p[i] - p[j], x, q, None, False)
        if kind == "soft":
            # The linearized spring only needs the fixed soft Hessian.
            actual = drude._linearized(p, x, q, layer)
            first, = torch.autograd.grad(expected.sum(), x, create_graph=True)
            g = torch.stack([torch.ones_like(actual), x.detach()[:, 1:]])

            def hvp(y):
                return torch.autograd.grad(y, (x, q), g, is_grads_batched=True)

            reference = hvp(first[:, 1:])
            assert reference[0].count_nonzero()
            torch.testing.assert_close(hvp(actual), reference)
            assert launches == [2]
            return
        actual = drude._PairEnergy.apply(p, x, q, None, layer)

    def probe(y):
        def grad(t, var, seed, **kwargs):
            return torch.autograd.grad(t, var, seed, retain_graph=True, **kwargs)[0]

        zero = lazy(y).requires_grad_()
        first = grad(y, x, zero, create_graph=True)
        probe = torch.randn(x.shape, dtype=x.dtype, generator=torch.Generator().manual_seed(17))
        mixed = grad(first, zero, probe)
        batch = grad(y, x, torch.eye(len(y), dtype=y.dtype), is_grads_batched=True)
        g = torch.ones_like(y, requires_grad=True)
        dx = grad(y, x, g, create_graph=True)
        seeds = torch.stack((torch.ones_like(dx), probe))
        # A saved-tensor hook can also restore an ordinary zero without
        # storage. A dense second seed must still reach the original g.
        saved = torch.zeros_like(y, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: lazy(t) if t is saved else t):
            dx0 = grad(y, x, saved, create_graph=True)
        restored = grad(dx0, saved, probe)
        return first, mixed, batch, restored, grad(dx, g, lazy(dx)), grad(dx, g, seeds, is_grads_batched=True)

    values = probe(expected)
    assert values[1].count_nonzero() and values[-1].count_nonzero()
    torch.testing.assert_close(probe(actual), values)
    assert launches == [0, 1, 1]


def test_gaussian_site_vjp_batch_keeps_hidden_dimensions():
    pytest.importorskip("triton")
    from enerzyme.models.layers import gto_md, gto_md_triton

    p = torch.eye(3, dtype=torch.double, requires_grad=True)
    q = p.new_ones(3, 1, requires_grad=True)
    args = (p, q, torch.zeros(3, dtype=torch.long), p.new_tensor([.5]), 1)
    y = gto_md.GaussianSiteProjection.apply(*args)
    assert gto_md_triton.fused_projection(*args, torch._efficientzerotensor(*y.shape, dtype=y.dtype)) is None
    batch = torch.eye(3, dtype=p.dtype).reshape(3, *y.shape)
    actual = torch.autograd.grad(y, (p, q), batch, is_grads_batched=True)
    rows = [gto_md._torch_projection(*args, v) for v in batch]
    torch.testing.assert_close(actual, tuple(torch.stack(terms) for terms in zip(*rows)))
