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
