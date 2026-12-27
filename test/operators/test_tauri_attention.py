"""Check both directions and the coordinate VJP of the frozen Tauri attention kernels."""
import os

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available() and os.getenv("TRITON_INTERPRET") != "1",
                    reason="requires CUDA or the Triton interpreter")
@pytest.mark.parametrize("pairs", [[], [(0, 4)], [(0, j) for j in range(1, 35)] + [(2, 5), (11, 19)]])
def test_reciprocal_attention(pairs):
    from enerzyme.models.so3krates.tauri_attention import PairLayout, PairScores
    from enerzyme.models.so3krates.tauri_messages import WeightedMessages

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n, norm = 39, 16.
    rng = torch.Generator(device=device).manual_seed(444)
    def tensor(*shape):
        return torch.randn(*shape, generator=rng, device=device, requires_grad=True)

    both = pairs + [(b, a) for a, b in reversed(pairs)]
    send, recv = torch.tensor(sorted(both, key=lambda p: p[1]), device=device,
                              dtype=torch.long).reshape(-1, 2).T.contiguous()
    graph = PairLayout.from_reciprocal_edges(send, recv, n)
    q, k, v = (tensor(n, 4, 32) for _ in range(3))
    filt = tensor(len(pairs), 128)
    sh, angular = tensor(len(send), 24), tensor(len(send), 4)
    if len(pairs) == 1:
        q, sh = torch._neg_view(q), torch._neg_view(sh)
    scores = PairScores.apply(q, k, filt, send, graph, norm)
    weights = filt.view(-1, 4, 32)[graph.edge_to_slot.long() // 2]
    ref_scores = (q[recv] * (k[send] * weights)).sum(-1) / norm
    reference_inv = v.new_zeros((n, 4, 32)).index_add(0, recv, ref_scores[:, :, None] * v[send])
    repeats = torch.tensor([3, 5, 7, 9], device=device)
    reference_ev = sh.new_zeros((n, 24)).index_add(0, recv, angular.repeat_interleave(repeats, dim=1) * sh)
    dx, de = WeightedMessages.apply(scores, angular, v, send, recv, sh, graph)
    probe_x, probe_y = tensor(n, 128), tensor(n, 24)
    if len(pairs) == 1:
        probe_x = torch._neg_view(probe_x)
    ref = (reference_inv.view(n, 128), reference_ev)
    for actual, expected in zip((dx, de, scores), (*ref, ref_scores)):
        torch.testing.assert_close(actual, expected, rtol=4e-5, atol=8e-6)
    inputs = (q, k, v, filt, sh, angular)
    grads = torch.autograd.grad((dx, de), inputs, (probe_x, probe_y))
    reference = torch.autograd.grad(ref, inputs, (probe_x, probe_y))
    for actual, expected in zip(grads, reference):
        torch.testing.assert_close(actual, expected, rtol=4e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available() and os.getenv("TRITON_INTERPRET") != "1",
                    reason="requires CUDA or the Triton interpreter")
def test_species_value_messages():
    from enerzyme.models.so3krates.tauri_attention import PairLayout
    from enerzyme.models.so3krates.tauri_messages import WeightedMessages

    device = "cuda" if torch.cuda.is_available() else "cpu"
    send = torch.tensor([1, 0, 3, 1], device=device)
    recv = torch.tensor([0, 1, 1, 3], device=device)
    types = torch.tensor([0, 1, 0, 0, 1], device=device)
    graph = PairLayout.from_reciprocal_edges(send, recv, len(types))
    generator = torch.Generator(device=device).manual_seed(57)
    def rand(*shape):
        return torch.randn(*shape, device=device, generator=generator)

    values = rand(2, 4, 32)
    heads = rand(4, 8).requires_grad_()
    inv, angular = heads.chunk(2, dim=-1)
    sh = rand(4, 24).requires_grad_()
    ids = types[send]
    actual = WeightedMessages.apply(inv, angular, values, ids, recv, sh, graph)
    repeats = torch.tensor([3, 5, 7, 9], device=device)
    ref_x = sh.new_zeros((5, 128)).index_add(0, recv, (inv[:, :, None] * values[ids]).flatten(1))
    ref_y = sh.new_zeros((5, 24)).index_add(0, recv, angular.repeat_interleave(repeats, dim=1) * sh)
    probe = (rand(5, 128), rand(5, 24))
    for a, b in zip(actual, (ref_x, ref_y)):
        torch.testing.assert_close(a, b)
    for a, b in zip(torch.autograd.grad(actual, (heads, sh), probe),
                    torch.autograd.grad((ref_x, ref_y), (heads, sh), probe)):
        torch.testing.assert_close(a, b)


@pytest.mark.skipif(not torch.cuda.is_available() and os.getenv("TRITON_INTERPRET") != "1",
                    reason="requires CUDA or the Triton interpreter")
@pytest.mark.parametrize("copies", [1, 2])
def test_reverse_geometry_and_coordinate_gradient(copies):
    from enerzyme.models.mp.basis.angular import RealSphericalHarmonics
    from enerzyme.models.so3krates.tauri_attention import PairLayout
    from enerzyme.models.so3krates.tauri_geometry import DirectedGeometry

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device).manual_seed(56)
    pos = torch.randn(6, 3, generator=generator, device=device, requires_grad=True)
    send = torch.tensor([2, 5, 4, 0, 1, 0], device=device)
    recv = torch.tensor([0, 0, 1, 2, 4, 5], device=device)
    layout = PairLayout.from_reciprocal_edges(send, recv, len(pos))
    harmonics = RealSphericalHarmonics([d for d in range(1, 5) for _ in range(copies)])
    def features(i, j):
        delta = pos[i] - pos[j]
        radius = delta.norm(dim=-1)
        return radius, radius.exp(), harmonics(delta)

    ref = features(send, recv)
    actual = DirectedGeometry.apply(*features(layout.first, layout.second), layout.edges)
    probes = tuple(torch.randn(t.shape, generator=generator, device=device) for t in actual)
    for a, b in zip(actual, ref):
        torch.testing.assert_close(a, b)
    a = torch.autograd.grad(actual, pos, probes)[0]
    b = torch.autograd.grad(ref, pos, probes)[0]
    torch.testing.assert_close(a, b, atol=5e-6, rtol=5e-6)


@pytest.mark.skipif(not torch.cuda.is_available() and os.getenv("TRITON_INTERPRET") != "1",
                    reason="requires CUDA or the Triton interpreter")
def test_radial_filters_resolve_reloaded_rows_and_strided_cotangent():
    from enerzyme.models.mp.basis.hermite import hermite_values
    from enerzyme.models.so3krates.tauri_radial import RadialFilters

    device = "cuda" if torch.cuda.is_available() else "cpu"
    radius = torch._neg_view(torch.tensor([-.1, -.6, -1.2], device=device)).requires_grad_()
    table = torch._neg_view(torch.linspace(-1, 1, 96, device=device).view(3, 4, 8))
    # Resolving this negative view changes its stride. The kernel needs both
    # the resolved pointer and the strides of that same tensor.
    grad = torch.complex(torch.zeros(3, 8, device=device), table[0, :3]).conj().imag
    assert radius.is_neg() and radius.is_contiguous() and grad.is_neg() and grad.stride(1) == 2
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: torch._neg_view(-t)):
        actual = RadialFilters.apply(radius, table, .5)
    expected = hermite_values(radius, table, .5)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, radius, grad), torch.autograd.grad(expected, radius, grad))


def test_calculator_selects_paired_attention(monkeypatch):
    pytest.importorskip("triton")
    from enerzyme.tasks import pretrained

    class Probe(torch.nn.Module):
        def forward(self, z, pos, sender, receiver, charge, spin, **options):
            self.layout = options.get("pair_layout")
            return pos.square().sum(), pos.new_zeros(len(z))

    monkeypatch.setattr(pretrained, "MIN_PAIRED_EDGES", 4)
    calc = pretrained.NativeMolecularCalculator(Probe(), "cpu", torch.float32, False,
                                                attention_mode="auto", paired_attention=True)
    calc.electronic_state = (0, 0)
    z = torch.ones(3, dtype=torch.long)
    pos = torch.zeros(3, 3, requires_grad=True)
    send = torch.tensor([1, 0, 2, 1])
    recv = torch.tensor([0, 1, 1, 2])
    for allow, table, store, n_edges, expected in [
            (True, object(), True, 4, True),
            (False, object(), True, 4, False),
            (True, None, True, 4, False),
            (True, object(), False, 4, False),
            (True, object(), True, 2, False)]:
        calc.paired_attention = allow
        calc._energy_forces(z, pos, send[:n_edges], recv[:n_edges], store, tables=table)
        assert (calc.model.layout is not None) == expected


def test_attention_memory_estimate_changes_only_for_eligible_paired_calls(monkeypatch):
    from enerzyme.tasks.pretrained import NativeMolecularCalculator

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
    model.embedding = torch.nn.Embedding(1, 256)
    calc = NativeMolecularCalculator(model, "cpu", torch.float32, False,
                                     attention_mode="auto", paired_attention=True)
    calc.device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (24 << 30, 32 << 30))
    edges = 1 << 20
    table = object()
    assert not calc._can_pair(None, 20000, edges)
    assert not calc._can_pair(table, 2**23, edges)
    assert not calc._can_pair(table, 20000, 2**24)
    assert calc._can_pair(table, 20000, edges)
    assert not calc._store_attention(edges)
    assert calc._store_attention(edges, paired=True)
    calc._store_failed_edges = edges
    assert not calc._store_attention(edges, paired=True)
    assert not calc._store_attention(2 * edges, paired=True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (3 << 30, 32 << 30))
    assert not calc._store_attention(edges // 2, paired=True)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="requires CUDA")
def test_pair_membership_uses_position_precision():
    pytest.importorskip("triton")
    from enerzyme.models.so3krates.tauri_pairs import _pairs

    # A zero reference and slope make the selected side visible despite
    # the production shift that drives the pair energy to zero at cutoff.
    radius = 3.17
    q = torch.ones(2, device="cuda", dtype=torch.float32)
    output = torch.empty((2, 1, 7), device=q.device, dtype=torch.double)
    for dr in (-1.e-8, 0., 1.e-8):
        p = output.new_tensor([[0., 0., 0.], [radius + dr, 0., 0.]])
        _pairs[(2, 1)](p, q, q, q, output, 2, radius, 0., 0., 1, 128)
        assert torch.isfinite(output).all()
        assert (output[:, 0, 0] != 0).all().item() == (dr < 0.)
