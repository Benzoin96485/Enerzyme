"""Local-frame geometry shared by LEFTNet and AlphaNet."""

from __future__ import annotations

import math

import pytest
import torch

from enerzyme.models.layers.rbf import ExpNormalSmearing
from enerzyme.models.mp.message.frame.encoding import LocalSubstructure
from enerzyme.models.mp.message.frame.geometry import (
    alphanet_edge_frame,
    leftnet_edge_frame,
    leftnet_node_frame,
    neighbor_mean,
    require_matching_distance,
    require_same_graph,
    scalarize,
    subtract_graph_mean,
)


def _triangle():
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.2, 0.9, 0.15]],
        dtype=torch.float64,
    )
    idx_i = torch.tensor([0, 1, 0, 2, 1, 2])
    idx_j = torch.tensor([1, 0, 2, 0, 2, 1])
    vij = pos[idx_j] - pos[idx_i]
    dij = torch.linalg.vector_norm(vij, dim=-1)
    return pos, idx_i, idx_j, vij, dij


def test_expnormal_alpha_one_matches_leftnet_basis():
    cutoff = 6.0
    num_rbf = 5
    dist = torch.tensor([0.4, 2.5, 6.0, 6.5], dtype=torch.float64)
    layer = ExpNormalSmearing(num_rbf=num_rbf, cutoff_sr=cutoff, alpha=1.0).double()
    start = math.exp(-cutoff)
    assert abs(float(layer.means[0]) - start) < 1e-6
    window = 0.5 * (torch.cos(dist * math.pi / cutoff) + 1.0)
    window = window * (dist < cutoff).to(dist.dtype)
    manual = window.unsqueeze(-1) * torch.exp(
        -layer.betas * (torch.exp(-dist.unsqueeze(-1)) - layer.means) ** 2
    )
    assert torch.allclose(layer.get_rbf(dist), manual, atol=1e-12)
    assert torch.count_nonzero(layer.get_rbf(dist)[-1]) == 0
    default = ExpNormalSmearing(num_rbf=num_rbf, cutoff_sr=cutoff).double()
    assert not torch.allclose(default.get_rbf(dist[:2]), layer.get_rbf(dist[:2]))
    at_five = ExpNormalSmearing(num_rbf=4, cutoff_sr=5.0)
    assert at_five.alpha == 1.0
    wider = ExpNormalSmearing(num_rbf=4, cutoff_sr=4.5)
    assert wider.alpha == 5.0 / 4.5


def test_leftnet_frame_is_translation_invariant_after_centering():
    pos, idx_i, idx_j, vij, _ = _triangle()
    centered = subtract_graph_mean(pos, None)
    shifted = subtract_graph_mean(pos + torch.tensor([4.0, -2.0, 0.5]), None)
    frame, unit = leftnet_edge_frame(centered, vij, idx_i, idx_j, 1e-10)
    frame_s, unit_s = leftnet_edge_frame(shifted, vij, idx_i, idx_j, 1e-10)
    assert torch.allclose(frame, frame_s, atol=1e-12)
    assert torch.allclose(unit, unit_s, atol=1e-12)


def test_alphanet_frame_differs_from_leftnet_and_ignores_translation():
    pos, idx_i, idx_j, vij, dij = _triangle()
    centered = subtract_graph_mean(pos, None)
    left, _ = leftnet_edge_frame(centered, vij, idx_i, idx_j, 1e-10)
    alpha, unit = alphanet_edge_frame(pos, vij, dij, idx_i, idx_j, 1e-10)
    alpha_s, _ = alphanet_edge_frame(pos + 3.0, vij, dij, idx_i, idx_j, 1e-10)
    assert alpha.shape == left.shape == (idx_i.shape[0], 3, 3)
    assert not torch.allclose(alpha, left)
    assert torch.allclose(alpha, alpha_s, atol=1e-12)
    assert torch.allclose(unit, vij / (dij.unsqueeze(-1) + 1e-10), atol=1e-12)


def test_scalarize_abs_middle_axis_is_reflection_invariant():
    torch.manual_seed(0)
    vectors = torch.randn(4, 3, 5, dtype=torch.float64)
    frame = torch.randn(4, 3, 3, dtype=torch.float64)
    base = scalarize(vectors, frame)
    flipped = frame.clone()
    flipped[..., 1] *= -1
    assert torch.allclose(base, scalarize(vectors, flipped), atol=1e-12)
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    rotated_vectors = torch.einsum("dc,ncf->ndf", rotation, vectors)
    rotated_frame = torch.einsum("dc,nca->nda", rotation, frame)
    assert torch.allclose(
        base, scalarize(rotated_vectors, rotated_frame), atol=1e-10
    )


def test_endpoint_order_swaps_the_two_halves():
    torch.manual_seed(1)
    hidden = 8
    pos, idx_i, idx_j, vij, dij = _triangle()
    scalar = torch.randn(pos.shape[0], hidden, dtype=torch.float64)
    radial = torch.randn(idx_i.shape[0], hidden, dtype=torch.float64)
    rbf = torch.randn(idx_i.shape[0], 4, dtype=torch.float64)
    window = torch.rand(idx_i.shape[0], dtype=torch.float64)
    frame, unit = alphanet_edge_frame(pos, vij, dij, idx_i, idx_j, 1e-10)
    source = LocalSubstructure(hidden, False, False, "source_target").double()
    target = LocalSubstructure(hidden, False, False, "target_source").double()
    target.load_state_dict(source.state_dict())
    weight_s = source(scalar, unit, frame, radial, rbf, window, idx_i, idx_j)
    weight_t = target(scalar, unit, frame, radial, rbf, window, idx_i, idx_j)
    assert torch.allclose(weight_s[:, :hidden], weight_t[:, hidden : 2 * hidden])
    assert torch.allclose(weight_s[:, hidden : 2 * hidden], weight_t[:, :hidden])
    assert torch.allclose(weight_s[:, 2 * hidden :], weight_t[:, 2 * hidden :])


def test_tiled_endpoint_preserves_repeated_atoms_and_frame_derivatives():
    generator = torch.Generator().manual_seed(761)
    layer = LocalSubstructure(8, normalize=True, scale=True, endpoint="target_source").double().eval()
    environment = torch.randn(5, 3, 8, generator=generator, dtype=torch.float64, requires_grad=True)
    frames = torch.randn(7, 3, 3, generator=generator, dtype=torch.float64, requires_grad=True)
    nodes = torch.tensor([2, 0, 2, 4, 0, 2, 4])
    reference = layer._endpoint_dense(environment, frames, nodes)
    tiled = layer._endpoint_tiles(environment, frames, nodes, 3)
    upstream = torch.randn(reference.shape, generator=generator, dtype=reference.dtype)
    inputs = (environment, frames, *layer.lin.parameters())
    torch.testing.assert_close(tiled, reference)
    for got, expected in zip(torch.autograd.grad(tiled, inputs, upstream),
                             torch.autograd.grad(reference, inputs, upstream)):
        torch.testing.assert_close(got, expected)


def test_graphs_are_centered_separately():
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 1.0, 0.0]],
        dtype=torch.float64,
    )
    batch = torch.tensor([0, 0, 1, 1])
    centered = subtract_graph_mean(pos, batch)
    assert torch.allclose(centered[:2].mean(dim=0), torch.zeros(3, dtype=torch.float64))
    assert torch.allclose(centered[2:].mean(dim=0), torch.zeros(3, dtype=torch.float64))
    assert not torch.allclose(centered, pos - pos.mean(dim=0))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_centered_complete_graph_has_no_transverse_node_axis(dtype):
    pos = torch.randn(7, 3, generator=torch.Generator().manual_seed(981), dtype=dtype, requires_grad=True)
    i, j = torch.where(~torch.eye(7, dtype=torch.bool))
    frame = leftnet_node_frame(subtract_graph_mean(pos, None), i, j, 1e-10)
    transverse = frame[..., 1:]
    assert not transverse.count_nonzero()
    assert not torch.autograd.grad(transverse.sum(), pos)[0].count_nonzero()
    # A proper subset of neighbors has an independent centroid.
    subset = j != 0
    partial = leftnet_node_frame(subtract_graph_mean(pos, None), i[subset], j[subset], 1e-10)
    assert partial[1:, :, 1].norm(dim=1).min() > 0.99


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_only_complete_rows_lose_their_transverse_axes_after_a_large_shift(dtype):
    gen = torch.Generator().manual_seed(25)
    pos = (torch.randn(36, 3, generator=gen, dtype=dtype) + 128.).requires_grad_()
    batch = torch.arange(36) % 2
    # Only the first two receivers have every other atom of their own
    # molecule. Receiver 2 has the same count but a duplicate image.
    j = torch.cat((torch.arange(2, 36, 2), torch.arange(3, 36, 2), torch.arange(4, 36, 2), torch.tensor([4])))
    i = torch.arange(3).repeat_interleave(17)
    order = torch.randperm(i.numel(), generator=gen)
    centered = subtract_graph_mean(pos, batch, [18, 18])
    frame = leftnet_node_frame(centered, i[order], j[order], 1e-10, batch, [18, 18])
    assert torch.equal(frame[:2, :, 1:], torch.zeros_like(frame[:2, :, 1:]))
    assert not torch.autograd.grad(frame[:2, :, 1:].sum(), pos)[0].count_nonzero()
    assert frame[2, :, 1].norm() > .99


def test_unconnected_atom_gets_the_identity_node_frame():
    pos = torch.tensor(
        [[4.0, -1.0, 0.3], [0.0, 0.0, 0.0], [1.2, 0.1, 0.0]],
        dtype=torch.float64,
    )
    idx_i = torch.tensor([1, 2])
    idx_j = torch.tensor([2, 1])
    mean, count = neighbor_mean(pos, idx_i, idx_j)
    assert count[0].item() == 0
    assert count[1].item() == 1
    assert torch.allclose(mean[1], pos[2])
    frame = leftnet_node_frame(pos, idx_i, idx_j, 1e-10)
    eye = torch.eye(3, dtype=torch.float64)
    assert torch.allclose(frame[0], eye)
    assert not torch.allclose(frame[1], eye)


def test_centroid_on_the_atom_is_the_identity_frame():
    pos = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=torch.float64)
    frame = leftnet_node_frame(
        pos, torch.tensor([0]), torch.tensor([1]), 1e-10
    )
    eye = torch.eye(3, dtype=torch.float64)
    assert torch.allclose(frame[0], eye)
    assert torch.allclose(frame[1], eye)


def test_alphanet_bond_axis_uses_the_vector_length():
    pos, idx_i, idx_j, vij, dij = _triangle()
    _, unit = alphanet_edge_frame(pos, vij, dij, idx_i, idx_j, 1e-10)
    length = torch.linalg.vector_norm(unit, dim=-1)
    assert torch.allclose(length, torch.ones_like(length), atol=1e-8)
    with pytest.raises(ValueError, match="Dij_sr"):
        alphanet_edge_frame(pos, vij, dij * 2, idx_i, idx_j, 1e-10)


def test_compiled_local_frame_input_validation():
    pos, i, j, vec, dist = _triangle()
    def validate(batch, i, j, vec, dist):
        require_same_graph(batch, i, j)
        require_matching_distance(vec, dist)
        return dist + 1

    compiled = torch.compile(validate, backend="eager", fullgraph=True)
    batch = torch.zeros(pos.shape[0], dtype=torch.long)
    torch.testing.assert_close(compiled(batch, i, j, vec, dist), dist + 1)
    with pytest.raises(RuntimeError, match="one molecule"):
        compiled(torch.tensor([0, 1, 0]), i, j, vec, dist)
    with pytest.raises(RuntimeError, match="Euclidean norm"):
        compiled(batch, i, j, vec, dist + 1.)
    with pytest.raises(RuntimeError, match="cover every neighbor index"):
        compiled(batch, i + 2, j, vec, dist)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-only local-frame fusion")
def test_compiled_local_frame_projection_honors_nested_hook():
    layer = LocalSubstructure(8, False, True, "source_target").cuda().double().eval()
    environment = torch.randn(4, 3, 8, device="cuda", dtype=torch.float64, requires_grad=True)
    frame = torch.eye(3, device="cuda", dtype=torch.float64).expand(3, -1, -1)
    nodes = torch.tensor([2, 0, 3], device="cuda")
    inputs = (environment, *layer.lin.parameters())
    with layer.lin[1].register_forward_hook(lambda _, args, y: y * 1.7):
        expected = layer._endpoint(environment, frame, nodes)
        actual = torch.compile(layer._endpoint, backend="eager", fullgraph=True)(environment, frame, nodes)
        torch.testing.assert_close(actual, expected)
        actual_grads = torch.autograd.grad(actual.square().sum(), inputs)
        expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad)


def test_frame_message_replay_respects_available_capacity(monkeypatch):
    from types import SimpleNamespace
    from enerzyme.models.mp.message.frame import block

    # A shape-only tensor represents the same edge encoding on each device.
    edge = torch.empty(576 << 18, device="meta", dtype=torch.float32)
    monkeypatch.setattr(block, "plain_md_tree", lambda *args: True)
    for gib, expected in [(16, True), (32, False), (80, False)]:
        properties = SimpleNamespace(total_memory=gib << 30)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: properties)
        assert block._recompute_message(None, edge) is expected
    assert block._recompute_message(None, edge.to(torch.float64))


def test_axial_smoothing_is_even_c2_and_unchanged_outside_its_band():
    from enerzyme.models.mp.message.frame.geometry import axial_magnitude

    width = .125
    value = torch.tensor([-1., -width, -.05, 0., .05, width, 1.], dtype=torch.double, requires_grad=True)
    smooth = axial_magnitude(value, width)
    slope, = torch.autograd.grad(smooth.sum(), value, create_graph=True)
    curvature, = torch.autograd.grad(slope.sum(), value)
    assert torch.equal(smooth, smooth.flip(0))
    assert torch.equal(slope, -slope.flip(0))
    assert torch.equal(curvature, curvature.flip(0))
    assert smooth[3] == slope[3] == 0
    assert curvature[3] == 3.75/width
    outside = value.abs() >= width
    assert torch.equal(smooth[outside], value[outside].abs())
    assert torch.equal(slope[outside], value[outside].sign())
    assert not curvature[outside].count_nonzero()
    assert torch.equal(axial_magnitude(value), value.abs())
    assert torch.equal(torch.jit.script(axial_magnitude)(value, width), smooth)
    with pytest.raises(ValueError, match="normal range"):
        axial_magnitude(value.float(), 1.e-60)
    assert torch.autograd.gradcheck(lambda x: axial_magnitude(x, width), (value,))
    assert torch.autograd.gradgradcheck(lambda x: axial_magnitude(x, width), (value,), eps=1.e-8, atol=1.e-5)
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        high = torch.tensor([1.e4, -1.e4], dtype=dtype, requires_grad=True)
        result = axial_magnitude(high, 1.e-6)
        assert torch.equal(result, high.abs())
        assert torch.equal(torch.autograd.grad(result.sum(), high)[0], high.sign())


@pytest.mark.parametrize("width", [-.1, True, float("nan"), float("inf")])
def test_projection_smoothing_rejects_invalid_values(width):
    with pytest.raises(ValueError, match="projection_smoothing"):
        LocalSubstructure(8, True, False, "source_target", projection_smoothing=width)
