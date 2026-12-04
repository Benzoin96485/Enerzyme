"""Triplet and center-wise DimeNet operators agree on irregular, periodic inputs."""

import pytest
import torch

from enerzyme.models.dimenet.basis import SphericalFourierBesselBasis
from enerzyme.models.dimenet.grouped import grouped_geometry, grouped_message
from enerzyme.models.dimenet.triplets import triplet_angles
from enerzyme.models.mp.graph import GraphContext
from enerzyme.models.mp.ops import scatter_sum


@pytest.mark.parametrize("bilinear", [False, True])
def test_grouped_geometry_message_and_gradients(bilinear):
    torch.manual_seed(912)
    # Shuffled directed edges, including multiple images of the same atom,
    # a center without incoming edges, and a disconnected atom.
    receiver = torch.tensor([1, 2, 1, 0, 3, 2, 4, 0, 4, 3, 1, 5, 2, 2, 3, 4, 3])
    sender = torch.tensor([2, 1, 2, 1, 2, 3, 5, 2, 2, 4, 3, 6, 0, 1, 5, 3, 2])
    vec = torch.randn(sender.numel(), 3, dtype=torch.double, requires_grad=True)
    edge = torch.randn(sender.numel(), 6, dtype=torch.double, requires_grad=True)
    ctx = GraphContext(receiver, sender, 8, vec=vec, dist=vec.norm(dim=-1))
    basis = SphericalFourierBesselBasis(4, 3, 5.).double()
    first = torch.randn(5, basis.out_dim, dtype=torch.double, requires_grad=True)
    last_shape = (7, 5, 6) if bilinear else (6, 5)
    last = torch.randn(*last_shape, dtype=torch.double, requires_grad=True)
    incoming, outgoing = ctx.triplets("path", exclude_backtracking=True)
    angle = triplet_angles(vec, incoming, outgoing)
    weights = basis(ctx.dist, angle, incoming) @ first.T
    if bilinear:
        messages = torch.einsum("tb,tf,obf->to", weights, edge[incoming], last)
    else:
        messages = (weights @ last.T) * edge[incoming]
    expected = scatter_sum(messages, outgoing, ctx.num_edges)
    actual = grouped_message(edge, grouped_geometry(ctx, basis), first, last)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    grad = torch.randn_like(expected)
    inputs = (edge, vec, first, last)
    reference_grads = torch.autograd.grad(expected, inputs, grad, retain_graph=True)
    grads = torch.autograd.grad(actual, inputs, grad)
    for result, reference in zip(grads, reference_grads):
        torch.testing.assert_close(result, reference, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("preset_name", ["dimenet", "dimenetpp"])
def test_grouped_core_energy_and_forces(monkeypatch, preset_name):
    import enerzyme.models.presets.triplet as presets

    torch.manual_seed(149)
    core = getattr(presets, preset_name)(dim_embedding=8, num_rbf=3, cutoff_sr=5.,
                                        num_blocks=2, num_spherical=3).double().eval()
    receiver, sender = torch.where(~torch.eye(5, dtype=torch.bool))
    xyz = torch.randn(5, 3, dtype=torch.double, requires_grad=True)
    emb = torch.randn(5, 8, dtype=torch.double)

    def evaluate():
        vec = xyz[sender] - xyz[receiver]
        dist = vec.norm(dim=-1)
        rbf = torch.stack((dist.cos(), dist.sin(), dist.exp().reciprocal()), dim=-1)
        features = core.get_output(emb, rbf, dist, vec, receiver, sender)["atom_feature"]
        return features, torch.autograd.grad(features.square().sum(), xyz)[0]

    expected = evaluate()
    monkeypatch.setattr(presets, "grouped_md_enabled", lambda ctx: True)
    actual = evaluate()
    for candidate, oracle in zip(actual, expected):
        torch.testing.assert_close(candidate, oracle, atol=2e-8, rtol=1e-9)


@pytest.mark.parametrize("preset_name", ["dimenet", "dimenetpp"])
def test_deferred_dimenet_triplets_support_compiled_force_loss(preset_name):
    import enerzyme.models.presets.triplet as presets
    from enerzyme.models.mp.graph import PreparedTopology, TripletRequest

    torch.manual_seed(100)
    core = getattr(presets, preset_name)(dim_embedding=4, num_rbf=2, cutoff_sr=5.,
                                        num_blocks=1, num_spherical=2).double()
    receiver, sender = torch.where(~torch.eye(4, dtype=torch.bool))
    xyz = torch.randn(4, 3, dtype=torch.double, requires_grad=True)
    emb = torch.randn(4, 4, dtype=torch.double)
    # The force compiler recognizes exact built-in request types.
    request, = core.requires.topology
    assert type(request) is TripletRequest and request.defer
    topology = PreparedTopology.build(GraphContext(receiver, sender, 4), (request,))
    assert ("path_pairs", "outgoing", True) in topology.root

    def energy(positions):
        vec = positions[sender] - positions[receiver]
        dist = vec.norm(dim=-1)
        rbf = torch.stack((dist.cos(), dist.sin()), dim=-1)
        return core.get_output(emb, rbf, dist, vec, receiver, sender,
                               _prepared_topology=topology)["atom_feature"].square().mean()

    def evaluate(fn):
        e = fn(xyz)
        force, = torch.autograd.grad(e, xyz, create_graph=True)
        mixed, = torch.autograd.grad(force.square().sum(), core.blocks[0].interaction.dense_ji.weight)
        return e, force, mixed

    expected = evaluate(energy)
    actual = evaluate(torch.compile(energy, fullgraph=True, backend="eager"))
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference)


def test_grouped_dimenet_preserves_spherical_projection_hooks(monkeypatch):
    import enerzyme.models.presets.triplet as presets

    core = presets.dimenetpp(4, 2, 5., num_blocks=1, num_spherical=2).double().eval()
    receiver, sender = torch.where(~torch.eye(4, dtype=torch.bool))
    xyz = torch.randn(4, 3, dtype=torch.double)
    vec = xyz[sender] - xyz[receiver]
    inputs = (torch.randn(4, 4, dtype=torch.double), torch.randn(len(sender), 2, dtype=torch.double),
              vec.norm(dim=-1), vec, receiver, sender)
    calls = []
    def hook(module, args, output):
        calls.append(output.shape)
        return output + .25
    core.blocks[0].interaction.dense_sbf1.register_forward_hook(hook)
    expected = core.get_output(*inputs)["atom_feature"]
    monkeypatch.setattr(presets, "grouped_md_enabled", lambda ctx: True)
    actual = core.get_output(*inputs)["atom_feature"]
    assert len(calls) == 2 and calls[0] == calls[1]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_grouped_md_requires_full_precision_float32_matmul(monkeypatch):
    import enerzyme.models.dimenet.grouped as grouped

    edges = torch.arange(2048)
    ctx = GraphContext(edges, edges, 2048, vec=torch.ones(2048, 3))
    monkeypatch.setattr(grouped, "md_cuda_enabled", lambda vec: True)
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        assert grouped.grouped_md_enabled(ctx)
        torch.set_float32_matmul_precision("high")
        assert not grouped.grouped_md_enabled(ctx)
        double_ctx = GraphContext(edges, edges, 2048, vec=ctx.vec.double())
        assert grouped.grouped_md_enabled(double_ctx)
        double_ctx.vec[0].zero_()
        assert not grouped.grouped_md_enabled(double_ctx)
    finally:
        torch.set_float32_matmul_precision(precision)
