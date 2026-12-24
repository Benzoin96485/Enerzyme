"""ViSNet-PIMA directed kernels, polarization, and end-to-end force fitting."""

from pathlib import Path

import pytest
import torch
import yaml

from enerzyme.models.ff import build_model, get_ff_core
from enerzyme.models.layers.tensorial import EquivariantScalarLayer
from enerzyme.models.mp.block import BlockState
from enerzyme.models.mp.graph import GraphContext
from enerzyme.models.mp.nonlocal_.pima import PIMABlock, multipole_kernel
from enerzyme.models.presets import default_params


def test_preset_and_resolved_yaml():
    directory = Path(__file__).resolve().parents[2] / "enerzyme/config"
    spec = yaml.safe_load((directory / "visnet_pima_layers_example.yaml").read_text())
    cfg = spec["Modelhub"]["internal_FFs"]["FF01"]
    factory, params, layers = get_ff_core("ViSNet-PIMA")
    assert get_ff_core(cfg["architecture"])[0] is factory
    assert cfg["build_params"] == params and cfg["layers"] == layers
    model = build_model(cfg["architecture"], cfg["layers"], cfg["build_params"], 0)
    assert isinstance(model.post_sequence[0], EquivariantScalarLayer)
    assert model._output_fields == {"atom_feature", "atom_vector_feature"}
    assert len(model.blocks) == 7 and len(model.blocks[-1].responses) == 3
    assert model.dim_feature_out == 128
    for key, value in (("lmax", 2), ("ind_num_layers", -1), ("cutoff_lr", 0), ("pima_backend", "bad")):
        with pytest.raises(ValueError, match=key):
            factory(**{key: value})


def test_charge_signs_cutoff_and_self_pairs():
    r = torch.tensor([[2., 0., 0.], [-2., 0., 0.], [0., 0., 0.], [0., 0., 3.]],
                     dtype=torch.double, requires_grad=True)
    t = multipole_kernel(r, 3., True)
    expected = r.new_tensor([[.5, .25, 0, 0], [-.25, -.25, 0, 0],
                             [0, 0, .125, 0], [0, 0, 0, .125]])
    torch.testing.assert_close(t[0], expected)
    torch.testing.assert_close(t[1], expected.T)
    torch.testing.assert_close(t[:, 1:, 1:], multipole_kernel(r, 3., False))
    assert not t[2:].count_nonzero()
    grad, = torch.autograd.grad(t.sum(), r, create_graph=True)
    assert not grad[2:].count_nonzero()
    assert torch.isfinite(torch.autograd.grad(grad.sum(), r)[0]).all()


@pytest.mark.parametrize("charges", [False, True])
def test_multipole_switch_is_applied_once_to_the_complete_matrix(charges):
    v = torch.tensor([[0., 0., 0.], [2., 0., 0.], [1.5, 2., 0.], [-1.5, -2., 0.],
                      [3., 0., 0.], [4., 0., 0.]], dtype=torch.double, requires_grad=True)
    hard = multipole_kernel(v, 3., charges)
    smooth = multipole_kernel(v, 3., charges, 1.)
    expected = hard.detach().clone()
    expected[2:4] *= .5
    torch.testing.assert_close(smooth, expected, rtol=0., atol=0.)
    torch.testing.assert_close(smooth[2].T, smooth[3])
    grad, = torch.autograd.grad(smooth.sum(), v, create_graph=True)
    curvature, = torch.autograd.grad(grad.sum(), v)
    for response in (grad, curvature):
        assert torch.isfinite(response).all()
        assert not response[[0, 4, 5]].count_nonzero()
    a, b = (multipole_kernel(v.new_tensor([[3. - h, 0., 0.]]), 3., charges, 1.).abs().max()
            for h in (1e-4, 1e-5))
    assert 0 < b < a / 990.


def _edge_reference(block, x, v, i, j, r):
    # Independent edge-wise equations using unnormalized displacements.
    length = r.norm(dim=-1)[:, None, None]
    dd = torch.eye(3, dtype=r.dtype) / length**3 - 3 * r[:, :, None] * r[:, None, :] / length**5
    mu = initial = block.pole(x)[:, None] * v
    if block.charge is not None:
        q = (block.charge(x) * x)[:, None]
        qd = r[:, None] / length**3
        dd = torch.cat((torch.cat((1 / length, qd), 2), torch.cat((-qd.mT, dd), 2)), 1)
    for layer in [*block.responses, block.integration]:
        scalar = layer.layernorm(x)
        u = layer.vec_layernorm(mu)
        if block.charge is not None:
            u = torch.cat((layer.vec_layernorm.normalize_field(q), u), 1)
        p = layer.pole(scalar)[:, None]
        if layer is block.integration:
            pairs = ((p[i] * u[i]) * (dd @ (p[j] * u[j]))).sum(1)
            return x.index_add(0, i, pairs), mu if block.charge is None else initial
        field = dd[:, -3:] @ (layer.q_proj(scalar)[j, None] * u[j])
        mu = mu.index_add(0, i, p[i] * field)


@pytest.mark.parametrize("charges", [False, True])
@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_edge_reference_and_force_loss_gradients(charges, backend):
    torch.manual_seed(816)
    block = PIMABlock(8, 3, 15., charges, trainable=True, backend=backend).double()
    x = torch.randn(4, 8, dtype=torch.double, requires_grad=True)
    v = torch.randn(4, 3, 8, dtype=torch.double, requires_grad=True)
    # Multiple images of the same directed pair must accumulate.
    i, j = torch.tensor([[0, 1, 0, 2, 0], [1, 0, 1, 1, 2]])
    r = torch.randn(5, 3, dtype=torch.double, requires_grad=True)
    ctx = GraphContext(None, None, 4, inputs=dict(idx_i=i, idx_j=j, vij_lr=r))
    result = block(BlockState(x, v), ctx)
    expected = _edge_reference(block, x, v, i, j, r)
    actual = result.scalar, result.equi
    torch.testing.assert_close(actual, expected)

    def gradients(pair):
        loss = sum(t.square().mean() for t in pair)
        forces, = torch.autograd.grad(loss, r, create_graph=True)
        return forces, torch.autograd.grad(loss + forces.square().sum(), (x, v, *block.parameters()))

    torch.testing.assert_close(gradients(actual), gradients(expected), atol=1e-9, rtol=1e-9)


def _model(charges=False):
    torch.manual_seed(17)
    params, layers = default_params("visnet_pima")
    params.update(dim_embedding=16, num_rbf=8, cutoff_sr=2.5, cutoff_lr=8.)
    layers[3]["params"].update(num_layers=2, num_heads=2, pima_charge_charge=charges)
    return build_model("visnet_pima", layers, params, 0).double()


def _run(model, positions, batch, offsets=None):
    n = len(batch)
    batch = torch.tensor(batch)
    i, j = ((batch[:, None] == batch[None, :]) & ~torch.eye(n, dtype=torch.bool)).nonzero().T
    return model(dict(Ra=positions.clone().requires_grad_(), Za=torch.tensor([1, 6, 8, 7, 1][:n]),
                      idx_i=i, idx_j=j, batch_seg=batch, offsets=offsets))


@pytest.mark.parametrize("charges", [False, True])
def test_long_range_batch_offsets_and_force_fit(charges):
    model = _model(charges)
    pos = torch.tensor([[0., 0., 0.], [0., 1.2, 0.], [5., 0., 0.], [6., .5, 0.], [1., 0., 0.]],
                       dtype=torch.double)
    out = _run(model, pos, [0, 0, 0, 0, 1])
    alone = _run(model, pos[:4], [0] * 4)
    torch.testing.assert_close(out["Fa"][:4], alone["Fa"])
    torch.testing.assert_close(out["E"][:1], alone["E"])
    assert not out["Fa"][4].count_nonzero()
    assert out["Fa"][:2].sum(0).norm() > 1e-9
    shift = torch.zeros_like(pos[:4])
    shift[2:, 0] = 12.
    i, j = (~torch.eye(4, dtype=torch.bool)).nonzero().T
    wrapped = _run(model, pos[:4] + shift, [0] * 4, shift[i] - shift[j])
    torch.testing.assert_close(wrapped["Fa"], alone["Fa"])
    far = _run(model, pos[:4] + shift, [0] * 4)
    torch.testing.assert_close(far["Fa"][:2].sum(0), torch.zeros(3, dtype=torch.double))
    (out["E"].square().mean() + out["Fa"].square().mean()).backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), name
    assert model.blocks[-1].responses[0].pole[0].weight.grad.abs().sum() > 0


def test_external_features_and_shallow_ensemble():
    params, layers = default_params("visnet_pima")
    params.update(dim_embedding=8, num_rbf=4, shallow_ensemble_size=3)
    layers.pop(2)  # A preceding model supplies the scalar and vector embeddings.
    layers[2]["params"].update(num_layers=1, neighbor_embedding=False, pima_charge_charge=True)
    model = build_model("visnet_pima", layers, params, 0).double()
    positions = torch.tensor([[0., 0., 0.], [6., 0., 0.]], dtype=torch.double, requires_grad=True)
    x = torch.randn(2, 8, dtype=torch.double, requires_grad=True)
    v = torch.randn(2, 3, 8, dtype=torch.double, requires_grad=True)
    net = dict(Ra=positions, batch_seg=torch.zeros(2, dtype=torch.long),
               idx_i=torch.tensor([0, 1]), idx_j=torch.tensor([1, 0]),
               atom_embedding=x, atom_vector_embedding=v)
    out = model(net)
    assert out["E"].shape == (1, 3) and out["Fa"].shape == (2, 3, 3)
    for gradient in torch.autograd.grad(out["E"].sum(), (x, v)):
        assert gradient.norm() > 0
    with pytest.raises(ValueError, match="atom_vector_embedding"):
        model({**net, "atom_vector_embedding": v[:, :2]})


@pytest.mark.parametrize("backend", ["auto", "sparse"])
def test_singleton_and_empty_graph(backend):
    model = _model()
    model.blocks[-1].backend = backend
    out = _run(model, torch.zeros(1, 3, dtype=torch.double), [0])
    assert torch.isfinite(out["E"]).all()
    assert not out["Fa"].count_nonzero()
    assert not out["atom_vector_feature"].count_nonzero()


@pytest.mark.parametrize("batch_size,dense", [(4, True), (8, True), (16, False)])
def test_auto_operator_on_disjoint_full_molecules(batch_size, dense):
    torch.manual_seed(27)
    block = PIMABlock(8, 1, 15.).double()
    labels = torch.arange(batch_size).repeat_interleave(3)
    n = labels.numel()
    i, j = ((labels[:, None] == labels[None, :]) & ~torch.eye(n, dtype=torch.bool)).nonzero().T
    pos = torch.randn(n, 3, dtype=torch.double)
    ctx = GraphContext(None, None, n, inputs=dict(idx_i=i, idx_j=j, vij_lr=pos[j] - pos[i]))
    state = BlockState(torch.randn(n, 8, dtype=torch.double), torch.randn(n, 3, 8, dtype=torch.double))
    ranks = []
    handle = block.integration.register_forward_pre_hook(lambda _, args: ranks.append(args[3].ndim))
    try:
        out = block(state, ctx)
    finally:
        handle.remove()
    assert ranks == [2 if dense else 3]
    block.backend = "sparse" if dense else "dense"
    reference = block(state, ctx)
    torch.testing.assert_close(out.scalar, reference.scalar)
    torch.testing.assert_close(out.equi, reference.equi)
