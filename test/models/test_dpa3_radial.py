"""RepFlow uses a single radial provider even with a larger neighbor list."""

import pytest
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.layers import DPA3RadialLayer
from enerzyme.models.mp.basis.envelope import exponential_switch, polynomial_transition
from enerzyme.models.presets.triplet_graphs import dpa3


OPTIONS = dict(e_rcut=4.0, e_rcut_smth=3.5, a_rcut=2.5, a_rcut_smth=2.0, env_protection=0.1)
CORE = dict(e_dim=8, a_dim=8, nlayers=1, e_sel=8, a_sel=6, axis_neuron=2)


def _build(providers, cutoff=6.0, **options):
    layers = [
        {"name": "RangeSeparation"}, {"name": "RandomAtomEmbedding"},
        *providers, {"name": "Core", "params": {**CORE, **options}},
        {"name": "SimpleReadout", "params": {"output_fields": ["Ea"], "head_type": "dense"}},
        {"name": "EnergyReduce"}, {"name": "Force"},
    ]
    return build_model("dpa3", layers, dict(dim_embedding=8, max_Za=20, cutoff_sr=cutoff), verbose=0)


@pytest.mark.parametrize("switch,raw", [("polynomial", False), ("exponential", False), ("polynomial", True)])
def test_dpa3_radial_fullgraph_and_outer_edges(switch, raw):
    layer = DPA3RadialLayer(e_dim=8, switch=switch, edge_init_use_dist=raw, **OPTIONS).double()
    d = torch.tensor([0.0, 1.2, 2.3, 2.5, 3.6, 4.0, 200.0], requires_grad=True)
    dist = d.double()
    gate = polynomial_transition if switch == "polynomial" else exponential_switch
    edge, angle = gate(dist, 4.0, 3.5), gate(dist, 2.5, 2.0)
    denom = dist + 0.1
    expected = torch.stack((dist, edge, angle, denom.square()), -1)
    seed = layer.edge_embed(dist[:, None]) if raw else layer.act(layer.edge_embed((edge / denom / 0.3)[:, None]))

    def run(op):
        values = op({"Dij_sr": d})["rbf"]
        torch.testing.assert_close(values[:, :4], expected, atol=0, rtol=0)
        torch.testing.assert_close(values[:, 4:], seed, atol=0, rtol=0)
        grad, = torch.autograd.grad(values.sum(), d, create_graph=True)
        mixed = torch.autograd.grad(grad.sum(), (d, layer.edge_embed.weight))
        assert all(torch.isfinite(x).all() for x in (grad, *mixed))
        return grad, mixed

    torch.testing.assert_close(run(torch.compile(layer, backend="eager", fullgraph=True)), run(layer))


@pytest.mark.parametrize("dtype,cuton", [(torch.float32, 1.0), (torch.float64, 0.1)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_exponential_switch_tail_derivatives(device, dtype, cuton):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    # The nested exponential can overflow even on the included edge at 5.5.
    d = torch.tensor([cuton, 1.05 * cuton, 5.5, 12.0], device=device, dtype=dtype, requires_grad=True)
    radial = DPA3RadialLayer(e_dim=8, switch="exponential", e_rcut_smth=cuton).to(device=device, dtype=dtype)

    def derivatives(gate):
        grad, = torch.autograd.grad(gate.sum(), d, create_graph=True)
        curvature, = torch.autograd.grad(grad.sum(), d)
        return gate, grad, curvature

    width = d.new_tensor(cuton)
    ref = derivatives(torch.exp(-torch.exp(20 * (d[:2] - width) / width)))
    for gate in (exponential_switch(d, 6.0, cuton), radial(dict(Dij_sr=d))["rbf"][:, 1]):
        for got, expected in zip(derivatives(gate), ref):
            torch.testing.assert_close(got[:2], expected[:2], atol=0, rtol=0)
            torch.testing.assert_close(got[2:], torch.zeros_like(got[2:]), atol=0, rtol=0)


def test_dpa3_supplied_edges_follow_topology_and_receive_gradients():
    torch.manual_seed(132)
    core = dpa3(dim_embedding=8, **CORE, **OPTIONS).double()
    basis, = core.pre_sequence
    assert core.requires.rbf and not hasattr(core.embed, "edge_embed")
    xyz = torch.tensor([[0., 0., 0.], [1.2, 0., 0.], [0., 2.2, 0.], [0., 0., 4.]])
    i, j = torch.where(~torch.eye(len(xyz), dtype=torch.bool))
    v = xyz[j] - xyz[i]
    d = v.norm(dim=-1).requires_grad_()
    args = dict(atom_embedding=torch.randn(4, 8, dtype=torch.double), Dij_sr=d, vij_sr=v, idx_i_sr=i, idx_j_sr=j)
    calls = []
    with basis.register_forward_hook(lambda m, args, output: calls.append(output["rbf"])):
        reference = core.get_output(**args)
        rbf, = calls
        assert rbf.dtype == torch.double
        given = core.get_output(**args, rbf=rbf)
        assert len(calls) == 1
        torch.testing.assert_close(given, reference)
        changed = torch.where((d >= 4.0)[:, None], torch.full_like(rbf, 10.0), rbf)
        torch.testing.assert_close(given, core.get_output(**args, rbf=changed))
        with pytest.raises(ValueError, match="rbf must have shape"):
            core.get_output(**args, rbf=rbf[:, :-1])
    grad, feature_grad = torch.autograd.grad(given["atom_feature"].sum(), (d, rbf))
    assert grad.abs().amax() > 0 and feature_grad[d < 4.0].abs().amax() > 0
    assert not feature_grad[d >= 4.0].count_nonzero()


def test_dpa3_autocast_preserves_projected_edge_precision():
    core = dpa3(dim_embedding=8, **CORE, **OPTIONS)
    basis, = core.pre_sequence
    i, j = torch.tensor([0, 1]), torch.tensor([1, 0])
    vector = torch.tensor([[1.25, 0., 0.], [-1.25, 0., 0.]])
    d = vector.norm(dim=-1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        fields = basis(dict(
            atom_embedding=torch.randn(2, 8), idx_i_sr=i, idx_j_sr=j, Dij_sr=d, vij_sr=vector,
        ))
        state = core.embed(fields, core.context(fields))
        expected = basis.act(basis.edge_embed((1.0 / (d + 0.1) / 0.3)[:, None]))
    assert fields["rbf"].dtype == torch.float32
    assert state.edge.dtype == torch.bfloat16
    torch.testing.assert_close(state.edge, expected, atol=0, rtol=0)


def test_dpa3_legacy_state_and_different_neighbor_radii():
    torch.manual_seed(301)
    new = _build([{"name": "DPA3Radial", "params": OPTIONS}]).double()
    torch.manual_seed(301)
    old = _build([], cutoff=4.0, **OPTIONS).double()
    torch.testing.assert_close(new.state_dict(), old.state_dict(), atol=0, rtol=0)
    original = {key.replace("pre_sequence.3.edge_embed.", "embed.edge_embed."): value
                for key, value in old.state_dict().items()}
    assert "embed.edge_embed.weight" in original
    new.load_state_dict(original, strict=True)
    i, j = torch.where(~torch.eye(4, dtype=torch.bool))
    xyz = torch.tensor([[0., 0., 0.], [1.2, 0., 0.], [0., 2.2, 0.], [0., 0., 4.2]], dtype=torch.double)

    def step(model):
        out = model(dict(
            Ra=xyz.clone().requires_grad_(), idx_i=i, idx_j=j, Za=torch.tensor([1, 6, 8, 1]),
            batch_seg=torch.zeros(4, dtype=torch.long),
        ))
        grad = torch.autograd.grad(out["E"].sum() + out["Fa"].square().sum(), tuple(model.parameters()),
                                   allow_unused=True)
        return out["E"], out["Fa"], grad

    torch.testing.assert_close(step(new), step(old), atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="must match Core"):
        _build([{"name": "DPA3Radial", "params": OPTIONS}], e_rcut=6.0)
    with pytest.raises(ValueError, match="RangeSeparation cutoff_sr"):
        _build([{"name": "DPA3Radial", "params": OPTIONS}], cutoff=3.0)


def test_dpa3_sparse_exponential_force_loss_under_cpu_inductor():
    """Exercise a strict subset of the outer graph in the compiled coordinate VJP."""
    from enerzyme.models.presets import default_params
    from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules

    torch.manual_seed(142)
    params, layers = default_params("dpa3")
    radial = next(layer for layer in layers if layer["name"] == "DPA3Radial")
    radial["params"] = {**OPTIONS, "a_rcut": 3.0, "a_rcut_smth": 2.5, "switch": "exponential"}
    model = build("dpa3", layers, params).double()
    data = make_batch(random_molecules(817, [5, 4], density=0.06), torch.float32)

    def gradients(runner):
        out = forward(runner, data, torch.float64, train=True)
        loss = out["E"].square().sum() + out["Fa"].square().sum()
        params = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
        return out["E"], out["Fa"], params

    torch.compiler.reset()
    try:
        reference = gradients(model)
        torch.testing.assert_close(gradients(torch.compile(model)), reference, atol=1e-12, rtol=1e-9)
    finally:
        torch.compiler.reset()
