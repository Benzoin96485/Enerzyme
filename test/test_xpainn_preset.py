"""The optional xPaiNN preset uses the same learned operators as XequiNet."""
import pytest
import torch
from torch_geometric.data import Data

from enerzyme.models.ff import build_model
from enerzyme.models.mp.core import ComposableCore
from enerzyme.models.presets import default_params


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "fullgraph"])
@pytest.mark.parametrize("periodic", [False, True], ids=["molecule", "periodic"])
def test_xpainn_upstream_energy_forces_and_force_loss(dtype, compiled, periodic):
    upstream = pytest.importorskip("xequinet.nn.model")
    from xequinet.utils.config import NetConfig

    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        params, layers = default_params("xpainn")
        options = next(layer["params"] for layer in layers if layer["name"] == "Core")
        torch.manual_seed(71)
        expected = upstream.XPaiNN(NetConfig(cutoff=params["cutoff_sr"], **options)).train()
        torch.manual_seed(71)
        actual = build_model("xpainn", layers, params, verbose=0).train()
        assert isinstance(actual, ComposableCore) and len(actual.blocks) == options["action_blocks"]
        z = torch.tensor([1, 6, 8, 7, 1])
        batch = torch.tensor([0, 0, 0, 1, 1])
        i, j = torch.where((batch[:, None] == batch) & ~torch.eye(5, dtype=torch.bool))
        pos = torch.randn(5, 3, requires_grad=True)
        data = Data(at_no=z, pos=pos, batch=batch, edge_index=torch.stack((i, j)))
        inputs = dict(Za=z, Ra=pos, batch_seg=batch, idx_i=i, idx_j=j, N=[3, 2])
        if periodic:
            offsets = pos.new_zeros((i.numel(), 3))
            offsets[:, 0] = (i - j).sign() * 2.3
            data.shifts = inputs["offsets"] = offsets
        e, f = expected(data)
        runner = torch.compile(actual, backend="eager", fullgraph=True) if compiled else actual
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
            out = runner(inputs)
        torch.testing.assert_close(out["E"], e.squeeze(-1))
        torch.testing.assert_close(out["Fa"], f)
        def loss(en, fo):
            return en.square().sum() + fo.square().sum()

        pairs = [(expected.embed, actual.embed.embedding), (expected.out, actual.head.output)]
        for message, update, block in zip(expected.message, expected.update, actual.blocks):
            pairs.extend([(message, block.message), (update, block.update)])
        reference_inputs = [pos]
        actual_inputs = [pos]
        for source, target in pairs:
            reference = dict(source.named_parameters())
            weights = dict(target.named_parameters())
            assert weights.keys() == reference.keys()
            reference_inputs.extend(reference.values())
            actual_inputs.extend(weights[name] for name in reference)
        assert len(actual_inputs) == 1 + len(list(actual.parameters()))
        expected_grads = torch.autograd.grad(loss(e, f), reference_inputs)
        actual_grads = torch.autograd.grad(loss(out["E"], out["Fa"]), actual_inputs)
        for gradient, reference in zip(actual_grads, expected_grads):
            torch.testing.assert_close(gradient, reference)
    finally:
        torch.set_default_dtype(previous)


def test_xpainn_generated_contractions_feed_the_output():
    pytest.importorskip("xequinet.nn.model")
    params, layers = default_params("xpainn")
    core = build_model("xpainn", layers, params, verbose=0)
    contractions = [
        node for kernel in core.modules() if isinstance(kernel, torch.fx.GraphModule)
        for node in kernel.graph.nodes if node.op == "call_function" and node.target is torch.einsum
    ]
    assert all(node.users for node in contractions)


def test_xpainn_legacy_pipeline_and_checkpoint():
    pytest.importorskip("xequinet.nn.model")
    from enerzyme.models.layers import ForceLayer, XPaiNNEmbeddingLayer

    params, layers = default_params("xpainn")
    old = [l for l in layers if l["name"] not in ("XPaiNNEmbedding", "Force")]
    model = build_model("xpainn", old, params, verbose=0)
    assert isinstance(model.pre_sequence[-1], XPaiNNEmbeddingLayer)
    assert model.embed.embedding is model.pre_sequence[-1].embedding
    assert isinstance(model.post_sequence[-1], ForceLayer)
    old_state = {k.replace("pre_sequence.2.embedding.", "embed.embedding."): v for k, v in model.state_dict().items()}
    assert any(k.startswith("embed.embedding.") for k in old_state)
    explicit = build_model("xpainn", layers, params, verbose=0)
    explicit.load_state_dict(old_state, strict=True)
    torch.testing.assert_close(explicit.state_dict(), model.state_dict(), atol=0, rtol=0)


@pytest.mark.parametrize("periodic", [False, True])
def test_xpainn_md_tiles_preserve_supplied_edges_and_forces(periodic):
    pytest.importorskip("xequinet.nn.xpainn")
    from enerzyme.models.layers.gradient import molecular_dynamics_output
    from enerzyme.models.presets.xpainn import _md_atomic_energies

    torch.manual_seed(75)
    model = build_model("xpainn", verbose=0).double().eval()
    # Include a far edge (the cosine envelope is periodic beyond its cutoff)
    # and a receiver with no neighbors, in an intentionally unsorted edge list.
    pos = torch.tensor([[0., 0., 0.], [1.4, .2, .1], [7.3, -.2, .5], [15., 0., 0.]],
                       dtype=torch.float64, requires_grad=True)
    i = torch.tensor([2, 0, 1, 0, 1, 2])
    j = torch.tensor([1, 1, 2, 2, 0, 0])
    inputs = dict(Ra=pos, Za=torch.tensor([1, 6, 8, 7]), N=[4], batch_seg=torch.zeros(4, dtype=torch.long),
                  idx_i=i, idx_j=j)
    if periodic:
        inputs["offsets"] = torch.stack(((i - j).sign() * 2.3, .1 * (i - j), .2 * (j - i)), dim=-1).double()
    ref = model(inputs)
    fast = molecular_dynamics_output(model, inputs, mean_forces=True)
    atomic = _md_atomic_energies(model, inputs, tile_size=2)
    tiled_force = -torch.autograd.grad(atomic.sum(), pos)[0]
    assert not fast["Fa"].requires_grad
    for e, f in [(fast["E"], fast["Fa"]), (atomic.sum().view(1), tiled_force)]:
        torch.testing.assert_close(e, ref["E"], atol=1e-11, rtol=1e-10)
        torch.testing.assert_close(f, ref["Fa"], atol=1e-11, rtol=1e-10)
    with model.head.output.register_forward_hook(lambda *unused: None):
        assert model.ase_energy_forces(inputs) is None


@pytest.mark.parametrize("share_geometry", [True, False])
def test_full_graph_moments_match_explicit_messages_and_forces(share_geometry):
    pytest.importorskip("xequinet.nn.xpainn")
    from enerzyme.models.xpainn.md import full_graph_atomic_energies

    torch.manual_seed(295)
    model = build_model("xpainn", verbose=0).double().eval()
    # Biases form a separate radial channel; defaults initialize them to zero.
    with torch.no_grad():
        for block in model.blocks:
            block.message.rbf_lin.bias.normal_(std=.1)
    pos = torch.randn(11, 3, dtype=torch.float64).mul_(3).requires_grad_()
    idx_i, idx_j = torch.where(~torch.eye(len(pos), dtype=torch.bool))
    inputs = dict(Ra=pos, Za=torch.tensor([1, 6, 8, 7, 6, 1, 8, 6, 1, 1, 7]),
                  N=[len(pos)], batch_seg=torch.zeros(len(pos), dtype=torch.long), idx_i=idx_i, idx_j=idx_j)
    reference = model(inputs)
    energies = full_graph_atomic_energies(model, inputs, rows=4, share_geometry=share_geometry)
    force = -torch.autograd.grad(energies.sum(), pos)[0]
    torch.testing.assert_close(energies.sum().reshape(1), reference["E"], atol=1e-11, rtol=1e-10)
    torch.testing.assert_close(force, reference["Fa"], atol=1e-11, rtol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA MD dispatch")
def test_ase_xpainn_uses_dense_messages_only_for_a_complete_molecule(monkeypatch):
    pytest.importorskip("xequinet.nn.xpainn")
    from ase import Atoms
    from enerzyme.models.xpainn import md
    from enerzyme.tasks.calculator import ASECalculator

    params, layers = default_params("xpainn")
    spec = next(layer["params"] for layer in layers if layer["name"] == "Core")
    spec.update(node_dim=8, edge_irreps="4x0e + 2x1o", hidden_dim=8,
                hidden_irreps="4x0e + 2x1o", action_blocks=2)
    model = build_model("xpainn", layers, params, verbose=0).double().cuda().eval()
    positions = torch.randn(128, 3, generator=torch.Generator().manual_seed(49), dtype=torch.float64) * 3
    atoms = Atoms(numbers=[6] * len(positions), positions=positions.numpy())
    calls = []
    original = md.full_graph_atomic_energies

    def capture(*args, **kwargs):
        calls.append(len(args[1]["Ra"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(md, "full_graph_atomic_energies", capture)
    for kind in ("full", "cutoff"):
        calc = ASECalculator(model=model, device=torch.device("cuda"), dtype=torch.float64,
                             neighbor_list_type=kind, neighbor_list_cutoff=5.0 if kind == "cutoff" else None)
        calc.freeze_inference_weights()
        calc.calculate(atoms, properties=["energy", "forces"])
        reference = model(calc._prepare_input(atoms))
        torch.testing.assert_close(torch.as_tensor(calc.results["forces"]),
                                   reference["Fa"].detach().cpu() * calc.E_conversion_factor)
    assert calls == [128]
