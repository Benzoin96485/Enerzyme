"""Paper equations, topology, mixed derivatives and sparse execution for E2Former-V3."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from enerzyme.models.e2former.roles import padded_neighbors, partition_atoms
from enerzyme.models.ff import build_model
from enerzyme.models.mp.basis.envelope import CUTOFF_REGISTER
from enerzyme.models.mp.nn.radial_mlp import PairRadialMLP
from enerzyme.models.presets import default_params
from enerzyme.tasks.batch import _decorate_batch_input


STANDARD = "e2former_v3"
FLASH = "e2former_v3_flash"


def model_for(name=FLASH, **params):
    config, layers = default_params(name)
    config.update(dim_embedding=12, num_rbf=12, channels=16, light_channels=8, radial_hidden=12,
                  num_attn_heads=4, light_attn_heads=2, attn_scalar_head=4)
    config.update(params)
    return build_model(name, layers, config, verbose=0).double()


def molecule(shift=0.):
    # Both a solute oxygen and a water oxygen. Hydrogen rows are interleaved.
    return dict(Za=np.array([1, 6, 8, 1, 8, 1]), hoh_o_mask=np.array([0, 0, 1, 0, 0, 0]),
                Ra=np.array([[0., 0., 0.], [1., .1, .2], [2., 1.6, .3], [2.2, 2.5, .3],
                             [1., -.9, .3], [2.7, 1.3, .8]]) + shift, N=6, Q=0., S=0.)


def water(shift=0.):
    return dict(Za=np.array([8, 1, 1]), hoh_o_mask=np.array([1, 0, 0]),
                Ra=np.array([[0., 0., 0.], [.95, .02, 0.], [-.25, .94, .02]]) + shift,
                N=3, Q=0., S=0.)


def batch(*mols, device="cpu", dtype=torch.float64):
    return _decorate_batch_input([(m, None) for m in mols], dtype=dtype, device=torch.device(device))[0]


def test_fixed_topology():
    z = torch.tensor([8, 1, 6, 8])
    mask = torch.tensor([1, 0, 0, 0])
    high, low, restore = partition_atoms(z, True, mask)
    assert high.tolist() == [2, 3] and low.tolist() == [0, 1]
    torch.testing.assert_close(torch.cat((high, low))[restore], torch.arange(4))
    assert partition_atoms(z, False, mask)[1].tolist() == [1]
    with pytest.raises(ValueError, match="hoh_o_mask"):
        model_for()(batch({k: v for k, v in water().items() if k != "hoh_o_mask"}))
    for invalid in (mask[:1], torch.ones_like(z), 2 * mask):
        with pytest.raises(ValueError, match="hoh_o_mask"):
            partition_atoms(z, True, invalid)


def test_cutoff_and_pair_factorization():
    x = torch.tensor([0., .1, .8, .999, 1., 1.1], dtype=torch.double, requires_grad=True)
    u = CUTOFF_REGISTER["polynomial_p5"](x, 1.)
    expected = (1 - 21 * x**5 + 35 * x**6 - 15 * x**7).clamp(0, 1)
    torch.testing.assert_close(u, expected, atol=1e-14, rtol=1e-12)
    du, = torch.autograd.grad(u.sum(), x, create_graph=True)
    ddu, = torch.autograd.grad(du.sum(), x)
    assert du[-2] == ddu[-2] == 0
    mlp = PairRadialMLP(4, 3, 6, 5).double()
    r, nodes = torch.randn(4, 4, dtype=torch.double), torch.randn(3, 3, dtype=torch.double)
    i, j = torch.tensor([1, 0, 2, 0]), torch.tensor([2, 1, 0, 2])
    weights = torch.cat([mlp.radial.weight, mlp.receiver.weight, mlp.sender.weight], 1)
    joined = torch.cat([r, nodes[i], nodes[j]], 1)
    torch.testing.assert_close(mlp(r, nodes, nodes, i, j),
                               mlp.net(torch.nn.functional.linear(joined, weights, mlp.radial.bias)))


@pytest.mark.parametrize("name", [STANDARD, FLASH])
def test_example_matches_paper(name):
    path = Path(__file__).resolve().parents[1] / "enerzyme" / "config" / f"{name}_layers_example.yaml"
    spec = yaml.safe_load(path.read_text())["Modelhub"]["internal_FFs"]["FF01"]
    model = build_model(spec["architecture"], spec["layers"], spec["build_params"], verbose=0)
    assert model.role_widths == ((256, 32) if name == FLASH else (256, 256))
    assert model.pre_sequence[1].cutoff_sr == (5. if name == FLASH else 6.)
    assert [b.role for b in model.blocks] == (["A2H", "A2H", "A2L"] if name == FLASH else ["A2H", "H2A"]) * 2
    assert not ({"E", "Fa", "Ea"} & model._output_fields)


@pytest.mark.parametrize("name", [STANDARD, FLASH])
def test_masks_schedule_readout_and_batch(name):
    torch.manual_seed(1)
    model = model_for(name).eval()
    states = []
    for block in model.blocks:
        block.register_forward_hook(lambda module, args, out: states.append((module.role, args[0], out)))
    data = batch(molecule(), water())
    result = model(data)
    assert torch.equal(data["hoh_o_mask"], torch.tensor([0, 0, 1, 0, 0, 0, 1, 0, 0]))
    nh = 2 if name == FLASH else 4
    assert result["high_sphere_feature"].shape == (nh, 9, 16)
    assert result["low_sphere_feature"].shape == (9 - nh, 9, model.role_widths[1])
    for role, before, after in states:
        graph = before.edge[role]
        if role == "A2H":
            assert before.equi[1] is after.equi[1]
            assert graph.query_atoms.numel() == nh
        elif role == "A2L":
            assert before.equi[0] is after.equi[0]
            assert graph.query_atoms.numel() == 9 - nh
        else:
            assert graph.query_atoms.numel() == 9
            assert graph.source_atoms.numel() == nh
            assert (data["Za"][graph.source_atoms] != 1).all()
    singles = [model(batch(mol)) for mol in (molecule(), water())]
    for key in ("E", "Ea", "Fa", "atom_feature"):
        torch.testing.assert_close(result[key], torch.cat([x[key] for x in singles]), atol=1e-10, rtol=1e-9)
    torch.testing.assert_close(result["E"].sum(), result["Ea"].sum())
    assert result["Fa"].norm() > 0


@pytest.mark.parametrize("name", [STANDARD, FLASH])
def test_paper_attention_and_padded_backend(name):
    torch.manual_seed(9)
    model = model_for(name)
    data = model.pre_sequence(batch(molecule()))
    state = model.embed(data, model.context(data))
    block = model.blocks[0]
    graph = state.edge["A2H"]
    target, source = block._banks(*state.equi, graph)
    att = block.attention
    nodes = data["atom_embedding"]
    edge = att.radial(graph.rbf, nodes[graph.query_atoms], nodes[graph.source_atoms], graph.i, graph.j)
    q = att.query(target).reshape(-1, att.heads, att.head_dim)
    k = att.key(source).reshape(-1, att.heads, att.head_dim)
    dot = (q[graph.i] * k[graph.j]).sum(-1) / att.head_dim**.5
    if name == FLASH:
        g, eta = edge.chunk(2, -1)
        weight = torch.nn.functional.softplus(g * dot) * eta * graph.cutoff
    else:
        dots = att.dot(target)[graph.i, :, 0] * graph.sh
        s = torch.stack([dots[:, l**2:(l+1)**2].sum(1) for l in range(3)], 1)
        numerator = (att.direction(s) * edge * dot).exp() * graph.cutoff
        weight = torch.stack([row / (1e-3 + numerator[graph.i == i].sum(0))
                              for row, i in zip(numerator, graph.i)])
    v = att.value(source)[graph.j].unflatten(-1, (att.heads, -1))
    values = weight[:, None, :, None] * v
    expected = att.out(torch.stack([values[graph.i == i].sum(0) for i in range(len(target))]).flatten(2))
    padded = graph._replace(neighbors=padded_neighbors(graph.i, graph.j, len(target)))
    for edges in (graph, padded):
        torch.testing.assert_close(att(target, source, nodes, edges), expected, atol=1e-12, rtol=1e-10)


def test_flash_skips_empty_streams_and_handles_isolation():
    model = model_for().eval()
    calls = []
    for block in model.blocks:
        block.attention.register_forward_hook(lambda *args: calls.append(1))
    out = model(batch(water()))
    assert len(calls) == 2 and out["high_atom_feature"].size(0) == 0
    calls.clear()
    solute = dict(water(), Za=np.array([6, 7, 8]), hoh_o_mask=np.zeros(3))
    model(batch(solute))
    assert len(calls) == 4
    single = dict(water(), N=1)
    out = model(batch(single))
    assert torch.isfinite(out["E"]).all() and torch.all(out["Fa"] == 0)


def derivatives(model, data):
    model.zero_grad(set_to_none=True)
    out = model(data)
    loss = out["Fa"].square().sum() + out["E"].sum()
    loss.backward()
    grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    return out["Ea"].detach(), out["Fa"].detach(), grads


@pytest.mark.parametrize("name", [STANDARD, FLASH])
def test_union_preserves_periodic_images_and_second_derivatives(name):
    torch.manual_seed(71)
    model = model_for(name)
    # Two images of the same low-resolution sender. Unreachable hydrogens
    # should be omitted from K/V but still contribute energy and forces.
    data = batch(molecule(), dict(water(), Za=np.ones(3), hoh_o_mask=np.zeros(3)))
    i, j = data["idx_i"], data["idx_j"]
    data["idx_i"] = torch.cat((i, torch.tensor([1, 0])))
    data["idx_j"] = torch.cat((j, torch.tensor([0, 1])))
    data["offsets"] = torch.zeros(len(i) + 2, 3, dtype=torch.float64)
    data["offsets"][-2:, 0] = torch.tensor([4., -4.])
    banks = []
    model.blocks[0].attention.key.register_forward_pre_hook(lambda m, args: banks.append(len(args[0])))
    active = derivatives(model, data)
    model.embed.union_ratio = 0
    full = derivatives(model, data)
    assert banks == [6, 9]
    torch.testing.assert_close(active, full, atol=1e-10, rtol=1e-9)
    assert all(torch.isfinite(t).all() for t in active[2].values())
    if name == FLASH:
        for idx in (0, 2):
            assert active[2][f"blocks.{idx}.cross.weight"].norm() > 0


@pytest.mark.parametrize("kind", ["full", "cutoff"])
def test_ase_static_mask_and_cache(kind):
    from ase import Atoms
    from ase.units import Hartree
    from enerzyme.tasks.calculator import ASECalculator

    model = model_for().eval()
    sample = molecule()
    atoms = Atoms(numbers=sample["Za"], positions=sample["Ra"], info={"spin": 1})
    atoms.new_array("hoh_o_mask", sample["hoh_o_mask"].copy())
    atoms.calc = ASECalculator(model=model, device=torch.device("cpu"), dtype=torch.float64,
                               neighbor_list_type=kind, neighbor_list_cutoff=5., Hartree_in_E=Hartree)
    for flag in (1, 0):
        atoms.arrays["hoh_o_mask"][2] = flag
        sample["hoh_o_mask"][2] = flag
        expected = model(batch(sample))
        np.testing.assert_allclose(atoms.get_forces(), expected["Fa"].detach(), atol=1e-10)
        np.testing.assert_allclose(atoms.get_potential_energy(), expected["E"].item(), atol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("name", [STANDARD, FLASH])
def test_triton_mixed_gradients(name):
    pytest.importorskip("triton")
    torch.manual_seed(17)
    model = model_for(name).float().cuda()
    data = batch(molecule(), water(), device="cuda", dtype=torch.float32)
    for training in (False, True):
        model.train(training)
        model.embed.use_triton = True
        actual = derivatives(model, data) if training else model(data)["Fa"]
        model.embed.use_triton = False
        expected = derivatives(model, data) if training else model(data)["Fa"]
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-4)
