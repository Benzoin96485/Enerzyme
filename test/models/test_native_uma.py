"""Native structure routing and conservative FP32 / packed UMA edge inference."""
import json
import os
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from enerzyme.models.mp.nn.linear_experts import LinearExperts


def test_shared_bias_expert_mixture():
    weights = torch.arange(24.).reshape(2, 3, 4)
    linear = LinearExperts(weights, torch.ones(3))
    x, coefficients = torch.arange(4.), torch.tensor([0.2, 0.85])
    expected = sum(c * F.linear(x, w) for c, w in zip(coefficients, weights)) + 1
    torch.testing.assert_close(linear(x, coefficients), expected)


def test_streamed_esen_energy_and_coordinate_vjp():
    from enerzyme._execution import execution
    from enerzyme.models.esen.uma_edges import PackedConvolution
    from enerzyme.models.presets.uma import uma_omol

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        model = uma_omol(tile_edges=10_000).eval().requires_grad_(False)
        x = torch.randn(5, 3, requires_grad=True)
        condition = torch.randn(128)
    numbers = torch.tensor([1, 6, 1, 8, 1])
    i, j = torch.triu_indices(5, 5, offset=1)
    src, dst = torch.cat((i, j)), torch.cat((j, i))

    def evaluate():
        energy = model.get_output(Za=numbers, Q=0, condition=condition, idx_i_sr=dst,
                                  idx_j_sr=src, vij_sr=x[src] - x[dst])["Ea"].sum()
        return energy.detach(), torch.autograd.grad(energy, x)[0]

    reference = evaluate()
    for block in model.blocks:
        block.module.packed_plan = PackedConvolution(block.module.edge_wise, torch.float32)
    model.embed.packed = True
    model.embed.tile_edges = 5
    for observed, expected in zip(evaluate(), reference):
        torch.testing.assert_close(observed, expected, rtol=3e-5, atol=1e-6)
    with execution(deterministic=True):
        streamed = evaluate()
        # A model packed before the request must still avoid fused scatter.
        model.embed.element_types = torch.arange(10)
        model.embed.num_types = 10
        for block in model.blocks:
            block.module.packed_plan.table = object()
        torch.testing.assert_close(evaluate(), streamed, rtol=0, atol=0)


@pytest.mark.skipif("ENERZYME_UMA_CHECKPOINT" not in os.environ, reason="requires the public UMA checkpoint")
def test_release_matches_fairchem_omol():
    from ase import Atoms
    import numpy as np
    from enerzyme.tasks.pretrained import pretrained_calculator

    calc = pretrained_calculator("uma-s-1p2p1", os.environ["ENERZYME_UMA_CHECKPOINT"], device="cpu")
    fixtures = json.loads((Path(__file__).resolve().parents[1] / "fixtures/uma_omol_reference.json").read_text())
    # Reference fixtures come from fairchem ecd9463, OMol, full FP32.
    # Reuse one calculator to exercise rerouting between molecules.
    for frame in fixtures:
        atoms = Atoms(numbers=frame["z"], positions=frame["r"])
        atoms.info.update(charge=frame["charge"], multiplicity=frame["multiplicity"])
        atoms.calc = calc
        assert atoms.get_potential_energy() == pytest.approx(frame["e"], abs=2e-5, rel=0)
        np.testing.assert_allclose(atoms.get_forces(), frame["f"], rtol=1e-5, atol=8e-6)

    # This release predicts isolated atoms through the same model.
    atom = Atoms("He", positions=[[0., 0., 0.]])
    atom.calc = calc
    assert atom.get_potential_energy() == pytest.approx(-78.82042503283247, abs=2e-5, rel=0)
    np.testing.assert_array_equal(atom.get_forces(), np.zeros((1, 3)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA edge kernels")
def test_hopper_coordinate_kernels():
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("validated on Hopper")

    from enerzyme.models.esen.uma_edges import PackedConvolution, _FusedEdges, _StreamEdges
    from enerzyme.models.esen.uma_radial import radial_table
    from enerzyme.models.presets.uma import uma_omol

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(434)
        core = uma_omol().cuda().requires_grad_(False)
        plan = PackedConvolution(core.blocks[0].module.edge_wise, torch.float16)
        rows, nodes = 37, 11
        elements = torch.tensor([1], device="cuda")
        plan.table = torch._neg_view(-radial_table(plan.radial, core.embed, elements))
        src, dst = torch.randint(nodes, (2, rows), device="cuda")
        pair = torch.zeros_like(src)
        x = torch.randn(nodes, 9, 128, device="cuda").requires_grad_()
        w = (torch.randn(rows, 9, 9, device="cuda") * 0.3).requires_grad_()
        radius = (torch.rand(rows, device="cuda") * 6).requires_grad_()
        envelope = torch.rand(rows, device="cuda").requires_grad_()
        grad = torch._neg_view(torch.randn_like(x) * 0.1)
    args = (x, w, radius, envelope)

    exact_inputs = torch.cat((core.embed.basis(radius), core.embed.source(elements).expand(rows, -1),
                              core.embed.target(elements).expand(rows, -1)), -1)
    eager = _StreamEdges.apply(x, w, exact_inputs, envelope, src, dst, plan, 17)
    fused = _FusedEdges.apply(*args, pair, src, dst, plan, 17)
    reference = (eager, *torch.autograd.grad(eager, args, grad))
    observed = (fused, *torch.autograd.grad(fused, args, grad))
    for value, expected in zip(observed, reference):
        torch.testing.assert_close(value, expected, atol=1e-3, rtol=0.035)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA edge-degree kernel")
def test_hopper_degree_embedding_and_coordinate_gradients():
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("validated on Hopper")
    from enerzyme.models.esen.uma_degree import DegreeScatter

    # The degree embedding rotates only the m=0 row of each degree.
    mask = torch.zeros(9, 9, device="cuda")
    for degree in range(3):
        mask[degree, degree**2:(degree + 1)**2] = 1
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(61)
        rows, nodes, intervals = 13, 5, 7
        dst = torch.randint(nodes, (rows,), device="cuda")
        pair = torch.randint(2, (rows,), device="cuda")
        table = torch.randn(2, intervals, 4, 384, device="cuda")
        rotation = torch.randn(rows, 9, 9, device="cuda").requires_grad_()
        envelope = torch.rand(rows, device="cuda").requires_grad_()
        radius = (torch.rand(rows, device="cuda") * 6).requires_grad_()
        grad = torch.randn(nodes, 9, 128, device="cuda")
    selected_rows = torch._neg_view(rotation * mask)
    coord = radius * (intervals / 6)
    knot = coord.long().clamp(0, intervals - 1)
    t = (coord - knot)[:, None]
    a, b, c, d = table[pair, knot].unbind(1)
    radial = (a + t * (b + t * (c + t * d))).view(rows, 3, 128)
    messages = selected_rows[:, :3].transpose(1, 2) @ radial
    expected = torch.zeros_like(grad).index_add(0, dst, messages * (envelope[:, None, None] / 5))
    fused = DegreeScatter.apply(selected_rows, envelope, dst, radius, pair, table, nodes)
    args = (rotation, envelope, radius)
    reference = (expected, *torch.autograd.grad(expected, args, grad, retain_graph=True))
    observed = (fused, *torch.autograd.grad(fused, args, grad))
    for value, exact in zip(observed, reference):
        torch.testing.assert_close(value, exact, atol=5e-5, rtol=5e-5)
