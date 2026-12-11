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


    # Force the saved-activation VJP with learned radial interpolation on CPU.
    from enerzyme.models.esen.uma_radial import radial_table
    elements = numbers.unique()
    model.embed.element_types = torch.zeros(100, dtype=torch.long)
    model.embed.element_types[elements] = torch.arange(len(elements))
    model.embed.num_types = len(elements)
    for block in model.blocks:
        plan = block.module.packed_plan
        plan.table = radial_table(plan.radial, model.embed, elements)
    for observed, expected in zip(evaluate(), reference):
        torch.testing.assert_close(observed, expected, rtol=3e-5, atol=4e-6)


@pytest.mark.skipif("ENERZYME_UMA_CHECKPOINT" not in os.environ, reason="requires the public UMA checkpoint")
def test_release_matches_fairchem_omol():
    from ase import Atoms
    import numpy as np
    from enerzyme.tasks.pretrained import pretrained_calculator

    calc = pretrained_calculator("uma-s-1p2p1", os.environ["ENERZYME_UMA_CHECKPOINT"], device="cpu")
    fixtures = json.loads(Path(__file__).with_name("uma_omol_reference.json").read_text())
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
