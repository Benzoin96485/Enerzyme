from copy import deepcopy

import pytest
import torch

from enerzyme.models.ff import get_ff_core, build_model
from enerzyme.models.layers.electrostatics import ElectrostaticEnergyLayer
from enerzyme.models.layers.response import DerivativePolarizabilityLayer
from enerzyme.models.mp.core import ComposableCore
from enerzyme.tasks.md_pairs import MolecularNeighborList, molecular_pair_cutoff


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_verlet_skin_tracks_displacement_and_edge_order(device):
    positions = torch.tensor([[0., 0, 0], [1.15, 0, 0], [2.5, 0, 0]], device=device)
    neighbors = MolecularNeighborList(1.0, 0.4)
    first = neighbors(positions)
    assert list(zip(first[0].tolist(), first[1].tolist())) == [(0, 1), (1, 0), (1, 2), (2, 1)]
    positions[1, 0] -= 0.16
    assert neighbors(positions) is first
    positions[2, 0] = 0.50
    new = neighbors(positions)
    assert new is not first
    assert new[0].numel() == 6
    assert neighbors(positions[:0])[0].numel() == 0
    assert neighbors(positions[:1])[0].numel() == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("ensemble", [False, True])
def test_dense_tail_matches_explicit_pairs_and_charge_derivatives(device, dtype, ensemble):
    # Includes a coincident pair (finite shielded interaction), a pair at the
    # shielding boundary, and far pairs omitted from the MD neighbor list.
    xyz = torch.tensor([[0, 0, 0], [0, 0, 0], [3., 0, 0], [-5, 2, 0]], dtype=dtype, device=device)
    xyz.requires_grad_()
    q = torch.linspace(-1, 1, 12 if ensemble else 4, dtype=dtype, device=device)
    q = q.view(4, 3) if ensemble else q
    q.requires_grad_()
    layer = ElectrostaticEnergyLayer(cutoff_sr=4., flavor="SpookyNet").eval()
    scale = torch.arange(1, q.numel() + 1, dtype=dtype, device=device).reshape_as(q)

    def evaluate(limit, md):
        i, j = MolecularNeighborList(limit)(xyz)
        d = torch.nn.functional.pairwise_distance(xyz[i], xyz[j], eps=1e-15)
        energy = layer.get_E_ele_a(d, q, i, j, xyz, md)
        dr, dq = torch.autograd.grad((energy * scale).sum(), (xyz, q))
        return energy, dr, dq

    tol = 1e-11 if dtype == torch.float64 else 5e-5
    torch.testing.assert_close(evaluate(4., True), evaluate(20., False), atol=tol, rtol=tol)


@pytest.mark.parametrize("architecture", ["PaiNN", "SpookyNet", "PhysNet"])
def test_molecular_pair_plan_depends_on_actual_consumers(architecture):
    _, build, layers = get_ff_core(architecture)
    # SpookyNet and PhysNet can be configured with an unbounded dispersion
    # term. Only use the compact graph once that consumer is removed.
    layers = [layer for layer in deepcopy(layers) if not layer["name"].startswith("Grimme")]
    model = build_model(architecture, layers, build, verbose=0).eval()
    assert molecular_pair_cutoff(model) == build["cutoff_sr"]
    for layer in model.post_sequence:
        if type(layer) is ElectrostaticEnergyLayer:
            layer.cutoff_lr = 6.
            assert molecular_pair_cutoff(model) is None
            layer.cutoff_lr = None
    model.post_sequence.append(torch.nn.Identity())
    assert molecular_pair_cutoff(model) is None


def test_molecular_pair_plan_retains_dispersion():
    _, build, layers = get_ff_core("SpookyNet")
    model = build_model("SpookyNet", deepcopy(layers), build, verbose=0).eval()
    assert molecular_pair_cutoff(model) is None


def test_plan_rejects_custom_core_response_head_and_remapped_pairs():
    _, build, layers = get_ff_core("PhysNet")
    layers = [layer for layer in deepcopy(layers) if not layer["name"].startswith("Grimme")]
    model = build_model("PhysNet", layers, build, verbose=0).eval()
    assert molecular_pair_cutoff(model) == build["cutoff_sr"]

    class UsesExplicitPairs(ComposableCore):
        def forward(self, inputs):
            out = super().forward(inputs)
            out["E"] = out["E"] + inputs["idx_i"].numel()
            return out

    model.__class__ = UsesExplicitPairs
    assert molecular_pair_cutoff(model) is None
    model.__class__ = ComposableCore
    model.post_sequence.append(DerivativePolarizabilityLayer(dim_embedding=build["dim_embedding"]))
    assert molecular_pair_cutoff(model) is None
    del model.post_sequence[-1]
    electrostatic = next(layer for layer in model.post_sequence if type(layer) is ElectrostaticEnergyLayer)
    electrostatic.reset_field_name(Qa="other_charges")
    assert molecular_pair_cutoff(model) is None


@pytest.mark.parametrize("device", DEVICES)
def test_coulomb_tail_multiple_blocks_and_tf32_policy(device):
    from enerzyme.models.layers.molecular_coulomb import MolecularCoulombTail

    n = 515
    r = torch.zeros(n, 3, device=device, requires_grad=True)
    with torch.no_grad():
        r[:, 0] = 1.5 * torch.arange(n, device=device)
    q = torch.linspace(-1, 1, 2*n, device=device).reshape(2, n).T.requires_grad_()
    assert not q.is_contiguous()
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        out = MolecularCoulombTail.apply(r, q, 1.25)
        inv = torch.cdist(r.double(), r.double(), compute_mode="donot_use_mm_for_euclid_dist")
        kernel = inv.clamp_min(1.25).reciprocal().masked_fill(inv < 1.25, 0)
        expected = (kernel @ q.double()).float()
        for a, b in zip((out, *torch.autograd.grad(out.square().sum(), (r, q))),
                        (expected, *torch.autograd.grad(expected.square().sum(), (r, q)))):
            torch.testing.assert_close(a, b, atol=8e-5, rtol=3e-5)
    finally:
        torch.set_float32_matmul_precision(old)
