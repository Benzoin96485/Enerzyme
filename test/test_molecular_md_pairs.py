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


@pytest.mark.parametrize("architecture", ["PaiNN", "SpookyNet", "PhysNet", "SchNet"])
def test_molecular_pair_plan_depends_on_actual_consumers(architecture):
    _, build, layers = get_ff_core(architecture)
    model = build_model(architecture, deepcopy(layers), build, verbose=0).eval()
    assert molecular_pair_cutoff(model) == build["cutoff_sr"]
    for layer in model.post_sequence:
        if type(layer) is ElectrostaticEnergyLayer:
            layer.cutoff_lr = 6.
            assert molecular_pair_cutoff(model) is None
            layer.cutoff_lr = None
    model.post_sequence.append(torch.nn.Identity())
    assert molecular_pair_cutoff(model) is None


def test_molecular_pair_plan_retains_explicit_edges_for_legacy_dispersion():
    _, build, layers = get_ff_core("SpookyNet")
    model = build_model("SpookyNet", deepcopy(layers), build, verbose=0).eval()
    dispersion = next(layer for layer in model.post_sequence if "_md_dense_dispersion" in layer._input_fields)
    dispersion._input_fields.remove("_md_dense_dispersion")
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
def test_coulomb_tail_multiple_blocks_and_tf32_policy(device, monkeypatch):
    from enerzyme.models.layers.molecular_coulomb import MolecularCoulombTail

    monkeypatch.setattr("enerzyme.models.layers.molecular_coulomb.molecular_block_rows", lambda _: 127)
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


def test_cuda_pair_workspace_respects_free_memory(monkeypatch):
    from enerzyme.models.layers.molecular_blocks import molecular_block_rows

    class Coordinates:
        is_cuda = True
        device = torch.device("cuda")

        def __len__(self):
            return 6000

    for free, expected in [(8 << 30, 699), (128 << 20, 43), (1024, 1)]:
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, 8 << 30))
        assert molecular_block_rows(Coordinates()) == expected


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("architecture", ["SpookyNet", "PhysNet"])
def test_ase_dispersion_uses_sparse_local_edges_and_matches_full_forces(architecture, dtype, device):
    from ase import Atoms
    from ase.units import Hartree
    from enerzyme.tasks.calculator import ASECalculator

    _, build, layers = get_ff_core(architecture)
    torch.manual_seed(47)
    model = build_model(architecture, deepcopy(layers),
                        dict(build, dim_embedding=8, num_rbf=4, cutoff_sr=3.0), verbose=0).to(device=device, dtype=dtype).eval()
    # Exercise coordinate-dependent predicted charges as well as the independent
    # coordination-number and radial contributions to dispersion forces.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight.add_(torch.randn_like(module.weight) * 0.02)
    options = dict(model=model, dtype=dtype, device=torch.device(device), Hartree_in_E=Hartree)
    fast = ASECalculator(**options, neighbor_list_skin=0.6)
    reference = ASECalculator(**options, neighbor_list_type="full_pairs")
    fast.freeze_inference_weights()
    atoms = Atoms("HCNO", positions=[[0., 0., 0.], [1.2, 0., 0.], [2., 1., 0.], [6., 0., 0.]])
    atoms.info.update(charge=0., spin=1)
    for x in (6., 5.9, 4.1):
        atoms.positions[-1, 0] = x
        local = fast._prepare_input(atoms)
        assert local["_md_dense_dispersion"]
        if x > 5:
            assert local["idx_i"].numel() < len(atoms) * (len(atoms) - 1)
        for calculator in (reference, fast):
            calculator.calculate(atoms, properties=["energy", "forces"])
        for field in ("energy", "forces"):
            torch.testing.assert_close(torch.as_tensor(fast.results[field]),
                                       torch.as_tensor(reference.results[field]),
                                       atol=2e-5 if dtype == torch.float32 else 1e-10,
                                       rtol=2e-5 if dtype == torch.float32 else 1e-10)


@pytest.mark.parametrize("architecture", ["so3lr", "so3lr_efa"])
def test_finite_electrostatics_and_dispersion_share_longest_radius(architecture):
    from ase import Atoms
    from enerzyme.models.layers import TSQDODispersionEnergyLayer
    from enerzyme.tasks.calculator import ASECalculator

    torch.manual_seed(85)
    model = build_model(architecture, verbose=0).double().eval()
    dispersion = next(layer for layer in model.post_sequence if type(layer) is TSQDODispersionEnergyLayer)
    electrostatic = next(layer for layer in model.post_sequence if type(layer) is ElectrostaticEnergyLayer)
    assert molecular_pair_cutoff(model) == 12.0
    for cutoff in (None, float("inf"), 0):
        dispersion.cutoff_lr = cutoff
        assert molecular_pair_cutoff(model) is None
    dispersion.cutoff_lr = 13.
    dispersion.cutoff_lr_damping = -1.
    assert molecular_pair_cutoff(model) is None
    dispersion.cutoff_lr_damping = 2.
    assert molecular_pair_cutoff(model) == 13.
    electrostatic.cutoff_lr = None
    assert molecular_pair_cutoff(model) is None
    electrostatic.cutoff_lr = 12.

    atoms = Atoms("HCNOH", positions=[[0, 0, 0], [1.2, .1, 0], [2., 1, .4],
                                      [8.9, -.3, .1], [13.15, .1, .1]])
    atoms.info.update(charge=0, spin=1)
    options = dict(model=model, dtype=torch.float64, device=torch.device("cpu"), Hartree_in_E=27.211386245988)
    local = ASECalculator(**options, neighbor_list_skin=.6)
    full = ASECalculator(**options, neighbor_list_type="full_pairs")
    local.freeze_inference_weights()
    for x in (13.15, 12.95, 21.):
        atoms.positions[-1, 0] = x
        for calc in (local, full):
            calc.calculate(atoms, properties=["energy", "forces"])
        if x == 21.:
            assert local._prepare_input(atoms)["idx_i"].numel() < len(atoms) * (len(atoms) - 1)
        for field in ("energy", "forces"):
            torch.testing.assert_close(torch.as_tensor(local.results[field]), torch.as_tensor(full.results[field]),
                                       atol=2e-10, rtol=1e-10)


def test_internal_graph_keeps_its_own_topology_and_unbounded_coulomb():
    from ase import Atoms
    from enerzyme.tasks.calculator import ASECalculator

    torch.manual_seed(79)
    model = build_model("allscaip", verbose=0).double().eval()
    assert molecular_pair_cutoff(model) == 5.0
    with torch.no_grad():
        from enerzyme.models.layers import SimpleReadout
        readout = next(layer for layer in model.post_sequence if type(layer) is SimpleReadout)
        readout.head.output.weight.normal_(std=.03)
    atoms = Atoms("HCNOH", positions=[[0., 0., 0.], [1.2, .1, 0.], [2., 1., 0.],
                                      [3.9, 1., .1], [11., .4, .3]])
    atoms.info.update(charge=0., spin=1)
    opts = dict(model=model, dtype=torch.float64, device=torch.device("cpu"), Hartree_in_E=1.)
    local = ASECalculator(**opts, neighbor_list_skin=.6)
    full = ASECalculator(**opts, neighbor_list_type="full_pairs")
    assert local._prepare_input(atoms)["idx_i"].numel() < len(atoms) * (len(atoms) - 1)
    for calc in (local, full):
        calc.calculate(atoms, properties=["energy", "forces"])
    assert abs(full.results["forces"]).max() > 1e-6
    for field in ("energy", "forces"):
        torch.testing.assert_close(torch.as_tensor(local.results[field]), torch.as_tensor(full.results[field]),
                                   rtol=1e-10, atol=1e-11)
