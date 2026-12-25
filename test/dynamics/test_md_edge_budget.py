"""The low-memory simulation option preserves forces, complete receiver neighborhoods and hooks."""
from copy import deepcopy

import numpy as np
import pytest
import torch
from ase import Atoms, units

from enerzyme.models.ff import build_model, get_ff_core
from enerzyme.tasks.calculator import ASECalculator


@pytest.mark.parametrize("arch", ["mace_polar", "so3lr"])
def test_md_edge_limit_frozen_calculator(arch, monkeypatch):
    from enerzyme.models.mace import interaction as mace
    from enerzyme.models.so3krates import interaction as so3

    torch.manual_seed(56)
    _, params, layers = get_ff_core(arch)
    m = build_model(arch, deepcopy(layers), deepcopy(params), verbose=0).double().eval()
    atoms = Atoms(numbers=[8, 1, 1, 1, 6, 7, 1, 11],
                  positions=np.random.default_rng(45).normal(size=(8, 3)))
    calc = ASECalculator(model=m, device=torch.device("cpu"), dtype=torch.float64,
                         neighbor_list_type="cutoff", neighbor_list_cutoff=params.get("cutoff_lr", params["cutoff_sr"]),
                         Hartree_in_E=units.Hartree, md_edge_limit=7)
    atoms.calc = calc
    module = mace if arch == "mace_polar" else so3
    run_tiles = module.receiver_tiles
    tile_sizes = []

    def observed(*args, edge_limit):
        tile_sizes.append(edge_limit)
        return run_tiles(*args, edge_limit=edge_limit)

    monkeypatch.setattr(module, "receiver_tiles", observed)

    def evaluate():
        calc.reset()
        calc.calculate(atoms, properties=["energy", "forces", "charges"])
        return atoms.get_potential_energy(), atoms.get_forces(), atoms.get_charges()

    baseline = evaluate()
    assert not tile_sizes  # caller still owns trainable weights
    calc.freeze_inference_weights()
    result = evaluate()
    assert tile_sizes == [7] * (2 if arch == "mace_polar" else 3)
    for expected, actual in zip(baseline, result):
        np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-9)
    tile_sizes.clear()
    with m.register_forward_hook(lambda *args: None):
        evaluate()
    assert not tile_sizes


@pytest.mark.parametrize("irreps", ["4x0e", "4x0e+4x1o"])
def test_scalar_field_matches_full_projection_only_for_scalar_nodes(monkeypatch, irreps):
    from enerzyme.models.mace.polar import PolarFieldLayer
    from enerzyme.models.layers import gto_electrostatics as gto

    # Exercise the same site projection and VJP on CPU.
    monkeypatch.setattr(gto, "md_cuda_enabled", lambda _: True)
    torch.manual_seed(13)
    layer = PolarFieldLayer(8, feature_irreps=irreps, num_output_blocks=1,
                            include_feature_self_interaction=True, energy_scale=0.8).double().eval()
    layer.requires_grad_(False)
    n = 66
    pos = torch.randn(n, 3, dtype=torch.float64, requires_grad=True)
    features = torch.randn(n, layer.node_width, 1, dtype=pos.dtype)
    z = torch.ones(n, dtype=torch.long)
    batch = torch.arange(n) // 36
    flags = []
    project = gto.GaussianPotentialFeatures.md_features

    def observe(self, *args, **kwargs):
        flags.append(kwargs.get("scalar_only", False))
        return project(self, *args, **kwargs)

    monkeypatch.setattr(gto.GaussianPotentialFeatures, "md_features", observe)
    def evaluate():
        data = layer.get_output(features, z, pos, batch)
        energy = data["E_nonlocal_a"] + data["E_coulomb_a"]
        return energy, torch.autograd.grad(energy.sum(), pos)[0], data["spin_multipole"]

    layer.scalar_md = False
    expected = evaluate()
    assert flags and not any(flags)
    flags.clear()
    layer.scalar_md = True
    for actual, reference in zip(evaluate(), expected):
        torch.testing.assert_close(actual, reference, rtol=1e-10, atol=1e-10)
    assert flags == [irreps == "4x0e"] * (len(layer.updates) + 1)


@pytest.mark.parametrize("edge_format", ["sparse", "ordered_sparse"])
def test_tiled_so3lr_pair_terms_keep_periodic_images_and_atomic_gradients(edge_format):
    from enerzyme.models.layers.dispersion.ts_qdo import TSQDODispersionEnergyLayer
    from enerzyme.models.layers.electrostatics import ElectrostaticEnergyLayer
    from enerzyme.models.mp.nn.md_kernels import md_inference_kernels

    options = dict(cutoff_lr=12., neighborlist_format_lr=edge_format, Hartree_in_E=units.Hartree)
    electrostatic = ElectrostaticEnergyLayer(flavor="SO3LR", **options).double()
    dispersion = TSQDODispersionEnergyLayer(cutoff_lr_damping=2., **options).double()
    z = torch.tensor([1, 8, 11])
    pos = torch.tensor([0.1, 1.5, 2.3], dtype=torch.float64, requires_grad=True)
    q = torch.tensor([0.3, -0.8, 0.5], dtype=pos.dtype, requires_grad=True)
    h = torch.tensor([0., 0.8, 1.1], dtype=pos.dtype, requires_grad=True)
    # Repeated atom pairs belong to different periodic images, including a self-image.
    i = torch.tensor([0, 0, 1, 2, 2])
    j = torch.tensor([1, 1, 2, 0, 2])
    offsets = pos.new_tensor([0., 5., -5., 10., 5.])
    if edge_format == "sparse":
        i, j, offsets = torch.cat((i, j)), torch.cat((j, i)), torch.cat((offsets, -offsets))
    w = pos.new_tensor([0.3, -1.7, 1.2])

    def evaluate(limit):
        with md_inference_kernels(enabled=False, edge_limit=limit):
            r = (pos[i] - pos[j] + offsets).abs()
            ec = electrostatic.get_E_ele_a(r, q, i, j)
            ed = dispersion.get_E_disp_a(z, h, r, i, j)
            return (ec, ed, *torch.autograd.grad((ec*w + ed*w.roll(1)).sum(), (pos, q, h)))

    for tiled, direct in zip(evaluate(2), evaluate(0)):
        torch.testing.assert_close(tiled, direct, rtol=1e-13, atol=1e-13)
