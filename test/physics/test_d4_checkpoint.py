"""The D4 reference coefficients are derived from the checkpoint's charge scale."""

import pytest
import torch
from torch import nn

from enerzyme.models.layers.dispersion import GrimmeD4EnergyLayer
from ..fixtures.spookynet.modules.d4_dispersion_energy import D4DispersionEnergy


def _values(layer, top=8):
    z = torch.tensor([1, 6, 7, top])
    x = layer.refh.new_tensor([[0., 0., 0.], [1.1, .1, 0.], [3.1, .4, .2], [5.2, 1.2, 0.]],
                              requires_grad=True)
    q = x.new_tensor([.1, .2, -.1, -.2])
    strain = x.new_zeros(3, 3, requires_grad=True)
    r = x + x @ strain
    i, j = torch.where(~torch.eye(len(z), dtype=torch.bool))
    d = (r[i] - r[j]).norm(dim=-1)
    if isinstance(layer, D4DispersionEnergy):
        e = layer(len(z), z, q, d, i, j)[0]
    else:
        e = layer.get_E_disp_a(z, q, d, i, j)
    dx, ds, dq = torch.autograd.grad(e.sum(), (x, strain, layer._scaleq))
    return e, -dx, ds, dq


@pytest.mark.parametrize("assign", [False, True])
def test_d4_restores_loaded_charge_scale_and_reference_data(assign):
    ref = D4DispersionEnergy(Zmax=24).to(torch.float32 if assign else torch.double)
    target = GrimmeD4EnergyLayer(max_Za=23, Hartree_in_E=2 * ref.convert2eV,
                                 Bohr_in_R=1 / ref.convert2Bohr).double().eval()
    with torch.no_grad():
        ref._scaleq.add_(.1)
        ref.alphaiw[6].mul_(1.01)
    ref._compute_refc6()  # SpookyNet does this after load_from.
    state = nn.ModuleList([ref]).state_dict()
    assert "0.refc6" not in state
    nn.ModuleList([target]).load_state_dict(state, assign=assign)
    assert target.refc6.dtype == ref.refc6.dtype
    assert torch.equal(target.refc6, target.refc6.permute(1, 0, 3, 2))
    tolerance = dict(atol=3e-7, rtol=2e-5) if assign else dict(atol=1e-13, rtol=1e-11)
    torch.testing.assert_close(_values(target), _values(ref), **tolerance)


@pytest.mark.parametrize("evaluate", [False, True])
def test_d4_uninterrupted_and_resumed_after_optimizer_step(evaluate):
    layer = GrimmeD4EnergyLayer(max_Za=8).double()
    opt = torch.optim.SGD([layer._scaleq], lr=100.)
    layer._scaleq.grad = _values(layer)[-1]
    previous = layer.refc6
    opt.step()
    if evaluate:
        layer.eval()  # No intervening training forward.
    resumed = GrimmeD4EnergyLayer(max_Za=8).double().train(not evaluate)
    resumed.load_state_dict(layer.state_dict())
    expected = _values(resumed)
    torch.testing.assert_close(_values(layer), expected, atol=0, rtol=0)
    assert not torch.equal(layer.refc6, previous)
    cached = layer.refc6
    _values(layer)
    assert layer.refc6 is cached


@pytest.mark.parametrize("dense", [False, True])
def test_editing_an_evaluated_charge_scale_updates_both_pair_paths(dense):
    layer = GrimmeD4EnergyLayer(max_Za=8).double().eval()
    z = torch.tensor([8, 1, 1])
    x = torch.tensor([[0., 0., 0.], [.95, .2, 0.], [-.23, .9, 0.]], dtype=torch.double)
    q = x.new_tensor([-.6, .3, .3])
    i, j = torch.where(~torch.eye(3, dtype=torch.bool))
    d = (x[i] - x[j]).norm(dim=-1)

    def energy(dense):
        return layer.get_E_disp_a(z, q, d, i, j, x, dense)

    with torch.no_grad():
        before = energy(dense)
        layer._scaleq.add_(.1)
        changed = energy(dense)
        assert not torch.equal(before, changed)
        layer._compute_refc6()
        torch.testing.assert_close(changed, energy(False), rtol=1.e-12, atol=1.e-14)


def test_reference_table_edits_and_program_overrides():
    from enerzyme.models.mp.recipe.residual_symmetry import layer_contract

    layer = GrimmeD4EnergyLayer(max_Za=8).double().eval()
    old = layer.refc6
    saved_energy = _values(layer)[0]
    layer.alphaiw[6].mul_(1.07)
    updated = _values(layer)
    assert layer.refc6 is not old
    assert not torch.equal(saved_energy, updated[0])
    layer._compute_refc6()
    torch.testing.assert_close(updated, _values(layer), atol=0, rtol=0)
    assert layer_contract(layer)
    layer._refresh_refc6 = lambda: old
    assert not layer_contract(layer)


def test_d4_forward_and_reverse_charge_scale_derivatives_agree():
    layer = GrimmeD4EnergyLayer(max_Za=8).double()
    batch = dict(Za=torch.tensor([6, 8]), Qa=torch.tensor([.1, -.1], dtype=torch.double),
                 Dij_lr=torch.tensor([1.3, 1.3], dtype=torch.double),
                 idx_i=torch.tensor([0, 1]), idx_j=torch.tensor([1, 0]))

    def energy(scale):
        result = torch.func.functional_call(layer, {"_scaleq": scale}, (batch,))
        return result["E_disp_a"].sum()

    scale = layer._scaleq
    _, forward = torch.func.jvp(energy, (scale,), (torch.ones_like(scale),))
    torch.testing.assert_close(forward, torch.func.grad(energy)(scale), atol=1e-13, rtol=1e-11)


def test_d4_atomic_limit_includes_last_element_and_all_quadrature_nodes():
    small = GrimmeD4EnergyLayer(max_Za=8).double().eval()
    full = GrimmeD4EnergyLayer(max_Za=86).double().eval()
    torch.testing.assert_close(_values(small), _values(full))
    assert all(torch.isfinite(item).all() for item in _values(full, top=86))


def test_d4_extends_only_complete_legacy_species_tables():
    # max_Za=24 used to store 24 rows, omitting Z=24.
    old = GrimmeD4EnergyLayer(max_Za=23)
    target = GrimmeD4EnergyLayer(max_Za=24)
    saved = old.state_dict()
    with pytest.raises(RuntimeError, match="size mismatch"):
        target.load_state_dict(saved)  # A current checkpoint with a different limit.
    saved._metadata[""]["version"] = 1
    last = target.rcov[-1].clone()
    target.rcov[-1] = 0
    saved["rcov"][1] += .1
    target.load_state_dict(saved)
    torch.testing.assert_close(target.rcov[:-1], saved["rcov"])
    torch.testing.assert_close(target.rcov[-1], last)
    saved["rcov"] = saved["rcov"][:-1]
    with pytest.raises(RuntimeError, match="size mismatch"):
        target.load_state_dict(saved)
