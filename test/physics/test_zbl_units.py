import pytest
import torch
from ase.units import Bohr, Hartree

from enerzyme.models.layers.radial_window import RadialWindowLayer
from enerzyme.models.layers.reduce import EnergyReduceLayer
from enerzyme.models.layers.screened_zbl import ScreenedZBLRepulsionEnergyLayer, StandardZBLRepulsionEnergyLayer


@pytest.mark.parametrize("layer_type", [ScreenedZBLRepulsionEnergyLayer, StandardZBLRepulsionEnergyLayer])
@pytest.mark.parametrize("bohr_in_r", [1.0, Bohr / 10])
def test_covalent_zbl_energy_and_force_are_unit_invariant_after_loading(layer_type, bohr_in_r):
    ref = layer_type(Bohr_in_R=Bohr, Hartree_in_E=Hartree).double()
    layer = layer_type(Bohr_in_R=bohr_in_r, Hartree_in_E=1.0).double()
    # Existing state dicts store ASE radii in Å, including custom radii.
    layer.load_state_dict(ref.state_dict(), strict=True)
    z = torch.tensor([1, 1])
    i, j = torch.tensor([0, 1]), torch.tensor([1, 0])

    def evaluate(net, r):
        d = r.expand(2)
        energy = net.get_E_zbl_a(z, d, i, j).sum()
        force, = torch.autograd.grad(-energy, r)
        return energy, force

    for r in (0.5, 0.7):  # both sides of the H–H covalent cutoff
        distance = torch.tensor(r, dtype=torch.float64, requires_grad=True)
        e_ref, f_ref = evaluate(ref, distance)
        e, f = evaluate(layer, distance * (bohr_in_r / Bohr))
        assert (e_ref.item() > 0) == (r < 0.62)
        torch.testing.assert_close(e * Hartree, e_ref)
        torch.testing.assert_close(f * Hartree * (bohr_in_r / Bohr), f_ref)


def test_geodite_radial_attenuation_uses_same_covalent_length_unit():
    ref = RadialWindowLayer(cutoff_sr=5, attenuation="covalent").double()
    net = RadialWindowLayer(cutoff_sr=5 / Bohr, Bohr_in_R=1, attenuation="covalent").double()
    net.load_state_dict(ref.state_dict(), strict=True)
    distance = torch.tensor([0.5, 1.2], dtype=torch.float64)
    basis = torch.ones(2, 1, dtype=torch.float64)
    args = (torch.tensor([6, 8]), torch.tensor([0, 1]), torch.tensor([1, 0]))
    torch.testing.assert_close(net.get_rbf(basis, distance / Bohr, *args),
                               ref.get_rbf(basis, distance, *args))


@pytest.mark.parametrize("heads", [2, 3])
@pytest.mark.parametrize("shared_readout", [False, True])
def test_shared_atomic_energy_is_added_to_each_ensemble_member(heads, shared_readout):
    # Three atoms in two molecules; head count three used to broadcast silently.
    scalar = torch.tensor([1., 3., 8.], requires_grad=True)
    members = torch.arange(3 * heads).reshape(3, heads)
    ea, zbl = (scalar, members) if shared_readout else (members, scalar)
    out = EnergyReduceLayer()({"Ea": ea, "E_zbl_a": zbl, "Za": torch.tensor([1, 6, 8]),
                               "batch_seg": torch.tensor([0, 0, 1]), "N": [2, 1]})
    expected = members + scalar[:, None]
    torch.testing.assert_close(out["Ea"], expected)
    torch.testing.assert_close(out["E"], torch.stack((expected[:2].sum(0), expected[2])))
    torch.testing.assert_close(torch.autograd.grad(out["E"].sum(), scalar)[0],
                               torch.full_like(scalar, heads))
