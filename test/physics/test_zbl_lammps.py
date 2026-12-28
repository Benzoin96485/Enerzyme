"""LAMMPS metal ZBL with the graph-radius polynomial used in NequIP."""

from copy import deepcopy

import pytest
import torch

from enerzyme.models.layers import StandardZBLRepulsionEnergyLayer


def _reference(z, r, i, j, radius=5., p=8):
    # NequIP 0.12.1 with its independently expanded polynomial window.
    a, b = z[i], z[j]
    q = (a**0.23 + b**0.23) * r / 0.46850
    phi = (0.02817 * (-0.20162 * q).exp() + 0.28022 * (-0.40290 * q).exp()
           + 0.50986 * (-0.94229 * q).exp() + 0.18175 * (-3.19980 * q).exp())
    x = r * (1 / radius)
    window = (1 - ((p + 1) * (p + 2) / 2) * x**p + p * (p + 2) * x**(p + 1)
              - (p * (p + 1) / 2) * x**(p + 2))
    env = (window * (x < 1)).to(z.dtype)
    edges = 7.1998225 * ((a * b) / r) * phi * env
    return edges.new_zeros(len(z)).index_add(0, i, edges)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_periodic_images_and_mixed_derivatives(dtype):
    layer = StandardZBLRepulsionEnergyLayer(flavor="lammps_metal", cutoff_sr=5., envelope_p=8).to(dtype)
    assert not layer.state_dict() and not list(layer.parameters())
    z = torch.tensor([8, 92, 1])
    i, j = torch.tensor([[0, 1, 0, 1, 1, 1], [1, 0, 1, 0, 1, 1]])
    shifts = torch.tensor([0, 0, -1, 1, -1, 1])
    pos = torch.tensor([[.1, .2, 0.], [1.4, .5, .1], [0., 0., 0.]], dtype=torch.double, requires_grad=True)
    box = torch.tensor([3.8, .5, .2], dtype=torch.double, requires_grad=True)

    def evaluate(reference):
        r = (pos[j] - pos[i] + shifts[:, None] * box).norm(dim=1)
        e = _reference(z.to(dtype), r, i, j) if reference else layer.get_E_zbl_a(z, r, i, j)
        assert e.dtype == torch.double and e[-1] == 0
        dp, db = torch.autograd.grad(e.sum(), (pos, box), create_graph=True)
        mixed, = torch.autograd.grad(dp[0, 1] + db[0], (box,))
        return e, dp, db, mixed

    for actual, expected in zip(evaluate(False), evaluate(True)):
        torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-12)


@pytest.mark.parametrize("p", [3, 8])
def test_compiled_cutoff_and_empty_support(p):
    layer = StandardZBLRepulsionEnergyLayer(flavor="lammps_metal", cutoff_sr=4., envelope_p=p).double()
    r = torch.tensor([1e-7, 2., 3.99999, 4., 4.5], dtype=torch.double, requires_grad=True)
    z = torch.ones(len(r), dtype=torch.long)
    i = torch.arange(len(z))
    f = torch.compile(layer.get_E_zbl_a, backend="eager", fullgraph=True)
    e = f(z, r, i, i)
    g, = torch.autograd.grad(e.sum(), r, create_graph=True)
    h, = torch.autograd.grad(g.sum(), r)
    torch.testing.assert_close(e[:2], _reference(z.double(), r, i, i, 4., p)[:2])
    assert e[0] > 7.e7 and g[0] < -7.e14  # no floor below 1e-6 Å
    assert e[2] > 0 and g[2] < 0
    for t in (e, g, h):
        assert not t[3:].any()
    empty = layer.get_E_zbl_a(z, r[:0], i[:0], i[:0])
    assert not empty.any() and not torch.autograd.grad(empty.sum(), r)[0].any()


def test_config_and_element_limits():
    for opts in ({}, {"cutoff_sr": 0}, {"cutoff_sr": float("inf")}, {"cutoff_sr": 5., "envelope_p": 2.3}):
        with pytest.raises(ValueError):
            StandardZBLRepulsionEnergyLayer(flavor="lammps_metal", **opts)
    layer = StandardZBLRepulsionEnergyLayer(flavor="lammps_metal", max_Za=8, cutoff_sr=5.)
    empty = torch.empty(0, dtype=torch.long)
    for bad in (0, 9):
        with pytest.raises((IndexError, RuntimeError)):
            layer.get_E_zbl_a(torch.tensor([bad]), empty.float(), empty, empty)


def test_named_allegro_stack_adds_repulsion_after_affine():
    from enerzyme.models.allegro.defaults import DEFAULT_LAYER_PARAMS
    from enerzyme.models.ff import build_model
    from enerzyme.models.mp.recipe import analyze_symmetry, require_gradient_consistency, require_symmetry

    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    layers[1]["params"]["polynomial_p"] = 8
    layers[-3]["params"].update(order="scale_then_shift",
                                scales={"Ea": {"values": 2., "learnable": False}},
                                shifts={"Ea": {"values": -3., "learnable": False}})
    layers.insert(-2, {"name": "StandardZBLRepulsionEnergy", "params": {"flavor": "lammps_metal", "envelope_p": 8}})
    model = build_model("allegro", layer_params=layers, build_params={"block_backend": "recipe"}, verbose=0).double().eval()
    with torch.no_grad():
        for param in model.post_sequence[0].parameters():
            param.zero_()
    report = analyze_symmetry(model)
    require_symmetry(report, "E(3)", "permutation")
    require_gradient_consistency(report)
    key = "post_sequence[3].E_zbl_a"
    assert report["values"][key]["literal"] == {"window": "radial", "cutoff": 5., "exponent": 8}
    assert report["derivatives"]["coordinate_activity"][key] == "tracked"
    z = torch.tensor([8, 14])
    i, j = torch.tensor([[0, 1], [1, 0]])
    pos = torch.tensor([[0., 0., 0.], [1., 0., 0.]], dtype=torch.double, requires_grad=True)
    out = model(dict(Ra=pos, Za=z, idx_i=i, idx_j=j, batch_seg=torch.zeros_like(z)))
    ea = _reference(z.double(), (pos[j] - pos[i]).norm(dim=1), i, j) - 3.
    torch.testing.assert_close(out["Ea"], ea)
    torch.testing.assert_close(out["E"], ea.sum().view(1))
    torch.testing.assert_close(out["Fa"], -torch.autograd.grad(ea.sum(), pos)[0])
