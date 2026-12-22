"""Energy operands, discrete routing and first coordinate derivatives."""

import pytest
import torch
from torch import nn

from enerzyme.models import layers as L
from enerzyme.models.ff import build_model
from enerzyme.models.mp.equivariant.so2.paths import SO2_TP_givenl2
from enerzyme.models.mp.nonlocal_.fragment_graph import fragment_geometry, select_fragment_topology
from enerzyme.models.mp.nonlocal_.neighbors import packed_neighbors
from enerzyme.models.mp.recipe import analyze_symmetry, require_gradient_consistency, require_symmetry
from enerzyme.models.mp.recipe.neighbors import _normalize, _sum


def _model(name):
    return build_model(name, build_params={"block_backend": "recipe"}, verbose=0).eval()


def test_bound_fragment_guard_rechecks_the_live_assignment():
    model = _model("e2former_lsr")
    model.blocks[model._force_topology_block].min_nodes += 1
    with pytest.raises(ValueError, match="fragment assignment"):
        require_gradient_consistency(analyze_symmetry(model))


@pytest.mark.parametrize("name", [
    "so3lr", "facto", "geodite", "tace", "efa", "so3lr_efa", "e2former", "e2former_lsr",
    "e2former_v3", "e2former_v3_flash", "visnet_lsrm",
])
def test_coordinates_and_independent_symmetry_obligations(name):
    report = analyze_symmetry(_model(name))
    require_gradient_consistency(report)
    ad = report["derivatives"]
    states = ad["coordinate_activity"]
    assert len(states) == ad["energy_inputs_checked"]
    assert states["input.Ra"] == states[report["outputs"]["E"]["inputs"][0]] == "tracked"
    assert states["input.Za"] == "fixed"
    assert ad["continuity"]["status"] == "unknown"
    values = report["values"]
    if name in ("efa", "so3lr_efa"):
        assert ad["force_equivariance"]["rotation"] == "violated"
    if name.startswith("so3lr"):
        for op, state in (("ChargeSpinEmbeddingLayer", "fixed"), ("GatherAtomEmbedding", "fixed"),
                          ("HirshfeldReadout", "tracked"), ("TSQDODispersionEnergyLayer", "tracked")):
            assert {states[k] for k in states if values[k]["operation"] == op} == {state}
    if name in ("e2former", "e2former_lsr"):
        assert states["topology.neighbors"] == "discrete"
        for key in ("neighbor_mask", "neighbor_source", "neighbor_vector", "neighbor_rbf"):
            item = f"0.seed.input.{key}"
            assert "topology.neighbors" in values[item]["inputs"]
            assert states[item] == ("discrete" if key in ("neighbor_mask", "neighbor_source") else "tracked")
        assert report["outputs"]["E"]["checks"]["permutation"] == "conditional"
    if name in ("e2former_v3", "e2former_v3_flash"):
        assert states["topology.roles"] == "discrete"
        assert any(states[k] == "tracked" for k in states if values[k]["operation"] == "write_bank")
    if name in ("e2former_lsr", "visnet_lsrm"):
        assert states["topology.fragments"] == "discrete"
        geometry = [k for k in states if values[k]["rule"] == "fragment" and values[k]["operation"] == "input"
                    and states[k] == "tracked"]
        assert geometry
        for k in geometry:
            assert {"topology.fragments", "input.Ra", "input.batch_seg"} <= set(values[k]["inputs"])
            if name == "visnet_lsrm":
                assert "input.Za" in values[k]["inputs"]
        if name == "e2former_lsr":
            assert states["topology.fragment_neighbors"] == "discrete"
        else:
            assert any(values[k]["operation"] == "vector_norm" for k in ad["continuity"]["sites"])


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_axial_linear_extension_requires_canonical_coefficients(backend):
    model = build_model("e2former_v2", build_params={"block_backend": backend}, verbose=0).eval()
    report = analyze_symmetry(model, assume_spherical_activation=True)
    require_gradient_consistency(report)
    require_symmetry(report, "SE(3)")
    with pytest.raises(ValueError, match="distance tie"):
        require_symmetry(report, "permutation")
    table = next(m for m in model.modules() if type(m) is SO2_TP_givenl2)
    table.CG_weight[0] += .1
    with pytest.raises(ValueError, match="canonical axial"):
        require_gradient_consistency(analyze_symmetry(model))


def test_tie_at_the_cap_can_change_physical_sources_and_masked_slots_have_zero_response():
    src = torch.tensor([1, 2])
    dst = torch.zeros_like(src)
    dist = torch.ones(2)
    def choose(sources):
        return packed_neighbors(sources, dst, dist, 1, 3)[2][0, 0]
    assert choose(src) != choose(src.flip(0))

    valid = torch.tensor([[True, False, True], [False, False, False]])
    logits = torch.tensor([[1., 4., 2., 3., 4., 5.]], dtype=torch.double).T.requires_grad_()
    x = torch.arange(6, dtype=torch.double).reshape(-1, 1).requires_grad_()
    y = _sum(_normalize(logits, valid) * x, valid)
    ref = torch.softmax(logits[[0, 2]], 0)
    torch.testing.assert_close(y[0], 2 * ref[1])
    assert y[1].item() == 0
    dz, dx = torch.autograd.grad(y.sum(), (logits, x))
    assert not dx[~valid.flatten()].any() and not dz[~valid.flatten()].any()
    torch.testing.assert_close(dx[[0, 2]], ref)
    torch.testing.assert_close(dz[[0, 2]], ref * (x[[0, 2]] - y[0]))


def test_cached_membership_keeps_the_weighted_centers_live():
    x = torch.tensor([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]], dtype=torch.double, requires_grad=True)
    args = (torch.zeros(3, dtype=torch.long), "precomputed", "atomic_number",
            torch.tensor([1, 3, 6]), torch.tensor([0, 0, 1]), 1, 0, 4.)
    topology = select_fragment_topology(x, *args)
    for prepared in (None, topology):
        ids, atoms, fragments, r, _ = fragment_geometry(x, *args, prepared=prepared)
        # Distance from atom 2 to the center of atoms 0 and 1.
        selected = (atoms == 2) & (fragments == ids[0])
        grad, = torch.autograd.grad(r[selected].sum(), x)
        torch.testing.assert_close(grad[:, 0], x.new_tensor([-.25, -.75, 1.]))


@pytest.mark.parametrize("kind", ["internal", "external", "screened", "standard", "missing"])
def test_live_zbl_window(kind):
    model = _model("painn")
    if kind in ("screened", "standard"):
        cls = L.ScreenedZBLRepulsionEnergyLayer if kind == "screened" else L.StandardZBLRepulsionEnergyLayer
        layer = cls()
    else:
        opts = dict(cutoff_fn="polynomial", cutoff_sr=5.) if kind != "missing" else {}
        layer = L.ZBLRepulsionEnergyLayer(switch_off=1.5, **opts)
        if kind != "external":
            layer.reset_field_name(cutoff_values_sr="absent")
    model.post_sequence.insert(1, layer)
    report = analyze_symmetry(model)
    if kind == "missing":
        with pytest.raises(ValueError, match="binding"):
            require_gradient_consistency(report)
        return
    require_symmetry(report, "E(3)", "permutation")
    require_gradient_consistency(report)
    item = "post_sequence[1].E_zbl_a"
    assert report["derivatives"]["coordinate_activity"][item] == "tracked"
    node = report["values"][item]
    assert node["literal"]["window"] == {"internal": "radial", "external": "input"}.get(kind, "covalent")
    assert any(k.endswith(".cutoff_values_sr") for k in node["inputs"]) == (kind == "external")


@pytest.mark.parametrize("kind", ["charge", "pair", "switch"])
def test_unreviewed_replacement_cannot_inherit_a_contract(kind):
    model = _model("so3lr")
    if kind == "charge":
        layer = next(m for m in model.pre_sequence if type(m) is L.ChargeSpinEmbeddingLayer)
        layer.mlp[0] = nn.Softmax(dim=0)
    elif kind == "pair":
        layer = next(m for m in model.post_sequence if type(m) is L.TSQDODispersionEnergyLayer)
        layer._pair_energy = lambda r, *args: r.detach()
    else:
        layer = next(m for m in model.post_sequence if type(m) is L.ZBLRepulsionEnergyLayer)
        layer._switch = lambda r, *args: r.detach()
    report = analyze_symmetry(model)
    assert report["derivatives"]["gradient_consistency"] == "unknown"
    assert type(layer).__name__ in {d["operation"] for d in report["derivatives"]["diagnostics"]}
