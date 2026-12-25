"""Product-rule witnesses for directed graphs, symmetric products and polar fields."""

import pytest
import torch
from e3nn import o3

from enerzyme.models import layers as L
from enerzyme.models.gemnet.layers import (
    BasisDownProjection, BilinearAggregate, pack_triplet_angles, project_shared_basis,
)
from enerzyme.models.mp.equivariant.e3nn.symmetric_contraction import SymmetricContraction
from enerzyme.models.mp.recipe import analyze_symmetry, require_gradient_consistency, require_symmetry
from enerzyme.models.mp.recipe.directional import _contract
from ..certification.test_model_symmetry import _batch, _forward, _model


@pytest.mark.parametrize("name", ["gemnet", "gemnet-q", "gemnet-oc"])
def test_view_geometry_is_live_and_selection_is_discrete(name):
    model = _model(name, "recipe")
    report = analyze_symmetry(model)
    require_gradient_consistency(report)
    ad, values = report["derivatives"], report["values"]
    state = ad["coordinate_activity"]
    main = "topology.views.main"
    assert state[main] == "discrete"
    assert main in ad["continuity"]["sites"]
    assert ad["force_equivariance"]["rotation"] == ("conditional" if name == "gemnet-oc" else "certified")
    for key in state:
        node = values[key]
        if node["operation"] != "input" or node["rule"] != "views":
            continue
        sources = node["inputs"]
        assert any(s.startswith("topology.views.") for s in sources)
        if key.endswith("_rbf"):
            assert state[key] == "tracked" and values[sources[0]]["rule"] == "radial"
        elif key.endswith(("_angular", "_zonal")):
            assert sources[0].endswith(".vij_sr") and state[key] == "tracked"
            if "quad_" in key:
                assert set(sources[1:]) == {main, "topology.views.bridge"}
        else:
            assert state[key] == "discrete" and all(state[s] == "discrete" for s in sources)
    if name == "gemnet-q":
        layer = next(m for m in model.pre_sequence if getattr(m, "field", None) == "central_rbf")
        layer.basis.cutoff *= .5
        with pytest.raises(ValueError, match="strict bridge cutoff"):
            require_gradient_consistency(analyze_symmetry(model))
    if name == "gemnet":
        model.head.readouts[-1].scale.scale = torch.ones(1, 1)
        with pytest.raises(ValueError, match="frozen scalar"):
            require_gradient_consistency(analyze_symmetry(model))


def _compare_responses(expected, result, variables):
    torch.testing.assert_close(result, expected)
    upstream = torch.randn_like(expected)
    ref = torch.autograd.grad(expected, variables, upstream, retain_graph=True)
    actual = torch.autograd.grad(result, variables, upstream, retain_graph=True)
    for a, b in zip(actual, ref, strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("shared", [True, False])
def test_angular_product_all_responses_including_packed_rows(shared):
    torch.manual_seed(8)
    basis, product = BasisDownProjection(3, 4, 2).double(), BilinearAggregate(5, 2, 6).double()
    receiver = torch.tensor([0, 0, 0, 1])
    target, other = torch.tensor([0, 1, 0, 2]), torch.tensor([1, 0, 2, 1])
    csr = torch.tensor([3, 1]), torch.tensor([0, 3]), torch.arange(4)
    r = torch.randn(4, 1 if shared else 3, 4, dtype=torch.double, requires_grad=True)
    angle = torch.randn(4, 3, dtype=torch.double, requires_grad=True)
    x = torch.randn(4, 5, dtype=torch.double, requires_grad=True)
    expanded = r.expand(-1, 3, -1)
    terms = torch.einsum("ts,tl,tln,lni,sio->to", x[other], angle, expanded[target], basis.weight, product.weight)
    ref = x.new_zeros(4, 6).index_add(0, target, terms)
    radial = project_shared_basis(basis, r[:, 0]) if shared else basis(r).flatten(1)
    out = _contract(product, x[other], angle, radial, target, 3)
    variables = x, angle, r, basis.weight, product.weight
    _compare_responses(ref, out, variables)
    packed = pack_triplet_angles(angle, target, other, receiver, csr)
    assert packed is not None
    dense = product(x, other, target, angle, radial.view(4, 2, 3), 4, packed=packed)
    _compare_responses(ref, dense, variables)
    assert not _contract(product, x[:0], angle[:0], radial, target[:0], 3).any()


@pytest.mark.parametrize("backend", ["native", "recipe", "inline"])
def test_symmetric_products_need_every_canonical_degree(backend):
    model = _model("mace", backend)
    report = analyze_symmetry(model)
    require_gradient_consistency(report)
    require_symmetry(report, "E(3)", "permutation")
    product = next(m for m in model.modules() if type(m) is SymmetricContraction)
    table = product.contractions[-1].U_tensors(1)
    table.view(-1)[0] += 1e-6
    corrupt = analyze_symmetry(model)
    with pytest.raises(ValueError, match="canonical coupling"):
        require_gradient_consistency(corrupt)
    with pytest.raises(ValueError, match="canonical coupling"):
        require_symmetry(corrupt, "rotation")


def test_symmetric_cubic_every_factor_and_continuous_conditioning():
    torch.manual_seed(9)
    product = SymmetricContraction(o3.Irreps("2x0e+2x1o"), o3.Irreps("2x0e"), 3, num_elements=3).double()
    part, = product.contractions
    x = torch.randn(4, 2, 4, dtype=torch.double, requires_grad=True)
    species = torch.tensor([0, 2, 1, 2])
    attr = torch.nn.functional.one_hot(species, 3).double().requires_grad_()
    weights = (*reversed(part.weights), part.weights_max)
    terms = []
    for degree, weight in enumerate(weights, 1):
        axes = "ijk"[:degree]
        eq = ",".join([axes + "p", "epc", "ne", *("nc" + a for a in axes)]) + "->nc"
        terms.append(torch.einsum(eq, part.U_tensors(degree), weight, attr, *([x] * degree)))
    expected = sum(terms)
    _compare_responses(expected, product(x, attr), (x, attr, *weights))
    _compare_responses(expected, product(x, attr, species), (x, *weights))


def _polar(model):
    return next(m for m in model.post_sequence if type(m) is L.PolarFieldLayer)


def test_polar_finite_updates_and_readout_dependencies():
    model = _model("mace_polar", "recipe").eval()
    layer = _polar(model)
    assert layer.electrostatics_backend == "analytic"
    layer.electrostatics_backend = "displaced"
    assert layer.num_update == 2
    for published in (False, True):
        layer.published_s_readout = published
        report = analyze_symmetry(model)
        require_gradient_consistency(report)
        ad, values = report["derivatives"], report["values"]
        state = ad["coordinate_activity"]
        assert ad["force_equivariance"]["rotation"] == "unknown"
        prefix = next(k.removesuffix("E_nonlocal_a") for k in state if k.endswith(".E_nonlocal_a"))
        for i in range(2):
            assert values[f"{prefix}field.{i}"]["inputs"] == [
                f"{prefix}density.{i}", "input.Ra", "input.batch_seg"]
            assert f"{prefix}update.{i}" in values[f"{prefix}density.{i+1}"]["inputs"]
            assert f"{prefix}density.{i}" in ad["continuity"]["sites"]
            assert state[f"{prefix}field.{i}"] == "tracked"
        assert values[prefix + "E_coulomb_a"]["inputs"][0] == prefix + "density.2"
        sources = values[prefix + "E_nonlocal_a"]["inputs"]
        assert (prefix + "density.0" in sources) == published
        assert sources[-1] == prefix + ("field.1" if published else "field.final")
    layer.electrostatics_backend = "analytic"
    layer.updates = torch.nn.ModuleList()
    layer.num_update = 0
    report = analyze_symmetry(model)
    require_gradient_consistency(report)
    require_symmetry(report, "E(3)", "permutation")
    assert report["values"][prefix + "field.final"]["inputs"][0] == prefix + "density.0"
    layer.add_nonlocal_energy = False
    report = analyze_symmetry(model)
    require_gradient_consistency(report)
    assert report["values"][prefix + "E_nonlocal_a"]["inputs"] == []


def test_detached_polar_response_keeps_values_but_changes_forces():
    torch.manual_seed(105)
    model = _model("mace_polar", "native").eval()
    layer = _polar(model)
    layer.electrostatics_backend = "analytic"
    batch = _batch()
    ref = _forward(model, batch)
    for obj, method in ((layer, "_normalize_fukui"), (layer.potential, "analytic_features")):
        original = getattr(obj, method)
        setattr(obj, method, lambda *a, **kw: original(*a, **kw).detach())
        changed = _forward(model, batch)
        torch.testing.assert_close(changed["E"], ref["E"], rtol=0, atol=0)
        assert (changed["Fa"] - ref["Fa"]).abs().max() > 1e-8
        with pytest.raises(ValueError, match="PolarFieldLayer"):
            require_gradient_consistency(analyze_symmetry(model))
        delattr(obj, method)
    layer.coulomb.include_self = True
    require_symmetry(analyze_symmetry(model), "rotation")
    layer.coulomb.self_overlap.overlap[-1] *= 2
    report = analyze_symmetry(model)
    require_gradient_consistency(report)
    with pytest.raises(ValueError, match="isotropic gains"):
        require_symmetry(report, "rotation")
