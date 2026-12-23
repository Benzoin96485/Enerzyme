"""Exactness of ideal grid subgraphs and separate bounds for stored bilinear products."""

import json
from fractions import Fraction

import pytest
import torch
from e3nn import o3

from enerzyme.models.mp.equivariant.rotation.fused import CoefficientMappingModule
from enerzyme.models.mp.equivariant.s2.grid import SO3Grid
from enerzyme.models.mp.recipe import analyze_symmetry, require_symmetry, symmetry_obligations
from enerzyme.models.mp.recipe.spherical_bounds import _SCALE, _generators, product_bound
from ..certification.test_model_symmetry import _model
from ..certification.test_recipe_symmetry import _grid_recipe, _recipe


def _world(*ops, shape=(8, 8), degree=2):
    spec = _grid_recipe(*ops)
    spec["sphere"].update(lmax=degree, mmax=degree)
    spec["blocks"]["demo"]["ops"][0][-1] = (
        {"normalization": "component", "resolution": list(shape)} if shape else {"quadrature": "lebedev"}
    )
    return spec


def _local(mmax, shape, nonlinearity=False):
    pointwise = ["act", "silu", "grid"] if nonlinearity else ["act", "mul", "grid", "grid"]
    ops = [
        ["edge", "sender", "s"], ["local", "rotate", "edge"],
        ["grid", "s2_grid", "local", {"normalization": "integral", "resolution": list(shape),
                                    "rescale_by_mmax": True}],
        pointwise, ["coeff", "s2_project", "act"], ["lift", "rotate_inv", "coeff"],
        ["next_s", "sum_receiver", "lift"],
    ]
    return _recipe(ops, {"x": "x", "s": "next_s"}, sphere={"lmax": 2, "mmax": mmax, "edge_sign": 1})


def test_linear_roundtrip_and_shared_product_dag():
    for spec, expected in [
        (_grid_recipe(), 2),
        (_world(["sum", "add", "grid", "grid"], ["scaled", "scale", "sum", 0.5],
                ["square", "mul", "scaled", "scaled"], ["delta", "sub", "square", "grid"]), 6),
    ]:
        report = analyze_symmetry(spec, assume_spherical_activation=True)
        require_symmetry(report, "E(3)", "permutation")
        assert not report["spherical_activation_assumptions"]
        site = report["spherical_quadrature"]["0.demo.coeff"]
        assert site["integrand_band"] == expected
        assert site["inputs"] == ["initial.s"]
        assert report["values"]["0.demo.grid"]["checks"]["rotation"] == "unknown"
        assert report["values"]["0.demo.coeff"]["rule"] == "spherical_quadrature"
        assert "quadrature_sites" not in report["outputs"]["atom_feature"]
        assert not symmetry_obligations(report)
        assert json.loads(json.dumps(report, allow_nan=False)) == report


@pytest.mark.parametrize("shape", [(6, 7), (8, 6)])
def test_world_degree_limit_is_strict_and_parity_is_independent(shape):
    spec = _world(["square", "mul", "grid", "grid"], shape=shape)
    strict = analyze_symmetry(spec)
    site = strict["spherical_quadrature"]["0.demo.coeff"]
    assert (site["grid_band"], site["integrand_band"], site["exact_through"]) == (4, 6, 5)
    with pytest.raises(ValueError, match="integrand band 6"):
        require_symmetry(strict, "rotation")
    conditional = analyze_symmetry(spec, assume_spherical_activation=True)
    assumed = conditional["spherical_activation_assumptions"]["0.demo.coeff"]["actions"]
    if shape[1] % 2:
        assert not site["exact_actions"]
        assert assumed == ["rotation", "inversion"]
    else:
        require_symmetry(strict, "inversion")
        assert site["exact_actions"] == ["inversion"]
        assert assumed == ["rotation"]
    require_symmetry(conditional, "E(3)")


def test_higher_products_and_lebedev_use_the_full_integrand():
    square = ["square", "mul", "grid", "grid"]
    cube = ["cube", "mul", "square", "grid"]
    for shape in (None, (8, 8)):
        report = analyze_symmetry(_world(square, shape=shape))
        require_symmetry(report, "O(3)")
        report = analyze_symmetry(_world(square, cube, shape=shape))
        site = report["spherical_quadrature"]["0.demo.coeff"]
        assert (site["integrand_band"], site["exact_through"]) == (8, 7)
        require_symmetry(report, "inversion")
        with pytest.raises(ValueError, match="rotation unknown"):
            require_symmetry(report, "rotation")
    # Degree one cubature integrates the quadratic activation at equality (order 3).
    report = analyze_symmetry(_world(square, degree=1, shape=None))
    require_symmetry(report, "O(3)")
    assert report["spherical_quadrature"]["0.demo.coeff"]["grid"]["points"] == 6


def test_external_gate_and_upstream_causes_are_still_live():
    spec = _world(["length", "norm", "direction", "l1"], ["weights", "sum_receiver", "length"],
                  ["gated", "mul", "weights", "grid"], ["prod", "mul", "gated", "grid"])
    report = analyze_symmetry(spec, assume_spherical_activation=True)
    assert not report["spherical_activation_assumptions"]
    assert "0.demo.weights" in report["values"]["0.demo.coeff"]["premises"]
    with pytest.raises(ValueError, match="rotation violated.*norm"):
        require_symmetry(report, "rotation")


def test_later_exact_projection_keeps_only_the_earlier_hypothesis():
    spec = _world(["act", "gelu", "grid"])
    block = spec["blocks"]["demo"]
    block["ops"].extend([["second", "s2_grid", "coeff", {"normalization": "integral", "resolution": [8, 8]}],
                         ["square", "mul", "second", "second"], ["final", "s2_project", "square"]])
    block["returns"]["s"] = "final"
    report = analyze_symmetry(spec, assume_spherical_activation=True)
    output = report["outputs"]["atom_sphere_feature"]
    assert output["quadrature_sites"] == ["0.demo.coeff", "0.demo.final"]
    assert output["assumption_sites"] == ["0.demo.coeff"]
    assert output["checks"]["rotation"] == "assumed"
    assert output["checks"]["inversion"] == "certified"
    assert report["values"]["0.demo.final"]["rule"] == "spherical_quadrature"


def test_local_orders_and_reflection_use_circle_integration():
    for order, shape in [(2, (6, 7)), (1, (6, 4)), (0, (6, 1))]:
        report = analyze_symmetry(_local(order, shape, nonlinearity=not order))
        require_symmetry(report, "gauge", "E(3)")
        site = report["spherical_quadrature"]["0.demo.coeff"]
        assert site["group"] == "SO(2)" and site["integrand_band"] == 3 * order
    for nonlinear in (False, True):
        report = analyze_symmetry(_local(2, (8, 6), nonlinearity=nonlinear))
        # Even longitude cannot discharge a general transverse reflection.
        for action in ("rotation", "inversion", "gauge"):
            with pytest.raises(ValueError, match="unknown"):
                require_symmetry(report, action)


@pytest.mark.parametrize("optimize", [False, True])
def test_full_model_gates_and_products_keep_inversion_obligation(optimize):
    model = _model("equiformer_v3", optimize=optimize)
    for mode in (True, False):
        model.train(mode)
        strict = analyze_symmetry(model)
        report = analyze_symmetry(model, assume_spherical_activation=True, bound_spherical_products=True)
        assert not report["spherical_activation_assumptions"]
        for r in (strict, report):
            require_symmetry(r, "SE(3)", "permutation", "gauge")
            with pytest.raises(ValueError, match="inversion violated.*so2_"):
                require_symmetry(r, "inversion")
            for field in ("E", "Fa"):
                assert len(r["outputs"][field]["quadrature_sites"]) == 4
                assert "assumption_sites" not in r["outputs"][field]
        for key, site in report["spherical_quadrature"].items():
            assert (site["grid_band"], site["integrand_band"], site["exact_through"]) == (4, 6, 7)
            assert "product_bound" not in strict["spherical_quadrature"][key]
            assert 0 < site["product_bound"]["unit_value_bound"] < 1e-4
            if site["frame"] == "sphere":
                assert any(k.endswith(".gate_act") for k in site["inputs"])


@pytest.mark.parametrize("name", ["e2former_v3", "e2former_v3_flash"])
def test_nonpolynomial_antipodal_maps_only_need_rotation_assumption(name):
    model = _model(name)
    strict = analyze_symmetry(model, bound_spherical_products=True)
    require_symmetry(strict, "inversion")
    with pytest.raises(ValueError, match="rotation unknown"):
        require_symmetry(strict, "rotation")
    for site in strict["spherical_quadrature"].values():
        assert site["grid_band"] is None and "product_bound" not in site
    report = analyze_symmetry(model, assume_spherical_activation=True)
    require_symmetry(report, "E(3)")
    assert report["outputs"]["Fa"]["checks"]["inversion"] == "certified"
    assert all(s["actions"] == ["rotation"] for s in report["spherical_activation_assumptions"].values())


def test_antipodal_product_has_exact_degree_and_checked_compressed_tables():
    from ..recipes.test_recipe import full_model

    spec = _recipe([["fields", "degree_projection", "s", {"width": "2C", "eps": 0.1}],
                    ["product", "lebedev_product", "fields", "x"],
                    ["scalar", "degree", "product", 0]], {"x": "scalar", "s": "product"},
                   sphere=dict(lmax=2, mmax=1, edge_sign=1))
    model = full_model(spec, True).double()
    report = analyze_symmetry(model, bound_spherical_products=True)
    require_symmetry(report, "E(3)", "permutation")
    site = report["spherical_quadrature"]["0.demo.product"]
    assert site["integrand_band"] == 6 <= site["exact_through"]
    assert site["product_bound"]["unit_value_bound"] < 1e-10
    layer = model.blocks[0].fn.op_product
    for table in (layer.even, layer.odd, layer.weights, layer.order, layer.restore):
        before = table.clone()
        table[0] += 1
        with pytest.raises(ValueError, match="Noncanonical"):
            require_symmetry(analyze_symmetry(model), "rotation")
        table.copy_(before)


def test_changed_live_projector_and_masks_cannot_borrow_the_ideal_proof():
    model = _model("equiformer_v3")
    fn = model.blocks[1].fn
    fn.op_act.grid_drop = torch.nn.Dropout(0.1)
    with pytest.raises(ValueError, match="grid dropout"):
        require_symmetry(analyze_symmetry(model, assume_spherical_activation=True), "rotation")
    fn.op_act.grid_drop = torch.nn.Identity()
    original = fn.op_grid_linear_1
    fn.op_grid_linear_1 = torch.nn.Dropout(0.1)
    with pytest.raises(ValueError, match="pointwise map"):
        require_symmetry(analyze_symmetry(model), "rotation")
    fn.op_grid_linear_1 = original
    for table in [fn.op_grid.matrix, fn.op_coefficients.matrix, fn.op_act.so3_grid.to_grid_mat]:
        before = table.clone()
        table[0, 0] += 0.01
        with pytest.raises(ValueError, match="Noncanonical spherical table"):
            require_symmetry(analyze_symmetry(model, assume_spherical_activation=True), "rotation")
        table.copy_(before)
    require_symmetry(analyze_symmetry(model), "SE(3)")
    with pytest.raises(ValueError, match="built model"):
        analyze_symmetry(model.recipe_spec, bound_spherical_products=True)
    with pytest.raises(ValueError, match="boolean"):
        analyze_symmetry(model, bound_spherical_products="false")


def test_generator_basis_matches_wigner_actions_through_degree_four():
    theta = torch.tensor(0.48, dtype=torch.double)
    zero, right = theta.new_tensor(0.), theta.new_tensor(torch.pi / 2)
    angles = [(theta, zero, zero), (zero, theta, zero), (-right, theta, right)]
    for axis, euler in zip(_generators(4, None), angles, strict=True):
        ref = torch.block_diag(*(o3.wigner_D(ell, *euler) for ell in range(5)))
        matrix = torch.zeros_like(ref)
        for i, row in enumerate(axis):
            for j, weight, _ in row:
                matrix[i, j] = weight / _SCALE
        torch.testing.assert_close(torch.matrix_exp(theta * matrix), ref, atol=4e-6, rtol=4e-6)


@pytest.mark.parametrize("order", [None, 2, 1])
def test_stored_product_bound_against_independent_value_and_jacobian(order):
    # A deliberately asymmetric perturbation exercises the integer generator
    # calculation far above the precision of the independent Wigner witness.
    grid = SO3Grid(2, 2 if order is None else order, resolution=8, use_m_primary=order is not None,
                   table_dtype=torch.double)
    s, p = grid.to_grid_mat, grid.from_grid_mat
    assert product_bound(s, p, 2, order)["unit_value_bound"] < 1e-12
    s[1, 2] += 0.1
    p[2, 6] -= 0.2
    bound = product_bound(s, p, 2, order, by_band=True)
    angle = torch.tensor([0.37, 0.84, 0.23] if order is None else [0.65, 0., 0.], dtype=torch.double)
    d = torch.block_diag(*(o3.wigner_D(ell, *angle) for ell in range(3)))
    if order is not None:
        mapping = CoefficientMappingModule(2, order, False)
        kept = CoefficientMappingModule(2, 2, False).coefficient_idx(2, order)
        u = mapping.to_m.double()
        d = u @ d[kept][:, kept] @ u.T
    x, y = torch.randn(2, len(d), dtype=torch.double, generator=torch.Generator().manual_seed(105))
    x, y = x / x.norm(), y / y.norm()

    def defect(a, b):
        return p @ ((s @ (d @ a)) * (s @ (d @ b))) - d @ (p @ ((s @ a) * (s @ b)))

    error = defect(x, y).norm()
    jac = torch.cat(torch.autograd.functional.jacobian(defect, (x, y)), dim=1)
    assert 1e-6 < error <= bound["unit_value_bound"]
    # The mixed-band estimate must also hold separately on every output band.
    sizes = bound["band_sizes"]
    envelope = torch.tensor(bound["value_by_band"], dtype=torch.double)
    radii = [torch.stack([a.norm() for a in v.split(sizes)]) for v in (x, y)]
    limit = torch.einsum("ijk,j,k->i", envelope, *radii)
    for block, upper in zip(defect(x, y).split(sizes), limit, strict=True):
        assert block.norm() <= upper
    assert 1e-6 < torch.linalg.matrix_norm(jac, ord=2) <= bound["unit_jacobian_bound"]
    if order is None:
        assert "unit_twist_bound" not in bound
        d = torch.diag(x.new_tensor([1] + [-1]*3 + [1]*5))
        jac = torch.cat(torch.autograd.functional.jacobian(defect, (x, y)), dim=1)
        assert 1e-6 < defect(x, y).norm() <= bound["unit_inversion_bound"]
        assert 1e-6 < torch.linalg.matrix_norm(jac, ord=2) <= bound["unit_inversion_jacobian_bound"]
    else:
        assert "unit_inversion_bound" not in bound
        assert torch.tensor(bound["twist_by_band"], dtype=torch.double).norm().item() == pytest.approx(
            bound["unit_twist_bound"], rel=1e-13
        )


def test_zero_residual_and_aliasing_controls():
    s = torch.ones(1, 1)
    assert product_bound(s, s.T, 0)["unit_value_bound"] == 0
    assert product_bound(s, s.T, 0, 0)["unit_twist_bound"] == 0
    grid = SO3Grid(2, 2, resolution_list=[6, 7], table_dtype=torch.double)
    assert product_bound(grid.to_grid_mat, grid.from_grid_mat, 2)["unit_value_bound"] > 0.009


@pytest.mark.parametrize("order,dim", [(None, 5), (2, 2)])
def test_outward_bounds_against_the_known_haar_projection(order, dim):
    # Scalar output, square of one pure degree-2 / order-2 component.
    # Its Haar average on that irrep is I / dim by the trace identity.
    s, p = torch.zeros(1, 9), torch.zeros(9, 1)
    s[0, 7], p[0, 0] = 1, 1
    result = product_bound(s, p, 2, order)
    if order is not None:
        # A square of order two has two orthogonal differentiated legs.
        assert 8 <= Fraction(result["unit_twist_bound"])**2 < 8 + Fraction(1, 10**13)
    for key, factor in [("unit_value_bound", 4), ("unit_jacobian_bound", 8)]:
        square = Fraction(result[key])**2
        expected = factor * Fraction(dim - 1, dim)
        assert expected <= square < expected + Fraction(1, 10**13)


def test_circle_projection_agrees_with_independent_finite_fourier_average():
    rng = torch.Generator().manual_seed(41)
    s, p = torch.randn(2, 9, 9, dtype=torch.double, generator=rng)
    tensor = torch.einsum("ag,gb,gc->abc", p, s, s)
    # Three legs of order <= 2 need seven equispaced angles.
    angles = torch.arange(7, dtype=torch.double) * (2*torch.pi/7)
    action = torch.eye(9, dtype=torch.double).repeat(len(angles), 1, 1)
    for pos, neg, order in [(3, 5, 1), (4, 6, 1), (7, 8, 2)]:
        angle = order * angles
        action[:, pos, pos] = action[:, neg, neg] = angle.cos()
        action[:, pos, neg], action[:, neg, pos] = -angle.sin(), angle.sin()
    mean = torch.einsum("kai,kbj,kcl,ijl->abc", action, action, action, tensor)/len(angles)
    expected = 2 * (tensor - mean).norm().item()
    assert product_bound(s, p, 2, 2)["unit_value_bound"] == pytest.approx(expected, rel=1e-13)
    # Differentiate the pulled-back product at a nonzero relative frame angle.
    def orbit(t):
        blocks = [torch.eye(3, dtype=t.dtype)]
        for m, width in ((1, 2), (2, 1)):
            c, v = (m*t).cos(), (m*t).sin()
            pair = torch.stack([c, -v, v, c]).reshape(2, 2)
            blocks.append(torch.kron(pair, torch.eye(width, dtype=t.dtype)))
        d = torch.block_diag(*blocks)
        return torch.einsum("ai,bj,ck,abc->ijk", d, d, d, tensor)

    angle = torch.tensor(0.731, dtype=torch.double)
    _, speed = torch.autograd.functional.jvp(orbit, angle, torch.ones_like(angle))
    assert product_bound(s, p, 2, 2)["unit_twist_bound"] == pytest.approx(speed.norm().item(), rel=1e-13)


@pytest.mark.parametrize("normalization", ["component", "norm"])
def test_explicit_lebedev_order_and_precision_are_paired(normalization):
    from enerzyme.models.mp.equivariant.s2.lebedev import S2LebedevProjector
    from enerzyme.models.mp.recipe import build_recipe, check_recipe

    spec = _world(["act", "mul", "grid", "grid"], shape=None)
    opts = spec["blocks"]["demo"]["ops"][0][-1]
    opts.update(normalization=normalization, precision=17, table_dtype="float64")
    program = check_recipe(spec)[1]["demo"]
    assert program.ports["act"].coefficients == 110
    report = analyze_symmetry(spec)
    site = report["spherical_quadrature"]["0.demo.coeff"]
    assert site["exact_through"] == 17 and site["grid"]["table_dtype"] == "float64"
    assert site["integrand_band"] == 6 and site["exact_actions"] == ["rotation", "inversion"]
    fn = build_recipe(spec).double().blocks[0].fn
    gate = S2LebedevProjector(2, 17, normalization=normalization, table_dtype=torch.float64)
    assert torch.equal(fn.op_grid.matrix, gate.to_grid_mat)
    assert torch.equal(fn.op_coeff.matrix, gate.from_grid_mat)
    opts.update(precision=5)
    site = analyze_symmetry(spec)["spherical_quadrature"]["0.demo.coeff"]
    assert site["exact_through"] == 5 and site["exact_actions"] == ["inversion"]


def test_lebedev_layout_includes_the_rule_and_storage_type():
    from enerzyme.models.mp.recipe import check_recipe

    spec = _world(["other", "s2_grid", "s", dict(quadrature="lebedev")],
                  ["combined", "add", "grid", "other"], shape=None)
    opts = spec["blocks"]["demo"]["ops"][0][-1]
    for override in ({"precision": 11}, {"table_dtype": "float64"}, {"normalization": "norm"}):
        opts.clear()
        opts.update(quadrature="lebedev", **override)
        with pytest.raises(ValueError, match="add"):
            check_recipe(spec)
    for order in (True, -1, 1, 6, 7., 110, None):
        opts.clear()
        opts.update(quadrature="lebedev", precision=order)
        with pytest.raises(ValueError, match="Lebedev precision"):
            check_recipe(spec)
