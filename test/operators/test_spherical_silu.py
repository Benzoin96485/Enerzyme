"""Optional outward local bounds on actual grid subgraphs."""

import json

import pytest
import torch

from enerzyme.models.mp.recipe import analyze_symmetry
from example.compiler.verify_frames import build_variant
from ..certification.test_model_symmetry import _entry, _model

pytest.importorskip("flint")


def _check(bound, s, p, fn, width):
    """Value and directional derivative witnesses independent of the interval calculation."""
    from enerzyme.models.mp.recipe.spherical_bounds import _generators, _SCALE

    local = bound["group"] == "SO(2)"
    axis = _generators(2, 2 if local else None)[0 if local else 1]
    generator = s.new_zeros((9, 9))
    for i, row in enumerate(axis):
        for j, factor, _ in row:
            generator[i, j] = factor / _SCALE
    action = torch.matrix_exp(.69 * generator)
    x, v = torch.randn(2, 9, width, dtype=s.dtype, generator=torch.Generator().manual_seed(5))
    x, v = .99 * bound["radius"] * x / x.norm(), v / v.norm()

    def project(a):
        return p @ fn(s @ a)

    def defect(a):
        return project(action @ a) - action @ project(a)

    err, jvp = torch.autograd.functional.jvp(defect, x, v)
    assert 0 < err.norm() < bound["value_bound"]
    assert 0 < jvp.norm() < bound["jacobian_bound"]
    if local:
        y, tangent = torch.autograd.functional.jvp(project, x, generator @ x)
        assert (tangent - generator @ y).norm() < bound["twist_bound"]
    proof = bound["witness"]
    assert proof["status"] == "local_counterexample"
    assert 0 < proof["stored_lower"] <= bound["value_bound"]
    # Rebuild the specified y-axis action independently of the interval
    # code. Positive and negative orders exchange places in the local layout.
    first = _generators(2, 2 if local else None)[0]
    generator.zero_()
    for i, row in enumerate(first):
        for j, factor, _ in row:
            generator[i, j] = factor / _SCALE
    cos, sin, den = proof["cos_sin"]
    angle = torch.atan2(s.new_tensor(sin/den), s.new_tensor(cos/den))
    action = torch.matrix_exp((-angle if local else angle)*generator)
    seed = s.new_tensor(proof["input_numerators"])*proof["input_scale"]/proof["input_divisor"]
    x = s.new_zeros(9, width)
    x[:, 0] = seed
    if proof["columns"] == "first_per_half":
        x[:, width//2] = seed
    assert x.norm() <= bound["radius"]
    assert defect(x).norm().item() == pytest.approx(proof["stored_lower"], rel=1.e-7, abs=2.e-14)
    for suffix in ("value", "jacobian"):
        terms = [bound[f"{k}_{suffix}"] for k in ("alias", "remainder", "table")]
        assert all(a >= 0 for a in terms)
        assert sum(terms) == pytest.approx(bound[suffix + "_bound"], rel=2e-15, abs=0)


@pytest.mark.parametrize("dense", [False, True])
def test_silu_direct_and_local(dense):
    model = build_variant(resolution=(24, 25) if dense else None, precise=dense)
    strict = analyze_symmetry(model)
    report = analyze_symmetry(model, spherical_radius=1.)
    json.dumps(report, allow_nan=False)
    assert report["outputs"] == strict["outputs"]
    assert report["outputs"]["Fa"]["checks"]["rotation"] == "unknown"
    sites = report["spherical_quadrature"]
    fn = model.blocks[1].fn
    for name, table in [("projected", fn.op_grid), ("coeff", fn.op_node_grid)]:
        item = sites["1.first." + name]["silu_bound"]
        assert item["scope"] == "channel"
        assert item["sampling_error"] < (1e-13 if dense else 1e-5)
        assert (item["alias_value"] > 0) == (name == "coeff" and not dense)
        assert item["value_bound"] < (1e-8 if dense else .052)
        assert item["jacobian_bound"] < (2e-7 if dense else .2)
        if not dense:
            assert item["witness"]["ideal_lower"] > 0
        _check(item, table.matrix, getattr(fn, "op_" + name).matrix, torch.nn.functional.silu, 1)
    if not dense:
        zero = analyze_symmetry(model, spherical_radius=0)
        assert all(s["silu_bound"]["value_bound"] == 0 for s in zero["spherical_quadrature"].values())
        for bad in (-1, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="spherical_radius"):
                analyze_symmetry(model, spherical_radius=bad)
        with pytest.raises(ValueError, match="built model"):
            analyze_symmetry(model.recipe_spec, spherical_radius=1)


def test_grid_mlp_uses_the_reachable_live_weights():
    model = _model("e2former_v3")
    fn = model.blocks[2].fn

    def inspect():
        report = analyze_symmetry(model, spherical_radius=.5)
        return report["spherical_quadrature"]["2.to_high.coeff"]["silu_bound"]

    def mlp(x):
        act = torch.nn.functional.silu
        return fn.op_g2(act(fn.op_g1(act(fn.op_g0(x)))))

    bound = inspect()
    assert bound["scope"] == "joint" and len(bound["linear_gains"]) == 3
    _check(bound, fn.op_grid.matrix, fn.op_coeff.matrix, mlp, fn.op_g0.in_features)
    with torch.no_grad():
        fn.op_g0.weight.zero_()
    assert inspect()["jacobian_bound"] == 0
    assert inspect()["witness"]["status"] == "inconclusive"
    fn.op_g0.bias = torch.nn.Parameter(torch.ones(fn.op_g0.out_features))
    # An added parameter changes the source binding, so the model-level
    # check must now withhold every site, even those in other blocks.
    report = analyze_symmetry(model, spherical_radius=.5)
    assert not report.get("spherical_quadrature") and "module structure" in report["unsupported"]


def test_declared_grid_bias_withholds_the_silu_bound():
    # A channel bias declared at construction reaches the local rule.
    recipe = _entry("e2former_v3")["build_params"]["recipe"]
    ops = recipe["blocks"]["to_high"]["ops"]
    first, = [line for group in ops if isinstance(group, dict)
              for line in group.get("sequence", ()) if line[:2] == ["g0", "linear_no_bias"]]
    first[1] = "linear"
    model = _model("e2former_v3", recipe=recipe)
    assert model.blocks[2].fn.op_g0.bias is not None
    report = analyze_symmetry(model, spherical_radius=.5)
    assert report["spherical_quadrature"]["2.to_high.coeff"]["silu_bound"]["status"] == "unsupported"


def test_joint_inputs_and_split_gate_are_not_independent_silu_channels():
    for backend in ("inline", "recipe"):
        report = analyze_symmetry(_model("escn", backend), spherical_radius=1)
        sites = list(report["spherical_quadrature"].values())
        assert len(sites) == 4
        for site in sites:
            bound = site["silu_bound"]
            assert bound["scope"] == ("channel" if site["frame"] == "local" else "joint")
            assert bound["sampling_error"] < 1e-5 and bound["projection_error"] < 1e-4
    model = _model("dpa4")
    site = analyze_symmetry(model, spherical_radius=.5)["spherical_quadrature"]["1.first.coefficients"]
    fn = model.blocks[1].fn
    bound = site["silu_bound"]
    assert bound["scope"] == "channel_pair" and bound["projection_error"] < 1e-5
    _check(bound, fn.op_grid.matrix, fn.op_coefficients.matrix,
           lambda a: a[:, :1] * torch.nn.functional.silu(a[:, 1:]), 2)


def test_unsupported_map_cannot_inherit_the_bound():
    from enerzyme.models.ff import build_model
    from ..certification.test_model_symmetry import _entry

    entry = _entry("equiformer_v2")
    params = entry["build_params"]
    for op in params["recipe"]["blocks"]["first"]["ops"][1]["sequence"]:
        if op[0] == "node_act":
            op[1] = "sigmoid"
    model = build_model("recipe", entry["layers"], params, verbose=0)
    report = analyze_symmetry(model, spherical_radius=1, assume_spherical_activation=True)
    sites = report["spherical_quadrature"]
    assert sites["1.first.coeff"]["silu_bound"]["status"] == "unsupported"
    assert sites["1.first.projected"]["silu_bound"]["status"] == "bounded"
    assert report["outputs"]["Fa"]["checks"]["rotation"] == "assumed"


def test_norm_lebedev_grid_uses_its_own_ideal_rule_for_swiglu():
    from enerzyme.models.ff import build_model
    from ..certification.test_model_symmetry import _entry

    entry = _entry("dpa4")
    params = entry["build_params"]
    for name in ("first", "second"):
        for op in params["recipe"]["blocks"][name]["ops"]:
            if op[1] == "s2_grid":
                op[3]["normalization"] = "norm"
    model = build_model("recipe", entry["layers"], params, verbose=0).double().eval()
    site = analyze_symmetry(model, spherical_radius=1.)["spherical_quadrature"]["1.first.coefficients"]
    bound = site["silu_bound"]
    assert bound["sampling_error"] < 1.e-6 and bound["projection_error"] < 1.e-5
    assert bound["witness"]["ideal_lower"] > 0
    assert bound["witness"]["stored_lower"] == pytest.approx(.000775963, rel=1.e-5)


@pytest.mark.parametrize("normalization", ["component", "integral"])
def test_six_latitude_moment_matches_full_product_tensor(normalization):
    from flint import ctx
    from enerzyme.models.mp.equivariant.s2.grid import SO3Grid
    from enerzyme.models.mp.recipe.spherical_silu import _quadratic_alias

    def tensor(n, m):
        layer = SO3Grid(2, 2, normalization=normalization, resolution_list=[n, m], table_dtype=torch.double)
        return torch.einsum("ag,gb,gc->abc", layer.from_grid_mat, layer.to_grid_mat, layer.to_grid_mat)

    # The 8 x 8 rule integrates the cubic product exactly in real arithmetic.
    diff = tensor(6, 7) - tensor(8, 8)
    assert torch.max(diff[:4].abs()) < 1e-14
    site = dict(exact_through=5, frame="sphere", grid=dict(family="equiangular", resolution=[6, 7]))
    with ctx.workprec(128):
        assert 2 * diff.norm().item() == pytest.approx(float(_quadratic_alias(site, normalization)), abs=2e-14)


def test_moment_residual_contains_missing_mass_and_the_six_point_degree_four_defect():
    from flint import arb, ctx

    from enerzyme.models.mp.recipe.spherical_moments import comparison, residuals

    with ctx.workprec(192):
        rule = comparison(6)
        # The six axes have zero harmonic moments through order three.
        # The degree-four addition theorem gives 9*(1+2*P4(0))/3.
        assert rule.degree == 4 and rule.negative == 0
        assert float(rule.mass) == pytest.approx(1.)
        assert float(rule.residuals[4]) == pytest.approx((21/4)**.5, rel=1.e-14)
        assert rule.residuals[3] < arb("1e-14")
        damaged = [(*row[:3], row[3]/2) for row in rule.nodes]
        assert abs(float(residuals(damaged, 3)[-1])-.5) < 1.e-14


@pytest.mark.parametrize("precision", [3, 13, 25, 31])
def test_signed_permutation_comparator_matches_uncompressed_harmonics(precision):
    from flint import arb, ctx

    from enerzyme.models.mp.equivariant.s2.lebedev import load_lebedev_rule
    from enerzyme.models.mp.recipe.spherical_moments import _directions, _full_moments, _orbits, _symmetric_moments

    with ctx.workprec(224):
        original = tuple(_directions(*load_lebedev_rule(precision)))
        assert _orbits(original[:-1]) is None
        assert _orbits((*original[:-1], original[0])) is None
        nodes, orbits = _orbits(original)
        # Also exercise large, nonzero residuals beyond the advertised order.
        direct, bands = _full_moments(nodes, precision+5)
        short, compressed = _symmetric_moments(orbits, precision+5)
        assert short[-1] > arb("1e-4")
        for slow, fast in zip(direct, short, strict=True):
            assert abs(slow-fast) < arb("1e-42")
        for slow, fast in zip(bands, compressed, strict=True):
            assert abs(slow-fast) < arb("1e-42")
        for before, after in zip(original, nodes, strict=True):
            assert all(abs(x-y) < arb("1e-13") for x, y in zip(before, after, strict=True))


@pytest.mark.parametrize("precision", [3, 5, 9, 13, 17, 25, 31])
@pytest.mark.parametrize("norm", ["component", "norm"])
def test_lebedev_pair_on_the_stored_matrices_including_signed_rules(precision, norm):
    from enerzyme.models.ff import build_model
    from ..certification.test_model_symmetry import _entry

    entry = _entry("dpa4")
    params = entry["build_params"]
    for name in ("first", "second"):
        for op in params["recipe"]["blocks"][name]["ops"]:
            if op[1] == "s2_grid":
                op[3].update(precision=precision, normalization=norm, table_dtype="float64")
    model = build_model("recipe", entry["layers"], params, verbose=0).double().eval()
    site = analyze_symmetry(model, spherical_radius=1.)["spherical_quadrature"]["1.first.coefficients"]
    assert site["exact_through"] == precision
    bound = site["silu_bound"]
    assert bound["status"] == "bounded"
    assert "ideal_lower" not in bound["witness"]
    assert bound["witness"]["reference_lower"] >= 0.
    moments = bound["moments"]
    assert moments["reference"] == "signed_permutations"
    assert moments["degree"] == max(4, precision-1)
    assert (moments["negative_mass"] > 0) == (precision in (13, 25))
    assert moments["total_variation"] >= 1. - 1.e-14
    assert max(bound["value_degree"], bound["jacobian_degree"])*2+2 <= moments["degree"]
    if precision > 3:
        assert 0 < moments["residual"] < 1.e-11
    if precision >= 17:
        assert bound["value_degree"] >= 7 and bound["value_bound"] < .01
    assert bound["alias_value"] > 0 and bound["alias_jacobian"] > 0
    fn = model.blocks[1].fn
    _check(bound, fn.op_grid.matrix, fn.op_coefficients.matrix,
           lambda a: a[:, :1] * torch.nn.functional.silu(a[:, 1:]), 2)


def test_measured_lebedev_moments_pay_for_the_alias_of_an_unresolved_linear_map():
    from enerzyme.models.mp.equivariant.s2.lebedev import S2LebedevProjector
    from enerzyme.models.mp.recipe.spherical_silu import silu_bound

    grid = S2LebedevProjector(2, 3, table_dtype=torch.double)
    site = dict(frame="sphere", group="SO(3)", grid=dict(family="lebedev", points=6),
                projection_band=2, exact_through=3)
    values = {"project": dict(inputs=["activation"], literal=dict(normalization="component")),
              "activation": dict(operation="silu", inputs=["grid"]),
              "grid": dict(operation="s2_grid", inputs=["coefficients"])}
    sphere = type("Sphere", (), dict(lmax=2))()
    result = silu_bound(site, values, "project", sphere, (grid.to_grid_mat, grid.from_grid_mat), {}, 0.)
    assert result["value_bound"] == 0
    assert result["jacobian_bound"] >= result["alias_jacobian"] > 1
    assert result["remainder_jacobian"] == 0


def test_band_partition_charges_lower_degree_comparisons_only_above_their_support():
    from types import SimpleNamespace

    from flint import arb
    from enerzyme.models.mp.recipe.spherical_silu import _bands

    # A large constant mode rescales both orientations equally. Errors
    # through degree two must pay the full gain. The next four degrees
    # can use the smaller tail, grouped by their joint norm.
    rule = SimpleNamespace(degree=6, squares=tuple(map(arb, (1_000_000, 0, 1, 0, 9, 0, 16))))
    errors, sizes = _bands(rule, {1: arb(1), 3: arb(0)}, arb(10))
    assert errors[1:] == [10, 13, 15]
    assert float(sizes[-1]) == pytest.approx(26**.5)
