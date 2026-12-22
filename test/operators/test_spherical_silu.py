"""Optional outward local bounds on actual grid subgraphs."""

import json

import pytest
import torch

from enerzyme.models.mp.recipe import analyze_symmetry
from example.compiler.verify_frames import build_variant
from ..certification.test_model_symmetry import _model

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
    assert inspect()["status"] == "unsupported"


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
