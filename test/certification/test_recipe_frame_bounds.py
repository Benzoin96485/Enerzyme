"""Local Wigner comparison, signed-order controls and reflection witnesses."""

import json

import pytest
import torch

from enerzyme.models.mp.equivariant.cg import wigner_3j
from enerzyme.models.mp.equivariant.rotation.wigner_cg import init_edge_rot_mat_quaternion, wigner_from_cg
from enerzyme.models.mp.equivariant.rotation.wigner_jd import _Jd, wigner_from_rotation_matrix
from enerzyme.models.mp.equivariant.rotation.wigner_quaternion import (
    WignerDCalculator, build_edge_quaternion, quaternion_multiply, quaternion_normalize,
    quaternion_to_rotation_matrix, quaternion_z_rotation, safe_norm,
)
from enerzyme.models.mp.recipe import analyze_symmetry, load_recipe, require_symmetry
from enerzyme.models.mp.recipe.frame_bounds import wigner_frame_bound
from .test_model_symmetry import _model
from ..recipes.test_recipe import HERE, full_model


def _aligned(rotation, u, axis):
    """Nearest rotation of the image direction onto the required axis."""
    image = (rotation @ u.unsqueeze(2)).squeeze(2)
    target = axis.expand_as(image)
    skew = target.unsqueeze(2)*image[:, None] - image.unsqueeze(2)*target[:, None]
    return rotation + (skew + skew @ skew / (1 + image @ axis)[:, None, None]) @ rotation


def _quadrupole(r):
    # Independent traceless-tensor comparison, without three-j or JD tables.
    basis = r.new_zeros((5, 3, 3))
    for k, i, j in ((0, 0, 2), (1, 0, 1), (3, 1, 2)):
        basis[k, i, j] = basis[k, j, i] = 2**-.5
    basis[2] = torch.diag(r.new_tensor([-1, 2, -1])) / 6**.5
    basis[4] = torch.diag(r.new_tensor([-1, 0, 1])) / 2**.5
    return torch.einsum("iab,eac,ebd,jcd->eij", basis, r, r, basis)


@pytest.mark.parametrize("jd", [False, True])
@pytest.mark.parametrize("precision", [torch.float32, torch.float64])
def test_local_wigner_value_and_derivative(jd, precision, monkeypatch):
    from enerzyme.models.mp.equivariant.rotation import wigner_jd

    eye = torch.eye(3, dtype=torch.float64)
    calc = WignerDCalculator(2).double()
    cg = wigner_3j(1, 1, 2, dtype=precision).double()
    tables = [v.to(precision).double() for v in _Jd[:3]]
    # Interpret both sets of stored coefficients in double arithmetic.
    monkeypatch.setattr(wigner_jd, "_Jd", tables)
    kwargs = {"jd": tables} if jd else {"coefficients": {2: cg}}

    def compare(v):
        u = torch.nn.functional.normalize(v, dim=1)
        if jd:
            q = build_edge_quaternion(v, safe_norm(v))
            q = quaternion_multiply(quaternion_z_rotation(v.new_full((len(v),), .73)), q)
            m = calc.cartesian_frame(q)
            p = torch.nn.functional.normalize(q, dim=1)
            basis = calc._basis_A
            rotation = basis @ quaternion_to_rotation_matrix(p) @ basis.T
            ideal = _aligned(rotation, u @ basis.T, basis[:, 2])
            actual = wigner_from_rotation_matrix(m, 2)
        else:
            # Reconstruct the exact normalization of the quaternion from
            # the chart blend, not from a rounded Cartesian matrix.
            from enerzyme.models.mp.equivariant.rotation.wigner_cg import _smooth_step_cinf

            x, y, z = (v/safe_norm(v)).unbind(1)
            a = quaternion_normalize(torch.stack([1+y, -z, 0*x, x], 1))
            b = quaternion_normalize(torch.stack([-z, 1-y, x, 0*x], 1))
            a = torch.where((a*b).sum(1, keepdim=True) < 0, -a, a)
            weight = _smooth_step_cinf((1+y)/2)[:, None]
            p = torch.nn.functional.normalize(weight*a + (1-weight)*b, dim=1)
            ideal = _aligned(quaternion_to_rotation_matrix(p), u, eye[1])
            actual = wigner_from_cg(init_edge_rot_mat_quaternion(v), 2, coefficients=lambda _: cg)
        return actual[:, 1:4, 1:4]-ideal, actual[:, 4:, 4:]-_quadrupole(ideal)

    directions = eye.new_tensor([[.4, -.5, .7], [.01, .02, .99], [.01, -.01, -.99], [.01, -.99, .02],
                                 [.312, .001, .95], [.313, .001, .95]])
    for length in (1., .001, 1e-6):
        bounds = wigner_frame_bound(length, 2, **kwargs)
        v = 1.01*length*torch.nn.functional.normalize(directions, dim=1)
        for t in eye:
            values, tangents = torch.autograd.functional.jvp(compare, v, t.expand_as(v))
            for block, value, tangent in zip(bounds["degrees"][1:], values, tangents, strict=True):
                assert torch.linalg.matrix_norm(value, 2).max() <= block["value_bound"]
                assert torch.linalg.matrix_norm(tangent, 2).max() <= block["jacobian_bound"]


def test_tables_are_checked_including_sign_and_scale():
    cg = wigner_3j(1, 1, 2, dtype=torch.float64)

    def error(x):
        return wigner_frame_bound(1, 2, coefficients={2: x}, polar=True)["value_bound"]

    assert error(cg) == error(-cg) < 1e-13
    assert error(cg * 1.001) > .002
    broken = cg.clone()
    broken[0, 0, 1] += .001
    assert error(broken) > .001
    for invalid in (cg*0, cg[..., 0], cg.half(), cg*torch.nan, cg.clone().requires_grad_()):
        with pytest.raises(ValueError):
            error(invalid)
    for invalid in (0., -1., 1e-9, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            wigner_frame_bound(invalid, 2)
    with pytest.raises(ValueError, match="clamp"):
        wigner_frame_bound(1e-12, 2, polar=True)
    with pytest.raises(ValueError, match="JD"):
        wigner_frame_bound(1., 3, jd=_Jd)


def test_polar_signed_orders_and_rejected_row_permutation():
    spec = load_recipe(HERE / "polar_quadrature.yaml")
    model = full_model(spec, True).double().eval()
    for source in (spec, model):
        report = analyze_symmetry(source)
        require_symmetry(report, "E(3)", "gauge", "permutation")
        assert report["frames"]["polar"]["order_pairs"] == ["+m", "-m"]
    with pytest.raises(ValueError, match="built model"):
        analyze_symmetry(spec, frame_min_length=1)
    proof = analyze_symmetry(model, frame_min_length=1)
    bound, = proof["frame_bounds"]
    assert len(bound["sites"]) == 4
    assert bound["value_bound"] == bound["inverse"]["value_bound"] < 1e-12
    assert bound["degrees"][-1]["geometry"] == 0
    assert bound["degrees"][-1]["storage"] > 0
    model.embed.rotation.rows[[7, 8]] = model.embed.rotation.rows[[8, 7]]
    with pytest.raises(ValueError, match="polar signed orders"):
        require_symmetry(analyze_symmetry(model), "gauge")


@pytest.mark.parametrize("name", ["angular", "tece", "dpa4"])
def test_bounds_read_live_tables_and_leave_strict_results_intact(name):
    model = full_model(load_recipe(HERE / "angular.yaml"), True).double() if name == "angular" else _model(name)
    before = analyze_symmetry(model)
    report = analyze_symmetry(model, frame_min_length=1)
    assert report["outputs"] == before["outputs"]
    json.dumps(report["frame_bounds"], allow_nan=False)
    bound, = report["frame_bounds"]
    assert bound["status"] == "bounded"
    assert len(bound["sites"]) >= 2
    assert bound["inverse"]["value_bound"] >= bound["value_bound"] > 0
    with pytest.raises(ValueError, match="Finite spherical" if name == "dpa4" else "conditional.*quaternion"):
        require_symmetry(report, "rotation")
    if name == "tece":
        model.embed.rotation.CG_2[0, 0, 1] += .0001
        changed, = analyze_symmetry(model, frame_min_length=1)["frame_bounds"]
        assert changed["value_bound"] > bound["value_bound"] + .0001
        model.embed.rotation.wigner_index_to_m_array.zero_()
        bad, = analyze_symmetry(model, frame_min_length=1)["frame_bounds"]
        assert bad["status"] == "unsupported" and "signed orders" in bad["reason"]
    if name == "dpa4":
        assert bound["compiled_fp32_training_cg"]["value_bound"] > bound["value_bound"]
        assert bound["inverse"]["degrees"][2]["spread"] == 0
    small, = analyze_symmetry(model, frame_min_length=1e-10)["frame_bounds"]
    assert small["status"] == "unsupported"


def test_polar_frame_cancels_a_coordinate_dependent_roll_and_its_pullback(monkeypatch):
    from enerzyme.models.mp.equivariant.sph import polar
    from .test_model_symmetry import _batch, _forward

    spec = load_recipe(HERE / "polar_quadrature.yaml")
    torch.manual_seed(123)
    model = full_model(spec, True).double().eval()
    data = _batch()
    reference = _forward(model, data)
    original = polar.polar_rotation

    def rolled(u, degree, rows):
        matrix = original(u, degree, rows)
        # Different differentiable roll on every edge, including at
        # tied helper coordinates. Use the signed-order layout directly.
        transformed = [matrix[:, :degree+1]]
        offset = degree+1
        for m in (1, 2):
            n = degree+1-m
            phase = m*(3*u[:, 0] + u[:, 1]**2)[:, None, None]
            a, b = matrix[:, offset:offset+2*n].chunk(2, 1)
            transformed.extend([a*phase.cos()-b*phase.sin(), a*phase.sin()+b*phase.cos()])
            offset += 2*n
        return torch.cat(transformed, 1)

    monkeypatch.setattr(polar, "polar_rotation", rolled)
    twisted = _forward(model, data)
    for key in ("E", "Fa"):
        torch.testing.assert_close(twisted[key], reference[key], rtol=1e-10, atol=1e-10)
    reflected = _forward(model, dict(data, Ra=-data["Ra"], offsets=-data["offsets"]))
    torch.testing.assert_close(reflected["E"], reference["E"], rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(reflected["Fa"], -reference["Fa"], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("backend", ["native", "recipe", "inline"])
def test_recursive_polar_frame_certifies_proper_rotations_only(backend):
    from enerzyme.models.mp.precision_tables import rebuild_precision_tables
    from .test_model_symmetry import _batch, _entry, _forward

    torch.manual_seed(10)
    if backend == "inline":
        spec = _entry("tece")["build_params"]["recipe"]
        model = _model("tece", recipe=dict(spec, rotation_type="polar"))
    else:
        model = _model("tece", backend, rotation_type="polar")
    model = rebuild_precision_tables(model)[0].eval()
    report = analyze_symmetry(model, frame_min_length=1.)
    require_symmetry(report, "SE(3)", "permutation", output="Fa")
    assert report["outputs"]["Fa"]["checks"]["inversion"] == "violated"
    frame, = report["frame_bounds"]
    assert frame["chart"] == "polar" and frame["backend"] == "recursive"
    assert frame["degrees"][2]["geometry"] == 0 and frame["value_bound"] < 1.e-13
    data = _batch()
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double))
    rotation[:, -1] *= rotation.det().sign()
    a = _forward(model, data)
    b = _forward(model, dict(data, Ra=data["Ra"] @ rotation, offsets=data["offsets"] @ rotation))
    torch.testing.assert_close(a["E"], b["E"], rtol=1.e-11, atol=1.e-11)
    torch.testing.assert_close(a["Fa"] @ rotation, b["Fa"], rtol=1.e-11, atol=1.e-11)

    layer = model.embed.rotation if backend == "inline" else model.embed.wigner
    layer.CG_2[0, 0, 1] += .001
    with pytest.raises(ValueError, match="recursive polar CG_2"):
        require_symmetry(analyze_symmetry(model), "rotation")


def test_polar_recursion_preserves_the_degree_gain_but_rejects_partial_gains():
    from enerzyme.models.mp.equivariant.rotation import WignerD, edge_rotation

    model = _model("tece", "native", rotation_type="polar", mmax=1)
    report = analyze_symmetry(model, frame_min_length=1.)
    require_symmetry(report, "rotation")
    bound, = report["frame_bounds"]
    assert bound["inverse"]["degrees"][2]["gain_max"] == pytest.approx((5/3)**.5)
    rotation = model.embed.wigner
    unit = torch.eye(3, dtype=torch.double)
    frame = rotation.edge_frame(unit)
    torch.testing.assert_close(frame[:, 1], unit)
    torch.testing.assert_close(torch.linalg.det(frame), torch.ones(3, dtype=torch.double))
    for a, b in zip(rotation.get_wigner(unit), edge_rotation(unit, 2, rotation, mmax=1)):
        torch.testing.assert_close(a, b)
    rotation.wigner_inv_rescale[0, 6, 2] += .1
    with pytest.raises(ValueError, match="single inverse gain"):
        require_symmetry(analyze_symmetry(model), "rotation")
    with pytest.raises(ValueError, match="rotation_type"):
        WignerD(1, 2, wigner_type="direct", rotation_type="polar")


def test_recursive_chart_schema_and_stale_binding():
    from enerzyme.models.mp.recipe import check_recipe

    model = _model("tece")
    spec = model.recipe_spec
    spec["rotation_type"] = "polar"
    with pytest.raises(ValueError, match="recursive frame convention"):
        require_symmetry(analyze_symmetry(model), "rotation")
    check_recipe(spec)
    invalid = dict(spec, sphere_backend="fused")
    with pytest.raises(ValueError, match="rotation_type"):
        check_recipe(invalid)
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((HERE / "recipe.schema.json").read_text())
    jsonschema.validate(spec, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(invalid, schema)
