"""Independent changes of bond frames, physical reflections and finite-grid controls."""

from pathlib import Path

import pytest
import torch

from enerzyme.models import layers as L
from enerzyme.models.mp.recipe import analyze_symmetry, load_recipe, require_symmetry
from example.compiler.verify_frames import build_variant, errors, evaluate
from ..certification.test_model_symmetry import _batch, _forward, _model


@pytest.fixture(autouse=True)
def seeded_weights():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        yield


def test_attention_preserves_independent_transverse_rotations():
    spec = load_recipe(Path(__file__).resolve().parents[2] / "example/compiler/attention_so2.yaml")
    report = analyze_symmetry(spec)
    require_symmetry(report, "SE(3)", "permutation", "gauge")
    assert report["frames"]["independent_per_edge"]
    assert report["values"]["initial.s"]["inputs"] == ["initial.x"]
    assert report["values"]["0.exchange.local"]["gauge"] == "covariant"
    assert report["values"]["0.exchange.world"]["gauge"] == "invariant"
    with pytest.raises(ValueError, match="imaginary"):
        require_symmetry(report, "inversion")
    spec["sphere"]["mmax"] = 0
    require_symmetry(analyze_symmetry(spec), "E(3)", "gauge")
    spec["add_embeddings"] = ["charge_embedding"]
    with pytest.raises(ValueError, match="conditional"):
        require_symmetry(analyze_symmetry(spec), "rotation", output="atom_sphere_feature")
    del spec["add_embeddings"]
    spec["sphere_backend"] = "polar"
    require_symmetry(analyze_symmetry(spec), "E(3)", "gauge")
    with pytest.raises(ValueError, match="no edge frame"):
        require_symmetry(analyze_symmetry(_model()), "gauge")


def test_esen_gauge_does_not_imply_inversion():
    model, data = _model("esen"), _batch()
    for mode in (False, True):
        report = analyze_symmetry(model.train(mode))
        require_symmetry(report, "SE(3)", "permutation", "gauge")
        assert report["values"]["1.first.gates"]["checks"]["inversion"] == "certified"
        assert report["values"]["1.first.so2_conv_1"]["checks"]["inversion"] == "violated"
    assert max(errors(model, data).values()) < 1e-11
    out = _forward(model, data)
    inverted = _forward(model, dict(data, Ra=-data["Ra"], offsets=-data["offsets"]))
    assert (out["Fa"] + inverted["Fa"]).abs().max() > 1e-5
    model._name_mapping["edge_rot_mat"] = "vij_sr"
    with pytest.raises(ValueError, match="external edge frame"):
        require_symmetry(analyze_symmetry(model), "gauge")


def test_irreps_readout_requires_parity_match():
    model = _model("mace")
    model.post_sequence[0] = L.MACEEnergyReadout(feature_irreps="32x0e+32x1e", num_output_blocks=2)
    with pytest.raises(ValueError, match="irrep|layout"):
        require_symmetry(analyze_symmetry(model), "E(3)")


def test_equiformer_even_labels_on_polar_harmonics():
    model, data = _model("equiformer"), _batch()
    report = analyze_symmetry(model)
    require_symmetry(report, "SE(3)", "permutation")
    with pytest.raises(ValueError, match="inversion violated.*irreps_so3_harmonics"):
        require_symmetry(report, "E(3)")
    out = _forward(model, data)
    rotation = data["Ra"].new_tensor([[2, -1, 2], [2, 2, -1], [-1, 2, 2]]) / 3
    moved = _forward(model, dict(data, Ra=data["Ra"] @ rotation, offsets=data["offsets"] @ rotation))
    torch.testing.assert_close(moved["Fa"], out["Fa"] @ rotation, atol=1e-8, rtol=1e-8)
    inverted = _forward(model, dict(data, Ra=-data["Ra"], offsets=-data["offsets"]))
    assert (out["Fa"] + inverted["Fa"]).abs().max() > 1e-4
    # Changing the bias destination would seed a vector with a fixed direction.
    producer = next(m for m in model.pre_sequence if type(m) is L.EquiformerNodeEmbedding)
    projection = producer.embed.atom_type_lin
    projection.bias_slices[0] = slice(32, 64)
    with pytest.raises(ValueError, match="EquiformerNodeEmbedding"):
        require_symmetry(analyze_symmetry(model), "rotation")


def test_world_grid_has_no_independent_frame_obligation():
    spec = load_recipe(Path(__file__).resolve().parents[2] / "example/compiler/attention_so2.yaml")
    block = spec["blocks"]["exchange"]
    block["ops"].extend([
        ["world_grid", "s2_grid", "next_s", {"normalization": "integral"}],
        ["act", "silu", "world_grid"],
        ["projected", "s2_project", "act"],
    ])
    block["returns"]["s"] = "projected"
    report = analyze_symmetry(spec)
    require_symmetry(report, "permutation", "translation", "gauge")
    with pytest.raises(ValueError, match="rotation unknown.*s2_grid"):
        require_symmetry(report, "rotation")
    report = analyze_symmetry(spec, assume_spherical_activation=True)
    require_symmetry(report, "SE(3)", "gauge")
    assert report["outputs"]["atom_sphere_feature"]["gauge"] == "certified"
    spec["sphere_backend"] = "polar"
    report = analyze_symmetry(spec, assume_spherical_activation=True)
    require_symmetry(report, "SE(3)", "gauge")
    with pytest.raises(ValueError, match="imaginary"):
        require_symmetry(report, "inversion")


@pytest.mark.parametrize("name", ["equiformer_v2", "escn"])
def test_only_activation_is_assumed_in_the_full_energy_and_force_paths(name):
    model = _model(name)
    for mode in (True, False):
        model.train(mode)
        strict = analyze_symmetry(model)
        report = analyze_symmetry(model, assume_spherical_activation=True)
        assert analyze_symmetry(model) == strict
        require_symmetry(report, "SE(3)", "permutation", "gauge")
        with pytest.raises(ValueError, match="inversion violated.*so2_"):
            require_symmetry(report, "E(3)")
        sites = report["spherical_activation_assumptions"]
        assert len(sites) == 4
        assert {v["frame"] for v in sites.values()} == {"sphere", "local"}
        for field in ("E", "Fa"):
            assert strict["outputs"][field]["checks"]["rotation"] == "unknown"
            result = report["outputs"][field]
            assert result["checks"]["rotation"] == result["gauge"] == "assumed"
            assert result["checks"]["permutation"] == result["checks"]["translation"] == "certified"
            assert set(result["assumption_sites"]) == set(sites)
        if name == "escn":
            assert any(len(v["inputs"]) == 2 for v in sites.values())


def test_finite_grid_precision_is_independent_of_proof_status():
    default, data = build_variant(), _batch()
    precise = build_variant(resolution=(16, 17), precise=True)
    precise.load_state_dict(default.state_dict(), strict=True)
    for model in (default, precise):
        report = analyze_symmetry(model)
        require_symmetry(report, "translation", "permutation")
        with pytest.raises(ValueError, match="unknown.*Finite"):
            require_symmetry(report, "rotation")
        with pytest.raises(ValueError, match="gauge unknown.*s2_project"):
            require_symmetry(report, "gauge")
    residual = errors(default, data)
    assert residual["atom_sphere_feature"] > 1e-9 and residual["angle_derivative"] > 1e-12
    assert max(errors(precise, data).values()) < 1e-11


def test_gated_control_with_and_without_rotated_reduction():
    optimized, reference, data = build_variant(gated=True), build_variant(gated=True, optimize=False), _batch()
    reference.load_state_dict(optimized.state_dict(), strict=True)
    for model in (optimized, reference):
        report = analyze_symmetry(model)
        require_symmetry(report, "SE(3)", "permutation", "gauge")
        with pytest.raises(ValueError, match="inversion violated"):
            require_symmetry(report, "inversion")
        changes = model.recipe_plan["blocks"]["first"]["rewrites"]
        assert ("rotated_sum aggregate" in changes) == (model is optimized)
        assert max(errors(model, data).values()) < 1e-11

    def run(model):
        result, _, grads = evaluate(model, data, twist=True)
        names = (k for k, p in model.named_parameters() if p.requires_grad)
        return result | dict(zip(names, grads, strict=True))

    torch.testing.assert_close(run(optimized), run(reference), atol=1e-10, rtol=1e-9)
    # Shift one atom to its periodic image and compensate every incident edge.
    shift = torch.zeros_like(data["Ra"])
    shift[-1] = data["offsets"][-2]
    offsets = data["offsets"] + shift[data["idx_i"]] - shift[data["idx_j"]]
    wrapped = _forward(optimized, dict(data, Ra=data["Ra"] + shift, offsets=offsets))
    original = _forward(optimized, data)
    for key in ("E", "Fa"):
        torch.testing.assert_close(wrapped[key], original[key], atol=1e-12, rtol=1e-10)


@torch.no_grad()
@pytest.mark.parametrize("imaginary", [False, True])
def test_transverse_reflection_witnesses_and_real_controls(imaginary):
    from enerzyme.models.mp.equivariant.so2.focus import FocusSO2Linear
    from enerzyme.models.mp.equivariant.so2.program import OrderLinear
    from enerzyme.models.mp.equivariant.so2.utils import combine_complex_pair

    # m=0 rows followed by a single complex m=1 pair. Conjugation
    # fixes this input and negates the imaginary part of its image.
    linear = OrderLinear(1, 1, 1, 1)
    focus = FocusSO2Linear(1, 1, 1, 1)
    for module in (focus, linear):
        for param in module.parameters():
            param.zero_()
    linear.so2_m_linear[0].fc.weight[int(imaginary), 0] = 1
    focus.weight_m[0][0, 0, int(imaginary)] = 1
    x = torch.tensor([0., 0., 1., 0.]).reshape(1, 4, 1)
    pair = x[:, 2:]
    result = combine_complex_pair(pair * (not imaginary), pair * imaginary)
    for y in (linear(x)[:, 2:], focus(x[None])[0, :, 2:], result):
        assert torch.equal(y, pair.flip(1) if imaginary else pair)
        assert 2 * y[:, 1].item() == (2 if imaginary else 0)


def test_rotary_reflection_distinct_and_tied_ports():
    from enerzyme.models.mp.equivariant.so2.rotary import rotary_score
    from enerzyme.models.mp.recipe.symmetry import _source

    q = torch.tensor([0., 0., 1., 0.]).reshape(1, 4, 1)
    k = q.roll(1, 1)
    angle = torch.full((1, 1), torch.pi / 2)
    assert rotary_score(q, k, angle, 1, 1, 1).item() == pytest.approx(-1)
    assert rotary_score(q, -k, angle, 1, 1, 1).item() == pytest.approx(1)
    assert rotary_score(q, k, None, 1, 1, 1).equal(rotary_score(q, -k, None, 1, 1, 1))
    spec = _source(load_recipe(Path(__file__).resolve().parents[2] / "enerzyme/config/recipe_tece.yaml"), "FF01")
    ops = spec["blocks"]["first"]["ops"][0]["sequence"]
    score = next(op for op in ops if op[1] == "rotary_dot")
    assert analyze_symmetry(spec)["values"]["1.first.score"]["issue"]["status"] == "violated"
    ops.insert(ops.index(score), ["tied", "add", score[2], score[3]])
    score[2] = score[3] = "tied"
    assert "issue" not in analyze_symmetry(spec)["values"]["1.first.score"]


@pytest.mark.parametrize("backend", ["recursive", "quaternion"])
def test_quaternion_frame_residuals_on_smooth_charts(backend):
    from enerzyme.models.mp.equivariant.rotation.wigner_cg import init_edge_rot_mat_quaternion
    from enerzyme.models.mp.equivariant.rotation.wigner_quaternion import (
        WignerDCalculator, build_edge_quaternion, quaternion_multiply, quaternion_z_rotation, safe_norm,
    )
    from enerzyme.models.mp.recipe.spherical_bounds import quaternion_frame_bound

    calc = WignerDCalculator(2).double()
    eye = torch.eye(3, dtype=torch.double)

    def residuals(v):
        u = v / v.norm(dim=1, keepdim=True)
        if backend == "recursive":
            frame = init_edge_rot_mat_quaternion(v)
            direction, target = u, eye[1]
        else:
            q = build_edge_quaternion(v, safe_norm(v))
            roll = quaternion_z_rotation(torch.full_like(v[:, 0], .73))
            frame = calc.cartesian_frame(quaternion_multiply(roll, q))
            direction, target = u @ calc._basis_A.T, calc._basis_A[:, 2]
        return frame, (frame @ direction.unsqueeze(2)).squeeze(2) - target, frame.mT @ frame - eye

    raw = torch.tensor([[.31, -.65, .72], [-.1, .8, -.23], [.001, .002, -.99], [.002, -.99, .001]],
                       dtype=torch.double)
    for length in (.9, 1e-3, 1e-6):
        bounds = quaternion_frame_bound(length)
        v = 1.01 * length * torch.nn.functional.normalize(raw, dim=1)
        for t in eye:
            (_, a, b), (df, da, db) = torch.autograd.functional.jvp(residuals, v, t.expand_as(v))
            assert 0 < a.norm(dim=1).max() <= bounds["alignment"]
            assert 0 < torch.linalg.matrix_norm(b, 2).max() <= bounds["orthogonality"]
            assert da.norm(dim=1).max() <= bounds["alignment_jacobian"]
            assert torch.linalg.matrix_norm(db, 2).max() <= bounds["orthogonality_jacobian"]
            assert torch.linalg.matrix_norm(df, 2).max() <= bounds["frame_speed"]
    for invalid in (0., -1., float("nan"), float("inf"), True, 1e-320):
        with pytest.raises(ValueError):
            quaternion_frame_bound(invalid)


@pytest.mark.parametrize("degree", [1, 2])
def test_wigner_sum_axial_output_has_opposite_parity(degree):
    from enerzyme.models.mp.recipe.recouple import _product

    product = _product(2, 1, 1, 1, degree).double()
    with torch.no_grad():
        for weight in product.parameters():
            weight.fill_(1)
    direction = torch.tensor([[1., 0., 0.]], dtype=torch.double)
    feature = direction.new_zeros(1, 9, 1)
    feature[:, 2] = 1  # vector along y
    selection = torch.zeros(1, 1, dtype=torch.long)

    def apply(sign):
        return product(direction*sign, direction*0, feature*sign, direction.new_ones(1, 1, 1), selection)

    # The two allowed parities occur side by side on this same input.
    block = slice(degree**2, (degree+1)**2)
    a, b = apply(1), apply(-1)
    assert a[:, block].norm() > .1
    torch.testing.assert_close(b[:, block], (-1)**(degree+1)*a[:, block])
    control = slice(4, 9) if degree == 1 else slice(1, 4)
    assert a[:, control].norm() > .1
    torch.testing.assert_close(b[:, control], (-1)**(degree+1)*a[:, control])


def test_path_mix_selects_opposite_parities():
    from enerzyme.models.mp.equivariant.so2.paths import SO2PathMix
    from enerzyme.models.mp.recipe.axial import AxialFrame, _product

    frame = AxialFrame(2).double().eval()
    maps = SO2PathMix(frame.groups, 1, 1).double()
    h = torch.zeros(1, 9, 1, dtype=torch.double)
    h[:, 2] = 1
    p = h.new_tensor([[1., 0., 0.]])

    def apply(sign):
        return maps(_product(sign*p[:, :, None], sign*h, frame(sign*p[:, :, None])))

    with torch.no_grad():
        for layer in maps.out_linear:
            layer.weight.zero_()
        # Inputs of degree one are the second path at l_out=1
        # and the first at l_out=2.
        maps.out_linear[1].weight[0, 1] = 1
        maps.out_linear[2].weight[0, 0] = 1
    a, b = apply(1), apply(-1)
    assert a[:, 1:4].norm() > .1 and a[:, 4:].norm() > .1
    torch.testing.assert_close(a, b, atol=1e-8, rtol=1e-8)


def test_spin_pool_distinguishes_reversal_from_cyclic_shifts():
    from enerzyme.models.spinconv.interaction import ProjectedSpinConvolution

    layer = ProjectedSpinConvolution(1, 2, 2, 12, 1).double()
    x = torch.zeros(1, 1, 2, 12, dtype=torch.double)
    x[0, 0, 0, :2] = x.new_tensor([1., 2.])
    with torch.no_grad():
        layer.conv.bias.zero_()
        layer.conv.weight.zero_()
        layer.conv.weight[0, 0, :2] = x[0, 0, 0, :2]
    y = layer.pool_grid(x)
    torch.testing.assert_close(y, layer.pool_grid(x.roll(5, -1)))
    assert (y - layer.pool_grid(x.flip(-1))).abs().max() > 1e-8
    with torch.no_grad():
        layer.conv.weight[0, 0, 1] = 1  # reflection-symmetric kernel up to a shift
    torch.testing.assert_close(layer.pool_grid(x), layer.pool_grid(x.flip(-1)))
