"""Independent changes of bond frames, physical reflections and finite-grid controls."""

from pathlib import Path

import pytest
import torch

from enerzyme.models import layers as L
from enerzyme.models.mp.recipe import analyze_symmetry, load_recipe, require_symmetry
from example.compiler.verify_frames import build_variant, errors, evaluate
from test_model_symmetry import _batch, _forward, _model


@pytest.fixture(autouse=True)
def seeded_weights():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        yield


def test_attention_preserves_independent_transverse_rotations():
    spec = load_recipe(Path(__file__).resolve().parents[1] / "example/compiler/attention_so2.yaml")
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
    with pytest.raises(ValueError, match="gauge unknown"):
        require_symmetry(analyze_symmetry(spec), "gauge")
    with pytest.raises(ValueError, match="no edge frame"):
        require_symmetry(analyze_symmetry(_model()), "gauge")


def test_esen_gauge_does_not_imply_inversion():
    model, data = _model("esen"), _batch()
    for mode in (False, True):
        report = analyze_symmetry(model.train(mode))
        require_symmetry(report, "SE(3)", "permutation", "gauge")
        assert report["values"]["1.first.gates"]["checks"]["inversion"] == "certified"
        assert report["values"]["1.first.so2_conv_1"]["checks"]["inversion"] == "unknown"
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
    spec = load_recipe(Path(__file__).resolve().parents[1] / "example/compiler/attention_so2.yaml")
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
    with pytest.raises(ValueError, match="gauge unknown.*rotate"):
        require_symmetry(analyze_symmetry(spec, assume_spherical_activation=True), "gauge")


@pytest.mark.parametrize("name", ["equiformer_v2", "equiformer_v3", "escn"])
def test_only_activation_is_assumed_in_the_full_energy_and_force_paths(name):
    model = _model(name)
    for mode in (True, False):
        model.train(mode)
        strict = analyze_symmetry(model)
        report = analyze_symmetry(model, assume_spherical_activation=True)
        assert analyze_symmetry(model) == strict
        require_symmetry(report, "SE(3)", "permutation", "gauge")
        with pytest.raises(ValueError, match="inversion unknown.*so2_"):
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
        if name == "equiformer_v3":
            assert any(any(k.endswith(".gate_act") for k in v["inputs"]) for v in sites.values())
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
        with pytest.raises(ValueError, match="gauge unknown.*s2_grid"):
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
        with pytest.raises(ValueError, match="inversion unknown"):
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
