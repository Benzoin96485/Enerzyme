"""A global gain must be constant within each degree to commute with rotations."""

import json

import pytest
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.equivariant.indexing import build_full_inv_rescale
from enerzyme.models.mp.equivariant.rotation.wigner_quaternion import WignerDCalculator
from enerzyme.models.mp.recipe import analyze_symmetry, check_recipe, require_gradient_consistency, require_symmetry
from enerzyme.models.presets import default_params
from enerzyme.diagnostics.audit.forces import _activate_zero_matrices
from scripts.audits.check_dpa4_inverse_gain import run
from enerzyme.diagnostics.harness import forward, make_batch, random_molecules
from .test_model_symmetry import CONFIG, _entry, _model
from ..recipe_models.test_recipe_dpa4 import _activate, _map, _step


def test_inverse_gain_commutator_on_lifted_zonal_input():
    # A genuine rotation and a surviving m=0 column suffice. Neither
    # numerical frame regularization nor spherical sampling enters here.
    q = torch.tensor([[1., 1., 0., 0.]], dtype=torch.double)
    rotation = WignerDCalculator(2, eps=0).double()(q / q.norm())[0][0]
    x = torch.eye(9, dtype=torch.double)[:, 6]

    def defect(mode, mmax=1):
        g = torch.from_numpy(build_full_inv_rescale(2, mmax, mode))
        return g * (rotation @ x) - rotation @ (g * x)

    assert defect("retained").abs().max() > .1
    torch.testing.assert_close(defect("degree"), torch.zeros_like(x), atol=1e-14, rtol=0)
    torch.testing.assert_close(defect("retained", 2), torch.zeros_like(x), atol=1e-14, rtol=0)


def _legacy_inline():
    recipe = _entry("dpa4")["build_params"]["recipe"]
    del recipe["inverse_rescale"]
    return _model("dpa4", recipe=recipe)


@pytest.mark.parametrize("backend", ["native", "recipe", "inline"])
def test_inverse_gain_premises_and_live_table(backend):
    if backend == "inline":
        m = _model("dpa4")
        gain = m.embed.rotation.inv_rescale_full
    else:
        m = _model("dpa4", backend)
        gain = m.blocks[0].module.so2_conv.inverse_gain
    m.eval()
    report = analyze_symmetry(m)
    require_gradient_consistency(report)
    gains = {n["literal"]["inverse_rescale"] for n in report["values"].values() if n["operation"] == "rotate_inv"}
    assert gains == {"degree"}
    assert report["outputs"]["Fa"]["checks"]["rotation"] == "unknown"
    assumed = analyze_symmetry(m, assume_spherical_activation=True)
    assert assumed["outputs"]["Fa"]["checks"]["rotation"] == "conditional"
    with pytest.raises(ValueError, match="positive epsilon"):
        require_symmetry(assumed, "rotation")
    gain[-1] = 1
    with pytest.raises(ValueError, match="inv_rescale_full"):
        require_gradient_consistency(analyze_symmetry(m))


def test_inverse_gain_option_and_unscaled_transpose():
    model = _legacy_inline()
    spec = model.recipe_spec
    for backend, gain in [("quaternion", "bad"), ("fused", "degree")]:
        with pytest.raises(ValueError, match="inverse_rescale"):
            check_recipe(dict(spec, sphere_backend=backend, inverse_rescale=gain))
    report = analyze_symmetry(spec)
    for node in report["values"].values():
        if node["operation"] == "rotate_inv":
            assert node["literal"]["inverse_rescale"] == "retained"
            assert node["issue"]["status"] == "violated" and node["issue"]["actions"] == ["rotation"]
        if node["operation"] == "rotate_transpose":
            assert node["issue"]["status"] == "conditional"
    full = analyze_symmetry(dict(spec, sphere=dict(spec["sphere"], mmax=2)))
    assert "unsupported" not in full
    assert all(n["issue"]["status"] == "conditional" for n in full["values"].values()
               if n["operation"] == "rotate_inv")
    # Removing the backend from the public metadata cannot erase the
    # anisotropic map in an already built model.
    spec.pop("sphere_backend")
    with pytest.raises(ValueError, match="quaternion backend"):
        require_gradient_consistency(analyze_symmetry(model))


def test_gain_schema_requires_the_corresponding_backend():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((CONFIG / "recipes/recipe.schema.json").read_text())
    spec = _model("dpa4").recipe_spec
    jsonschema.validate(spec, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(dict(spec, sphere_backend="fused"), schema)


def test_checkpoint_loading_and_degree_gain_response():
    torch.manual_seed(188)
    old = _model("dpa4", "native", inverse_rescale="retained")
    _activate(old)
    native = _model("dpa4", "native", inverse_rescale="degree")
    bound = _model("dpa4", "recipe", inverse_rescale="degree")
    inline = _model("dpa4")
    fused = _model("dpa4", "native", inverse_rescale="degree", use_fused_edges=True)
    for model in (native, bound, fused):
        with pytest.warns(UserWarning, match="inverse_rescale=degree"):
            model.load_state_dict(old.state_dict(), strict=True)
        gains = model.blocks[0].module.so2_conv.inverse_gain
        torch.testing.assert_close(gains, inline.embed.rotation.inv_rescale_full)
        assert gains[-1] > 1
    pairs = _map(native, inline)
    batch = make_batch(random_molecules(14, [5, 2]))
    expected = _step(native, batch)
    for other in (bound, inline, fused):
        torch.testing.assert_close(_step(other, batch), expected, atol=1e-8, rtol=1e-8)
    for p, q in pairs:
        torch.testing.assert_close(q.grad, p.grad, atol=1e-8, rtol=1e-8)
    assert not torch.allclose(_step(old, batch)["Fa"], expected["Fa"])


def test_dpa4_active_rotation_counterexample():
    torch.manual_seed(105)
    old = _model("dpa4", "native", inverse_rescale="retained").eval()
    _activate_zero_matrices(old, .02)
    corrected = _model("dpa4", "native", inverse_rescale="degree").eval()
    with pytest.warns(UserWarning, match="inverse_rescale=degree"):
        corrected.load_state_dict(old.state_dict(), strict=True)
    sample, = random_molecules(42, [5], density=.14)
    x = torch.from_numpy(sample["Ra"])
    axes = x.new_tensor([.37, -.18, .86]).expand(3, 3)
    rotation = torch.linalg.matrix_exp(torch.linalg.cross(axes, torch.eye(3, dtype=x.dtype), dim=-1))

    def force(model, positions):
        batch = make_batch([dict(sample, Ra=positions.numpy())])
        return forward(model, batch, torch.double)["Fa"].detach().squeeze()

    def error(model):
        return (force(model, x @ rotation.T) - force(model, x) @ rotation.T).abs().max()

    assert error(old) > 1.e-3
    assert error(corrected) < 1.e-4


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_explicit_legacy_gain_and_reverse_load(backend):
    params, layers = default_params("dpa4")
    params["block_backend"] = backend
    del next(layer["params"] for layer in layers if layer["name"] == "Core")["inverse_rescale"]
    old = build_model("dpa4", layers, params, verbose=0).double().eval()
    assert old.blocks[0].module.so2_conv.inverse_rescale == "retained"
    current = _model("dpa4", backend).eval()
    assert current.blocks[0].module.so2_conv.inv_rescale_full[-1] > 1
    state = current.state_dict()
    with pytest.warns(UserWarning, match="inverse_rescale=retained"):
        old.load_state_dict(state, strict=True)
    assert old.blocks[0].module.so2_conv.inv_rescale_full[-1] == 1
    report = analyze_symmetry(old, assume_spherical_activation=True)
    require_gradient_consistency(report)
    assert report["outputs"]["E"]["checks"]["rotation"] == "violated"
    assert current.blocks[0].module.so2_conv.inv_rescale_full[-1] > 1


def test_one_bond_reproducer_with_full_order_control():
    old, complete = run("retained")
    assert old["message_norm"] == pytest.approx(2 * (5 / 3)**.5)
    assert old["zero_gain_norm"] == complete["zero_gain_norm"] == 0.
    assert old["relative_message_error"] == pytest.approx(.195205, abs=1e-6)
    assert old["commutator"] > .25
    for row in [complete, *run("degree")]:
        assert row["commutator"] == 0
        assert row["relative_message_error"] < 1e-12
