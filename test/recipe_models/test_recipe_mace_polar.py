"""MACE-POLAR-1 shares the explicit two-tap MACE graph and its native field readout."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from ..helpers.recipe_forces import fullgraph_forces
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline
from .test_recipe_mace import _match

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_mace_polar.yaml"


def _models(**field_options):
    layers, params = recipe_pipeline(CONFIG)
    defaults = deepcopy(get_ff_core("mace_polar")[2])
    for chain in (layers, defaults):
        field = next(layer for layer in chain if layer["name"] == "PolarField")
        field.setdefault("params", {}).update(field_options)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(48)
        native = build("mace_polar", defaults).double()
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            assert native.feature_spec == recipe.feature_spec
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
        bound = build("mace_polar", defaults, dict(get_ff_core("mace_polar")[1], block_backend="recipe")).double()
        bound.load_state_dict(native.state_dict(), strict=True)
        variants.insert(0, (bound, list(zip(native.parameters(), bound.parameters(), strict=True))))
    return native, variants


def _batch(case):
    mols = random_molecules(107, [1] if case == "isolated" else [5, 4, 1], density=0.12)
    for mol, charge, spin in zip(mols, [1., -1., 0.], [1., 2., 0.]):
        mol.update(Q=charge, S=spin)
    batch = make_batch(mols)
    if case == "directed":
        keep = batch["idx_i"] < batch["idx_j"]
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][keep]
    if case == "far":
        with torch.no_grad():
            batch["Ra"][0, 0] += 15
    return batch


def _evaluate(model, batch, *, compiled=False):
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, batch) if compiled else forward(model, batch, torch.float64, train=True)
    loss = out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()
    loss += out["dipole"].square().mean() + out["spin_multipole"].square().mean()
    loss.backward()
    fields = ("rbf", "atom_feature", "Ea", "Qa", "Sa", "dipole", "spin_multipole",
              "E_coulomb_a", "E_nonlocal_a", "E", "Fa")
    return {k: out[k].detach() for k in fields}


@pytest.fixture(scope="module")
def stack():
    return _models()


def test_auto_field_tensor_checkpoint_and_legacy_replay():
    from enerzyme.models.mace.polar import PolarFieldLayer

    def field(model):
        return next(layer for layer in model.post_sequence if isinstance(layer, PolarFieldLayer))

    source, variants = _models()
    bound = variants[0][0]
    assert field(source).electrostatics_backend == "analytic"
    assert all(field(model).electrostatics_backend == "analytic" for model, _ in variants)
    marked = dict(source.state_dict())
    legacy = {k: v for k, v in marked.items() if not k.endswith("._analytic_field")}
    assert len(legacy) + 1 == len(marked)
    with pytest.warns(UserWarning, match="legacy displaced"):
        bound.load_state_dict(legacy, strict=True)
    assert field(bound).electrostatics_backend == "displaced"
    field(source).electrostatics_backend = "displaced"
    batch = _batch("charged")
    reference = _evaluate(source, batch)
    replay = _evaluate(bound, batch)
    for key in ("E", "Fa", "dipole"):
        torch.testing.assert_close(reference[key], replay[key], atol=1e-9, rtol=1e-9)
    bound.load_state_dict(marked, strict=True)
    assert field(bound).electrostatics_backend == "analytic"
    bound.load_state_dict(dict(source.state_dict()), strict=True)
    assert field(bound).electrostatics_backend == "displaced"


@pytest.mark.parametrize("case", ["charged", "directed", "far", "isolated"])
def test_mace_polar(stack, case):
    native, variants = stack
    batch = _batch(case)
    expected = _evaluate(native, batch)
    assert expected["atom_feature"].shape == (len(batch["Za"]), 128, 2)
    assert expected["spin_multipole"].shape == (len(batch["Za"]), 2, 4)
    if case == "far":
        assert expected["Fa"][0].norm() > 0
    if case != "isolated":
        for atom, key in (("Qa", "Q"), ("Sa", "S")):
            total = torch.zeros(3, dtype=torch.double).index_add_(0, batch["batch_seg"], expected[atom])
            torch.testing.assert_close(total, batch[key].reshape(-1), atol=1e-9, rtol=1e-9)
    for model, pairs in variants:
        for enabled in (False, True):
            actual = _evaluate(compile_layers(model, enabled=enabled), batch)
            torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
            for p, q in pairs:
                torch.testing.assert_close(q.grad, p.grad, atol=1e-8, rtol=1e-8)


def test_analytic_single_update():
    native, variants = _models(electrostatics_backend="analytic", num_update=1)
    batch = _batch("charged")
    expected = _evaluate(native, batch)
    for model, pairs in (variants[0], variants[-1]):
        assert len(model.post_sequence[2].updates) == 1
        actual = _evaluate(model, batch)
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
        for p, q in pairs:
            torch.testing.assert_close(q.grad, p.grad, atol=1e-8, rtol=1e-8)


def test_open_boundary(stack):
    batch = _batch("charged")
    batch["pbc"] = torch.ones((3, 3), dtype=torch.bool)
    for model, _ in stack[1]:
        with pytest.raises(NotImplementedError, match="periodic"):
            _evaluate(model, batch)


@pytest.mark.parametrize("index", [0, -1], ids=["bound", "standalone"])
def test_mace_polar_compiles(stack, index):
    model, _ = stack[1][index]
    batch = _batch("charged")
    assert model._joint_cpu_force_inference
    try:
        torch.compiler.reset()
        expected = _evaluate(model, batch)
        grads = [p.grad for p in model.parameters()]
        actual = _evaluate(model, batch, compiled=True)
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close([p.grad for p in model.parameters()], grads, atol=1e-8, rtol=1e-8)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fukui_guard_is_limited_to_fp32_training(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from enerzyme.diagnostics.audit.forces import step

    native, variants = _models()
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in _batch("charged").items()}
    assert not build("mace")._native_force_training_dtypes
    assert native._native_force_training_dtypes == (torch.float32,)
    model = variants[0][0].float().to(device)
    assert variants[-1][0]._native_force_training_dtypes == model._native_force_training_dtypes == (torch.float32,)
    graphs = []

    def record(graph, inputs):
        graphs.append(graph)
        return graph.forward

    try:
        torch.compiler.reset()
        runner = torch.compile(model, backend=record)
        expected = step(model, model, batch, torch.float32)
        actual = step(model, runner, batch, torch.float32)
        assert not graphs
        tolerance = 0 if device == "cpu" else 5e-4
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        expected = step(model, model, batch, torch.float32, "inference")
        actual = step(model, runner, batch, torch.float32, "inference")
        assert any(n.target in (torch.einsum, torch.tensordot) for g in graphs for n in g.graph.nodes)
        torch.testing.assert_close(actual, expected, rtol=5e-4, atol=5e-4)
    finally:
        torch.compiler.reset()


def test_charged_fp32_retained_derivatives_use_aot(monkeypatch):
    from enerzyme.models.layers import compiled_grad
    from enerzyme.diagnostics.audit.forces import step

    chosen = []
    make_runner = compiled_grad._coordinate_vjp_runner

    def record(backend):
        chosen.append(backend)
        return make_runner(backend)

    monkeypatch.setattr(compiled_grad, "_coordinate_vjp_runner", record)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(142)
        model = build("mace_polar", build_params=dict(get_ff_core("mace_polar")[1], block_backend="recipe")).float()
    molecules = random_molecules(107, [5, 4], density=0.12)
    molecules[0].update(Q=1., S=1.)
    molecules[1].update(Q=-1., S=2.)
    batch = make_batch(molecules, torch.float32)
    torch.compiler.reset()
    try:
        expected = step(model, model, batch, torch.float32, "inference")
        actual = step(model, torch.compile(model), batch, torch.float32, "inference")
        assert chosen == ["aot_eager"]
        torch.testing.assert_close(actual, expected, rtol=5e-4, atol=5e-4)
    finally:
        torch.compiler.reset()


def test_mace_polar_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((CONFIG.parent / "recipes" / "recipe.schema.json").read_text())
    _, params = recipe_pipeline(CONFIG)
    spec = dict(params["recipe"], channels=32, num_rbf=8, cutoff=5.)
    jsonschema.Draft202012Validator(schema).validate(spec)
    check_recipe(spec)
