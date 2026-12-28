"""Check source proofs against live layer bindings and independent E/F transformations."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from enerzyme.models import layers as L
from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import analyze_symmetry, load_recipe, require_symmetry
from enerzyme.models.mp.recipe.__main__ import main
from enerzyme.models.presets import default_params

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme/config"


def _entry(name):
    return load_recipe(CONFIG / f"recipe_{name}.yaml")["Modelhub"]["internal_FFs"]["FF01"]


def _model(name="painn", backend="inline", **options):
    if backend == "inline":
        entry = _entry(name)
        preset, params, layers = "recipe", entry["build_params"], entry["layers"]
        params.update(options)
    else:
        params, layers = default_params(name)
        preset = name
        params["block_backend"] = backend
        next(layer for layer in layers if layer["name"] == "Core")["params"].update(options)
    return build_model(preset, layers, params, verbose=0).double()


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_local_precision_preserves_scalar_projection_contract(backend):
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.precision_core import _WideProjection, core_regions
    from enerzyme.models.mp.recipe import analyze_rewrites, explain_continuity

    net = _model("schnet", backend).float().eval()
    span = next(r for r in core_regions(net) if r.projection and r.projection.endswith("message.pre"))
    span.install(net)
    require_symmetry(analyze_symmetry(net), "E(3)", "permutation")

    assert explain_continuity(net)["status"] == "guarded"
    compile_layers(net)
    assert analyze_rewrites(net, layers=net.layer_plan)["status"] == "certified"
    compile_layers(net, enabled=False)

    class OtherProjection(_WideProjection):
        def forward(self, x):
            return super().forward(x).roll(1, 0)

    net.set_submodule(span.projection, OtherProjection(net.get_submodule(span.projection)))
    assert explain_continuity(net)["status"] == "unknown"
    with pytest.raises(ValueError, match="Unverified scalar filter"):
        require_symmetry(analyze_symmetry(net), "permutation")


def _batch():
    pos = torch.tensor([[.14, .67, .25], [1.41, .25, .17], [.25, 1.52, .5], [.15, .2, 1.44],
                        [1.44, 1.0, .3], [2.3, .45, .62]], dtype=torch.float64)
    batch = torch.tensor([0, 0, 0, 0, 1, 1])
    i, j = torch.where((batch[:, None] == batch) & ~torch.eye(len(pos), dtype=torch.bool))
    # A periodic image pair. Its image must rotate with the coordinates.
    offsets = torch.zeros_like(pos[i])
    offsets[-2] = pos.new_tensor([.0, 1., .25])
    offsets[-1] = -offsets[-2]
    return dict(Ra=pos, Za=torch.tensor([8, 1, 6, 7, 6, 1]), idx_i=i, idx_j=j,
                offsets=offsets, batch_seg=batch, N=[4, 2], Q=pos.new_tensor([1., -1.]))


def _forward(model, data):
    return model(dict(data, Ra=data["Ra"].detach().clone().requires_grad_()))


@pytest.mark.parametrize("name,backend", [
    ("painn", "inline"), ("painn", "native"), ("painn", "recipe"),
    ("schnet", "inline"), ("schnet", "native"), ("schnet", "recipe"),
    ("dimenetpp", "inline"), ("newtonnet_repo", "inline"), ("dimenet", "inline"), ("newtonnet", "inline"),
    ("tensornet", "inline"), ("tensornet2", "inline"), ("camp", "inline"),
    ("mace", "inline"), ("botnet", "inline"), ("nequip", "inline"), ("equflash", "inline"),
    ("alignn", "inline"), ("allegro", "inline"), ("dpa3", "inline"), ("et", "inline"),
    ("visnet", "inline"), ("quinnet", "inline"), ("freecg", "inline"), ("reann", "inline"),
    ("equireann", "inline"), ("so3krates", "inline"), ("eqnorm", "inline"), ("nequix", "inline"),
    ("m3gnet", "inline"), ("mattersim", "inline"), ("physnet", "inline"), ("geodite", "inline"),
    ("facto", "inline"), ("tace", "inline"), ("grace", "inline"), ("grace_fs", "inline"),
    ("equflashv2", "inline"), ("hyff", "inline"), ("cace", "inline"), ("cace_ethanol", "inline"),
    ("leftnet", "inline"), ("so3lr", "inline"), ("spookynet", "inline"),
    ("chgnet", "inline"), ("gemnet", "inline"), ("gemnet_q", "inline"),
    ("dpa4c", "inline"), ("visnet_pima", "inline"),
])
def test_end_to_end_energy_force_and_gradient(name, backend):
    # DimeNet's semi-orthogonal readout also draws from NumPy.
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            np.random.seed(105)
            torch.random.default_generator.manual_seed(105)
            model = _model(name, backend)
    finally:
        np.random.set_state(numpy_state)
    before = torch.get_rng_state()
    assert not model.post_sequence[-2].adapted_relevant_fields
    report = analyze_symmetry(model)
    assert not model.post_sequence[-2].adapted_relevant_fields
    assert torch.equal(torch.get_rng_state(), before)
    assert report["scope"] == "model_source" and report["training"]
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert set(report["outputs"]) == {"E", "Fa"}
    require_symmetry(report, "E(3)", "permutation")
    nodes = report["values"]
    force = nodes[report["outputs"]["Fa"]["inputs"][0]]
    assert force["rule"] == "force" and "input.Ra" in force["inputs"]
    assert report["outputs"]["E"]["inputs"][0] in force["inputs"]
    assert report["outputs"]["Fa"]["source_port"]["irrep"] == "1o"
    if name == "schnet":
        terms = report["layers"][-2]["inputs"]
        assert set(terms) >= {"Ea", "E_ele_a", "E_disp_a"}
        assert nodes[terms["E_ele_a"]]["rule"] == "coulomb"
        assert nodes[terms["E_disp_a"]]["rule"] == "dispersion"
        dipole = next(v for v in nodes.values() if v["rule"] == "dipole")
        assert dipole["checks"]["translation"] == "conditional"
    if name in ("dimenetpp", "dimenet"):
        assert any(v["rule"] == "angular" and any(k.endswith(".triplet_rbf") for k in v["inputs"])
                   for v in nodes.values())
    if name == "dimenet":
        assert nodes["1.layer0.paths"]["rule"] == "bilinear"
    if name == "newtonnet":
        assert nodes["0.layer0.next_atom"]["operation"] == "sub"
    if name in ("tensornet", "tensornet2"):
        assert report["representations"]["matrix"]["inversion"] == "transpose"
        assert report["representations"]["cartesian:2"]["inversion"] == 1
        if name == "tensornet2":
            assert "E_coul_a" in report["layers"][-2]["inputs"]
            assert "input.batch_seg" in nodes["0.seed.corrected"]["inputs"]
    if name in ("mace", "botnet"):
        assert nodes["Core.atom_feature"]["port"]["irrep"] == "irreps:" + str(model.post_sequence[0].feature_irreps)
        assert nodes["post_sequence[0].Ea"]["rule"] == "irrep_readout"
        assert "input.Za" in nodes["0.first.input.attributes"]["inputs"]

    data = _batch()
    if name == "leftnet":
        # Centering a two-atom molecule makes the frame's cross axis zero.
        # Test the force-loss derivative away from this singularity.
        data["batch_seg"] = torch.tensor([0, 0, 0, 1, 1, 1])
        data["N"] = [3, 3]
        data["idx_i"], data["idx_j"] = torch.where(
            (data["batch_seg"][:, None] == data["batch_seg"]) & ~torch.eye(6, dtype=torch.bool))
        data["offsets"] = data["offsets"].new_zeros((12, 3))
    coords = data["Ra"]
    rotation = coords.new_tensor([[2, -1, 2], [2, 2, -1], [-1, 2, 2]]) / 3
    translation = coords.new_tensor([[.15, 1., -.75], [-2., 1., .62]])
    perm = torch.tensor([1, 2, 0, 3, 5, 4] if name == "leftnet" else [3, 1, 0, 2, 5, 4])
    inverse = torch.argsort(perm)
    ref = _forward(model, data)
    assert ref["Fa"].norm() > 1e-8
    assert analyze_symmetry(model) == report  # Dynamic reduction has now seen the actual input keys.

    def gradients(result):
        loss = result["E"].sum() + result["Fa"].square().mean()
        return torch.autograd.grad(loss, tuple(p for p in model.parameters() if p.requires_grad), allow_unused=True)

    grads = gradients(ref)
    for sign in (1, -1):
        matrix = sign * rotation
        transformed = dict(data, Ra=coords[perm] @ matrix + translation[data["batch_seg"]], Za=data["Za"][perm],
                           idx_i=inverse[data["idx_i"].flip(0)], idx_j=inverse[data["idx_j"].flip(0)],
                           offsets=data["offsets"].flip(0) @ matrix)
        result = _forward(model, transformed)
        torch.testing.assert_close(result["E"], ref["E"], atol=1e-9, rtol=1e-8)
        torch.testing.assert_close(result["Fa"], ref["Fa"][perm] @ matrix, atol=1e-9, rtol=1e-8)
        if name in ("tensornet", "tensornet2"):
            tensor = ref["atom_tensor_feature"][perm]
            if sign < 0:
                tensor = tensor.transpose(1, 2)
            expected_tensor = torch.einsum("ai,nabc,bj->nijc", matrix, tensor, matrix)
            torch.testing.assert_close(result["atom_tensor_feature"], expected_tensor, atol=1e-10, rtol=1e-9)
        if name == "mace":
            sphere = ref["atom_sphere_feature"][perm]
            expected_vector = torch.einsum("nic,ij->njc", sphere[:, 1:4], matrix)
            torch.testing.assert_close(result["atom_sphere_feature"][:, 1:4], expected_vector, atol=1e-9, rtol=1e-8)
        # Compare every parameter tensor at its own scale. In the untrained
        # DimeNet stack the force-loss gradient reaches 1e9 on this geometry.
        for actual, expected in zip(gradients(result), grads, strict=True):
            if expected is None:
                assert actual is None
                continue
            scale = max(1., expected.abs().max().item()) if expected.numel() else 1.
            torch.testing.assert_close(actual, expected, atol=1e-9 * scale, rtol=0)
        if name == "schnet":
            expected = ref["M2"] @ matrix + data["Q"][:, None] * translation
            torch.testing.assert_close(result["M2"], expected, atol=1e-9, rtol=1e-8)
    model.eval()
    evaluation = analyze_symmetry(model)
    assert not evaluation["training"]
    require_symmetry(evaluation, "E(3)", "permutation", output="Fa")
    # Independent central difference on the very energy field read by Force.
    h = 1e-6
    delta = torch.zeros_like(coords)
    delta[0, 1] = h
    plus, minus = (_forward(model, dict(data, Ra=coords + step * delta))["E"].sum() for step in (1, -1))
    torch.testing.assert_close(-(plus - minus)/(2*h), ref["Fa"][0, 1], atol=2e-7, rtol=1e-5)


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_tied_and_ablated_schedule(backend):
    core = _model(backend=backend, shared_interactions=True, shared_filters=True, num_interactions=4,
                  epsilon=0.125, propagate_vectors=False, use_vector_scalar_product=False)
    report = analyze_symmetry(core)
    require_symmetry(report, "E(3)", "permutation")
    assert [step["module"] for step in report["steps"]] == ["blocks.0"] * 4
    assert [step["filter_slice"] for step in report["steps"]] == [0] * 4
    assert report["values"]["3.step.length"]["literal"] == 0.125
    assert "0.step.direct" in report["values"] and "0.step.inner" not in report["values"]
    if backend == "recipe":
        core.block_recipe["schedule"].pop()
        with pytest.raises(ValueError, match="schedule"):
            require_symmetry(analyze_symmetry(core), "E(3)")


def test_source_violation_reaches_the_energy_and_force():
    from enerzyme.diagnostics import assess

    spec = _entry("painn")["build_params"]["recipe"]
    blocks = spec["blocks"]
    spec["schema"] = 2
    blocks["layer1"] = deepcopy(blocks["layer1"])
    blocks["layer1"]["ops"][14][-1] = "l1"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(417)
        model = _model(recipe=spec)
    report = analyze_symmetry(model)
    require_symmetry(report, "permutation", "inversion", "translation")
    for field in ("E", "Fa"):
        with pytest.raises(ValueError, match="layer1.*norm.*Core.atom_feature.*Ea.*E"):
            require_symmetry(report, "SO(3)", output=field)
        trace = report["outputs"][field]["diagnostics"][0]["trace"]
        assert trace[0] == "1.layer1.length" and trace[-1].endswith("." + field)
    assessment = assess(model)
    for field in ("E", "Fa"):
        issue, = assessment["contracts"][field]["issues"]
        assert issue["operation"] == "norm" and issue["actions"] == ["rotation"]
        assert issue["trace"][0] == "1.layer1.length" and issue["trace"][-1].endswith("." + field)
        assert issue["occurrences"] == 1
    data = _batch()
    rotation = data["Ra"].new_tensor([[2, -1, 2], [2, 2, -1], [-1, 2, 2]]) / 3
    rotated = dict(data, Ra=data["Ra"] @ rotation, offsets=data["offsets"] @ rotation)
    before, after = _forward(model, data), _forward(model, rotated)
    assert (before["E"] - after["E"]).abs().max() > 1e-6
    assert (before["Fa"] @ rotation - after["Fa"]).abs().max() > 1e-6
    model.recipe_spec["blocks"]["layer1"]["ops"][14][-1] = 1e-8
    with pytest.raises(ValueError, match="differs from the program"):
        require_symmetry(analyze_symmetry(model), "rotation")


class _AxisTerm(L.BaseFFLayer):
    def __init__(self, target):
        super().__init__(input_fields={"Ra"}, output_fields={target})

    def get_output(self, Ra):
        return {next(iter(self._output_fields)): Ra[:, 0]}


def test_structure_calibration_accepts_only_fixed_scalar_buffers():
    model = _model()
    reduce = L.EnergyReduceLayer(atomic_scale=-0.125, molecular_shift=-2.)
    model.post_sequence[-2] = reduce
    for action in ("rotation", "permutation", "translation"):
        require_symmetry(analyze_symmetry(model), action)
    # A value per atom could distinguish permutations in a fixed size batch.
    reduce.atomic_scale = torch.tensor([1., 2.])
    with pytest.raises(ValueError, match="EnergyReduce"):
        require_symmetry(analyze_symmetry(model), "permutation")
    reduce.atomic_scale = torch.tensor(1.)
    reduce.molecular_shift = torch.tensor(float("inf"))
    with pytest.raises(ValueError, match="EnergyReduce"):
        require_symmetry(analyze_symmetry(model), "rotation")


def test_first_call_dynamic_energy_inputs_and_mode_guards():
    model = _model()
    term = _AxisTerm("E_lab_a")
    term.eval_only = True
    model.post_sequence.insert(1, term)
    require_symmetry(analyze_symmetry(model), "E(3)", "permutation")
    model.eval()
    report = analyze_symmetry(model)
    assert "E_lab_a" in report["layers"][-2]["inputs"]
    with pytest.raises(ValueError, match=r"_AxisTerm.*E_lab_a.*\.E.*Fa"):
        require_symmetry(report, "rotation", output="Fa")
    result = _forward(model, _batch())
    assert "E_lab_a" in result
    assert report == analyze_symmetry(model)
    # An auxiliary output with no consumer never reaches the energy.
    model = _model()
    model.post_sequence.insert(1, _AxisTerm("debug"))
    require_symmetry(analyze_symmetry(model), "rotation")


def test_provider_binding_follows_field_versions():
    model = _model()
    basis = model.pre_sequence[2]
    basis.reset_field_name(rbf="basis")
    with pytest.raises(ValueError, match="No active producer for rbf"):
        require_symmetry(analyze_symmetry(model), "rotation")
    model._name_mapping["rbf"] = "basis"
    require_symmetry(analyze_symmetry(model), "E(3)")
    model.pre_sequence.append(_AxisTerm("atom_embedding"))
    with pytest.raises(ValueError, match="_AxisTerm.*initial.x"):
        require_symmetry(analyze_symmetry(model), "rotation")
    # A later known writer completely overwrites the untrusted version.
    model.pre_sequence.append(L.RandomAtomEmbedding(94, 128))
    require_symmetry(analyze_symmetry(model), "E(3)")


def test_force_target_and_hidden_hooks_are_checked():
    model = _model()
    model.post_sequence[-1].reset_field_name(E="Ea")
    report = analyze_symmetry(model)
    require_symmetry(report, "rotation", output="E")
    with pytest.raises(ValueError, match="Expected E"):
        require_symmetry(report, "rotation", output="Fa")
    model = _model(backend="native")
    with model.blocks[0].update.register_forward_hook(lambda *args: None):
        with pytest.raises(ValueError, match="hook"):
            require_symmetry(analyze_symmetry(model), "rotation")
    model = _model()
    model.post_sequence[-1].get_Fa = lambda E, Ra: Ra
    with pytest.raises(ValueError, match="ForceLayer"):
        require_symmetry(analyze_symmetry(model), "rotation", output="Fa")
    model = _model(backend="native")
    model.blocks[1].update.mu_channel_mix.bias = torch.nn.Parameter(torch.ones(256))
    with pytest.raises(ValueError, match="bias-free"):
        require_symmetry(analyze_symmetry(model), "rotation")


def test_provider_ports_and_undeclared_writes():
    model = _model()
    model.pre_sequence.append(L.RandomAtomEmbedding(94, 127))
    with pytest.raises(ValueError, match="127.*expected.*128"):
        require_symmetry(analyze_symmetry(model), "rotation")
    model.pre_sequence[-1] = L.BesselRBFLayer(19, 5., flavor="painn", apply_cutoff_fn=False)
    with pytest.raises(ValueError, match="19.*expected.*20"):
        require_symmetry(analyze_symmetry(model), "rotation")
    model = _model()
    debug = _AxisTerm("debug")
    debug._forward = lambda data: dict(data, E=data["Ra"][:, 0])
    model.post_sequence.append(debug)
    with pytest.raises(ValueError, match="undeclared fields"):
        require_symmetry(analyze_symmetry(model), "rotation")
    model = _model()
    model._name_mapping["atom_vector_feature"] = "atom_feature"
    with pytest.raises(ValueError, match="Multiple Core outputs"):
        require_symmetry(analyze_symmetry(model), "rotation")


def test_optional_embedding_presence_changes_the_dependencies():
    spec = _entry("painn")["build_params"]["recipe"]
    spec.update(schema=2, add_embeddings=["charge_embedding"])
    model = _model(recipe=spec)
    require_symmetry(analyze_symmetry(model), "E(3)")
    model.pre_sequence.append(_AxisTerm("charge_embedding"))
    with pytest.raises(ValueError, match="charge_embedding.*initial.x"):
        require_symmetry(analyze_symmetry(model), "rotation")


def test_force_is_for_the_final_energy_and_original_points():
    model = _model()
    model.post_sequence.append(L.EnergyReduceLayer())
    report = analyze_symmetry(model)
    require_symmetry(report, "E(3)", output="E")
    with pytest.raises(ValueError, match="negative coordinate gradient"):
        require_symmetry(report, "rotation", output="Fa")
    model = _model()
    model.post_sequence[-1].reset_field_name(Ra="vij_lr")
    with pytest.raises(ValueError, match="Expected Ra"):
        require_symmetry(analyze_symmetry(model), "rotation", output="Fa")


def test_no_assumed_force_or_implicit_model_for_a_standalone_recipe(monkeypatch, capsys):
    model = _model()
    model.post_sequence[-1].train_only = True
    assert "Fa" not in analyze_symmetry(model.eval())["outputs"]
    with pytest.raises(ValueError, match="unknown model output"):
        require_symmetry(analyze_symmetry(model), "rotation", output="Fa")
    monkeypatch.setattr("sys.argv", ["recipe", str(CONFIG / "recipes/vector.yaml"), "--model-symmetry"])
    with pytest.raises(SystemExit):
        main()
    assert "Modelhub" in capsys.readouterr().err


def test_untrusted_input_and_unknown_lowering_fail_closed():
    model = _model()
    model.pre_sequence[2].get_rbf = lambda Dij_sr: Dij_sr[:, None].repeat(1, 20)
    with pytest.raises(ValueError, match="BesselRBF"):
        require_symmetry(analyze_symmetry(model), "rotation")
    model = _model()
    model.pre_sequence[1].test_exclude = True
    model.test_mode = True
    with pytest.raises(ValueError, match="No active producer"):
        require_symmetry(analyze_symmetry(model), "permutation")
    model = _model(fuse_layers=True)
    with pytest.raises(ValueError, match="execution plans"):
        require_symmetry(analyze_symmetry(model), "rotation")


def test_rewrite_check_requires_a_built_model():
    with pytest.raises(ValueError, match="built model"):
        analyze_symmetry(load_recipe(CONFIG / "recipes/vector.yaml"), verify_rewrites=True)


@pytest.mark.parametrize("named", [False, True])
def test_model_cli_checks_the_same_static_plan_as_assessment(tmp_path, capsys, named):
    from enerzyme import assess
    from enerzyme.models.mp.fusion_cost import FusionPolicy

    params, layers = default_params("painn")
    entry = (dict(architecture="painn", layers=layers, build_params=dict(params, block_backend="recipe"))
             if named else _entry("painn"))
    entry["build_params"]["fuse_layers"] = True
    path = tmp_path / "static.yaml"
    path.write_text(yaml.safe_dump(dict(Modelhub=dict(external_FFs=dict(FF15=entry))), sort_keys=False))
    main([str(path), "--ff", "FF15", "--model-symmetry", "--eval", "--require-rewrites",
          "--require-symmetry", "E(3)", "--require-symmetry", "permutation", "--require-gradient-consistency"])
    report = json.loads(capsys.readouterr().out)
    proof = report["preservation"]
    assert proof["status"] == "certified" and proof["source_transfer"]
    assert not report["training"]
    assessment = assess(path, ff_id="FF15")
    assert assessment["contracts"]["rewrites"]["layer_transfers"] == sorted(proof["layer_transfers"])

    model = build_model(entry["architecture"], entry["layers"], entry["build_params"], verbose=0).eval()
    plan = model.layer_plan
    assert plan is not None
    assert "unsupported" in analyze_symmetry(model)
    for changed in (replace(plan, policy=FusionPolicy()), replace(plan, window_source=-1, window_consumers=())):
        model.layer_plan = changed
        checked = analyze_symmetry(model, verify_rewrites=True)
        assert "unsupported" in checked and not checked["preservation"].get("source_transfer")
        assert model.layer_plan is changed


def test_model_cli_and_output_selection(tmp_path, monkeypatch, capsys):
    path = tmp_path / "named.yaml"
    path.write_text("Modelhub: {internal_FFs: {custom: {architecture: painn}}}")
    args = ["recipe", str(path), "--ff", "custom", "--model-symmetry", "--eval",
            "--require-symmetry", "E(3)", "--symmetry-output"]
    monkeypatch.setattr("sys.argv", args + ["Fa"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["scope"] == "model_source" and not report["training"]
    monkeypatch.setattr("sys.argv", args + ["atom_feature"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and "unknown model output" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["recipe_facto", "recipe_gemnet", "recipe_gemnet_q", "recipes/electronic"])
def test_geometry_and_electronic_paths_have_gradient_contracts(name):
    from enerzyme.certification import load_model

    model = load_model(CONFIG/f"{name}.yaml", init_seed=42)
    report = analyze_symmetry(model)
    assert report["derivatives"]["gradient_consistency"] == "certified"
    if name == "recipe_facto":
        embed = next(m for m in model.pre_sequence if type(m) is L.FACTOAtomEmbedding)
        embed.projection.embedding_table = lambda: torch.zeros(94, 64)
    elif "gemnet" in name:
        radial = next(m for m in model.pre_sequence if type(m) is L.SphericalBesselRadialLayer)
        radial.num_rbf += 1
    else:
        model._name_mapping["charge_embedding"] = "Ra"
    stale = analyze_symmetry(model)
    assert stale["derivatives"]["gradient_consistency"] == "unknown"
