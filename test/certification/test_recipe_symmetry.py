"""Symmetry obligations on checked recipe programs, before weight initialization."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.recipe import analyze_symmetry, build_recipe, load_recipe, require_symmetry
from enerzyme.models.mp.recipe.__main__ import main
from enerzyme.models.mp.recipe.symmetry import ACTIONS

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme/config"


def _recipe(ops, returns=None, **kwargs):
    return dict(schema=2, channels=1, num_rbf=4, cutoff=4.0, edge_convention="receiver_i",
                vectors=False, blocks={"demo": dict(ops=ops, returns=returns or ["out"])},
                schedule=["demo"]) | kwargs


def _l1():
    return _recipe([dict(sequence=[["length", "norm", "direction", "l1"],
                                   ["out", "sum_receiver", "length"]])], equivariance_group="O(3)")


@pytest.mark.parametrize("preset,steps,roots", [("schnet", 4, 1), ("painn", 3, 1), ("dimenetpp", 5, 5)])
def test_inline_proofs_use_the_actual_schedule_without_building(preset, steps, roots, monkeypatch):
    import enerzyme.models.presets.recipe as recipe

    monkeypatch.setattr(recipe, "build_recipe", lambda *args, **kwargs: pytest.fail("allocated weights"))
    doc = load_recipe(CONFIG / f"recipe_{preset}.yaml")
    before = deepcopy(doc)
    rng = torch.get_rng_state()
    report = analyze_symmetry(doc)
    assert doc == before and torch.equal(rng, torch.get_rng_state())
    assert json.loads(json.dumps(report)) == report
    assert report["scope"] == "recipe_core" and report["assumptions"]
    assert len(report["steps"]) == steps
    assert len(report["outputs"]["atom_feature"]["inputs"]) == roots
    assert report["outputs"]["atom_feature"]["state"] == ("read" if preset == "dimenetpp" else "x")
    require_symmetry(report, "E(3)", "permutation")
    with pytest.raises(ValueError, match="unknown Core output"):
        require_symmetry(report, "rotation", output="Fa")
    if preset == "painn":
        assert report["values"]["0.layer0.dv"]["inputs"][-1].endswith(".input.direction")
        assert report["values"]["0.layer0.dv"]["row_maps"] == ["sender", "receiver"]
        assert report["representations"]["1o"] == dict(rotation="wigner_d", degree=1, inversion=-1)
        assert report["outputs"]["atom_vector_feature"]["inputs"] == ["2.layer2.v_out"]
        assert report["outputs"]["atom_vector_feature"]["source_port"]["irrep"] == "1o"
    if preset == "dimenetpp":
        assert report["graph"]["triplets"]["kind"] == "path"
        assert all(v["row_maps"] == ["outgoing"] for v in report["values"].values()
                   if v["operation"] == "sum_triplets")


def test_painn_counterexample_identifies_the_mutated_layer():
    doc = load_recipe(CONFIG / "recipe_painn.yaml")
    blocks = doc["Modelhub"]["internal_FFs"]["FF01"]["build_params"]["recipe"]["blocks"]
    # Break the YAML alias to change only the middle interaction.
    blocks["layer1"] = deepcopy(blocks["layer1"])
    length = next(line for line in blocks["layer1"]["ops"] if line[1] == "norm")
    length[-1] = "l1"
    report = analyze_symmetry(doc)
    assert report["values"]["0.layer0.length"]["literal"] == 1e-8
    assert report["values"]["1.layer1.length"]["literal"] == "l1"
    for output in report["outputs"].values():
        diagnostic, = output["diagnostics"]
        assert diagnostic["trace"][0] == "1.layer1.length"
        assert diagnostic["trace"][-1] in output["inputs"]
        assert diagnostic["location"] == "blocks.layer1.ops[14]"
    require_symmetry(report, "translation", "inversion", "permutation")
    with pytest.raises(ValueError, match=r"rotation violated.*layer1.*norm"):
        require_symmetry(report, "E(3)")


@pytest.mark.parametrize("name", ["recipe", "recipe_v1", "Recipe_V2"])
def test_source_proof_selects_the_same_external_override_as_training(name, tmp_path, capsys):
    from enerzyme.models.presets.recipe import _standalone_params

    def entry(source):
        spec = load_recipe(CONFIG / f"recipes/{source}.yaml")
        return dict(architecture=name, build_params=_standalone_params(spec))

    current = entry("chiral_moment")
    doc = dict(Modelhub=dict(internal_FFs=dict(FF01=entry("vector")), external_FFs=dict(FF01=current)))
    for source in (current, doc):
        with pytest.raises(ValueError, match="inversion violated.*matrix_product"):
            require_symmetry(analyze_symmetry(source), "E(3)")
    path = tmp_path / "inline.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(SystemExit) as exc:
        main([str(path), "--require-symmetry", "E(3)"])
    assert exc.value.code == 2
    assert "inversion violated" in capsys.readouterr().err


def test_misplaced_recipe_does_not_certify_the_default():
    from addict import Dict
    from enerzyme.models.modelhub import ModelHub
    from enerzyme.models.pipeline import build_model
    from enerzyme import assess
    from enerzyme.models.mp.recipe.ir import modelhub_entry
    from enerzyme.models.presets.recipe import _standalone_params, default_layers

    spec = load_recipe(CONFIG / "recipes/vector.yaml")
    params = _standalone_params(spec)
    params.pop("recipe")
    entry = dict(architecture="recipe", build_params=params)
    layers = default_layers(spec)
    core = next(layer for layer in layers if layer["name"] == "Core")
    core["recipe"] = spec
    for bad in (dict(entry, recipe=spec), dict(entry, build_params={**params, **spec}),
                dict(entry, build_params=dict(params, recipe=spec, schedule=["propagate"])),
                dict(entry, layers=layers)):
        doc = dict(Modelhub=dict(internal_FFs=dict(FF01=bad)))
        for check in (assess, analyze_symmetry):
            for source in (doc, bad):
                with pytest.raises(ValueError, match="build_params.recipe or Core.params.recipe"):
                    check(source)
        with pytest.raises(ValueError, match="build_params.recipe or Core.params.recipe"):
            ModelHub._init_models(None, internal_FFs={"FF01": Dict(bad, active=True, suffix=None)})
        if "recipe" not in bad:
            with pytest.raises(ValueError, match="build_params.recipe or Core.params.recipe"):
                build_model("recipe_v1", bad.get("layers"), bad.get("build_params"))

    # Deliberately choosing the default program remains supported.
    assert analyze_symmetry(entry)["steps"]
    assert analyze_symmetry({"architecture": "recipe_v1"})["steps"]
    custom = dict(architecture="user_preset", build_params=dict(schedule=[0], schema=7))
    assert modelhub_entry(custom, allow_named=True) == custom


def test_named_backend_cannot_swallow_an_inline_program():
    from addict import Dict
    from enerzyme import assess
    from enerzyme.models.modelhub import ModelHub
    from enerzyme.models.mp.recipe.ir import modelhub_entry
    from enerzyme.models.pipeline import build_model
    from enerzyme.models.presets import default_params

    params, layers = default_params("painn")
    params["block_backend"] = "recipe"
    spec = dict(load_recipe(CONFIG / "recipes/vector.yaml"), channels=128, num_rbf=20)
    entry = dict(architecture="PaiNN", build_params=params)
    next(x for x in layers if x["name"] == "Core")["params"] = dict(recipe=spec)
    for bad in (dict(entry, recipe=spec), dict(entry, layers=layers),
                dict(entry, build_params=dict(params, recipe=spec)),
                dict(entry, build_params=dict(params, **spec))):
        doc = dict(Modelhub=dict(external_FFs=dict(FF15=bad)))
        with pytest.raises(ValueError, match="architecture: recipe.*FF15"):
            assess(doc, ff_id="FF15")
        with pytest.raises(ValueError, match="architecture: recipe.*FF15"):
            ModelHub._init_models(None, external_FFs={"FF15": Dict(bad, active=True, suffix=None)})
        if "recipe" not in bad:
            with pytest.raises(ValueError, match="architecture: recipe"):
                build_model("painn", bad.get("layers"), bad["build_params"])

    assert assess(entry)["model"]["block_backend"] == "recipe"
    params.pop("block_backend")
    assert assess(dict(entry, architecture="recipe", layers=layers))["model"]["architecture"] == "recipe"
    unknown = dict(entry, architecture="user_preset", recipe=spec)
    assert modelhub_entry(unknown, allow_named=True) == unknown
    with pytest.raises(NotImplementedError, match="user_preset"):
        build_model("user_preset", layers, params)


def test_named_layer_can_have_its_own_recipe_argument(monkeypatch):
    from enerzyme.models import layers
    from enerzyme.models.pipeline import build_model
    from enerzyme.models.presets import default_params

    def custom_force(recipe):
        assert recipe == "local"
        return layers.ForceLayer()

    monkeypatch.setattr(layers, "CustomForceLayer", custom_force, raising=False)
    params, stack = default_params("painn")
    stack[-1] = dict(name="CustomForce", params=dict(recipe="local"))
    build_model("painn", stack, params, verbose=0)


def test_chiral_volume_and_component_norm_fail_different_obligations():
    signed = analyze_symmetry(load_recipe(CONFIG / "recipes/chiral_moment.yaml"))
    assert signed["representations"]["matrix"]["inversion"] == "transpose"
    require_symmetry(signed, "SE(3)", "permutation")
    with pytest.raises(ValueError, match=r"inversion violated.*matrix_product.*ordered.*weighted"):
        require_symmetry(signed, "O(3)")
    report = analyze_symmetry(_l1())
    require_symmetry(report, "inversion", "translation", "permutation")
    result = report["outputs"]["atom_feature"]
    assert result["checks"]["rotation"] == "violated"
    diagnostic, = result["diagnostics"]
    assert diagnostic["trace"] == ["0.demo.length", "0.demo.out"]
    assert diagnostic["location"] == "blocks.demo.ops[0].sequence[0]"
    with pytest.raises(ValueError, match=r"rotation violated.*sqrt\(2\)"):
        require_symmetry(report, "SO(3)")
    # Merely restricting a scalar program to SO(3) is not a reflection counterexample.
    restricted = analyze_symmetry(_recipe([], ["x"], equivariance_group="SO(3)"))
    assert restricted["outputs"]["atom_feature"]["checks"]["inversion"] == "unknown"


def test_obligations_reuse_grouped_paths_and_restore_older_reports(monkeypatch):
    from enerzyme.models.mp.recipe import symmetry, symmetry_obligations

    report = analyze_symmetry(load_recipe(CONFIG / "recipe_dpa4.yaml"))
    field = "atom_feature"
    groups = report["outputs"][field]["diagnostics"]
    assert next(i for i in groups if i["operation"] == "focus_so2_linear")["occurrences"] == 6
    old = json.loads(json.dumps(report))
    first = old["outputs"][field]["diagnostics"][0]
    first.pop("occurrences")
    old["outputs"][field]["diagnostics"] = [first]
    expected = symmetry_obligations(old, output=field)
    monkeypatch.setattr(symmetry, "_paths", lambda *_: pytest.fail("second path traversal"))
    assert symmetry_obligations(report, output=field) == expected
    with pytest.raises(ValueError, match="inversion violated.*focus_so2_linear.*Path:"):
        require_symmetry(report, "inversion", output=field)


def test_transpose_preserving_matrix_products():
    spec = load_recipe(CONFIG / "recipes/chiral_moment.yaml")
    ops = spec["blocks"]["volume"]["ops"]
    product = next(line for line in ops if line[1] == "matrix_product")
    # Keep both inputs live when constructing A squared.
    ops.insert(ops.index(product), ["both", "add", "left", "right"])
    product[2:] = ["both", "both"]
    square = analyze_symmetry(spec)
    assert square["values"]["0.volume.ordered"]["checks"]["inversion"] == "certified"
    assert square["outputs"]["atom_feature"]["checks"]["inversion"] == "unknown"
    spec["equivariance_group"] = "O(3)"
    product[1:] = ["matrix_square", "both"]
    require_symmetry(analyze_symmetry(spec), "O(3)")
    product[1:] = ["anticommutator", "both", "right"]
    require_symmetry(analyze_symmetry(spec), "O(3)")


def test_recurrence_traces_the_first_bad_call_and_only_live_outputs():
    # x reads the previous scratch. The first call's length reaches x only in call two.
    spec = _l1()
    spec.update(state={"scratch": dict(domain="node", irrep="0e", width=1)},
                output_features={"saved_feature": "scratch"})
    spec["blocks"]["demo"]["returns"] = {"x": "scratch", "scratch": "out"}
    first = analyze_symmetry(spec)
    require_symmetry(first, "O(3)", output="atom_feature")
    with pytest.raises(ValueError, match="saved_feature"):
        require_symmetry(first, "O(3)")
    spec["schedule"] *= 2
    outputs = analyze_symmetry(spec)["outputs"]
    assert outputs["atom_feature"]["diagnostics"][0]["trace"] == ["0.demo.length", "0.demo.out"]
    assert outputs["saved_feature"]["diagnostics"][0]["trace"][0] == "1.demo.length"


@pytest.mark.parametrize("mode", ["feature", "layers", "concat", "sum"])
def test_dropped_outputs_and_intermediate_taps(mode):
    spec = _l1()
    spec["blocks"]["replace"] = dict(ops=[["clean", "sum_sender", "window"]], returns=["clean"])
    spec.update(schedule=["demo", "replace"], output_mode=mode)
    result = analyze_symmetry(spec)["outputs"]["atom_feature"]
    assert result["checks"]["rotation"] == ("certified" if mode == "feature" else "violated")
    assert len(result["inputs"]) == (1 if mode == "feature" else 2)


def test_untrusted_fields_and_direct_input_returns():
    spec = _recipe([], ["x", "atom_vector_embedding"], vectors=True,
                   embedding_inputs={"atom_vector_embedding": 1})
    report = analyze_symmetry(spec)
    require_symmetry(report, "E(3)", "permutation", output="atom_feature")
    with pytest.raises(ValueError, match="conditional.*atom_vector_embedding"):
        require_symmetry(report, "rotation")
    spec = _recipe([["out", "sum_receiver", "window"]], window_input="cutoff_values_sr")
    with pytest.raises(ValueError, match="conditional.*cutoff_values_sr"):
        require_symmetry(analyze_symmetry(spec), "E(3)")
    with pytest.raises(ValueError, match="conditional.*charge_embedding"):
        require_symmetry(analyze_symmetry(_recipe([], ["x"], add_embeddings=["charge_embedding"])), "SO(3)")


def test_edge_head_and_reduced_node_outputs():
    spec = _recipe([], {"x": "x", "pair": "window"}, output_field="edge_feature", output_state="pair",
                   state={"pair": dict(domain="edge", irrep="0e", width=1)})
    report = analyze_symmetry(spec)
    assert set(report["outputs"]) == {"edge_feature"}
    require_symmetry(report, "E(3)", "permutation")
    spec.update(radial_inputs=[dict(name="aux_rbf", width=1)])
    spec["blocks"]["demo"]["returns"]["pair"] = "aux_rbf"
    with pytest.raises(ValueError, match="edge_feature rotation conditional.*aux_rbf"):
        require_symmetry(analyze_symmetry(spec), "rotation")
    report = analyze_symmetry(load_recipe(CONFIG / "recipe_newtonnet_repo.yaml"))
    assert report["outputs"]["latent_force"]["mode"] == "channel_sum"
    require_symmetry(report, "E(3)", "permutation")


def test_grid_activation_never_borrows_the_scalar_rule():
    report = analyze_symmetry(load_recipe(CONFIG / "recipe_equiformer_v2.yaml"))
    grid = next(v for v in report["values"].values() if v["operation"] == "silu"
                and v["port"]["irrep"].startswith("grid:"))
    assert grid["rule"] is None and grid["issue"]["status"] == "unknown"
    with pytest.raises(ValueError, match="unknown"):
        require_symmetry(report, "rotation")


def _grid_recipe(*middle):
    ops = [["grid", "s2_grid", "s", {"normalization": "component"}], *middle,
           ["coeff", "s2_project", middle[-1][0] if middle else "grid"]]
    return _recipe(ops, {"x": "x", "s": "coeff"}, sphere={"lmax": 1, "mmax": 1, "edge_sign": 1})


@pytest.mark.parametrize("activation", ["silu", "shifted_softplus", "sigmoid", "gelu"])
def test_activation_assumption_only_reaches_live_outputs_and_keeps_the_strict_local_grid(activation):
    spec = _grid_recipe(["activated", activation, "grid"])
    strict = analyze_symmetry(spec)
    with pytest.raises(ValueError, match="s2_grid"):
        require_symmetry(strict, "O(3)")
    require_symmetry(strict, "translation", "permutation")
    report = analyze_symmetry(spec, assume_spherical_activation=True)
    require_symmetry(report, "E(3)", "permutation")
    assert report["outputs"]["atom_feature"] == strict["outputs"]["atom_feature"]
    sphere = report["outputs"]["atom_sphere_feature"]
    assert sphere["assumption_sites"] == ["0.demo.coeff"]
    assert sphere["checks"] == dict(rotation="assumed", inversion="assumed",
                                    translation="certified", permutation="certified")
    assert report["values"]["0.demo.activated"]["checks"]["rotation"] == "unknown"
    assert report["values"]["0.demo.coeff"]["premises"] == ["initial.s"]
    assert report["values"]["0.demo.coeff"]["inputs"] == ["0.demo.activated"]
    assert analyze_symmetry(spec) == strict
    spec["equivariance_group"] = "SO(3)"
    with pytest.raises(ValueError, match="Only SO"):
        require_symmetry(analyze_symmetry(spec, assume_spherical_activation=True), "inversion")
    with pytest.raises(ValueError, match="boolean"):
        analyze_symmetry(spec, assume_spherical_activation="false")


def test_spherical_activation_cannot_hide_an_external_obligation_or_broken_scalar_gate():
    spec = _grid_recipe(["act", "gelu", "grid"], ["length", "norm", "direction", "l1"],
                        ["gate", "sum_receiver", "length"], ["product", "mul", "gate", "act"])
    report = analyze_symmetry(spec, assume_spherical_activation=True)
    assert "0.demo.gate" in report["values"]["0.demo.coeff"]["premises"]
    with pytest.raises(ValueError, match="rotation violated.*norm"):
        require_symmetry(report, "rotation")
    spec = _grid_recipe(["activated", "silu", "grid"])
    spec["add_embeddings"] = ["charge_embedding"]
    with pytest.raises(ValueError, match="conditional.*charge_embedding"):
        require_symmetry(analyze_symmetry(spec, assume_spherical_activation=True), "rotation",
                         output="atom_sphere_feature")


def test_spherical_activation_does_not_waive_an_arbitrary_grid_program():
    spec = _grid_recipe(["edge", "sender", "grid"], ["act", "silu", "edge"], ["back", "sum_receiver", "act"])
    report = analyze_symmetry(spec, assume_spherical_activation=True)
    assert not report["spherical_activation_assumptions"]
    assert "spherical_quadrature" not in report
    with pytest.raises(ValueError, match="unknown.*s2_grid"):
        require_symmetry(report, "rotation")


def test_quadrature_cli_proves_products_and_still_refuses_inversion(monkeypatch, capsys):
    args = ["recipe", str(CONFIG / "recipe_equiformer_v3.yaml"), "--require-symmetry", "SE(3)",
            "--require-symmetry", "gauge"]
    monkeypatch.setattr("sys.argv", args)
    # The Core cannot supply the external radial window's contract by itself.
    with pytest.raises(SystemExit):
        main()
    assert "conditional" in capsys.readouterr().err
    args += ["--model-symmetry", "--require-rewrites", "--bound-spherical-products"]
    monkeypatch.setattr("sys.argv", args)
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["outputs"]["Fa"]["checks"]["rotation"] == "certified"
    assert report["preservation"]["status"] == "certified"
    assert "spherical_activation_assumptions" not in report
    sites = report["spherical_quadrature"]
    assert {s["operation"] for s in sites.values()} == {"s2_swiglu", "s2_project"}
    assert all(s["product_bound"]["group"] == s["group"] for s in sites.values())
    monkeypatch.setattr("sys.argv", args + ["--require-symmetry", "inversion"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "inversion violated" in capsys.readouterr().err


def test_type_errors_precede_analysis_and_missing_rules_are_never_certificates():
    spec = _recipe([["axial", "couple", "direction", "direction", 1],
                    ["pseudo", "couple", "axial", "direction", 0],
                    ["out", "sum_receiver", "pseudo"]])
    with pytest.raises(ValueError, match="0o"):
        analyze_symmetry(spec)
    with pytest.raises(ValueError, match="needs edge"):
        analyze_symmetry(_recipe([["out", "sum_receiver", "x"]]))
    report = analyze_symmetry(_recipe([["out", "gated_mlp", "x",
                                        dict(widths=[1], bias=True, activate_last=True, dropout=0.5)]]))
    with pytest.raises(ValueError, match="unknown.*gated_mlp"):
        require_symmetry(report, "rotation")
    with pytest.raises(ValueError, match="unknown symmetry"):
        require_symmetry(report, "any")
    with pytest.raises(ValueError, match="at least one"):
        require_symmetry(report)


@pytest.mark.parametrize("defaults", [False, True])
def test_cloud_program_uses_seven_lifted_state_transitions(defaults):
    doc = load_recipe(CONFIG / "recipe_tucip.yaml")
    if defaults:
        doc["Modelhub"]["internal_FFs"]["FF01"]["build_params"]["recipe"]["clouds"] = {}
    report = analyze_symmetry(doc)
    assert set(report["outputs"]) == {"x", "v", "q", "mu", "sigma", "w", "b"}
    assert report["values"]["initial.mu"]["action"] == "point"
    assert report["values"]["0.first.center"]["action"] == "point"
    assert report["values"]["0.first.shift"]["action"] == "1o"
    assert report["values"]["0.first.shape"]["action"] == "cartesian:2"
    assert report["values"]["0.first.we"]["action"] == "0e"
    assert report["values"]["0.first.be"]["action"] == "1o"
    require_symmetry(report, "E(3)", "permutation")


def test_modelhub_overrides_and_strict_cli(tmp_path, monkeypatch, capsys):
    params = dict(dim_embedding=2, num_rbf=4, cutoff_sr=4.0, recipe=_recipe([], ["x"], channels=2))
    entry = dict(architecture="recipe", build_params=params,
                 layers=[dict(name="Core", params=dict(dim_embedding=1, recipe=_l1()))])
    document = {"Modelhub": {"internal_FFs": {"chosen": entry}}}
    path = tmp_path / "source.json"
    path.write_text(json.dumps(document))
    args = ["recipe", str(path), "--ff", "chosen"]
    monkeypatch.setattr("sys.argv", args + ["--symmetry"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report == analyze_symmetry(document, ff_id="chosen")
    monkeypatch.setattr("sys.argv", args + ["--require-symmetry", "inversion"])
    main()
    assert json.loads(capsys.readouterr().out) == report
    monkeypatch.setattr("sys.argv", args + ["--require-symmetry", "inversion", "--require-symmetry", "SO(3)",
                                          "--symmetry-output", "atom_feature"])
    with pytest.raises(SystemExit) as error:
        main()
    captured = capsys.readouterr()
    assert error.value.code == 2 and "rotation violated" in captured.err and str(path) in captured.err
    assert "sequence[0]" in captured.err and json.loads(captured.out) == report
    entry["layers"][0]["params"].pop("dim_embedding")
    with pytest.raises(ValueError, match="disagrees"):
        analyze_symmetry(document, ff_id="chosen")


def test_catalog_reports_are_closed_under_strict_inspection():
    paths = list(CONFIG.glob("recipe_*.yaml")) + list((CONFIG / "recipes").glob("*.yaml"))
    for path in paths:
        report = analyze_symmetry(load_recipe(path))
        assert json.loads(json.dumps(report, allow_nan=False)) == report, path
        for value in report["values"].values():
            if value["rule"] is not None:
                assert value["rule"] in report["rules"], path
        if "unsupported" in report:
            with pytest.raises(ValueError):
                require_symmetry(report, "rotation")
            continue
        assert report["outputs"], path
        for name, result in report["outputs"].items():
            assert set(result["checks"]) == set(ACTIONS)
            for action, status in result["checks"].items():
                if status == "certified":
                    require_symmetry(report, action, output=name)
                else:
                    with pytest.raises(ValueError, match=status):
                        require_symmetry(report, action, output=name)


def _evaluate(core, positions, embedding, *, reverse=False):
    i, j = torch.where(~torch.eye(len(positions), dtype=torch.bool))
    if reverse:
        i, j = i.flip(0), j.flip(0)
    v = positions[j] - positions[i]
    d = v.norm(dim=-1)
    basis = torch.exp(-(d[:, None] - torch.arange(4, dtype=d.dtype)).square())
    return core.get_output(atom_embedding=embedding, idx_i_sr=i, idx_j_sr=j, vij_sr=v, Dij_sr=d, rbf=basis)


@pytest.mark.parametrize("optimize", [False, True])
def test_symmetry_of_all_22_primitives_with_force_loss(optimize):
    spec = _recipe([
        ["back", "incoming", "direction"], ["front", "outgoing", "direction"],
        ["cosine", "dot", "back", "front"], ["angular_sum", "sum_triplets", "cosine"],
        ["i", "receiver", "x"], ["j", "sender", "x"], ["pair", "concat", "i", "j"],
        ["projected", "linear", "pair", "2C"], [["logits", "s"], "split", "projected"],
        ["a", "softmax_receiver", "logits"], ["z", "shifted_softplus", "s"],
        ["edge", "linear_no_bias", "rbf", "C"], ["r", "silu", "edge"],
        ["az", "mul", "a", "z"], ["weighted", "mul", "az", "angular_sum"], ["m", "mul", "r", "weighted"],
        ["u", "transport_sum", "v", "m", "a"], ["length", "norm", "u", 1e-8],
        ["h", "harmonics", 2], ["q", "mul", "m", "h"], ["tensor", "sum_receiver", "q"],
        ["polar", "couple", "tensor", "u", 1], ["invariant", "dot", "polar", "u"],
        ["mean", "mean_receiver", "m"], ["other", "sum_sender", "m"],
        ["ds", "add", "invariant", "length"], ["d", "add", "mean", "other"], ["out", "add", "ds", "d"],
    ], ["out", "u"], vectors=True, channels=2, schedule=["demo", "demo"])
    assert len({op[1] for op in spec["blocks"]["demo"]["ops"]}) == 22
    require_symmetry(analyze_symmetry(spec), "E(3)", "permutation")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(32)
        core = build_recipe(spec, optimize=optimize).double()
        x = torch.randn(5, 2, dtype=torch.float64)
        pos = torch.rand(5, 3, dtype=torch.float64) * 2.0

    def run(coords, features, reverse=False):
        coords = coords.clone().requires_grad_()
        result = _evaluate(core, coords, features, reverse=reverse)
        scalar, vector = result["atom_feature"], result["atom_vector_feature"]
        energy = scalar.sum()
        force = -torch.autograd.grad(energy, coords, create_graph=True)[0]
        gradients = torch.autograd.grad(energy + force.square().sum(), tuple(core.parameters()))
        return scalar, vector.transpose(1, 2), force, gradients

    scalar, vector, force, grads = run(pos, x)
    assert vector.norm() > 1e-7 and force.norm() > 1e-7
    isolated = _evaluate(core, pos[:1], x[:1])
    assert all(torch.isfinite(v).all() for v in isolated.values())
    assert isolated["atom_vector_feature"].count_nonzero() == 0
    rotation = pos.new_tensor([[2, -1, 2], [2, 2, -1], [-1, 2, 2]]) / 3
    identity = torch.eye(3, dtype=pos.dtype)
    order = torch.arange(len(pos))
    for matrix, shift, perm in [(rotation, 0, order), (-identity, 0, order),
                                (identity, 3, order), (identity, 0, torch.tensor([3, 1, 2, 4, 0]))]:
        actual = run(pos[perm] @ matrix + shift, x[perm], reverse=True)
        expected = scalar[perm], vector[perm] @ matrix, force[perm] @ matrix, grads
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize("regularizer", ["l1", 1e-8])
def test_length_counterexample_and_control(regularizer):
    spec = _l1()
    spec["blocks"]["demo"]["ops"][0]["sequence"][0][-1] = regularizer
    report = analyze_symmetry(spec)
    core = build_recipe(spec).double()
    x = torch.ones(2, 1, dtype=torch.float64)
    axis = x.new_tensor([[0., 0., 0.], [1., 0., 0.]])
    diagonal = x.new_tensor([[0., 0., 0.], [1., 1., 0.]]) / 2**0.5
    before = _evaluate(core, axis, x)["atom_feature"]
    after = _evaluate(core, diagonal, x)["atom_feature"]
    if regularizer == "l1":
        assert report["outputs"]["atom_feature"]["checks"]["rotation"] == "violated"
        torch.testing.assert_close(after, before * 2**0.5)
        assert not torch.allclose(after, before)
    else:
        require_symmetry(report, "E(3)", "permutation")
        torch.testing.assert_close(before, after)
