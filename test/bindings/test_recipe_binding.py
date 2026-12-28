"""Run shipped interaction programs on the preset's original parameter tree."""

from contextlib import ExitStack
from copy import deepcopy
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.presets import default_params
from ..helpers.recipe_basis import assert_basis_search
from ..helpers.recipe_forces import fullgraph_forces
from enerzyme.diagnostics.audit.migration import audit, summarize
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, role_probe_inputs, with_core_params


def _models(name, **options):
    defaults, layers = default_params(name)
    defaults.update(dim_embedding=16, num_rbf=7, cutoff_sr=4.3)
    params = next(layer["params"] for layer in layers if layer["name"] == "Core")
    if name == "schnet":
        params.update(hidden_channels=16)
    params.update(options)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(141)
        native = build(name, layers, defaults).double()
        state = torch.get_rng_state()
        torch.random.default_generator.manual_seed(141)
        bound = build(name, layers, dict(defaults, block_backend="recipe")).double()
        assert torch.equal(state, torch.get_rng_state())
    assert not hasattr(native, "block_recipe")
    assert json.loads(json.dumps(bound.block_recipe))["schedule"] == native.schedule
    assert list(dict(native.named_parameters())) == list(dict(bound.named_parameters()))
    for index in bound.block_recipe["bound_blocks"]:
        assert not list(bound.blocks[index].fn.parameters())
        assert isinstance(bound.blocks[index].fn, torch.fx.GraphModule)
    torch.testing.assert_close(bound.state_dict(), native.state_dict(), rtol=0, atol=0)
    assert explain_layers(native)["projections"] == explain_layers(bound)["projections"]
    return native, bound


def _train(model, data, compiled=False):
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, data) if compiled else forward(model, data, torch.double, train=True)
    keys = ("E", "Fa", "Ea", "Qa", "atom_feature", "atom_vector_feature", "latent_force")
    values = {k: out[k].detach() for k in keys if k in out}
    loss = out["E"].square().mean() + (out["Fa"] - data["Ra"].cos()).square().mean()
    for key in ("atom_vector_feature", "Qa", "latent_force"):
        if key in out:
            loss = loss + out[key].square().mean()
    loss.backward()
    return values, {name: p.grad for name, p in model.named_parameters()}


@pytest.mark.parametrize("name", ["schnet", "painn", "newtonnet"])
@pytest.mark.parametrize("case", ["isolated", "mixed", "offsets"])
def test_bound_blocks_preserve_stack(name, case):
    native, bound = _models(name)
    data = make_batch(random_molecules(107, [1] if case == "isolated" else [5, 4, 1], density=0.12))
    if case == "offsets":
        offsets = torch.zeros((len(data["idx_i"]), 3), dtype=torch.double)
        offsets[0, 0] = 0.24
        data["offsets"] = offsets
    expected = _train(native, data)
    for enabled in (False, True):
        calls = []
        with bound.blocks[0].fn.register_forward_hook(lambda *_: calls.append(1)):
            actual = _train(compile_layers(bound, enabled=enabled), data)
        assert calls == [1]
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    if case == "offsets":
        torch.compiler.reset()
        try:
            torch.testing.assert_close(_train(bound, data, compiled=True), expected, atol=1e-9, rtol=1e-9)
        finally:
            torch.compiler.reset()


@pytest.mark.parametrize("shared_interactions, shared_filters", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("propagate, product", [(True, False), (False, True), (False, False), (True, True)])
def test_painn_tying_and_ablations(shared_interactions, shared_filters, propagate, product):
    native, bound = _models("painn", shared_interactions=shared_interactions, shared_filters=shared_filters,
                             propagate_vectors=propagate, use_vector_scalar_product=product,
                             num_interactions=2, epsilon=1.2e-6)
    data = make_batch(random_molecules(0, [7]))
    assert len(bound.blocks) == (1 if shared_interactions else 2)
    radial = bound.block_recipe["radial"]
    assert radial["shared"] is shared_filters
    assert bound.get_submodule(radial["path"]).weight.size(0) == radial["slice_width"] * (1 if shared_filters else 2)
    calls = []
    with bound.embed.filter_net.register_forward_hook(lambda *_: calls.append(1)):
        torch.testing.assert_close(_train(bound, data), _train(native, data), atol=1e-10, rtol=1e-10)
    assert calls == [1]


@pytest.mark.parametrize("variant", ["paper", "repo"])
@pytest.mark.parametrize("tied", [True, False])
def test_newtonnet_alternating_schedule(variant, tied):
    native, bound = _models("newtonnet", variant=variant, layer_norm=True, shared_interactions=tied, envelope_p=6)
    assert len(bound.block_recipe["bound_blocks"]) == (1 if tied else 3)
    data = make_batch(random_molecules(107, [5, 4, 1]))
    torch.testing.assert_close(_train(compile_layers(bound), data), _train(native, data), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("name,options,rule", [
    ("schnet", {}, "gather_weighted_sum"),
    ("painn", dict(shared_interactions=True, shared_filters=False), "addcmul_transport_sum"),
    ("newtonnet", dict(variant="paper", layer_norm=True), "gather_weighted_sum"),
    ("newtonnet", dict(variant="repo", layer_norm=True, shared_interactions=True), "addcmul_transport_sum"),
])
def test_replay_respects_tied_weights_and_native_schedule(name, options, rule):
    from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
    from enerzyme.models.mp.recipe import explain_rewrites
    from ..compiler.test_recipe_algebra import profile

    native, bound = _models(name, num_interactions=3, **options)
    data = make_batch(random_molecules(27, [4, 3, 1]))
    expected = _train(native, data)
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    blocks = () if name == "painn" else range(1 if options.get("shared_interactions") else 3)
    assert_basis_search(bound.layer_plan.recipe_search.describe(), explain_rewrites(bound, algebra=True), blocks)
    with trace_fusions() as rows:
        torch.testing.assert_close(_train(bound, data), expected, atol=1e-9, rtol=1e-9)
    event = next(r for r in rows if rule in r["workload"].get("operations", ()))
    compile_layers(bound, policy=FusionPolicy(profile(event)))
    winner = next(c for c in bound.layer_plan.recipe_search.candidates
                  if c.key["graph_id"] == event["workload"]["graph_id"])
    indices = bound.block_recipe["bound_blocks"]
    expected_calls = [bound.blocks[i] for i in bound.schedule if i in indices]
    calls = []
    with ExitStack() as hooks:
        for index, code in zip(indices, winner.blocks, strict=True):
            assert not code.fn.state_dict()

            def observe(_, args, index=index):
                assert args[0] is bound.blocks[index]
                calls.append(args[0])

            hooks.enter_context(code.fn.register_forward_pre_hook(observe))
        with trace_fusions() as rows:
            torch.testing.assert_close(_train(bound, data), expected, atol=1e-9, rtol=1e-9)
        assert calls == expected_calls
        assert any(row["selected"] and row["workload"] == event["workload"] for row in rows)
        # Instrumentation installed after calibration must restore the static graph.
        calls.clear()
        with bound.blocks[indices[0]].fn.register_forward_hook(lambda *_: calls.append("static")):
            torch.testing.assert_close(_train(bound, data), expected, atol=1e-9, rtol=1e-9)
        assert calls == ["static"] * expected_calls.count(bound.blocks[indices[0]])


def test_binding_identity_includes_each_graph_owner():
    from enerzyme.models.mp.fusion_cost import program_signature
    from enerzyme.models.mp.recipe.bind import register_stage

    _, model = _models("schnet")
    baseline = program_signature(model)
    stages = model.block_recipe["stages"]
    first, second, *_ = stages.values()
    with pytest.raises(ValueError, match="duplicate recipe stage"):
        register_stage(model, "other", first["owner"], "step", (), first["paths"])
    assert baseline == program_signature(deepcopy(model))
    first["owner"], second["owner"] = second["owner"], first["owner"]
    assert baseline != program_signature(model)


def test_painn_search_stops_after_the_shared_radial_map():
    from enerzyme.models.mp.recipe import explain_rewrites
    from enerzyme.models.mp.recipe.bind import stage_programs

    for propagate in (False, True):
        _, bound = _models("painn", propagate_vectors=propagate, shared_filters=True)
        for program in stage_programs(bound.block_recipe).values():
            assert not any(op.name in ("radial", "w") or op.kind == "silu" for op in program.ops)
        assert not explain_rewrites(bound)["candidates"]
        assert bool(explain_rewrites(bound, algebra=True)["candidates"]) is propagate


@pytest.mark.parametrize("name", ["schnet", "painn", "newtonnet", "mace", "botnet", "nequip"])
def test_optimizer_resume_and_live_parameter_reads(name):
    options = {"num_layers": 2} if name == "nequip" else {"num_interactions": 2}
    if name == "mace":
        options["additional_hidden_irreps"] = "16x1o"
    native, bound = _models(name, **options)
    data = make_batch(random_molecules(18, [4, 3]))
    optimizer = torch.optim.Adam(native.parameters())
    _train(native, data)
    optimizer.step()
    # Replace all Parameter objects, then exercise a deepcopy as used by EMA.
    bound.load_state_dict(deepcopy(native.state_dict()), strict=True, assign=True)
    bound = deepcopy(bound)
    other = torch.optim.Adam(bound.parameters())
    other.load_state_dict(deepcopy(optimizer.state_dict()))
    torch.testing.assert_close(_train(bound, data), _train(native, data), atol=1e-10, rtol=1e-10)
    optimizer.step()
    other.step()
    torch.testing.assert_close(native.state_dict(), bound.state_dict(), atol=1e-10, rtol=1e-10)
    native.load_state_dict(bound.state_dict(), strict=True)


@pytest.mark.parametrize("name", ["schnet", "painn"])
def test_parent_hooks_restore_native_calls(name):
    _, model = _models(name)
    data = make_batch(random_molecules(18, [4]))
    first = model.blocks[0]
    calls = []
    with first.fn.register_forward_hook(lambda *_: calls.append("recipe")):
        with first.message.register_forward_hook(lambda *_: calls.append("message")):
            forward(model, data, torch.double)
        with first.update.register_forward_hook(lambda *_: calls.append("update")):
            forward(model, data, torch.double)
        forward(model, data, torch.double)
    assert calls == ["message", "update", "recipe"]


@pytest.mark.parametrize("output", ["feature", "direct"])
def test_schnet_distinct_filter_width_and_one_way_edges(output):
    native, bound = _models("schnet", hidden_channels=12, output_mode=output, shallow_ensemble_size=2)
    features = torch.randn(4, 12, dtype=torch.double, requires_grad=True)
    basis = torch.randn(3, 7, dtype=torch.double, requires_grad=True)
    inputs = dict(atom_embedding=features, rbf=basis, idx_i_sr=torch.tensor([0, 1, 2]),
                  idx_j_sr=torch.tensor([3, 2, 3]), Dij_sr=torch.tensor([1., 1.5, 2.], dtype=torch.double))
    expected, actual = native.get_output(**inputs), bound.get_output(**inputs)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    grads = [torch.autograd.grad(sum(t.sum() for t in value.values()), (features, basis))
             for value in (actual, expected)]
    torch.testing.assert_close(*grads, atol=1e-10, rtol=1e-10)


def test_bound_newtonnet_calls_sequential_hooks():
    _, model = _models("newtonnet", variant="repo")
    data = make_batch(random_molecules(11, [4]))
    first = model.blocks[0]
    calls = []
    with first.fn.register_forward_hook(lambda *_: calls.append("recipe")):
        with first.module.equiv_neighbor.register_forward_hook(lambda *_: calls.append("neighbor")):
            forward(model, data, torch.double)
        forward(model, data, torch.double)
    assert calls == ["neighbor", "recipe"]


def test_explicit_backend_and_precedence():
    defaults, layers = default_params("painn")
    with pytest.raises(ValueError, match="block_backend"):
        build("painn", layers, dict(defaults, block_backend="unknown"))
    params = next(layer["params"] for layer in layers if layer["name"] == "Core")
    params["block_backend"] = "native"
    assert not hasattr(build("painn", layers, dict(defaults, block_backend="recipe")), "block_recipe")
    params["block_backend"] = "recipe"
    assert build("painn", layers, defaults).block_recipe
    from enerzyme.models.mp.recipe.bind import bind_recipe_blocks

    with pytest.raises(ValueError, match="block_backend"):
        bind_recipe_blocks(build("painn", layers, defaults), "unknown_preset")


@pytest.mark.parametrize("name", ["painn", "so3lr_efa", "cace", "m3gnet", "mattersim", "alignn", "chgnet",
                                  "dimenet", "dimenet++", "mace", "botnet", "nequip",
                                  "eqnorm", "nequix", "equflash", "mace_polar", "escn", "esen", "equiformer_v2", "equiformer_v3",
                                  "tace", "tece", "dpa4", "dpa4c", "et", "quinnet", "visnet", "freecg",
                                  "visnet_lsrm", "visnet_pima", "tensornet", "tensornet2", "e2former",
                                  "e2former_lsr", "e2former_v2", "e2former_v3", "e2former_v3_flash",
                                  "physnet", "spookynet", "xpainn", "dpa3", "allscaip", "hyff", "spinconv",
                                  "alphanet", "camp", "geodite", "facto", "penne", "equiformer", "equflashv2",
                                  "gemnet", "gemnet-q", "gemnet-oc"])
def test_training_records_binding_and_writes_native_checkpoint(tmp_path, monkeypatch, name):
    from enerzyme.tasks.trainer import _load_state_dict
    from enerzyme.train import FFTrain

    monkeypatch.chdir(Path(__file__).resolve().parents[2] / "example/L3-COMT-aselmdb-smoke")
    config = yaml.safe_load(Path("config/train_otf_batch_recipe.yaml").read_text())
    params, layers = default_params(name)
    if name == "xpainn":
        pytest.importorskip("xequinet.nn.model")
        layers = with_core_params(name, layers, dict(node_dim=16, num_basis=7, edge_irreps="8x0e+4x1o+2x2e"))
    elif name == "facto":
        layers = with_core_params(name, layers, dict(preset="custom", num_blocks=2))
    elif name == "camp":
        params.update(dim_embedding=4)
    elif name == "equiformer":
        layers = with_core_params(name, layers, dict(num_layers=1, fc_neurons=[8]))
    elif name in ("gemnet", "gemnet-q", "gemnet-oc"):
        params.update(dim_embedding=10, num_rbf=5)
        layers = with_core_params(name, layers, dict(num_blocks=1, num_spherical=3, emb_size_edge=12))
    elif name == "spinconv":
        params.update(dim_embedding=6, num_rbf=9, hidden_channels=8, mid_hidden_channels=12)
        layers = with_core_params(name, layers, dict(sphere_size_lat=4, sphere_size_long=5, max_num_neighbors=3,
                                                      group_channels=4, num_interactions=2))
    elif name not in ("dpa3", "hyff", "allscaip", "cace", "mace", "mace_polar", "nequix", "eqnorm", "dpa4", "dpa4c", "tace", "tece"):
        params.update(dim_embedding=16, num_rbf=7)
    if name in ("spookynet", "allscaip", "hyff"):
        config["Datahub"]["features"]["S"] = "total_spin"
    if name in ("e2former_v3", "e2former_v3_flash"):
        layers = with_core_params(name, layers, dict(channels=16, light_channels=8, num_attn_heads=4,
                                  light_attn_heads=2, radial_hidden=8, num_cycles=1, grid_resolution=8))
        data = config["Datahub"]
        data["features"]["S"] = "total_spin"
        if name == "e2former_v3_flash":
            # This tiny dry fixture has no water metadata. Supply an explicit
            # per-atom mask using the normal dataset feature path.
            rows = pickle.loads(Path(data["data_path"]).read_bytes())
            for row in rows:
                row["hoh_o_mask"] = np.zeros(len(row["atom_type"]), dtype=np.int64)
            marked = tmp_path / "dry.pkl"
            marked.write_bytes(pickle.dumps(rows))
            data["data_path"] = str(marked)
            data["features"]["hoh_o_mask"] = "hoh_o_mask"
    if name in ("so3lr_efa", "equflash"):
        core = next(layer["params"] for layer in layers if layer["name"] == "Core")
        if name == "equflash":
            core.update(num_layers=2, lmax=1, radial_hidden=[8])
        else:
            core.update(num_features=16, era_lebedev_num=26)
    config["Modelhub"]["internal_FFs"]["FF01"].update(
        architecture=name, build_params=dict(params, block_backend="recipe"), layers=layers,
    )
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump(config))
    training = FFTrain(str(path), str(tmp_path))
    training.train_all()
    folder = tmp_path / f"FF01-{name}"
    saved = json.loads((folder / "recipe_plan.json").read_text())
    assert saved["architecture"] == name
    if name in ("eqnorm", "nequix", "equflash", "mace_polar", "escn", "esen", "equiformer_v2",
                "equiformer_v3", "tace", "tece", "dpa4", "dpa4c", "et", "quinnet", "visnet", "freecg",
                "visnet_lsrm", "visnet_pima", "tensornet", "tensornet2", "e2former", "e2former_lsr",
                "e2former_v2", "e2former_v3", "e2former_v3_flash", "physnet", "spookynet", "xpainn"):
        assert saved["block_recipe"]["preset"] == name
    if name == "so3lr_efa":
        assert saved["block_recipe"]["nonlocal_blocks"] == [0, 1]
    if name in ("m3gnet", "cace", "mattersim", "alignn", "chgnet", "dimenet", "dimenet++", "spinconv", "allscaip"):
        assert saved["block_recipe"]["embedding_bindings"]
    if name == "mattersim":
        assert saved["block_recipe"]["attention_blocks"] == [3, 4]
        assert saved["block_recipe"]["attention_bindings"]["hidden"] == "ffn.0"
    if name in ("dimenet", "dimenet++"):
        assert saved["block_recipe"]["bindings"]["readout"]["read_rbf"] == "dense_rbf"
    if name == "alignn":
        assert saved["block_recipe"]["bindings"]["layer"]["line_src_gate"] == "edge_update.src_gate"
    if name == "chgnet":
        assert saved["block_recipe"]["bindings"]["update"]["angle_delta"] == "angle.message"
    if name in ("alphanet", "camp", "geodite", "facto", "penne", "equiformer", "equflashv2",
                "gemnet", "gemnet-q", "gemnet-oc"):
        assert saved["block_recipe"]["preset"] == name
    width = {"xpainn": 16, "facto": 32}.get(name, params.get("dim_embedding"))
    assert saved["block_recipe"]["template"]["channels"] == width
    native = build(name, layers, params).double()
    assert saved["block_recipe"]["schedule"] == native.schedule
    _load_state_dict(native, torch.device("cpu"), folder / "model_best.pth", inference=True)
    batch = role_probe_inputs(native, make_batch(random_molecules(107, [4])))
    out = forward(native, batch, torch.double)
    assert torch.isfinite(out["E"]).all() and torch.isfinite(out["Fa"]).all()


@pytest.mark.parametrize("name", [
    "allegro", "grace", "leftnet", "reann", "equireann", "dpa3", "allscaip", "spinconv", "hyff",
])
def test_local_inference_defaults_and_cuda_override(name):
    from enerzyme.diagnostics.harness import recipe_pipeline

    defaults, layers = default_params(name)
    bound = dict(defaults, block_backend="recipe")
    file = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / f"recipe_{name}.yaml"
    standalone_layers, standalone = recipe_pipeline(file)
    for arch, stack, params in [(name, layers, bound), ("recipe", standalone_layers, standalone)]:
        model = build(arch, stack, params)
        assert getattr(model, "_joint_cpu_force_inference", False) == (name != "grace")
        assert model._joint_cuda_force_inference
        split = build(arch, stack, dict(params, cuda_force_inference="split"))
        assert not split._joint_cuda_force_inference
        assert getattr(split, "_joint_cpu_force_inference", False) == (name != "grace")


def test_migration_checks_the_bound_search_separately():
    report = audit(["camp"], core_params={"preset": "custom", "max_v": 2, "num_layers": 2})
    assert report["summary"]["with_rewrite_candidates"] == ["camp"]
    search = report["presets"]["camp"]["bound"]["rewrite_search"]
    assert search["variants"] > 0 and "dyad_sum" in search["operations"]
    shallow = audit(["camp"], core_params={"preset": "custom", "max_v": 0, "num_layers": 1})
    assert "dyad_sum" not in shallow["presets"]["camp"]["bound"]["rewrite_search"]["operations"]


def test_migration_compares_whole_examples():
    report = audit(["PaiNN", "SchNet"])
    assert report["summary"]["bound_strict_load"] == ["painn", "schnet"]
    assert not report["summary"]["same_checkpoint"]
    assert not report["summary"]["unbound"]
    assert not report["summary"]["without_rewrite_search"]
    assert "addcmul_transport_sum" in report["presets"]["painn"]["bound"]["rewrite_search"]["operations"]
    assert not report["summary"]["without_rewrite_candidate"]
    separated = {"example": {"parameters": 9, "examples": {
        "x": {"parameters": 9, "differences": ["fields"]},
        "y": {"parameters": 9, "differences": ["parameter_shapes"]},
    }}}
    assert not summarize(separated)["same_boundary_and_shapes"]
    assert summarize({**separated, "absent": {"unavailable": "missing dependency"}})["unbound"] == ["example"]


@pytest.mark.parametrize("name,options", [
    ("tace", {"tensor_basis": "cartesian"}),
    ("tensornet2", {"equivariance_group": "SO(3)"}),
])
def test_migration_checks_core_options_on_both_models(name, options):
    report = audit([name], core_params=options)
    assert report["presets"][name]["core_params"] == options
    assert report["summary"]["bound_strict_load"] == [name]


@pytest.mark.parametrize("name,options,operation", [
    ("visnet", {"num_layers": 2, "vertex_type": "edge"}, "rejection_inner"),
    ("tensornet2", {"equivariance_group": "SO(3)"}, "matrix_product"),
    ("tace", {"tensor_basis": "cartesian"}, "cartesian_couple"),
    ("e2former_lsr", {"tp_type": "dot_alpha_small", "long_layers": 1}, "degree_dot"),
    ("e2former_v3_flash", {"num_cycles": 1}, "bank_join"),
    ("equiformer_v3", {"num_layers": 2, "drop_path_rate": 0.2}, "graph_drop_path"),
    ("physnet", {"num_blocks": 2, "dropout_rate": 0.2}, "dropout"),
    ("spookynet", {"num_modules": 2, "use_efa": True, "efa_lebedev_num": 50}, "euclidean_attention"),
    ("xpainn", {"action_blocks": 2, "num_basis": 7}, "index_add_receiver"),
    ("grace", {"preset": "2L-L"}, "degree_modulate"),
    ("dpa3", {"nlayers": 3, "n_multi_edge_message": 2, "activation": "silut:2.5"}, "silut"),
    ("spinconv", {"num_interactions": 2}, "spin_convolution"),
    ("allscaip", {"equivariant_mode": True}, "slot_invariants"),
    ("hyff", {"atomic_numbers": [8, 6, 1]}, "species_mlp"),
    ("equireann", {"elemental": True, "atomic_numbers": [1, 6, 8]}, "species_mlp"),
])
def test_export_template_cli(tmp_path, monkeypatch, name, options, operation):
    from enerzyme.models.mp.recipe import build_recipe, check_recipe, load_recipe
    from enerzyme.diagnostics.audit.migration import main

    if name == "xpainn":
        pytest.importorskip("xequinet.nn.model")
    export = tmp_path / "program.yaml"
    report = tmp_path / "comparison.json"
    monkeypatch.setattr("sys.argv", ["audit_recipe_migration", name, "--core-params", json.dumps(options),
                                     "--export-template", str(export), "--out", str(report)])
    main()
    spec = load_recipe(export)
    _, programs = check_recipe(spec)
    assert operation in {op.kind for block in programs.values() for op in block.ops}
    assert build_recipe(spec).recipe_spec["schedule"] == spec["schedule"]
    row = json.loads(report.read_text())["presets"][name]
    assert row["core_params"] == options
    assert "template" not in row["bound"]


def test_migration_reports_cpu_execution_settings_separately():
    report = audit(["et"])
    bound = report["presets"]["et"]["bound"]
    assert bound["strict_load_both_ways"]
    options = bound["cpu_kernel_options"]
    assert options["native"] == {"training": {}, "inference": {}}
    assert options["bound"] == {"training": {"max_fusion_size": 1}, "inference": {"max_fusion_size": 1}}


def test_core_overrides_are_isolated_from_default_and_execution_options():
    _, layers = default_params("tace")
    old = deepcopy(layers)
    updated = with_core_params("tace", layers, {"tensor_basis": "cartesian"})
    assert layers == old
    assert next(layer for layer in updated if layer["name"] == "Core")["params"]["tensor_basis"] == "cartesian"
    for settings in (["cartesian"], {"block_backend": "native"}, {"cuda_force_inference": "split"}):
        with pytest.raises(ValueError, match="core_params"):
            with_core_params("tace", layers, settings)
    with pytest.raises(ValueError, match="num_layres"):
        audit(["visnet"], core_params={"num_layres": 1})
    with pytest.raises(ValueError, match="one preset with a recipe binding"):
        audit(["tace", "tece"], include_template=True)
    with pytest.raises(ValueError, match="single preset"):
        audit(["tace", "tece"], core_params={"tensor_basis": "cartesian"})


@pytest.mark.parametrize("options", [["largo"], {"block_backend": "recipe"}, {"cuda_force_inference": "split"},
                                     {"e3nn_codegen": "fx"}])
def test_force_probe_separates_shared_settings_from_execution(options):
    from enerzyme.diagnostics.audit.forces import check

    with pytest.raises(ValueError, match="--build-params"):
        check("hyff", torch.float32, 5e-4, 5e-4, torch.device("cpu"), build_params=options)


def test_migration_activates_spookynet_orbitals_and_efa():
    settings = dict(num_modules=2, use_efa=True, use_irreps=False, efa_lebedev_num=50)
    report = audit(["spookynet"], devices=["cpu"], core_params=settings)
    row = report["presets"]["spookynet"]["bound"]
    assert any(key.endswith("element_embedding") for key in row["activated_matrices"])
    assert row["program_schedule"] == ["layer0", "layer1"]
    for probe in row["force_training"].values():
        assert probe["active_efa_projections"] == 6


def test_migration_probes_active_nonlocal_projections():
    report = audit(["SO3LR_EFA"], devices=["cpu"])
    assert report["summary"]["bound_strict_load"] == ["so3lr_efa"]
    row = report["presets"]["so3lr_efa"]["bound"]
    assert row["program_schedule"] == ["local0", "nonlocal0", "local1", "nonlocal1", "local2"]
    assert row["activated_matrices"] == [
        f"blocks.{i}.nonlocal_update.mlp_2.weight" for i in row["nonlocal_blocks"]
    ]
    for probe in row["force_training"].values():
        assert probe["active_efa_projections"] == 6
