"""Native SO(2) parameter paths, full templates and measured local-frame programs."""

from copy import deepcopy
import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites
from ..helpers.recipe_basis import assert_basis_search
from ..helpers.recipe_line import CONFIG, binding_pair, check_values, evaluate, images, schema
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

_NAMES = ["escn", "esen", "equiformer_v2", "equiformer_v3"]


def _pair(name, **options):
    params = dict(sphere_channels=8, edge_channels=5)
    if name.startswith("equiformer_"):
        params.update(
            num_heads=2, attn_alpha_channels=3, attn_hidden_channels=6, attn_value_channels=4, ffn_hidden_channels=7
        )
    else:
        params["hidden_channels"] = 7
    return binding_pair(name, build_params=dict(dim_embedding=10, num_rbf=6), **{**params, **options})


def _batch():
    return make_batch(random_molecules(91, [5, 4, 1]))


@pytest.mark.parametrize("name", _NAMES)
def test_binding_and_parent_hooks(name):
    native, bound = _pair(name)
    info = bound.block_recipe
    assert info["preset"] == name
    assert info["template"]["schedule"] == ["seed", "layer0", "layer1"]
    assert all(isinstance(b.fn, torch.fx.GraphModule) and not b.fn.state_dict() for b in bound.blocks)
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    for batch in (images(), make_batch(random_molecules(92, [1]))):
        check_values(native, [(bound, pairs)], batch)
    block = bound.blocks[0]
    parent = dict(escn="message_block", esen="edge_wise").get(name, "ga")
    calls = []
    with block.fn.register_forward_hook(lambda *_: calls.append("fx")):
        with block.module.get_submodule(parent).register_forward_hook(lambda *_: calls.append(parent)):
            forward(bound, _batch(), torch.double)
        forward(bound, _batch(), torch.double)
    assert calls == [parent, "fx"]
    bound.load_state_dict(native.state_dict(), strict=True, assign=True)
    clone = deepcopy(bound)
    values = forward(clone, _batch(), torch.double)
    expected = forward(native, _batch(), torch.double)
    torch.testing.assert_close(values["atom_sphere_feature"], expected["atom_sphere_feature"])


def _exported(native, bound):
    info = json.loads(json.dumps(bound.block_recipe))
    name, spec = info["preset"], info["template"]
    validator, _ = schema(name)
    validator.validate(spec)
    layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    params.update(dim_embedding=native.dim_embedding, num_rbf=native.num_rbf, recipe=spec)
    recipe = build("recipe", layers, params).double()
    assert recipe.feature_spec == native.feature_spec
    pairs = []
    # Map the standalone parameter tree using the exported paths only. The
    # order maps of a standalone convolution always use the V3 spelling.
    with torch.no_grad():
        for path, dst in recipe.named_parameters():
            if path.startswith("blocks."):
                _, index, _, label, tail = path.split(".", 4)
                op = label.removeprefix("op_")
                if int(index) == 0:
                    path = "embed." + info["embedding_bindings"][op] + "." + tail
                elif op == "norm":
                    path = "head." + info["head_bindings"][op] + "." + tail
                else:
                    block = spec["schedule"][int(index)]
                    target = info["bindings"][block][op]
                    if name in ("esen", "equiformer_v2"):
                        tail = tail.replace("so2_m_linear.", "so2_m_conv.")
                    if target.endswith("rad_func.net"):
                        tail = tail.removeprefix("net.")
                    suffix = "" if op == "alpha_dot" else "." + tail
                    path = f"blocks.{int(index)-1}.{target}{suffix}"
            src = native.get_parameter(path)
            dst.copy_(src.reshape_as(dst))
            pairs.append((src, dst))
    assert {src for src, _ in pairs} == set(native.parameters())
    return recipe, pairs


@pytest.mark.parametrize(
    "name,options",
    [
        ("escn", dict(num_layers=1, lmax=3, mmax=1, resolution=10)),
        ("escn", dict(num_layers=3, mmax=0)),
        ("esen", dict(num_layers=1, mmax=0, norm_type="layer_norm_sh", use_envelope=False)),
        ("esen", dict(act_type="s2", mlp_type="grid", mmax=1, grid_resolution=8)),
        ("esen", dict(lmax=3, mmax=2, num_layers=3, rescale_factor=3.7)),
        ("equiformer_v2", dict(num_layers=1, mmax=1, use_m_share_rad=True, use_fused_edges=True, avg_degree=4.1)),
        ("equiformer_v2", dict(num_layers=3, mmax=0, use_gate_act=True, use_atom_edge_embedding=False)),
        ("equiformer_v2", dict(use_sep_s2_act=False, use_attn_renorm=False, use_grid_mlp=True)),
        ("equiformer_v2", dict(lmax=3, mmax=1, use_grid_mlp=True, grid_resolution=10)),
        ("equiformer_v3", dict(num_layers=1, mmax=1, envelope_exponent=4, softcap=2.0, use_attn_renorm=False)),
        (
            "equiformer_v3",
            dict(num_layers=3, use_add_merge=True, use_atom_edge_embedding=False, norm_type="sep_layer_norm"),
        ),
        (
            "equiformer_v3",
            dict(mmax=1, use_rad_l_parametrization=False, use_envelope=False, norm_type="merge_rms_norm"),
        ),
        ("equiformer_v3", dict(use_fused_edges=True, use_fused_grid=True)),
        ("equiformer_v3", dict(attn_activation="sep-merge_gates2_swiglu_mem")),
    ],
)
def test_exported_program(name, options):
    # Grid quadrature and the standalone inverse scale are fixed at
    # construction. Build all three from the same FP64 constants.
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.double)
        native, bound = _pair(name, **options)
        standalone = _exported(native, bound)
    finally:
        torch.set_default_dtype(dtype)
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    if name != "equiformer_v2":
        check_values(native, [(bound, pairs), standalone], _batch())
        return
    # V2 stores scalar biases as [C] and the standalone SO3Linear uses [1, 1, C].
    expected = check_values(native, [(bound, pairs)], _batch())
    recipe, weights = standalone
    for enabled in (False, True):
        compile_layers(recipe, enabled=enabled)
        torch.testing.assert_close(evaluate(recipe, _batch()), expected, atol=1.0e-10, rtol=1.0e-10)
        for p, q in weights:
            assert (p.grad is None) == (q.grad is None)
            if p.grad is not None:
                torch.testing.assert_close(q.grad.reshape_as(p), p.grad, atol=1.0e-9, rtol=1.0e-9)


@pytest.mark.parametrize("strategy", ["breadth_first", "coverage"])
@pytest.mark.parametrize(
    "name,site",
    [
        ("escn", "layer0.joined:grid_after_concat"),
        ("esen", "layer0.so2_conv_1:so2_gauss"),
        ("equiformer_v2", "layer0.aggregate:rotated_sum"),
        ("equiformer_v2", "layer0.rad_func:species_projection"),
        ("equiformer_v2", "layer0.so2_conv_1:so2_gauss"),
        ("equiformer_v3", "layer0.local:rotate_before_map"),
        ("equiformer_v3", "layer0.so2_linear_2:so2_packed"),
    ],
)
def test_replay(name, site, strategy):
    native, model = _pair(name)
    # A preprojected table must be smaller than the edge embeddings it replaces.
    batch = make_batch(random_molecules(91, [20], density=0.12)) if "species_projection" in site else _batch()
    expected = evaluate(native, batch)
    report = explain_rewrites(model, algebra=True, search_strategy=strategy)
    compile_layers(model, policy=FusionPolicy(algebra=True, search_strategy=strategy))
    assert_basis_search(model.layer_plan.recipe_search.describe(), report, range(2) if name == "escn" else ())
    with trace_fusions() as events:
        evaluate(model, batch)
    if strategy == "breadth_first":
        # Preserve the original single-site profile and its exact search cap.
        row = next(r for r in events if r["workload"].get("sites") == [site])
    else:
        rule = site.split(":")[-1]
        row = next(r for r in events if site in r["workload"].get("sites", ())
                   and set(r["workload"]["operations"]) == {rule})
        if rule.startswith("so2_"):
            assert len(row["workload"]["sites"]) == 2 * len(model.blocks)
    record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    profile = dict(format=FORMAT, records=[record], algebra=True)
    if strategy == "coverage":
        profile["search_strategy"] = strategy
    compile_layers(model, policy=FusionPolicy(profile))
    with trace_fusions() as events:
        actual = evaluate(model, batch)
    assert any(r["selected"] and r["workload"] == row["workload"] for r in events)
    torch.testing.assert_close(actual, expected, atol=1.0e-9, rtol=1.0e-9)
    torch.testing.assert_close(
        [p.grad for p in model.parameters()], [p.grad for p in native.parameters()], atol=1.0e-9, rtol=1.0e-9
    )


def test_replay_uses_unmodified_interactions_before_a_policy_is_installed(monkeypatch):
    from enerzyme.diagnostics import calibration as calibrate_layers

    _, model = _pair("equiformer_v2")
    plans = []

    timer = calibrate_layers._step_timer

    def observe(*args, **kwargs):
        step = timer(*args, **kwargs)

        def measure(model, *, check=True, promote=False):
            if check:
                plans.append(model.layer_plan.recipe_search.describe())
            return step(model, check=check, promote=promote)

        return measure

    monkeypatch.setattr(calibrate_layers, "_step_timer", observe)
    policy = FusionPolicy(algebra=True, max_variants=2)
    result = calibrate_layers._replay(model, _batch(), policy, repeats=3)
    assert result["verified"]
    assert len(plans) == 6 and all(p == plans[0] for p in plans[1:])
    assert len(plans[0]["candidates"]) == 2


@pytest.mark.parametrize("name", _NAMES)
def test_fullgraph(name):
    native, bound = _pair(name)
    torch.compiler.reset()
    try:
        pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
        check_values(native, [(bound, pairs)], _batch(), compiled=True)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("name", _NAMES)
def test_force_inference_override(name):
    from enerzyme.models.presets import default_params

    params, layers = default_params(name)
    model = build(name, layers, dict(params, block_backend="recipe", cuda_force_inference="split"))
    assert model._joint_cpu_force_inference
    assert not model._joint_cuda_force_inference


def test_sphere_options():
    validator, spec = schema("escn")
    with pytest.raises(ValueError, match="sphere_channels"):
        check_recipe({**spec, "sphere_channels": False})
    with pytest.raises(ValueError, match="sphere_channels"):
        check_recipe({k: v for k, v in dict(spec, sphere_channels=8).items() if k != "sphere"})
    assert not validator.is_valid({**spec, "sphere_channels": -1})
    with pytest.raises(ValueError, match="dropout"):
        _pair("equiformer_v3", value_drop=0.2)
    with pytest.raises(ValueError, match="dropout"):
        _pair("equiformer_v2", alpha_drop=0.1)


def test_v3_projection_and_attention_options():
    _, model = _pair("equiformer_v3", norm_type="merge_rms_norm", softcap=1.2)
    spec = model.block_recipe["template"]
    validator, _ = schema("equiformer_v3")

    def options(label, layer="layer0"):
        return next(line[-1] for line in spec["blocks"][layer]["ops"] if line[0] == label)

    # Initialization follows the input width of the second SO(2) projection.
    projection = options("so2_linear_2")
    assert projection["m0_gain_rows"] == model.blocks[0].module.ga.so2_linear_2.num_in_channels
    assert options("alpha_norm") == {"heads": 2, "norm": "rms"}
    assert options("weights")["softcap"] == 1.2
    for label, key, invalid, message in (
        ("so2_linear_2", "m0_gain_rows", 0, "m0_gain_rows"),
        ("so2_linear_2", "m0_gain_rows", 100, "m0_gain_rows"),
        ("alpha_norm", "heads", 4, "head_norm"),
        ("weights", "softcap", -1, "softcap"),
    ):
        opt = options(label)
        old, opt[key] = opt[key], invalid
        with pytest.raises(ValueError, match=message):
            check_recipe(spec)
        opt[key] = old
    # Editing one exported layer must leave all other layers alone.
    options("weights")["softcap"] = 2.0
    assert options("weights", "layer1")["softcap"] == 1.2
    del projection["scalar_gain"]
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="m0_gain_rows"):
        check_recipe(spec)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_esen_shared_grid(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    models = _pair("esen", act_type="s2", mlp_type="grid", mmax=1, grid_resolution=8)
    data = {k: v.to(device) if torch.is_tensor(v) else v for k, v in _batch().items()}
    for model in models:
        model.to(device)
        assert not any("grid_mat" in k for k in model.state_dict())
        for block in model.blocks:
            assert block.module.edge_wise.SO3_grid is model.SO3_grid
            assert block.module.atom_wise.grid is model.SO3_grid[2][2]
        for matrix in model.SO3_grid.buffers():
            assert matrix.device == next(model.parameters()).device and matrix.dtype == torch.double
    native, bound = models
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    check_values(native, [(bound, pairs)], data)


def test_shared_esen_window(monkeypatch):
    from enerzyme.models.esen.native import interaction
    from enerzyme.models.mp.message import so2

    calls = []
    original = interaction.polynomial_envelope

    def record(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(interaction, "polynomial_envelope", record)
    monkeypatch.setattr(so2, "polynomial_envelope", record)
    for enabled in (True, False):
        for model in _pair("esen", num_layers=3, use_envelope=enabled):
            calls.clear()
            evaluate(model, _batch())
            assert len(calls) == int(enabled)


@pytest.mark.parametrize("name", _NAMES)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cold_joint_forces(name, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    native, model = (m.to(device) for m in _pair(name, mmax=1))
    assert getattr(model, f"_joint_{device}_force_inference")
    data = {k: v.to(device) if torch.is_tensor(v) else v for k, v in _batch().items()}
    if name != "equiformer_v3":
        assert model.embed.mapping.device == next(model.parameters()).device
    else:
        data["edge_envelope_weight"] = torch.linspace(
            0.2, 0.99, len(data["idx_i"]), device=device, dtype=torch.double
        ).unsqueeze(-1)
    torch.compiler.reset()
    try:
        expected = forward(native, data, torch.double)
        # The very first forward on this device must not store a dual tensor
        # in CoefficientMapping or require a warm-up outside the compiler.
        actual = forward(torch.compile(model, backend="aot_eager"), data, torch.double)
        for key in ("E", "Fa", "atom_sphere_feature"):
            torch.testing.assert_close(actual[key], expected[key])
        for retain in (True, False):

            def gradient(out):
                return torch.autograd.grad(out["E"].sum(), out["Ra"], retain_graph=retain)[0]

            torch.testing.assert_close(gradient(actual), gradient(expected))
        evaluate(model, data)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("name", ["equiformer_v2", "equiformer_v3"])
def test_graph_drop_path_matches_native_draws_and_export(name):
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.double)
        native, bound = _pair(name, drop_path_rate=0.45)
        recipe, pairs = _exported(native, bound)
    finally:
        torch.set_default_dtype(dtype)
    assert bound._match_training_dropout and recipe._match_training_dropout
    batch = _batch()
    with torch.random.fork_rng(devices=[]):
        for seed in (117, 914):
            torch.random.default_generator.manual_seed(seed)
            expected = evaluate(native, batch)
            state = torch.get_rng_state()
            for model, weights in [(bound, zip(native.parameters(), bound.parameters(), strict=True)), (recipe, pairs)]:
                torch.random.default_generator.manual_seed(seed)
                actual = evaluate(compile_layers(model), batch)
                assert torch.equal(torch.get_rng_state(), state)
                torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
                for p, q in weights:
                    assert (p.grad is None) == (q.grad is None)
                    if p.grad is not None:
                        torch.testing.assert_close(q.grad.reshape_as(p), p.grad, atol=1e-9, rtol=1e-9)
