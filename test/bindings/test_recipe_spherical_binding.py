"""Check generated dual-stream steps against the original preset calls."""

from contextlib import ExitStack
from copy import deepcopy
import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.mp.recipe import explain_rewrites
from enerzyme.models.mp.recipe.search import search_inputs
from enerzyme.models.presets import default_params
from ..helpers.recipe_basis import assert_basis_search
from ..helpers.recipe_forces import fullgraph_forces
from enerzyme.diagnostics.harness import build, forward, recipe_pipeline
from ..recipes.test_recipe_spherical import CONFIG, PRESETS, _batch, _evaluate


def _pair(name, **options):
    params, layers = default_params(name)
    settings = next(layer["params"] for layer in layers if layer["name"] == "Core")
    if "num_features" in options:
        params.update(dim_embedding=options["num_features"], num_rbf=7)
    settings.update(options)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(492)
        native = build(name, layers, params).double()
        rng = torch.get_rng_state()
        torch.random.default_generator.manual_seed(492)
        bound = build(name, layers, dict(params, block_backend="recipe")).double()
        assert torch.equal(torch.get_rng_state(), rng)
        assert list(native.state_dict()) == list(bound.state_dict())
        torch.testing.assert_close(native.state_dict(), bound.state_dict(), rtol=0, atol=0)
        assert list(dict(native.named_parameters())) == list(dict(bound.named_parameters()))
        assert native.requires == bound.requires and native.schedule == bound.schedule
        assert explain_layers(native)["projections"] == explain_layers(bound)["projections"]
        # The native identity initializer would hide errors in the global op.
        with torch.no_grad():
            for block in native.blocks:
                if block.nonlocal_update is not None:
                    block.nonlocal_update.mlp_2.weight.normal_(std=0.04)
                    block.nonlocal_update.efa.frequencies.mul_(0.83)
        bound.load_state_dict(native.state_dict(), strict=True)
        native.load_state_dict(bound.state_dict(), strict=True)
    return native, bound


def _grads(model):
    return {k: p.grad for k, p in model.named_parameters()}


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_preset_program_uses_live_parameters(name, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    native, bound = _pair(name)
    native.to(device)
    bound.to(device)
    plan = json.loads(json.dumps(bound.block_recipe))
    assert plan["preset"] == name
    assert plan["nonlocal_blocks"] == ([0, 1] if name.endswith("efa") else [])
    _, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    spec = params["recipe"]
    for key in ("blocks", "schedule", "sphc", "edge_convention"):
        assert plan["template"][key] == spec[key]

    for isolated in (False, True):
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in _batch(isolated).items()}
        for enabled in (False, True):
            expected = _evaluate(native, batch, capture_states=not enabled)
            calls = []
            with ExitStack() as stack:
                for i, block in enumerate(bound.blocks):
                    assert block.euclidean_attention_block.filter_net_ev is block.filter_net_ev
                    for kind, fn in (("local", block.fn), ("nonlocal", block.nonlocal_fn)):
                        if fn is not None:
                            assert isinstance(fn, torch.fx.GraphModule)
                            assert not list(fn.buffers()) and not list(fn.parameters())
                            key = f"{kind}{i}"
                            stack.enter_context(fn.register_forward_hook(lambda *_, key=key: calls.append(key)))
                actual = _evaluate(compile_layers(bound, enabled=enabled), batch, capture_states=not enabled)
            assert calls == spec["schedule"]
            torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
            torch.testing.assert_close(_grads(bound), _grads(native), atol=1e-9, rtol=1e-9)
            if not isolated and name.endswith("efa"):
                for key, p in bound.named_parameters():
                    if ".efa.proj_" in key:
                        assert p.grad is not None and torch.count_nonzero(p.grad)


def _train(model, data, compiled=False):
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, data) if compiled else forward(model, data, torch.double, train=True)
    keys = ("E", "Fa", "Ea", "Qa", "atom_sphere_feature", "E_ele_a", "E_disp_a", "E_zbl_a")
    loss = out["E"].square().mean() + (out["Fa"] - data["Ra"].cos()).square().mean()
    loss.backward()
    return {k: out[k].detach() for k in keys if k in out}, _grads(model)


@pytest.mark.parametrize("name", PRESETS)
def test_fullgraph_coordinate_vjp(name):
    native, bound = _pair(name)
    batch = _batch(False)
    offsets = torch.zeros((len(batch["idx_i"]), 3), dtype=torch.double)
    offsets[batch["idx_i"] == 1, 0] = 0.08
    offsets[batch["idx_j"] == 1, 0] = -0.08
    batch["offsets"] = offsets
    torch.compiler.reset()
    try:
        torch.testing.assert_close(_train(bound, batch, compiled=True), _train(native, batch), atol=1e-8, rtol=1e-8)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_joint_cpu_force_inference_keeps_energy_derivatives(backend):
    native, bound = _pair("so3lr_efa", num_features=16, era_lebedev_num=26)
    model = bound if backend == "recipe" else native
    assert model._joint_cpu_force_inference
    graphs = []

    def capture(graph, inputs):
        graphs.append({getattr(node.target, "__name__", "") for node in graph.graph.nodes})
        return graph.forward

    torch.compiler.reset()
    try:
        compiled = torch.compile(model, backend=capture)
        for isolated in (False, True):
            data = _batch(isolated)
            expected = forward(native, data, torch.double)
            actual = forward(compiled, data, torch.double)
            for key in ("E", "Fa", "Qa", "E_ele_a", "E_disp_a", "E_zbl_a"):
                torch.testing.assert_close(actual[key], expected[key])
            assert not actual["Fa"].requires_grad
            for retain in (True, False):
                gradient, = torch.autograd.grad(actual["E"].sum(), actual["Ra"], retain_graph=retain)
                torch.testing.assert_close(gradient, -expected["Fa"])
        assert any({"linear", "einsum"}.issubset(graph) for graph in graphs)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("name,active", [("so3krates", [1, 3]), ("so3lr", [0]), ("efa", []), ("so3lr_efa", [2])])
def test_custom_nonlocal_schedule_and_heads(name, active):
    native, bound = _pair(
        name, num_features=24, num_heads=6, degrees=[3, 1, 0, 2], num_layers=4,
        initialize_ev_to_zeros=False, layer_normalization_1=False, layer_normalization_2=True,
        residual_mlp_1=True, residual_mlp_2=True, interaction_bias=False, qk_non_linearity="silu",
        message_normalization="sqrt_num_features", era_use_in_iterations=active,
        era_lebedev_num=26, era_max_frequency=2.7, era_max_length=6., era_qk_num_features=9, era_v_num_features=7,
    )
    assert bound.block_recipe["nonlocal_blocks"] == active
    schedule = bound.block_recipe["template"]["schedule"]
    spec, programs, _ = search_inputs(bound)
    assert len(schedule) == 4 + len(active)
    assert spec["schedule"] == list(programs) == schedule
    for i in range(4):
        local = programs[f"local{i}"]
        assert any(op.kind == "head_mul" for op in local.ops)
        if i in active:
            remote = programs[f"nonlocal{i}"]
            assert any(op.kind == "euclidean_attention" for op in remote.ops)
    data = _batch(False)
    torch.testing.assert_close(_train(compile_layers(bound), data), _train(native, data), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("name", PRESETS)
def test_replay_executes_each_spherical_stage_in_order(name):
    native, bound = _pair(name, num_features=24, era_lebedev_num=26)
    batch = _batch(False)
    stages = bound.block_recipe["stages"]
    assert list(stages) == bound.block_recipe["template"]["schedule"]
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    local = [i for i, stage in enumerate(stages) if stage.startswith("local")]
    assert_basis_search(bound.layer_plan.recipe_search.describe(), explain_rewrites(bound, algebra=True), local, reads=2)
    with trace_fusions() as trace:
        _train(bound, batch)
    rows = [row for row in trace if row["workload"]["rule"] == "recipe_contractions"]
    # Replay a partial rewrite as well as the plan that groups all local
    # filters. The latter interleaves optional EFA updates on the same owners.
    partial = next(r for r in rows if r["workload"]["sites"] == ["local1.inv_sum:weighted_sum"])
    grouped = next(r for r in rows if "radial_projection" in r["workload"]["operations"]
                   and r["workload"]["operations"].count("sparse_weighted_sum") == len(bound.blocks))
    for row in (partial, grouped):
        workload = row["workload"]
        assert workload["architecture"] == name
        assert workload["layout"] == [
            [0, 0] if key.startswith("nonlocal") else [workload["shape"][0], 0] for key in stages
        ]
        record = dict(row, verified=True, plain_ms=[2.] * 3, candidate_ms=[1.] * 3, first_ms=1.)
        compile_layers(bound, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
        search = bound.layer_plan.recipe_search
        plan = next(p for p in search.candidates if p.key["graph_id"] == workload["graph_id"])
        calls = []

        def observe(module, args, kwargs, result, *, key):
            stage = stages[key]
            assert args[0] is bound.get_submodule(stage["owner"])
            if stage["attr"] == "nonlocal_fn":
                assert kwargs["x"] is calls[-1][1] and kwargs["extra"][0] is calls[-1][2]
                assert result[1] is kwargs["extra"][0]
                assert kwargs["num_graphs"] == len(batch["N"])
            else:
                assert (kwargs["radial_cache"] is not None) == plan.grouped
            calls.append((key, *result))

        with ExitStack() as hooks, trace_fusions() as replay:
            for key, code in zip(stages, plan.blocks, strict=True):
                hooks.enter_context(code.fn.register_forward_hook(
                    lambda *args, key=key: observe(*args, key=key), with_kwargs=True))
            actual = _train(bound, batch)
        assert [k for k, *_ in calls] == list(stages)
        assert any(r["selected"] and r["workload"] == workload for r in replay)
        torch.testing.assert_close(actual, _train(native, batch), atol=1e-9, rtol=1e-9)
    # A different neighborhood cannot reuse this record.
    isolated = _batch(True)
    with trace_fusions() as replay:
        actual = _train(bound, isolated)
    assert not any(r["selected"] for r in replay)
    torch.testing.assert_close(actual, _train(native, isolated), atol=1e-9, rtol=1e-9)


def test_spherical_search_respects_nested_hooks_and_md_edge_budget():
    native, bound = _pair("so3lr_efa", num_features=24, era_lebedev_num=26)
    compile_layers(bound, policy=FusionPolicy())
    block = bound.blocks[0]
    batch = _batch(False)
    expected = _train(native, batch)
    calls = []
    with block.nonlocal_fn.register_forward_hook(lambda *_: calls.append("graph")):
        with block.nonlocal_update.efa.register_forward_hook(lambda *_: calls.append("native")):
            torch.testing.assert_close(_train(bound, batch), expected, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(_train(bound, batch), expected, atol=1e-9, rtol=1e-9)
        with md_inference_kernels(edge_limit=2):
            torch.testing.assert_close(_train(bound, batch), expected, atol=1e-9, rtol=1e-9)
    assert calls == ["native", "graph"]


def test_spherical_one_way_edges_with_negative_senders():
    native, bound = _pair("so3krates", num_features=12, num_heads=3, initialize_ev_to_zeros=False)
    features = torch.randn(4, 12, dtype=torch.double, requires_grad=True)
    radial = torch.randn(3, 7, dtype=torch.double, requires_grad=True)
    vectors = torch.randn(3, 3, dtype=torch.double, requires_grad=True)
    inputs = dict(atom_embedding=features, rbf=radial, vij_sr=vectors, Dij_sr=vectors.norm(dim=1),
                  idx_i_sr=torch.tensor([0, 1, 3]), idx_j_sr=torch.tensor([-1, -2, -4]))
    expected, actual = native.get_output(**inputs), bound.get_output(**inputs)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    gradients = [torch.autograd.grad(sum(t.sum() for t in out.values()), (features, radial, vectors),
                                     retain_graph=True) for out in (expected, actual)]
    torch.testing.assert_close(*gradients, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("name", PRESETS)
def test_resume_after_parameter_replacement(name):
    native, bound = _pair(name)
    opt = torch.optim.Adam(native.parameters())
    batch = _batch(False)
    _train(native, batch)
    opt.step()
    bound.load_state_dict(deepcopy(native.state_dict()), strict=True, assign=True)
    bound = deepcopy(bound)
    other = torch.optim.Adam(bound.parameters())
    other.load_state_dict(deepcopy(opt.state_dict()))
    torch.testing.assert_close(_train(bound, batch), _train(native, batch), atol=1e-9, rtol=1e-9)
    opt.step()
    other.step()
    torch.testing.assert_close(bound.state_dict(), native.state_dict(), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("device,dtype", [("cpu", torch.bfloat16), ("cuda", torch.float16)])
def test_nonlocal_autocast_uses_feature_precision(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    native, bound = _pair("efa")
    update = native.to(device=device, dtype=torch.float32).blocks[0].nonlocal_update
    block = bound.to(device=device, dtype=torch.float32).blocks[0]
    x = torch.randn(7, bound.num_features, device=device, requires_grad=True)
    positions = torch.randn(7, 3, device=device, requires_grad=True)
    batch = torch.tensor([0, 0, 0, 1, 1, 1, 1], device=device)
    chi = torch.randn(7, bound.m_tot, device=device)
    with torch.autocast(device, dtype=dtype):
        expected = x + update(x, positions, batch, num_graphs=2)
        actual, unchanged = block.nonlocal_fn(block, x=x, extra=(chi,), positions=positions,
                                             batch=batch, num_graphs=2)
    assert unchanged is chi
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    gradients = [torch.autograd.grad(y.square().sum(), (x, positions)) for y in (expected, actual)]
    torch.testing.assert_close(*gradients)


@pytest.mark.parametrize("path", ["euclidean_attention_block", "interaction_block", "mlp_1",
                                   "nonlocal_update", "nonlocal_update.efa"])
def test_parent_hooks_use_original_call_boundaries(path):
    native, bound = _pair("so3lr_efa")
    batch = _batch(False)
    calls = []
    with bound.blocks[0].fn.register_forward_hook(lambda *_: calls.append("fn")):
        with bound.blocks[0].get_submodule(path).register_forward_hook(lambda *_: calls.append("parent")):
            torch.testing.assert_close(_train(bound, batch), _train(native, batch))
        _train(bound, batch)
    assert calls == ["parent", "fn"]
