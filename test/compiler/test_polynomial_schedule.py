"""Select a sparse channel schedule by graph shape, including one independent recipe."""

from pathlib import Path

import pytest
import torch

from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.models.mp.equivariant import _polynomial
from scripts.benchmarks.architectures.bench_references import _require_dispatch
from ..bindings.test_recipe_allegro_binding import _pair as allegro


def _quadrupoles():
    layers, params = recipe_pipeline(Path(__file__).resolve().parents[2] / "example/compiler/two_hop_channels.yaml")
    ops = {op[0]: op for op in params["recipe"]["blocks"]["update"]["ops"] if isinstance(op[0], str)}
    params["num_rbf"] = params["recipe"]["num_rbf"] = params["dim_embedding"] * 3
    ops["angular"][-1] = 2
    # 3 even scalar paths, 4 polar and 2 axial vector paths.
    ops["radial"][-1][-1] = "9C"
    return build("recipe", layers, params)


def test_row_local_angular_ports_in_custom_network():
    from scripts.benchmarks.architectures.bench_periodic import _check_polynomial

    model = _quadrupoles()
    graph = model.blocks[0].fn.graph
    assert [n.meta["polynomial_uuu"] for n in graph.nodes if "polynomial_uuu" in n.meta] == ["edge"]
    compile_layers(model, policy=FusionPolicy(algebra=True))
    assert all(c.key["operations"] != ["polynomial_channel_products"] for c in model.layer_plan.recipe_search.candidates)
    with pytest.raises(ValueError, match="polynomial"):
        _require_dispatch("polynomial", dict(attempts=2, executed=2, polynomial=1))
    counts = dict(attempts=3, executed=3, polynomial=2, polynomial_attempts=2)
    _check_polynomial("polynomial", counts)
    with pytest.raises(ValueError, match="polynomial"):
        _check_polynomial("polynomial", dict(counts, polynomial=1))


def test_deterministic_search_preserves_analytic_rows_and_skips_rejected_trials():
    from enerzyme._execution import execution
    from enerzyme.models.mp.recipe.execution import _channel_choice

    dynamic = _quadrupoles().float()
    shared = allegro(num_tensor_features=8, l_max=1)[1]
    with execution(deterministic=True):
        for model in (shared, dynamic):
            compile_layers(model, policy=FusionPolicy(algebra=True))
            operations = [row.key["operations"] for row in model.layer_plan.recipe_search.candidates]
            assert not any("receiver_moments_bmm" in ops or "packed_cg" in ops for ops in operations)
            if model is shared:
                assert operations[0] == ["channel_products"]
        # Inspect CUDA schedules without requiring a GPU on the build host.
        base = dynamic.layer_plan.recipe_search.reference
        assert _channel_choice(base, 1 << 20, "joint", cuda=True) is None
        assert _channel_choice(base, 1 << 20, "polynomial", cuda=True).key["operations"] == [
            "polynomial_channel_products"
        ]


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")
def test_policy_installed_before_device_and_dtype_conversion():
    policy = FusionPolicy(algebra=True, workspace_bytes=1 << 20)
    model = compile_layers(_quadrupoles().float(), policy=policy)

    def polynomial():
        assert model.layer_plan.policy is policy
        search = model.layer_plan.recipe_search
        return search is not None and any(
            c.key["operations"] == ["polynomial_channel_products"] for c in search.candidates
        )

    assert not polynomial()
    model.cuda()
    assert polynomial()
    model.double()
    assert not polynomial()
    model.float()
    assert polynomial()
    model.cpu()
    assert not polynomial()


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")
def test_deterministic_cap_preserves_full_polynomial_replay():
    from enerzyme._execution import execution
    from enerzyme.models.mp.recipe.execution import compile_search

    model = _quadrupoles().float().cuda()
    with execution(deterministic=True):
        def search(limit, recorded=None):
            return compile_search(model, (), limit, algebra=True, workspace_bytes=1 << 20, recorded=recorded)

        only, = search(1).candidates
        assert only.key["operations"] == ["polynomial_channel_products"]
        restored, = search(1, set(only.key["operations"])).candidates
        assert restored.key == only.key
        assert search(12).candidates[0].key == only.key


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")
@pytest.mark.parametrize("kind", ["edge", "shared"])
def test_force_training_and_complete_fallback(kind, monkeypatch):
    pytest.importorskip("triton")
    model = _quadrupoles() if kind == "edge" else allegro(num_tensor_features=8, l_max=2)[1]
    model.train().float().cuda()
    data = make_batch(random_molecules(35, [6, 3]), dtype=torch.float32)
    data = {k: v.cuda() if torch.is_tensor(v) else v for k, v in data.items()}
    policy = FusionPolicy(algebra=True)
    compile_layers(model, policy=policy)

    def run():
        model.zero_grad(set_to_none=True)
        with trace_fusions() as events:
            out = forward(model, data, torch.float32, train=True)
            (out["E"].square().mean() + (out["Fa"] - data["Ra"].cos()).square().mean()).backward()
        trial, = (e for e in events if e["workload"].get("operations") == ["polynomial_channel_products"])
        return (out["E"], out["Fa"], {k: p.grad for k, p in model.named_parameters()}), trial

    expected, event = run()
    policy._trial = event["workload"]
    actual, event = run()
    assert event["selected"] and 0 < event["backend_workspace_bytes"] <= policy.workspace_bytes
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    # If a subsequent site fails, discard any earlier fast results.
    plan, seen = _polynomial._plan, []

    def reject(*args):
        seen.append(True)
        return plan(*args) if len(seen) < len(event["workload"]["sites"]) else None

    monkeypatch.setattr(_polynomial, "_plan", reject)
    recovered, declined = run()
    assert seen and not declined["selected"]
    torch.testing.assert_close(recovered, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")
def test_replay_keeps_weight_updates_and_rejects_changed_coefficients():
    pytest.importorskip("triton")
    from enerzyme.models.mp.nn.md_kernels import channel_product_kernels
    from enerzyme.models.mp.replay import ForceLossReplay
    from .test_receiver_tiles import graph

    net = compile_layers(_quadrupoles().float().cuda().train())
    data = {k: v.to("cuda", torch.float32 if v.is_floating_point() else v.dtype) if torch.is_tensor(v) else v
            for k, v in graph().items()}
    x = data["Ra"]
    args = (x, data["idx_i"], data["idx_j"], x.new_zeros(1), torch.zeros_like(x), data["offsets"])

    def reject_hooks(model, run):
        p = next(p for p in model.parameters() if p.requires_grad)
        for register in (p.register_hook, p.register_post_accumulate_grad_hook):
            with register(lambda _: None), pytest.raises(ValueError, match="parameter gradient hooks"):
                run()

    with channel_product_kernels("polynomial") as counts:
        reject_hooks(net, lambda: ForceLossReplay(net, data))
        step = ForceLossReplay(net, data, energy_weight=.2)
        assert counts["polynomial"] == counts["attempts"] >= 1
        opt = torch.optim.SGD(step.model.parameters(), lr=.001)
        step(*args)
        opt.step()
        reject_hooks(step.model, lambda: step(*args))
        step(*args)
        assert step.hits == 2
        cg = next(t for name, t in step.model.named_buffers() if "_w3j_" in name)
        cg.neg_()
        with pytest.raises(ValueError, match="recapture"):
            step(*args)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("kind", ["edge", "shared"])
def test_receiver_matrix_can_compose_or_retry_without_the_products(monkeypatch, kind, device):
    from enerzyme.models.mp.recipe import moment_bmm

    if device == "cuda":
        if not torch.cuda.is_available() or not torch.version.cuda:
            pytest.skip("CUDA")
        pytest.importorskip("triton")
    torch.manual_seed(37)
    model = _quadrupoles() if kind == "edge" else allegro(num_tensor_features=8, l_max=2)[1]
    model.to(device=device, dtype=torch.float32).train()
    data = make_batch(random_molecules(35, [6, 3]), dtype=torch.float32)
    data = {k: v.to(device) if torch.is_tensor(v) else v for k, v in data.items()}
    policy = FusionPolicy(algebra=True, max_variants=12, workspace_bytes=64 << 20)
    compile_layers(model, policy=policy)
    operations = (["polynomial_channel_products"] if device == "cuda" else []) + ["receiver_moments_bmm"]

    def evaluate():
        model.zero_grad(set_to_none=True)
        with trace_fusions() as events:
            out = forward(model, data, torch.float32, train=True)
            (out["E"].square().mean() + out["Fa"].square().mean()).backward()
        event, = (e for e in events if e["workload"].get("operations") == operations)
        assert moment_bmm._TABLES.get() is None
        return (out["E"], out["Fa"], {name: p.grad for name, p in model.named_parameters()}), event

    expected, trial = evaluate()
    policy._trial = trial["workload"]
    actual, selected = evaluate()
    assert selected["selected"] and selected["backend_workspace_bytes"] > 0
    assert selected["edge_kernel"] and selected["workload"]["moment_degree"] > 0
    torch.testing.assert_close(actual, expected, rtol=1.e-4, atol=1.e-4)

    original, seen = moment_bmm.receiver_moments, []
    count = sum(site.endswith(":receiver_moments_bmm") for site in trial["workload"]["sites"])

    def decline(*args, **kwargs):
        seen.append(True)
        if len(seen) < count:
            return original(*args, **kwargs)

    monkeypatch.setattr(moment_bmm, "receiver_moments", decline)
    retried, rejected = evaluate()
    assert len(seen) == count and not rejected["selected"]
    torch.testing.assert_close(retried, expected, rtol=1.e-4, atol=1.e-4)


def test_receiver_transfer_requires_equal_live_padding():
    from .test_recipe_node_replay import FORMAT, _step, measured

    model = _quadrupoles().double()

    def run(sizes, profile=None):
        data = make_batch(random_molecules(19, sizes), torch.double)
        data["Ra"] = (data["Ra"].detach() * .25).requires_grad_()
        result, events = _step(model, data, torch.double, FusionPolicy(profile, algebra=True, max_variants=12))
        trial, = (e for e in events if e["workload"].get("operations") == ["receiver_moments_bmm"])
        return result, trial

    ends = [measured(run(sizes)[1]) for sizes in ([5, 3, 3], [5, 5, 1])]
    profile = dict(format=FORMAT, algebra=True, interpolate_edges=True, records=ends)
    expected, _ = run([5, 4, 2])
    actual, event = run([5, 4, 2], profile)
    assert event["selected"] and event["source_edges"] == [32, 40]
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    # Same 11 atoms and 34 edges, but one row is wider.
    _, wider = run([6, 2, 2, 1], profile)
    assert event["workload"]["shape"] == wider["workload"]["shape"]
    assert wider["workload"]["moment_degree"] == 5 and not wider["selected"]


def test_publisher_input_keeps_periodic_images():
    from scripts.benchmarks.architectures.nequip_reference import prepare

    data = dict(Ra=torch.zeros(2, 3), Za=torch.tensor([1, 6]), N=[2], batch_seg=torch.tensor([0, 0]),
                idx_i=torch.tensor([0, 1]), idx_j=torch.tensor([1, 0]), cell=torch.eye(3) * 8,
                offsets=torch.tensor([[8., 0., 0.], [-8., 0., 0.]]))
    for field in ("offsets", "cell"):
        with pytest.raises(ValueError, match="cell and offsets"):
            prepare(None, {k: v for k, v in data.items() if k != field}, False)

    def publisher(inputs):
        torch.testing.assert_close(inputs["edge_cell_shift"] @ inputs["cell"][0], data["offsets"])
        return {"total_energy": inputs["pos"].sum()}

    prepare(publisher, data, False)(data["Ra"].requires_grad_())
