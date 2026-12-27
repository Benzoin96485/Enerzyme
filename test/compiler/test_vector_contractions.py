"""Measured vector contractions on standalone, shared and bound blocks."""

import pytest
import torch

from enerzyme._execution import execution
from enerzyme.models.mp.equivariant.body_order import rejection_inner
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.mp.ops import gated_vector, md_rejection
from enerzyme.models.mp.recipe import execution as plans
from enerzyme.models.mp.recipe.vector_contractions import REJECTION, TRANSPORT
from enerzyme.models.mp.ops.scatter import scatter_sum
from ..helpers.recipe_line import binding_pair
from .test_recipe_algebra import batch, model_for, profile, spec_for, step


def model(name):
    if name == "hybrid":
        return model_for(spec_for(name))
    opts = dict(num_heads=4, num_layers=2) if name != "painn" else {}
    return binding_pair(name, build_params=dict(dim_embedding=16, num_rbf=6), **opts)[1]


def trials(net, cap=3):
    policy = FusionPolicy(algebra=True, max_variants=cap)
    compile_layers(net, policy=policy)
    search = net.layer_plan.recipe_search
    return {tuple(c.key["operations"]): c for c in search.candidates} if search else {}


def emulate(monkeypatch):
    """Exercise the complete selector and live tensors on a CPU-only runner."""
    calls = []

    def transport(v, u, a, b, i, j, n, *, budget):
        calls.append((TRANSPORT, v.shape[1], tuple(a.shape[1:])))
        assert a.shape == b.shape
        return scatter_sum(gated_vector.gated_vector_message(v, u, a, b, j), i, n)

    def inner(x, y, u, *, budget):
        calls.append((REJECTION, x.shape[1]))
        return rejection_inner(x, y, u)

    monkeypatch.setattr(plans, "_vector_target", lambda x: True)
    monkeypatch.setattr(gated_vector, "try_gated_vector_sum", transport)
    monkeypatch.setattr(md_rejection, "try_rejection_inner", inner)
    return calls


@pytest.mark.parametrize("name", ["hybrid", "et", "visnet", "quinnet", "painn"])
def test_shared_vector_trials_and_checkpoint_gradients(name, monkeypatch):
    net, fields = model(name), batch()
    controls = trials(net, 1)
    assert all(TRANSPORT not in key and REJECTION not in key for key in controls)
    before = tuple(net.named_parameters())
    calls = emulate(monkeypatch)
    both = name in ("visnet", "quinnet")
    active = (TRANSPORT, REJECTION) if both else (TRANSPORT,)
    choices = trials(net)
    if both:
        assert set(choices) == {active, (TRANSPORT,), (REJECTION,)}
    choice = choices[active]
    assert choice.atomic_products and choice.edge_kernel and not choice.node_local
    assert len(choice.key["sites"]) == len(set(choice.key["sites"]))
    expected, events = step(net, fields)
    assert not calls
    trial, = [e for e in events if e["workload"].get("graph_id") == choice.key["graph_id"]]
    compile_layers(net, policy=FusionPolicy(profile(trial, cap=3)))
    actual, trace = step(net, fields)
    assert [e["workload"] for e in trace if e["selected"]] == [trial["workload"]]
    assert len(calls) == len(choice.key["sites"]) + int(name == "hybrid")
    assert {c[0] for c in calls} == set(active)
    if name == "et":
        assert calls == [(TRANSPORT, 3, (4, 4))] * 2
    if both:
        assert {c[1] for c in calls} == {8}
    assert tuple(net.named_parameters()) == before
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)


def test_transport_private_messages_hooks_and_old_caps(monkeypatch):
    net, data = model("hybrid"), batch()
    controls = trials(net, cap=1)
    _, rows = step(net, data)
    old, = [r for r in rows if r["workload"].get("graph_id")]
    calls = emulate(monkeypatch)
    compile_layers(net, policy=FusionPolicy(profile(old, cap=1)))
    assert [c.key for c in net.layer_plan.recipe_search.candidates] == [c.key for c in controls.values()]
    selected = trials(net, cap=1)[(TRANSPORT,)]
    _, rows = step(net, data)
    trial, = [r for r in rows if r["workload"].get("graph_id") == selected.key["graph_id"]]
    compile_layers(net, policy=FusionPolicy(profile(trial, cap=1)))
    visits = []
    with net.blocks[0].fn.op_dv.register_forward_hook(lambda *_: visits.append(1)):
        _, trace = step(net, data)
        assert not any(e["selected"] for e in trace)
        assert not calls
    spec = spec_for("hybrid")
    block = spec["blocks"]["local"]
    block["ops"].extend([["observed", "sum_sender", "mv"], ["v_final", "add", "observed", "v_next"]])
    block["returns"][1] = "v_final"
    assert (TRANSPORT,) not in trials(model_for(spec))


@pytest.mark.parametrize("name", ["et", "tensornet"])
def test_self_pair_layout_includes_only_missing_on_site_pairs(name):
    from enerzyme.diagnostics.harness import build, with_core_params
    from enerzyme.models.presets import default_params

    settings, layers = default_params(name)
    settings.update(dim_embedding=16, num_rbf=8, cutoff_sr=5., block_backend="recipe")
    if name == "et":
        layers = with_core_params(name, layers, {"num_layers": 2})
    # This radial stack completes its self pairs after the layer plan is chosen.
    layers[1] = {"name": "GaussianRBF", "params": dict(flavor="SchNet", apply_cutoff_fn=False)}
    net = build(name, layers, settings).double()
    assert net.embed.include_self and not net.embed._self_pair_layer
    fields = batch()

    def run(on_site, image=False):
        i = torch.arange(5)
        j = i if on_site else i.roll(1)
        offsets = torch.zeros(5, 3, dtype=torch.double)
        if image:
            offsets[0, 0] = 1.
        _, trace = step(net, dict(fields, idx_i=i, idx_j=j, offsets=offsets))
        return [r for r in trace if r["workload"].get("graph_id")]

    trials(net, cap=16)
    first = run(False)[0]
    assert first["workload"]["appended_self_pairs"] == 5
    assert all(n == 10 for n, _ in first["workload"]["layout"])
    measured = dict(profile(first, cap=16), search_strategy=net.layer_plan.policy.search_strategy)
    compile_layers(net, policy=FusionPolicy(measured))
    for on_site, image, added in ((False, False, 5), (True, False, 0), (True, True, 1)):
        rows = run(on_site, image)
        by_id = {r["workload"]["graph_id"]: r for r in rows}
        assert first["workload"]["graph_id"] in by_id
        row = by_id[first["workload"]["graph_id"]]
        assert row["workload"]["appended_self_pairs"] == added
        assert all(n == 5 + added for n, _ in row["workload"]["layout"])
        assert row["selected"] == (added == 5)


def test_deterministic_row_projection_and_joint_late_refusal(monkeypatch):
    net, fields = model("visnet"), batch()
    calls = emulate(monkeypatch)
    with execution(deterministic=True):
        strict = trials(net)
        assert (REJECTION,) in strict and all(TRANSPORT not in key for key in strict)
    selected = trials(net)[(TRANSPORT, REJECTION)]
    expected, rows = step(net, fields)
    trial, = [r for r in rows if r["workload"].get("graph_id") == selected.key["graph_id"]]
    compile_layers(net, policy=FusionPolicy(profile(trial, cap=3)))
    monkeypatch.setattr(md_rejection, "try_rejection_inner", lambda *a, **kw: None)
    actual, events = step(net, fields)
    assert calls and not any(e["selected"] for e in events)
    assert any(e["reason"] == "backend declined" for e in events)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA vector contractions")
@pytest.mark.parametrize("name", ["hybrid", "et", "visnet", "quinnet", "painn"])
def test_vector_cuda_training_and_policy_guards(name):
    pytest.importorskip("triton")
    torch.manual_seed(92)
    net = model(name).cuda().train()
    fields = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch().items()}
    active = (TRANSPORT, REJECTION) if name in ("visnet", "quinnet") else (TRANSPORT,)
    for enabled in (False, True):
        with md_inference_kernels(enabled):
            assert active not in trials(net)
    selected = trials(net)[active]
    expected, rows = step(net, fields)
    trial, = [r for r in rows if r["workload"].get("graph_id") == selected.key["graph_id"]]
    compile_layers(net, policy=FusionPolicy(profile(trial, cap=3)))
    actual, events = step(net, fields)
    hit, = [r for r in events if r["selected"]]
    assert hit["workload"] == trial["workload"] and hit["backend_workspace_bytes"] > 0
    torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-9)
    with md_inference_kernels(False), trace_fusions() as rows:
        net(dict(fields, Ra=fields["Ra"].clone().requires_grad_()))
        assert not any(e["selected"] for e in rows)
