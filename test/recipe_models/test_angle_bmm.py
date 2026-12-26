"""Receiver triplets can be packed only before per-tuple edits."""

from copy import deepcopy

import pytest
import torch

from enerzyme.models.gemnet import layers
from enerzyme.models.mp.equivariant.product_sum import RetryProducts
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.graph import GraphContext, receiver_csr
from enerzyme.models.mp.recipe import angle_bmm
from . import test_recipe_gemnet as base, test_recipe_gemnet_oc as oc, test_recipe_gemnet_q as quad


def _step(net, data):
    with trace_fusions() as events:
        outputs = base._evaluate(net, data)
    return (outputs, {k: p.grad for k, p in net.named_parameters()}), events


@pytest.mark.parametrize("kind", ["receiver", "two_cutoffs", "images", "capped", "bound"])
def test_angles_replay_preserves_forces_and_mixed_derivatives(kind, monkeypatch):
    if kind == "bound":
        from enerzyme.models.pipeline import build_model

        net = build_model("gemnet", build_params={"block_backend": "recipe"}, verbose=0).double()
    else:
        build = {"receiver": base._models, "two_cutoffs": quad._variants}.get(kind)
        _, variants = build() if build else oc._models(capped=kind == "capped")
        net = variants[-1][0]
    data = oc._batch("images" if kind in ("images", "capped") else "mixed")
    compile_layers(net, policy=FusionPolicy(algebra=True))
    ref, events = _step(net, data)
    event, = [e for e in events if e["workload"].get("operations") == ["angular_bmm"]]
    assert len(event["workload"]["sites"]) == (4 if kind == "bound" else 2)
    assert not event["selected"]
    profile = dict(format=FORMAT, algebra=True, records=[
        dict(event, verified=True, plain_ms=[2] * 3, candidate_ms=[1] * 3, first_ms=1)
    ])
    calls, pack = [], layers.pack_triplet_angles

    def count(*args, **kwargs):
        calls.append(1)
        return pack(*args, **kwargs)

    monkeypatch.setattr(layers, "pack_triplet_angles", count)
    compile_layers(net, policy=FusionPolicy(profile))
    net = deepcopy(net)
    result, rows = _step(net, data)
    assert [r["workload"] for r in rows if r["selected"]] == [event["workload"]]
    assert len(calls) == 1  # All sites reused a single differentiable matrix.
    torch.testing.assert_close(result, ref, atol=1.e-9, rtol=1.e-9)

    if kind == "receiver":
        # A refusal in the last block must discard the first block too.
        safe = angle_bmm._safe
        checks = []

        def last(*args):
            checks.append(1)
            return len(checks) != 3 and safe(*args)

        monkeypatch.setattr(angle_bmm, "_safe", last)
        guarded, rows = _step(net, data)
        assert len(checks) == 3 and not any(r["selected"] for r in rows)
        torch.testing.assert_close(guarded, ref, atol=0, rtol=0)
    compile_layers(net, policy=FusionPolicy(profile, workspace_bytes=event["workspace_bytes"] - 1))
    _, rows = _step(net, data)
    assert not any(r["selected"] for r in rows)
    for case in ("dimer", "isolated"):
        _, rows = _step(net, oc._batch(case))
        assert not any(r["workload"].get("operations") == ["angular_bmm"] for r in rows)


def test_md_route_cannot_claim_a_recipe_trial(monkeypatch):
    from enerzyme.models.gemnet import stages
    from enerzyme.models.pipeline import build_model

    net = build_model("gemnet", build_params={"block_backend": "recipe"}, verbose=0).double().eval()
    compile_layers(net, policy=FusionPolicy(algebra=True))
    monkeypatch.setattr(stages, "md_cuda_enabled", lambda _: True)
    with trace_fusions() as events:
        base.forward(net, oc._batch("mixed"), torch.float64, train=False)
    assert not any(e["workload"].get("operations") == ["angular_bmm"] for e in events)


def test_tied_angle_workspace_counts_step_buffers_in_program_order():
    from enerzyme.models.mp.recipe import load_recipe
    from enerzyme.models.pipeline import build_model

    spec = load_recipe(base.RECIPE.parents[2] / "example/compiler/angle_sum.yaml")
    # Declaration order, unique program order and actual steps all differ.
    update = spec["blocks"]["angular_update"]
    spec["blocks"] = {"once": deepcopy(update), "tied": update}
    spec["schedule"] = ["tied", "once", "tied", "tied"]
    params = dict(max_Za=94, cutoff_sr=5., dim_embedding=spec["channels"], num_rbf=spec["num_rbf"], recipe=spec)
    net = build_model("recipe", build_params=params, verbose=0).double()
    compile_layers(net, policy=FusionPolicy(algebra=True))
    plan, = (c for c in net.layer_plan.recipe_search.candidates if c.key["operations"] == ["angular_bmm"])
    tied, once = (code.angle_table for code in plan.blocks)
    assert net.schedule == [0, 1, 0, 0] and (tied.calls, once.calls) == (3, 1)
    data = oc._batch("triangle")
    expected, rows = _step(net, data)
    row, = (r for r in rows if r["workload"].get("operations") == ["angular_bmm"])
    edges, paths = row["workload"]["layout"][0]
    one = once.workspace(len(data["Ra"]), edges, paths, 8)
    # Two extra invocations require new message banks but share the table.
    assert 2 * one < row["workspace_bytes"] < 4 * one
    profile = dict(format=FORMAT, algebra=True, records=[
        dict(row, verified=True, plain_ms=[2.] * 3, candidate_ms=[1.] * 3, first_ms=1.)
    ])
    for budget, selected in ((2 * one, False), (row["workspace_bytes"], True)):
        compile_layers(net, policy=FusionPolicy(profile, workspace_bytes=budget))
        actual, rows = _step(net, data)
        event, = (r for r in rows if r["workload"] == row["workload"])
        assert event["selected"] is selected
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)


def test_independent_angle_program_and_intervening_gate():
    from enerzyme.models.mp.recipe import load_recipe
    from enerzyme.models.pipeline import build_model

    spec = load_recipe(base.RECIPE.parents[2] / "example/compiler/angle_sum.yaml")
    params = dict(max_Za=94, cutoff_sr=5., dim_embedding=spec["channels"], num_rbf=spec["num_rbf"])

    def plan():
        net = build_model("recipe", build_params=dict(params, recipe=spec), verbose=0).double()
        compile_layers(net, policy=FusionPolicy(algebra=True))
        return net

    model = plan()
    data = oc._batch("mixed")
    with trace_fusions() as events:
        before = base.forward(model, data, torch.float64)
    trial, = [e for e in events if e["workload"].get("operations") == ["angular_bmm"]]
    model.layer_plan.policy._trial = trial["workload"]
    with trace_fusions() as events:
        after = base.forward(model, data, torch.float64)
    assert events[0]["selected"]
    torch.testing.assert_close(after, before, atol=1.e-9, rtol=1.e-9)

    class Centered(layers.BilinearAggregate):
        def forward(self, messages, *args, **kwargs):
            return super().forward(messages - messages.mean(0), *args, **kwargs)

    fn = model.blocks[0].fn
    old = fn.op_filtered
    fn.op_filtered = Centered(*old.weight.shape).double()
    fn.op_filtered.load_state_dict(old.state_dict())
    with trace_fusions() as events:
        guarded = base.forward(model, data, torch.float64)
    assert not any(e["selected"] for e in events)
    model.layer_plan.policy._trial = None
    torch.testing.assert_close(guarded, base.forward(model, data, torch.float64), atol=0, rtol=0)

    ops = spec["blocks"]["angular_update"]["ops"]
    pos = next(i for i, op in enumerate(ops) if op[1] == "angular_bilinear")
    ops[pos][2] = "changed"
    ops.insert(pos, ["changed", "silu", "per_angle"])
    search = plan().layer_plan.recipe_search
    assert search is None or all("angular_bmm" not in c.key["operations"] for c in search.candidates)


def test_invalid_angle_tables_and_range():
    receiver = torch.tensor([0, 0, 1, 1])
    ctx = GraphContext(receiver, torch.tensor([1, 2, 0, 2]), 3)
    table = angle_bmm.AngleTable(0, 1, 2, 3, 2, 3)
    y = torch.randn(2, 2)
    a, b = torch.tensor([0, 2]), torch.tensor([1, 3])
    for left, right in [(a[:0], b[:0]), (a, b.flip(0)), (a[:1].repeat(2), b[:1].repeat(2))]:
        with pytest.raises(RetryProducts):
            table.prepare(ctx, (y[:len(left)], left, right, receiver))
    with pytest.raises((IndexError, RuntimeError)):
        table.prepare(ctx, (y, torch.tensor([-3, 3]), a, receiver))
    for value in (float("inf"), float("nan"), torch.finfo(y.dtype).max):
        with pytest.raises(RetryProducts):
            table.prepare(ctx, (y.fill_(value), a, b, receiver))
        assert not angle_bmm._safe(y, 3)
    # Padding a star to its maximum degree can exceed the entire indexed representation.
    receiver = torch.cat((torch.zeros(7, dtype=torch.long), torch.arange(1, 8)))
    left, right = torch.where(~torch.eye(7, dtype=torch.bool))
    assert layers.pack_triplet_angles(torch.rand(42, 2), left, right, receiver,
                                      receiver_csr(receiver, 8), validate=True) is None
