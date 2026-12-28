"""Equal radial values may share a forward projection, never an input derivative."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from enerzyme.models.mp.nn import radial_projection as radial


def _case(dtype=torch.float64):
    rng = torch.Generator().manual_seed(541)

    def random(*shape):
        return torch.randn(*shape, dtype=dtype, generator=rng)

    graph = torch.tensor([3, 1, 0, 2, 3, 0, 2, 1]), torch.tensor([2, 0, 1, 3, 1, 2, 0, 3]), 4
    # Eight independent, noncontiguous rows, with four equal reverse pairs.
    x = random(4, 10)[[0, 1, 1, 0, 2, 3, 3, 2]][:, ::2].requires_grad_()
    weights = tuple(random(5, n).T.requires_grad_() for n in (3, 8, 2))
    biases = tuple(random(2 * len(w))[::2].requires_grad_() for w in weights)
    return x, weights, biases, graph


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("biased", [False, True])
def test_reciprocal_projection_independent_vjp_and_mixed_derivatives(dtype, biased):
    x, weights, biases, graph = _case(dtype)
    biases = biases if biased else None
    args = (x, *weights, *(biases or ()))
    used = (0, 2)
    probes = tuple(
        torch.arange(len(x) * len(weights[i]), dtype=dtype).reshape(len(x), -1).requires_grad_()
        for i in used
    )

    def derivatives(outputs):
        first = torch.autograd.grad(
            [outputs[i] for i in used], args, probes, create_graph=True, allow_unused=True
        )
        assert not torch.equal(first[0][0], first[0][3])
        assert first[2] is None and (not biased or first[5] is None)
        loss = sum(g.square().mean() for g in first if g is not None)
        mixed = torch.autograd.grad(loss, (*args, *probes), allow_unused=True)
        return outputs, first, mixed

    expected = tuple(F.linear(x, w, biases[i] if biased else None) for i, w in enumerate(weights))
    with patch.object(radial.F, "linear", wraps=F.linear) as op:
        outputs = radial.project_radial_group(x, weights, biases=biases, reciprocal=graph)
        assert op.call_count == 1 and op.call_args.args[0].shape == (len(x) // 2, x.shape[1])
    torch.testing.assert_close(derivatives(outputs), derivatives(expected))


def test_reciprocal_frozen_and_inference():
    x, weights, biases, graph = _case()
    weights[1].requires_grad_(False)
    biases[1].requires_grad_(False)
    outputs = radial.project_radial_group(x.detach(), weights, biases=biases, reciprocal=graph)
    assert [v.requires_grad for v in outputs] == [True, False, True]
    with torch.inference_mode(), patch.object(radial.F, "linear", wraps=F.linear) as op:
        values = radial.project_radial_group(x, weights, biases=biases, reciprocal=graph)
        assert op.call_count == 1 and len(op.call_args.args[0]) == len(x) // 2
        assert all(not y.requires_grad for y in values)
        torch.testing.assert_close(values, outputs)


@pytest.mark.parametrize("paired", [False, True])
def test_projection_all_undefined_cotangents(paired):
    # gradcheck also sends a backward with no upstream gradients on any branch.
    x, weights, biases, graph = _case()

    def project(*params):
        return radial.project_radial_group(
            x.detach(), params[:3], biases=params[3:], reciprocal=graph if paired else None
        )

    assert torch.autograd.gradcheck(project, (*weights, *biases), fast_mode=True)


def test_reciprocal_requires_unique_reverse_coverage():
    x, weights, _, (i, j, n) = _case()
    invalid = (
        (), (i, None, n), (i.int(), j, n), (i[:, None], j, n), (i[:-1], j, n),
        (i, j, True), (i, j, n - 1), (i, j, 2**31), (i, -j, n), (i, i, n),
        (i, j.roll(1), n), (i[:4].repeat(2), j[:4].repeat(2), n),
        (i.to("meta"), j, n),
    )
    # Constant values alone cannot establish a valid reciprocal graph.
    for graph in invalid:
        assert radial.project_radial_group(torch.ones_like(x), weights, reciprocal=graph) is None
    for end in (0, 5, 6):
        assert radial.project_radial_group(x[:end], weights, reciprocal=(i[:end], j[:end], n)) is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reciprocal_rechecks_finite_bitwise_equality(dtype):
    x, weights, _, graph = _case(dtype)
    values = x.detach()
    bits = torch.int32 if dtype == torch.float32 else torch.int64
    values.view(bits)[[0, 3], 1] = 1
    assert radial.project_radial_group(values, weights, reciprocal=graph) is not None
    values[3, 1] = 0
    assert radial.project_radial_group(values, weights, reciprocal=graph) is None
    values[0, 1] = -0.0
    assert radial.project_radial_group(values, weights, reciprocal=graph) is None
    for bad in (torch.inf, -torch.inf, torch.nan, torch.finfo(dtype).max / 10):
        values[[0, 3], 1] = bad
        assert radial.project_radial_group(values, weights, reciprocal=graph) is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reciprocal_declines_unsafe_affine_operands(dtype):
    x, weights, biases, graph = _case(dtype)
    for param, bad in ((weights[-1], torch.finfo(dtype).max), (biases[0], torch.nan)):
        with torch.no_grad():
            saved = param.clone()
            param.fill_(bad)
            assert radial.project_radial_group(x, weights, biases=biases, reciprocal=graph) is None
            param.copy_(saved)


def test_reciprocal_budget_and_precision_guards():
    x, weights, biases, graph = _case(torch.float32)
    width = sum(map(len, weights))
    total = radial.reciprocal_projection_bytes(x, width, bias=True)
    original = width * len(x) * x.element_size()
    assert total > original
    opts = dict(biases=biases, reciprocal=graph)
    assert radial.project_radial_group(x, weights, max_output_bytes=total, **opts) is not None
    assert radial.project_radial_group(x, weights, biases=biases, max_output_bytes=original) is not None
    with patch.object(radial, "_reciprocal_rows", side_effect=AssertionError("unsafe pairing")):
        assert radial.project_radial_group(x, weights, max_output_bytes=total - 1, **opts) is None
        assert radial.project_radial_group(x.half(), [w.half() for w in weights], reciprocal=graph) is None
        with torch.autocast("cpu"):
            assert radial.project_radial_group(x, weights, **opts) is None
        with torch.autograd.forward_ad.dual_level():
            assert radial.project_radial_group(x, weights, **opts) is None


@pytest.mark.parametrize("training", [False, True])
def test_native_selects_one_measured_projection_and_declines_changed_pairs(training):
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
    from enerzyme.models.pipeline import build_model

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(424)
        model = build_model("schnet", verbose=0).double().train(training)
    if not training:
        model.requires_grad_(False)
    atoms = torch.tensor([1, 6, 7, 8, 6, 1])
    positions = torch.tensor([[i % 3, i // 3, 0] for i in range(len(atoms))], dtype=torch.float64)
    edges = torch.where(~torch.eye(len(atoms), dtype=torch.bool))

    def step():
        model.zero_grad(set_to_none=True)
        with trace_fusions() as events:
            out = model(dict(Za=atoms, Ra=positions.clone().requires_grad_(), idx_i=edges[0], idx_j=edges[1]))
            if training:
                (out["E"].square().mean() + out["Fa"].square().mean()).backward()
        values = out["E"].detach(), out["Fa"].detach(), tuple(p.grad for p in model.parameters())
        return values, [event for event in events if event["workload"]["rule"] == "radial_projection"]

    reference, _ = step()
    with patch.object(radial, "_reciprocal_rows", wraps=radial._reciprocal_rows) as pair:
        compile_layers(model)
        torch.testing.assert_close(step()[0], reference)
        compile_layers(model, policy=FusionPolicy(algebra=True))
        _, (full, repeated) = step()
        assert "reciprocal" not in full["workload"] and repeated["workload"]["reciprocal"]
        assert not full["selected"] and not repeated["selected"]
        assert full["workspace_bytes"] < repeated["workspace_bytes"]
        # Deterministic timing evidence isolates selection from machine noise.
        def record(event, cost):
            return dict(target=event["target"], workload=event["workload"], verified=True,
                        first_ms=cost, plain_ms=[10.] * 3, candidate_ms=[cost] * 3)

        profile = dict(format=FORMAT, algebra=True, records=[record(full, 8.), record(repeated, 6.)])
        compile_layers(model, policy=FusionPolicy(profile, algebra=False))
        _, (ordinary,) = step()
        assert ordinary["selected"]
        limit = repeated["workspace_bytes"] - 1
        compile_layers(model, policy=FusionPolicy(profile, workspace_bytes=limit))
        _, (ordinary, skipped) = step()
        assert ordinary["selected"] and not skipped["selected"] and skipped["reason"] == "workspace budget"
        pair.assert_not_called()

        compile_layers(model, policy=FusionPolicy(profile))
        actual, (ordinary, selected) = step()
        assert not ordinary["selected"] and selected["selected"]
        pair.assert_called_once()
        torch.testing.assert_close(actual, reference)

        # Same device, dtype, layout and row count, but one missing reverse.
        edges[1][0] = edges[1][1]
        actual, (ordinary, skipped) = step()
        assert pair.call_count == 2
        assert not ordinary["selected"] and not skipped["selected"] and skipped["reason"] == "backend declined"
        compile_layers(model, enabled=False)
        torch.testing.assert_close(actual, step()[0])


@pytest.mark.parametrize("path", ["static", "full", "reciprocal"])
def test_late_hook_may_edit_a_later_projection(path):
    from enerzyme.models.mp import fusion
    from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
    from enerzyme.models.pipeline import build_model

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        model = build_model("schnet", verbose=0).double().train()
    atoms = torch.tensor([6, 8, 1, 1])
    xyz = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], dtype=torch.float64)
    i, j = torch.where(~torch.eye(len(atoms), dtype=torch.bool))
    bias = model.blocks[-1].message.filter[0].bias
    original = bias.detach().clone()

    def step():
        with torch.no_grad():
            bias.copy_(original)
        model.zero_grad(set_to_none=True)
        with trace_fusions() as events:
            out = model(dict(Za=atoms, Ra=xyz.clone().requires_grad_(), idx_i=i, idx_j=j))
            (out["E"].square().mean() + out["Fa"].square().mean()).backward()
        return (out["E"].detach(), out["Fa"].detach(), tuple(p.grad for p in model.parameters())), events

    policy = None
    if path != "static":
        fusion.compile_layers(model, policy=FusionPolicy(algebra=True))
        with patch.object(fusion, "_projection_barrier", side_effect=AssertionError("unselected plan")):
            _, events = step()
        event, = (e for e in events if e["workload"]["rule"] == "radial_projection"
                  and e["workload"].get("reciprocal", False) == (path == "reciprocal"))
        row = dict(event, verified=True, plain_ms=[2.] * 3, candidate_ms=[1.] * 3, first_ms=1.)
        policy = FusionPolicy(dict(format=FORMAT, algebra=True, records=[row]))
    fusion.compile_layers(model, policy=policy)

    # This callback is outside both the filter and the message subtree.
    def edit_later_bias(*_):
        with torch.no_grad():
            bias.add_(1)

    with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as project:
        with model.blocks[0].aggregate.register_forward_pre_hook(edit_later_bias):
            actual, events = step()
            assert not any(e["selected"] for e in events)
            if policy is not None:
                assert sum(e["reason"] == "backend declined" for e in events) == 1
            project.assert_not_called()
        _, events = step()
        project.assert_called_once()
        assert any(e["selected"] for e in events) == (path != "static")
    fusion.compile_layers(model, enabled=False)
    with model.blocks[0].aggregate.register_forward_pre_hook(edit_later_bias):
        reference, _ = step()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
