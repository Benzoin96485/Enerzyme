"""Data-driven FP64 intervals, validated against complete force-training steps."""

import json

import pytest
import torch
from torch import nn

from enerzyme.models.layers.gradient import ForceLayer
from enerzyme.models.layers.reduce import EnergyReduceLayer
from enerzyme.models.mp.block import BlockState
from enerzyme.models.mp.core import ComposableCore
from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.fusion_cost import program_signature
from enerzyme.models.mp.graph import GraphRequires
from enerzyme.models.mp.precision import compile_precision
from enerzyme.models.mp.precision_core import bind_precision_spans, core_regions

BIG = 2**25


class _Embed(nn.Module):
    input_fields = ("Ra",)
    precision_fields = ()

    def forward(self, inputs, ctx):
        return BlockState(scalar=inputs["Ra"][:, 0])


class _Shift(nn.Module):
    precision_fields = ()

    def __init__(self, value):
        super().__init__()
        self.register_buffer("shift", torch.tensor(value, dtype=torch.float32))
        self.factor = nn.Parameter(torch.ones((), dtype=torch.float32))

    def forward(self, state, ctx):
        return state._replace(scalar=state.scalar * self.factor + self.shift)


class _Head(nn.Module):
    output_fields = ("Ea",)
    needs_taps = True

    def forward(self, state, ctx, taps, inputs):
        assert all(x.scalar.dtype == inputs["Ra"].dtype for x in taps)
        return dict(Ea=state.scalar.square())


def _model():
    model = ComposableCore(
        _Embed(),
        [_Shift(BIG), _Shift(-BIG)],
        _Head(),
        GraphRequires(edge_set="internal"),
        node_field="Ra",
    )
    model.post_sequence = nn.Sequential(EnergyReduceLayer(), ForceLayer())
    return model


def _batch(x=1):
    return dict(
        Ra=torch.tensor([[x, 0, 0]], dtype=torch.float32), Za=torch.tensor([1]), N=[1]
    )


def test_contiguous_steps_from_loss_adjoint():
    model = _model()
    fixed, report = compile_precision(model, _batch(), holdouts=[_batch(3)])
    json.dumps(report, allow_nan=False)
    assert report["verified"] and report["holdouts"][0]["verified"]
    assert fixed.precision_spans == (("steps.0", "steps.1"),)
    assert not hasattr(model, "precision_spans")
    assert program_signature(model) != program_signature(fixed)
    assert fixed.state_dict().keys() == model.state_dict().keys()
    assert all(p.grad is None and p.dtype == torch.float32 for p in fixed.parameters())
    trace = report["core_search"]["boundaries"]
    # The coordinate derivative has already been taken. This is the derivative
    # of E² + mean(F²) through the last state, including the mixed term.
    assert trace["steps.1"]["backward"]["field"] == "steps.1.scalar"
    assert trace["steps.1"]["backward"]["error"] == pytest.approx(
        (4 + 8 / 3) / (1 + 4 + 8 / 3)
    )
    assert not list(core_regions(fixed))
    for row in report["candidates"][:-1]:
        assert not row["verified"]
    rebuilt = _model()
    bind_precision_spans(rebuilt, report["selected"][0]["params"]["precision_spans"])
    assert program_signature(fixed) == program_signature(rebuilt)
    for net in (fixed, rebuilt):
        sample = _batch()
        sample["Ra"].requires_grad_()
        out = net(sample)
        assert out["E"].item() == 1 and out["Fa"][0, 0].item() == -2
        out["Fa"].square().sum().backward()
        assert net.blocks[0].factor.grad.item() == 16


def test_budget_optout_and_barriers():
    model = _model()
    unchanged, report = compile_precision(model, _batch(), max_variants=1)
    assert report["truncated"] and report["reason"] == "budget exhausted"
    assert program_signature(model) == program_signature(unchanged)
    assert "boundaries" not in report["core_search"]
    _, report = compile_precision(model, _batch(), search_core=False)
    assert report["status"] == "unresolved" and "core_search" not in report
    with pytest.raises(ValueError, match="boolean"):
        compile_precision(model, _batch(), search_core="false")
    for span in (
        [],
        "embed",
        ["steps.1", "steps.0"],
        ["embed", "steps.1"],
        ["steps.0.unknown"],
    ):
        with pytest.raises(ValueError, match="precision_spans"):
            bind_precision_spans(model, [span])
    with model.blocks[1].register_forward_hook(lambda *args: None):
        assert not any("steps.1" in r.operations for r in core_regions(model))
        with pytest.raises(ValueError, match="precision_spans"):
            bind_precision_spans(model, [["steps.0", "steps.1"]])


def test_tied_occurrences_are_distinct_and_no_hooks_remain():
    model = _model()
    model.schedule = [0, 1, 0, 1]
    fixed, report = compile_precision(model, _batch(), max_variants=24)
    assert report["verified"]
    assert fixed.precision_spans == (tuple(f"steps.{i}" for i in range(4)),)
    assert set(report["core_search"]["boundaries"]) == {
        "embed",
        *fixed.precision_spans[0],
    }
    assert not any(m._forward_hooks or m._backward_hooks for m in fixed.modules())
    assert len(list(fixed.parameters())) == 2
    assert all(isinstance(p, nn.Parameter) for p in fixed.parameters())


@pytest.mark.parametrize("backend", ["native", "recipe"])
@pytest.mark.parametrize("ops", [["embed", "steps.0"], ["steps.0.message.pre"]])
def test_schnet_span_rebuild_and_fullgraph(backend, ops):
    from enerzyme.models.layers.compiled_grad import (
        _post_pair_indices,
        _prepare_radius_graph,
        forward_with_coordinate_gradients,
    )
    from enerzyme.models.presets import default_params
    from enerzyme.diagnostics.harness import build, make_batch, random_molecules

    params, layers = default_params("schnet")
    params.update(dim_embedding=16, num_rbf=7, block_backend=backend)
    core = next(layer for layer in layers if layer["name"] == "Core")["params"]
    core.update(hidden_channels=16, num_interactions=2)
    next(layer for layer in layers if layer["name"] == "ChargeConservation")[
        "params"
    ] = dict(accumulation_precision="float64", include_readout=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(141)
        original = build("schnet", layers, params).float().train()
        core["precision_spans"] = [ops]
        net = build("schnet", layers, params).float().train()
    net.load_state_dict(original.state_dict(), strict=True)
    assert ops in [
        r["operations"] for r in explain_layers(original)["core_precision_regions"]
    ]
    assert program_signature(net) != program_signature(original)
    assert tuple(dict(net.named_parameters())) == tuple(
        dict(original.named_parameters())
    )
    assert net.precision_spans == (tuple(ops),)
    if ops[0] == "embed":
        compile_layers(net)
        assert not net.layer_plan.projections
        assert not net.layer_plan.window_consumers

    batch = make_batch(random_molecules(18, [6, 5]), torch.float32)

    def step(compiled):
        net.zero_grad(set_to_none=True)
        inputs = {
            k: v.detach().clone() if torch.is_tensor(v) else v for k, v in batch.items()
        }
        inputs["Ra"].requires_grad_()
        if compiled:
            edges, topology = _prepare_radius_graph(net, inputs)
            pairs = _post_pair_indices(net, inputs)
            fn = torch.compile(
                forward_with_coordinate_gradients, backend="eager", fullgraph=True
            )
            out = fn(net, inputs, edges, topology, pairs)
        else:
            out = net(inputs)
        (out["E"].square().mean() + out["Fa"].square().mean()).backward()
        grads = {k: p.grad for k, p in net.named_parameters() if p.grad is not None}
        assert "blocks.0.message.pre.weight" in grads
        assert all(
            g.dtype == torch.float32 and g.isfinite().all() for g in grads.values()
        )
        return {k: out[k] for k in ("E", "Fa", "Qa")}, grads

    torch.testing.assert_close(step(False), step(True), atol=5e-6, rtol=5e-5)
    net.double()
    out = net(make_batch(random_molecules(18, [6, 5]), torch.float64))
    assert out["Fa"].dtype == torch.float64


def test_forward_only_guidance_and_holdout_veto():
    model = _model().eval()
    fixed, report = compile_precision(model, _batch())
    assert report["verified"] and not fixed.training
    assert report["core_search"]["residual_parameter"] is None
    assert all(
        "backward" not in row for row in report["core_search"]["boundaries"].values()
    )

    class _LossyHead(_Head):
        def forward(self, state, ctx, taps, inputs):
            value = state.scalar
            if inputs["Ra"][0, 1].item():
                value = (value + BIG) - BIG
            return dict(Ea=value.square())

    model.head = _LossyHead()
    other = _batch()
    other["Ra"][0, 1] = 1
    rejected, report = compile_precision(model, _batch(), holdouts=[other])
    assert report["reason"] == "holdout failed" and not report["verified"]
    assert report["selected"] is None and not hasattr(rejected, "precision_spans")


def test_trace_that_changes_execution_cannot_certify_a_region():
    class _DifferentWithHooks(_Shift):
        def forward(self, state, ctx):
            if self._forward_hooks:
                return state
            return super().forward(state, ctx)

    model = _model()
    model.blocks[0] = _DifferentWithHooks(BIG)
    unchanged, report = compile_precision(model, _batch())
    assert (
        not report["verified"]
        and report["core_search"]["reason"] == "inconsistent boundary trace"
    )
    assert not hasattr(unchanged, "precision_spans")


def test_calibration_batches_can_change_selection_and_holdouts_cannot():
    model = _model()
    original, veto = compile_precision(model, _batch(0), holdouts=[_batch(1)])
    assert veto["reason"] == "holdout failed" and not hasattr(
        original, "precision_spans"
    )
    fixed, report = compile_precision(
        model, _batch(0), calibration_batches=[_batch(1)], holdouts=[_batch(3)]
    )
    assert fixed.precision_spans == (("steps.0", "steps.1"),)
    assert report["calibration_focus"] == 1 and report["holdouts"][0]["verified"]
    assert not report["candidates"][0]["verified"]
    assert [s["verified"] for s in report["candidates"][0]["calibration"]] == [
        True,
        False,
    ]
    winner = report["candidates"][-1]
    assert len(winner["calibration"]) == 2 and all(
        s["verified"] for s in winner["calibration"]
    )
    json.dumps(report, allow_nan=False)
    _, bad = compile_precision(
        model, _batch(), calibration_batches=[_batch(float("nan"))]
    )
    assert not bad["verified"] and bad["reason"] == "invalid FP64 reference"
    assert not bad["additional_references"][0]["verified"] and not bad["candidates"]


def test_shared_precision_option_in_named_preset_overrides():
    from enerzyme.models.presets import default_params
    from enerzyme.diagnostics.harness import build, with_core_params

    params, layers = default_params("schnet")
    override = dict(precision_spans=[["steps.0.message.pre"]])
    selected = with_core_params("schnet", layers, override)
    assert build("schnet", selected, params).precision_spans == (
        ("steps.0.message.pre",),
    )
    assert not hasattr(build("schnet", layers, params), "precision_spans")
    with pytest.raises(ValueError, match="invalid core_params"):
        with_core_params("schnet", layers, dict(precision_span=[["steps.0"]]))
