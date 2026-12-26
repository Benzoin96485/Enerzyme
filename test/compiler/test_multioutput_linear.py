"""A shared-irrep projection keeps each output slot and its own weight gradients."""

from contextlib import nullcontext
from copy import deepcopy
import operator
from unittest.mock import patch

from e3nn import o3
import pytest
import torch
from torch.utils.checkpoint import set_checkpoint_early_stop

from enerzyme.models._e3nn_codegen import traceable_e3nn_kernels
from enerzyme.models.mp.equivariant.e3nn import _multioutput as multi
from enerzyme.models.mp.equivariant.e3nn.dispatch import (
    _GeneratedKernel, _split_linear_partitions, install_generated_kernels,
)
from enerzyme.models.mp.nn.md_kernels import (
    grouped_irrep_linears, md_inference_kernels, md_kernel_settings, stage_md_tables,
)
from enerzyme.models.mp.nn.recompute import tile_checkpoint


def _linear(left="2x0e + 3x1o + 1x2e", right="3x0e + 2x1o + 3x2e + 2x1o", **kwargs):
    with traceable_e3nn_kernels():
        layer = o3.Linear(left, right, **kwargs)
    return layer, _split_linear_partitions(layer, "_compiled_main", layer._compiled_main)


def _candidate(*args):
    layer, graph = _linear(*args)
    plan = multi.multioutput_plan(layer, graph)
    assert plan is not None
    kernel = _GeneratedKernel(graph)
    assert multi.multioutput_plan(layer, kernel._fx) == plan
    return layer, kernel, plan


def _installed():
    layer, _ = _linear()
    return install_generated_kernels(layer)


def test_explicit_dispatch_respects_kernel_settings_hooks_and_live_weights():
    layer = _installed().eval().requires_grad_(False)
    x = torch.randn(4, layer.irreps_in.dim)
    with patch.object(multi, "_pack", side_effect=AssertionError):
        expected = layer(x)
    settings = md_kernel_settings()
    with grouped_irrep_linears() as counts, stage_md_tables() as tables:
        assert md_kernel_settings() == {**settings, "grouped_irrep_linears": True}
        with md_inference_kernels(enabled=False):
            torch.testing.assert_close(layer(x), expected)
        with layer._compiled_main.register_forward_hook(lambda m, args, y: y + 1):
            torch.testing.assert_close(layer(x), expected + 1)
        assert not tables and counts["executed"] == 0
        torch.testing.assert_close(layer(x), expected)
        changed = torch.func.functional_call(layer, {"weight": -layer.weight}, (x,))
        torch.testing.assert_close(changed, -expected)
        torch.testing.assert_close(layer(x), expected)
        assert len(tables) == 1 and counts["executed"] == 3
    assert md_kernel_settings() == settings


def test_transforms_trace_the_original_generated_graph():
    layer = _installed()
    x = torch.randn(4, layer.irreps_in.dim)
    expected = layer(x)
    with grouped_irrep_linears() as counts:
        y, tangent = torch.func.jvp(layer, (x,), (x,))
        torch.testing.assert_close((y, tangent), (expected, expected))
        torch.compiler.reset()
        try:
            compiled = torch.compile(layer, backend="eager", fullgraph=True)
            torch.testing.assert_close(compiled(x), expected)
        finally:
            torch.compiler.reset()
        assert counts == dict(attempts=0, executed=0)


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_checkpoint_restores_forward_choice_for_both_pullbacks(training, enabled):
    layer = _installed().double().train(training)
    x = torch.randn(4, layer.irreps_in.dim, dtype=torch.double, requires_grad=True)

    def evaluate(y):
        dx, = torch.autograd.grad(y.sin().sum(), x, create_graph=True)
        dw, = torch.autograd.grad(dx.square().sum(), layer.weight)
        return y, dx, dw

    expected = evaluate(layer(x))
    # Only the reference TorchScript eval path wraps the non-reentrant
    # checkpoint's early-stop exception. Exercise normal defaults elsewhere.
    stop = set_checkpoint_early_stop(False) if not (enabled or training) else nullcontext()
    with (grouped_irrep_linears() if enabled else nullcontext()) as forward, stop:
        y, = tile_checkpoint(lambda t: (layer(t),), layer)(x)
    with (nullcontext() if enabled else grouped_irrep_linears()) as backward:
        actual = evaluate(y)
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
    if enabled:
        assert forward["attempts"] >= 3 and forward["executed"] >= 1
    else:
        assert backward["attempts"] == 0


def test_rebuilt_script_discards_stale_grouping_after_graph_edits():
    layer = _installed()
    x = torch.randn(4, layer.irreps_in.dim)
    with grouped_irrep_linears() as counts:
        torch.testing.assert_close(deepcopy(layer)(x), layer(x))
        assert counts["executed"] == 2
    graph = layer._compiled_main._fx
    next(n for n in graph.graph.nodes if n.target is operator.mul).update_arg(1, 0.375)
    graph.recompile()
    rebuilt = deepcopy(layer)
    with grouped_irrep_linears() as counts:
        torch.testing.assert_close(rebuilt(x), graph(x, layer.weight, layer.bias))
        assert counts["attempts"] == 0


@pytest.mark.parametrize("width", [2, 6])
def test_prescaling_keeps_a_finite_projection_near_fp32_limit(width):
    # e3nn scales the smaller operand. Moving that factor after the
    # contraction would produce infinity for both of these shapes.
    layer, kernel, plan = _candidate("2x0e+3x1o", f"{width}x0e+2x1o+{width}x0e")
    layer.float().requires_grad_(False)
    layer.weight.fill_(2)
    x = torch.zeros(1, layer.irreps_in.dim, dtype=torch.float32)
    x[0, 0] = 2.e38
    y = multi.multioutput_linear(kernel, plan, x, layer.weight, layer.bias)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y, layer(x))


@pytest.mark.parametrize("layouts", [
    (),
    ("3x0e+7x1o+9x2e+3x3o", "6x0e+6x1o+6x2e+6x3o+5x1o+2x1o+1x2e+2x3o"),
    ("16x0e+16x1o+64x2e", "32x0e+32x1o+8x2e+32x1o+8x2e"),
])
def test_multioutput_values_weight_gradients_and_mixed_pullbacks(layouts):
    torch.manual_seed(191)
    layer, kernel, plan = _candidate(*layouts)
    layer.double()
    x = torch.randn(7, layer.irreps_in.dim * 2, dtype=torch.double)[:, ::2].requires_grad_()
    probe = torch.randn(7, layer.irreps_out.dim, dtype=x.dtype, requires_grad=True)
    fx, script = kernel._fx, kernel._script

    def evaluate(fn):
        y = fn(x, layer.weight, layer.bias)
        grad = torch.autograd.grad(y.sin(), (x, layer.weight), probe, create_graph=True)
        mixed = torch.autograd.grad(sum(g.square().mean() for g in grad), (x, layer.weight, probe))
        return y, grad, mixed

    with stage_md_tables() as tables:
        actual = evaluate(lambda *args: multi.multioutput_linear(kernel, plan, *args))
        assert not tables
    for ref in (fx, script):
        torch.testing.assert_close(actual, evaluate(ref), atol=1e-11, rtol=1e-11)
    assert kernel._fx is fx and kernel._script is script


def test_only_staged_frozen_weights_are_reused_and_edits_invalidate_them():
    layer, kernel, plan = _candidate()
    layer.requires_grad_(False)
    kernel.eval()
    x = torch.randn(6, layer.irreps_in.dim, requires_grad=True)

    def check():
        y = multi.multioutput_linear(kernel, plan, x, layer.weight, layer.bias)
        torch.testing.assert_close(y, layer(x))
        return y

    with patch.object(multi, "_pack", wraps=multi._pack) as pack:
        with stage_md_tables() as tables:
            check()
            torch.autograd.grad(check().sum(), x)
            assert pack.call_count == 1 and len(tables) == 1
            layer.weight.mul_(-1.25)
            check()
            layer.load_state_dict({"weight": layer.weight + 1}, strict=False, assign=True)
            check()
            assert pack.call_count == 3 and len(tables) == 1
            kernel.train()
            check()
            kernel.eval()
            layer.weight.requires_grad_(True)
            torch.autograd.grad(check().sin().sum(), layer.weight)
            assert pack.call_count == 5
        layer.weight.requires_grad_(False)
        check()
        check()
        assert pack.call_count == 7


def test_explicit_weight_view_preserves_shared_input_gradient():
    layer, kernel, plan = _candidate()
    x = torch.randn(3, layer.irreps_in.dim, dtype=torch.double, requires_grad=True)
    weight = x.flatten()[:layer.weight_numel]

    def vjp(y):
        grad, = torch.autograd.grad(y.square().sum(), x, create_graph=True)
        return grad, torch.autograd.grad(grad.cos().sum(), x)

    with stage_md_tables() as tables:
        actual = multi.multioutput_linear(kernel.eval(), plan, x, weight, layer.bias)
        assert not tables
    torch.testing.assert_close(vjp(actual), vjp(kernel._fx(x, weight, layer.bias)), atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("case", ["scale", "pending", "swap", "axes", "hooks", "custom"])
def test_altered_generated_graphs_do_not_match(case):
    layer, graph = _linear()
    nodes = list(graph.graph.nodes)
    if case in ("scale", "pending"):
        next(n for n in nodes if n.target is operator.mul).update_arg(1, 0.375)
    elif case == "swap":
        cat = next(n for n in nodes if n.target is torch.cat)
        a, b, c, d = cat.args[0]
        cat.update_arg(0, [a, d, c, b])
    elif case == "axes":
        next(n for n in nodes if n.target == "permute").args = (
            next(n for n in nodes if n.target is torch.tensordot), 0, 1, 2
        )
    elif case == "hooks":
        graph.register_forward_pre_hook(lambda m, args: args)
    else:
        with graph.graph.inserting_before(nodes[-1]):
            nodes[-1].update_arg(0, graph.graph.call_function(torch.sin, nodes[-1].args))
    if case != "pending":
        graph.recompile()
    assert multi.multioutput_plan(layer, graph) is None


@pytest.mark.parametrize("options", [
    {"biases": True}, {"shared_weights": False}, {"_optimize_einsums": False},
    {"right": "3x0e+2x1o+1x2e"}, {"left": "2x0e+2x1o+1x2e+2x1o"},
])
def test_nonstandard_or_nonrepeated_linears_decline(options):
    assert multi.multioutput_plan(*_linear(**options)) is None


def test_precision_instrumentation_and_runtime_fallbacks():
    layer, kernel, plan = _candidate()
    x = torch.randn(4, layer.irreps_in.dim)

    def run(t=x, w=layer.weight):
        return multi.multioutput_linear(kernel, plan, t, w, layer.bias)

    assert run() is not None
    assert run(x[:0]) is None and run(x.unsqueeze(0)) is None
    assert run(w=None) is None and run(w=layer.weight[:-1]) is None and run(w=layer.weight.double()) is None
    for module in (kernel, kernel._fx):
        with module.register_forward_hook(lambda m, args, y: y + 1):
            assert run() is None
    with torch.autocast("cpu"), patch.object(multi, "_pack", side_effect=AssertionError):
        assert run() is None
    with patch.object(torch, "get_float32_matmul_precision", return_value="medium"):
        assert run() is None
    with patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True):
        assert run() is None
    with torch.autograd.forward_ad.dual_level():
        assert run() is None
