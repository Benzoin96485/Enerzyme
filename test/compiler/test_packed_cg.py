"""Live row-independent channel banks and measured CPU replay."""

from unittest.mock import patch

import pytest
import torch

from enerzyme.models.mp.equivariant import _packed_cg as packed
from enerzyme.models.mp.equivariant.e3nn.channel_product import ChannelTensorProduct
from enerzyme.models.mp.equivariant.product_ladder import SparseCGProduct
from enerzyme.models.mp.equivariant.product_sum import RetryProducts, channel_product
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.models.mp.nn.md_kernels import channel_product_kernels
from scripts.benchmarks.architectures.bench_references import _require_dispatch
from ..helpers.recipe_line import evaluate
from ..bindings.test_recipe_allegro_binding import _pair as allegro
from ..bindings.test_recipe_grace_binding import _pair as grace
from enerzyme.diagnostics.harness import make_batch, random_molecules


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("mode", ["tower", "scalar", "channel", "shared"])
def test_live_coupling_table_values_derivatives_and_reload(mode, dtype):
    torch.manual_seed(123)
    n, u = 6, 3

    def rows(*dims):
        return torch.randn(*dims, 2, dtype=dtype)[..., 1].requires_grad_()

    if mode in ("tower", "scalar"):
        layer = SparseCGProduct(u, 2, 2, 0 if mode == "scalar" else 2)
        left = [rows(n, u, d) for d in (1, 3, 5)]
        right = left if mode == "scalar" else [rows(n, u, d) for d in (1, 3, 5)]
        xs = left if left is right else left + right
    else:
        layer = ChannelTensorProduct("0e+1o+2e", "0e+1o+2e", "0e+1e+1o+2e", u, mode == "channel")
        left, right = rows(n, layer.pair_width), rows(n, layer.environment_width)
        xs = [left, right]
    layer.to(dtype=dtype)
    directions = [torch.randn_like(x) for x in xs]

    def check(output):
        if isinstance(output, list):
            output = torch.cat(output, -1)
        gradients = torch.autograd.grad(output.square().sum(), xs, create_graph=True)
        loss = sum((g * d).sum() for g, d in zip(gradients, directions, strict=True))
        return output, gradients, torch.autograd.grad(loss, (*xs, *layer.parameters()))

    with torch.inference_mode():
        assert packed._project(layer, left, right, None) is not None
    for reload in (False, True):
        if reload:
            # Deliberately noncanonical coefficients, even on exchange partners.
            layer.load_state_dict({k: torch.randn_like(v) for k, v in layer.state_dict().items()})
        expected = check(layer(left, right))
        actual = check(packed.packed_cg(layer, left, right, budget=1 << 26))
        tol = 1.e-10 if dtype == torch.float64 else 1.e-4
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


def test_refuse_unsafe_tables_hooks_partial_inputs_and_over_budget():
    m = SparseCGProduct(2, 2, 2, 2)
    x = [torch.ones(4, 2, d) for d in (1, 3, 5)]
    with patch.object(packed, "backend_workspace") as recorded:
        packed.packed_cg(m, x, x, budget=1 << 24)
    size = recorded.call_args.args[1]
    assert size > 0
    with patch.object(packed, "_slots", side_effect=AssertionError), pytest.raises(RetryProducts):
        packed.packed_cg(m, x, x, budget=size - 1)
    for bad in ([], x[:-1], x[:2] + [x[2].double()]):
        with pytest.raises(RetryProducts):
            packed.packed_cg(m, bad, x, budget=size)
    with m.register_forward_hook(lambda *_: None), pytest.raises(RetryProducts):
        packed.packed_cg(m, x, x, budget=size)
    with torch.autocast("cpu"), pytest.raises(RetryProducts):
        packed.packed_cg(m, x, x, budget=size)
    m.cg_0.requires_grad_()
    with pytest.raises(RetryProducts):
        packed.packed_cg(m, x, x, budget=size)


def test_range_guards_include_intermediates_and_the_bank_adjoint():
    m = SparseCGProduct(1, 2, 2, 2).float()

    def inputs(value):
        return [torch.full((1, 1, 1), value), torch.zeros(1, 1, 3), torch.zeros(1, 1, 5)]

    with torch.no_grad():
        m.path_weight.fill_(1.e-18)
        assert packed._project(m, inputs(1.e-29), inputs(1.e35), None) is None
        m.cg_0.fill_(1.e-10)
        m.path_weight.fill_(1.e-36)
        assert packed._project(m, inputs(1.e17), inputs(1.e17), None) is None
    # Forming the full bank would overflow a component with a zero CG
    # coefficient, giving 0 * infinity in the weight derivative.
    x, y = torch.zeros(512, 5), torch.zeros(512, 5)
    x[:, 0] = y[:, 1] = 1.e18
    layer = ChannelTensorProduct("2e", "2e", "0e", 1).float()
    assert packed._project(layer, x, y, None) is None
    with channel_product_kernels("grouped") as events:
        z = channel_product(layer, x, y)
    assert not events["executed"]
    assert not torch.autograd.grad(z.sum(), layer.tp.weight)[0].any()


def test_manual_schedule_checks_each_angular_projection():
    _, model = allegro(l_max=3)
    batch = make_batch(random_molecules(41, [5, 3]))
    compile_layers(model)
    expected = evaluate(model, batch)
    with channel_product_kernels("grouped") as events:
        actual = evaluate(model, batch)
    _require_dispatch("grouped", events, "allegro")
    assert events["packed_cg"] == len(model.blocks)
    torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
    with pytest.raises(ValueError, match="packed coupling"):
        _require_dispatch("grouped", dict(events, packed_cg=1), "allegro")


@pytest.mark.parametrize("name", ["allegro", "grace"])
def test_matched_programs_use_the_same_candidate_for_force_loss(name):
    _, model = allegro(l_max=2) if name == "allegro" else grace("1L")
    batch = make_batch(random_molecules(63, [6, 4]))
    policy = FusionPolicy(algebra=True, max_variants=1)
    compile_layers(model, policy=policy)
    with trace_fusions() as report:
        expected = evaluate(model, batch)
    gradients = [p.grad for p in model.parameters()]
    key, = [r["workload"] for r in report if r["workload"].get("operations") == ["packed_cg"]]
    policy._trial = key
    with trace_fusions() as trial:
        actual = evaluate(model, batch)
    row, = [r for r in trial if r["workload"] == key]
    assert row["selected"] and 0 < row["backend_workspace_bytes"] <= policy.workspace_bytes
    torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
    torch.testing.assert_close([p.grad for p in model.parameters()], gradients, atol=1.e-9, rtol=1.e-9)
