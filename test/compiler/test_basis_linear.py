"""Local reversibility, derivative orders and measured-graph replay on CPU."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.autograd import grad
from torch.nn import functional as F

from enerzyme.models.mp.equivariant.product_sum import RetryProducts
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy
from enerzyme.models.mp.nn.mlp import DenseLayer
from enerzyme.models.mp.recipe import basis_linear as affine
from .test_recipe_algebra import profile
from .test_recipe_search import batch, network, recipe, step


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(362)
        yield


def run(layer, x, budget=1 << 20):
    return affine._project(layer, x, None, "rbf", budget=budget)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reversible_scale_never_enters_autograd(dtype):
    info = torch.finfo(dtype)
    tiny = info.tiny * info.eps
    x = torch.tensor([[1., -tiny, -0.], [tiny, 1., tiny]], dtype=dtype)
    w = torch.ones(4, 3, dtype=dtype)
    up, down = affine._balanced(x, w)
    if x[0, 1] != 0:  # A caller may already flush subnormals to zero.
        assert up is not x and down is not w
        assert up[0, 1] == -info.tiny and torch.signbit(up[0, 2])
    # Differentiating through up * W would overflow before the downscale.
    x.requires_grad_()
    w.requires_grad_()
    g = torch.full((len(x), len(w)), info.max / 16, dtype=dtype)
    y = affine._contract(x, w, affine._OUTPUT)
    actual = grad(y, (x, w), g)
    assert all(v.isfinite().all() for v in actual)
    torch.testing.assert_close(actual, grad(F.linear(x, w), (x, w), g), rtol=0, atol=0)


@pytest.mark.parametrize("case", ["ordinary", "range", "loss", "nan", "inf", "strided"])
def test_reject_irreversible_or_needless_scaling(case):
    f = torch.finfo(torch.float32)
    x, w = torch.ones(5, 3), torch.ones(2, 3)
    if case != "ordinary":
        x[0, 1] = f.tiny / 2
    if case == "range":
        x[1, 1] = f.max
    if case == "loss":
        w[1, 0] = f.tiny * f.eps
    if case == "nan":
        w[0, 1] = float("nan")
    if case == "inf":
        x[0, 1] = float("inf")
    if case == "strided":
        x = x.T.contiguous().T
    a, b = affine._balanced(x, w)
    assert a is x and b is w


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("batched", [0, 1, 2])
def test_all_derivative_slots_batched_and_third_order(dtype, batched):
    x = torch.randn(7, 3, dtype=dtype)
    x[0, 1] = torch.finfo(dtype).tiny / 2
    layer = nn.Linear(3, 2, dtype=dtype)
    params = (x.requires_grad_(), layer.weight, layer.bias)
    g = torch.randn(3, 7, 2, dtype=dtype).requires_grad_()
    v = torch.randn(4, 7, 3, dtype=dtype)

    def derivatives(y):
        first = grad(y, params, g if batched == 1 else g[0], is_grads_batched=batched == 1, create_graph=True)
        probe = v if batched == 2 else v[0].expand_as(first[0])
        args = (layer.weight, g)
        second = grad(first[0], args, probe, is_grads_batched=batched == 2, create_graph=True)
        loss = sum(t.square().sum() for t in (*first, *second))
        return first, second, grad(loss, (x, *args))

    torch.testing.assert_close(derivatives(run(layer, x)), derivatives(layer(x)))


def test_composable_transforms_and_late_autocast():
    x = torch.randn(7, 3).requires_grad_()
    layer = nn.Linear(3, 2)
    g = torch.randn(7, 2).requires_grad_()
    tangent = torch.randn_like(x)

    def probes(fn):
        y = fn(x)
        with torch.autocast("cpu"):
            dx, = grad(y, x, g, create_graph=True)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(x, tangent)
            plain = torch.autograd.forward_ad.unpack_dual(fn(dual))
        return (dx, grad(dx.square().sum(), (g, layer.weight)), plain,
                torch.func.jvp(fn, (x,), (tangent,)), torch.func.vmap(fn)(torch.stack((x, tangent))))

    torch.testing.assert_close(probes(lambda z: run(layer, z)), probes(layer))


def test_only_save_inputs_needed_for_each_partial_derivative():
    layer = nn.Linear(3, 2).requires_grad_(False)
    layer.bias.requires_grad_()
    with torch.inference_mode():
        x = torch.randn(7, 3)
    run(layer, x).sum().backward()
    torch.testing.assert_close(layer.bias.grad, torch.full_like(layer.bias, 7))
    layer.weight.requires_grad_()
    y = run(layer, x.clone())
    with torch.no_grad():
        layer.weight.add_(1)
    torch.testing.assert_close(grad(y.sum(), layer.weight)[0], x.sum(0).expand_as(layer.weight))


def test_plain_affine_only_and_live_shapes():
    x = torch.randn(7, 3)
    layer = DenseLayer(3, 2)
    torch.testing.assert_close(run(layer, x), layer(x))
    layer._wide_bias = True
    with pytest.raises(RetryProducts):
        run(layer, x)
    layer._wide_bias = False
    layer.activation_fn = nn.SiLU()
    with pytest.raises(RetryProducts):
        run(layer, x)
    layer = nn.Linear(3, 2, bias=False)
    layer.weight = nn.Parameter(torch.randn(128, 3))
    with pytest.raises(RetryProducts):
        run(layer, x, budget=1024)
    layer.bias = nn.Parameter(torch.randn(1, 128))
    with pytest.raises(RetryProducts):
        run(layer, x)
    layer = nn.Linear(3, 2)
    with torch.autocast("cpu"), pytest.raises(RetryProducts):
        run(layer, x)
    layer.weight.register_hook(lambda g: g.view(-1).view_as(g))
    with pytest.raises(RetryProducts):
        run(layer, x)


def test_native_transposed_right_operand_keeps_shared_packs_in_budget():
    spec = recipe("scalar")
    spec["schedule"] = ["filter"] * 5
    net, fields = network(spec), batch()
    compile_layers(net, policy=FusionPolicy(algebra=True, max_variants=4))
    expected, events = step(net, fields)
    event, = [e for e in events if affine.LAYOUT in e["workload"]["operations"]]
    # Five uses of one 8 x 5 weight survive until backward. The RBF
    # range check is smaller and finishes before the first copy is made.
    size = 5 * 8 * 5 * 8
    assert event["workspace_bytes"] == size
    for cap in (size - 1, size):
        policy = FusionPolicy(profile(event, cap=4), workspace_bytes=cap)
        compile_layers(net, policy=policy)
        actual, rows = step(net, fields)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)
        chosen, = [r for r in rows if r["workload"] == event["workload"]]
        assert chosen["selected"] == (cap == size)
    net.requires_grad_(False)
    compile_layers(net, policy=FusionPolicy(algebra=True, max_variants=4))
    assert all(affine.LAYOUT not in c.key["operations"] for c in net.layer_plan.recipe_search.candidates)


@pytest.mark.parametrize("bias", [True, False])
def test_layout_native_selective_and_mixed_gradients(bias):
    layer = nn.Linear(5, 8, bias=bias).double()
    x = torch.randn(32, 5, dtype=torch.float64, requires_grad=True)
    w = layer.weight

    def check(y):
        dx, = grad(y.square().sum(), x, retain_graph=True, create_graph=True)
        dw, = grad(y.sum(), w, retain_graph=True)
        mixed = grad(dx.square().sum(), (x, *layer.parameters()))
        return dx, dw, mixed

    packed = affine._project(layer, x, None, "rbf", packed=(8, 5), budget=320)
    torch.testing.assert_close(check(packed), check(layer(x)))
    with pytest.raises(RetryProducts):
        affine._project(layer, x, None, "rbf", packed=(4, 10), budget=320)


@pytest.mark.parametrize("input_grad,target", [(True, "x"), (True, "w"), (False, "w")])
def test_layout_preserves_inplace_version_check(input_grad, target):
    layer = nn.Linear(5, 8)
    x = torch.randn(4, 5, requires_grad=input_grad)
    w = layer.weight
    expected = layer(x)
    actual = affine._project(layer, x, None, "rbf", packed=(8, 5), budget=160)
    with torch.no_grad():
        w.add_(1)
    if input_grad:
        for result in (expected, actual):
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                grad(result.sum(), w if target == "w" else x)
    else:
        torch.testing.assert_close(grad(actual.sum(), w), grad(expected.sum(), w))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_one_contiguous_range_buffer(monkeypatch, dtype):
    original = torch.aminmax
    seen = []

    def probe(t):
        assert t.is_contiguous() and not t.is_neg()
        seen.append(t.shape)
        return original(t)

    x = torch.tensor([[0., torch.finfo(dtype).tiny / 2], [-1., 1.]], dtype=dtype)
    monkeypatch.setattr(torch, "aminmax", probe)
    expected = bool(x[0, 1] != 0)
    for t in (x.T, torch.complex(torch.zeros_like(x), -x).conj().imag, x[:1].expand_as(x)):
        assert affine._scale_range(t, down=False) == expected
    assert len(seen) == 3


def test_replay_requires_a_complete_measurement_and_live_budget(monkeypatch):
    spec = recipe("scalar")
    spec["blocks"]["other"] = deepcopy(spec["blocks"]["filter"])
    spec["schedule"] = ["filter", "other", "filter"]
    net, fields = network(spec), batch()
    keys = list(net.state_dict())
    compile_layers(net, policy=FusionPolicy(algebra=True, max_variants=3))
    expected, events = step(net, fields)
    event, = [e for e in events if affine.RULE in e["workload"]["operations"]]
    assert not event["selected"]
    assert type(event["workload"]["basis_subnormal"]) is bool
    first = events[0]
    assert first["workload"]["operations"] != [affine.RULE]
    compile_layers(net, policy=FusionPolicy(profile(first, cap=3)))
    assert all(affine.RULE not in c.key["operations"] for c in net.layer_plan.recipe_search.candidates)
    saved = profile(event, cap=3)

    def replay(budget):
        compile_layers(net, policy=FusionPolicy(saved, workspace_bytes=budget))
        assert keys == list(net.state_dict())
        result, rows = step(net, fields)
        torch.testing.assert_close(result, expected, atol=1e-10, rtol=1e-9)
        return [e for e in rows if e["workload"] == event["workload"]]

    chosen, = replay(1 << 20)
    assert chosen["selected"]
    cost = chosen["backend_workspace_bytes"]
    assert cost > 1
    failed, = replay(cost - 1)
    assert not failed["selected"] and failed["reason"] == "backend declined"
    assert failed["backend_workspace_bytes"] == cost
    assert replay(cost)[0]["selected"]

    for cap in (cost - 1, cost):
        policy = net.layer_plan.policy
        policy.workspace_bytes = cap
        with pytest.raises(ValueError, match="compile_layers"):
            step(net, fields)
        compile_layers(net, policy=policy)
        _, rows = step(net, fields)
        chosen, = (r for r in rows if r["workload"] == event["workload"])
        assert chosen["selected"] == (cap == cost)

    # A late failure after a successful contraction discards the entire plan.
    called = []
    kernel = affine._contract

    def reject_late(*args, **kwargs):
        called.append(1)
        if len(called) == 2:
            torch.rand(1)
            affine.decline_product()
        return kernel(*args, **kwargs)

    monkeypatch.setattr(affine, "_contract", reject_late)
    before = torch.random.get_rng_state()
    failed, = replay(cost)
    assert len(called) == 2 and not failed["selected"]
    torch.testing.assert_close(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_binary_exponent_boundaries_with_zeros(dtype):
    info = torch.finfo(dtype)
    for down in (False, True):
        limit = info.tiny / info.eps if down else info.tiny
        x = torch.tensor([0., -0., limit, -limit, 1.], dtype=dtype)
        unchanged = x.clone()
        assert affine._scale_range(x, down=down) == down
        torch.testing.assert_close(x.view(torch.uint8), unchanged.view(torch.uint8))
        x[2] = limit / 2
        if x[2] != 0:
            assert affine._scale_range(x, down=down) != down
        x[4] = float("inf")
        assert not affine._scale_range(x, down=down)


@pytest.mark.parametrize("staged", [True, False])
@pytest.mark.parametrize("rule", [affine.RULE, affine.LAYOUT])
def test_paired_replay_keeps_basis_regime_and_gradient_mode(staged, rule):
    from enerzyme.models.pipeline import build_model
    from .test_recipe_node_replay import measured

    if staged:
        net = build_model("schnet", build_params=dict(block_backend="recipe"), verbose=0).double()
    else:
        net = network(recipe("scalar"))
    fields = batch()
    compile_layers(net, policy=FusionPolicy(algebra=True))
    expected, rows = step(net, fields)
    event, = [r for r in rows if rule in r["workload"]["operations"]]
    assert event["edge_kernel"]
    n = event["workload"]["shape"][0]

    def endpoint(offset):
        rec = measured(deepcopy(event))
        key = rec["workload"]
        key["shape"][0] = n + offset
        assert all(row == [n, 0] for row in key["layout"])
        key["layout"] = [[n + offset, 0] for row in key["layout"]]
        return rec

    low, high = endpoint(-2), endpoint(2)
    fit = dict(profile(event), interpolate_edges=True, records=[low, high])
    compile_layers(net, policy=FusionPolicy(fit))
    result, trace = step(net, fields)
    selected, = [r for r in trace if r["selected"]]
    assert selected["reason"] == "between measured edge counts"
    torch.testing.assert_close(result, expected)
    for field in ("basis_subnormal", "training"):
        high["workload"][field] = not high["workload"][field]
        compile_layers(net, policy=FusionPolicy(fit))
        assert not any(r["selected"] for r in step(net, fields)[1])
        high["workload"][field] = not high["workload"][field]


def test_staged_triplets_do_not_borrow_a_single_edge_bracket():
    from enerzyme.models.pipeline import build_model

    net = build_model("m3gnet", build_params=dict(block_backend="recipe"), verbose=0).double()
    compile_layers(net, policy=FusionPolicy(algebra=True, max_variants=8))
    for n in (2, 5):
        _, rows = step(net, batch(n))
        trials = [r for r in rows if affine.RULE in r["workload"]["operations"]]
        assert trials and all(not r.get("edge_kernel") for r in trials)


def test_unmeasured_shape_skips_the_range_probe_but_preserves_trace(monkeypatch):
    net, fit, changed = network(recipe("scalar")), batch(6), batch(5)
    expected, _ = step(net, changed)
    compile_layers(net, policy=FusionPolicy(algebra=True))
    _, events = step(net, fit)
    record, = [row for row in events if affine.LAYOUT in row["workload"]["operations"]]
    compile_layers(net, policy=FusionPolicy(profile(record)))
    calls = []
    probe = affine._scale_range

    def observed(x, **kwargs):
        calls.append(x.shape[0])
        return probe(x, **kwargs)

    monkeypatch.setattr(affine, "_scale_range", observed)
    out = net(dict(changed, Ra=changed["Ra"].clone().requires_grad_()))
    torch.testing.assert_close((out["E"], out["Fa"]), expected[:2])
    assert not calls
    actual, trace = step(net, changed)
    torch.testing.assert_close(actual, expected)
    assert calls == [20] and not any(r["selected"] for r in trace)
    calls.clear()
    net(dict(fit, Ra=fit["Ra"].clone().requires_grad_()))
    assert calls == [30]


@pytest.mark.parametrize("training", [True, False])
def test_retry_respects_live_batch_norm_mode(training):
    from .test_recipe_search import repeated_blocks

    net, fields = network(repeated_blocks("moment_normalization", 2)).train(training), batch()
    for block in net.blocks:
        block.fn.op_normalized.eval()
    compile_layers(net, policy=FusionPolicy(algebra=True))
    expected, rows = step(net, fields)
    event, = [r for r in rows if affine.RULE in r["workload"]["operations"]]
    compile_layers(net, policy=FusionPolicy(profile(event)))
    actual, rows = step(net, fields)
    assert any(r["selected"] for r in rows)
    torch.testing.assert_close(actual, expected)

    # Only the first normalization now updates its running buffers. A
    # parameter hook in the next block would cause a late graph retry.
    norm = net.blocks[0].fn.op_normalized.train()
    initial = deepcopy(norm.state_dict())
    net.blocks[1].fn.op_radial.weight.register_hook(lambda g: g)
    actual, rows = step(net, fields)
    assert not any(r["selected"] for r in rows)
    updated = deepcopy(norm.state_dict())

    norm.load_state_dict(initial)
    compile_layers(net, policy=FusionPolicy(algebra=True))
    expected, _ = step(net, fields)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(updated, norm.state_dict())


def test_retry_excludes_spectral_norm_power_iterations():
    from .test_recipe_search import repeated_blocks

    net = network(repeated_blocks("scalar", 2)).train()
    # The non-radial affine updates its singular vectors without module
    # hooks. A declined projection in the next block would repeat it.
    nn.utils.parametrizations.spectral_norm(net.blocks[0].fn.op_h)
    compile_layers(net, policy=FusionPolicy(algebra=True))
    assert any(affine.RULE in c.key["operations"] for c in net.layer_plan.recipe_search.candidates)
    _, rows = step(net, batch())
    assert not any(affine.RULE in r["workload"]["operations"] for r in rows)
