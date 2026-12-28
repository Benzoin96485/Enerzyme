"""An angular table defines all three pullbacks, with or without shared weights."""

import pytest
import torch
from e3nn import o3

from enerzyme.models.mp.equivariant import _polynomial as poly
from enerzyme.models.mp.equivariant.e3nn.channel_product import ChannelTensorProduct
from enerzyme.models.mp.equivariant.product_sum import channel_product
from enerzyme.models.mp.nn.md_kernels import channel_product_kernels, stage_md_tables


def _example(kind, u=8):
    inputs, out = "1o+2e+0e", "2e+1e+0e"
    if kind != "edge":
        return ChannelTensorProduct(inputs, inputs, out, u, path_channel_coupling=kind == "shared")
    left, result = [o3.Irreps([(u, ir) for _, ir in o3.Irreps(s)]) for s in (inputs, out)]
    return o3.TensorProduct(
        left, left, result, [(i, j, k, "uuu", True)
                             for i, j, k in [(0, 0, 0), (0, 0, 1), (1, 1, 0), (0, 0, 2), (2, 2, 2)]],
        shared_weights=False, internal_weights=False,
    )


def _inputs(layer, kind, device="cpu"):
    tp = layer if kind == "edge" else layer.tp
    x, y = [torch.randn(5, s.dim + 2, device=device)[:, 1:-1].requires_grad_()
            for s in (tp.irreps_in1, tp.irreps_in2)]
    weights = torch.randn(5, tp.weight_numel, device=device, requires_grad=True) if kind == "edge" else None
    return x, y, weights


def _read(terms, target, channels, values):
    # Read the same four-slot polynomial independently of Triton.
    result = torch.zeros_like(values[target])
    for term in terms:
        product = term[4]
        for i, (start, stride) in enumerate(term[:4]):
            cols = start + torch.arange(channels) * stride
            if i != target:
                product = product * values[i][:, cols]
            else:
                dest = cols
        result[:, dest] += product
    return result


@pytest.mark.parametrize("kind", ["edge", "shared", "per_path"])
def test_native_columns_and_all_constant_tables(kind):
    layer = _example(kind)
    x, y, weight = _inputs(layer, kind)
    tp, w = poly._operands(layer, x, y, weight)
    args = (x, y, weight) if weight is not None else (x, y)
    assert poly._plan(tp, x, 0, False) is None
    plan = poly._plan(tp, x, None, False)
    assert plan is not None and plan is poly._plan(tp, x, None, False)
    expected = layer(*args)
    g = torch.randn_like(expected)
    rows = w.expand(len(x), -1)
    v = (x.detach(), y.detach(), rows.detach(), g)
    gx, gy, gw = torch.autograd.grad(expected, (x, y, w if kind != "per_path" else layer.path_weight), g)
    width = tp.irreps_in1[0].mul
    outputs = [_read(plan, t, width, v) for t in range(4)]
    if kind != "edge":
        outputs[2] = outputs[2].sum(0)
    if kind == "per_path":
        outputs[2] = outputs[2].reshape(-1, width).sum(-1)
    torch.testing.assert_close(outputs, [gx, gy, gw, expected], atol=1e-5, rtol=1e-5)
    with stage_md_tables() as tables:
        poly._plan(tp, x, None, False)
        assert len(tables) == 1
        cg = tp._compiled_main_left_right._w3j_2_2_2
        cg.mul_(-1)
        updated = poly._plan(tp, x, None, False)
        assert updated is not plan and len(tables) == 2
        torch.testing.assert_close(_read(updated, 3, width, v), layer(*args), atol=1e-5, rtol=1e-5)
        cg.requires_grad_(True)
        assert poly._plan(tp, x, None, False) is None
        cg.requires_grad_(False).fill_(float("nan"))
        assert poly._plan(tp, x, None, False) is None


def test_decline_underflowing_coefficient_even_if_another_path_is_nonzero():
    axis = "8x0e + 8x2e"
    tp = o3.TensorProduct(axis, axis, axis,
                          [(0, 0, 0, "uuu", True, 1.), (1, 1, 1, "uuu", True, 1.e-40)],
                          shared_weights=False, internal_weights=False).float()
    x, _, _ = _inputs(tp, "edge")
    assert poly._plan(tp, x, None, False) is not None
    tp._compiled_main_left_right._w3j_2_2_2.mul_(1.e-30)
    assert poly._plan(tp, x, None, False) is None


def test_refuse_mismatched_program_slots_or_pinned_storage():
    tp = _example("edge")
    x, _, _ = _inputs(tp, "edge")
    paths = tp.instructions.copy()
    # A copied or edited TensorProduct can keep its original operand
    # widths even though the instructions now address other columns.
    for mutated in (paths + paths[:1], paths[:-1], [paths[0]._replace(i_in1=-1), *paths[1:]],
                    [paths[0]._replace(i_out=len(tp.irreps_out)), *paths[1:]]):
        tp.instructions = mutated
        assert poly._plan(tp, x, None, False) is None
    tp.instructions = paths
    kernel = tp._compiled_main_left_right
    table = kernel._w3j_2_2_2
    bank = torch.zeros(20_000)
    kernel._w3j_2_2_2 = bank[:table.numel()].view_as(table).copy_(table)
    assert poly._plan(tp, x, None, False) is None


def test_incompatible_channel_width_hook_and_weight_layout():
    tp = _example("edge", 5)
    x, y, w = _inputs(tp, "edge")
    assert poly._plan(tp, x, None, False) is None
    with tp.register_forward_hook(lambda *_: None):
        assert poly._operands(tp, x, y, w) is None
    assert poly._operands(tp, x, y, w[:, ::2]) is None
    with channel_product_kernels("polynomial") as events:
        torch.testing.assert_close(channel_product(tp, x, y, w), tp(x, y, w))
    assert events["executed"] == 0


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")
@pytest.mark.parametrize("kind", ["edge", "shared", "per_path"])
def test_polynomial_forward_reverse_force_loss_and_live_weight(kind):
    pytest.importorskip("triton")
    layer = _example(kind).cuda()
    x, y, w = _inputs(layer, kind, "cuda")
    args = (x, y, w) if w is not None else (x, y)
    params = (x, y, w if w is not None else next(layer.parameters()))
    g = torch.randn_like(layer(*args), requires_grad=True)
    probes = tuple(torch.randn_like(v) for v in params)

    def check(z):
        first = torch.autograd.grad(z, params, g, create_graph=True, retain_graph=True)
        fast = torch.autograd.grad(z, params, g, retain_graph=True)
        second = torch.autograd.grad(first, (*params, g), probes)
        return z, first, fast, second

    for scale in (1., -.7):
        with torch.no_grad():
            params[2].mul_(scale)
        with channel_product_kernels("polynomial") as events:
            result = check(channel_product(layer, x, y, w))
        assert events["polynomial"] == events["executed"] == events["attempts"] == 1
        torch.testing.assert_close(result, check(layer(*args)), atol=3e-5, rtol=3e-5)
    from enerzyme._execution import execution

    with execution(deterministic=True), channel_product_kernels("polynomial") as events:
        a = check(channel_product(layer, x, y, w))
        b = check(channel_product(layer, x, y, w))
        torch.testing.assert_close(a, b, atol=0., rtol=0.)
        assert events["polynomial"] == events["attempts"] == 2
    with channel_product_kernels("polynomial") as events, layer.register_forward_hook(lambda *_: None):
        torch.testing.assert_close(channel_product(layer, x, y, w), layer(*args))
        assert events["executed"] == 0


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")
@pytest.mark.parametrize("shared_output", [False, True])
def test_small_path_weights_act_before_column_reduction(shared_output):
    pytest.importorskip("triton")
    out = "1e" if shared_output else "1e + 1e"
    tp = o3.TensorProduct("1e + 1e", "2e", out,
                          [(0, 0, 0, "uuu", True), (1, 0, 0 if shared_output else 1, "uuu", True)],
                          shared_weights=False).float().cuda()
    x = 1.8e19 * torch.tensor([[1., 1., 1., 1.e-20, 1.e-20, 1.e-20]], device="cuda", dtype=torch.float32)
    y = 1.8e19 * x.new_tensor([[1., 0., -1., 1., 1.]])
    w = x.new_full((1, 2), 1.e-3)
    with channel_product_kernels("polynomial") as events:
        out = channel_product(tp, x, y, w)
    assert events["polynomial"] == 1 and torch.isfinite(out).all()
    torch.testing.assert_close(out, tp(x, y, w), rtol=1.e-5, atol=0.)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")
@pytest.mark.parametrize("python_index", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
def test_polynomial_reads_endpoint_and_differentiates_force_loss(python_index, deterministic):
    from enerzyme._execution import execution

    pytest.importorskip("triton")
    torch.manual_seed(42)
    tp = _example("edge").float().cuda()
    x, _, w = _inputs(tp, "edge", "cuda")
    y = torch.randn(3, tp.irreps_in2.dim, device=x.device, requires_grad=True)
    idx = torch.tensor([1, 0, -3 if python_index else 0, 0, 1], device=x.device)
    g = torch.randn(5, tp.irreps_out.dim, device=x.device, requires_grad=True)
    probes = tuple(torch.randn_like(t) for t in (x, y, w))

    def step(out):
        first = torch.autograd.grad(out, (x, y, w), g, create_graph=True)
        return out, first, torch.autograd.grad(first, (x, y, w, g), probes)

    expected = step(tp(x, y[idx] if python_index else y.index_select(0, idx), w))
    with execution(deterministic=deterministic), channel_product_kernels("polynomial") as events:
        def run():
            return step(channel_product(tp, x, y, w, right_index=idx, python_index=python_index))

        result = run()
        assert events["polynomial"] == events["attempts"] == 1
        if deterministic:
            torch.testing.assert_close(run(), result, rtol=0., atol=0.)
    torch.testing.assert_close(result, expected, atol=3e-5, rtol=3e-5)
