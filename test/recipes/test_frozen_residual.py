"""A two-stage channelwise residual with live modules borrowed from its owner."""
from copy import deepcopy
import operator
from unittest.mock import patch

import pytest
import torch
from e3nn import o3
from torch import fx, nn

from enerzyme.models._e3nn_codegen import traceable_e3nn_kernels
from enerzyme.models.mp.equivariant.e3nn.channelwise import uuu_instructions
from enerzyme.models.mp.equivariant.e3nn.dispatch import install_generated_kernels
from enerzyme.models.mp.equivariant.e3nn.tensor_product import shared_tensor_product
from enerzyme.models.mp.ops.csr import FrozenCSR
from enerzyme.models.mp.recipe import cubic
from enerzyme.models.mp.recipe.fixed import specialize


def _layout():
    ids = torch.arange(2)
    return FrozenCSR(ids, ids, 2)


@traceable_e3nn_kernels()
def _source(*, dual=True, tied=False):
    ir = o3.Irreps("2x0e+2x1o+2x2e")
    paths, _ = uuu_instructions(ir, ir, ir)
    root = nn.Module()
    root.pair = nn.ModuleList([shared_tensor_product(ir, ir, ir, paths) for _ in range(2)])
    if dual:
        install_generated_kernels(root)
    root = root.double().eval().requires_grad_(False)
    if tied:
        root.pair[1].weight = root.pair[0].weight
    return deepcopy(root)


def _fx(*, reuse=False, cross=False):
    g = fx.Graph()
    owner, x, base = [g.placeholder(t) for t in ("owner", "x", "base")]
    pair = g.call_function(getattr, (owner, "pair"))
    a = g.call_function(operator.getitem, (pair, 0))
    p = g.call_method("__call__", (a, x, x))
    mid = g.call_function(operator.add, (base, p))
    b = g.call_function(operator.getitem, (pair, 1))
    q = g.call_method("__call__", (b, p, base if cross else x))
    out = g.call_function(operator.add, (mid, q))
    g.output((out, p) if reuse else out)
    return fx.GraphModule(nn.Module(), g).eval()


@pytest.mark.parametrize("dual,tied", [(False, False), (True, True)])
def test_residual_energy_adjoint_and_hvp(dual, tied):
    torch.manual_seed(177)
    source = _source(dual=dual, tied=tied)
    native = _fx()
    frozen = specialize(_fx(), _layout(), owner=source)
    assert not frozen.state_dict() and frozen.fixed_ops[0][0] == "residual_cubic"
    x, base = [torch.randn(3, 36, dtype=torch.double)[:, ::2].requires_grad_() for _ in range(2)]

    def run(fn):
        value = fn(source, x, base)
        gradients = torch.autograd.grad(value.sin().sum(), (x, base), create_graph=True)
        mixed = torch.autograd.grad(sum(g.sum() for g in gradients), (x, base))
        return value, gradients, mixed

    with patch.object(cubic, "_bilinear", wraps=cubic._bilinear) as calls:
        torch.testing.assert_close(run(frozen), run(native), rtol=2e-12, atol=2e-12)
        assert calls.call_count == 2

    with patch.object(cubic, "_bilinear", side_effect=AssertionError):
        def check():
            torch.testing.assert_close(frozen(source, x, base), native(source, x, base), atol=0, rtol=0)
        if dual:
            with source.pair[0]._compiled_main_left_right._fx.register_forward_hook(lambda *_: None):
                check()
        with torch.autocast("cpu"):
            check()
        source.pair[0].weight.add_(1)
        check()
        source.pair[1].weight.requires_grad_()
        assert torch.autograd.grad(frozen(source, x, base).sum(), source.pair[1].weight)[0] is not None


def test_residual_hook_rebinding_and_program():
    source = _source()
    fn = specialize(_fx(), _layout(), owner=source)
    assert fn.fixed_ops
    p, q = source.pair
    x = torch.randn(2, 18, dtype=torch.double)
    q2 = deepcopy(q)
    q2.weight.zero_()

    def rebind(*_):
        source.pair[1] = q2

    with patch.object(cubic, "_bilinear", side_effect=AssertionError):
        with p.register_forward_hook(rebind):
            y = fn(source, x, x)
        assert torch.equal(y, x + p(x, x))
        assert torch.equal(fn(source, x, x), y)
        source.pair[1] = q
        body = p._compiled_main_left_right._fx
        out = next(n for n in body.graph.nodes if n.op == "output")
        with body.graph.inserting_before(out):
            out.args = (body.graph.call_function(torch.sin, (out.args[0],)),)
        body.recompile()
        assert not specialize(_fx(), _layout(), owner=source).fixed_ops
        assert torch.equal(fn(source, x, x), _fx()(source, x, x))


def test_residual_rejects_extra_use_cross_input_and_unsafe_scale():
    source = _source()
    for option in ("reuse", "cross"):
        assert not specialize(_fx(**{option: True}), _layout(), owner=source).fixed_ops
    source.pair[0].weight.fill_(1e-280)
    source.pair[1].weight.fill_(1e-80)
    assert not specialize(_fx(), _layout(), owner=source).fixed_ops


def test_residual_rejects_script_and_weight_overrides_before_snapshot():
    # A dual kernel reconstructs the eager script from FX on deepcopy.
    # An override must be seen before it disappears from the copy.
    from enerzyme.models.mp.recipe import freeze_recipe

    owner = _source()
    owner.fn = _fx()
    root = nn.Module()
    root.blocks = nn.ModuleList([owner])
    frozen = specialize(_fx(), _layout(), owner=owner)
    p = owner.pair[0]
    k = p._compiled_main_left_right
    x = torch.randn(2, 18, dtype=torch.double)
    for target, field, replacement in [
        (p, "_get_weights", lambda _: p.weight * 2),
        (k, "_script_forward", lambda *args: k._script(*args).sin()),
    ]:
        with patch.object(target, field, replacement), patch.object(cubic, "_bilinear", side_effect=AssertionError):
            assert torch.equal(frozen(owner, x, x), owner.fn(owner, x, x))
            with pytest.raises(ValueError, match="modified shared tensor product"):
                freeze_recipe(root, {})
    body = k._fx
    out = next(n for n in body.graph.nodes if n.op == "output")
    with body.graph.inserting_before(out):
        out.args = (body.graph.call_function(torch.sin, (out.args[0],)),)
    # Even an uncompiled edit becomes executable when FX serializes itself.
    with pytest.raises(ValueError, match="modified shared tensor product"):
        freeze_recipe(root, {})


@pytest.mark.parametrize("dual", [False, True])
def test_borrowed_product_rejects_reload_before_writing(dual):
    from enerzyme.models.mp.recipe.fixed import _read_only_projections

    owner = _source(dual=dual)
    owner.fn = specialize(_fx(), _layout(), owner=owner)
    _read_only_projections(owner)
    p = owner.pair[0]
    before = p.weight.detach().clone()
    # A hook on the generated child alone runs after writing the TP weight.
    with pytest.raises(ValueError, match="rebuild the snapshot"):
        p.load_state_dict(dict(p.state_dict(), weight=before + 1), assign=True)
    torch.testing.assert_close(p.weight, before, rtol=0, atol=0)


def test_residual_preserves_small_cubic_after_cancellation():
    source = _source()
    for tp, scale in zip(source.pair, (2.**54, 2.**-54)):
        tp.weight.zero_()
        i, path = next((i, ins) for i, ins in enumerate(tp.instructions)
                       if ins.i_in1 == ins.i_in2 == ins.i_out == 0)
        tp.weight_view_for_instruction(i)[0] = scale / path.path_weight
    x = torch.zeros(2, 18, dtype=torch.double)
    x[:, 0] = x.new_tensor([1., 2.47])
    x.requires_grad_()
    # The small cubic term would vanish in base + (P + Q).
    base = -source.pair[0](x, x).detach()
    expected = _fx()(source, x, base)
    assert expected[0, 0].item() > .9
    fn = specialize(_fx(), _layout(), owner=source)
    with patch.object(cubic, "_bilinear", wraps=cubic._bilinear) as calls:
        actual = fn(source, x, base)
        assert calls.call_count == 2
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)
    torch.testing.assert_close(torch.autograd.grad(actual.sin().sum(), x),
                               torch.autograd.grad(expected.sin().sum(), x),
                               rtol=2e-12, atol=2e-12)
