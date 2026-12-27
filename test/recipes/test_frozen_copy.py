import copy
from io import BytesIO
from unittest.mock import patch

from e3nn import o3
import pytest
import torch
from torch import nn

from enerzyme.models._e3nn_codegen import traceable_e3nn_kernels
from enerzyme.models.mp.equivariant.e3nn.channelwise import uuu_instructions
from enerzyme.models.mp.equivariant.e3nn.dispatch import copy_for_freeze, install_generated_kernels
from enerzyme.models.mp.equivariant.e3nn.tensor_product import shared_tensor_product


@traceable_e3nn_kernels()
def build(dual):
    torch.manual_seed(104)
    root = nn.Module()
    ir = o3.Irreps("2x0e+2x1o+2x2e")
    paths, _ = uuu_instructions(ir, ir, ir)
    root.prod = shared_tensor_product(ir, ir, ir, paths)
    root.mapping = o3.Linear(ir, ir)
    root.other = root.prod
    root.alias = root.prod.weight
    if dual:
        install_generated_kernels(root)
    root.double().eval().requires_grad_(False)
    root.register_buffer("coefficient", next(root.prod._compiled_main_left_right.buffers()))
    return root


def run(model, x):
    y = model.mapping(model.prod(x, x))
    (dx,) = torch.autograd.grad(y.sin().sum(), x, create_graph=True)
    (h,) = torch.autograd.grad(dx.sum(), x)
    return y, dx, h


@pytest.mark.parametrize("dual", (True, False))
def test_copy_matches_source(dual):
    m = build(dual)
    x = torch.randn(4, 36, dtype=torch.float64, requires_grad=True)[:, ::2]
    ref = run(m, x)
    with patch("e3nn.util.jit.compile", side_effect=AssertionError), patch(
        "pickle.dumps", side_effect=AssertionError
    ):
        n = copy_for_freeze(m)
    assert n.prod is n.other and n.alias is n.prod.weight and n.alias is not m.alias
    a, b = m.state_dict(), n.state_dict()
    assert a.keys() == b.keys()
    assert all(not v.numel() or not v.is_set_to(b[k]) for k, v in a.items())
    assert all(torch.equal(v, b[k]) for k, v in a.items())
    for key in [("prod", "_compiled_main_left_right"), ("mapping", "_compiled_main")]:
        orig = getattr(getattr(m, key[0]), key[1])
        target = getattr(getattr(n, key[0]), key[1])
        if dual:
            assert target._script is not orig._script and target._script._c is not orig._script._c
            assert target._script_forward is target._script.forward
            assert target._fx._buffers is target._buffers
            for k, v in target._buffers.items():
                assert target._script_buffers[k] is getattr(target._script, k) is v
            orig, target = orig._fx, target._fx
        assert target is not orig and target.graph is not orig.graph
        assert orig._tracer_cls == target._tracer_cls
    assert n.coefficient is next(n.prod._compiled_main_left_right.buffers())
    torch.testing.assert_close(run(n, x), ref, rtol=1.0e-12, atol=1.0e-12)
    n.coefficient.zero_()
    assert not torch.equal(m.coefficient, n.coefficient)
    assert not torch.equal(run(n, x)[0], ref[0])
    torch.testing.assert_close(run(m, x), ref, rtol=1.0e-12, atol=1.0e-12)
    n.load_state_dict(copy.deepcopy(a))
    torch.testing.assert_close(run(n, x), ref, rtol=1.0e-12, atol=1.0e-12)
    stream = BytesIO()
    torch.save(n, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=False)
    torch.testing.assert_close(run(restored, x), ref, rtol=1.0e-12, atol=1.0e-12)


@pytest.mark.parametrize("dual", (False, True))
def test_copy_rejects_mismatched_programs(dual):
    layer = build(dual).mapping
    graph = layer._compiled_main._fx if dual else layer._compiled_main
    with patch.object(type(graph), "forward", lambda *args: args[1] * 2):
        with pytest.raises(ValueError, match="FX program changed"):
            copy_for_freeze(layer)
    last = next(n for n in graph.graph.nodes if n.op == "output")
    with graph.graph.inserting_before(last):
        last.args = (graph.graph.call_function(torch.sin, (last.args[0],)),)
    with pytest.raises(ValueError, match="FX program changed"):
        copy_for_freeze(layer)
    graph.recompile()
    if dual:
        # Recompiling FX alone leaves the eager script unchanged.
        with pytest.raises(ValueError, match="mismatched FX graph"):
            copy_for_freeze(layer)
    else:
        x = torch.randn(2, 18, dtype=torch.double)
        torch.testing.assert_close(copy_for_freeze(layer)(x), layer(x))
    last.args = list(last.args)
    with pytest.raises(ValueError, match="tuple of arguments"):
        copy_for_freeze(layer)


def test_copy_rejects_changed_call_and_pending_defaults():
    fn = torch.fx.symbolic_trace(lambda x, scale=1.5: x * scale)
    with patch.object(type(fn), "__call__", lambda self, x: x * 2):
        with pytest.raises(ValueError, match="FX program changed"):
            copy_for_freeze(fn)
    scale = next(n for n in fn.graph.nodes if n.target == "scale")
    scale.args = (2.5,)
    with pytest.raises(ValueError, match="FX program changed"):
        copy_for_freeze(fn)
    fn.recompile()
    assert copy_for_freeze(fn)(2) == fn(2) == 5


@traceable_e3nn_kernels()
def test_copy_tensor_square_without_folding_buffers():
    layer = o3.TensorSquare("2x0e+2x1o+2x2e").double()
    x = torch.randn(3, 18, dtype=torch.double)
    graph = layer._compiled_main_left_right
    name, value = next(iter(graph._buffers.items()))
    graph._non_persistent_buffers_set.add(name)
    graph.register_buffer("tied", value)
    clone = copy_for_freeze(layer)
    assert clone.state_dict().keys() == layer.state_dict().keys()
    body = clone._compiled_main_left_right
    assert body.tied is getattr(body, name) and body.tied is not value
    torch.testing.assert_close(clone(x), layer(x))


def test_copy_keeps_instrumented_fx_out_of_both_snapshot_apis():
    from pathlib import Path

    import enerzyme
    from enerzyme.diagnostics.harness import build, recipe_pipeline
    from enerzyme.models.mp.ops.csr import FrozenCSR
    from enerzyme.models.mp.recipe import freeze_block, freeze_recipe

    spec = Path(enerzyme.__file__).parent / "config/recipes/cluster_correlation.yaml"
    model = build("recipe", *recipe_pipeline(spec)).double().eval()
    fn = model.blocks[0].fn
    ids = torch.arange(2)
    with fn.op_square.tp._compiled_main_left_right.register_forward_hook(lambda m, args, out: 2 * out):
        with pytest.raises(ValueError, match="uninstrumented"):
            freeze_recipe(model)
        with pytest.raises(ValueError, match="uninstrumented"):
            freeze_block(fn, FrozenCSR(ids, ids, 2))


def test_copy_rejects_hidden_overrides_instead_of_losing_them():
    layer = build(True).mapping
    kernel = layer._compiled_main
    with patch.object(kernel, "_script_forward", lambda *args: 2 * kernel._script(*args)):
        with pytest.raises(ValueError, match="modified generated script"):
            copy_for_freeze(layer)
    with kernel._fx.register_forward_hook(lambda m, args, out: 2 * out):
        with pytest.raises(ValueError, match="uninstrumented"):
            copy_for_freeze(layer)

    prod = build(True).prod
    kernel = prod._compiled_main_left_right
    name, value = next(iter(kernel._buffers.items()))
    setattr(kernel._script, name, value * 2)
    with pytest.raises(ValueError, match="modified generated script"):
        copy_for_freeze(prod)
