"""A channelwise cubic is a graph relation, independent of model or node names."""

from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from e3nn import o3
from torch import fx, nn

from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline
from enerzyme.models._e3nn_codegen import traceable_e3nn_kernels
from enerzyme.models.mp.equivariant.e3nn import UUUTensorProduct
from enerzyme.models.mp.ops.csr import FrozenCSR
from enerzyme.models.mp.recipe import freeze_block, freeze_recipe
from enerzyme.models.mp.recipe import cubic
from enerzyme.models.mp.recipe.cubic import FrozenCubic


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")),
]


@traceable_e3nn_kernels()
def _block(*, reuse=False, other=False, weighted=False):
    ir = o3.Irreps("3x0e+3x1o")
    root = nn.Module()
    root.alpha = UUUTensorProduct(ir, ir, ir, identical_inputs=True)
    root.beta = UUUTensorProduct(root.alpha.irreps_out, ir, ir, trainable=weighted)
    graph = fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y") if other else x
    weights = (graph.placeholder("weights"),) if weighted else ()
    first = graph.call_module("alpha", (x, x))
    second = graph.call_module("beta", (first, y, *weights))
    graph.output((first, second) if reuse else second)
    return fx.GraphModule(root, graph).double().eval()


def _freeze(fn):
    ids = torch.arange(2, device=fn.alpha.tp.weight.device)
    return freeze_block(fn, FrozenCSR(ids, ids, 2))


@pytest.mark.parametrize("device", DEVICES)
def test_channelwise_cubic_primal_adjoint_and_second_derivatives(device):
    torch.manual_seed(724)
    original = _block().to(device)
    frozen = _freeze(original)
    assert frozen.fixed_ops == (("cubic", ("alpha", "beta")),)
    x = torch.randn(2, 24, dtype=torch.double, device=device)[:, ::2].requires_grad_()
    with patch.object(cubic, "_jacobian", wraps=cubic._jacobian) as compute:
        y = frozen(x)
        compute.assert_called_once()
    base = original(x)
    torch.testing.assert_close(y, base, rtol=1e-12, atol=1e-12)
    probe = torch.randn_like(x)

    def derivatives(value):
        g, = torch.autograd.grad(value.sin().sum(), x, create_graph=True)
        h, = torch.autograd.grad(g, x, probe)
        return g, h

    torch.testing.assert_close(derivatives(y), derivatives(base), rtol=1e-12, atol=1e-12)
    assert torch.autograd.gradcheck(frozen, (x,), fast_mode=True)
    assert torch.autograd.gradgradcheck(frozen, (x,), fast_mode=True)
    seeds = torch.randn_like(y).expand(2, *y.shape)
    batched, = torch.autograd.grad(frozen(x), x, seeds, is_grads_batched=True)
    expected, = torch.autograd.grad(original(x), x, seeds[0])
    torch.testing.assert_close(batched, expected.expand_as(batched), atol=1e-12, rtol=1e-12)
    with patch.object(cubic, "_jacobian", side_effect=AssertionError):
        # Forward AD needs a primal and tangent implementation.
        direction = torch.randn_like(x)
        torch.testing.assert_close(
            torch.func.jvp(frozen, (x,), (direction,)),
            torch.func.jvp(original, (x,), (direction,)),
        )
    with pytest.raises(ValueError, match="rebuild"):
        frozen.load_state_dict(original.state_dict())


def test_frozen_cubic_torchscript_round_trip():
    original = _block()
    frozen = _freeze(original)
    stream = BytesIO()
    torch.jit.save(torch.jit.trace(frozen, torch.randn(2, 12, dtype=torch.double)), stream)
    stream.seek(0)
    restored = torch.jit.load(stream)
    x = torch.randn(5, 12, dtype=torch.double, requires_grad=True)
    y, expected = restored(x), original(x)
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x), torch.autograd.grad(expected.sum(), x))


@pytest.mark.parametrize("variant", ["reuse", "other", "weighted", "float", "patched"])
def test_cubic_respects_the_operator_contract(variant):
    fn = _block(**{variant: True}) if variant in {"reuse", "other", "weighted"} else _block()
    if variant == "float":
        fn.float()
    if variant == "patched":
        # A changed generated graph need no longer be a bilinear product.
        body = fn.alpha.tp._compiled_main_left_right
        out = next(n for n in body.graph.nodes if n.op == "output")
        with body.graph.inserting_before(out):
            out.args = (body.graph.call_function(torch.sin, (out.args[0],)),)
        body.recompile()
    assert not _freeze(fn).fixed_ops


def test_cubic_keeps_fallback_for_instrumentation_and_state_changes():
    frozen = _freeze(_block())
    x = torch.randn(7, 12, dtype=torch.double)
    hook = frozen.alpha.register_forward_hook(lambda m, args, value: value * 2)
    torch.testing.assert_close(frozen(x), frozen.beta(frozen.alpha(x, x), x))
    hook.remove()
    with torch.autocast("cpu"):
        torch.testing.assert_close(frozen(x), frozen.beta(frozen.alpha(x, x), x))
    # A zero-row batch and an additional leading axis keep e3nn semantics.
    for val in (x[:0], x.unsqueeze(0)):
        torch.testing.assert_close(frozen(val), frozen.beta(frozen.alpha(val, val), val))
    next(m for m in frozen.modules() if isinstance(m, FrozenCubic)).weight.zero_()
    torch.testing.assert_close(frozen(x), frozen.beta(frozen.alpha(x, x), x))


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_freeze_recipe_cubic_energy_and_forces(fixed, device):
    spec = Path(__file__).parents[2] / "enerzyme/config/recipes/cluster_correlation.yaml"
    torch.manual_seed(867)
    model = build("recipe", *recipe_pipeline(spec)).to(device, torch.double).eval()

    def frame(seed, sizes):
        data = make_batch(random_molecules(seed, sizes), torch.double)
        return {k: v.to(device) if torch.is_tensor(v) else v for k, v in data.items()}

    data = frame(537, [4, 6])
    frozen = freeze_recipe(model, data if fixed else None)
    assert dict(frozen.blocks[0].fn.fixed_ops)["cubic"] == ("op_square", "op_third")
    assert not hasattr(model.blocks[0].fn, "fixed_ops")
    for batch in (data, frame(403, [5])):
        def run(net):
            out = net(dict(batch, Ra=batch["Ra"].detach().requires_grad_()))
            return out["E"], out["Fa"]
        actual, expected = run(frozen), run(model)
        torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
        assert actual[1].abs().max() > 0
