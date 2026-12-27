"""Generated kernels may repeat at initialization, learned state must not."""

import pytest
import torch
from e3nn import o3
from e3nn.nn import Gate
from torch.nn import functional as F

from enerzyme.models.mp.equivariant.e3nn.construct import generated, reuse_e3nn_codegen


def _block():
    r = o3.Irreps("3x0e+3x2e")
    gate = generated(Gate, "3x0e", [F.silu], "3x0e", [torch.sigmoid], "3x2e")
    linear = generated(o3.Linear, r, gate.irreps_in, biases=True)
    tp = generated(o3.TensorProduct, r, r, r, [
        (0, 0, 0, "uvu", True), (1, 1, 1, "uvu", True),
    ])
    return torch.nn.ModuleList([linear, gate, tp])


def _result(block, x):
    linear, gate, tp = block
    y = tp(gate(linear(x)), x)
    return (y, *torch.autograd.grad(y.square().sum(), (x, *block.parameters())))


def test_repeated_e3nn_initialization_is_independent_and_rng_exact():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(311)
        expected = [_block(), _block()]
        after = torch.get_rng_state()
        torch.manual_seed(311)
        with reuse_e3nn_codegen():
            actual = [_block(), _block()]
        assert torch.equal(torch.get_rng_state(), after)
        x = torch.randn(4, 18, requires_grad=True)
        for a, b in zip(expected, actual):
            torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(_result(a, x), _result(b, x), rtol=0, atol=0)
        left, right = actual
        assert not set(left.modules()).intersection(right.modules())

        def pointers(m):
            return {p.untyped_storage().data_ptr() for p in m.state_dict().values() if p.numel()}

        assert pointers(left).isdisjoint(pointers(right))
        left.to(torch.float64 if x.dtype == torch.float32 else torch.float32)
        assert all(p.dtype == x.dtype for p in right.parameters())


def test_codegen_templates_do_not_capture_owner_edits_or_override_fx():
    import e3nn
    from torch.nn.modules import module
    from enerzyme.models._e3nn_codegen import traceable_e3nn_kernels

    def build():
        return generated(o3.Linear, "2x0e", "2x0e", biases=True)

    with reuse_e3nn_codegen(), torch.no_grad():
        first = build()
        first.bias.fill_(7)
        first.output_mask.zero_()
        second = build()
        assert not second.bias.any() and second.output_mask.all()
        defaults = e3nn.get_optimization_defaults()
        with traceable_e3nn_kernels():
            assert isinstance(build()._compiled_main, torch.fx.GraphModule)
        assert e3nn.get_optimization_defaults() == defaults
        observed = []
        with module.register_module_parameter_registration_hook(
            lambda owner, name, param: observed.append((owner, name))
        ):
            instrumented = build()
        assert (instrumented, "weight") in observed


def test_codegen_reuse_preserves_constructor_argument_types():
    # Python considers True == 1. e3nn also treats a list of instructions
    # differently from a list of tuples when appending a default path weight.
    with torch.random.fork_rng(devices=[]), reuse_e3nn_codegen():
        generated(o3.Linear, "0e", "0e", biases=True)
        with pytest.raises(TypeError):
            generated(o3.Linear, "0e", "0e", biases=1)
        path = (0, 0, 0, "uvu", True)
        generated(o3.TensorProduct, "0e", "0e", "0e", [path])
        with pytest.raises(TypeError):
            generated(o3.TensorProduct, "0e", "0e", "0e", [list(path)])
