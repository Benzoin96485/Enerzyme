"""Gated angular transport, including split attention heads and packed fields."""
import pytest
import torch

from enerzyme.models.et.interaction import EquivariantMultiHeadAttention
from enerzyme.models.freecg.interaction import FreeCGInteraction
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.mp.ops import gated_vector
from enerzyme.models.mp.ops.gated_vector import gated_vector_message, gated_vector_sum
from enerzyme.models.visnet.interaction import ViSInteraction


def _inputs(components, heads, edges, device="cpu", dtype=torch.float64):
    n, width = 43, 33
    generator = torch.Generator(device=device).manual_seed(507)

    def rand(*shape):
        return torch.randn(shape, generator=generator, device=device, dtype=dtype, requires_grad=True)

    # Slice packed states, directions and gates, leaving gaps at row and head boundaries.
    vector = rand(n, components + 1, width)[:, 1:]
    direction = rand(edges, components + 1)[:, 1:]
    gates = rand(edges, heads, 3 * (width // heads)) if heads else rand(edges, 3 * width)
    _, gate, coeff = gates.chunk(3, -1)
    receiver, sender = torch.randint(n - 1, (2, edges), device=device, generator=generator)
    return vector, direction, coeff, gate, receiver, sender, n


def _reference(vector, direction, coeff, gate, receiver, sender, n):
    messages = vector[sender] * gate.flatten(1)[:, None] + direction[..., None] * coeff.flatten(1)[:, None]
    return messages, vector.new_zeros((n, *vector.shape[1:])).index_add_(0, receiver, messages)


@pytest.mark.parametrize("components,heads", [(8, 0), (3, 3), (5, 3)])
def test_transport_force_training(components, heads):
    args = _inputs(components, heads, 97)
    vector, direction, coeff, gate, receiver, sender, n = args
    messages, reference = _reference(*args)
    torch.testing.assert_close(gated_vector_message(vector, direction, coeff, gate, sender), messages)
    actual = gated_vector_sum(*args, training=True)
    torch.testing.assert_close(actual, reference)

    def derivatives(value):
        force, = torch.autograd.grad(value.square().sum(), direction, create_graph=True)
        return torch.autograd.grad(force.square().sum(), (vector, direction, coeff, gate))

    torch.testing.assert_close(derivatives(actual), derivatives(reference))
    # A receiver tile may have additional senders outside the output rows.
    small = (vector, direction, coeff, gate, receiver % 7, sender, 7)
    torch.testing.assert_close(gated_vector_sum(*small, training=False), _reference(*small)[1])
    empty = _inputs(components, heads, 0)
    out = gated_vector_sum(*empty, training=False)
    assert out.shape == (n, components, vector.shape[-1]) and not out.requires_grad
    assert not torch.count_nonzero(out)


def test_variable_neighbor_count_keeps_layout_specialization():
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops import _gated_vector_cuda as backend

    for operation in (backend._forward, backend._backward, backend._tangent):
        fixed = operation(torch.float64, 16)
        varying = operation(torch.float32, 16)
        assert operation(torch.float32, 1) is fixed
        assert operation(torch.float32, 17) is varying
        assert not fixed.do_not_specialize
        assert varying.do_not_specialize == ["num_edges"]


def test_transport_compiles_with_split_heads():
    args = _inputs(3, 3, 71)
    run = torch.compile(gated_vector_sum, backend="eager", fullgraph=True)
    with md_inference_kernels():
        out = run(*args, training=False)
    torch.testing.assert_close(out, _reference(*args)[1])


def test_small_split_fp32_gates_keep_the_native_path(monkeypatch):
    monkeypatch.setattr(gated_vector, "md_cuda_enabled", lambda _: True)
    monkeypatch.setattr(gated_vector, "_cuda_backend", lambda: lambda *fields: fields[0])
    vector = torch.zeros(1, 3, 128, dtype=torch.float32)
    for edges in (5010, 7454):
        gate = vector.new_zeros(edges, 8, 16)
        idx = torch.zeros(edges, dtype=torch.long)
        result = gated_vector_sum(vector, vector.new_zeros(edges, 3), gate, gate, idx, idx, 1, training=False)
        assert (result is vector) == (edges == 7454)


def test_custom_vector_messages_and_projection_hooks():
    layer = ViSInteraction(8, 2, "none", "none", False, True).eval()
    edge = torch.randn(4, 8)
    idx = torch.arange(4)
    args = (torch.randn(4, 8), torch.randn(4, 8, 8), edge, idx, idx, torch.ones(4), torch.randn(4, 8))
    seen = []
    with layer.s_proj.register_forward_hook(lambda *_: seen.append(True)):
        _, initial, _ = layer(*args)
        assert seen == [True]
        project = layer._vector_message
        layer._vector_message = lambda *fields: project(*fields) + 1
        _, updated, _ = layer(*args)
        assert seen == [True, True]
    torch.testing.assert_close(updated, initial + 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
@pytest.mark.parametrize("components,heads", [(3, 3), (8, 0)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fused_transport_derivatives(components, heads, dtype, monkeypatch):
    pytest.importorskip("triton")
    # Exercise uneven split heads without inflating the derivative fixture.
    monkeypatch.setattr(gated_vector, "MIN_FP32_HEAD_FEATURES", gated_vector.MIN_EDGE_FEATURES)
    args = _inputs(components, heads, 2053, "cuda", dtype)
    with md_inference_kernels():
        fused = gated_vector_sum(*args, training=False)
        native = gated_vector_sum(*args, training=True)
    assert type(fused.grad_fn).__name__ == "_GatedVectorSumBackward"
    assert type(native.grad_fn).__name__ != "_GatedVectorSumBackward"
    tolerance = dict(rtol=1e-4, atol=3e-5) if dtype == torch.float32 else dict(rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(fused, native, **tolerance)
    upstream = torch.randn_like(native)
    inputs = args[:4]
    first = torch.autograd.grad(fused, inputs, upstream, retain_graph=True)
    expected = torch.autograd.grad(native, inputs, upstream, create_graph=True)
    torch.testing.assert_close(first, expected, **tolerance)
    higher = torch.autograd.grad(fused, inputs, upstream, create_graph=True)
    probes = tuple(torch.randn_like(g) for g in higher)
    torch.testing.assert_close(torch.autograd.grad(higher, inputs, probes),
                               torch.autograd.grad(expected, inputs, probes), **tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_unfused_layouts():
    pytest.importorskip("triton")
    args = _inputs(8, 0, 2053, "cuda")
    vector, direction, coeff, gate, receiver, sender, n = args
    with md_inference_kernels():
        for fields in (
            _inputs(5, 0, 2053, "cuda"),
            (vector, direction, coeff, gate, receiver % 7, sender, 7),
            (vector, direction, coeff.T.contiguous().T, gate, receiver, sender, n),
        ):
            out = gated_vector_sum(*fields, training=False)
            assert type(out.grad_fn).__name__ != "_GatedVectorSumBackward"
            torch.testing.assert_close(out, _reference(*fields)[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
@pytest.mark.parametrize("model", ["et", "et_vector_cutoff", "visnet", "freecg"])
def test_attention_transport_dispatch(monkeypatch, model):
    pytest.importorskip("triton")
    torch.manual_seed(123)
    n, edges, width = 80, 2053, 32
    et = model.startswith("et")
    if et:
        layer = EquivariantMultiHeadAttention(width, 5, 4, "both", model == "et_vector_cutoff")
    else:
        args = (width, 4, "none", "none", False, True)
        layer = ViSInteraction(*args) if model == "visnet" else FreeCGInteraction(*args, num_groups=2)
    layer.double().cuda().eval().requires_grad_(False)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.float64, device="cuda", requires_grad=True)

    angular = 3 if et else 8
    scalar, vector = rand(n, width), rand(n, angular, width)
    edge, window, direction = rand(edges, 5 if et else width), rand(edges), rand(edges, angular)
    receiver, sender = torch.randint(n, (2, edges), device="cuda")
    fields = (receiver, sender, edge) if et else (edge, receiver, sender)
    backend = gated_vector._cuda_backend()
    calls = []

    def observe(*args):
        result = backend(*args)
        assert result is not None
        calls.append(args[2].shape)
        return result

    monkeypatch.setattr(gated_vector, "_cuda_backend", lambda: observe)

    def evaluate(enabled):
        with md_inference_kernels(enabled):
            dx, dv = layer(scalar, vector, *fields, window, direction)[:2]
        gradients = torch.autograd.grad(dx.sum() + dv.sum(), (scalar, vector, edge, window, direction))
        return (dx, dv, *gradients)

    torch.testing.assert_close(evaluate(True), evaluate(False), atol=1e-9, rtol=1e-9)
    assert calls == [(edges, 4, width // 4) if et else (edges, width)]
