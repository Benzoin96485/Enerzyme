"""Compare the recoupled product to a direct sum over relative displacements."""

from io import BytesIO

import pytest
import torch
from e3nn import o3

from enerzyme.models.e2former.wigner6j import E2TensorProductArbitraryOrder
from enerzyme.models.mp.recipe.ir import Port, Program, Sphere
from enerzyme.models.mp.recipe.lower import lower
from enerzyme.models.mp.recipe.v2 import instruction


def _program(order, width="C", incoming=4, heads=2, fragments=False, **overrides):
    sphere = Sphere(2, 1, 1)
    domain = "fragment_neighbor" if fragments else "neighbor"
    source = "fragment" if fragments else "node"
    ports = dict(
        receiver=Port("node", "1o", 1),
        source=Port(source, "1o", 1),
        values=Port(source, "sphere", incoming, sphere.global_size),
        weights=Port(domain, "0e", heads),
        index=Port(domain, "index", 1),
    )
    ports.update(overrides)
    names = tuple(ports)
    options = dict(order=order, width=width)
    op = instruction(
        ["out"], "wigner_sum", [*names, options], ports, incoming, sphere, None
    )
    return Program(ports, [op], ("out",), None, sphere, names)


def _lower(program):
    fn = lower(program, program.fixed_inputs, optimize=True).double()
    return fn, {node.name: None for node in fn.graph.nodes if node.op == "placeholder"}


def _grads(output, inputs, weight):
    variables = (*inputs, weight)
    gradient = torch.autograd.grad(output.square().mean(), variables, create_graph=True)
    mixed = torch.autograd.grad(
        gradient[0].square().sum(), variables, retain_graph=True
    )
    return gradient, mixed


@pytest.mark.parametrize(
    "order,fragments,heads,width", [(1, False, 4, "C"), (2, True, 2, "2C")]
)
def test_sparse_recoupling_matches_direct_dense_tensor_product(
    order, fragments, heads, width
):
    torch.manual_seed(415)
    p = _program(order, width, heads=heads, fragments=fragments)
    outgoing = 8 if width == "2C" else 4
    assert p.ports["out"] == Port("node", "sphere", outgoing, 9)
    fn, kwargs = _lower(p)

    def layout(c):
        return o3.Irreps([(c, (degree, 1)) for degree in range(3)])

    native = E2TensorProductArbitraryOrder(
        layout(4), layout(outgoing), heads, order
    ).double()
    fn.op_out.load_state_dict(native.state_dict(), strict=True)
    n, m, k = 4, 3 if fragments else 4, 5
    inputs = [
        torch.randn(*shape, dtype=torch.double, requires_grad=True)
        for shape in [(n, 3), (m, 3), (m, 9, 4), (n, k, heads)]
    ]
    pos, src, values, logits = inputs
    index = torch.randint(m, (n, k))
    # Multiple slots may reference one source. The last row has no neighbors.
    weights = logits * (torch.arange(n) < n - 1)[:, None, None]
    kwargs["extra"] = (
        pos[..., None],
        src[..., None],
        values,
        weights.flatten(0, 1),
        index.flatten(),
    )
    (actual,) = fn(**kwargs)
    assert actual[-1].count_nonzero() == 0
    sparse = native(pos, src, None, values, weights, index)
    torch.testing.assert_close(actual, sparse)
    computed = _grads(actual, inputs, fn.op_out.tensor_product_tp_component_1.weight)
    torch.testing.assert_close(
        computed, _grads(sparse, inputs, native.tensor_product_tp_component_1.weight)
    )
    dense = weights.new_zeros(n, m, heads).scatter_add(
        1, index.unsqueeze(-1).expand_as(weights), weights
    )
    expected = native.vanilla_forward(pos, src, None, values, dense)
    # The cached 3j and 6j constants are generated at the default precision.
    torch.testing.assert_close(actual, expected, rtol=5e-6, atol=5e-6)
    reference = _grads(expected, inputs, native.tensor_product_tp_component_1.weight)
    torch.testing.assert_close(computed, reference, rtol=2e-5, atol=2e-5)


def test_single_channel_compile_serialization_and_empty_rows():
    fn, kwargs = _lower(_program(1, incoming=1, heads=1))
    data = BytesIO()
    torch.save(fn, data)
    data.seek(0)
    restored = torch.load(data, weights_only=False)
    restored.load_state_dict(fn.state_dict(), strict=True)
    pos = torch.randn(3, 3, 1, dtype=torch.double)
    values = torch.randn(3, 9, 1, dtype=torch.double)
    weights = torch.randn(6, 1, dtype=torch.double)
    index = torch.tensor([2, 1, 0, 0, 0, 1])
    kwargs["extra"] = (pos, pos, values, weights, index)
    expected = fn(**kwargs)
    torch.testing.assert_close(restored(**kwargs), expected)
    compiled = torch.compile(fn, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(**kwargs), expected)
    kwargs["extra"] = (pos, pos[:0], values[:0], weights[:0], index[:0])
    (empty,) = fn(**kwargs)
    torch.testing.assert_close(empty, torch.zeros_like(values))


@pytest.mark.parametrize(
    "options",
    [
        {"order": True},
        {"order": 0},
        {"order": 3},
        {"width": 0},
        {"heads": 3},
        {"receiver": Port("node", "1e", 1)},
        {"source": Port("fragment", "1o", 1)},
        {"values": Port("node", "sphere", 4, 4)},
        {"weights": Port("neighbor", "1o", 2)},
        {"index": Port("fragment_neighbor", "index", 1)},
        {"index": Port("neighbor", "mask", 1)},
    ],
)
def test_wigner_sum_rejects_wrong_domains_layouts_and_options(options):
    with pytest.raises(ValueError):
        _program(**{"order": 1, **options})
