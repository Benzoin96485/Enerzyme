"""Degree mixing in a retained edge-frame basis, with native checkpoint layouts."""

import pytest
import torch

from enerzyme.models.mp.equivariant.rotation.fused import SO3RotationFused
from enerzyme.models.mp.equivariant.rotation.so3_rotation import init_edge_rot_mat
from enerzyme.models.mp.equivariant.so2.coefficient_mapping import CoefficientMapping, reorder_embedding
from enerzyme.models.mp.equivariant.so2.conv import SO2Block
from enerzyme.models.mp.equivariant.so2.ops import SO2_Convolution, SO2Linear, uvSO2Linear
from enerzyme.models.mp.equivariant.so2.program import OrderLayout, OrderLinear
from enerzyme.models.mp.equivariant.sph.embedding import SO3_Embedding


def _embedding(x, lmax, mmax):
    sphere = SO3_Embedding(0, [lmax], x.shape[-1], x.device, x.dtype)
    sphere.set_embedding(x)
    sphere.set_lmax_mmax([lmax], [mmax])
    return sphere


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_multiresolution_mapping_with_checkpoint_and_autocast(device):
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(17)
    degrees, orders = [3, 2], [1, 2]
    mapping = CoefficientMapping(degrees, orders, torch.device("cpu")).to(torch.device(device))
    # Construct the reference independently by degree-major signed masks.
    groups = [mapping.complex_idx(m) for m in range(3)]
    expected = torch.cat([index for pair in groups for index in pair])
    assert torch.equal(mapping.order_index, expected)
    assert mapping.order_sizes == tuple(len(pair[0]) for pair in groups)
    assert torch.equal(mapping.to_m, torch.eye(len(expected), device=device)[expected])
    x = torch.randn(7, len(expected), 5, device=device, requires_grad=True)
    probe = torch.randn_like(x)

    def run(value, indexed=True):
        s = SO3_Embedding(0, degrees, 5, value.device, value.dtype)
        s.set_embedding(value)
        if indexed:
            reorder_embedding(s, mapping, to_degree=False)
        else:
            s._m_primary(mapping)
        y = s.embedding
        s.set_embedding(y * y)
        if indexed:
            reorder_embedding(s, mapping, to_degree=True)
        else:
            s._l_primary(mapping)
        return y, s.embedding

    for enabled in (False, True):
        with torch.autocast(device, enabled=enabled):
            direct = checkpoint(run, x, use_reentrant=False)
            dense = run(x, False)
        torch.testing.assert_close(direct, dense)
        grads = [torch.autograd.grad(pair[1], x, probe)[0] for pair in (direct, dense)]
        torch.testing.assert_close(*grads)
    # A module serialized before introducing the indices still runs.
    del mapping.order_index, mapping.degree_index
    torch.testing.assert_close(run(x), run(x, False))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("lmax,mmax,extra,edges", [
    (0, 0, None, 4), (2, 0, 3, 7), (3, 2, 5, 9), (3, 3, 0, 5), (4, 1, None, 0), (4, 3, 2, 0),
])
def test_v3_checkpoint_values_and_mixed_derivatives(lmax, mmax, extra, edges, device):
    torch.manual_seed(695)
    native = SO2Linear(3, 5, lmax, mmax, extra, optimize=False).double().to(device)
    layer = OrderLinear(3, 5, lmax, mmax, extra).double().to(device)
    layer.load_state_dict(native.state_dict(), strict=True)
    native.load_state_dict(layer.state_dict(), strict=True)
    assert tuple(layer.named_parameters())[0][0] == "fc_m0.weight"
    count = sum(2 * min(degree, mmax) + 1 for degree in range(lmax + 1))
    # The channel dimension need not be contiguous.
    x = torch.randn(edges, count, 6, dtype=torch.float64, device=device)[..., ::2].requires_grad_()

    def run(op):
        out = op(x)
        values = (out,) if extra is None else out
        assert values[0].shape == (edges, count, 5)
        if extra is not None:
            assert values[1].shape == (edges, extra)
        loss = sum(y.square().sum() for y in values)
        params = tuple(op.parameters())
        grads = torch.autograd.grad(loss, (x, *params), create_graph=True)
        mixed = torch.autograd.grad(grads[0].square().sum(), params)
        return values, grads, mixed

    torch.testing.assert_close(run(layer), run(native), rtol=1e-12, atol=1e-12)


def test_v2_extra_and_truncated_degree_order():
    torch.manual_seed(98)
    layout = OrderLayout(4, 2)
    mapping = CoefficientMapping([4], [2], torch.device("cpu"))
    assert layout.order_sizes == mapping.order_sizes
    assert layout.block_sizes == (5, 8, 6)
    assert torch.equal(layout.order_index, mapping.to_m.argmax(1))
    layer = OrderLinear(3, 5, 4, 2, 7).double()
    v2 = SO2_Convolution(3, 5, [4], [2], mapping, extra_m0_output_channels=7).double()
    v2.load_state_dict({k.replace("so2_m_linear", "so2_m_conv"): v for k, v in layer.state_dict().items()})
    x = torch.randn(8, layout.num_coefficients, 3, dtype=torch.double, requires_grad=True)
    out, extra = v2(_embedding(x, 4, 2), torch.zeros(8, 1))
    y, scalars = layer(layout.to_order(x))
    actual = layout.to_degree(y), scalars
    expected = out.embedding, extra
    torch.testing.assert_close(actual, expected)
    probes = tuple(torch.randn_like(v) for v in actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, *layer.parameters()), probes),
        torch.autograd.grad(expected, (x, *v2.parameters()), probes),
    )


def test_escn_factorized_maps_and_uv_pair():
    # Fix the eSCN invariant filters to one. Its real and imaginary weights
    # are then products of the two linears around each filter.
    torch.manual_seed(15)
    mapping = CoefficientMapping([3], [2], torch.device("cpu"))
    escn = SO2Block(3, 8, 4, [3], [2], torch.nn.Identity()).double()
    layer = OrderLinear(3, 3, 3, 2).double()
    uv = uvSO2Linear(2, 3, 3, 3, weight_type="w1_w2").double()
    with torch.no_grad():
        escn.fc1_dist0.weight.zero_()
        escn.fc1_dist0.bias.fill_(1)
        layer.fc_m0.weight.copy_(escn.fc2_m0.weight @ escn.fc1_m0.weight)
        layer.fc_m0.bias.zero_()
        uv.m0_rlinear.load_state_dict(layer.fc_m0.state_dict())
        for order, direct, other in zip(escn.so2_conv, layer.so2_m_linear, uv.ms_clinear):
            order.fc1_dist.weight.zero_()
            order.fc1_dist.bias.fill_(1)
            direct.fc.weight.copy_(torch.cat((
                order.fc2_r.weight @ order.fc1_r.weight, order.fc2_i.weight @ order.fc1_i.weight,
            )))
            other.fc.load_state_dict(direct.fc.state_dict())
    x = torch.randn(7, layer.layout.num_coefficients, 3, dtype=torch.double, requires_grad=True)
    reference = escn(_embedding(x, 3, 2), x.new_zeros(7, 4), mapping).embedding
    ordered = layer.layout.to_order(x)
    result = layer(ordered)
    torch.testing.assert_close(uv(ordered), result)
    observed = layer.layout.to_degree(result)
    torch.testing.assert_close(observed, reference)
    probe = torch.randn_like(x)
    torch.testing.assert_close(torch.autograd.grad(observed, x, probe), torch.autograd.grad(reference, x, probe))


def test_edge_frame_gauge_with_mmax_truncation():
    from e3nn import o3

    torch.manual_seed(82)
    layer = OrderLinear(4, 5, 3, 2, 6).double()
    rotation = SO3RotationFused(3, 2).double()
    x = torch.randn(7, 16, 4, dtype=torch.double, requires_grad=True)
    edge = torch.randn(7, 3, dtype=torch.double, requires_grad=True)
    frame = init_edge_rot_mat(edge)
    angles = torch.randn(7, dtype=torch.double, requires_grad=True)

    def evaluate(basis):
        transform = rotation.for_edges(basis)
        local, scalars = layer(transform.rotate(x))
        return transform.rotate_inv(local), scalars

    plain = evaluate(frame)
    tilted = evaluate(o3.matrix_y(angles) @ frame)
    torch.testing.assert_close(tilted, plain, rtol=1e-11, atol=1e-11)
    probes = tuple(torch.randn_like(y) for y in plain)
    grads = torch.autograd.grad(tilted, (x, edge, angles), probes, retain_graph=True)
    torch.testing.assert_close(grads[:2], torch.autograd.grad(plain, (x, edge), probes), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(grads[2], torch.zeros_like(angles), rtol=0, atol=1e-10)


def test_layout_validation_and_dynamic_compilation():
    with pytest.raises(ValueError, match="mmax"):
        OrderLayout(1, 2)
    layer = OrderLinear(3, 5, 2, 1, 4)
    with pytest.raises(ValueError, match="order-major"):
        layer(torch.randn(2, 9, 3))
    compiled = torch.compile(layer, dynamic=True, backend="eager", fullgraph=True)
    for n in (5, 8, 0):
        x = torch.randn(n, 7, 3)
        torch.testing.assert_close(compiled(x), layer(x))
