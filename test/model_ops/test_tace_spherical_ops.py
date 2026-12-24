"""Spherical TACE op smoke tests."""

import pytest
import torch
from e3nn import o3

from enerzyme.models.mp.equivariant.e3nn import (
    O3ScatterTensorProduct,
    UUUTensorProduct,
    generate_paths,
    to_possible_tp_irreps,
)
from enerzyme.models.tace.interaction import CgtpACE


def test_generate_paths_uvu_and_uuu():
    ir_in = o3.Irreps("2x0e+2x1o")
    ir_sh = o3.Irreps.spherical_harmonics(1)
    ir_out = to_possible_tp_irreps(ir_in, ir_sh, parity=False, lmax=1)
    paths, actual = generate_paths(ir_out, ir_in, ir_sh, e3nn_mode="uvu")
    assert len(paths) > 0
    assert actual.dim > 0

    # Within-block out-multiplicity is ignored (mul discarded in the ir_out loop).
    paths_mul, actual_mul = generate_paths(
        (ir_out * 2).regroup(), ir_in, ir_sh, e3nn_mode="uvu"
    )
    assert paths_mul == paths
    assert str(actual_mul) == str(actual)

    # Unregrouped repeated blocks are visited separately — a common footgun.
    paths_dup, _ = generate_paths(ir_out * 2, ir_in, ir_sh, e3nn_mode="uvu")
    assert len(paths_dup) == 2 * len(paths)

    paths_uuu, actual_uuu = generate_paths(
        ir_out, ir_in, ir_in, e3nn_mode="uuu", identical_inputs=True
    )
    assert len(paths_uuu) > 0
    assert actual_uuu.dim > 0


def test_o3_scatter_tp_shapes():
    n, e = 5, 8
    ir_in = o3.Irreps("4x0e")
    ir_sh = o3.Irreps.spherical_harmonics(1)
    ir_out = (to_possible_tp_irreps(ir_in, ir_sh, False, 1) * 4).regroup()
    tp = O3ScatterTensorProduct(ir_in, ir_sh, ir_out)
    x = torch.randn(n, ir_in.dim)
    y = torch.randn(e, ir_sh.dim)
    w = torch.randn(e, tp.weight_numel)
    edge_index = torch.stack(
        [torch.randint(0, n, (e,)), torch.randint(0, n, (e,))], dim=0
    )
    out = tp(x, y, w, edge_index)
    assert out.shape == (n, tp.irreps_out.dim)


def test_uuu_and_cgtpace_forward():
    ir = o3.Irreps("4x0e+4x1o")
    target = o3.Irreps("1x0e+1x1o")
    uuu = UUUTensorProduct(ir, ir, (target * 4).regroup(), identical_inputs=True)
    x = torch.randn(3, ir.dim)
    y = uuu(x, x)
    assert y.shape[0] == 3
    ace = CgtpACE(
        layer=0,
        num_layers=1,
        num_elements=5,
        num_channel=4,
        Lmax=1,
        lmax=1,
        irreps_in=ir,
        correlation=2,
        target_irreps=target,
        parity=False,
    )
    attrs = torch.nn.functional.one_hot(torch.tensor([1, 2, 1]), num_classes=5).float()
    out = ace(x, attrs, sc=None)
    assert out.shape == (3, ace.irreps_out.dim)

@pytest.mark.parametrize("apply_cutoff", [False, True])
def test_tace_edge_tiles_preserve_density_and_input_gradients(monkeypatch, apply_cutoff):
    from enerzyme.models.tace import interaction

    torch.manual_seed(31)
    layer = interaction.CgtpInteraction(
        layer=0, num_layers=1, num_elements=2, num_channel=3, Lmax=1, lmax=1,
        irreps_in=o3.Irreps("3x0e+3x1o"), edge_feats_channel=4,
        avg_num_neighbors=2.0, radial_mlp=[5], scatter_norm="density",
    ).eval().double().requires_grad_(False)
    # Unsorted, repeated edges, one isolated atom and a receiver spanning tiles.
    edges = torch.tensor([[1, 0, 2, 0, 2, 1], [2, 1, 1, 1, 0, 0]])
    nodes = torch.randn(4, 12, dtype=torch.double, requires_grad=True)
    elements = torch.eye(2, dtype=torch.double).repeat(2, 1)
    basis = torch.randn(6, 4, dtype=torch.double, requires_grad=True)
    directions = torch.randn_like(basis, requires_grad=True)
    window = torch.rand(6, 1, dtype=torch.double, requires_grad=True) if apply_cutoff else None
    inputs = (nodes, basis, directions) + ((window,) if apply_cutoff else ())

    def forward():
        return layer(nodes, elements, basis, directions, edges, window)[0]

    native = forward()
    upstream = torch.randn_like(native)
    expected = torch.autograd.grad(native, inputs, upstream)
    monkeypatch.setattr(interaction, "md_cuda_enabled", lambda _: True)
    assert layer._edge_tile_size(nodes, 1 << 30) > 0
    with layer.rejector.register_forward_hook(lambda *_: None):
        assert layer._edge_tile_size(nodes, 1 << 30) == 0
    monkeypatch.setattr(layer, "_edge_tile_size", lambda *args: 2)
    tiled = forward()
    torch.testing.assert_close(tiled, native)
    for actual, reference in zip(torch.autograd.grad(tiled, inputs, upstream), expected):
        torch.testing.assert_close(actual, reference)
