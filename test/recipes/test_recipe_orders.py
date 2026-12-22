"""Contracts for independent SO(2) orders and S² sample layouts."""

import pytest
import torch

from enerzyme.models.mp.equivariant.s2.grid import SO3Grid
from enerzyme.models.mp.recipe import build_recipe, check_recipe, explain_rewrites


def _spec(ops, mmax=2):
    return dict(
        schema=2,
        channels=3,
        num_rbf=4,
        cutoff=5.0,
        edge_convention="receiver_i",
        vectors=False,
        sphere=dict(lmax=2, mmax=mmax, edge_sign=1),
        blocks={"update": dict(ops=ops, returns={"x": "x", "s": "out"})},
        schedule=["update"],
    )


_ROTATE = [["edges", "sender", "s"], ["local", "rotate", "edges"]]
_GRID = {"normalization": "integral"}


@pytest.mark.parametrize(
    "line, error",
    [
        (["bad", "zonal_seed", "rbf", "C"], "one scalar block per degree"),
        (["bad", "so2_linear", "local", {"width": "C", "scalar_gain": 0}], "scalar_gain"),
        (["bad", "so3_linear", "s", {"width": "C", "scalar_gain": True}], "scalar_gain"),
        (["bad", "radial_mlp", "rbf", {"widths": ["C"], "output_gain": -1}], "output_gain"),
        (["bad", "s2_grid", "s", dict(_GRID, rescale_by_mmax=True)], "rescale_by_mmax"),
        (["bad", "s2_grid", "s", dict(_GRID, table_dtype="half")], "table_dtype"),
        (["bad", "mul", "plain", "rescaled"], "identical grids"),
        (["bad", "mul", "plain", "precise"], "identical grids"),
    ],
)
def test_local_layout_and_initialization_contracts(line, error):
    ops = [
        *_ROTATE,
        ["plain", "s2_grid", "local", _GRID],
        ["rescaled", "s2_grid", "local", dict(_GRID, rescale_by_mmax=True)],
        ["precise", "s2_grid", "local", dict(_GRID, table_dtype="float64")],
        line,
    ]
    with pytest.raises(ValueError, match=error):
        check_recipe(_spec(ops, 1))


@pytest.mark.parametrize("norm", ["component", "integral"])
@pytest.mark.parametrize("mmax,rescale", [(0, False), (1, True), (2, False)])
def test_precise_pair_matches_independently_built_double_quadrature(norm, mmax, rescale):
    options = dict(normalization=norm, resolution=[10, 2*mmax+1], rescale_by_mmax=rescale)
    spec = _spec([*_ROTATE, ["grid", "s2_grid", "local", dict(options, table_dtype="float64")],
                  ["projected", "s2_project", "grid"], ["world", "rotate_inv", "projected"],
                  ["out", "sum_receiver", "world"]], mmax)
    default = torch.get_default_dtype()
    fn = build_recipe(spec, optimize=False).blocks[0].fn
    assert torch.get_default_dtype() == default
    assert fn.op_grid.matrix.dtype == fn.op_projected.matrix.dtype == torch.float64
    # e3nn's reference quadrature performs some work in the default dtype.
    try:
        torch.set_default_dtype(torch.float64)
        ref = SO3Grid(2, mmax, normalization=norm, resolution_list=options["resolution"],
                      use_m_primary=True, rescale_by_mmax=rescale)
    finally:
        torch.set_default_dtype(default)
    torch.testing.assert_close(fn.op_grid.matrix, ref.to_grid_mat, rtol=1e-13, atol=1e-14)
    torch.testing.assert_close(fn.op_projected.matrix, ref.from_grid_mat, rtol=1e-13, atol=1e-14)
    if not rescale:
        identity = fn.op_projected.matrix @ fn.op_grid.matrix
        torch.testing.assert_close(identity, torch.eye(len(identity), dtype=torch.double), rtol=0, atol=1e-14)
    assert not any("matrix" in key for key in fn.state_dict())


def test_shared_zonal_seed_cannot_be_eliminated():
    ops = [
        ["rb", "linear", "rbf", "3C"],
        ["local", "zonal_seed", "rb", "C"],
        ["left", "rotate_inv", "local"],
        ["right", "rotate_transpose", "local"],
        ["both", "add", "left", "right"],
        ["out", "sum_receiver", "both"],
    ]
    assert not explain_rewrites(build_recipe(_spec(ops, 1)), algebra=True)["candidates"]
    with pytest.raises(ValueError, match="window_input"):
        check_recipe(dict(_spec(ops), window_input="arbitrary"))


@pytest.mark.parametrize("mmax", [0, 1, 2])
@pytest.mark.parametrize("edges", [0, 7])
def test_split_merge_roundtrip_on_arbitrary_local_coefficients(mmax, edges):
    names = [f"m{m}" for m in range(mmax + 1)]
    ops = [
        *_ROTATE,
        [names, "so2_split", "local"],
        ["all_m", "so2_merge", *names],
        ["global_m", "rotate_transpose", "all_m"],
        ["out", "index_add_receiver", "global_m"],
    ]
    spec = _spec(ops, mmax)
    program = check_recipe(spec)[1]["update"]
    assert program.ports["m0"].shape == (9,)
    for m in range(1, mmax + 1):
        assert program.ports[f"m{m}"].shape == (2, (3 - m) * 3)
    # Non-orthogonal rows exercise every signed order, independent of the
    # scalar initialization of s. No scaled inverse matrix is supplied.
    fn = build_recipe(spec).blocks[0].fn
    rng = torch.Generator().manual_seed(12)
    local = program.sphere.local_size
    rotations = torch.randn(edges, local, 9, generator=rng, dtype=torch.double, requires_grad=True)
    features = torch.randn(4, 9, 3, generator=rng, dtype=torch.double, requires_grad=True)
    i, j = torch.randint(4, (2, edges), generator=rng)
    inputs = {node.name: None for node in fn.graph.nodes if node.op == "placeholder"}
    inputs.update(extra=(features,), i=i, j=j, n=4, ne=edges, wigner=rotations)
    _, actual = fn(**inputs)
    ref = rotations.transpose(1, 2) @ (rotations @ features[j])
    expected = torch.zeros_like(features).index_add_(0, i, ref)
    torch.testing.assert_close(actual, expected)
    measured = torch.autograd.grad(actual.square().sum(), (features, rotations))
    reference = torch.autograd.grad(expected.square().sum(), (features, rotations))
    torch.testing.assert_close(measured, reference)


def test_pure_zonal_messages_can_start_from_radial_features():
    spec = _spec(
        [
            ["mode", "linear", "rbf", "3C"],
            ["local", "so2_merge", "mode"],
            ["world", "rotate_transpose", "local"],
            ["out", "index_add_receiver", "world"],
        ],
        mmax=0,
    )
    net = build_recipe(spec).double()
    assert net.blocks[0].frame is not None
    vec = torch.tensor([[0.3, 0.4, 0.2]], dtype=torch.double, requires_grad=True)
    outputs = net.get_output(
        atom_embedding=vec.new_zeros(2, 3),
        idx_i_sr=torch.tensor([1]),
        idx_j_sr=torch.tensor([0]),
        vij_sr=vec,
        Dij_sr=vec.norm(dim=-1),
        rbf=vec.new_ones(1, 4),
    )
    values = outputs["atom_sphere_feature"]
    assert not values[0].count_nonzero() and values[1, 1:].norm() > 0
    assert torch.isfinite(torch.autograd.grad(values.sum(), vec)[0]).all()


@pytest.mark.parametrize("normalization", ["component", "integral"])
def test_grid_width_and_custom_resolution(normalization):
    options = dict(normalization=normalization, resolution=[8, 9])
    spec = _spec(
        [
            ["samples", "s2_grid", "s", options],
            ["wide", "linear", "samples", "2C"],
            ["act", "silu", "wide"],
            ["reduced", "linear_no_bias", "act", "C"],
            ["out", "s2_project", "reduced"],
        ]
    )
    ports = check_recipe(spec)[1]["update"].ports
    assert ports["act"].shape == (72, 6) and ports["out"].shape == (9, 3)
    fn = build_recipe(spec).double().blocks[0].fn
    grid = SO3Grid(2, 2, normalization=normalization, resolution_list=[8, 9]).double()
    samples = torch.randn(5, 9, 3, dtype=torch.double)
    torch.testing.assert_close(fn.op_samples(samples), grid.to_grid(samples))
    torch.testing.assert_close(fn.op_out(fn.op_samples(samples)), grid.from_grid(grid.to_grid(samples)))
    assert not any("matrix" in key for key in fn.state_dict())


@pytest.mark.parametrize(
    "op, error",
    [
        (["bad", "sphere_seed", "s"], "requires scalar"),
        (["bad", "so2_split", "local"], "needs 3 output"),
        (["bad", "so2_split", "edges"], "edge-local orders"),
        (["bad", "so2_merge", "zero", "one"], "operand count"),
        (["bad", "so2_merge", "zero", "two", "one"], "common channel"),
        (["bad", "so2_complex", "one", "two"], "matching nonzero"),
        (["bad", "so2_complex", "zero", "zero"], "matching nonzero"),
        (["bad", "linear", "one", "C"], "bias requires"),
        (["bad", "silu", "two"], "needs 0e"),
        (["bad", "dot", "one", "one"], "single irrep"),
        (["bad", "sum_receiver", "one"], "edge-local orders"),
        (["bad", "index_add_receiver", "local"], "global edge"),
        (["bad", "sum_receiver", "grid"], "edge-local orders"),
        (["bad", "index_add_receiver", "grid"], "global edge"),
        (["bad", "rotate_transpose", "grid"], "edge-local orders"),
        (["bad", "s2_project", "local"], "grid samples"),
        (["bad", "s2_grid", "x", _GRID], "global or local"),
        (["bad", "s2_grid", "local", {"normalization": "unknown"}], "normalization"),
        (["bad", "s2_grid", "s", dict(_GRID, resolution=[7, 7])], "even latitude"),
        (["bad", "s2_grid", "s", dict(_GRID, resolution=[6, 4])], "longitude"),
        (["bad", "concat", "global_grid", "grid"], "identical irreps"),
        (["bad", "add", "grid", "component"], "identical ports"),
    ],
)
def test_order_and_grid_type_errors(op, error):
    spec = _spec(
        [
            *_ROTATE,
            [["zero", "one", "two"], "so2_split", "local"],
            ["grid", "s2_grid", "local", _GRID],
            ["global_grid", "s2_grid", "edges", _GRID],
            ["component", "s2_grid", "local", {"normalization": "component"}],
            op,
        ]
    )
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)


def test_projectors_must_be_private_to_move_concat():
    pairs = [
        ["left", "s2_grid", "s", _GRID],
        ["right", "s2_grid", "s", _GRID],
        ["both", "concat", "left", "right"],
        ["mix", "linear_no_bias", "both", "C"],
    ]

    def candidates(*suffix):
        net = build_recipe(_spec([*pairs, *suffix]))
        return explain_rewrites(net, algebra=True)["candidates"]

    assert [c["operations"] for c in candidates(["out", "s2_project", "mix"])] == [["grid_after_concat"]]
    assert not candidates(["residual", "add", "left", "mix"], ["out", "s2_project", "residual"])
