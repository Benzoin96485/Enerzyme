"""Spherical invariants and separated S² feed-forward layers in schema 2."""

import pytest
import torch
from torch import nn

from enerzyme.models.e2former.interaction import _S2FeedForward
from enerzyme.models.e2former.so3_ops import SO3Linear2Scalar
from enerzyme.models.mp.equivariant import DegreeBilinear, build_so3_grid_table, get_normalization_layer
from enerzyme.models.mp.recipe import build_recipe, check_recipe


def _spec(norm="rms_norm_sh", lmax=2, fragments=False):
    ops = [
        ["norm", "sphere_norm", "s", norm],
        ["bilinear", "degree_bilinear", "norm", 3],
        ["hidden", "linear", "bilinear", dict(width="C", init="torch")],
        ["ln", "layer_norm", "hidden"],
        ["squashed", "silu", "ln"],
        ["query", "linear", "squashed", dict(width="C", init="torch")],
        ["pre", "sphere_norm", "s", norm],
        ["scalar", "degree", "pre", 0],
        ["gate", "linear", "scalar", dict(width="2C", init="torch")],
        ["activated", "silu", "gate"],
        ["up", "so3_linear", "pre", "2C"],
        ["grid", "s2_grid", "up", dict(normalization="component")],
        ["pointwise", "silu", "grid"],
        ["coeff", "s2_project", "pointwise"],
        ["separated", "replace_scalar", "coeff", "activated"],
        ["down", "so3_linear", "separated", "C"],
        ["updated", "add", "s", "down"],
    ]
    spec = dict(
        schema=2,
        channels=6,
        num_rbf=5,
        cutoff=6.0,
        vectors=False,
        edge_convention="receiver_i",
        sphere=dict(lmax=lmax, mmax=1, edge_sign=1),
        blocks=dict(update=dict(ops=ops, returns=dict(x="query", s="updated"))),
        schedule=["update"],
    )
    if fragments:
        spec["fragments"] = dict(mode="precomputed", center="geometric", min_nodes=3, seed=4, cutoff=9.0)
        ops[1:2] = [
            ["pooled", "fragment_mean", "norm"],
            ["bilinear", "degree_bilinear", "pooled", 3],
        ]
        ops.extend(
            [
                ["messages", "fragment_sender", "query"],
                ["delta", "sum_fragment_edges", "messages"],
                ["combined", "fragment_residual", "x", "delta"],
            ]
        )
        spec["blocks"]["update"]["returns"]["x"] = "combined"
    return spec


def _match(native, fn):
    norm, query, pre, ff = native
    pairs = []
    for ref, actual in (
        (norm, fn.op_norm),
        (query, fn.op_bilinear),
        (query.final_linear[0], fn.op_hidden),
        (query.final_linear[1], fn.op_ln),
        (query.final_linear[3], fn.op_query),
        (pre, fn.op_pre),
        (ff.ffn.gating_linear, fn.op_gate),
        (ff.ffn.so3_linear_1, fn.op_up),
        (ff.ffn.so3_linear_2, fn.op_down),
    ):
        # The native wrapper stores SO(3) biases as vectors.
        state = ref.state_dict()
        actual.load_state_dict({k: state[k].reshape_as(v) for k, v in actual.state_dict().items()})
        pairs.extend((ref.get_parameter(k), p) for k, p in actual.named_parameters())
    assert set(native.parameters()) == {p for p, _ in pairs}
    assert set(fn.parameters()) == {p for _, p in pairs}
    return tuple(zip(*pairs))


@pytest.mark.parametrize(
    "norm,lmax,fragment_edges",
    [
        ("layer_norm", 1, None),
        ("rms_norm_sh", 2, None),
        ("layer_norm_sh", 3, None),
        ("rms_norm_sh", 2, 4),
        ("rms_norm_sh", 2, 0),
    ],
)
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_query_and_feed_forward_derivatives(norm, lmax, fragment_edges, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(749)
        grid = build_so3_grid_table(lmax, rescale_by_mmax=True)
        native = (
            nn.ModuleList(
                [
                    get_normalization_layer(norm, lmax, 6),
                    SO3Linear2Scalar(6, 6, lmax),
                    get_normalization_layer(norm, lmax, 6),
                    _S2FeedForward(6, 12, lmax, grid),
                ]
            )
            .double()
            .to(device)
        )
        model = build_recipe(_spec(norm, lmax, fragment_edges is not None)).double().to(device)
        fn = model.blocks[0].fn
        source, target = _match(native, fn)
        x = torch.randn(5, (lmax + 1) ** 2, 6, dtype=torch.double).to(device).requires_grad_()
    norm1, query, norm2, ff = native
    fields = {node.name: None for node in fn.graph.nodes if node.op == "placeholder"}
    fields.update(n=len(x), x=x[:, 0], extra=(x,))
    if fragment_edges is None:
        scalar = query(norm1(x))
    else:
        membership = torch.tensor([0, 0, 0, 1, 1], device=device)
        groups = torch.tensor([1, 1, 0, 0], device=device)[:fragment_edges]
        atoms = torch.tensor([0, 2, 3, 4], device=device)[:fragment_edges]
        fields["extra"] = (x, membership, groups, atoms)
        scalar = x[:, 0]
        if fragment_edges:
            y = norm1(x)
            key = query(torch.stack([y[:3].mean(0), y[3:].mean(0)]))
            scalar = scalar.index_add(0, atoms, key[groups])
    expected = scalar, x + ff(norm2(x))
    actual = fn(**fields)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)

    def derivatives(outputs, params):
        loss = sum(t.square().mean() for t in outputs)
        first = torch.autograd.grad(loss, x, create_graph=True)[0]
        grads = torch.autograd.grad(first.sin().square().sum(), (x, *params), allow_unused=True)
        return first, tuple(None if g is None else g.flatten() for g in grads)

    torch.testing.assert_close(derivatives(actual, target), derivatives(expected, source), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("lmax,rows,width", [(1, 0, 4), (2, 3, 128), (3, 5, 7)])
def test_degree_bilinear_against_independent_projections(lmax, rows, width):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(324)
        layer = DegreeBilinear(width, width, lmax).double()
        with torch.no_grad():
            layer.bias.normal_()
        x = torch.randn(2, rows, width, (lmax + 1) ** 2, dtype=torch.double).transpose(-1, -2)
    expected = []
    for ell, (left, right) in enumerate(zip(layer.weight, layer.weight2)):
        part = x[..., ell**2 : (ell + 1) ** 2, :]
        a = nn.functional.linear(part, left)
        if ell == 0:
            a = a + layer.bias
        expected.append((a * nn.functional.linear(part, right)).sum(-2))
    torch.testing.assert_close(layer(x), torch.cat(expected, dim=-1))


@pytest.mark.parametrize(
    "operation, error",
    [
        (["bad", "sphere_norm", "s", "unknown"], "sphere_norm needs"),
        (["bad", "sphere_norm", "x", "layer_norm"], "global sphere"),
        (["bad", "degree_bilinear", "x", "C"], "global sphere"),
        (["bad", "degree_bilinear", "s", 0], "channel width"),
        (["bad", "replace_scalar", "x", "scalar"], "global sphere"),
        (["bad", "replace_scalar", "s", "gate"], "same width and domain"),
        (["bad", "replace_scalar", "s", "pre"], "same width and domain"),
        (["bad", "replace_scalar", "s", "edge_scalar"], "same width and domain"),
    ],
)
def test_sphere_type_checks(operation, error):
    spec = _spec()
    spec["blocks"]["update"]["ops"].extend([["edge_scalar", "sender", "x"], operation])
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)
