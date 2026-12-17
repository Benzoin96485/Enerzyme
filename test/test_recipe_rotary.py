"""Local SO(2) projections with unequal-order products and rotary attention."""

import math

import pytest
import torch

from enerzyme.models.mp.equivariant import LayoutTransform, WignerD
from enerzyme.models.mp.equivariant.so2.rotary import rotary_score
from enerzyme.models.mp.nn.activation import get_scaled_activation
from enerzyme.models.mp.recipe import build_recipe, check_recipe
from enerzyme.models.tece.interaction import UvSO2TensorProduct


@pytest.mark.parametrize("mmax", [0, 1, 2])
def test_rotary_dot_matches_complex_phase(mmax):
    rng = torch.Generator().manual_seed(717)
    rows = (3, 7, 9)[mmax]
    q, k = torch.randn(2, 5, rows, 6, generator=rng, dtype=torch.double, requires_grad=True)
    phase = torch.randn(5, 3, generator=rng, dtype=torch.double, requires_grad=True)
    actual = rotary_score(q, k, phase, 2, mmax, 3)
    expected = (q[:, :3] * k[:, :3]).view(5, 3, 3, 2).sum((1, 3))
    offset = 3
    for m in range(1, mmax + 1):
        rows = 3 - m
        stop = offset + 2 * rows
        left, right = (torch.complex(*x[:, offset:stop].chunk(2, 1)).reshape(5, rows, 3, 2) for x in (q, k))
        key = right * torch.exp(1j * m * phase[:, None, :, None])
        expected = expected + (left.conj() * key).real.sum((1, 3))
        offset = stop
    torch.testing.assert_close(actual, expected)
    tensors = (q, k, phase) if mmax else (q, k)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), tensors), torch.autograd.grad(expected.sum(), tensors)
    )


def _spec(mmax=2, weight_type="w1"):
    # Two heads, four channels, independently chosen hidden width (three).
    proj = dict(layout="local", width="C", weight_type=weight_type)
    expand = dict(layout="uniform", width=3, weight_type=weight_type)
    ops = [
        ["src", "sender", "s"],
        ["dst", "receiver", "s"],
        ["pair", "concat", "src", "dst"],
        ["local", "rotate", "pair"],
        [["source", "target"], "split", "local"],
        ["q", "so2_uv", "target", proj],
        ["k", "so2_uv", "source", proj],
        ["radial", "zero_linear", "rbf", 4],
        [["bias", "offset"], "split", "radial"],
        ["squashed", "tanh", "offset"],
        ["phase", "scale", "squashed", math.pi],
        ["score", "rotary_dot", "q", "k", "phase", {"normalization": "uniform"}],
        ["temp", "bounded_scale", "score", {"lower": 0.25, "upper": 4.0, "initial": 1.0}],
        ["logits", "add", "temp", "bias"],
        ["alpha", "attention", "logits", "window", {"normalization": "graph_softmax", "eps": 1e-16}],
        ["mod", "so2_modulate", "local", "weights"],
        [[f"m{i}" for i in range(mmax + 1)], "so2_split", "mod"],
        ["raw", "linear", "m0", {"width": (3 if mmax == 1 else 7) * 3 * 3, "init": "torch"}],
        ["coefs", "scaled_activation", "raw", "silu"],
        ["right", "so2_uv", "mod", expand],
        [["left", "gates"], "so2_uv", "mod", dict(expand, gates="positive")],
        ["gated", "so2_gate", "left", "gates", {"scalar": "silu", "tensor": "sigmoid"}],
        ["products", "so2_product", "left", "right", "coefs", {"m1m2": ">="}],
        ["residual", "add", "left", "gated"],
        ["combined", "add", "residual", "products"],
        ["value", "so2_uv", "combined", proj],
        ["weighted", "head_mul", "alpha", "value"],
        ["world", "rotate_inv", "weighted"],
        ["pooled", "sum_receiver", "world"],
    ]
    return dict(
        schema=2,
        channels=4,
        num_rbf=5,
        cutoff=6.0,
        vectors=False,
        edge_convention="receiver_i",
        sphere=dict(lmax=2, mmax=mmax, edge_sign=-1),
        sphere_backend="recursive",
        state=dict(weights=dict(domain="edge", irrep="0e", width=40 if mmax == 1 else 48)),
        blocks=dict(update=dict(ops=ops, returns=dict(x="x", s="pooled", weights="weights"))),
        schedule=["update"],
    )


def _reference(mmax, weight_type):
    layout = LayoutTransform("4x0e + 4x1o + 4x2e")
    return UvSO2TensorProduct(
        mmax=mmax,
        lmax=2,
        num_channel=4,
        num_head=2,
        use_temperature=True,
        edge_ace_hidden=3,
        edge_wise_hidden=4,
        num_radial_basis=5,
        so2_linear_type=weight_type,
        gate_m0=False,
        use_so2_edge_ace=True,
        use_graph_softmax=True,
        reshape_in=layout,
        reshape_out=layout,
        scalar_act=get_scaled_activation("silu"),
        tensor_act=get_scaled_activation("sigmoid"),
        use_radial_phase=True,
    )


@torch.no_grad()
def _match(native, fn):
    # Exercise nonzero phases. The initial projections are exactly zero.
    native.radial_proj.weight.copy_(0.25 * torch.randn(native.radial_proj.weight.shape, dtype=torch.double))
    native.temperature_logit.add_(0.3)
    fn.op_temp.logit.copy_(native.temperature_logit)
    pairs = [(native.temperature_logit, fn.op_temp.logit)]
    for n, r in (
        (native.query_proj, fn.op_q),
        (native.key_proj, fn.op_k),
        (native.radial_proj, fn.op_radial),
        (native.linear_up, fn.op_left),
        (native.linear_glu, fn.op_right),
        (native.linear_coefs.m0_rlinear, fn.op_raw),
        (native.linear_down, fn.op_value),
    ):
        r.load_state_dict(n.state_dict(), strict=True)
        pairs.extend((p, r.get_parameter(name)) for name, p in n.named_parameters())
    assert set(native.parameters()) == {p for p, _ in pairs}
    assert set(fn.parameters()) == {p for _, p in pairs}
    return tuple(zip(*pairs))


@pytest.mark.parametrize("mmax,weight_type", [(1, "w1_w1"), (2, "w1"), (2, "w1_w2")])
@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_product_and_rotary_attention_derivatives(mmax, weight_type, optimize, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(867)
        spec = _spec(mmax, weight_type)
        native = _reference(mmax, weight_type).double().to(device)
        model = build_recipe(spec, optimize=optimize).double().to(device)
        fn = model.blocks[0].fn
        source, target = _match(native, fn)
        assert ("rotated_sum pooled" in model.recipe_plan["blocks"]["update"]["rewrites"]) == optimize

    rng = torch.Generator().manual_seed(531)

    def sample(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.double).to(device).requires_grad_()

    i, j = torch.where(~torch.eye(4, dtype=torch.bool, device=device))
    x = sample(4, 9, 4)
    w, basis, vectors = sample(12, native.weight_numel), sample(12, 5), sample(12, 3)
    window = (1 + vectors.square().sum(-1, keepdim=True)).reciprocal()
    wig, inv = WignerD(mmax, 2).double().to(device).get_wigner(vectors)
    ref = native(native.reshape_in.inverse(x), w, torch.stack((j, i)), window, wig, inv, basis)
    expected = native.reshape_out(ref)
    fields = {node.name: None for node in fn.graph.nodes if node.op == "placeholder"}
    fields.update(rbf=basis, window=window, i=i, j=j, n=4, ne=12, wigner=wig, inverse=inv, extra=(x, w))
    _, actual, _ = fn(**fields)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)

    def derivatives(value, params):
        forces = torch.autograd.grad(value.square().mean(), vectors, create_graph=True)[0]
        grads = torch.autograd.grad(forces.sin().square().mean(), (x, w, basis, *params), retain_graph=True)
        return forces, grads

    got = derivatives(actual, target)
    assert got[1][2].norm() > 0 and got[1][3].norm() > 0
    torch.testing.assert_close(got, derivatives(expected, source), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize(
    "operation, error",
    [
        (["bad", "so2_uv", "s", {}], "edge-local"),
        (["bad", "so2_uv", "k", dict(width=4, layout="uniform", weight_type="w3")], "w1"),
        (["bad", "so2_uv", "k", dict(width=4, layout="local", weight_type="w1", gates="all")], "2 output"),
        (["bad", "so2_modulate", "k", "weights"], "24 radial weights"),
        (["bad", "so2_gate", "left", "bias", {"scalar": "silu", "tensor": "sigmoid"}], "scalar gates"),
        (["bad", "so2_product", "left", "right", "weights", {"m1m2": ">="}], "63 scalar coefficients"),
        (["bad", "rotary_dot", "q", "k", "rbf", {"normalization": "local"}], "one angle per head"),
        (["bad", "rotary_dot", "q", "k", "phase", {"normalization": "unknown"}], "normalization"),
        (["bad", "bounded_scale", "score", {"lower": 1, "upper": 4, "initial": 1}], "initial"),
        (["bad", "scaled_activation", "score", "relu"], "sigmoid"),
        (["bad", "tanh", "local"], "scalar"),
        (["bad", "sum_receiver", "left"], "rotate_inv"),
        (["bad", "rotate_inv", "left"], "edge-local"),
    ],
)
def test_rotary_type_checks(operation, error):
    spec = _spec()
    spec["blocks"]["update"]["ops"].append(operation)
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)
