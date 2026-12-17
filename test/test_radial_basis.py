"""Shared Gaussian expansion used by pipeline and tensor-valued radial bases."""

import pytest
import torch

from enerzyme.models.layers.rbf import ExpNormalSmearing, GaussianRBFLayer
from enerzyme.models.mp.basis.radial import ExpNormalBasis, GaussianBasis, RadialBasis
from enerzyme.models.mp.basis.radial import gaussian_expansion


devices = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))]


def _compare_derivatives(actual, expected, x, extra=()):
    probe = torch.randn_like(expected, requires_grad=True)

    def run(value):
        grads = torch.autograd.grad(value, (x, *extra), probe, create_graph=True, retain_graph=True)
        mixed = torch.autograd.grad(sum(g.square().mean() for g in grads), (x, *extra, probe),
                                    retain_graph=True)
        return (value, grads, mixed)

    tol = 2e-4 if x.dtype == torch.float32 else 1e-10
    torch.testing.assert_close(run(actual), run(expected), rtol=tol, atol=tol)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("flavor", ["SchNet", "gemnet-oc", "expnormal", "cuton", "external"])
def test_radial_mixed_derivatives_and_checkpoints(device, dtype, flavor):
    torch.manual_seed(20)
    x = torch.linspace(0., 5.2, 2071, dtype=dtype, device=device)
    x[:6] = x.new_tensor([0., 1e-10, .6, 5. - 1e-9, 5., 6.])
    x.requires_grad_()
    width = 33
    window = torch.rand_like(x, requires_grad=True) if flavor == "external" else None

    def build(enabled):
        if flavor in ("expnormal", "cuton"):
            op = ExpNormalBasis(width, 5., cuton=.6 if flavor == "cuton" else 0.,
                                use_fused_rbf=enabled)
        else:
            op = GaussianBasis(width, 5., flavor="SchNet" if window is not None else flavor,
                               apply_cutoff_fn=window is not None, use_fused_rbf=enabled)
        return op.to(device=device, dtype=dtype)

    old, new = build(False), build(True)
    new.load_state_dict(old.state_dict(), strict=True)
    old.load_state_dict(new.state_dict(), strict=True)
    expected = old(x, window)
    actual = new(x, window)
    if device == "cuda":
        pytest.importorskip("triton")
        assert type(actual.grad_fn).__name__ == "_ExpansionBackward"
    if flavor in ("expnormal", "cuton", "gemnet-oc"):
        assert torch.count_nonzero(actual[x >= 5.]) == 0
    if flavor == "cuton":
        assert torch.count_nonzero(actual[x <= .6]) == 0
    _compare_derivatives(actual, expected, x, () if window is None else (window,))
    empty = x[:0]
    assert new(empty, empty).shape == (0, width)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("kind", ["expnormal", "gaussian"])
def test_trainable_shapes_and_amp_fall_back(kind, device):
    opts = dict(apply_cutoff_fn=False, flavor="SchNet") if kind == "gaussian" else {}
    basis = RadialBasis(kind, 32, 5., trainable=True, use_fused_rbf=True, **opts).double().to(device)
    x = torch.linspace(0., 5., 2048, dtype=torch.double, device=device, requires_grad=True)
    actual = basis(x)
    assert type(actual.grad_fn).__name__ != "_ExpansionBackward"
    basis.use_fused_rbf = False
    _compare_derivatives(actual, basis(x), x, tuple(basis.parameters()))
    basis.float().requires_grad_(False)
    with torch.autocast(device):
        expected = basis(x.float())
        basis.use_fused_rbf = True
        actual = basis(x.float())
        assert type(actual.grad_fn).__name__ != "_ExpansionBackward"
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_external_cutoff_is_applied_only_when_requested():
    x = torch.linspace(0., 5., 17)
    supplied = torch.full_like(x, .4)
    for apply in (True, False):
        layer = GaussianRBFLayer(6, 5., flavor="SchNet", apply_cutoff_fn=apply, use_fused_rbf=True)
        actual = layer(dict(Dij_sr=x, cutoff_values_sr=supplied))["rbf"]
        raw = torch.exp(layer.coeff * (x[:, None] - layer.center).square())
        torch.testing.assert_close(actual, raw * (.4 if apply else 1.))
        if apply:
            torch.testing.assert_close(layer.get_rbf(x), raw * layer.cutoff_fn(x, 5.)[:, None])
    exp = ExpNormalSmearing(6, 5., use_fused_rbf=True)
    torch.testing.assert_close(exp.get_rbf(x, supplied), exp.get_rbf(x))
    del exp.use_fused_rbf
    torch.testing.assert_close(exp.get_rbf(x), exp._get_rbf(x))


@pytest.mark.parametrize("arch,layer_name,cls", [
    ("equiformer_v3", "GaussianRBF", GaussianRBFLayer),
    ("et", "ExpNormalSmearing", ExpNormalSmearing),
])
def test_build_params_reach_yaml_layers(arch, layer_name, cls):
    from enerzyme.models.ff import build_model
    from enerzyme.models.presets import default_params

    params, layers = default_params(arch)
    params["use_fused_rbf"] = True
    first = build_model(arch, layers, params, verbose=0)
    assert next(m for m in first.modules() if type(m) is cls).use_fused_rbf
    entry = next(layer for layer in layers if layer["name"] == layer_name)
    entry.setdefault("params", {})["use_fused_rbf"] = False
    second = build_model(arch, layers, params, verbose=0)
    assert not next(m for m in second.modules() if type(m) is cls).use_fused_rbf
    second.load_state_dict(first.state_dict(), strict=True)


def test_large_cpu_inference_and_dynamic_compile():
    layer = GaussianBasis(128, 5., flavor="SchNet", use_fused_rbf=True)
    x = torch.linspace(0., 5., 8192)
    raw = torch.exp(layer.coeff * (x[:, None] - layer.center).square())
    with torch.no_grad():
        torch.testing.assert_close(layer(x), raw * layer.cutoff_fn(x, 5.)[:, None], rtol=0., atol=0.)
    compiled = torch.compile(layer, dynamic=True, backend="eager", fullgraph=True)
    for n in (0, 13, 29):
        torch.testing.assert_close(compiled(x[:n]), layer(x[:n]))


@pytest.mark.parametrize("device", devices)
def test_noncontiguous_and_higher_derivatives(device):
    x = torch.linspace(0., 5., 4096, dtype=torch.double, device=device)[::2].requires_grad_()
    center = torch.linspace(0., 5., 32, dtype=torch.double, device=device)
    coeff = x.new_tensor(-4.)
    y = gaussian_expansion(x, center, coeff, use_fused_rbf=True)
    assert type(y.grad_fn).__name__ != "_ExpansionBackward"

    def third(order, use_fused):
        value = gaussian_expansion(order, center, coeff, use_fused_rbf=use_fused)
        for _ in range(3):
            value, = torch.autograd.grad(value.sum(), order, create_graph=True)
        return value

    torch.testing.assert_close(third(x.contiguous(), True), third(x.contiguous(), False),
                               atol=1e-10, rtol=1e-10)
