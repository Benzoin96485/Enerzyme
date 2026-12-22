"""Regression tests against the pre-fusion ZBL laws, including force training."""

import pytest
import torch
from ase.units import Bohr, Hartree

from enerzyme.models.layers import _zbl
from enerzyme.models.layers.screened_zbl import ScreenedZBLRepulsionEnergyLayer, StandardZBLRepulsionEnergyLayer
from enerzyme.models.layers.zbl import ZBLRepulsionEnergyLayer
from enerzyme.models.mp.basis.envelope import polynomial_envelope
from scripts.benchmarks.physics.bench_zbl import reference


KINDS = ("spooky", "so3lr", "geodite", "standard")
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]


def _layer(kind, device="cpu", dtype=torch.float64):
    opts = dict(Bohr_in_R=Bohr, Hartree_in_E=Hartree)
    if kind in ("spooky", "so3lr"):
        layer = ZBLRepulsionEnergyLayer(switch_off=1.5 if kind == "so3lr" else None, **opts)
        expected = {"_adiv", "_apow", "_c1", "_c2", "_c3", "_c4", "_a1", "_a2", "_a3", "_a4"}
        checkpoint = {k: torch.tensor([0.01 * i - 0.3]) for i, k in enumerate(sorted(expected))}
        assert set(dict(layer.named_parameters())) == expected
    else:
        fixed = kind == "standard"
        cls = StandardZBLRepulsionEnergyLayer if fixed else ScreenedZBLRepulsionEnergyLayer
        layer = cls(max_Za=8, **opts)
        checkpoint = dict(covalent_radii=torch.linspace(0.4, 0.98, 9),
                          screen_coefs=torch.tensor([0.3, 0.2, 0.05, 0.17]),
                          screen_exponents=torch.tensor([1.2, 0.7, 0.13, 0.062]))
        if not fixed:
            checkpoint.update(a_factor=torch.tensor(0.52), z_power=torch.tensor(0.18))
        params = set() if fixed else set(checkpoint) - {"covalent_radii"}
        assert set(dict(layer.named_parameters())) == params
    layer.load_state_dict(checkpoint, strict=True)
    return layer.to(device=device, dtype=dtype)


def _compare(actual, expected, dtype):
    if dtype == torch.float64:
        torch.testing.assert_close(actual, expected, atol=2e-9, rtol=1e-10)
    else:
        torch.testing.assert_close(actual, expected, atol=3e-3, rtol=4e-4)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("device", DEVICES)
def test_checkpoint_periodic_images_and_mixed_derivatives(kind, device, monkeypatch):
    if device == "cuda":
        pytest.importorskip("triton")
    monkeypatch.setattr(_zbl, "MIN_FUSED_EDGES", 0)
    dtype = torch.float32 if device == "cuda" else torch.float64
    layer = _layer(kind, device, dtype)
    z = torch.tensor([1, 6, 8, 1], device=device)
    # Same directed pair in different images, plus periodic self images.
    a, b = torch.tensor([[0, 0, 1, 2, 1], [1, 1, 2, 0, 1]], device=device)
    i, j = torch.cat([a, b]), torch.cat([b, a])
    pos = torch.tensor([[0., 0., 0.], [0.74, 0.15, 0.], [1.42, 0., 0.1], [4., 0., 0.]],
                       dtype=dtype, device=device, requires_grad=True)
    box = torch.tensor([1.82, 0., 0.], dtype=dtype, device=device, requires_grad=True)
    shifts = torch.tensor([0., -1., 0., 1., 1.], dtype=dtype, device=device)
    shifts = torch.cat([shifts, -shifts])
    probe = torch.tensor([0.7, -0.2, 0.9, 0.4], dtype=dtype, device=device)
    cutoff_weight = torch.linspace(0.4, 0.93, i.numel(), dtype=dtype, device=device, requires_grad=True)
    external = kind in ("spooky", "so3lr")
    leaves = (pos, box, *layer.parameters()) + ((cutoff_weight,) if external else ())

    def evaluate(old):
        d = torch.linalg.vector_norm(pos[j] - pos[i] + box * shifts[:, None], dim=1)
        extra = (polynomial_envelope(d, 4., 5) * cutoff_weight,) if external else ()
        args = (z, d, i, j, *extra)
        e = reference(layer, *args) if old else layer.get_E_zbl_a(*args)
        if not old and device == "cuda":
            assert type(e.grad_fn).__name__ == "_ZBLBackward"
        assert e[-1] == 0
        grad = torch.autograd.grad((e * probe).sum(), leaves, create_graph=True)
        loss = sum(v.mean() * (index + 1) for index, v in enumerate(grad))
        mixed = torch.autograd.grad(loss, leaves)
        return e, *grad, *mixed

    for actual, expected in zip(evaluate(False), evaluate(True)):
        _compare(actual, expected, dtype)


@pytest.mark.parametrize("kind", KINDS)
def test_native_empty_and_compile(kind):
    layer = _layer(kind)
    z, i, j = torch.tensor([1, 8]), torch.tensor([0, 1]), torch.tensor([1, 0])
    d = torch.tensor([0.75, 0.75], dtype=torch.float64, requires_grad=True)
    extra = (torch.ones_like(d),) if kind in ("spooky", "so3lr") else ()
    empty = layer.get_E_zbl_a(z, d[:0], i[:0], j[:0], *(t[:0] for t in extra))
    torch.testing.assert_close(empty, torch.zeros_like(d))
    compiled = torch.compile(layer.get_E_zbl_a, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(z, d, i, j, *extra), reference(layer, z, d, i, j, *extra))

    def closure(x):
        return layer.get_E_zbl_a(z, x, i, j, *extra)

    assert torch.autograd.gradcheck(closure, d, fast_mode=True)
    assert torch.autograd.gradgradcheck(closure, d, fast_mode=True)


@pytest.mark.parametrize("kind", KINDS)
def test_screening_fullgraph_after_dynamic_selection(kind):
    layer = _layer(kind)
    z = torch.tensor([1, 8])
    i = torch.arange(2050) % 2

    def evaluate(distance):
        keep = torch.nonzero(distance < 2.).flatten()
        d, dst = distance[keep], i[keep]
        extra = (torch.ones_like(d),) if kind in ("spooky", "so3lr") else ()
        return layer.get_E_zbl_a(z, d, dst, 1 - dst, *extra)

    def derivatives(value, distance):
        grad, = torch.autograd.grad(value.sum(), distance, create_graph=True)
        curvature, = torch.autograd.grad(grad.sum(), distance)
        return grad, curvature

    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
        compiled = torch.compile(evaluate, backend="eager", fullgraph=True)
        for active in (2, 0, len(i)):
            d = torch.full(i.shape, 3., dtype=torch.double)
            d[:active] = .75
            d.requires_grad_()
            actual, expected = compiled(d), evaluate(d)
            torch.testing.assert_close(actual, expected)
            if active:
                torch.testing.assert_close(derivatives(actual, d), derivatives(expected, d))


@pytest.mark.parametrize("kind", ["standard", "geodite"])
@pytest.mark.parametrize("device", DEVICES)
def test_boundary_and_many_inactive_edges(kind, device):
    dtype = torch.float64 if device == "cpu" else torch.float32
    layer = _layer(kind, device, dtype)
    z = torch.tensor([1, 6], device=device)
    r = layer.covalent_radii[z].sum()
    i = torch.arange(2048, device=device) % 2
    j = 1 - i
    d = torch.full_like(i, 4., dtype=dtype)
    d[:6] = r * torch.tensor([0.6, 0.85, 0.995, 0.99999, 1., 1.01], device=device, dtype=dtype)
    d.requires_grad_()

    def run(op):
        e = op(z, d, i, j)
        g = torch.autograd.grad(e.sum(), d, create_graph=True)[0]
        dd = torch.autograd.grad(g.sum(), d)[0]
        assert not torch.count_nonzero(g[4:]) and not torch.count_nonzero(dd[4:])
        return e, g, dd

    for actual, expected in zip(run(layer.get_E_zbl_a), run(lambda *args: reference(layer, *args))):
        _compare(actual, expected, dtype)


@pytest.mark.parametrize("kind", ["standard", "geodite"])
def test_no_contact_still_backpropagates(kind):
    layer = _layer(kind)
    z = torch.tensor([1, 8])
    d = torch.full((2048,), 7.0, dtype=torch.float64, requires_grad=True)
    i = torch.arange(2048) % 2
    e = layer.get_E_zbl_a(z, d, i, 1 - i)
    assert not torch.count_nonzero(e)
    for g in torch.autograd.grad(e.sum(), (d, *layer.parameters())):
        assert not torch.count_nonzero(g)


def test_spooky_internal_cutoff_and_standard_species_validation():
    sp = ZBLRepulsionEnergyLayer(cutoff_sr=1.75, cutoff_fn="smooth").double()
    args = (torch.tensor([1, 8]), torch.tensor([0.75, 0.75], dtype=torch.float64),
            torch.tensor([0, 1]), torch.tensor([1, 0]))
    torch.testing.assert_close(sp.get_E_zbl_a(*args), reference(sp, *args, sp.cutoff_fn(args[1], cutoff=1.75)))
    with pytest.raises(ValueError, match="Za must lie"):
        _layer("standard").get_E_zbl_a(torch.tensor([0, 8]), *args[1:])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_fused_retains_higher_derivatives(kind, monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setattr(_zbl, "MIN_FUSED_EDGES", 0)
    layer = _layer(kind, "cuda", torch.float32)
    z = torch.tensor([1, 8], device="cuda")
    i = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    d = torch.tensor([0.8, 0.8], device="cuda", requires_grad=True)

    def third(old):
        args = (z, d, i, 1 - i)
        if kind in ("spooky", "so3lr"):
            args = (*args, polynomial_envelope(d, 4., 5))
        y = reference(layer, *args) if old else layer.get_E_zbl_a(*args)
        for _ in range(3):
            y = torch.autograd.grad(y.sum(), d, create_graph=True)[0]
        return y

    _compare(third(False), third(True), torch.float32)


@pytest.mark.parametrize("device", DEVICES)
def test_clamped_learnable_screen_and_distance_floor(device):
    dtype = torch.float32 if device == "cuda" else torch.float64
    layer = _layer("geodite", device, dtype)
    z = torch.tensor([1, 8], device=device)
    i = torch.arange(1536, device=device) % 2
    d = torch.full_like(i, 0.84, dtype=dtype)
    d[:4] = torch.tensor([0., 0.8e-8, 1.e-8, 1.1e-8], device=device, dtype=dtype)
    d.requires_grad_()
    with torch.no_grad():
        layer.a_factor.fill_(-0.01)

    def gradients(old):
        args = (z, d, i, 1 - i)
        energy = reference(layer, *args) if old else layer.get_E_zbl_a(*args)
        g = torch.autograd.grad(energy.sum(), d, create_graph=True)[0]
        dd, da = torch.autograd.grad(g.sum(), (d, layer.a_factor))
        assert da == 0
        return energy, g, dd

    for actual, expected in zip(gradients(False), gradients(True)):
        _compare(actual, expected, dtype)


def test_cpu_switch_compaction_preserves_zero_weight_derivative():
    layer = _layer("so3lr")
    z = torch.tensor([1, 8])
    i = torch.arange(2048) % 2
    distance = torch.linspace(0.75, 4., 2048, dtype=torch.float64, requires_grad=True)
    weight = torch.zeros_like(distance, requires_grad=True)

    def evaluate(old):
        args = (z, distance, i, 1 - i, weight)
        energy = reference(layer, *args) if old else layer.get_E_zbl_a(*args)
        grad = torch.autograd.grad(energy.sum(), weight, create_graph=True)[0]
        assert (grad[distance < 1.] > 0).all()
        assert not torch.count_nonzero(grad[distance >= 1.5])
        return grad, torch.autograd.grad(grad.sum(), distance)[0]

    for actual, expected in zip(evaluate(False), evaluate(True)):
        _compare(actual, expected, torch.float64)
