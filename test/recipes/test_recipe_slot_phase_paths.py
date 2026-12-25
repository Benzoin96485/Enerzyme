"""Gradient consistency can hold even when a scalar rotation law fails."""

import math

import pytest
import torch

from enerzyme.models.allscaip.neighborhood_attention import DirectionalAttention
from enerzyme.models.allscaip.node_attention import RadialAttention
from enerzyme.models.mp.message.frame.message import MPSPhase, contract_quantum
from enerzyme.models.mp.recipe import analyze_symmetry, require_gradient_consistency, require_symmetry
from enerzyme.models.mp.recipe.phases import _ComplexContract, _rotary
from scripts.audits.check_alphanet_transition import run
from ..certification.test_model_symmetry import _model
from .test_recipe_moment_paths import _potential
from .test_recipe_product_paths import _compare_responses


@pytest.mark.parametrize("backend", ["native", "recipe", "inline"])
@pytest.mark.parametrize("name", ["allscaip", "alphanet"])
def test_slot_or_phase_paths(backend, name):
    model = _potential(name, backend)
    report = analyze_symmetry(model)
    require_gradient_consistency(report)
    ad, graph = report["derivatives"], report["values"]
    active = ad["coordinate_activity"]
    sites = {graph[key]["operation"] for key in ad["continuity"]["sites"]}

    def sources(kind):
        return [[active[x] for x in graph[k]["inputs"]] for k in active if graph[k]["operation"] == kind]

    if name == "allscaip":
        assert "BiKNNGeometryLayer" in sites
        assert ad["force_equivariance"]["rotation"] == "violated"
        assert report["outputs"]["E"]["checks"]["rotation"] == "violated"
        with pytest.raises(ValueError, match="slot_harmonics"):
            require_symmetry(report, "rotation")
        assert any(graph[k]["rule"] == "slot_components" and state == "tracked" for k, state in active.items())
        for op in ("sinc_attention", "slot_attention"):
            assert ["tracked", "tracked"] in sources(op)
    else:
        require_symmetry(report, "E(3)", "permutation")
        assert {"mps_phase", "complex_contract"} <= sites
        assert ["tracked", "tracked"] in sources("mps_phase")
        for op in ("rotary", "complex_contract"):
            assert sources(op)[0] == ["tracked", "fixed"]
            assert ["tracked", "tracked"] in sources(op)


def test_slot_norms_and_l1_controls():
    invariant = _model("allscaip", "recipe", equivariant_mode=True).eval()
    report = analyze_symmetry(invariant)
    require_gradient_consistency(report)
    require_symmetry(report, "E(3)")
    assert report["outputs"]["E"]["checks"]["permutation"] == "conditional"
    source = invariant.embed.input_block
    source.scalar_blocks = source.scalar_blocks[::-1]
    with pytest.raises(ValueError):
        require_gradient_consistency(analyze_symmetry(invariant))

    report = analyze_symmetry(_model("alphanet", "recipe", fte_scalarization="l1").eval())
    require_gradient_consistency(report)
    assert report["derivatives"]["force_equivariance"]["rotation"] == "violated"
    l1, l2 = run()
    assert l1["along_x"] == pytest.approx(torch.nn.functional.silu(torch.tensor(1.)).item() / math.sqrt(2))
    assert l1["relative_error"] > .55
    assert l2["relative_error"] < 1.e-14


@pytest.mark.parametrize("backend", ["recipe", "inline"])
def test_slot_attention_mutations(backend, monkeypatch):
    model = _potential("allscaip", backend)
    layer = next(x for x in model.modules() if type(x) is DirectionalAttention)
    with monkeypatch.context() as patch:
        patch.setattr(layer, "reverse", not layer.reverse)
        with pytest.raises(ValueError):
            require_gradient_consistency(analyze_symmetry(model))
    radial = next(x for x in model.modules() if isinstance(x, RadialAttention))
    radial.get_node_attention_mask = lambda data, weights: None
    with pytest.raises(ValueError):
        require_gradient_consistency(analyze_symmetry(model))


@pytest.mark.parametrize("backend", ["recipe", "inline"])
def test_live_complex_contracts(backend, monkeypatch):
    model = _potential("alphanet", backend)
    layer = (next(x for x in model.modules() if type(x) is MPSPhase)
             if backend == "inline" else model.blocks[0].message)
    with monkeypatch.context() as patch:
        patch.setattr(layer, "_phase", lambda x, y: x.detach())
        with pytest.raises(ValueError):
            require_gradient_consistency(analyze_symmetry(model))
    if backend == "inline":
        next(x for x in model.modules() if type(x) is _ComplexContract).eps = 0.
    else:
        model.blocks[1].quantum_layer = 0
    with pytest.raises(ValueError):
        require_gradient_consistency(analyze_symmetry(model))


@pytest.mark.parametrize("floor", [1.e-6, 100.])
def test_real_imaginary_and_rotary_responses(floor):
    torch.manual_seed(417)

    def draw(*shape):
        return torch.randn(*shape, requires_grad=True, dtype=torch.double)

    x, y, theta = draw(3, 2), draw(3, 2), draw(3, 2)
    real = x * theta.cos() - y * theta.sin()
    imag = y * theta.cos() + x * theta.sin()
    _compare_responses(torch.cat((real, imag), 1), _rotary(torch.cat((x, y), 1), theta), (x, y, theta))
    a, b, f = draw(4, 2, 2), draw(4, 2, 2), draw(3, 4)

    def multiply(k, z):
        return torch.einsum("ikl,bi,bl->bk", k, f, z)

    re = multiply(a, x) - multiply(b, y)
    im = multiply(a, y) + multiply(b, x)
    scale = (re.square() + im.square()).sqrt().clamp_min(floor)
    expected = torch.stack((re, im), -1) / scale[..., None]
    actual = contract_quantum(f, torch.complex(x, y), a, b, floor)
    _compare_responses(expected, torch.view_as_real(actual), (f, x, y, a, b))


def test_phase_derivative_off_the_branch_cut():
    torch.manual_seed(18)
    phase = MPSPhase(4, 3, hidden=4, heads=2, channels=3, rank=2, dropout=False).double()
    inputs = tuple(torch.randn(2, size, requires_grad=True, dtype=torch.double) for size in (4, 3))
    assert torch.autograd.gradcheck(phase, inputs)
    z = torch.complex(torch.full((2,), -1.), torch.tensor([1.e-7, -1.e-7]))
    assert torch.angle(z).diff().abs().item() == pytest.approx(2 * math.pi)


def test_phase_training_masks_are_fixed_only_for_the_pullback():
    report = analyze_symmetry(_potential("alphanet", "recipe").train())
    require_gradient_consistency(report)
    with pytest.raises(ValueError, match="stochastic masks"):
        require_symmetry(report, "permutation")
    assert report["derivatives"]["force_equivariance"]["rotation"] == "conditional"
    phases = [v for v in report["values"].values() if v["operation"] == "mps_phase"]
    assert phases and all(v["mask_contract"]["masks"] == ["real", "imaginary"] for v in phases)
    with pytest.raises(ValueError, match="conditional.*stochastic masks"):
        require_symmetry(report, "rotation", output="Fa")
    torch.manual_seed(18)
    phase = MPSPhase(4, 3, hidden=4, heads=2, channels=3, rank=2, dropout=True).double()
    inputs = tuple(torch.randn(2, size, requires_grad=True, dtype=torch.double) for size in (4, 3))

    def replay(*args):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(29)
            return phase(*args)

    assert torch.autograd.gradcheck(replay, inputs)


@pytest.mark.parametrize("name", ["leftnet", "alphanet"])
@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_planar_axial_cusps(name, backend):
    from scripts.audits.planar_frames import geometry, rotations, evaluator

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        ordinary = _model(name, backend).eval()
        smooth = _model(name, backend, projection_smoothing=1.e-4).eval()
    smooth.load_state_dict(ordinary.state_dict())
    old, new = map(analyze_symmetry, (ordinary, smooth))
    cusps = old["derivatives"]["continuity"]["axial_cusps"]
    assert {old["values"][k]["operation"] for k in cusps} == {"frame_pair"}
    assert "axial_cusps" not in new["derivatives"]["continuity"]
    require_symmetry(new, "E(3)")
    require_gradient_consistency(new)
    p, z = geometry(4, torch.float64)
    run = evaluator(name, smooth, None, p, z)
    base = run(p)
    exact = evaluator(name, ordinary, None, p, z)(p)
    torch.testing.assert_close(base, exact, rtol=0., atol=1.e-10)
    for q in rotations(4, torch.float64):
        tilted = run(p @ q)
        torch.testing.assert_close(tilted["E"], base["E"], atol=1.e-11, rtol=0.)
        torch.testing.assert_close(tilted["gradient"], base["gradient"] @ q, atol=1.e-8, rtol=0.)
