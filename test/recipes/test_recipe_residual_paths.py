"""First responses of radial, residual, nonlocal, dispersion and angular paths."""

import math

import pytest
import torch
from torch.nn import functional as F

from enerzyme.models import layers as L
from enerzyme.models.layers.dispersion import grimme_d4
from enerzyme.models.mp.basis.radial import BernsteinBasis, ExponentialBernsteinBasis
from enerzyme.models.mp.nn.mlp import ResidualStack
from enerzyme.models.mp.nonlocal_ import Performer
from enerzyme.models.mp.ops.rejection import vector_rejection
from enerzyme.models.mp.recipe import analyze_symmetry, require_gradient_consistency, require_symmetry
from enerzyme.models.mp.recipe.polynomial import LearnedSum, weighted_sum
from scripts.audits.check_allscaip_input import probe
from .test_recipe_moment_paths import _potential
from .test_recipe_product_paths import _compare_responses


@pytest.mark.parametrize("backend", ["native", "recipe", "inline"])
@pytest.mark.parametrize("name", ["physnet", "spookynet", "quinnet"])
def test_scalar_and_vector_paths(name, backend):
    model = _potential(name, backend)
    state = torch.get_rng_state()
    report = analyze_symmetry(model)
    assert torch.equal(torch.get_rng_state(), state)
    require_gradient_consistency(report)
    require_symmetry(report, "E(3)", "permutation")
    ad, graph = report["derivatives"], report["values"]
    active = ad["coordinate_activity"]
    assert set(ad["force_equivariance"].values()) == {"certified"}
    assert ad["continuity"]["status"] == "unknown"

    def nodes(kind):
        found = [key for key in active if graph[key]["operation"] == kind]
        assert found
        return found

    if name == "quinnet":
        assert any(all(active[x] == "tracked" for x in graph[key]["inputs"]) for key in nodes("vector_rejection"))
        for key in nodes("learned_sum"):
            assert len(graph[key]["inputs"]) == graph[key]["literal"] == 6
            assert active[key] == "tracked"
        return
    basis = "ExponentialGaussianRBFLayer" if name == "physnet" else "ExponentialBernsteinRBFLayer"
    assert [active[x] for x in graph[nodes(basis)[0]]["inputs"]] == ["tracked", "tracked"]
    assert any(active[x] == "tracked" for x in nodes("residual_stack"))
    for key in nodes("per_block" if name == "physnet" else "sum_taps"):
        assert len(graph[key]["inputs"]) == len(model.schedule)
        assert all(active[x] == "tracked" for x in graph[key]["inputs"])
    if name == "spookynet":
        assert nodes("residual_mlp")
        assert {active[x] for x in nodes("performer")} == {"fixed", "tracked"}
        assert set(nodes("performer")) <= set(ad["continuity"]["sites"])
        site, = nodes("GrimmeD4EnergyLayer")
        assert site in ad["continuity"]["sites"]
        assert graph[site]["literal"]["charge_floor"] == 1.e-8
        tracked = [x.split(".")[-1] for x in graph[site]["inputs"] if active[x] == "tracked"]
        assert sorted(tracked) == ["Dij", "Qa"]


@pytest.mark.parametrize("backend", ["recipe", "inline"])
@pytest.mark.parametrize("name", ["physnet", "spookynet", "quinnet"])
def test_live_contracts(name, backend, monkeypatch):
    model = _potential(name, backend)

    def reject(owner, attr, value):
        with monkeypatch.context() as patch:
            patch.setattr(owner, attr, value)
            with pytest.raises(ValueError):
                require_gradient_consistency(analyze_symmetry(model))

    if name == "physnet":
        layer = next(x for x in model.blocks.modules() if type(x) is ResidualStack)
        reject(layer.stack[0], "use_residual", False)
        reject(model.head, "readouts", model.head.readouts[:-1])
        reject(model.head, "_split", lambda x: {"Ea": x.detach()})
        reject(model.pre_sequence[2], "inner_fn", lambda a, e: e.detach())
    elif name == "spookynet":
        layer = next(x for x in model.modules() if type(x) is Performer)
        reject(layer, "_phi", lambda *args: args[0].detach())
        reject(layer, "omega", torch.full_like(layer.omega, torch.nan))
        reject(model.head, "needs_taps", False)
        reject(model.post_sequence[5], "_charge_weights", lambda *args: args[1].detach())
        reject(model.pre_sequence[2], "v", model.pre_sequence[2].v.flip(0))
    else:
        wrong = torch.nn.Parameter(torch.ones(6, 1))
        if backend == "recipe":
            reject(model.blocks[0].module, "ratio", wrong)
        else:
            reject(next(x for x in model.modules() if type(x) is LearnedSum), "weight", wrong)


def test_both_angular_operands_and_every_learned_term():
    torch.manual_seed(417)
    x, d = [torch.randn(4, 3, 5, requires_grad=True, dtype=torch.double) for _ in range(2)]
    # Non-unit, channel-dependent directions. The d term occurs twice.
    expected = x - torch.einsum("imc,inc,inc->imc", d, d, x)
    _compare_responses(expected, vector_rejection(x, d), (x, d))
    w = torch.randn(6, requires_grad=True, dtype=torch.double)
    xs = [torch.randn(4, 5, requires_grad=True, dtype=torch.double) for _ in range(5)]
    terms = (*xs, xs[0])
    _compare_responses(sum(a * b for a, b in zip(w, terms)), weighted_sum(w, *terms), (w, *xs))


@pytest.mark.parametrize("omit,weighted", [(None, False), (False, False), (True, True)])
def test_bernstein_polynomial_at_and_near_contact(omit, weighted):
    layer = (BernsteinBasis(16, 5.) if omit is None else
             ExponentialBernsteinBasis(16, no_basis_at_infinity=omit, exp_weighting=weighted)).double()
    r = torch.tensor([0., 1.e-15, 1.e-9, 1.e-5, .2, 4.99], dtype=torch.double, requires_grad=True)
    if omit is None:
        p = r / 5.
        q = 1 - p
    else:
        x = -F.softplus(layer.alpha) * r
        p, q = x.exp(), -x.expm1()
    n = 15 + int(bool(omit))
    reference = torch.stack([math.comb(n, k) * p**(n-k) * q**k for k in range(16)], -1)
    if weighted:
        reference = reference * p[:, None]
    result = layer.get_rbf(r, torch.ones_like(r))
    torch.testing.assert_close(result, reference)
    # Independent coefficients expose each of the low-power contact terms.
    weights = torch.linspace(-1., 1., 16, dtype=r.dtype).cos()
    for _ in range(2):
        reference, result = (torch.autograd.grad((value * weights).sum(), r, create_graph=True)[0]
                             for value in (reference, result))
        torch.testing.assert_close(result, reference, rtol=1.e-10, atol=1.e-11)
        weights = 1.


@pytest.mark.parametrize("exp", [True, False])
def test_fp32_bernstein_curvature(exp):
    layer = (ExponentialBernsteinBasis(16) if exp else BernsteinBasis(16, 5.)).float()
    r = torch.tensor([0., 1.e-15, 1.e-9, 1.e-5, .2], requires_grad=True)
    bank = layer.get_rbf(r, torch.ones_like(r))
    value = (bank * torch.arange(1, 17)).sum(-1)
    first, = torch.autograd.grad(value.sum(), r, create_graph=True)
    second, = torch.autograd.grad(first.sum(), r)
    if exp:
        a = F.softplus(layer.alpha)
        p = torch.exp(-a*r)
        ref = (16 - 15*p, 15*a*p, -15*a*a*p)
    else:
        ref = (16 - 3*r, r.new_full(r.shape, -3.), torch.zeros_like(r))
    for actual, expected in zip((value, first, second), ref):
        torch.testing.assert_close(actual, expected, rtol=1.e-5, atol=3.e-4)


def test_d4_distance_and_charge_through_both_contractions(monkeypatch):
    layer = L.GrimmeD4EnergyLayer(cutoff=6.).double()
    z = torch.tensor([1, 6, 8])
    i, j = torch.where(~torch.eye(3, dtype=torch.bool))
    r = torch.tensor([1.2, 2., 1.2, 1.7, 2., 1.7], dtype=torch.double, requires_grad=True)
    q = torch.tensor([[.2, .1], [-.15, -.1], [-.05, 0.]], dtype=torch.double, requires_grad=True)

    def energy(d, charges):
        return layer.get_E_disp_a(z, charges, d, i, j)

    ref = energy(r, q)
    assert all(g.abs().max() > 1.e-9 for g in torch.autograd.grad(ref.sum(), (r, q), retain_graph=True))
    assert torch.autograd.gradcheck(energy, (r, q), atol=1.e-9, rtol=1.e-4)
    monkeypatch.setattr(grimme_d4, "species_groups", lambda numbers, *_: torch.unique(numbers, return_inverse=True))
    _compare_responses(ref, energy(r, q), (r, q))


def test_allscaip_scalar_input_witness():
    control, angular = probe()
    assert control["along_x"] == control["along_y"] == 2.
    assert angular["along_x"] == pytest.approx(math.sqrt(3))
    assert angular["along_y"] == 0.
