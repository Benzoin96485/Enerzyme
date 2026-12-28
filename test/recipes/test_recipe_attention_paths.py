"""Softmax chain terms, coupling pullbacks and live signed-order witnesses."""

import pytest
import torch

from enerzyme.models.mp.equivariant.e3nn.norm import EquivariantLayerNormV2
from enerzyme.models.mp.equivariant.e3nn.tensor_product import LinearRS, TensorProductRescale
from enerzyme.models.mp.equivariant.so2.gate import SO2Gate
from enerzyme.models.mp.equivariant.so2.ops import uvSO2Linear
from enerzyme.models.mp.equivariant.so2.product import ComplexProductBasis
from enerzyme.models.mp.ops import segment_softmax
from enerzyme.models.mp.recipe import analyze_symmetry, require_gradient_consistency, softmax_shift_bound
from enerzyme.models.mp.recipe.derivatives import _contract
from .test_recipe_moment_paths import _potential
from .test_recipe_product_paths import _compare_responses


@pytest.mark.parametrize("backend", ["native", "recipe", "inline"])
@pytest.mark.parametrize("name,operation", [("equiformer", "softmax_receiver"), ("tece", "attention")])
def test_detached_shift_is_the_only_unresolved_derivative(name, operation, backend):
    model = _potential(name, backend)
    state = torch.get_rng_state()
    report = analyze_symmetry(model)
    assert torch.equal(state, torch.get_rng_state())
    ad = report["derivatives"]
    assert ad["gradient_consistency"] == "conditional"
    assert {(d["operation"], d["kind"]) for d in ad["diagnostics"]} == {(operation, "detached_max")}
    with pytest.raises(ValueError, match="conditional"):
        require_gradient_consistency(report)
    for diagnostic in ad["diagnostics"]:
        response = diagnostic["max_response"]
        assert response["mass_lower"] == int(name == "equiformer")
        assert response["shift_l1_bound"] == softmax_shift_bound(1e-16, mass_lower=response["mass_lower"])
        node = report["values"][diagnostic["value"]]
        assert ad["coordinate_activity"][diagnostic["value"]] == "tracked"
        assert _contract(node) is not None
        assert _contract(dict(node, literal=dict(node["literal"], eps=0))) is None


@pytest.mark.parametrize("eps", [1e-16, 1e-12, .01])
def test_graph_shift_bound_attained_with_a_masked_winner(eps):
    from enerzyme.models.mp.ops.attention import attention_weights

    # Unlike envelope softmax, this maximum still sees the zero-weight
    # edge. D = epsilon and the final window on the other edge is one.
    x = torch.tensor([[1.], [eps]], dtype=torch.double).log().requires_grad_()
    window = x.new_tensor([[0.], [1.]])

    def response(mode):
        def apply(z, detach):
            return attention_weights(z, torch.tensor([0, 0]), 1, normalization=mode,
                                     cutoff=window, eps=eps, detach_max=detach)

        return torch.autograd.functional.jacobian(lambda z: apply(z, False)-apply(z, True), x).reshape(2, 2)

    gap = response("graph_softmax")
    torch.testing.assert_close(gap, gap.new_tensor([[0., 0.], [-.25, 0.]]), atol=1e-14, rtol=0)
    assert softmax_shift_bound(eps, mass_lower=0) == .25
    assert response("softmax").abs().sum() <= eps*1.01 + 1e-16
    assert softmax_shift_bound(eps, mass_lower=1) <= eps


def test_shift_bound_uses_a_proved_mass_floor_and_shared_null():
    from fractions import Fraction

    from enerzyme.models.mp.recipe.derivatives import maximum_response

    for epsilon, mass in ((1e-16, 1.), (.125, 2.3), (1., .5), (0., .1), (1e-250, 1e250)):
        point = Fraction(max(mass, epsilon))
        assert softmax_shift_bound(epsilon, mass_lower=mass) >= Fraction(epsilon)*point/(point+Fraction(epsilon))**2
    for bad in (-1., True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            softmax_shift_bound(bad, mass_lower=1.)
        with pytest.raises(ValueError):
            softmax_shift_bound(.1, mass_lower=bad)
    node = dict(operation="softmax_receiver", rule="softmax", literal=dict(detach_max=True, clamp_min=.9))
    assert _contract(node)[0] == "unreviewed"  # A spelling alone cannot select a proof rule.
    node["family"] = "recipe"
    assert _contract(node) is None
    node["literal"]["clamp_min"] = 2.
    assert _contract(node)[0] == "detached_max" and maximum_response(node)["shift_l1_bound"] == 1
    data = maximum_response(dict(literal=dict(normalization="softmax", null_mass=1., eps=.125)))
    assert data["shifted_null"] and data["mass_lower"] == 1
    x = torch.tensor([.6, .8], dtype=torch.double, requires_grad=True)
    window = x.new_tensor([1., .1])

    def value(detach):
        return segment_softmax(x, torch.tensor([0, 0]), 1, eps=.125, null_logit=x.new_tensor(0.),
                               envelope=window, detach_max=detach)

    y = value(False)
    diff, = torch.autograd.grad((y-value(True)).sum(), x)
    total = ((x[1]-x[0]).exp()*.1 + 1 + (-x[0]).exp() + .125)
    torch.testing.assert_close(diff[0], -.125*y.sum()/total)
    assert diff.abs().sum() <= data["shift_l1_bound"]


@pytest.mark.parametrize("eps,clamp", [(0., None), (.25, None), (0., 2.)])
def test_one_edge_shift_counterexample(eps, clamp):
    # For a singleton receiver, varying its only logit cannot change the value.
    # Detaching its maximum removes exactly the response that cancels the VJP.
    x = torch.tensor([.6], dtype=torch.double, requires_grad=True)
    index = torch.tensor([0])

    def value(detach):
        return segment_softmax(x, index, 1, eps=eps, clamp_min=clamp, detach_max=detach)

    total, partial = value(False), value(True)
    torch.testing.assert_close(total, partial)
    assert torch.autograd.grad(total, x)[0].item() == 0
    expected = eps / (1 + eps) ** 2 if clamp is None else 1 / clamp
    assert torch.autograd.grad(partial, x)[0].item() == pytest.approx(expected)


def test_null_mass_shares_the_shift():
    x = torch.tensor([1., -.5, .3], dtype=torch.double, requires_grad=True)
    null = x.new_tensor([.2], requires_grad=True)
    index = torch.tensor([0, 0, 0])

    def value(detach):
        return segment_softmax(x, index, 1, null_logit=null, detach_max=detach)

    _compare_responses(value(False), value(True), (x, null))


@pytest.mark.parametrize("backend", ["inline", "recipe"])
@pytest.mark.parametrize("name", ["tece", "equiformer"])
def test_live_attention_contracts(name, backend, monkeypatch):
    model = _potential(name, backend)

    def find(cls):
        return next(m for m in model.blocks.modules() if type(m) is cls)

    def reject(owner, key, replacement):
        with monkeypatch.context() as patch:
            patch.setattr(owner, key, replacement)
            report = analyze_symmetry(model)
            assert report["derivatives"]["gradient_consistency"] == "unknown"
            assert report.get("unsupported")

    if name == "tece":
        gate, product = find(SO2Gate), find(ComplexProductBasis).tp
        reject(gate, "expand_index", gate.expand_index.roll(1))
        reject(gate.tensor_act, "scale_factor", 1.)
        reject(product, "instructions", product.instructions[::-1])
        reject(product, "output_scales", product.output_scales.roll(1))
        reject(find(uvSO2Linear).ms_clinear[0], "weight_type", "invalid")
    else:
        embed = next(m for m in model.pre_sequence.modules() if type(m) is LinearRS)
        with monkeypatch.context() as patch:
            patch.setattr(embed, "bias_slices", [slice(1, 2)])
            assert analyze_symmetry(model)["derivatives"]["gradient_consistency"] == "unknown"
        layer = find(EquivariantLayerNormV2)
        reject(layer, "blocks", layer.blocks[::-1])
        reject(layer, "eps", -.1)
        reject(find(LinearRS), "bias_slices", [slice(1, 2)])
        product = find(TensorProductRescale).tp
        reject(product, "instructions", product.instructions[::-1])


def test_rescaled_irreps_norm_pullback():
    layer = EquivariantLayerNormV2("3x0e+2x1e").double()
    x = torch.randn(6, 9, dtype=torch.double, requires_grad=True)
    centered = x[:, :3] - x[:, :3].mean(-1, keepdim=True)
    vector = x[:, 3:].reshape(-1, 2, 3)
    a = centered / (centered.square().mean(-1, keepdim=True) + layer.eps).sqrt()
    b = vector / (vector.square().mean((1, 2), keepdim=True) + layer.eps).sqrt()
    expected = torch.cat((a * layer.affine_weight[:3] + layer.affine_bias,
                          (b * layer.affine_weight[3:, None]).flatten(1)), 1)
    _compare_responses(expected, layer(x), (x, *layer.parameters()))
