"""Numerical invariants at radial boundaries and across precision changes."""

import math

import pytest
import torch

from enerzyme.models.layers.electrostatics import (
    ChargeConservationLayer,
    ElectrostaticEnergyLayer,
)
from enerzyme.models.layers.reduce import EnergyReduceLayer
from enerzyme.models.mp.basis.envelope import (
    bump_transition,
    cosine_transition,
    c3_cutoff_envelope,
    facto_pair_window,
    facto_polynomial_cutoff,
    polynomial_envelope,
    polynomial_p5_transition,
    polynomial_transition,
)
from enerzyme.models.mp.fusion_cost import program_signature
from enerzyme.models.mp.nn.field_norm import VecLayerNorm
from enerzyme.models.mp.ops.gaussian import gaussian_coulomb

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def derivatives(y, x):
    (g,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    (h,) = torch.autograd.grad(g.sum(), x)
    return y.detach(), g.detach(), h.detach()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "p,q,fn",
    [
        (3, 3, lambda x: polynomial_transition(x, 1.0)),
        (5, 3, lambda x: polynomial_p5_transition(x, 1.0)),
        (6, 4, lambda x: facto_polynomial_cutoff(x, 1.0)),
        (4, 4, c3_cutoff_envelope),
        *[
            (p, 3, lambda x, p=p: polynomial_envelope(x, 1.0, p))
            for p in (1, 3, 5, 6, 9)
        ],
    ],
)
def test_cutoff_tail_value_slope_curvature(p, q, fn, device):
    x = (
        1 - torch.arange(-2, 4097, dtype=torch.float32, device=device) * 2**-24
    ).requires_grad_()
    y, g, h = derivatives(fn(x), x)
    assert (y >= 0).all() and (g <= 0).all()
    assert not any(t[:3].count_nonzero() for t in (y, g, h))
    t = x[3:].detach().double()
    u = 1 - t
    k = math.factorial(p + q - 1) / (math.factorial(p - 1) * math.factorial(q - 1))
    value = u**q * sum(math.comb(q + i - 1, i) * t**i for i in range(p))
    slope = -k * t ** (p - 1) * u ** (q - 1)
    curvature = k * t ** (p - 2) * u ** (q - 2) * ((q - 1) * t - (p - 1) * u)
    for v, ref in zip((y, g, h), (value, slope, curvature)):
        torch.testing.assert_close(v[3:].double(), ref, rtol=2e-6, atol=0.0)


def test_polynomial_cutoff_dynamic_radii_and_facto_complement():
    d = torch.tensor([0.04, 0.5, 0.81, 1.15], dtype=torch.double, requires_grad=True)
    radii = torch.ones_like(d, requires_grad=True)

    def fn(x, r):
        return polynomial_envelope(x, r, 6)

    assert torch.autograd.gradgradcheck(fn, (d, radii))
    tiny = torch.tensor([1e-4, 1e-3], dtype=torch.float32)
    value = facto_pair_window(tiny, 6.0, 1.0)
    assert (value > 0).all()
    x = tiny.double()
    ref = x**6 * (84 - 216 * x + 189 * x**2 - 56 * x**3)
    torch.testing.assert_close(value.double(), ref, atol=0.0, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_erf_coulomb_coincidence_and_switch(device, dtype):
    u = torch.tensor(
        [0.0, 1e-12, 4e-4, 4.89e-4, 0.02, 0.24999, 0.25, 0.25001, 0.5],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    z = u.detach().double().requires_grad_()
    ref = sum(
        2 / math.sqrt(math.pi) * (-z) ** k / (math.factorial(k) * (2 * k + 1))
        for k in range(18)
    )
    expected = derivatives(ref, z)
    v, slope = gaussian_coulomb(u, 1.0, with_derivative=True)
    tol = 5e-6 if dtype == torch.float32 else 2e-14
    for got, target in zip(derivatives(v, u), expected):
        torch.testing.assert_close(got.double(), target, rtol=0.0, atol=tol)
    torch.testing.assert_close(slope.double(), expected[1], rtol=0.0, atol=tol)
    d = torch.cat((u.detach().sqrt(), u.new_tensor([1.0e8]))).requires_grad_()
    phi = ElectrostaticEnergyLayer._erf_potential(d, 1.0)
    grad = torch.autograd.grad(phi.sum(), d, create_graph=True)[0]
    shift, g = ElectrostaticEnergyLayer._erf_shifts(d, 1.0)
    torch.testing.assert_close(phi, shift)
    torch.testing.assert_close(g, grad, atol=tol, rtol=tol)
    assert torch.isfinite(grad).all() and grad[0] == 0
    h = torch.autograd.grad(grad.sum(), d)[0]
    assert torch.isfinite(h).all()
    torch.testing.assert_close(
        h[0], h.new_tensor(-4 / (3 * math.sqrt(math.pi))), rtol=tol, atol=tol
    )


def test_erf_coulomb_trainable_width():
    d = torch.tensor([0.0, 0.01, 1.7], dtype=torch.double, requires_grad=True)
    scale = torch.tensor([0.6, 0.5, 1.2], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradgradcheck(gaussian_coulomb, (d, scale))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kind", ["rms", "max_min"])
def test_reduced_precision_vector_field_norm_preserves_zero_channels(dtype, kind):
    norm = VecLayerNorm(3, False, kind).to(dtype)
    x = torch.zeros(2, 3, 3, dtype=dtype)
    x[0, 0, 0] = 0.25
    x[0, 2, 2] = 0.5
    x.requires_grad_()
    out = norm(x)
    assert out.dtype == dtype and torch.isfinite(out).all()
    assert not out[1].count_nonzero()
    (grad,) = torch.autograd.grad(out.float().square().sum(), x)
    assert torch.isfinite(grad).all()


@pytest.mark.parametrize("device", DEVICES)
def test_local_accumulation_energy_and_charge(device):
    seg = torch.tensor([0, 0, 0, 2], device=device)
    counts = [3, 0, 1]
    z = torch.ones_like(seg)
    native, wide = EnergyReduceLayer(), EnergyReduceLayer("float64")
    assert program_signature(native) != program_signature(wide)
    a = torch.tensor(
        [2**25, 1.0, -(2**25), 4.0],
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    # A shared one-dimensional physical term applies to every head.
    extra = torch.tensor(
        [[0.25, -0.25]] * 4, device=device, dtype=torch.float32, requires_grad=True
    )
    result = wide.get_output(Ea=a, E_pol_a=extra, batch_seg=seg, N=counts, Za=z)
    expected = native.get_output(
        Ea=a.double(), E_pol_a=extra.double(), batch_seg=seg, N=counts, Za=z
    )
    for k in ("Ea", "E"):
        torch.testing.assert_close(result[k], expected[k].float(), atol=0, rtol=0)
    assert result["E"][0].tolist() == [1.75, 0.25]
    for value in torch.autograd.grad(result["E"].sum(), (a, extra)):
        assert value.dtype == torch.float32 and value.isfinite().all()

    charge = ChargeConservationLayer("float64")
    target = a.new_tensor([0.25, 0.0, 2.0], requires_grad=True)
    qa = torch.stack((a, -a), dim=1)
    result = charge.get_output(z, qa, target, seg, counts)
    expected = ChargeConservationLayer().get_output(
        z, qa.double(), target.double(), seg, counts
    )
    for k in ("Q", "Qa"):
        torch.testing.assert_close(result[k], expected[k].float(), atol=0, rtol=0)
    assert result["Q"][0].tolist() == [1.0, -1.0]
    assert result["Qa"][-1].tolist() == [2.0, 2.0]
    assert torch.autograd.grad(result["Qa"].sum(), target)[0].tolist() == [
        2.0,
        0.0,
        2.0,
    ]


@pytest.mark.parametrize("cls", [EnergyReduceLayer, ChargeConservationLayer])
def test_local_precision_config_and_fullgraph(cls):
    with pytest.raises(ValueError, match="accumulation_precision"):
        cls("float16")
    layer = cls("float64")
    values = dict(
        Za=torch.ones(5, dtype=torch.long),
        batch_seg=torch.tensor([0, 0, 1, 1, 1]),
        N=[2, 3],
    )
    v = torch.arange(5.0, dtype=torch.float32, requires_grad=True)
    if cls is EnergyReduceLayer:
        values.update(Ea=v.square(), E_ele_a=v)
    else:
        values.update(Qa=v.square(), Q=torch.tensor([1.0, 2.0]))
    out = torch.compile(layer, backend="eager", fullgraph=True)(values)
    expected = layer(values)
    torch.testing.assert_close(out, expected)
    key = "E" if cls is EnergyReduceLayer else "Qa"
    (grad,) = torch.autograd.grad(out[key].square().sum(), v, create_graph=True)
    assert torch.isfinite(torch.autograd.grad(grad.sum(), v)[0]).all()


@pytest.mark.parametrize("device", DEVICES)
def test_pointwise_screen_detects_cancellation_in_three_product_so2(device):
    from enerzyme.models.mp.calibration import compare_snapshots
    from enerzyme.models.mp.equivariant.so2.program import _gauss, _packed, _separate

    pair = torch.tensor([[[1.0], [0.0]]], device=device, dtype=torch.float32)
    weight = torch.tensor([[1.0], [2.0**24]], device=device, dtype=torch.float32)

    def snapshot(fn):
        return {"pair": torch.stack(fn(pair, weight), 1)}, {}

    base = snapshot(_separate)
    assert compare_snapshots(base, snapshot(_packed), 1e-4)["verified"]
    problem = compare_snapshots(base, snapshot(_gauss), 1e-4)
    assert problem["errors"]["outputs_scaled"] < 1e-4
    assert not problem["verified"]
    assert problem["outputs"]["worst"]["index"] == 0


@pytest.mark.parametrize("bound", [False, True])
def test_wide_readout_fullgraph_charge_force_training(bound):
    from enerzyme.models.layers.compiled_grad import (
        _post_pair_indices,
        _prepare_radius_graph,
        forward_with_coordinate_gradients,
    )
    from enerzyme.models.presets import default_params
    from enerzyme.diagnostics.harness import build, make_batch, random_molecules

    params, layers = default_params("schnet")
    params.update(dim_embedding=16, num_rbf=7)
    if bound:
        params["block_backend"] = "recipe"
    next(layer for layer in layers if layer["name"] == "Core")["params"].update(
        hidden_channels=16, num_interactions=2
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(141)
        original = build("schnet", layers, params).float().train()
        next(layer for layer in layers if layer["name"] == "ChargeConservation")[
            "params"
        ] = dict(accumulation_precision="float64", include_readout=True)
        wide = build("schnet", layers, params).float().train()
    wide.load_state_dict(original.state_dict(), strict=True)
    assert original.state_dict().keys() == wide.state_dict().keys()
    assert original.head.readout[-1]._wide_bias is False
    assert wide.head.readout[-1]._wide_bias
    assert program_signature(wide) != program_signature(original)
    data = make_batch(random_molecules(18, [6, 5]), torch.float32)

    def step(compiled):
        wide.zero_grad(set_to_none=True)
        inputs = {
            k: v.detach().clone() if torch.is_tensor(v) else v for k, v in data.items()
        }
        inputs["Ra"].requires_grad_()
        if compiled:
            edges, topology = _prepare_radius_graph(wide, inputs)
            pairs = _post_pair_indices(wide, inputs)
            run = torch.compile(
                forward_with_coordinate_gradients, backend="eager", fullgraph=True
            )
            out = run(wide, inputs, edges, topology, pairs)
        else:
            out = wide(inputs)
        for k in ("E", "Ea", "Fa", "Q", "Qa"):
            assert out[k].dtype == torch.float32 and out[k].isfinite().all()
        (out["E"].square().mean() + out["Fa"].square().mean()).backward()
        return {k: out[k] for k in ("E", "Fa", "Qa")}, wide.head.readout[
            -1
        ].bias.grad.clone()

    eager, compiled = step(False), step(True)
    torch.testing.assert_close(eager, compiled, atol=5e-6, rtol=5e-5)
    wide = wide.double()
    check = wide(make_batch(random_molecules(18, [6, 5]), torch.float64))
    assert check["Q"].dtype == check["Qa"].dtype == torch.float64


def test_wide_readout_rejects_unsupported_path():
    with pytest.raises(ValueError, match="requires accumulation_precision"):
        ChargeConservationLayer(include_readout=True)
    with pytest.raises(ValueError, match="final biased dense readout"):
        ChargeConservationLayer("float64", include_readout=True, built_layers=[])


def test_centered_shared_bias_derivative_matches_analytic_projection():
    from enerzyme.models.presets import default_params
    from enerzyme.diagnostics.harness import build

    params, layers = default_params("schnet")
    next(layer for layer in layers if layer["name"] == "ChargeConservation")[
        "params"
    ] = dict(accumulation_precision="float64", include_readout=True)
    model = build("schnet", layers, params).float()
    final = model.head.readout[-1]
    affine, conserve = model.post_sequence[:2]
    z = torch.tensor([1, 1, 6, 8, 8, 8, 6])
    with torch.no_grad():
        affine.scales["Qa"].fill_(1)
        affine.scales["Qa"][6] = 1 + 2**-16
    # A constant probe would annihilate the shared bias exactly. Only the
    # small species-dependent part survives after subtracting the mean.
    probe = torch.tensor([1e6, 1e6 + 1, 1e6 - 2, 1e6, 1e6, 1e6 + 3, 1e6 - 1])
    raw = final(torch.zeros(len(z), final.weight.shape[1]))
    outputs = affine.get_output(z, Ea=raw[:, 0], Qa=raw[:, 1])
    assert outputs["Ea"].dtype == torch.float32 and outputs["Qa"].dtype == torch.float64
    corrected = conserve.get_output(z, outputs["Qa"], N=[len(z)])["Qa"]
    (grad,) = torch.autograd.grad((corrected * probe).sum(), final.bias)
    expected = (
        (probe.double() - probe.double().mean())
        * affine.scales["Qa"][z].detach().double()
    ).sum()
    torch.testing.assert_close(grad[1].double(), expected, atol=1e-9, rtol=0)


@pytest.mark.parametrize("transition", [bump_transition, cosine_transition])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("start", [0., .75])
def test_scaled_window_endpoints_and_poles(transition, dtype, start):
    # Test strict endpoint derivatives and a tensor cuton with value zero.
    # One value lies at the pole of the unmasked bump on the negative side.
    distance = torch.tensor([2 * start - 5, -.1, start, 1.3, 4.5, 5., 5.1], dtype=dtype, requires_grad=True)
    cuton = torch.tensor(start, dtype=dtype, requires_grad=True)

    def evaluate(c):
        value = transition(distance, 5., c)
        dx, = torch.autograd.grad(value.sum(), distance, create_graph=True)
        ddx, = torch.autograd.grad(dx.sum(), distance)
        return torch.stack((value, dx, ddx))

    result = evaluate(start)
    torch.testing.assert_close(evaluate(cuton), result, atol=0, rtol=0)
    assert result[0].tolist()[:3] == [1.] * 3 and result[0].tolist()[-2:] == [0.] * 2
    assert (result[1:, [0, 1, 2, 5, 6]] == 0).all() and torch.isfinite(result).all()
    dt, = torch.autograd.grad(transition(distance, 5., cuton).sum(), cuton)
    torch.testing.assert_close(dt, (result[1] * (distance - 5.) / (5. - start)).sum())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("exponent", [1, 5, 7])
def test_inverse_distance_window_keeps_its_triple_zero(device, exponent):
    from enerzyme.models.mp.basis.envelope import DimeNetEnvelope

    # Include the closest FP32 distance inside the cutoff and the cutoff itself.
    x = (1 - torch.arange(-2, 4097, device=device, dtype=torch.float32) * 2**-24).requires_grad_()
    y, g, h = derivatives(DimeNetEnvelope(exponent)(x), x)
    assert not any(t[:3].count_nonzero() for t in (y, g, h))
    assert (y[3:] > 0).all() and (g[3:] < 0).all() and (h[3:] > 0).all()
    r = x[3:].detach().double().requires_grad_()
    tail = (1 - r)**3 * sum(math.comb(i + 2, 2) * r**i for i in range(exponent + 1)) / r
    for actual, expected in zip((y, g, h), derivatives(tail, r), strict=True):
        torch.testing.assert_close(actual[3:].double(), expected, rtol=2e-6, atol=0.)
