"""Joint forward and backward bounds, including independent local perturbations."""

from fractions import Fraction
from itertools import product
import json

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from .test_roundoff_transfer import analyze

flint = pytest.importorskip("flint")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_signed_tape_encloses_all_256_perturbation_vertices(dtype):
    from enerzyme.models.mp.recipe.roundoff_fx import balls
    from enerzyme.models.mp.recipe.roundoff_joint import Joint

    def expression(x):
        a = x+1.
        b = x-.25
        c = a*b
        d = b/a
        h = c*d-b*b
        return h, h+a

    x = torch.tensor([1.75], dtype=dtype)
    graph = make_fx(expression)(x)
    u = Fraction(1, 2**(24 if dtype == torch.float32 else 53))

    def evaluate(errors):
        a = Fraction(11, 4)*(1+errors[0])
        b = Fraction(3, 2)*(1+errors[1])
        c = a*b*(1+errors[2])
        d = b/a*(1+errors[3])
        h = (c*d*(1+errors[4])-b*b*(1+errors[5]))*(1+errors[6])
        return h, (h+a)*(1+errors[7])

    with flint.ctx.workprec(240):
        engine = Joint(graph, dtype, 4, 2)
        outputs = engine.run(balls(x))
        upper = [engine.reverse(t)[0].item().upper() for t in outputs]
        ideal = evaluate([Fraction(0)]*8)
        for signs in product((-u, u), repeat=8):
            for k, value in enumerate(evaluate(signs)):
                delta = abs(value-ideal[k])
                assert outputs[k].item().contains(flint.fmpq(value.numerator, value.denominator))
                assert upper[k] >= flint.arb(flint.fmpq(delta.numerator, delta.denominator)).upper()
        assert upper[0] < outputs[0].item().rad()


def test_second_order_remainder_survives_a_zero_linearization():
    from enerzyme.models.mp.recipe.roundoff_fx import balls
    from enerzyme.models.mp.recipe.roundoff_joint import Joint

    def expression(x):
        d = (x+1.) - (x*2.)
        return d*d

    x = torch.ones((1, 1))
    engine = Joint(make_fx(expression)(x), x.dtype, 4, 4)
    with flint.ctx.workprec(160):
        result = engine.run(balls(x))
        upper = engine.reverse(result)[0].item()
        # Send the first two rounding errors in opposite directions.
        assert upper >= (4.*2.**-24)**2


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("fn", [
    lambda x: (x.softmax(-1)*x.square()).sum(),
    lambda x: torch.nn.functional.layer_norm(x, (3,)).cos(),
    lambda x: torch.nn.functional.silu(x)*torch.tanh(x),
    lambda x: torch.nn.functional.softplus(x)/(x.square()+1.),
    lambda x: torch.nn.functional.softplus(x, beta=.5) * torch.nn.functional.gelu(x),
    lambda x: torch.add(x.relu(), x.exp(), alpha=-.3),
    lambda x: (x.T @ x).square() + (x.T @ x)*x.sum(),
    lambda x: (x.expand(4, -1, -1).mean(0) * x.sigmoid()).square(),
    lambda x: torch.linalg.cross(x, x.roll(1, 0)).sin(),
    lambda x: x[[0, 0, 1]].square() + x.index_select(0, torch.tensor([1, 0, 0])).cos(),
    lambda x: torch.stack([x, x.roll(1, 0)]).bmm(torch.stack([x.T, x.T])).cos(),
    lambda x: torch.sin(x) * (x > 0),
    lambda x: torch.complex(x, x+1.).angle(),
    lambda x: x.double().mean(-1).to(x.dtype),
])
def test_full_directional_enclosures_include_actual_energy_and_force(fn, dtype):
    report = analyze(fn, dtype=dtype, elementary_units=8, joint_block_size=2)
    assert "saved_forward" not in report
    q = report["propagated"]
    assert q["status"] == "conditional", q.get("reason")
    assert q["ellipsoids"]["block_size"] == 2
    detail = q["joint_transfer"]
    for k in ("E", "Fa"):
        for metric in ("frobenius", "max_abs"):
            assert q[k][metric] == min(detail["interval"][k][metric], detail["signed"][k][metric])
            assert q[k][metric] >= report["observed"][k][metric+"_lower"]
    json.dumps(q, allow_nan=False)


def test_joint_options_and_saved_operands_are_distinct():
    for value in (0, -1, 16., True, 257):
        with pytest.raises(ValueError, match="joint_block_size"):
            analyze(torch.sin, elementary_units=4, joint_block_size=value)
    with pytest.raises(ValueError, match="elementary_units"):
        analyze(torch.sin, joint_block_size=16)
    r = analyze(torch.sin, elementary_units=4, joint_block_size=3, adjoint_block_size=2)
    assert r["propagated"]["ellipsoids"]["block_size"] == 3
    assert r["saved_forward"]["transfer"]["ellipsoids"]["block_size"] == 2
