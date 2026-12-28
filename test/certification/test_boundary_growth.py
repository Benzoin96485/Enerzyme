"""Domain, value and derivative estimates for compositions near a disappearing edge."""

import pytest

from enerzyme.models.mp.recipe import explain_continuity
from .test_boundary_limits import _edge, _gaps, _jump, _closes


def _lift(*operations, offset=5., power=2):
    return _edge(
        ["negative", "scale", "bond_length", -1.],
        ["inverse", "rsqrt_offset", "negative", offset],
        ["square", "mul", "inverse", "inverse"],
        ["fourth", "mul", "square", "square"],
        ["eighth", "mul", "fourth", "fourth"],
        *operations,
        ["window5", "power_window", "bond_length", dict(cutoff=5., power=power)],
        ["weight", "mul", "window5", "amplitude"],
    )


@pytest.mark.parametrize("offset,power,net", [(5., 2, 0), (5., 3, 1), (5., 4, 2), (5., 5, 3), (6., 2, 2)])
def test_shifted_square_root_has_a_domain_bound_but_can_still_grow(offset, power, net):
    # For offset 5 and t = 5 - r, this is t^(power-2) sqrt(1+t^4) / 5^power.
    model = _lift(["amplitude", "sqrt_offset", "eighth", 1.], offset=offset, power=power)
    (e0, f0), (e1, f1) = _gaps(model, 5., survivor=True)
    (_jump if net == 0 else _closes)(e0, e1)
    if net:
        (_jump if net == 1 else _closes)(f0, f1)
    for k in (0, 1, 2):
        report = explain_continuity(model, order=k)
        assert report["status"] == ("guarded" if k < net else "risk")
        assert any(c["power"] == net for c in report["checks"])
    witness, = [row for row in report["domains"] if row["operation"] == "sqrt_offset"]
    assert witness["result"] == "separated"
    growth = witness["growth"]
    p = -2 if offset == 5. else 0
    assert growth["order"] == p and growth["bounded"] is (p == 0)
    assert growth["derivative_orders"] == [p - 1, p - 2]


@pytest.mark.parametrize("op,net", [
    (["amplitude", "sqrt", "eighth"], 0),
    (["amplitude", "rsqrt_offset", "eighth", 1.], 4),
    (["amplitude", "divide_offset", "fourth", "eighth", 1.], 4),
])
def test_powers_of_a_proven_pole(op, net):
    model = _lift(op)
    report = explain_continuity(model, order=2)
    assert report["status"] == ("guarded" if net > 2 else "risk")
    assert any(c["power"] == net for c in report["checks"])


def test_nested_shifted_roots_halve_the_pole_order_at_each_call():
    model = _lift(
        ["inner", "sqrt_offset", "eighth", 2.],
        ["scaled", "scale", "inner", 3.],
        ["amplitude", "sqrt_offset", "scaled", 1.],
    )
    (e0, f0), (e1, f1) = _gaps(model, 5., survivor=True)
    _closes(e0, e1)
    _jump(f0, f1)
    assert explain_continuity(model, order=0)["status"] == "guarded"
    force = explain_continuity(model, order=1)
    assert force["status"] == "risk"
    assert [d["growth"]["order"] for d in force["domains"]] == [-.5, -2, -1]


@pytest.mark.parametrize("source", ["tanh", "unknown_leading_coefficient"])
def test_shift_does_not_recover_a_missing_asymptotic_bound(source):
    # tanh has a bounded value but this analysis has no derivative rule
    # at infinity. A learned coefficient can vanish on the contact.
    ops = ([["u", "tanh", "eighth"]] if source == "tanh" else
           [["coef", "linear", "bond_length", 1], ["u", "mul", "eighth", "coef"]])
    model = _lift(*ops, ["sq", "mul", "u", "u"], ["amplitude", "sqrt_offset", "sq", 1.])
    report = explain_continuity(model, order=1)
    assert report["status"] == "unknown"
    assert report["domains"][-1]["growth"]["derivative_orders"] is None
    assert any(c["reason"] == "unproved_growth" for c in report["checks"])
