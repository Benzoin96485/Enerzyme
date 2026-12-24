"""Precision interventions restore model state, with additive and interacting controls."""

from collections import Counter

import pytest
import torch

from scripts.rotation_orbit.ethanol import recipe
from scripts.rotation_orbit.precision import COORDINATE, FRAMES, REGIONS, marginal_costs, placement, policies, subsets


def test_precision_marginals():
    names = ("i", "j", "k")
    values = {frozenset(s): 13 + 3*("i" in s) - ("j" in s) + 4*({"i", "k"} <= set(s)) for s in subsets(names)}
    assert marginal_costs(values, names) == pytest.approx(dict(i=5, j=-1, k=2))
    values.pop(frozenset())
    with pytest.raises(ValueError):
        marginal_costs(values, names)
    assert len(list(policies(REGIONS+FRAMES, 0))) == 128
    repeats = Counter((active, raw) for active, raw, _ in policies(REGIONS+FRAMES, 3))
    assert repeats[(), True] == repeats[REGIONS+FRAMES, True] == repeats[("wigner",), False] == 3
    all_regions = REGIONS + FRAMES + COORDINATE
    assert len(list(policies(all_regions, 0))) == 256
    assert [s for s, raw, _ in policies(all_regions, 1) if raw] == [(), REGIONS+FRAMES]


def test_precision_scopes_restore_on_exception():
    model = recipe().float().eval()
    frame, = model.requires.rotations
    original = frame.backend.project
    head = model.post_sequence[0].head
    old = head.forward
    with pytest.raises(RuntimeError, match="stop"):
        with placement(model, ("readout",), device="cpu", frames=True) as calls:
            assert original != frame.backend.project
            head(torch.ones(2, model.recipe_spec["channels"]))
            assert calls == {"readout": 1}
            raise RuntimeError("stop")
    assert head.forward == old and original == frame.backend.project
    with pytest.raises(ValueError):
        with placement(model, ("invalid",)):
            pass


def test_feature_cast_changes_the_affine_vjp_even_with_identical_values():
    from scripts.rotation_orbit.readout import intervention

    head = recipe().float().post_sequence[0].head
    old = head.forward
    x = torch.linspace(-1., 1., head.weight.shape[1]).requires_grad_()
    rows = {}
    for mode in ("fp32", "values", "feature", "weight", "amp"):
        with intervention(head, mode):
            y = head(x)
            rows[mode] = (y.detach(), torch.autograd.grad(y.sum(), x)[0])
    assert head.forward == old
    assert torch.equal(rows["values"][0], rows["feature"][0])
    assert torch.equal(rows["values"][1], rows["fp32"][1])
    for mode in ("feature", "amp"):
        assert torch.equal(rows[mode][1], rows["weight"][1])
        assert not torch.equal(rows[mode][1], rows["fp32"][1])
