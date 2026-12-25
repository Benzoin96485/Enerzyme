"""Bounds, image conventions and force derivatives of mobile-site programs."""

from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.ops.sites import (
    site_candidates,
    site_neighbors,
    site_step,
    site_vectors,
    split_support,
)
from enerzyme.models.mp.recipe import check_recipe, load_recipe

HERE = Path(__file__).parents[2] / "enerzyme/config/recipes"


def test_site_ports_keep_sender_channel_fastest_and_use_images():
    _, blocks = check_recipe(load_recipe(HERE / "mobile_sites.yaml"))
    ports = blocks["interact"].ports
    assert ports["delta"].shape == (3, 4) and ports["support"].shape == (4,)
    left = torch.tensor([[[0.1, 0.4], [0.2, 0.1], [0.0, 0.0]]], dtype=torch.double)
    right = torch.tensor(
        [[[0.0, 0.2, 0.3], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.double
    )
    i = j = torch.tensor([0, 0])
    # Two images of the same owner pair. Geometry already includes the image.
    bond = torch.tensor(
        [[1.0, 0.0, 0.0], [-4.0, 0.0, 0.0]], dtype=torch.double
    ).unsqueeze(-1)
    ray, nv = site_vectors(left, bond, i)
    expected = left - bond
    torch.testing.assert_close((ray, nv), (expected, expected.norm(dim=1)))
    delta, dist, window = site_neighbors(left, right, bond, i, j, 3.0)
    reference = torch.stack(
        [expected[:, :, a] - right[:, :, b] for a in range(2) for b in range(3)], -1
    )
    torch.testing.assert_close((delta, dist), (reference, reference.norm(dim=1)))
    assert (window[0] > 0).all() and not window[1].any()


@pytest.mark.parametrize(
    "bad,match",
    [
        ("parent", "parent cutoff"),
        ("pruned", "parent cutoff"),
        ("incoming", "proven bounds"),
        ("outgoing", "declared site bound"),
        ("radius", "declared site bound"),
        ("memory", "memory"),
        ("axis", "bond_vector"),
        ("scalar", "polar auxiliary"),
    ],
)
def test_reject_unsafe_site_programs(bad, match):
    spec = load_recipe(HERE / "mobile_sites.yaml")
    body = spec["blocks"]["interact"]
    if bad == "parent":
        spec["cutoff"] = 4.99
    elif bad == "pruned":
        body["cutoff"] = 4.5
    elif bad == "incoming":
        del spec["site_bounds"]
    elif bad == "outgoing":
        body["returns"]["offset"] = "update"
    elif bad == "radius":
        body["ops"][-1][-1]["radius"] = 0.51
    elif bad == "memory":
        body["ops"][-1][-1]["memory"] = float("nan")
    elif bad == "axis":
        body["ops"][0][-2] = "direction"
    else:
        spec["site_bounds"]["x"] = 0.5
    with pytest.raises(ValueError, match=match):
        check_recipe(spec)


@pytest.mark.parametrize("n", [0, 1])
def test_empty_site_list(n):
    pos = torch.zeros(n, 3)
    graph = site_candidates(pos, torch.zeros(n, dtype=torch.long), 2.0)
    assert graph.size == n and graph.i.numel() == graph.j.numel() == 0
    torch.testing.assert_close(graph.sum(graph.displacement(pos)), pos)


def test_persistent_pairs_survive_reentry_and_keep_gradient_paths():
    pos = torch.zeros(4, 3, dtype=torch.double)
    pos[:, 0] = torch.tensor([0.0, 1.2, 2.4, 0.1])
    batch = torch.tensor([0, 0, 0, 1])
    motion = pos.new_tensor([0.0, 0.4, 0.4, 0.4])
    graph = site_candidates(pos, batch, 1.0, motion)
    assert list(zip(graph.i.tolist(), graph.j.tolist())) == [
        (0, 1),
        (1, 0),
        (1, 2),
        (2, 1),
    ]
    first, second = pos.clone(), pos.clone()
    first[1, 0] -= 0.3
    second[1, 0] += 0.3
    early, omitted = split_support(graph, [first], 1.0)
    both, unused = split_support(graph, [first, second], 1.0)
    assert both.active.tolist() == list(range(4)) and unused.i.numel() == 0
    assert (omitted.displacement(second).norm(dim=-1) < 1.0).all()
    late, _ = split_support(graph, [second], 1.0)
    memory = torch.arange(4.0, requires_grad=True)
    state = memory
    for step in (early, late, early):
        state = step.restore(state, 2 * state[step.active])
    scale = memory.new_tensor([4.0, 4.0, 2.0, 2.0])
    torch.testing.assert_close(state, scale * memory)
    torch.testing.assert_close(torch.autograd.grad(state.sum(), memory)[0], scale)


def test_zero_shift_is_smooth_and_radius_does_not_accumulate():
    origin = torch.zeros(2, 3, 2, dtype=torch.double, requires_grad=True)

    def motion(x):
        return site_step(origin, x, 0.4, 0.75)

    assert torch.autograd.gradcheck(motion, (origin.detach().clone().requires_grad_(),))
    assert torch.autograd.gradgradcheck(
        motion, (origin.detach().clone().requires_grad_(),)
    )
    update = torch.full_like(origin, 25.0)
    offset = origin
    for _ in range(8):
        offset = site_step(offset, update, 0.4, 0.75)
        assert (offset.norm(dim=1) <= 0.4 + 1.0e-12).all()
