"""A full projection blend must reproduce both standalone endpoints."""

import pytest
import torch

from enerzyme.models.mp.recipe import measure_grid_response


@pytest.mark.parametrize("version", [2, 3])
def test_grid_derivative_has_signed_sites_and_small_full_replay_residual(version):
    pytest.importorskip("flint")
    from enerzyme.certification._witness import rotations
    from scripts.rotation_orbit.__main__ import build_recipe_model, example, tables
    from scripts.rotation_orbit.ethanol import recipe
    from scripts.rotation_orbit.resolution import V2, variant
    from scripts.rotation_orbit.validation import predictions

    m = build_recipe_model(V2) if version == 2 else recipe()
    graph = example("molecule")
    original = {k: (v, v.clone()) for k, v in m.named_buffers()}
    q = next(rotations(1))
    rows = measure_grid_response(m, graph, torch.stack([q, torch.eye(3).double()]),
                                 resolution=(16, 17) if version == 2 else None)
    row = rows[0]
    assert row["status"] == "linearization"
    assert len(row["sites"]) == 4 and rows[1]["observed"]["Fa"] == 0.
    a, b = predictions(m, graph, 1.), predictions(m, graph, 1., q)
    for k, u, v in zip(("E", "Fa"), a, b, strict=True):
        assert row["observed"][k] == pytest.approx(float((v-u).norm()), abs=1.e-13)
        assert row["predicted"][k] <= row["separate_sum"][k] + 1.e-14
    assert row["residual"]["Fa"] < max(1.e-12, .01*row["observed"]["Fa"])
    for name, value in m.named_buffers():
        old, snapshot = original[name]
        assert value is old and torch.equal(value, snapshot)
    assert all(p.grad is None for p in m.parameters())
    with pytest.raises(ValueError, match="proper"):
        measure_grid_response(m, graph, -torch.eye(3))
    if version == 2:
        m = variant(V2, m, local=16, world=16, precise=True)
    else:
        tables(m, True)
    ref = predictions(m, graph, 1.), predictions(m, graph, 1., q)
    for k, u, v in zip(("E", "Fa"), *ref, strict=True):
        assert row["reference"][k] == pytest.approx(float((v-u).norm()), abs=1.e-13)
