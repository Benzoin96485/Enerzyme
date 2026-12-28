"""Offline development audits use a tiny synthetic graph in CI."""

import json

import numpy as np
import pytest
import torch

from scripts.rotation_orbit import backend, compare, ethanol, masks


@pytest.fixture
def example():
    gen = torch.Generator().manual_seed(28)
    coords = torch.rand((1, 9, 3), dtype=torch.double, generator=gen)*2.4
    data = dict(z=torch.tensor([6, 6, 8, 1, 1, 1, 1, 1, 1]), coords=coords,
                energies=torch.tensor([3.]), forces=torch.zeros_like(coords), mean=2., scale=5.)
    return ethanol.batch(data, [0])


def test_holdout_stays_in_training_pool():
    pool = np.arange(1000)
    test = pool + 3000
    train, validation = ethanol.partition(pool, test)
    assert (len(train), len(validation)) == (250, 50)
    assert not np.intersect1d(train, validation).size
    assert np.isin(np.r_[train, validation], pool).all()
    assert np.array_equal(validation, ethanol.partition(pool, test[::-1])[1])
    with pytest.raises(ValueError, match="overlap"):
        ethanol.partition(pool, pool+500)
    for bad in (np.zeros_like(pool), pool-1, pool[:999], pool.astype(float)):
        with pytest.raises(ValueError, match="Invalid"):
            ethanol.partition(bad, test)


def test_batch_rejects_noninterior_pairs():
    for a in (0., 5., float("nan")):
        with pytest.raises(ValueError, match="interior"):
            ethanol.batch(dict(coords=torch.tensor([[[0., 0., 0.], [a, 0., 0.]]]),
                               z=torch.ones(2, dtype=torch.long)), [0])


def test_grid_replay_keeps_the_bound_eval_program(example):
    pytest.importorskip("flint")
    from enerzyme.certification._orbit.inputs import Graph
    from scripts.rotation_orbit.__main__ import tables

    model = ethanol.recipe().eval()
    grid = model.blocks[1].fn.op_act.so3_grid
    default = grid.to_grid_mat.clone()
    tables(model, True)
    assert grid is model.blocks[1].fn.op_act.so3_grid and not grid.training
    assert not torch.equal(grid.to_grid_mat, default)
    Graph(model, example[0])
    tables(model, False)
    assert torch.equal(grid.to_grid_mat, default)

    # An edited table may encode a different transform. Refuse to overwrite
    # it and leave the other grids alone too.
    grid.from_grid_mat[0, 0] += .1
    with pytest.raises(ValueError, match="Unrecognized coefficients"):
        tables(model, True)
    assert torch.equal(grid.to_grid_mat, default)


@pytest.mark.parametrize("family", ["v2", "v3"])
def test_development_checkpoint_identifies_recipe_and_preserves_original_grid(example, tmp_path, family):
    from enerzyme import rebuild_precision_tables

    source = ethanol.recipe(family=family)
    path, checkpoint = tmp_path / "data.pt", tmp_path / "model.pt"
    torch.save({"scale": 1.0}, path)
    meta = dict(config=ethanol.digest(ethanol.RECIPES[family]), data=ethanol.digest(path),
                channels=ethanol.WIDTH, source=ethanol.SOURCE)
    # Historical V3 checkpoints identified the recipe by the config digest alone.
    if family == "v2":
        meta["family"] = family
    torch.save(dict(metadata=meta, state=source.state_dict()), checkpoint)
    _, restored = ethanol.load(path, checkpoint, family=family)
    with pytest.raises(ValueError, match="mismatch"):
        ethanol.load(path, checkpoint, family="v2" if family == "v3" else "v3")
    x, _ = example
    before = ethanol.forward(source, x)
    refined, changes = rebuild_precision_tables(restored, quadrature_order=11)
    assert changes["quadrature"] and not changes["unmatched"]
    assert torch.equal(before["Fa"], ethanol.forward(restored, x)["Fa"])
    assert torch.isfinite(ethanol.forward(refined, x)["Fa"]).all()


@pytest.mark.parametrize("family,archived", [("v2", False), ("v3", False), ("v3", True)])
def test_export_for_ordinary_checkpoint_commands_preserves_inputs_and_weights(example, tmp_path, family, archived):
    from enerzyme.certification import load_model, molecular_graph
    from enerzyme.certification.frames import frames

    x, _ = example
    count = ethanol.TRAIN + ethanol.VALIDATION
    coords = x["Ra"].repeat(count, 1, 1)
    coords[-1, 0, 1] += .01
    path, checkpoint, folder = tmp_path / "data.pt", tmp_path / "model.pt", tmp_path / "audit"
    torch.save(dict(z=x["Za"], coords=coords, ids=torch.arange(count), energies=torch.zeros(count),
                    forces=torch.zeros_like(coords), mean=2., scale=5.), path)
    original = ethanol.RECIPES[family]
    config = None
    if archived:
        config = tmp_path / "earlier.yaml"
        config.write_text(original.read_text().replace("edge_sign: 1", "edge_sign: -1"))
        assert ethanol.digest(config) != ethanol.digest(original)
    source = ethanol.recipe(family=family, config=config)
    meta = dict(config=ethanol.digest(config or original), data=ethanol.digest(path),
                channels=ethanol.WIDTH, source=ethanol.SOURCE, family=family)
    torch.save(dict(metadata=meta, state=source.state_dict()), checkpoint)
    if archived:
        with pytest.raises(ValueError, match="frame convention"):
            compare.variants(source)
        with pytest.raises(ValueError, match="mismatch"):
            ethanol.export(path, checkpoint, folder, family=family)
    info = ethanol.export(path, checkpoint, folder, family=family, config=config)
    assert json.loads((folder / "metadata.json").read_text()) == info
    assert info["ids"] == list(range(ethanol.TRAIN, count))
    assert info["scale"] == 5. and info["mean"] == 2.
    model = load_model(folder / "model.yaml", checkpoint=checkpoint)
    items = list(frames(folder / "validation.jsonl", None, True))
    assert len(items) == ethanol.VALIDATION
    labeled = folder / "validation.npz"
    assert info["labels"] == ethanol.digest(labeled)
    targets = list(frames(labeled, None, True, with_labels=True))
    assert len(targets) == len(items)
    for offset, frame in (items[0], items[-1]):
        graph = molecular_graph(frame)
        expected = dict(x, Ra=coords[ethanol.TRAIN+offset])
        label = targets[offset][1]
        assert label["E"] == 0. and np.all(label["Fa"] == 0.)
        assert np.array_equal(label["Ra"], expected["Ra"].numpy())
        for k in ("Ra", "Za", "idx_i", "idx_j", "offsets"):
            assert torch.equal(graph[k], expected[k])
        assert torch.equal(ethanol.forward(source, expected)["Fa"], ethanol.forward(model, graph)["Fa"])
    with pytest.raises(FileExistsError):
        ethanol.export(path, checkpoint, folder, family=family, config=config)


def test_identical_weights_and_mixed_gradients(example):
    inputs, labels = example
    assert inputs["idx_i"].shape == (72,)
    assert labels["E"].item() == pytest.approx(.2)
    source = ethanol.recipe()
    # Perturb two nonpersistent grid buffers. Parameter alignment alone
    # would leave the native and recipe models with different functions.
    source.blocks[1].fn.op_grid.matrix.mul_(1.01)
    source.blocks[2].fn.op_coefficients.matrix.mul_(.98)
    models = compare.variants(source)
    results = {}
    for key, m in models.items():
        params = compare.ordered_parameters(m, key)
        values = compare.run_step(m.train(), params, inputs, labels, True)
        assert values["grad_force_loss"].norm() > 0
        torch.testing.assert_close(values["grad_force_loss"] + ethanol.ENERGY_WEIGHT*values["grad_energy_loss"],
                                   values["grad_joint"], rtol=1.e-10, atol=1.e-10)
        results[key] = values
    for name in ("plain", "optimized"):
        report = compare.metrics(results["native"], results[name], 5.)
        assert max(row["scaled_max"] for row in report.values()) < 1.e-9


def test_validation_preserves_frame_identity_and_compares_both_grids(example):
    pytest.importorskip("flint")
    from scripts.rotation_orbit.validation import validation_rows

    inputs, _ = example
    count = ethanol.TRAIN + ethanol.VALIDATION
    coords = inputs["Ra"].expand(count, 9, 3)
    ids = torch.arange(count)
    data = dict(z=inputs["Za"], coords=coords, forces=torch.zeros_like(coords), ids=ids,
                old_indices=ids+100, energies=torch.zeros(count), mean=0., scale=2.)
    row = next(validation_rows(data, ethanol.recipe(), 2, dtype=torch.float32, size=1))
    assert row["index"] == ethanol.TRAIN and row["original_index"] == ethanol.TRAIN+100
    for key in ("stored", "fp64"):
        assert row[key]["max_E_rotation"] >= 0 and row[key]["max_Fa_rotation"] >= 0
    assert row["E_change"] == abs(row["stored"]["nominal_E"] - row["fp64"]["nominal_E"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_autocast_on_matching_native_and_recipe_weights(example):
    inputs, labels = example
    inputs = {k: (v.float() if v.is_floating_point() else v).cuda() if torch.is_tensor(v) else v
              for k, v in inputs.items()}
    labels = {k: v.cuda().float() for k, v in labels.items()}
    for key, m in compare.variants(ethanol.recipe()).items():
        model = m.cuda().float().train()
        values = compare.run_step(model, compare.ordered_parameters(model, key), inputs, labels, True,
                                  autocast=True)
        assert all(t.isfinite().all() for t in values.values())
        assert values["grad_force_loss"].norm() > 0


def test_screen_includes_units_and_unused_parameter_checks():
    zero = torch.zeros(2)
    ref = dict(E=zero, grad_joint=zero, grad_joint_used=zero.bool())
    obs = dict(ref, E=zero + .5e-4, grad_joint=zero + .5e-4)
    measured = compare.metrics(ref, obs, 5.)
    assert measured["E"]["above_screen"] == 2 and measured["grad_joint"]["above_screen"] == 0
    with pytest.raises(ValueError, match="unused"):
        compare.metrics(ref, dict(obs, grad_joint_used=~zero.bool()), 5.)
    with pytest.raises(ValueError, match="Nonfinite"):
        compare.metrics(ref, dict(obs, E=zero/zero), 5.)


@pytest.mark.parametrize("optimized", [False, True])
def test_exact_polynomial_and_second_derivative(optimized):
    """Use dyadic coefficients so the mixed derivative has an exact FP64 control."""
    from fractions import Fraction

    from enerzyme.models.mp.ops.rotated_sum import rotated_sum

    edges = 32
    # A signed dyadic coordinate per edge, all 3 inputs depend on it.
    x = [Fraction((73*i) % 257 - 128, 256) for i in range(edges)]
    theta = [Fraction(k, 8) for k in (2, -3, 4, 1)]
    v = [Fraction(9*k, 16) for k in (1, -2, 3, -4)]
    phi = sum(a*b for a, b in zip(theta, v, strict=True))
    cubic = sum(t*t*(1+t/2) for t in x)
    slope = [2*t + 3*t*t/2 for t in x]
    square = sum(t*t for t in slope)

    def tensor(values):
        return torch.tensor([float(t) for t in values], dtype=torch.double)

    expected = dict(E=tensor([phi*cubic]), F=tensor([-phi*s for s in slope]),
                    grad_E=tensor([a*cubic for a in v]), grad_force_loss=tensor([a*phi*square for a in v]))
    x = tensor(x).requires_grad_()
    theta = tensor(theta).requires_grad_()
    receiver = torch.arange(edges) // 8
    coefficients = torch.tensor([1, -2, 3, -4], dtype=torch.double).repeat_interleave(16)
    local = (torch.arange(9, dtype=torch.double)[:, None] - 3) * coefficients / 16
    perm = torch.eye(9, dtype=torch.double)[[0, 2, 6, 3, 7, 1, 5, 8, 4]]

    def run():
        weights = x[:, None]*theta
        values = x[:, None, None]*local
        matrices = (1 + .5*x[:, None, None])*perm
        y = rotated_sum(weights, values, matrices, receiver, edges // 8, optimize=optimized)
        e = y.sum().reshape(1)/16
        dx, grad_e = torch.autograd.grad(e, (x, theta), create_graph=True)
        mixed, = torch.autograd.grad(dx.square().sum()/2, theta)
        return dict(E=e.detach(), F=-dx.detach(), grad_E=grad_e.detach(), grad_force_loss=mixed.detach())

    values, result = backend.measure(run, torch.device("cpu"), 2)
    result["errors"] = backend.compare(expected, values)
    assert set(result["errors"]) == {"E", "F", "grad_E", "grad_force_loss"}
    assert all(r["max_abs"] == 0 for r in result["errors"].values())
    assert not any(result["repeat_delta"].values())
    assert result["dispatch"]["events"]["op.rotated_sum"] == 1
    assert result["dispatch"]["events"].get("op.weighted_sum", 0) == int(optimized)


@pytest.mark.parametrize("recipe", ["alphanet", "windowed"])
def test_mask_transport_on_the_full_graph(example, recipe):
    inputs, _ = example
    state = torch.random.get_rng_state()
    result = masks.check(recipe, inputs)
    assert torch.equal(state, torch.random.get_rng_state())
    for field in ("coupled", "eval"):
        assert max(result[field].values()) < 1.e-10
    for field in ("same_seed", "different_seed"):
        assert result[field]["Fa"] > 1.e-6
