"""Matched controls for the two vector benchmarks. Publisher sources are optional."""

import numpy as np
import pytest
import torch

from scripts.benchmarks.architectures import bench_references as bench, vector_reference as vector
from ..compiler.test_recipe_algebra import batch
from ..compiler.test_vector_contractions import emulate, model


def test_fixed_graph_requires_agreement_at_the_cutoff(monkeypatch):
    from enerzyme.models.layers import geometry

    # At some FP32 targets two mathematically equivalent norms round to
    # opposite sides of a strict inequality. Reproduce both orders everywhere.
    data = dict(Ra=torch.tensor([[0., 0., 0.], [5., 0., 0.]]),
                idx_i=torch.tensor([0, 1]), idx_j=torch.tensor([1, 0]))

    def legacy(x, reduction="sum_squares"):
        return x.new_full((len(x),), 4.99999952)

    monkeypatch.setattr(geometry, "radial_distance", legacy)
    with pytest.raises(ValueError, match="strictly"):
        vector.fixed_graph("et", data)

    def aligned(x, reduction="sum_squares"):
        return legacy(x) if reduction == "sum_squares" else x.new_full((len(x),), 5.)

    data["Ra"][1, 0] = 4.99999952
    monkeypatch.setattr(geometry, "radial_distance", aligned)
    with pytest.raises(ValueError, match="strictly"):
        vector.fixed_graph("et", data)


def test_vector_fixed_graph():
    i = torch.tensor([1, 0, 1, 0])
    data = dict(Ra=torch.tensor([[0., 0., 0.], [1., 0., 0.]]), idx_i=i, idx_j=1-i,
                offsets=torch.tensor([[4., 0., 0.], [0., 0., 0.], [0., 0., 0.], [-4., 0., 0.]]))
    sorted_graph = vector.fixed_graph("et", data)
    assert sorted_graph["idx_i"].tolist() == [0, 0, 1, 1]
    assert sorted_graph["offsets"][:, 0].tolist() == [-4, 0, 0, 4]
    with pytest.raises(ValueError, match="isolated"):
        vector.fixed_graph("visnet", data)
    with pytest.raises(ValueError, match="self images"):
        vector.fixed_graph("et", dict(data, idx_j=i))
    with pytest.raises(ValueError, match="strictly"):
        vector.fixed_graph("et", dict(data, offsets=data["offsets"] * 1.5))
    with pytest.raises(ValueError, match="strictly"):
        vector.fixed_graph("et", dict(data, Ra=torch.zeros_like(data["Ra"])))
    with pytest.raises(ValueError, match="gradients"):
        vector.complete({"output": None})


@pytest.mark.parametrize("name", ["et", "visnet"])
def test_vector_trials(name, monkeypatch):
    # No publisher dependency. Reuse the CPU control for the two CUDA entry points.
    calls = emulate(monkeypatch)
    monkeypatch.setattr(vector, "reference", model)
    monkeypatch.setattr(vector, "build", lambda name, backend: model(name))

    def transfer(name, source, target):
        target.load_state_dict(source.state_dict())
        return lambda g: g

    monkeypatch.setattr(vector, "transfer", transfer)
    routes = ["recipe", "transport"]
    if name == "visnet":
        routes.extend(["rejection", "transport_rejection", "projected_transport_rejection"])
    else:
        routes.append("projected_transport")
    nets = bench._models(name, routes, "cpu", torch.double, True)
    fields = batch()
    for route in routes:
        calls.clear()
        step, net, pull = bench._runner(name, route, *nets, fields)
        actual = bench._arrays(step(), net, pull)
        if route == "recipe":
            assert not calls
            expected = actual
            continue
        assert set(c[0] for c in calls) == set(bench.TRIALS[route]) - {"radial_projection"}
        assert step.events["operations"] == bench.TRIALS[route]
        assert len(step.events["sites"]) == len(calls) + int(route.startswith("projected_"))
        assert all(row["outside"] == 0 for row in bench._deltas(actual, expected, 1e-9).values())
    from enerzyme.models.mp.ops import gated_vector

    monkeypatch.setattr(gated_vector, "try_gated_vector_sum", lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="unavailable or declined"):
        step()


@pytest.mark.parametrize("name,components", [("et", 1338626), ("visnet", 9815298)])
def test_vector_upstream(name, components):
    pytest.importorskip("torchmdnet" if name == "et" else "visnet")
    if name == "visnet":
        pytest.importorskip("torch_scatter")
        pytest.importorskip("torch_geometric")
    fields = bench.graph(np.array([6, 1, 1]), np.array([[0., 0., 0.], [1.1, 0., 0.], [-.33, .99, .075]]))
    fields = vector.fixed_graph(name, fields)
    routes = ("upstream", "recipe", "native")
    pair = bench._models(name, routes, "cpu", torch.float32, True)
    if name == "visnet":
        isolated = bench.graph(np.array([6]), np.zeros((1, 3)))
        with pytest.raises(ValueError, match="Isolated atoms"):
            vector.prepare(name, pair[0], isolated, True)
    for route in routes:
        step, net, pullback = bench._runner(name, route, *pair, fields, per_atom=True)
        result = bench._arrays(step(), net, pullback)
        if route == "upstream":
            assert result[0]["dL"].numel() == components
            expected = result
        else:
            deltas = bench._deltas(result, expected, 1e-4)
            assert all(v["outside"] == 0 for v in deltas.values()), deltas


def test_runner_uses_each_molecule_size():
    class Energies(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.energy = torch.nn.Parameter(torch.tensor([[2.], [4.]]))

        def forward(self, data):
            return {"E": self.energy, "Fa": data["Ra"] * 0}

    net = Energies()
    data = {"Ra": torch.zeros(6, 3), "N": [2, 4]}
    run, _, _ = bench._runner("et", "native", None, {"native": (net, None)}, data, per_atom=True)
    run()
    torch.testing.assert_close(net.energy.grad, torch.tensor([[.5], [.25]]))


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_release_has_an_ordinary_checked_energy_head(backend):
    from enerzyme.models.mp.recipe import analyze_symmetry, require_symmetry
    from enerzyme.models.layers import EnergyReduceLayer
    from enerzyme.models.mp.basis.envelope import cosine_multiply_first

    net = vector.build("et", backend, release={"atomic_scale": 2.5, "molecular_shift": -1.}).float()
    assert net.pre_sequence[0].distance_reduction == "vector_norm"
    assert net.pre_sequence[1].cutoff_fn is cosine_multiply_first
    assert len(net.post_sequence) == 3 and type(net.post_sequence[1]) is EnergyReduceLayer
    assert net.post_sequence[1].atomic_scale.item() == 2.5
    assert net.post_sequence[1].molecular_shift.item() == -1.
    assert sum(v.numel() for v in net.parameters() if v.requires_grad) == 1289986
    if backend == "recipe":
        require_symmetry(analyze_symmetry(net), "rotation", output="Fa")


def test_release_rejects_unknown_bytes_before_reading(tmp_path, monkeypatch):
    from scripts.benchmarks.architectures.et_release import AspirinRelease
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("attempted deserialization"))
    path = tmp_path / "model.zip"
    path.write_bytes(b"unrelated archive")
    with pytest.raises(ValueError, match="pinned"):
        AspirinRelease(path)


def test_md17_loss_uses_rounded_references_and_keeps_them_out_of_the_model():
    from scripts.benchmarks.architectures.et_release import AspirinRelease

    record = object.__new__(AspirinRelease)
    record.centered, record.mean = True, -406737.53125
    x = np.zeros((2, 3, 3))
    y = np.array([record.mean + .019, record.mean - .014])
    f = np.full_like(x, 1.)
    energy, forces = record.labels({"E": y, "F": f}, x)
    np.testing.assert_array_equal(energy[:, 0], [.03125, 0.])
    with pytest.raises(ValueError, match="matching"):
        record.labels({"E": y, "F": f[:1]}, x)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.energy = torch.nn.Parameter(torch.tensor([.5, 1.]))
            self.force = torch.nn.Parameter(torch.ones(6, 3).mul_(.75))

        def forward(self, data):
            assert {"E", "Fa"}.isdisjoint(data)
            return {"E": self.energy, "Fa": self.force}

    model = Model()
    data = dict(Ra=torch.zeros(6, 3), N=[3, 3], E=torch.tensor(energy).float().reshape(-1),
                Fa=torch.tensor(forces).float().reshape(6, 3))
    run, _, _ = bench._runner("et", "native", None, {"native": (model, None)}, data)
    run()
    torch.testing.assert_close(model.energy.grad, .01 * (model.energy - data["E"]))
    torch.testing.assert_close(model.force.grad, 1.6 / 18 * (model.force - data["Fa"]))
    with pytest.raises(ValueError, match="total"):
        bench._runner("et", "native", None, {"native": (model, None)}, data, per_atom=True)
