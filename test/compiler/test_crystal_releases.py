"""Public reference runs must match inputs and differentiate the same objective."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from enerzyme.certification import load_model
from scripts.audits.contacts import check_crystal_releases as release
from scripts.benchmarks.architectures import bench_periodic, bench_references


def crystal(**kwargs):
    return dict(dict(z=[6, 8], R=[[[5.5, .1, .5], [.2, .3, .1]],
                                  [[5.7, .1, .4], [.2, .3, .1]]],
                     cell=np.eye(3)*6.8, pbc=True), **kwargs)


@pytest.mark.parametrize("changes", [
    {"pbc": [1, 1, 0]}, {"cell": np.zeros((3, 3))}, {"z": [1]}, {"z": [1, 2.5]},
    {"R": np.empty((0, 2, 3))}, {"R": np.full((2, 2, 3), np.nan)},
])
def test_invalid_reference_trajectory(tmp_path, changes):
    path = tmp_path / "bad.npz"
    np.savez(path, **crystal(**changes))
    with pytest.raises(ValueError):
        list(release._frames([path]))


def test_reference_replay_requires_same_release_trajectory_and_order(tmp_path, monkeypatch, capsys):
    path, ref = tmp_path / "input.npz", tmp_path / "ref.jsonl"
    np.savez(path, **crystal())
    key, _ = next(release._frames([path], [1]))
    name = "mattersim_v1_1m"
    fields = dict(E=1., Fa=np.zeros((2, 3)).tolist(), stress=np.eye(3).tolist())
    monkeypatch.setattr(release, "_release", lambda p: (name, "known"))
    monkeypatch.setattr(release, "_port", lambda *a: lambda atoms: fields)
    monkeypatch.setattr(sys, "argv", ["script", "model.pt", str(path), "--frames", "1", "--reference", str(ref)])
    for change in ({"release": "other"}, {"frame": 0}, {"sha256": "other"}, {"Fa": [1, 2, 3]}, {"E": np.nan}):
        ref.write_text(json.dumps(dict(dict(key, **fields, model=name, release="known"), **change)))
        with pytest.raises(ValueError):
            release.main()
    ref.write_text(json.dumps(dict(key, **fields, model=name, release="known")))
    release.main()
    assert json.loads(capsys.readouterr().out)["max_abs"] == dict(E=0., Fa=0., stress=0.)


def test_joint_benchmark_includes_stress_loss_and_keeps_image_vectors(tmp_path):
    path = tmp_path / "crystal.npz"
    np.savez(path, **crystal())
    key, atoms = next(release._frames([path]))
    graph = release._gg_graph(key, atoms, "cpu")
    assert key["pairs"] == len(graph["idx_i"]) and key["pairs"] > 0
    torch.testing.assert_close(graph["offsets"], graph["cell_offsets"] @ graph["cell"])
    assert graph["offsets"].abs().max() > 0
    graph = release.material_graph(atoms, "cpu")
    net = load_model("schnet", init_seed=105, dtype=torch.float32).train()
    args = SimpleNamespace(repeats=1, warmup=1, md_kernels=False, replay=False, ggnn_compiled=False)
    runs = bench_periodic._pair(args, net, graph, {}, "schnet")
    assert len(runs["separate"]["times_ms"]) == 2
    for delta in runs["joint"]["differences"]:
        assert set(delta) == {"E", "Fa", "stress", "grad"}
        for item in delta.values():
            assert item["reference_norm"] > 0
            assert item["max_scaled"] < 1e-5


@pytest.mark.parametrize("per_atom", [False, True])
def test_loss_scaling_preserves_reported_total_energy(per_atom):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(2.))

        def forward(self, batch):
            return dict(E=self.w * len(batch["Ra"]), Fa=self.w * batch["Ra"])

    batch, model = {"Ra": torch.ones(4, 3)}, Model()
    run, _, _ = bench_references._runner("schnet", "recipe", None, {"recipe": (model, None)}, batch, per_atom)
    for _ in range(2):
        e, f = run()
        assert e == 8 and f.mean() == 2
        torch.testing.assert_close(model.w.grad, torch.tensor(8. if per_atom else 68.))


def test_publisher_oom_recovery_supplies_only_correctness():
    def exhausted():
        raise torch.cuda.OutOfMemoryError("still too large")

    def ok():
        return torch.ones(1), torch.zeros(2, 3)

    net = torch.nn.Linear(1, 1).eval()
    steps = dict(upstream=(exhausted, net, None), oeq=(ok, net, None))
    rows = {k: dict(error="CUDA OOM") for k in steps}
    results = {}
    bench_references._recover_reference(steps, rows, results)
    assert list(results) == ["oeq"]
    assert rows["upstream"]["offload_error"] == "CUDA OOM"
    assert rows["oeq"]["correctness_only"] and rows["oeq"]["error"] == "CUDA OOM"
    assert all("median_ms" not in r for r in rows.values())

    def wrong():
        raise RuntimeError("another failure")

    steps["upstream"] = wrong, net, None
    with pytest.raises(RuntimeError, match="another failure"):
        bench_references._recover_reference(steps, rows, {})
