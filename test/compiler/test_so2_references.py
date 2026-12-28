"""Run all fixed-frame upstream comparisons in the same Python process."""

import json

import numpy as np
import pytest
import torch

from scripts.benchmarks.architectures import bench_so2_blocks


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_block_controls_retain_first_and_mixed_derivatives(tmp_path, device):
    data, out = tmp_path / "a.npz", tmp_path / "blocks.jsonl"
    np.savez(data, z=[6, 8, 1, 1], R=[[[0., .2, 0.], [1.2, 0., 0.], [.1, 1., .2], [.1, .2, 1.]]])
    threads = torch.get_num_threads()
    try:
        bench_so2_blocks.main([str(data), "--channels", "8", "--modes", "mixed", "--repeats", "2",
                               "--warmup", "1", "--device", device, "--output", str(out)])
    finally:
        torch.set_num_threads(threads)
    results = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["model"] for r in results] == list(bench_so2_blocks.NAMES)
    for r in results:
        assert r["edges"] == 12 and r["atoms"] == 4 and len(r["fixture"]) == 40
        assert set(r["checks"]) == {"initial", "final", "repeat_fixture", "repeat_port"}
        for control in r["checks"].values():
            assert set(control) == {"output", "nodes", "radial", "mixed"}
            for value in control.values():
                assert value["ref_rms"] > 0 and value["outside"] == 0
        assert all(len(t) == 2 and min(t) > 0 for t in r["ms"].values())
        assert all(len(peaks) == (2 if device == "cuda" else 0) for peaks in r["peak"].values())


def test_block_sweep_preserves_weights_and_checks_last_pair(tmp_path, monkeypatch):
    a, b, out = (tmp_path / f for f in ("a.npz", "b.npz", "rows.jsonl"))
    np.savez(a, z=[6, 8], R=[[[0., 0., 0.], [1., 0., 0.]]])
    np.savez(b, z=[6, 8, 1], R=[[[0., 0., 0.], [1., 0., 0.], [1., .8, 0.]]])
    run, calls = bench_so2_blocks._step, 0

    def drift(*args):
        nonlocal calls
        calls += 1
        values, layout = run(*args)
        if calls == 6:  # Final fixture, after the final port in alternating order
            values["output"] = values["output"] + 1
        return values, layout

    monkeypatch.setattr(bench_so2_blocks, "_step", drift)
    threads = torch.get_num_threads()
    try:
        bench_so2_blocks.main([str(a), str(b), "--models", "escn", "--channels", "8",
                               "--modes", "forward", "--repeats", "2", "--warmup", "1", "--output", str(out)])
    finally:
        torch.set_num_threads(threads)
    first, second = [json.loads(line) for line in out.read_text().splitlines()]
    assert first["params"] == second["params"] and first["inputs"] != second["inputs"]
    checks = first["checks"]
    assert checks["initial"]["output"]["outside"] == checks["repeat_port"]["output"]["outside"] == 0
    assert checks["final"]["output"]["max_abs"] == pytest.approx(1., abs=1e-5)
    assert checks["repeat_fixture"]["output"]["max_abs"] == pytest.approx(1., abs=1e-5)


def test_unknown_element_is_rejected_before_device_transfer(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, z=[1, 95], R=[[[0., 0., 0.], [1., 0., 0.]]])
    with pytest.raises(ValueError, match="1 to 94"):
        bench_so2_blocks._inputs(path, 0, "cuda", 8, 2)


def test_block_mixed_objective_differentiates_both_feature_gradients():
    net = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        net.weight.fill_(5.)
    out, layout = bench_so2_blocks._step(net, lambda f, x, d: f(x + d),
                                          torch.tensor([[2.]]), torch.tensor([[3.]]), torch.ones(1, 1), "mixed")
    # y = 5w and both input gradients equal w. For w = 5,
    # d(y² + |dy/dx|² + |dy/dd|²)/dw = 250 + 10 + 10.
    assert {k: v.item() for k, v in out.items()} == {"output": 25., "nodes": 5., "radial": 5., "mixed": 270.}
    assert layout == [("weight", net.weight.shape)]
