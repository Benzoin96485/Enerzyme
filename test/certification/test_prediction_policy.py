"""Exercise the precision policy through normal checkpoint prediction."""

import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch_ema import ExponentialMovingAverage
import yaml

from enerzyme import apply_rotation_precision
from enerzyme.certification import load_model, molecular_graph
from enerzyme.cli import main
from enerzyme.models.mp.recipe.precision_report import _format, _run


@pytest.fixture(autouse=True)
def preserve_random_state():
    # The training entry point sets the process-wide seeds.
    py, numpy = random.getstate(), np.random.get_state(legacy=False)
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(py)
        np.random.set_state(numpy)


def _source(dtype):
    data = dict(Ra=np.array([[[.021854860247, .07, 0.], [.74, .11, -.3]],
                             [[.12, .001442071549, .01], [-.83, -.08, .11]]]),
                Za=np.array([[1, 1]]), E=np.array([.450082124315, -.983834795]),
                Fa=np.array([[[.2, 0., 0.], [.1, 0., 0.]]]*2))
    np.savez("test.npz", **data)
    graphs = [dict(Ra=sample.tolist(), Za=[1, 1]) for sample in data["Ra"]]
    Path("test.json").write_text(json.dumps(graphs))
    config = dict(
        Modelhub=dict(internal_FFs=dict(FF01=dict(architecture="schnet", active=True, suffix=None,
                                                   loss=dict(mse=dict(E=1, Fa=1))))),
        Trainer=dict(Splitter=dict(parts=["train"], ratios=[1]), num_workers=0, dtype=dtype, cuda=False,
                     batch_size=8),
        Metric=dict(E=dict(mae=1), Fa=dict(mae=1)),
        Datahub=dict(data_path="test.npz", data_format="npz", features=["Ra", "Za"], targets=["E", "Fa"],
                     neighbor_list="full", compressed=True, preload=False),
    )
    path = Path("FF01-schnet/model_best.pth")
    path.parent.mkdir()
    Path("config.yaml").write_text(yaml.safe_dump(config))
    model = load_model("config.yaml", init_seed=633, dtype=getattr(torch, dtype))
    ema = ExponentialMovingAverage(model.parameters(), decay=.99)
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(.9)
    torch.save(dict(model_state_dict=model.state_dict(), ema_state_dict=ema.state_dict()), path)
    return graphs, data, path


def _run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["enerzyme", *args])
    return main()


@pytest.mark.parametrize("source,selected,expected", [
    ("float32", "float64", "fp64"), ("float64", "float32", "fp32"),
    ("float32", "float64", "fp32_fp64_inputs"), ("float32", "float64", "fp32_fp64_geometry"),
])
def test_predict_policy_replays_ema_and_collates_once(tmp_path, monkeypatch, source, selected, expected):
    monkeypatch.chdir(tmp_path)
    graphs, data, checkpoint = _source(source)
    mixed = expected.startswith("fp32_fp64_")
    geometry = expected == "fp32_fp64_geometry"

    def latency(model, *args):
        target = (_format(model)[1] == getattr(torch, selected)
                  and hasattr(model, "precision_input_dtype") == mixed
                  and hasattr(model, "_precision_after_geometry") == geometry)
        return [1. if target else 2.]

    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency", latency)
    args = ["precision", "config.yaml", "--dtype", source, "--test-mode", "--checkpoint", str(checkpoint),
            "--dataset", "test.json", "--holdout-frames", "1", "--tolerance", "E=.01", "--tolerance", "Fa=.01",
            "--max-probability", ".5", "--max-local", "0", "--repeats", "1", "--output", "policy.json"]
    from enerzyme._execution import execution

    strict = source == "float64"
    flags = ["--deterministic"] if strict else []
    assert _run_cli(monkeypatch, *args, *flags, *(["--try-fp64-inputs"] if mixed else [])) == 0
    policy = json.loads(Path("policy.json").read_text())
    assert policy["selected"] == expected
    predict = ["predict", "-m", ".", "-c", "config.yaml", "--precision-policy", "policy.json", *flags]
    _run_cli(monkeypatch, *predict, "-o", "test")
    path, = Path("test").rglob("*-prediction.pkl")
    result = pd.read_pickle(path)
    model = load_model("config.yaml", checkpoint=checkpoint, dtype=getattr(torch, source), test_mode=True)
    with execution(strict):
        net = apply_rotation_precision(model, policy)
    fmt = _format(net)
    for key in ("E", "Fa"):
        truth = np.stack(result[key].values)
        assert truth.dtype == source
        np.testing.assert_array_equal(truth, data[key].astype(source))
        dtype = "float32" if key == "E" and geometry else selected
        assert np.stack(result["predict_" + key].values).dtype == dtype
    for i, graph in enumerate(graphs):
        e, f = _run(net, molecular_graph(graph), fmt, torch.eye(3, dtype=torch.double))
        assert result["predict_E"].iloc[i] == float(e[0])
        np.testing.assert_array_equal(result["predict_Fa"].iloc[i], f[0].numpy())
    # Never silently choose fresh weights or ignore a changed training config.
    if source == "float32":
        Path("config.yaml").write_text(Path("config.yaml").read_text() + "\n")
    else:
        checkpoint.unlink()
    with pytest.raises(SystemExit, match="2"):
        _run_cli(monkeypatch, *predict, "-o", "bad")
    assert not list(Path("bad").rglob("*-prediction.pkl"))


def test_prediction_requires_test_branch_and_no_committee(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _source("float32")
    Path("policy.json").write_text(json.dumps(dict(source=dict(test_mode=False))))
    from enerzyme.predict import FFPredict

    with pytest.raises(ValueError, match="test-mode"):
        FFPredict(".", "output", precision_policy="policy.json")
    config = yaml.safe_load(Path("config.yaml").read_text())
    config["Trainer"]["committee_size"] = 2
    Path("config.yaml").write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="committee"):
        FFPredict(".", "committee", precision_policy="policy.json")
