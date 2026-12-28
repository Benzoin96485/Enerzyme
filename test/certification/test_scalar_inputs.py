"""Assessment of declared atom and graph scalar embeddings."""
from pathlib import Path

import numpy as np
import pytest
import torch

from enerzyme import assess
from enerzyme.certification import load_model
from enerzyme.diagnostics import compare_assessments
from enerzyme.models.presets.recipe import _standalone_params, default_layers, load_recipe


def network():
    spec = load_recipe(Path(__file__).parents[2] / "example/compiler/first_network.yaml")
    layers = default_layers(spec)
    i = next(i for i, layer in enumerate(layers) if layer["name"] == "Core")
    layers[i:i] = [
        dict(name="ScalarDenseEmbedding", params=dict(embed_field="site")),
        dict(name="GraphScalarBroadcastEmbedding", params=dict(embed_field="condition", initial_weight="orthogonal")),
        dict(name="GatherAtomEmbedding"),
    ]
    return dict(architecture="recipe", build_params=_standalone_params(spec), layers=layers)


def data():
    return [
        dict(Za=[8, 1, 1], Ra=[[0., 0., 0.], [1., 0., 0.], [.25, .75, 0.]],
             site=[.5, v, -.25], condition=v) for v in (.25, -.125)
    ]


def test_scalar_embedding_measurements(tmp_path):
    from ase import Atoms
    from ase.io import write
    from enerzyme.certification import certify_frames
    from enerzyme.diagnostics.assessment import _summary

    frames = data()
    path = tmp_path / "features.npz"
    np.savez(path, z=frames[0]["Za"], R=[r["Ra"] for r in frames],
             condition=[r["condition"] for r in frames], site=[r["site"] for r in frames])
    xyz = path.with_suffix(".extxyz")
    images = []
    for row in frames:
        image = Atoms(numbers=row["Za"], positions=row["Ra"], info=dict(condition=row["condition"]))
        image.set_array("site", np.array(row["site"]))
        images.append(image)
    write(xyz, images)

    model = load_model(network(), init_seed=147, dtype=torch.double)
    def run(source):
        return assess(model, dataset=source, all_frames=True, check_batch=True)
    report = run(frames)
    assert report["embedding_inputs"] == {"condition": "graph", "site": "atom"}
    assert "fixed_embedding_inputs" in report["review"] and "held fixed" in _summary(report)
    for source in (path, xyz):
        assert compare_assessments(report, run(source))["same_tensors"] == dict(parameters=True, buffers=True)
    sampled = list(certify_frames(model, xyz, method="sampled", pairs=1))
    assert len({r.metadata["graph_sha256"] for r in sampled}) == 2
    metrics = report["metrics"]
    assert metrics["batch_Fa"] < 1e-10 and metrics["batch_cross_Fa"] == 0
    assert 0 < report["sample"]["control_maxima"]["reverse_atoms"]["Fa"]["reference_norm"]
    assert metrics["symmetry_Fa"] < 1e-10
    with pytest.raises(ValueError, match="Stale assessment verdict"):
        compare_assessments(report, dict(report, review=[], status="pass"))
    with pytest.raises(ValueError, match="identical atom and graph"):
        compare_assessments(report, dict(report, embedding_inputs={"site": "graph", "condition": "graph"}))
    changed = run([dict(row, site=[.3, 0., -.8]) for row in frames])
    with pytest.raises(ValueError, match="graphs_sha256"):
        compare_assessments(report, changed)
    trained = assess(model, dataset=frames, all_frames=True, mode="train", train_batch_size=2,
                     reference_device="cpu")
    assert trained["metrics"]["device_dL"] == 0


def test_one_labeled_file_for_fixed_geometry_checks(tmp_path):
    from enerzyme.certification import certify_frames
    from enerzyme.certification.frames import frames
    from enerzyme.diagnostics import benchmark

    rows = data()
    path = tmp_path / "signals.npz"
    np.savez(path, z=rows[0]["Za"], R=[r["Ra"] for r in rows], E=[-1., -2.], F=np.zeros((2, 3, 3)),
             condition=[r["condition"] for r in rows], site=[r["site"] for r in rows])
    net = load_model(network(), init_seed=147, dtype=torch.double)
    checked, = certify_frames(net, path, method="sampled", pairs=1, indices=[1])
    fields = checked.metadata["embedding_inputs"]
    _, frame = next(frames(path, [1], False, scalars=fields))
    assert set(frame) == set(rows[1])
    for mode in ("eval", "train"):
        measured = benchmark(net, frame, mode=mode, repeats=1, warmup=1)
        assert measured["metadata"]["embedding_inputs"] == fields
        assert measured["metadata"]["graph_sha256"] == checked.metadata["graph_sha256"]
        assert not net.training


def test_scalar_embedding_missing_or_bad_input():
    inputs = data()[0]
    bad = dict(inputs)
    del bad["site"]
    with pytest.raises(ValueError, match="Missing embedding input site at frame 0"):
        assess(network(), dataset=bad)
    for wrong in (dict(site=[1.]), dict(condition=[1., 2.]), dict(site=[0., np.nan, .2])):
        with pytest.raises(ValueError, match="site|condition"):
            assess(network(), dataset=dict(inputs, **wrong))
    with pytest.raises(ValueError, match="unsupported input"):
        assess(network(), dataset=dict(inputs, Dij=[1., 2., 3.]))


def test_scalar_calibration_batches_and_fixed_input_scope(tmp_path):
    from types import SimpleNamespace

    from enerzyme.diagnostics.calibration import _dataset_batches

    frames = data()
    source = tmp_path / "signals.npz"
    np.savez(source, z=frames[0]["Za"], R=[x["Ra"] for x in frames],
             site=[x["site"] for x in frames], condition=[x["condition"] for x in frames],
             E=np.array([6., 7.]))
    args = SimpleNamespace(dataset=source, device="cpu", mode="train", train_batch_size=2,
                           graph_radius=None, stress=False)
    model = load_model(network(), init_seed=147, dtype=torch.double).train()
    hashes = {}
    targets = dict(mean_square={"E": 1.}, scale=2., shift=5.)
    [(index, batch)] = _dataset_batches(args, model, [0], torch.float32, targets, hashes)
    assert index == 0 and hashes[0][0] != hashes[1][0]
    assert batch["site"].tolist() == frames[0]["site"] + frames[1]["site"]
    assert batch["condition"].tolist() == [.25, -.125]
    assert batch["site"].dtype == torch.float32
    assert batch["E"].tolist() == [.5, 1.]
    import json
    from enerzyme.diagnostics.numerics import main

    config, result = tmp_path / "features.yaml", tmp_path / "check.json"
    config.write_text(json.dumps(dict(Modelhub=dict(internal_FFs=dict(FF01=network())))))
    main(["--config", str(config), "--dataset", str(source), "--frame", "1", "--dtype", "float32",
          "--conditioning", "--out", str(result)])
    probe = json.loads(result.read_text())
    assert probe["embedding_inputs"] == {"condition": "graph", "site": "atom"}
    assert "training_loss" not in probe and probe["loss"] == "joint"
    with pytest.raises(ValueError, match="rule for their values"):
        assess(model.eval(), trajectory=source, cutoff=1.5)


@pytest.mark.parametrize("name", ["E_xtb_a", "Eta", "hint_embedding", "E_per_atom", "cell"])
def test_scalar_input_alias_cannot_be_another_operand(name):
    from enerzyme.certification.inputs import embedding_inputs

    model = load_model(network(), init_seed=147)
    site = next(layer for layer in model.pre_sequence if getattr(layer, "input_field", None) == "site")
    site.reset_field_name(site=name)
    with pytest.raises(ValueError, match=name):
        embedding_inputs(model)


def test_active_embedding_inputs_and_internal_aliases():
    from enerzyme.certification.inputs import embedding_inputs
    from enerzyme.models.layers import ScalarDenseEmbedding

    model = load_model(network(), init_seed=147)
    layer = ScalarDenseEmbedding(1, "hint")
    model.post_sequence.append(layer.eval())
    layer.reset_field_name(hint="external")
    assert embedding_inputs(model)["external"] == "atom"
    layer.train_only = True
    assert "external" not in embedding_inputs(model)
    assert "external" in embedding_inputs(model.train())
    layer.train_only, layer.eval_only = False, True
    assert "external" not in embedding_inputs(model)
    layer.test_only = True
    assert "external" not in embedding_inputs(model.eval())
    model.test_mode = True
    assert "external" in embedding_inputs(model)
    layer.test_only, layer.test_exclude = False, True
    assert "external" not in embedding_inputs(model)
    layer.test_exclude = False
    layer.reset_field_name(hint="Ea")  # Internal readout already wrote this key.
    assert "Ea" not in embedding_inputs(model)


def test_fixed_scalar_controls_and_policy_inputs(tmp_path):
    from enerzyme import compile_rotation_precision
    from enerzyme.certification import certify, certify_frames

    model = load_model(network(), init_seed=147, dtype=torch.double)
    graph, other = data()
    report = certify(model, graph, method="sampled", pairs=1, permutation=True)
    assert report.metadata["embedding_inputs"] == {"site": "atom", "condition": "graph"}
    assert "held fixed" in report.summary()
    assert report.evidence["controls"]["errors"]["reverse_atoms"]["Fa"] < 1e-12
    limits = dict(tolerance={"Fa": 1e-4}, confidence=.8, max_probability=.5)
    risk = certify(model, [graph, other], method="risk", **limits)
    assert risk.status == "statistical_pass" and "held fixed" in risk.scope
    _, policy = compile_rotation_precision(model, graph, holdouts=[other], allow_downcast=False,
                                           repeats=1, max_local=0, screen_pairs=1, **limits)
    assert policy["status"] == "statistical_pass" and "held fixed" in policy["scope"]
    assert policy["design"]["graph_sha256"] == [g["graph_sha256"] for g in risk.metadata["graphs"]]
    assert len(set(policy["design"]["graph_sha256"])) == 2
    checked = assess(model, dataset=other, precision_policy=policy)
    assert "fixed_embedding_inputs" in checked["review"] and "precision_policy_overlap" in checked["review"]

    out = tmp_path / "trace.jsonl"
    low = load_model(network(), init_seed=147, dtype=torch.float32)
    options = dict(method="trace", reuse_trace=True, output=out)
    saved = list(certify_frames(low, [graph, other], **options))
    assert [r.metadata["graph_sha256"] for r in saved] == policy["design"]["graph_sha256"]
    with pytest.raises(ValueError, match="saved prefix"):
        list(certify_frames(low, [dict(graph, site=other["site"])], resume=True, **options))


def test_fixed_scalar_input_guards():
    from enerzyme.certification import certify

    model = load_model(network(), init_seed=147)
    graph = data()[0]
    leaf = dict(graph, site=torch.tensor(graph["site"], requires_grad=True))
    fixed = certify(model, leaf, method="sampled", pairs=1)
    assert "held fixed" in fixed.scope and leaf["site"].requires_grad
    x = torch.tensor(graph["Ra"], requires_grad=True)
    for bad, message in ((dict(site=x.square().sum(-1)), "fixed site"),
                         (dict(site=[.1]), "value per atom"),
                         (dict(condition=np.nan), "finite"),
                         (dict(Dij=[1., 2., 3.]), "unsupported input")):
        with pytest.raises(ValueError, match=message):
            certify(model, dict(graph, **bad), method="sampled", pairs=1)
    with pytest.raises(ValueError, match="fixed scalar"):
        certify(model, graph, method="rigorous")
