"""An explicit, perfectly equivariant list can still omit physical interactions."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from enerzyme import assess
from enerzyme.data.neighbor_list import cutoff_neighbor_list
from enerzyme.models.allegro.defaults import DEFAULT_LAYER_PARAMS
from enerzyme.models.ff import build_model


def _model(*, symmetric=True, repulsion=False):
    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    layers[5]["params"] = {"pair_symmetry": symmetric}
    if repulsion:
        layers.insert(-2, {"name": "StandardZBLRepulsionEnergy", "params": {"flavor": "lammps_metal"}})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return build_model("allegro", layers, {"block_backend": "recipe"}, verbose=0).double().eval()


def test_explicit_short_range_inputs_before_batching():
    net = _model()
    graph = dict(Za=[3, 9, 6], Ra=[[0., 0., 0.], [1., 0., 0.], [6., 0., 0.]])
    good = dict(graph, idx_i=[1, 0], idx_j=[0, 1])
    # A distant extra pair and an unpaired edge at exactly the cutoff are filtered out.
    skin = dict(graph, idx_i=[0, 0, 1, 2], idx_j=[1, 2, 0, 1])
    assert assess(net, dataset=[good, skin], all_frames=True)["status"] == "pass"
    for i, j in (([], []), ([0], [1]), ([0, 0], [1, 1]), ([0, 1] * 2, [1, 0] * 2)):
        result = assess(net, dataset=[good, dict(graph, idx_i=i, idx_j=j)], all_frames=True, control_indices=[0])
        assert result["status"] == "review" and "input_pair_coverage" in result["missing"]
        assert result["sample"]["short_pair_issue"]["frame"] == 1
    omitted = dict(good, Ra=[[0., 0., 0.], [1., 0., 0.], [5.9, 0., 0.]])
    batch = assess(net, dataset=[good, omitted], mode="train", all_frames=True, train_batch_size=2)
    assert batch["sample"]["short_pair_issue"]["frame"] == 1
    assert "input_pair_coverage" in batch["missing"]
    separated = dict(Za=[3, 9], Ra=[[0., 0., 0.], [6., 0., 0.]], idx_i=[], idx_j=[])
    assert "input_pair_coverage" not in assess(net, dataset=separated)["missing"]


def test_atomic_readout_on_a_fixed_molecular_graph(monkeypatch):
    from enerzyme.data import neighbor_list

    recipe = Path(__file__).resolve().parents[2] / "example/compiler/angle_sum.yaml"
    graph = dict(Za=[8, 1, 1], Ra=[[0., 0., 0.], [.96, 0., 0.], [-.24, .93, 0.]])
    omitted = dict(graph, idx_i=[0, 1, 0, 2], idx_j=[1, 0, 2, 0])
    duplicate = dict(graph, idx_i=[0, 1, 0, 2, 1, 1], idx_j=[1, 0, 2, 0, 2, 2])
    opts = dict(init_seed=105, translation=(40., 40., 40.), limits={"translation_Fa": 1.e-4})
    for data in (omitted, duplicate, dict(graph, idx_i=[], idx_j=[])):
        r = assess(recipe, dataset=data, **opts)
        assert r["status"] == "review" and "input_pair_coverage" in r["missing"]
        assert r["metrics"]["translation_Fa"] <= 1.e-4
    far = dict(graph, Ra=[[0., 0., 0.], [5., 0., 0.], [-7., 0., 0.]], idx_i=[], idx_j=[])
    assert "input_pair_coverage" not in assess(recipe, dataset=far, **opts)["missing"]
    capped = assess(recipe, dataset=omitted, max_neighbors=2, **opts)
    assert "continuity" in capped["review"] and "input_pair_coverage" not in capped["missing"]

    def unexpected(*args):
        raise AssertionError("unexpected neighbor reconstruction")

    monkeypatch.setattr(neighbor_list, "cutoff_neighbor_list", unexpected)
    assert assess(recipe, dataset=graph, **opts)["status"] == "pass"
    full = dict(graph, idx_i=[0, 1, 0, 2, 1, 2], idx_j=[1, 0, 2, 0, 2, 1])
    assert assess(recipe, dataset=full, **opts)["status"] == "pass"
    assert "input_pair_coverage" in assess(recipe, dataset=omitted, **opts)["missing"]


def test_sparse_atomic_input_needs_a_known_range_even_when_translation_passes():
    import yaml
    from enerzyme.models.presets.recipe import pipeline_layers

    # A second distance selection leaves these outputs unchanged. It
    # prevents identifying one cutoff for checking the supplied list.
    recipe = Path(__file__).resolve().parents[2] / "example/compiler/first_network.yaml"
    params = dict(dim_embedding=8, num_rbf=4, max_Za=94, cutoff_sr=5., recipe=yaml.safe_load(recipe.read_text()))
    layers = pipeline_layers(params)
    layers.insert(0, {"name": "RangeSeparation", "params": {"cutoff_sr": 6.}})
    field = dict(architecture="recipe", layers=layers, build_params=params)
    config = {"Modelhub": {"internal_FFs": {"FF01": field}}}
    graph = dict(Za=[8, 1, 1], Ra=[[0., 0., 0.], [.7, .6, 0.], [-.8, .3, .1]])
    full = dict(graph, idx_i=[0, 1, 0, 2, 1, 2], idx_j=[1, 0, 2, 0, 2, 1])
    sparse = dict(graph, idx_i=[0, 1, 0, 2], idx_j=[1, 0, 2, 0])
    opts = dict(init_seed=11, dtype=torch.float64, limits={"translation_Fa": 1.e-8})
    assert assess(config, dataset=full, **opts)["status"] == "pass"
    report = assess(config, dataset=[full, sparse], all_frames=True, **opts)
    assert report["metrics"]["translation_Fa"] < 1.e-8
    assert report["status"] == "review" and "input_pair_coverage" in report["missing"]
    assert report["sample"]["short_pair_issue"] == dict(frame=1, cutoff=None, reason="unknown short-range graph")


def test_periodic_self_images_need_opposite_shifts_and_cell_evidence():
    net = _model()
    x = np.array([[0., 0., 0.], [1.2, .5, .1]])
    cell = np.array([[4.5, .2, .1], [0., 7., 0.], [0., 0., 7.]])
    i, j, offsets = cutoff_neighbor_list(x, 5., cell, True)
    graph = dict(Za=[3, 9], Ra=x, idx_i=i, idx_j=j, offsets=offsets)
    assert "input_pair_coverage" in assess(net, dataset=graph)["missing"]
    assert assess(net, dataset=dict(graph, cell=cell), stress=True)["status"] == "pass"
    image = np.flatnonzero(i == j)[0]
    offsets[image] *= -1  # Same endpoints and count, one duplicate and one missing self-image.
    broken = assess(net, dataset=dict(graph, cell=cell), stress=True)
    assert broken["status"] == "review" and "input_pair_coverage" in broken["missing"]


def test_directed_edge_readout_and_a_separate_repulsion():
    half = dict(Za=[3, 9], Ra=[[0., 0., 0.], [1.2, 0., 0.]], idx_i=[0], idx_j=[1])
    assert "input_pair_coverage" not in assess(_model(symmetric=False), dataset=half)["missing"]
    zbl = _model(symmetric=False, repulsion=True)
    assert "input_pair_coverage" in assess(zbl, dataset=half)["missing"]
