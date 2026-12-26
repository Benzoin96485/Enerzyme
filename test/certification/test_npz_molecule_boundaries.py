"""A packed batch cannot supply one molecular graph or one contact trajectory."""

from pathlib import Path

import numpy as np
import pytest

from enerzyme import assess
from enerzyme.certification import load_model


@pytest.fixture(scope="module")
def net():
    path = Path(__file__).resolve().parents[2] / "example/compiler/exchange_windowed.yaml"
    return load_model(path, init_seed=5)


def _trajectory(tmp_path, **metadata):
    # Two rigid dimers. Only an edge from atom 0 to atom 2 crosses 5 Å,
    # which is a valid event only when the four atoms belong together.
    path = tmp_path / "dimers.npz"
    x = np.array([[[0., 0., 0.], [-1., 0., 0.], [d, 0., 0.], [d + 1., 0., 0.]] for d in (4.9, 5.1)])
    np.savez(path, R=x, z=[6, 1, 8, 1], **metadata)
    return path


@pytest.mark.parametrize("metadata", [
    {"N": [2, 2], "batch_seg": [0, 0, 1, 1]},
    {"N": [4, 3]},
    {"N": [[2, 2], [2, 2]]},
    {"batch_seg": [0, 0, 1, 1]},
    {"batch_seg": [[0, 0, 0, 0], [0, 0, 1, 1]]},
    {"batch_seg": [0, 0]},
])
def test_rejects_inter_molecule_evidence(net, tmp_path, metadata):
    path = _trajectory(tmp_path, **metadata)
    for options in (dict(dataset=path), dict(trajectory=path), dict(trajectory=path, cutoff=5., max_neighbors=1)):
        with pytest.raises(ValueError, match="one molecule per NPZ frame"):
            assess(net, **options)


@pytest.mark.parametrize("count,segments", [
    (4, [0] * 4),
    ([4], [[0] * 4]),
    ([[4]], [[0] * 4] * 2),
    ([4, 4], [0] * 4),
    ([[4], [4]], [[0] * 4] * 2),
])
def test_shared_and_per_frame_single_molecule_metadata(net, tmp_path, count, segments):
    path = _trajectory(tmp_path, N=count, batch_seg=segments)
    report = assess(net, dataset=path, all_frames=True, trajectory=path)
    assert report["sample"]["frames"] == 2
    assert report["contacts"]["isolated"] == report["contacts"]["events"] == 1
