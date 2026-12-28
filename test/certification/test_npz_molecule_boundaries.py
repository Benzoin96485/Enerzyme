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


@pytest.mark.parametrize("fields, hint", [
    (dict(charge=[1, 1]), "charge.*Q"),
    (dict(Q=0, charge=1), "charge.*Q"),
    (dict(spin=3), "spin.*S = multiplicity - 1"),
    (dict(S=0, multiplicity=3), "multiplicity.*S = multiplicity - 1"),
])
def test_npz_never_drops_ambiguous_electronic_state(net, tmp_path, fields, hint):
    path = _trajectory(tmp_path, **fields)
    for option in ("dataset", "trajectory"):
        with pytest.raises(ValueError, match=hint):
            assess(net, **{option: path})


def test_assessment_names_the_available_labels(net, tmp_path):
    from enerzyme.diagnostics.assessment import _summary

    report = assess(net, dataset=_trajectory(tmp_path, E=[3., 4.]), all_frames=True)
    assert "label errors untrained (E)" in _summary(report)


@pytest.mark.parametrize("both", [False, True])
def test_npz_force_label_names(tmp_path, both):
    from enerzyme.certification.frames import frames

    path = _trajectory(tmp_path, Fa=np.ones((2, 4, 3)), **(dict(F=np.zeros((2, 4, 3))) if both else {}))
    with pytest.raises(ValueError, match="Fa.*F"):
        next(frames(path, None, True, with_labels=True))


def test_npz_repeated_charge_key(tmp_path):
    from zipfile import ZipFile
    from enerzyme.certification.frames import frames

    path = _trajectory(tmp_path, Q=0, other=1)
    with ZipFile(path, "a") as archive, pytest.warns(UserWarning, match="Duplicate name"):
        archive.writestr("Q.npy", archive.read("other.npy"))
    with pytest.raises(ValueError, match="Duplicate NPZ.*Q"):
        next(frames(path, None, True, with_labels=True))


def test_npz_keeps_canonical_inputs_with_extra_metadata(net, tmp_path):
    from enerzyme.certification.frames import frames

    path = _trajectory(tmp_path, Q=[1, 1], S=2, E=[[4.], [5.]], F=np.ones((2, 4, 3)),
                       name="dimers", md5="unused", old_indices=[18, 20], nuclear_charges=[6, 1, 8, 1],
                       notes=np.array([None], dtype=object))
    _, sample = next(frames(path, None, True, with_labels=True))
    assert sample["Q"] == 1 and sample["S"] == 2 and sample["E"] == 4
    np.testing.assert_array_equal(sample["Fa"], np.ones((4, 3)))
    assert assess(net, trajectory=path)["contacts"]["events"] == 1
