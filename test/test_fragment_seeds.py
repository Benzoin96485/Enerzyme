"""Preserve sklearn's online fragmentation, including its seed stream across restarts."""

import numpy as np
import pytest
from sklearn import __version__ as sklearn_version
from sklearn.cluster import KMeans, kmeans_plusplus

from enerzyme.models.layers.fragment_seeds import fragment_initializer


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("geometry", ["random", "duplicates", "lattice"])
def test_fragment_seeds_match_sklearn_in_each_restart(dtype, geometry):
    rng = np.random.RandomState(12)
    if geometry == "lattice":
        positions = np.indices((7, 5, 4)).reshape(3, -1).T
    else:
        positions = rng.normal(size=(192, 3))
        if geometry == "duplicates":
            positions[::2] = positions[1::2]
    positions = np.ascontiguousarray(positions, dtype=dtype)
    positions -= positions.mean(axis=0)
    init = fragment_initializer(sklearn_version)
    if isinstance(init, str):
        pytest.skip("installed sklearn provides the initializer")
    reference_state, candidate_state = np.random.RandomState(23), np.random.RandomState(23)
    for _ in range(3):
        expected, _ = kmeans_plusplus(positions, 17, random_state=reference_state)
        actual = init(positions, 17, random_state=candidate_state)
        np.testing.assert_array_equal(actual, expected)
    assert candidate_state.uniform() == reference_state.uniform()


def test_online_fragment_fit_preserves_labels_and_centers():
    xyz = np.random.RandomState(21).normal(size=(430, 3)).astype(np.float32)
    # KMeans first subtracts the coordinate mean; compare both complete fits.
    for pos in (xyz + 600, xyz + 600 + 0.003 * np.sin(xyz)):
        params = dict(n_clusters=19, n_init=10, random_state=17)
        original = KMeans(**params).fit(pos)
        optimized = KMeans(**params, init=fragment_initializer(sklearn_version)).fit(pos)
        np.testing.assert_array_equal(optimized.labels_, original.labels_)
        np.testing.assert_allclose(optimized.cluster_centers_, original.cluster_centers_)
