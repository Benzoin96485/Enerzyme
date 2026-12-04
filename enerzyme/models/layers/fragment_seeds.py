"""Greedy k-means++ initialization for dense, equally weighted atom positions."""

from functools import partial

import numpy as np


def fragment_initializer(sklearn_version: str):
    """Match the probability accumulator used by the installed sklearn."""
    if sklearn_version.startswith(("1.3.", "1.4.", "1.5.", "1.6.", "1.7.")):
        return partial(_seed_fragments, cumulative_dtype=np.float64)
    if sklearn_version.startswith(("1.8.", "1.9.")):
        return partial(_seed_fragments, cumulative_dtype=None)
    return "k-means++"


def _seed_fragments(positions, n_clusters, random_state, *, cumulative_dtype):
    # KMeans supplies its mean-centered array and shared RandomState to each
    # restart. Reuse the double-precision coordinates and their squared norms
    # throughout this greedy initialization, including for single-precision MD.
    wide = positions.astype(np.float64, copy=False)
    norms = np.einsum("ij,ij->i", wide, wide)
    weights = np.ones(len(positions), dtype=positions.dtype)

    def squared_distances(indices):
        distances = wide[indices] @ wide.T
        distances *= -2
        distances += norms[indices, None]
        distances += norms
        np.maximum(distances, 0, out=distances)
        return distances.astype(positions.dtype, copy=False)

    # Keep sklearn's weighted draws and BLAS reductions with unit weights:
    # even a different summation order can select a different random seed.
    first = random_state.choice(len(positions), p=weights / weights.sum())
    centers = np.empty((n_clusters, positions.shape[1]), dtype=positions.dtype)
    centers[0] = positions[first]
    closest = squared_distances([first])[0]
    potential = closest @ weights
    n_trials = 2 + int(np.log(n_clusters))
    for center in range(1, n_clusters):
        draws = random_state.uniform(size=n_trials) * potential
        cumulative = np.cumsum(closest, dtype=cumulative_dtype)
        candidates = np.searchsorted(cumulative, draws)
        np.minimum(candidates, len(positions) - 1, out=candidates)
        distances = squared_distances(candidates)
        np.minimum(distances, closest, out=distances)
        potentials = distances @ weights[:, None]
        best = np.argmin(potentials)
        centers[center] = positions[candidates[best]]
        closest = distances[best]
        potential = potentials[best]
    return centers
