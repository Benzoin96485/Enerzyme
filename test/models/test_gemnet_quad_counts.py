"""Check per-bond counts and the separability of GemNet-Q's unsigned dihedral modes."""

import numpy as np
import pytest
import torch

from enerzyme.models.mp.graph import GraphContext
from enerzyme.models.mp.quadruplets import quadruplet_indices
from scripts.benchmarks.architectures.profile_gemnet_quads import CORE, bond_counts, profile


@pytest.mark.parametrize("positions", [
    # Exact boundaries at both cutoffs, shared neighbors and an isolated atom.
    np.array([[0., 0., 0.], [1., 0., 0.], [4., 0., 0.], [5., 0., 0.], [10., 0., 0.], [25., 0., 0.]]),
    np.random.default_rng(31).uniform(0., 9., size=(22, 3)),
    np.zeros((1, 3)),
])
def test_per_bond_counts_match_explicit_indices(positions):
    xyz = torch.from_numpy(positions)
    i, j = (~torch.eye(len(xyz), dtype=torch.bool)).nonzero().T
    vec = xyz[j] - xyz[i]
    root = GraphContext(i, j, len(xyz), vec=vec, dist=vec.norm(dim=-1))
    outer = root.within(CORE["emb_cutoff"])
    central = root.within(CORE["int_cutoff"])
    actual = quadruplet_indices(outer, central)
    per_bond = torch.bincount(actual.int_local, minlength=central.num_edges)
    degree = torch.bincount(outer.receiver, minlength=len(xyz))

    a, b, _, raw, valid, _ = bond_counts(positions)
    order = np.lexsort((b, a))
    np.testing.assert_array_equal(a[order], central.receiver.numpy())
    np.testing.assert_array_equal(b[order], central.sender.numpy())
    np.testing.assert_array_equal(raw[order], (degree[central.receiver] * degree[central.sender]).numpy())
    np.testing.assert_array_equal(valid[order], per_bond.numpy())
    counts = profile(positions)
    assert counts["kept"] == len(actual.int_local)
    assert counts["explicit_index_bytes"]["kept_QuadrupletIndices"] == sum(t.nbytes for t in actual)


@pytest.mark.parametrize("size", [8, 16, 32])
def test_unsigned_dihedral_sine_can_have_full_rank(size):
    """Distinct atoms, no collinear projections. Only cosine has the rank-two identity."""
    from enerzyme.models.gemnet.quad_phase import _torch_phase

    ids = torch.arange(size)[None]

    def projections(offset):
        theta = (ids.double() + offset) * (torch.pi / size)
        return torch.stack((theta.cos(), theta.sin(), torch.zeros_like(theta)), dim=-1)

    order = CORE["num_spherical"]
    phase = _torch_phase(projections(0.1), projections(0.37), ids, ids + size, order)[0]
    # Channels around the constant mode are sin(phi) and cos(phi).
    assert torch.linalg.matrix_rank(phase[:, order, :], atol=1e-10) == 2
    assert torch.linalg.matrix_rank(phase[:, order - 2, :], atol=1e-10) == size
