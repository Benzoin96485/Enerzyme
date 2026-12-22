"""Count GemNet-Q quadruplets for nonperiodic PDB frames without enumerating them.

    python -m scripts.benchmarks.architectures.profile_gemnet_quads
    python -m scripts.benchmarks.architectures.profile_gemnet_quads example/NNP4MTase/QM_cluster/Yang-case/HcgC/raw/cluster-capped.pdb

Without paths, reconstruct the two HcgC benchmark frames from the repository.
Counts describe the unpadded topology. Byte counts cover individual arrays
in explicit enumeration. Peak memory depends on the execution path.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from enerzyme.models.gemnet import DEFAULT_LAYER_PARAMS_Q
from enerzyme.models.mp.quadruplets import QuadrupletIndices


CORE = next(layer["params"] for layer in DEFAULT_LAYER_PARAMS_Q if layer["name"] == "Core")


def bond_counts(positions):
    """Return directed central edges, outer degrees and counts before and after filtering."""
    xyz = np.asarray(positions, dtype=np.float64)
    pairs = cKDTree(xyz).query_pairs(CORE["int_cutoff"], output_type="ndarray")
    distances = np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1)
    # GraphContext.within uses strict cutoffs. query_pairs includes equality.
    inside = distances < CORE["int_cutoff"]
    pairs = pairs[inside]
    a, b = np.concatenate((pairs, pairs[:, ::-1])).T
    connected = np.tile(distances[inside] < CORE["emb_cutoff"], 2)
    # Each nonperiodic pair occurs once in each direction. Integer sparse
    # multiplication counts shared outer neighbors, including when a,b are
    # outside the embedding cutoff. No self-loops means these neighbors are
    # automatically distinct from a,b.
    neighbors = csr_matrix((np.ones(connected.sum(), dtype=np.int32), (a[connected], b[connected])),
                           shape=(len(xyz), len(xyz)))
    degree = np.diff(neighbors.indptr).astype(np.int64)
    common = neighbors @ neighbors.T
    shared = np.asarray(common[a, b]).ravel() if len(a) else np.empty(0, dtype=np.int64)
    candidates = degree[a] * degree[b]
    # First exclude c=b and d=a, then exclude c=d.
    kept = (degree[a] - connected) * (degree[b] - connected) - shared
    return a, b, degree, candidates, kept, shared


def percentiles(values):
    if not len(values):
        return {}
    levels = [0, 50, 90, 95, 99, 100]
    quantiles = np.percentile(values, levels, method="inverted_cdf")
    return {f"p{p}": int(v) for p, v in zip(levels, quantiles)}


def profile(positions):
    a, _, degree, candidates, kept, shared = bond_counts(positions)
    raw, valid = int(candidates.sum()), int(kept.sum())
    return {
        "atoms": len(positions),
        "xyz_sha256_le_float64": hashlib.sha256(np.asarray(positions, dtype="<f8").tobytes()).hexdigest(),
        "embedding_edges": int(degree.sum()),
        "central_bonds": len(a),
        "candidates": raw,
        "excluded_c_eq_b_or_d_eq_a": raw - valid - int(shared.sum()),
        "excluded_c_eq_d": int(shared.sum()),
        "kept": valid,
        "per_central_bond": {"candidates": percentiles(candidates), "kept": percentiles(kept)},
        "explicit_index_bytes": {
            "one_candidate_int64_array": 8 * raw,
            "one_kept_int64_array": 8 * valid,
            "kept_edge_ca_and_edge_db": 2 * 8 * valid,
            "kept_QuadrupletIndices": len(QuadrupletIndices._fields) * 8 * valid,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdb", nargs="*", type=Path)
    args = parser.parse_args()
    if args.pdb:
        from ase.io import read
        frames = (read(path, index=0).positions for path in args.pdb)
    else:
        from scripts.benchmarks.dynamics.hcg_md_frames import molecule
        frames = (molecule(size).positions for size in (545, 5999))
    print(json.dumps({
        "architecture": "GemNet-Q",
        "embedding_cutoff_angstrom": CORE["emb_cutoff"],
        "interaction_cutoff_angstrom": CORE["int_cutoff"],
        "topology": "First frame, nonperiodic, FP64 distances, strict cutoffs, directed edges",
        "percentiles": "Nearest rank over all directed central bonds, including empty neighborhoods",
        "memory": "Logical sizes of overlapping index sets in explicit enumeration",
        "frames": [profile(frame) for frame in frames],
    }, indent=2))


if __name__ == "__main__":
    main()
