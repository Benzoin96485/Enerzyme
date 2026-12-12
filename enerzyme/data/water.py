"""Make static per-atom water-oxygen labels from a molecular topology."""

import numpy as np


def water_oxygen_mask(atoms, bonds=None):
    """Flag oxygens with two terminal hydrogen neighbours and no other bonds.

    Supply zero-based covalent index pairs (one or both directions). If
    omitted, estimate the graph once from an ASE reference frame using the
    UBio-MolFM distance rule, including periodic images. Check inferred
    labels before use and keep the array fixed along a trajectory.
    """
    z = atoms.numbers
    if bonds is None:
        from ase.data import covalent_radii, vdw_radii
        from ase.neighborlist import neighbor_list

        radii = 1.5 * covalent_radii.copy()
        known = np.flatnonzero(np.isfinite(vdw_radii))
        radii[known] = vdw_radii[known]
        i, j, d = neighbor_list("ijd", atoms, cutoff=0.55 * radii[z])
        # A periodic image of the same atom is not a distinct bond partner.
        keep = (i != j) & (d > 0.1)
        bonds = np.column_stack((i[keep], j[keep]))
    pairs = np.asarray(bonds)
    if not pairs.size:
        return np.zeros(len(z), dtype=bool)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu"
            or pairs.min() < 0 or pairs.max() >= len(z) or (pairs[:, 0] == pairs[:, 1]).any()):
        raise ValueError("bonds must contain distinct, zero-based pairs of atom indices")
    a, b = np.unique(np.sort(pairs, axis=1), axis=0).astype(np.intp).T
    src, dst = np.concatenate((a, b)), np.concatenate((b, a))
    degree = np.bincount(src, minlength=len(z))
    terminal_h = (z == 1) & (degree == 1)
    count = np.bincount(src[terminal_h[dst]], minlength=len(z))
    return (z == 8) & (degree == 2) & (count == 2)
