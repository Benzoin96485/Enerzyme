"""HcgC benchmark geometries and shared seven-frame molecular dynamics replay."""
from collections import defaultdict
from pathlib import Path

from ase import Atoms
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "test/fixtures/validation/hcg_md_frames.npz"


def trajectory(size):
    """Return atomic numbers [N] and FP32 positions [7, N, 3] in angstrom."""
    if size not in (545, 5999):
        raise ValueError("Available HcgC trajectories have 545 and 5999 atoms")
    with np.load(FRAMES, allow_pickle=False) as data:
        return data[f"Z_{size}"], data[f"R_{size}"]


def molecule(size):
    """Select the capped cluster or solute plus its nearest 434 intact waters."""
    root = ROOT / "example/NNP4MTase/QM_cluster/Yang-case/HcgC/raw"
    path = root / ("cluster-capped.pdb" if size == 545 else "initial.pdb")
    lines = [s for s in path.read_text().splitlines() if s.startswith(("ATOM  ", "HETATM"))]
    symbols = [s[76:78].strip().capitalize() for s in lines]
    positions = np.array([[float(s[k:k + 8]) for k in (30, 38, 46)] for s in lines])
    indices = list(range(len(lines)))
    if size == 5999:
        water = defaultdict(list)
        indices = []
        for i, line in enumerate(lines):
            residue = line[17:20].strip().upper()
            if residue == "WAT":
                water[line[21:27]].append(i)
            elif residue not in ("NA+", "NA", "CL-"):
                indices.append(i)
        groups = list(water.values())
        heavy = positions[[i for i in indices if symbols[i] != "H"]]
        oxygen = positions[[g[0] for g in groups]]
        distances = np.concatenate([
            ((block[:, None] - heavy) ** 2).sum(-1).min(1) for block in np.array_split(oxygen, 128)
        ])
        for i in np.argsort(distances, kind="stable")[:434]:
            indices.extend(groups[i])
        indices.sort()
    if len(indices) != size:
        raise ValueError(f"Expected {size} atoms in {path}, selected {len(indices)}")
    return Atoms([symbols[i] for i in indices], positions=positions[indices], info={"charge": 0, "spin": 1})
