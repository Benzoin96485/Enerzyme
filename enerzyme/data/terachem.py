"""Convert pre-existing TeraChem labels and coordinates to a Datahub pickle."""

import json
from pathlib import Path
import pickle

import numpy as np


def _finite(value, shape, label):
    if np.shape(value) != shape or not np.isfinite(value).all():
        raise ValueError(f"Expected finite {label} with shape {shape}.")
    return value


def parse_xyz(xyz_file):
    with open(xyz_file) as stream:
        n = int(stream.readline())
        stream.readline()
        rows = [line.split() for line in stream if line.strip()]
    if n < 1 or len(rows) != n or any(len(row) != 4 for row in rows):
        raise ValueError(f"Expected one XYZ structure with {n} rows in {xyz_file}.")
    coords = np.array([row[1:] for row in rows], dtype=float)
    return [row[0] for row in rows], _finite(coords, (n, 3), "coordinates")


def _title_value(path, column):
    with open(path) as stream:
        stream.readline()
        fields = stream.readline().split()
    if len(fields) <= column:
        raise ValueError(f"Missing energy field {column + 1} on line 2 of {path}.")
    return _finite(float(fields[column]), (), "energy")


def parse_terachem_grad(grad_file):
    energy = _title_value(grad_file, 6)
    # Preserve the gradient sign. Datahub can negate it when loading Fa.
    grads = np.loadtxt(grad_file, skiprows=2, usecols=(1, 2, 3), ndmin=2) / 0.5291772108
    return energy, grads


def parse_dipole_new(path):
    with open(path) as stream:
        for _ in range(5):
            stream.readline()
        return np.array(stream.readline().split(), dtype=float) * 0.2081943


def parse_dipole(path):
    """Read the legacy shared table indexed by coordinate file name."""
    import pandas as pd

    table = pd.read_csv(path, sep=r"\s+", header=None)
    table[0] = table[0].str.strip(":")
    table = table.set_index(0).loc[:, 4:]
    table.columns = ["x", "y", "z"]
    return table


def picklizer(file_lists, output, flavor="terachem", use_chrg=True, use_dipole=True,
              new_dipole=True, provide_Q=None):
    """Create a new pickle from groups of paths. Extra metadata is retained.

    Each group has a coord file and either grad or energy. Use use_chrg=False
    or use_dipole=False when the corresponding labels are absent. Coordinates
    use angstroms, energies use Hartree and gradients use Hartree per angstrom.
    """
    if flavor != "terachem":
        raise ValueError("This converter supports only TeraChem.")
    data = []
    table_path = table = None
    for i, group in enumerate(file_lists):
        if not isinstance(group, dict) or "coord" not in group or ("grad" in group) == ("energy" in group):
            raise ValueError(f"Entry {i} needs coord and exactly one of grad and energy.")
        symbols, coords = parse_xyz(group["coord"])
        record = dict(group, atom_type=symbols, coord=coords)
        if "grad" in group:
            record["energy"], grad = parse_terachem_grad(group["grad"])
            record["grad"] = _finite(grad, coords.shape, "gradient")
        else:
            record["energy"] = _title_value(group["energy"], 0)
        if use_chrg:
            charges = np.loadtxt(group["chrg"], usecols=4, ndmin=1)
            record["chrg"] = _finite(charges, (len(symbols),), "charge")
        else:
            record.pop("chrg", None)
        if provide_Q is not None:
            record["total_chrg"] = _finite(provide_Q, (), "total charge")
        if use_dipole:
            if new_dipole:
                dipole = parse_dipole_new(group["dipole"])
            else:
                if group["dipole"] != table_path:
                    table_path = group["dipole"]
                    table = parse_dipole(table_path)
                dipole = table.loc[Path(group["coord"]).name].to_numpy(dtype=float)
            record["dipole"] = _finite(dipole, (3,), "dipole")
        else:
            record.pop("dipole", None)
        data.append(record)
    if not data:
        raise ValueError("No structures to convert.")
    with open(output, "xb") as stream:
        pickle.dump(data, stream)
    return data


def convert_manifest(manifest, output, charge=None):
    """Resolve relative file names against a JSON manifest and validate labels."""
    manifest = Path(manifest)
    entries = json.loads(manifest.read_text())
    if not isinstance(entries, list) or not entries or not all(isinstance(row, dict) for row in entries):
        raise ValueError("Expected a non-empty JSON list of file groups.")
    keys = set(entries[0])
    if keys - {"coord", "grad", "energy", "chrg", "dipole"} or any(set(row) != keys for row in entries):
        raise ValueError("Use the same file keys in all groups (coord, grad or energy, optional chrg and dipole).")
    paths = [{k: manifest.parent / value for k, value in row.items()} for row in entries]
    return picklizer(paths, output, use_chrg="chrg" in keys, use_dipole="dipole" in keys, provide_Q=charge)
