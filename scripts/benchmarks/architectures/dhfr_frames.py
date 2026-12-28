"""Optional offline coordinate generation in an existing OpenMM environment.

Use the PDB bundled with OpenMM. Only the resulting coordinates are
consumed by the model benchmark. No ML model drives this trajectory.
"""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np


def shells(pdb, output):
    """Write the static protein, increasing hydration shells and periodic control."""
    rows = [line for line in pdb.read_text().splitlines() if line.startswith("ATOM")]
    # The exact PDB is checked below. It has 2489 protein atoms followed
    # by complete TIP3P waters in O,H,H order. Keep its original Å values.
    n = 2489
    z = np.array([dict(H=1, C=6, N=7, O=8, S=16)[line[12]] for line in rows])
    r = np.array([[float(line[i:i + 8]) for i in (30, 38, 46)] for line in rows])
    heavy = r[:n][z[:n] != 1]
    distances = [np.square(o[:, None] - heavy).sum(-1).min(axis=1) for o in np.array_split(r[n::3], 64)]
    order = np.argsort(np.concatenate(distances), kind="stable")
    output.mkdir()
    for count in (0, 512, 1536, 3584):
        water = n + 3 * order[:count, None] + np.arange(3)
        keep = np.concatenate((np.arange(n), water.ravel()))
        np.savez(output / f"dhfr{count}.npz", z=z[keep], R=r[None, keep])
    np.savez(output / "dhfr7023.npz", z=z, R=r[None])
    np.savez(output / "dhfr-box.npz", z=z, R=r[None], cell=62.23 * np.eye(3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdb", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--shells", action="store_true",
                        help="write static subsystems to a new directory, no OpenMM required")
    args = parser.parse_args()
    if sha256(args.pdb.read_bytes()).hexdigest() != "fc9759761d9b33c58b09a3d0bf1dbdb76f23dbe0e89a8bd92f43ebcf0f2f2fdf":
        raise ValueError("Expected the OpenMM 5dfr_solv-cube_equil.pdb benchmark.")
    if args.shells:
        return shells(args.pdb, args.output)

    import openmm as mm
    from openmm import app, unit

    pdb = app.PDBFile(str(args.pdb))
    system = app.ForceField("amber99sb.xml", "tip3p.xml").createSystem(
        pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=.9 * unit.nanometer,
        constraints=app.HBonds, hydrogenMass=1.5 * unit.amu,
    )
    integrator = mm.LangevinMiddleIntegrator(300. * unit.kelvin, 1. / unit.picosecond, 1. * unit.femtosecond)
    integrator.setRandomNumberSeed(413)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("CPU"), {"Threads": str(args.threads)})
    context.setPositions(pdb.positions)
    context.setVelocitiesToTemperature(300. * unit.kelvin, 412)
    z = np.asarray([a.element.atomic_number for a in pdb.topology.atoms()])
    frames = []
    for i in range(5):
        if i:
            integrator.step(40)
        state = context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=False)
        xyz = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        cell = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
        if not np.all(np.isfinite(xyz)):
            raise ValueError("Nonfinite trajectory.")
        print(mm.__version__, i * 40, state.getPotentialEnergy(), flush=True)
        frames.append(xyz)
    with args.output.open("xb") as stream:
        np.savez(stream, z=z, R=np.stack(frames), cell=cell, time_fs=np.arange(5) * 40)


if __name__ == "__main__":
    main()
