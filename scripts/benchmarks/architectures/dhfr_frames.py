"""Optional offline coordinate generation in an existing OpenMM environment.

Use the PDB bundled with OpenMM. Only the resulting coordinates are
consumed by the model benchmark. No ML model drives this trajectory.
"""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np


def main():
    import openmm as mm
    from openmm import app, unit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdb", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if sha256(args.pdb.read_bytes()).hexdigest() != "fc9759761d9b33c58b09a3d0bf1dbdb76f23dbe0e89a8bd92f43ebcf0f2f2fdf":
        raise ValueError("Expected the OpenMM 5dfr_solv-cube_equil.pdb benchmark.")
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
