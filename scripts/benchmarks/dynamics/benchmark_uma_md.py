"""Time complete, synchronized ASE Verlet steps with the native or published UMA backend."""
import argparse
import json
import statistics
import time

import numpy as np
import torch
from ase import units
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure", help="nonperiodic ASE structure with charge and spin metadata")
    parser.add_argument("checkpoint", help="path to uma-s-1p2p1.pt")
    parser.add_argument("--backend", choices=["native", "nitro"], default="native")
    parser.add_argument("--precision", choices=["mixed", "float32"], default="mixed")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=475)
    parser.add_argument("--output", required=True, help="JSON benchmark record")
    parser.add_argument("--frames", help="optional NPZ with initial/final energies, positions and forces")
    args = parser.parse_args()
    if args.warmup < 0 or args.steps < 1:
        parser.error("warmup must be nonnegative and steps must be positive")
    atoms = read(args.structure)
    charge = atoms.info.get("charge", 0)
    multiplicity = atoms.info.get("multiplicity", atoms.info.get("spin", 1))
    if any(atoms.pbc) or int(charge) != charge or int(multiplicity) != multiplicity:
        parser.error("expected a nonperiodic molecule with integral charge and multiplicity")
    atoms.info.update(charge=int(charge), spin=int(multiplicity), multiplicity=int(multiplicity))
    if args.backend == "native":
        from enerzyme.tasks.pretrained import pretrained_calculator
        atoms.calc = pretrained_calculator("uma-s-1p2p1", args.checkpoint, device="cuda", precision=args.precision)
    else:
        from fairchem.core import FAIRChemCalculator
        from fairchem.core.calculate import pretrained_mlip
        unit = pretrained_mlip.get_predict_unit(args.checkpoint, device="cuda", inference_settings="nitro")
        atoms.calc = FAIRChemCalculator(unit, task_name="omol")
    MaxwellBoltzmannDistribution(atoms, temperature_K=300, rng=np.random.RandomState(args.seed))
    dyn = VelocityVerlet(atoms, timestep=0.1 * units.fs)
    initial_force = atoms.get_forces()
    initial_energy = atoms.get_potential_energy()
    initial_positions = atoms.get_positions()
    dyn.run(args.warmup)
    elapsed = []
    for _ in range(args.steps):
        torch.cuda.synchronize()
        start = time.perf_counter()
        dyn.run(1)
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - start)
    force, energy = atoms.get_forces(), atoms.get_potential_energy()
    if not all(np.isfinite(v).all() for v in (initial_force, initial_energy, atoms.positions, force, energy)):
        raise ValueError("Nonfinite MD output")
    if args.frames:
        np.savez(args.frames, z=atoms.numbers, initial_positions=initial_positions, initial_forces=initial_force,
                 initial_energy=initial_energy, positions=atoms.positions, forces=force, energy=energy)
    result = dict(backend=args.backend, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  atoms=len(atoms), charge=int(charge), multiplicity=int(multiplicity), timestep_fs=0.1,
                  warmup=args.warmup, steps=args.steps, seed=args.seed, elapsed_s=elapsed,
                  mean_s=statistics.mean(elapsed), median_s=statistics.median(elapsed),
                  peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"{len(atoms)} atoms, {result['mean_s']:.4f} s/step, {result['peak_allocated_GiB']:.2f} GiB")


if __name__ == "__main__":
    main()
