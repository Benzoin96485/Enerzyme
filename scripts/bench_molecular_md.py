"""Time ASE energy and force evaluations on consecutive saved trajectory frames."""
import argparse
import json
from statistics import median
from time import perf_counter

from ase.io import read
import torch

from enerzyme.tasks.calculator import get_calculator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", help="Enerzyme training output containing config.yaml and weights")
    parser.add_argument("trajectory", help="ASE-readable structure or trajectory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float64", choices=("float32", "float64"))
    parser.add_argument("--neighbor-list", choices=("full", "full_pairs", "cutoff"), default="full")
    parser.add_argument("--cutoff", type=float)
    parser.add_argument("--skin", type=float, default=0.0)
    parser.add_argument("--no-fused-kernels", action="store_true")
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    frames = read(args.trajectory, index=":")
    if not frames:
        parser.error("trajectory contains no frames")
    calc = get_calculator(args.model_dir, device=args.device, dtype=args.dtype,
                          neighbor_list_type=args.neighbor_list, neighbor_list_cutoff=args.cutoff,
                          neighbor_list_skin=args.skin, use_fused_kernels=not args.no_fused_kernels)
    device = torch.device(args.device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    calc.calculate(frames[0], properties=["energy", "forces"])
    rounds = []
    for _ in range(args.rounds):
        sync()
        start = perf_counter()
        for atoms in frames:
            calc.calculate(atoms, properties=["energy", "forces"])
        sync()
        rounds.append(1000 * (perf_counter() - start) / len(frames))
    print(json.dumps(dict(frames=len(frames), dtype=args.dtype, device=str(device),
                          mean_ms_per_frame_by_round=rounds, median_ms_per_frame=median(rounds)),
                     indent=2))


if __name__ == "__main__":
    main()
