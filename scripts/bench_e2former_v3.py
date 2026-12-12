"""Compare exact Flash A2H bank pruning and optional sparse kernels on the same weights.

Run with PYTHONPATH=. python scripts/bench_e2former_v3.py --device cuda --side 6
"""
import argparse
import statistics
import time

import torch

from enerzyme.models.ff import build_model


def sample(side, device):
    # A nonperiodic lattice of water triplets with one central site replaced
    # by a small solute. Only the initial topology assigns the oxygen roles.
    grid = torch.arange(side, dtype=torch.float32)
    points = torch.cartesian_prod(grid, grid, grid) * 3.1
    center = ((points / 3.1).round() == side // 2).all(dim=1)
    positions = points[:, None] + points.new_tensor([[0., 0., 0.], [.96, 0., 0.], [-.24, .93, 0.]])
    numbers = torch.tensor([8, 1, 1]).repeat(len(points), 1)
    numbers[center] = torch.tensor([6, 7, 8])
    water = numbers == 8
    water[center] = False
    positions = positions.flatten(0, 1)
    from enerzyme.data.neighbor_list import cutoff_neighbor_list

    i, j, _ = cutoff_neighbor_list(positions.numpy(), 5.0)
    return dict(Ra=positions.to(device).requires_grad_(), Za=numbers.flatten().to(device),
                idx_i=torch.as_tensor(i, device=device), idx_j=torch.as_tensor(j, device=device),
                hoh_o_mask=water.flatten().to(device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--side", type=int, default=5)
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    if args.side < 2 or args.reps < 1:
        parser.error("side must be >= 2 and reps >= 1")
    device = torch.device(args.device)
    torch.manual_seed(17)
    model = build_model("e2former_v3_flash", verbose=0).to(device).eval().requires_grad_(False)
    data = sample(args.side, device)
    high = (data["Za"] != 1) & ~data["hoh_o_mask"]
    reached = data["idx_j"][high[data["idx_i"]]].unique().numel()
    print(f"{device}, FP32, {high.numel()} atoms, {data['idx_i'].numel()} edges, {reached} reachable rows")
    modes = [("full", 0, False), ("union", 0.9, False)]
    if device.type == "cuda":
        from enerzyme.models.mp.equivariant.kernels import triton_kernels_available
        if triton_kernels_available():
            modes.extend([("full+Triton", 0, True), ("union+Triton", 0.9, True)])

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def step():
        result = model(data)
        return result["E"].detach(), result["Fa"].detach()

    reference = None
    for mode, ratio, triton in modes:
        model.embed.union_ratio = ratio
        model.embed.use_triton = triton
        for _ in range(3):
            result = step()
        if reference is None:
            reference = result
        errors = [(a - b).abs().max().item() for a, b in zip(result, reference)]
        sync()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(args.reps):
            start = time.perf_counter()
            step()
            sync()
            times.append(1000 * (time.perf_counter() - start))
        peak = ""
        if device.type == "cuda":
            peak = f" peak={torch.cuda.max_memory_allocated(device) / 2**20:.1f} MiB"
        print(f"{mode:<14} median E+F={statistics.median(times):.2f} ms{peak} "
              f"max |dE|={errors[0]:.3g}, max |dF|={errors[1]:.3g}", flush=True)


if __name__ == "__main__":
    main()
