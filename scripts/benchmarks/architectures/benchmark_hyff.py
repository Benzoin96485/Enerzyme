"""Time an energy and force step on a fixed graph, with and without layer pruning."""

import argparse
import statistics
import time

import torch

from enerzyme.models.ff import build_model
from enerzyme.models.hyff import VARIANTS, build_params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--atoms", type=int, default=512)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument(
        "--presets",
        nargs="+",
        choices=[k for k, v in VARIANTS.items() if v.family != "pro"],
        default=["presto", "mol-flash", "moderato"],
    )
    args = parser.parse_args()
    torch.manual_seed(123)
    device = torch.device(args.device)
    n = args.atoms
    print(device, torch.get_default_dtype(), flush=True)
    pos = torch.rand(n, 3, device=device) * (n / 0.1) ** (1 / 3)
    z = torch.tensor([1, 6, 7, 8], device=device)[torch.randint(4, (n,), device=device)]
    dist = torch.cdist(pos, pos)
    for preset in args.presets:
        params = build_params(preset)
        params["atomic_numbers"] = [1, 6, 7, 8]
        edges = (dist < params["cutoff_sr"]).fill_diagonal_(False)
        i, j = torch.where(edges)
        batch = dict(Za=z, Ra=pos.requires_grad_(), idx_i=i, idx_j=j, batch_seg=torch.zeros_like(z), N=[n])
        model = build_model("hyff", build_params=params, verbose=0).to(device).eval()
        times = []
        for prune in (False, True):
            for block in model.blocks:
                if hasattr(block, "prune"):
                    block.prune = prune and block.cutoff < params["cutoff_sr"]
                if getattr(block, "efm", None) is not None:
                    block.efm.prune = prune
            for _ in range(4):
                result = model(batch)
            if not prune:
                ref = {k: result[k].detach() for k in ("E", "Fa")}
            else:
                for k in ref:
                    torch.testing.assert_close(result[k], ref[k], atol=2e-5, rtol=2e-5)
            durations = []
            for _ in range(args.steps):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                model(batch)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                durations.append((time.perf_counter() - start) * 1000)
            times.append(statistics.median(durations))
        replay = ""
        if device.type == "cuda":
            from enerzyme.models.hyff.inference import FixedGraph

            captured = FixedGraph(model, batch)
            energy, force = captured(pos)
            torch.testing.assert_close(energy, ref["E"], atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(force, ref["Fa"], atol=2e-5, rtol=2e-5)
            durations = []
            for _ in range(args.steps):
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                captured(pos)
                torch.cuda.synchronize(device)
                durations.append((time.perf_counter() - start) * 1000)
            ms = statistics.median(durations)
            replay = f", replay {ms:.3f} ms ({min(times)/ms:.2f}x vs best eager)"
            del captured
        print(
            f"{preset} {n} atoms, {len(i)} directed edges, full {times[0]:.3f} ms, "
            f"pruned {times[1]:.3f} ms, {times[0]/times[1]:.2f}x{replay}",
            flush=True,
        )


if __name__ == "__main__":
    main()
