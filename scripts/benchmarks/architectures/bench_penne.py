"""Compare dense expert evaluation to receiver routing and final-shell pruning."""

import argparse

import torch

from enerzyme.diagnostics.harness import build, make_batch, measure_energy_forces, measure_steps, random_molecules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--atoms", type=int, nargs="+", default=[64, 166])
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--double", action="store_true")
    args = parser.parse_args()
    if min(args.reps, *args.atoms) < 1:
        parser.error("repeats and atom counts must be positive")
    if args.replay and (args.train or not args.device.startswith("cuda")):
        parser.error("replay requires CUDA inference")
    torch.manual_seed(42)
    dtype = torch.float64 if args.double else torch.float32
    model = build("penne").to(args.device, dtype)
    print(torch.__version__, args.device, dtype, torch.get_num_threads(), "threads")
    if args.device.startswith("cuda"):
        print(torch.cuda.get_device_name())
    for n in args.atoms:
        batch = make_batch(random_molecules(42, [n]), dtype)
        batch = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        for fast in (False, True):
            for block in model.blocks:
                block.routed = fast
                block.prune = fast and block.cutoff < model.cutoff_sr
            ms, peak, out = measure_energy_forces(model, batch, args.train, args.reps)
            if not fast:
                ref, baseline = out, ms
            else:
                tol = 1.e-8 if args.double else 5.e-4
                torch.testing.assert_close(out, ref, atol=tol, rtol=tol)
            memory = "" if peak is None else f" peak={peak:.1f} MiB"
            print(f"N={n} train={args.train} optimized={fast} {ms:.3f} ms "
                  f"speedup={baseline/ms:.2f}x{memory}", flush=True)

        if args.replay:
            from enerzyme.models.penne.inference import MolecularReplay

            replay = MolecularReplay(model, batch)
            positions = batch["Ra"]
            ms, _, output = measure_steps(lambda: replay(positions), positions.device, args.reps)
            torch.testing.assert_close(output, ref, atol=tol, rtol=tol)
            print(f"N={n} replay={replay.done.item()} {ms:.3f} ms speedup={baseline/ms:.2f}x", flush=True)


if __name__ == "__main__":
    main()
