"""Compare PIMA backends on identical energy and force workloads."""

import argparse
import statistics
import time

import torch

from core_harness import build, make_batch, random_molecules


def measure(model, batch, training, repeats):
    device = batch["Ra"].device
    cuda = device.type == "cuda"
    model.train(training)

    def run():
        model.zero_grad(set_to_none=True)
        out = model({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
        if training:
            (out["E"].square().mean() + out["Fa"].square().mean()).backward()
        return out["E"].detach(), out["Fa"].detach()

    for _ in range(3):
        run()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        outputs = run()
        if cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    memory = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
    return statistics.median(times), memory, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--atoms", type=int, nargs="+", default=[64, 166])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    if min(args.batch_size, args.reps, *args.atoms) < 1:
        parser.error("batch size, repeats and atom counts must be positive")
    torch.manual_seed(42)
    model = build("visnet_pima").to(args.device).float()
    print(torch.__version__, args.device, torch.get_num_threads(), "threads")
    if args.device.startswith("cuda"):
        print(torch.cuda.get_device_name())
    for n in args.atoms:
        batch = make_batch(random_molecules(42, [n] * args.batch_size), torch.float32)
        batch = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        for training in (False, True):
            baseline = None
            for backend in ("sparse", "auto"):
                model.blocks[-1].backend = backend
                ms, memory, outputs = measure(model, batch, training, args.reps)
                if baseline is None:
                    baseline = outputs
                else:
                    torch.testing.assert_close(outputs, baseline, rtol=1e-3, atol=1e-4)
                peak = "" if memory is None else f" peak={memory:.1f} MiB"
                print(f"B={args.batch_size} N={n} train={training} {backend} {ms:.3f} ms{peak}", flush=True)


if __name__ == "__main__":
    main()
