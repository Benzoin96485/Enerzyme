"""Fit a fixed recipe on the public MD17 aspirin labels."""

import argparse
from contextlib import nullcontext
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from enerzyme.models.mp.nn.md_kernels import CUDA_CHANNEL_SCHEDULES, channel_product_kernels
from scripts.audits.contacts.audit_topology_limits import equflash_model


def train(path, output, steps, *, recipe=None, seed=2026, replay=False, channel_schedule=None,
          device="cuda", batch_seed=None):
    """Fit one model. A separate CPU sampler lets different devices see the same batches."""
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose CPU or CUDA.")
    if device.type != "cuda" and (replay or channel_schedule is not None):
        raise ValueError("Replay and channel schedules require CUDA.")
    with np.load(path, allow_pickle=False) as source:
        frame = source["index"]
        if (not np.array_equal(frame[:256], np.arange(256)) or not np.all(frame[256:] >= 4096)
                or len(set(frame)) != 1256 or len(frame) != 1256):
            raise ValueError("Unexpected MD17 aspirin split.")
        z = torch.tensor(source["z"], dtype=torch.long, device=device)
        r = torch.tensor(source["R"], device=device, dtype=torch.float32)
        raw = source["E"].reshape(-1)
        mean, std = raw[256:1206].mean(), raw[256:1206].std()
        e = torch.tensor((raw - mean) / std, device=device, dtype=torch.float32)
        f = torch.tensor(source["F"] / std, device=device, dtype=torch.float32)
    torch.manual_seed(seed)
    if recipe is None:
        net = equflash_model().to(device)
    else:
        from enerzyme.certification import load_model

        net = load_model(recipe, device=device, dtype=torch.float32, init_seed=seed)
    from enerzyme.certification.inputs import model_digest, tensor_digest

    initial = model_digest(net.eval())
    if batch_seed is None:
        sampled_ids = torch.empty(steps, 8, dtype=torch.long, device=z.device)
    else:
        rng = torch.Generator(device="cpu").manual_seed(batch_seed)
        sampled_ids = torch.randint(256, 1206, (steps, 8), generator=rng, device="cpu").to(z.device)
    n = len(z)
    left, right = torch.where(~torch.eye(n, dtype=torch.bool, device=device))

    def inputs(ids):
        size = ids.numel()
        shifts = n * torch.arange(size, device=z.device)[:, None]
        return dict(
            Ra=r[ids].reshape(-1, 3).requires_grad_(),
            Za=z.repeat(size),
            N=[n] * size,
            batch_seg=torch.arange(size, device=z.device).repeat_interleave(n),
            idx_i=(left + shifts).flatten(),
            idx_j=(right + shifts).flatten(),
        )

    def batch(ids):
        result = net(inputs(ids))
        return result["E"].flatten() - e[ids], result["Fa"].view(-1, n, 3) - f[ids]

    def training_context():
        return channel_product_kernels(channel_schedule) if channel_schedule else nullcontext()

    def check_dispatch(counts):
        if counts is not None and (not counts["attempts"] or counts["executed"] != counts["attempts"]):
            raise ValueError(f"Incomplete training dispatch for {channel_schedule}: {counts}")

    setup = 0.
    if replay:
        from enerzyme.models.mp.replay import ForceLossReplay

        torch.cuda.synchronize(device)
        t0 = perf_counter()
        first = inputs(torch.arange(256, 264, device=z.device))
        with training_context() as counts:
            capture = ForceLossReplay(net.train(), first, edge_capacity=len(first["idx_i"]), energy_weight=.2)
        check_dispatch(counts)
        net = capture.model
        torch.cuda.synchronize(device)
        setup = perf_counter() - t0
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=1e-5)
    if z.is_cuda:
        torch.cuda.synchronize(device)
    start = perf_counter()
    best = math.inf
    for step in range(steps + 1):
        if step % 200 == 0 or step == steps:
            net.eval()
            de, df = batch(torch.arange(1206, 1256, device=z.device))
            mae = [float(x.detach().abs().mean()) * std for x in (de, df)]
            print(step, round(perf_counter() - start, 2), *mae, flush=True)
            if mae[1] < best:
                best = mae[1]
                torch.save(
                    dict(
                        architecture="equflashv2" if recipe is None else "recipe",
                        seed=seed,
                        initial=initial,
                        batch_seed=batch_seed,
                        sampled_ids=sampled_ids[:step].to("cpu", copy=True),
                        model=net.state_dict(),
                        mean=float(mean),
                        std=float(std),
                        step=step,
                        validation=list(map(float, mae)),
                        train=torch.from_numpy(frame[256:1206]),
                        valid=torch.from_numpy(frame[1206:]),
                    ),
                    output,
                )
            del de, df
        if step == steps:
            break
        net.train()
        lr = 0.0015 * min((step + 1) / 100, 1.0) * (0.55 + 0.45 * math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        if batch_seed is None:
            ids = torch.randint(256, 1206, (8,), device=z.device)
            sampled_ids[step].copy_(ids)
        else:
            ids = sampled_ids[step]
        with training_context() as counts:
            if replay:
                data = inputs(ids)
                capture(data["Ra"], data["idx_i"], data["idx_j"], e[ids], f[ids].reshape(-1, 3))
            else:
                de, df = batch(ids)
                loss = 0.2 * de.square().mean() + df.square().mean()
                loss.backward()
            if not replay:
                check_dispatch(counts)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
        opt.step()
    if z.is_cuda:
        torch.cuda.synchronize(device)
    return dict(seconds=perf_counter() - start, setup_seconds=setup, steps=steps, validation_force_mae=float(best),
                initial=initial, batch_seed=batch_seed, batches=tensor_digest([("ids", sampled_ids)]),
                channel_schedule=channel_schedule,
                hits=capture.hits if replay else 0, misses=capture.misses if replay else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--recipe", type=Path, help="standalone recipe YAML, default is EquFlashV2")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-seed", type=int,
                        help="generate all row indices with an independent CPU generator before timing")
    parser.add_argument("--replay", action="store_true", help="capture the training step on a fixed composition")
    parser.add_argument("--channel-schedule", choices=CUDA_CHANNEL_SCHEDULES,
                        help="require a specific channel schedule during training, keep validation unchanged")
    args = parser.parse_args()
    print(train(args.data, args.out, args.steps, recipe=args.recipe, seed=args.seed, replay=args.replay,
                channel_schedule=args.channel_schedule, device=args.device, batch_seed=args.batch_seed))
