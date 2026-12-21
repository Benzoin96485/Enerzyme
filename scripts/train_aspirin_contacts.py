"""Fit paired EquFlashV2 models on the public MD17 aspirin labels."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.audit_topology_limits import equflash_model


def train(path, output, steps, model="equflashv2"):
    with np.load(path, allow_pickle=False) as source:
        frame = source["index"]
        assert np.all(frame[256:] >= 4096) and len(set(frame)) == len(frame) == 1256
        z = torch.tensor(source["z"], dtype=torch.long, device="cuda")
        r = torch.tensor(source["R"], device="cuda", dtype=torch.float32)
        raw = source["E"].reshape(-1)
        mean, std = raw[256:1206].mean(), raw[256:1206].std()
        e = torch.tensor((raw - mean) / std, device="cuda", dtype=torch.float32)
        f = torch.tensor(source["F"] / std, device="cuda", dtype=torch.float32)
    torch.manual_seed(2026)
    net = equflash_model(post_gate=model == "equflashv2_tapered").cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=1e-5)
    n = len(z)
    left, right = torch.where(~torch.eye(n, dtype=torch.bool, device="cuda"))

    def batch(ids):
        size = ids.numel()
        shifts = n * torch.arange(size, device=z.device)[:, None]
        data = dict(
            Ra=r[ids].reshape(-1, 3).requires_grad_(),
            Za=z.repeat(size),
            N=[n] * size,
            batch_seg=torch.arange(size, device=z.device).repeat_interleave(n),
            idx_i=(left + shifts).flatten(),
            idx_j=(right + shifts).flatten(),
        )
        result = net(data)
        return result["E"].flatten() - e[ids], result["Fa"].view(-1, n, 3) - f[ids]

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
                        architecture=model,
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
        de, df = batch(torch.randint(256, 1206, (8,), device=z.device))
        loss = df.square().mean() + 0.2 * de.square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
        opt.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--model", choices=("equflashv2", "equflashv2_tapered"), default="equflashv2")
    args = parser.parse_args()
    train(args.data, args.out, args.steps, args.model)
