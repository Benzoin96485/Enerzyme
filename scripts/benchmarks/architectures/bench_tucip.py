"""Time and validate TUCIP cloud graph variants using Enerzyme's paired calibrator."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.calibration import calibrate_layers


def molecule(n, device, spacing):
    """Perturbed nonperiodic lattice. Include both active and skin pairs."""
    rng = torch.Generator().manual_seed(2026)
    side = round(n ** (1 / 3))
    if side**3 < n:
        side += 1
    grid = torch.arange(side)
    pos = torch.cartesian_prod(grid, grid, grid)[:n] * spacing
    pos += 0.12 * torch.randn((n, 3), generator=rng)
    z = torch.tensor([1, 6, 7, 8])[torch.randint(4, (n,), generator=rng)]
    return dict(
        Ra=pos.to(device),
        Za=z.to(device),
        N=[n],
        batch_seg=torch.zeros_like(z, device=device),
    )


def compare_inference(model, data, args):
    """Interleave all requested implementations with the same weights and inputs."""
    pos = data["Ra"]

    def sync():
        if pos.is_cuda:
            torch.cuda.synchronize(pos.device)

    def eager(x, net=model):
        out = net(dict(data, Ra=x.detach().requires_grad_()))
        return out["E"].detach(), out["Fa"].detach()

    runs = {"enerzyme": eager}
    if args.upstream:
        from tucip import TUCIP

        torch.manual_seed(123)
        ref = (
            TUCIP(k_bond_splats=args.k, d_ffn=201 if args.k else 204)
            .to(pos.device)
            .prepare_for_inference()
        )
        model.load_tucip_state_dict(ref.state_dict())

        def evaluate(x):
            e, f = ref(x.detach()[None], data["Za"][None])
            return e.detach(), f[0].detach()

        runs["upstream"] = evaluate
    if args.live:
        from enerzyme.models.mp.recipe import freeze_recipe

        sync()
        start = perf_counter()
        snapshot = freeze_recipe(model, triton=args.kernels, compact=args.live == "compact")
        sync()
        print(dict(live=args.live, kernels=args.kernels, freeze_ms=round((perf_counter() - start) * 1e3, 2)))
        runs["live_" + args.live] = lambda x: eager(x, snapshot)
    if args.replay:
        from enerzyme.models.tucip.inference import MolecularReplay

        variants = {"replay": args.kernels}
        if args.compare_portable:
            variants["portable"] = False
        for label, kernels in variants.items():
            sync()
            start = perf_counter()
            replay = MolecularReplay(
                model, data, pair_skin=args.pair_skin, kernels=kernels
            )
            sync()
            runs[label] = replay
            print({label + "_capture_ms": round((perf_counter() - start) * 1e3, 2)})
        print(
            dict(
                replay_candidates=len(replay.topology[1].i),
                replay_edges=[len(plan.graph.i) for plan in replay.plans],
                kernels=args.kernels,
                pair_skin=args.pair_skin,
            )
        )

    # Test changed coordinates and a deliberate skin miss before measuring.
    delta = torch.zeros_like(pos)
    delta[0, 0] = 1.0
    errors = {key: [0.0, 0.0] for key in list(runs)[1:]}

    def compare(outputs):
        ref_e, ref_f = outputs["enerzyme"]
        for name in errors:
            e, f = outputs[name]
            torch.testing.assert_close((e, f), (ref_e, ref_f), atol=1e-4, rtol=1e-4)
            errors[name] = [
                max(errors[name][0], float((e - ref_e).abs().max())),
                max(errors[name][1], float((f - ref_f).abs().max())),
            ]

    for shift in (0.0, 0.04, 0.35):
        x = pos + shift * delta
        compare({name: run(x) for name, run in runs.items()})
    # A synthetic walk exposes support misses hidden by moving one atom.
    walk = None
    if args.walk_std:
        steps = torch.randn(
            (args.repeats, *pos.shape), generator=torch.Generator().manual_seed(724)
        )
        walk = pos + args.walk_std * steps.cumsum(0).to(pos)
        print(
            dict(
                walk_std=args.walk_std, max_drift=float((walk - pos).norm(dim=-1).max())
            )
        )
    times = {name: [] for name in runs}
    misses = {name: 0 for name in runs if name in ("portable", "replay")}
    for i in range(args.repeats + 2):
        x = pos + (i % 5) * 0.01 * delta
        if walk is not None:
            x = pos if i < 2 else walk[i - 2]
        outputs = {}
        for name in list(runs) if i % 2 else reversed(runs):
            sync()
            start = perf_counter()
            outputs[name] = runs[name](x)
            sync()
            times[name].append((perf_counter() - start) * 1e3)
            if name in misses and i >= 2:
                misses[name] += int(runs[name].expired.item())
        if i >= 2:
            compare(outputs)
    print(dict(max_abs_E_Fa=errors))
    if args.replay:
        print(dict(fallbacks=misses))
    if walk is not None:
        print(
            dict(
                mean_ms={
                    name: round(sum(ts[2:]) / args.repeats, 3)
                    for name, ts in times.items()
                }
            )
        )
    print(
        dict(median_ms={name: round(median(ts[2:]), 3) for name, ts in times.items()})
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atoms", type=int, default=64)
    parser.add_argument("--spacing", type=float, default=2.4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--training", action="store_true")
    parser.add_argument(
        "--upstream",
        action="store_true",
        help="time the optional upstream tucip package",
    )
    parser.add_argument(
        "--live", choices=("full", "compact"), help="freeze weights and prepare rows as sites move"
    )
    parser.add_argument(
        "--replay", action="store_true", help="time frozen CUDA Graph replay"
    )
    parser.add_argument(
        "--pair-skin", type=float, help="extra radius for guarded per-block site lists"
    )
    parser.add_argument(
        "--kernels",
        action="store_true",
        help="lower matching messages with shared Enerzyme Triton kernels",
    )
    parser.add_argument(
        "--compare-portable",
        action="store_true",
        help="also time the same replay without fused kernels",
    )
    parser.add_argument(
        "--walk-std",
        type=float,
        default=0.0,
        help="standard deviation in Å of independent Cartesian increments for every atom",
    )
    parser.add_argument("--workspace-mib", type=int, default=32)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    comparison = args.upstream or args.replay or args.live
    if (
        not math.isfinite(args.walk_std)
        or args.walk_std < 0
        or (args.walk_std and not comparison)
    ):
        parser.error("--walk-std needs a nonnegative value and --live, --upstream or --replay")
    if args.compare_portable and not (args.kernels and args.replay):
        parser.error("--compare-portable requires --replay and --kernels")
    if args.pair_skin is not None and not args.replay:
        parser.error("--pair-skin requires --replay")
    if args.kernels and not (args.live or args.replay):
        parser.error("--kernels requires --live or --replay")
    if comparison and (args.training or args.profile):
        parser.error("--live, --replay and --upstream are inference comparisons only")
    if args.atoms < 1 or args.repeats < 3:
        parser.error("supply at least 1 atom and 3 repeats")
    torch.manual_seed(123)
    data = molecule(args.atoms, args.device, args.spacing)
    layers = [
        dict(
            name="Core", params=dict(k_bond_splats=args.k, d_ffn=201 if args.k else 204)
        ),
        dict(name="EnergyReduce"),
        dict(name="Force"),
    ]
    model = build_model("tucip", layers, dict(block_backend="recipe"), verbose=0).to(
        args.device
    )
    model.train(args.training)
    if not args.training:
        model.requires_grad_(False)
    with torch.no_grad():
        ctx = model.context(data)
        print(
            dict(
                device=args.device,
                threads=torch.get_num_threads(),
                training=args.training,
                atoms=args.atoms,
                clouds=ctx.num_nodes,
                candidates=ctx.num_edges,
                initial_active=int((ctx.cutoff_values > 0).sum()),
            )
        )
        del ctx
    if comparison:
        return compare_inference(model, data, args)
    profile = calibrate_layers(
        model,
        data,
        repeats=args.repeats,
        algebra=True,
        workspace_bytes=args.workspace_mib * 1024**2,
    )
    for row in profile["records"]:
        confirm = row.get("confirmation", {})
        ref = median(row["plain_ms"] + confirm.get("plain_ms", []))
        alt = median(row["candidate_ms"] + confirm.get("candidate_ms", []))
        print(
            dict(
                rules=sorted(set(row["workload"]["operations"])),
                verified=row["verified"],
                plain_ms=round(ref, 3),
                candidate_ms=round(alt, 3),
                speedup=round(ref / alt, 3),
                break_even_calls=row["break_even_calls"],
                peaks=row.get("peaks"),
            )
        )
    for skip in profile["skipped"]:
        print(
            dict(
                rules=sorted(set(skip["workload"]["operations"])),
                skipped=skip["reason"],
                errors=skip.get("errors"),
            )
        )
    if args.profile:
        args.profile.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    if not profile["records"]:
        raise SystemExit("No validated variants")


if __name__ == "__main__":
    main()
