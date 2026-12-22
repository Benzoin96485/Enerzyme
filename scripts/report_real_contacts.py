"""Summarize the short MD contact experiments without mixing molecular and crystal units."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_trajectory(p, d):
    with np.load(p.with_suffix(".npz"), allow_pickle=False) as data:
        delta = data["U"] + data["K"]
        np.testing.assert_allclose(abs(delta - delta[0]).max() / len(data["z"]), d["max_abs_drift"])
        # Each switch adds or removes two directed rows. Check all frames
        # even when two opposite switches leave the net size unchanged.
        changes = np.zeros(len(delta), int)
        for e in d["events"]:
            changes[e["step"]] += -2 if e["leaving"] else 2
        np.testing.assert_array_equal(data["edges"][0] + changes.cumsum(), data["edges"])


def molecules(root):
    for p in sorted(root.glob("aspirin-*-*fs.json")):
        d = read(p)
        probes = [e["probes"][-1] for e in d["events"]]
        good = [e for e in probes if e["isolated"]]
        b = d["balance"] or {}
        verify_trajectory(p, d)
        yield dict(
            model=p.name.split("-")[1],
            frame=d.get("start", 0),
            velocity_seed=d.get("seed", 2026),
            dt_fs=d["dt"],
            duration_fs=d["dt"] * d["steps"],
            mean_temperature_K=d["T_mean"],
            events=len(probes),
            isolated=len(good),
            max_abs_drift_kcal_mol_atom=d["max_abs_drift"],
            max_jump_kcal_mol=max((abs(e["jump"]) for e in good), default=None),
            max_dF_kcal_mol_A=max((e["max_dF"] for e in good), default=None),
            net_jump_kcal_mol=b.get("net_jump"),
            end_delta_kcal_mol=b.get("end_delta"),
            rms_delta_kcal_mol=b.get("rms_delta"),
            rms_residual_kcal_mol=b.get("rms_residual"),
        )


def solids(root):
    for p in sorted(root.glob("*-*-*fs.json")):
        if p.name.startswith("aspirin"):
            continue
        name, formula, _ = p.name.split("-")
        d = read(p)
        events = d["events"]
        near = [r["near"] for r in events if "near" in r]
        checks = []
        if events and d["dt"] == 1.0:
            checks = read(root / f"{name}-{formula}-contacts.json")
        elif p.with_name(p.stem + "-peak.json").exists():
            checks = [read(p.with_name(p.stem + "-peak.json"))]
        weights = [r["attention"]["measured_delta_weight"] for r in checks if "attention" in r]
        verify_trajectory(p, d)
        yield dict(
            model=name,
            structure=formula,
            dt_fs=d["dt"],
            duration_fs=d["dt"] * d["steps"],
            mean_temperature_K=d["mean_T"],
            events=len(events),
            max_abs_drift_meV_atom=d["max_abs_drift"] * 1000,
            near_events=len(near),
            heads=sum(e["heads"] for e in near),
            winners=sum(e["winners"] for e in near),
            max_near_gap=max((r["gap"] for r in near), default=None),
            max_near_epsilon_effect=max((r["max_delta_weight"] for r in near), default=None),
            fixed_probes=len(checks),
            max_abs_delta_E_eV=max((r["delta_E"] for r in checks), default=None),
            max_abs_dF_eV_A=max((r["max_dF"] for r in checks), default=None),
            max_abs_delta_weight=max(weights, default=None),
        )


def plot(root, rows):
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.55, 1]}, layout="constrained"
    )
    navy, red, green = "#153851", "#b84521", "#007870"
    for a in (ax, bx):
        a.spines[["right", "top"]].set_visible(False)
        a.grid(axis="y", alpha=0.18)
        a.set_axisbelow(True)
    names = sorted({row["model"] for row in rows})
    stem = root / f"aspirin-{names[0]}-0.5fs"
    meta = read(Path(str(stem) + ".json"))
    with np.load(str(stem) + ".npz", allow_pickle=False) as data:
        energy = data["U"] + data["K"]
    steps = np.arange(len(energy))
    jumps = np.zeros_like(energy)
    for row in meta["events"]:
        jumps[row["step"]] += row["probes"][-1]["jump"]
    ax.plot(steps * meta["dt"], energy - energy[0], color=navy, lw=2.6, label="Total energy change")
    ax.step(
        steps * meta["dt"],
        jumps.cumsum(),
        where="post",
        color=red,
        lw=1.4,
        ls="--",
        label="Cumulative contact jumps",
    )
    ax.set(xlabel="Time (fs)", ylabel="Energy change (kcal/mol)", xlim=(0, steps[-1] * meta["dt"]))
    ax.set_title(f"A   {names[0]}, frame 0, 0.5 fs", loc="left", weight="bold")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    frames = sorted({row["frame"] for row in rows})
    for index, name in enumerate(names):
        color = (green, red, navy)[index % 3]
        for i, frame in enumerate(frames):
            sub = sorted(
                (r for r in rows if r["model"] == name and r["frame"] == frame), key=lambda r: -r["dt_fs"]
            )
            bx.plot(
                [1 - r["dt_fs"] for r in sub],
                [r["max_abs_drift_kcal_mol_atom"] for r in sub],
                "-o",
                color=color,
                alpha=0.85,
                lw=1.5,
                ms=5,
                label=name if i == 0 else None,
            )
    bx.set_yscale("log")
    bx.set_xticks([0.5, 0.75], ["0.5", "0.25"])
    bx.set(xlabel="Time step (fs)", ylabel="Max |ΔE| (kcal/mol per atom)", xlim=(0.44, 0.81))
    bx.set_title(
        f"B   {len(frames)} starts, {rows[0]['duration_fs']:g} fs each", loc="left", weight="bold"
    )
    bx.legend(frameon=False, fontsize=9, loc="center")
    fig.suptitle("MD17 aspirin   /   EquFlashV2 recipe   /   NVE", fontsize=15, weight="bold", color=navy)
    fig.savefig(root / "contact-balance.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--plot", action="store_true")
    args = cli.parse_args()
    rows = list(molecules(args.path))
    if rows:
        write(args.path / "aspirin.csv", rows)
    crystals = list(solids(args.path))
    if crystals:
        write(args.path / "crystals.csv", crystals)
    if args.plot and rows:
        plot(args.path, rows)
