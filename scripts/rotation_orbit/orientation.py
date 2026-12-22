"""Search for numerical witnesses on a single rotational orbit. No upper bound."""

import argparse
import json
import math
from pathlib import Path

from flint import arb, ctx
import numpy as np
import torch

from .__main__ import build_recipe_model, example, upward
from .compiled import evaluate as reference
from .directions import EFA, add_site_option, excite, variant
from .ethanol import TRAIN, VALIDATION, batch, digest, forward, load
from .jets import balls
from .resolution import V2
from .validation import rotations


def evaluate(model, data, poses):
    """Disjoint copies of one graph. Pull all forces back to its input frame."""
    n, = data["N"]
    size = len(poses)
    ids = torch.arange(size)
    graph = dict(
        Ra=(data["Ra"] @ poses).reshape(-1, 3),
        offsets=(data["offsets"] @ poses).reshape(-1, 3),
        Za=data["Za"].repeat(size), batch_seg=ids.repeat_interleave(n), N=[n]*size,
    )
    for key in ("idx_i", "idx_j"):
        graph[key] = (data[key] + n*ids[:, None]).flatten()
    out = forward(model, graph)
    forces = out["Fa"].detach().reshape(size, n, 3) @ poses.transpose(1, 2)
    return out["E"].detach().reshape(size), forces.flatten(1)


def farthest(points):
    """Direct differences, without cancellation from subtracting squared norms."""
    best, pair = -1., None
    for i, chunk in enumerate(points.split(128)):
        d = torch.cdist(chunk, points, compute_mode="donot_use_mm_for_euclid_dist")
        row, col = divmod(int(d.argmax()), len(points))
        if d[row, col] > best:
            best, pair = float(d[row, col]), (128*i+row, col)
    return list(pair)


def neighborhood(angle):
    a = torch.eye(3, dtype=torch.double)*angle
    x, y, z = a.unbind()
    skew = torch.stack([torch.stack(row) for row in ((0*x, -z, y), (z, 0*y, -x), (-y, x, 0*z))], 1)
    step = torch.linalg.matrix_exp(skew)
    return torch.cat([torch.eye(3, dtype=torch.double)[None], step, step.mT])


def rotation(pose):
    """Specify an exact element of SO(3) by two dyadic seed vectors."""
    def unit(x):
        length = (x @ x).sqrt()
        if not length > 0:
            raise ValueError("Degenerate rotation seeds.")
        return x / length

    a, b, _ = balls(pose)
    u = unit(a)
    w = unit(np.cross(u, b))
    return np.stack([u, np.cross(w, u), w])


def enclose(model, data, poses):
    """Two singleton evaluations give a lower bound on the orbit diameter."""
    a, b = (rotation(p) for p in poses)
    x, y = (reference(model, data, orientation=q) for q in (a, b))

    def interval(diff, error):
        d = sum(v*v for v in diff.flat)
        lo = max(arb(0), (max(arb(0), d.lower()).sqrt()-error).lower())
        lower = float(lo)
        if arb(lower) > lo:
            lower = math.nextafter(lower, 0.)
        return [lower, upward(d.abs_upper().sqrt()+error)]

    df = x.j.reshape(-1, 3) @ a.T - y.j.reshape(-1, 3) @ b.T
    return dict(energy=interval(x.v-y.v, x.r+y.r), force=interval(df, x.g+y.g))


def search(model, data, count=2048, steps=14, size=16):
    if count < 64 or size < 1 or steps < 0:
        raise ValueError("Expected >=64 rotations, nonnegative steps and positive batch size.")

    def run(qs):
        e, f = zip(*(evaluate(model, data, part) for part in qs.split(size)), strict=True)
        return torch.cat(e), torch.cat(f)

    q = torch.stack([torch.eye(3, dtype=torch.double), *rotations(count)])
    e, f = run(q)
    result = dict(energy=float(e[0]), force_norm=float(f[0].norm()), count=count, steps=steps,
                  batch_size=size, seed=419, evaluations=len(q))
    for key, points in (("energy", e[:, None]), ("force", f)):
        delta = (points-points[0]).norm(dim=1)
        pair = [int(e.argmin()), int(e.argmax())] if key == "energy" else farthest(points)
        poses = q[pair]
        start = float((points[pair[0]]-points[pair[1]]).norm())
        for step in range(steps):
            qs = (poses[:, None] @ neighborhood(.24 * .6**step)).flatten(0, 1)
            en, fo = run(qs)
            result["evaluations"] += len(qs)
            pair = farthest(en[:, None] if key == "energy" else fo)
            poses = qs[pair]
        # Confirm both endpoints separately. Batching is only a search accelerator.
        torch.testing.assert_close(poses.det(), torch.ones(2, dtype=q.dtype), rtol=0, atol=1e-12)
        torch.testing.assert_close(poses @ poses.mT, q[:1].expand_as(poses), rtol=0, atol=1e-12)
        obs = [evaluate(model, data, p[None]) for p in poses]
        result["evaluations"] += len(obs)
        single = [en if key == "energy" else fo for en, fo in obs]
        result[key+"_search"] = dict(identity64=float(delta[:65].max()), identity=float(delta.max()),
                                     diameter=start, refined=float((single[0]-single[1]).norm()),
                                     poses=poses.tolist())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("v2", "efa", "v3"))
    p.add_argument("--case", choices=("molecule", "image"), default="molecule")
    p.add_argument("--directions", type=int, default=26)
    p.add_argument("--residual", type=float, default=.01)
    add_site_option(p)
    p.add_argument("--ethanol", type=Path, nargs=2, metavar=("DATA", "CHECKPOINT"))
    p.add_argument("--validation", type=int, help="Ethanol validation offset for V3 (default 0)")
    p.add_argument("--rotations", type=int, default=2048)
    p.add_argument("--steps", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--replay", type=Path, help="Reuse a saved search for the same model and graph.")
    p.add_argument("--enclose", choices=("energy", "force", "both"))
    p.add_argument("--bits", type=int, default=192)
    args = p.parse_args()
    if args.residual_site is not None and args.model != "efa":
        p.error("--residual-site requires EFA.")
    if args.validation is not None and (args.model != "v3" or not 0 <= args.validation < VALIDATION):
        p.error(f"--validation requires V3 and an offset in [0, {VALIDATION}).")
    torch.set_num_threads(1)
    meta = dict(model=args.model, case=args.case, torch=str(torch.__version__))
    if args.model == "v3":
        if not args.ethanol or args.case != "molecule":
            p.error("V3 requires --ethanol DATA CHECKPOINT and the molecular case.")
        dataset, model = load(*args.ethanol)
        offset = args.validation or 0
        data, _ = batch(dataset, [TRAIN + offset])
        meta.update(case=f"validation-{offset}", data=digest(args.ethanol[0]), checkpoint=digest(args.ethanol[1]),
                    scale=float(dataset["scale"]))
    else:
        data = example(args.case)
        path = EFA if args.model == "efa" else V2
        meta.update(recipe=digest(path))
        model = build_recipe_model(path)
        if args.model == "efa":
            excite(model, args.residual, site=args.residual_site)
            model = variant(model, args.directions)
            meta.update(residual=args.residual, residual_site=args.residual_site, directions=args.directions)
    model.eval()
    if args.replay:
        saved = json.loads(args.replay.read_text())
        if any(saved.get(k) != v for k, v in meta.items()):
            p.error("Replay model or input metadata mismatch.")
        for key in ("energy_search", "force_search"):
            poses = saved[key]["poses"]
            if np.shape(poses) != (2, 3, 3) or not np.isfinite(poses).all():
                p.error("Expected a finite pair of poses.")
            meta[key] = dict(poses=poses)
        meta.update(replay=digest(args.replay))
    else:
        meta.update(search(model, data, args.rotations, args.steps, args.batch_size))
    if args.enclose:
        if args.bits < 160:
            p.error("Use at least 160 bits.")
        meta.update(bits=args.bits)
        with ctx.workprec(args.bits):
            for key in ("energy", "force"):
                if args.enclose in (key, "both"):
                    row = meta[key+"_search"]
                    row["interval"] = enclose(model, data, row["poses"])
    print(json.dumps(meta, allow_nan=False))


if __name__ == "__main__":
    main()
