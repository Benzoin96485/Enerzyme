"""Search for pairs of poses. The search alone is only a numerical diagnostic."""

import torch


def forward(model, inputs):
    return model(dict(inputs, Ra=inputs["Ra"].detach().clone().requires_grad_()))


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
    if not torch.isfinite(forces).all() or not torch.isfinite(out["E"]).all():
        raise ValueError("Non-finite model outputs in rotation witness search.")
    return out["E"].detach().reshape(size), forces.flatten(1)


def farthest(points):
    """Direct differences, without cancellation from subtracting squared norms."""
    best, pair = -1., None
    for i, chunk in enumerate(points.split(128)):
        d = torch.cdist(chunk, points, compute_mode="donot_use_mm_for_euclid_dist")
        if not torch.isfinite(d).all():
            raise ValueError("Non-finite distances in rotation witness search.")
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


def rotations(count, seed=419):
    generator = torch.Generator().manual_seed(seed)
    for _ in range(count):
        q, r = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double, generator=generator))
        q *= r.diagonal().sign()
        q[:, -1] *= q.det().sign()
        yield q
