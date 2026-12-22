"""CPU contact probes for line graphs, directed pair readouts and normalized attention.

These are deterministic structural controls with synthetic coordinates and
seeded weights. Distances are in angstroms, predictions in model units.
"""

import argparse
import json
from pathlib import Path

import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.ops.attention import attention_weights
from enerzyme.models.mp.recipe import explain_continuity
from enerzyme.models.mp.recipe.ir import load_model_document

CONFIG = Path(__file__).resolve().parents[1] / "enerzyme" / "config"


def pipeline(name):
    _, entry = load_model_document(CONFIG / f"recipe_{name}.yaml")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        return build_model("recipe", entry["layers"], entry["build_params"], verbose=0).double().eval()


def line_model(taper):
    """One short-range sum receiving messages from a smaller three-body graph."""
    triplets = dict(kind="receiver", cutoff=4.0)
    ops = [["src", "sender", "x"], ["path", "incoming", "src"]]
    if taper:
        triplets["window_exponent"] = 5
        ops.append(["tapered", "mul", "path", "triplet_window"])
    ops += [
        ["neighbors", "sum_triplets", "tapered" if taper else "path"],
        ["message", "mul", "neighbors", "window"],
        ["total", "sum_receiver", "message"],
        ["next_x", "add", "x", "total"],
    ]
    recipe = dict(
        schema=2,
        vectors=False,
        edge_convention="receiver_i",
        triplets=triplets,
        blocks=dict(step=dict(ops=ops, returns=["next_x"])),
        schedule=["step"],
    )
    params = dict(dim_embedding=8, num_rbf=4, max_Za=94, cutoff_sr=5.0, recipe=recipe)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        return build_model("recipe", build_params=params, verbose=0).double().eval()


def contact(model, r):
    # The third distance exceeds the cutoff on all probes. Only 0--2 crosses the
    # radius under test. Both directed edges are added/removed together.
    x = torch.tensor(
        [[0.0, 0.0, 0.0], [1.7, 0.0, 0.0], [-0.8 * r, 0.6 * r, 0.0]], dtype=torch.double, requires_grad=True
    )
    radius = max(model.recipe_spec["cutoff"], model.recipe_spec.get("multipoles", {}).get("cutoff", 0.0))
    i, j = torch.where((torch.cdist(x, x) < radius) & ~torch.eye(3, dtype=torch.bool))
    out = model(
        dict(
            Ra=x,
            Za=torch.tensor([6, 8, 1]),
            N=[3],
            batch_seg=torch.zeros(3, dtype=torch.long),
            idx_i=i,
            idx_j=j,
        )
    )
    return out["E"].item(), out["Fa"].detach(), i.numel()


def contact_scan(model, radius):
    audit = explain_continuity(model)
    # A model may have a guarded inner boundary and an unguarded outer one.
    statuses = {row["status"] for row in audit["checks"] if row["cutoff"] == radius}
    status = "risk" if "risk" in statuses else "guarded" if statuses == {"guarded"} else "unknown"
    curves = []
    for delta in (1e-2, 1e-3, 1e-4, 1e-5):
        e0, f0, n0 = contact(model, radius - delta)
        e1, f1, n1 = contact(model, radius + delta)
        # Remove the smooth first-order work along the displaced atom's path.
        direction = f0.new_tensor([-0.8, 0.6, 0.0])
        residual = e1 - e0 + delta * (f0[2] + f1[2]).dot(direction).item()
        curves.append(
            dict(
                delta=delta,
                delta_E=abs(e0 - e1),
                work_residual=abs(residual),
                max_dF=(f1 - f0).abs().max().item(),
                edges=[n0, n1],
            )
        )
    return dict(radius=radius, boundary_status=status, audit=audit, curves=curves)


def equflash_model(*, post_gate=False, optimize=True):
    """Reproduce the original biased MD17 experiment, including its opt-in control."""
    _, entry = load_model_document(CONFIG / "legacy/equflashv2_biased.yaml")
    entry["build_params"]["optimize"] = optimize
    if not post_gate:
        return build_model("recipe", entry["layers"], entry["build_params"], verbose=0)
    # Propose the edit on a private construction. Both training arms must
    # start from exactly the same RNG state.
    with torch.random.fork_rng(devices=[]):
        original = equflash_model(optimize=optimize)
        candidate = explain_continuity(original, suggest=True)["design"]["candidate"]
    if candidate is None:
        raise ValueError("expected a checked post-projection window candidate")
    entry["build_params"]["recipe"] = candidate["recipe"]
    return build_model("recipe", entry["layers"], entry["build_params"], verbose=0)


def equflash_controls():
    """Separate a gate on the basis from a gate on the projected edge weights."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        model = equflash_model().double().eval()
    radius = model.recipe_spec["cutoff"]
    result = {
        "equflashv2": contact_scan(model, radius),
        "equflashv2_aligned": contact_scan(pipeline("equflashv2"), radius),
    }
    with torch.random.fork_rng(devices=[]):
        tapered = equflash_model(post_gate=True).double().eval()
    tapered.load_state_dict(model.state_dict(), strict=True)
    result["equflashv2_post_gate"] = contact_scan(tapered, radius)
    # Keep the biases trainable. The structural warning should persist
    # even when this particular choice of parameters removes the jump.
    with torch.no_grad():
        for block in model.blocks:
            for layer in (block.fn.op_r1, block.fn.op_r2, block.fn.op_weights):
                layer.bias.zero_()
    result["equflashv2_zero_bias"] = contact_scan(model, radius)
    return result


def joint_exit(mode, delta, *, post_gate=False, null=False):
    """Two neighbors exit together with independent radial derivatives."""
    distance = torch.tensor([delta, 2 * delta], dtype=torch.double, requires_grad=True)
    window = distance.square().unsqueeze(-1)
    logits = distance.new_tensor([[0.0], [1.0]])
    options = dict(normalization=mode, cutoff=window)
    if mode == "dpa4":
        options.update(null_mass=distance.new_zeros((1, 1)), eps=1e-6)
    else:
        options.update(eps=0.0 if null else 1e-12, null_mass=1.0 if null else None)
    a = attention_weights(logits, torch.zeros(2, dtype=torch.long), 1, **options)
    if post_gate:
        a = a * window
    energy = (a * distance.new_tensor([[1.0], [3.0]])).sum()
    # Both edges are absent on the other side, hence E = F = 0 there.
    force = torch.autograd.grad(energy, distance)[0]
    return dict(delta=delta, energy=energy.item(), max_force=force.abs().max().item())


def survivor(delta, gap, eps):
    """Only the surviving neighbor has a nonzero value. Isolate the denominator."""

    def weight(scores, gates):
        return attention_weights(
            torch.tensor(scores, dtype=torch.double)[:, None],
            torch.zeros(len(scores), dtype=torch.long),
            1,
            normalization="graph_softmax",
            cutoff=torch.tensor(gates, dtype=torch.double)[:, None],
            eps=eps,
        )[0, 0].item()

    return abs(weight([0.0, gap], [1.0, delta**3]) - weight([0.0], [1.0]))


def run():
    result = {}
    for taper in (False, True):
        result["line_tapered" if taper else "line_bare"] = contact_scan(line_model(taper), 4.0)
    model = pipeline("m3gnet")
    for radius in (4.0, 5.0):
        result[f"m3gnet_{int(radius)}"] = contact_scan(model, radius)
    model = pipeline("allegro")
    result["allegro"] = contact_scan(model, 5.0)
    # A counterfactual on a freshly initialized, private model. No checkpoint is modified.
    model.post_sequence[0].head.net[-1].bias = torch.nn.Parameter(torch.tensor([0.25], dtype=torch.double))
    result["allegro_bias"] = contact_scan(model, 5.0)
    for name in ("grace", "so3krates"):
        model = pipeline(name)
        result[name] = contact_scan(model, model.recipe_spec["cutoff"])
    result.update(equflash_controls())
    for name, mode, opts in (
        ("unprotected", "softmax", {}),
        ("post_gate", "softmax", dict(post_gate=True)),
        ("null", "softmax", dict(null=True)),
        ("squared_null", "dpa4", {}),
    ):
        result[name] = [joint_exit(mode, d, **opts) for d in (1e-2, 1e-3, 1e-4, 1e-5)]
    result["graph_softmax"] = [
        dict(gap=g, eps=e, delta=d, survivor_change=survivor(d, g, e))
        for g in (1.0, 40.0)
        for e in (1e-16, 0.0)
        for d in (1e-6, 1e-8, 1e-10)
    ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
