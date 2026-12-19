"""Probe independent rotations of bond frames in a trained or untrained layer stack.

Run from the repository root with PYTHONPATH=. python example/compiler/verify_frames.py.
The demonstration uses one EquiformerV2 configuration and a shared set of weights.
"""

from pathlib import Path

import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.equivariant.rotation import init_edge_rot_mat
from enerzyme.models.mp.recipe import analyze_symmetry, load_recipe, require_symmetry


def build_variant(*, resolution=None, precise=False, gated=False, optimize=True):
    path = Path(__file__).resolve().parents[2] / "enerzyme/config/recipe_equiformer_v2.yaml"
    entry = load_recipe(path)["Modelhub"]["internal_FFs"]["FF01"]
    params = entry["build_params"]
    # Both interactions refer to this YAML sequence. Modify it once.
    ops = params["recipe"]["blocks"]["first"]["ops"][1]["sequence"]
    if gated:
        # A different nonlinearity, useful as an exact symmetry control.
        # Multiply each complete representation by a matching scalar gate.
        for name, gate in (("grid", "scalars"), ("node_grid", "scalar")):
            i = next(index for index, op in enumerate(ops) if op[0] == name)
            assert [op[1] for op in ops[i:i+3]] == ["s2_grid", "silu", "s2_project"]
            ops[i:i+3] = [[ops[i+2][0], "mul", gate, ops[i][2]]]
    else:
        for op in ops:
            if op[1] == "s2_grid":
                if resolution:
                    op[-1]["resolution"] = list(resolution)
                if precise:
                    op[-1]["table_dtype"] = "float64"
    return build_model("recipe", entry["layers"], dict(params, optimize=optimize), verbose=0).double().train()


def evaluate(model, batch, *, twist):
    """Use a batch with all supplied edges inside the cutoff and no self edges."""
    pos = batch["Ra"].detach().clone().requires_grad_()
    vec = pos[batch["idx_j"]] + batch["offsets"] - pos[batch["idx_i"]]
    spec = model.recipe_spec
    sign = spec["sphere"]["edge_sign"] * (-1 if spec["edge_convention"] == "swap" else 1)
    frame = init_edge_rot_mat(sign * vec)
    # The second row of each frame is the bond axis. Vary the transverse
    # axes independently, with a coordinate-dependent term to probe forces.
    theta = torch.linspace(-.6, 1.2, len(vec), dtype=pos.dtype, device=pos.device, requires_grad=True)
    angle = twist * (theta + .31 * vec[:, 0])
    c, s, z = angle.cos(), angle.sin(), torch.zeros_like(angle)
    rotation = torch.stack([c, z, s, z, z+1, z, -s, z, c], -1).reshape(-1, 3, 3)
    result = model(dict(batch, Ra=pos, edge_rot_mat=rotation @ frame))
    loss = result["E"].sum() + result["Fa"].square().mean()
    params = [p for p in model.parameters() if p.requires_grad]
    tangent, *grads = torch.autograd.grad(loss, [theta, *params], allow_unused=True)
    assert tangent is not None  # Check that the supplied frames reached the computation.
    return {k: result[k].detach() for k in ("E", "Fa", "atom_sphere_feature")}, tangent, grads


def errors(model, batch):
    before, _, ref = evaluate(model, batch, twist=False)
    after, tangent, grads = evaluate(model, batch, twist=True)
    diffs = {key: (after[key] - x).abs().max().item() for key, x in before.items()}
    pairs = list(zip(grads, ref, strict=True))
    assert all((g is None) == (r is None) for g, r in pairs)
    diffs["loss_gradient"] = max((g-r).abs().max().item() for g, r in pairs if g is not None and g.numel())
    diffs["angle_derivative"] = tangent.abs().max().item()
    return diffs


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(105)
    coordinates = torch.tensor([[.14, .67, .25], [1.41, .25, .17], [.25, 1.52, .5], [.15, .2, 1.44]],
                               dtype=torch.double)
    i, j = torch.where(~torch.eye(4, dtype=torch.bool))
    data = dict(Ra=coordinates, Za=torch.tensor([8, 1, 6, 7]), idx_i=i, idx_j=j,
                offsets=torch.zeros_like(coordinates[i]), batch_seg=torch.zeros(4, dtype=torch.long), N=[4])
    weights = build_variant().state_dict()
    for label, settings in (("default", {}), ("denser", dict(resolution=(16, 17), precise=True)),
                            ("gated", dict(gated=True))):
        model = build_variant(**settings)
        model.load_state_dict(weights, strict=True)
        report = analyze_symmetry(model)
        if label == "gated":
            require_symmetry(report, "SE(3)", "permutation", "gauge")
        print(label, report["outputs"]["Fa"]["gauge"], errors(model, data))
