"""Check charged-cell stress against independent deformation derivatives.

Run with PYTHONPATH=. python example/compiler/verify_periodic.py from the repository root.
"""

from pathlib import Path

import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.calibration import _step_fields, _stress, _validate_stress_batch
from enerzyme.models.mp.recipe import (
    analyze_rewrites, analyze_symmetry, load_recipe, require_rewrites, require_symmetry,
)


def model_with_ewald(fused):
    path = Path(__file__).resolve().parents[2] / "enerzyme/config/recipe_schnet.yaml"
    entry = load_recipe(path)["Modelhub"]["internal_FFs"]["FF01"]
    params = dict(entry["build_params"], dim_embedding=16, num_rbf=16, cutoff_sr=3.15)
    layers = [layer for layer in entry["layers"] if layer["name"] != "GrimmeD3Energy"]
    index = next(i for i, layer in enumerate(layers) if layer["name"] == "ElectrostaticEnergy")
    layers[index] = dict(name="EwaldElectrostaticEnergy",
                         params=dict(cutoff_real=4.4, k_cutoff=6.15, use_fused_ewald=fused))
    return build_model("recipe", layers, params, verbose=0).double()


def periodic_batch():
    cell = torch.tensor([[3.31, 0., 0.], [1.05, 3.72, 0.], [.29, -.53, 3.45]], dtype=torch.double)
    pos = cell.new_tensor([[.11, .17, .09], [.36, .3, .08], [.71, .41, .64], [.5, .6, .32]]) @ cell
    axis, atoms = torch.arange(-2, 3), torch.arange(len(pos))
    offsets = torch.cartesian_prod(axis, axis, axis).to(pos) @ cell
    i, j, image = torch.cartesian_prod(atoms, atoms, torch.arange(len(offsets))).unbind(1)
    d = (pos[j] - pos[i] + offsets[image]).norm(dim=1)
    keep = (d > 0) & (d < 4.5)
    return dict(Ra=pos, Za=torch.tensor([8, 1, 6, 7]), Q=pos.new_ones(1), N=[len(pos)], batch_seg=atoms * 0,
                idx_i=i[keep], idx_j=j[keep], offsets=offsets[image[keep]], cell=cell, pbc=torch.ones(3, dtype=torch.bool))


def evaluate(model, data):
    _validate_stress_batch(data)
    fields = _step_fields(data, True)
    out = model(fields)
    stress = _stress(fields, out, model.training)
    return out["E"], out["Fa"], stress


def deform(data, matrix):
    return {**data, **{k: data[k] @ matrix for k in ("Ra", "cell", "offsets")}}


def finite_difference(model, data, h=2e-6):
    eye = torch.eye(3, dtype=data["Ra"].dtype)
    volume = torch.linalg.det(data["cell"]).abs()

    def energy(matrix):
        fields = _step_fields(deform(data, matrix), False)
        return model(fields)["E"].detach().sum()

    result = torch.empty_like(eye)
    for a in range(3):
        for b in range(3):
            delta = torch.zeros_like(eye)
            delta[a, b] = h
            result[a, b] = (energy(eye + delta) - energy(eye - delta)) / (2 * h * volume)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(105)
    data = periodic_batch()
    reference = model_with_ewald(False)
    for fused in (False, True):
        model = model_with_ewald(fused)
        model.load_state_dict(reference.state_dict(), strict=True)
        report = analyze_symmetry(model, stress=True)
        require_symmetry(report, "E(3)", "permutation", output="stress")
        require_rewrites(analyze_rewrites(model))
        stress = evaluate(model, data)[2].detach()
        direct = finite_difference(model, data)
        print("conjugate pairs" if fused else "full shell", "max error", (stress - direct).abs().max().item())
        torch.testing.assert_close(stress, direct, atol=1e-9, rtol=1e-7)
