"""Check a centrosymmetric trimer in XequiNet 23b902de and Enerzyme.

The upstream path runs without Enerzyme. Compare the two forces under frame
inversion, an axis permutation and a general rotation. All models are randomly initialized.
"""

import argparse
import json
import math

import torch


def make_model(source, norm_type, seed, smoothing):
    if source == "upstream":
        from xequinet.nn.model import XPaiNN
        from xequinet.utils.config import NetConfig

        if smoothing is not None:
            raise ValueError("The upstream control uses the original lengths.")
        config = NetConfig(cutoff=5., node_dim=128, edge_irreps="128x0e+64x1o+32x2e",
                           embed_basis="gfn2-xtb", aux_basis="aux56", num_basis=20,
                           rbf_kernel="bessel", cutoff_fn="cosine", action_blocks=3,
                           hidden_dim=64, norm_type=norm_type, activation="silu",
                           output_mode="grad", node_average=False)
        torch.manual_seed(seed)
        return XPaiNN(config)
    from enerzyme.models.ff import build_model
    from enerzyme.models.presets import default_params

    params, layers = default_params("xpainn")
    options = next(k["params"] for k in layers if k["name"] == "Core")
    options.update(norm_type=norm_type, norm_smoothing=smoothing)
    torch.manual_seed(seed)
    return build_model("xpainn", layers, dict(params, block_backend=source), verbose=0)


def predict(model, x, source):
    z = x.new_tensor([1, 8, 1], dtype=torch.long)
    batch = torch.zeros_like(z)
    i, j = torch.where(~torch.eye(3, dtype=torch.bool, device=x.device))
    positions = x.detach().clone().requires_grad_(True)
    if source == "upstream":
        from torch_geometric.data import Data

        energy, forces = model(Data(at_no=z, pos=positions, edge_index=torch.stack((i, j)), batch=batch))
    else:
        result = model(dict(Ra=positions, Za=z, batch_seg=batch, idx_i=i, idx_j=j, N=[3]))
        energy, forces = result["E"], result["Fa"]
    return energy.item(), forces.detach()


def measure(model, source, x):
    energy, force = predict(model, x, source)
    inverse, reverse = predict(model, -x, source)
    axes = [1, 2, 0]
    rotated, turned = predict(model, x[:, axes], source)
    vector = torch.tensor([.48, -.09, .76], dtype=torch.float64)
    skew = torch.linalg.cross(vector.expand(3, 3), torch.eye(3, dtype=vector.dtype), dim=-1)
    rotation = torch.matrix_exp(skew).to(x)
    energy_r, force_r = predict(model, x @ rotation, source)
    return dict(energy=energy, force=force.tolist(), force_max=force.abs().max().item(),
                inversion_energy=abs(energy - inverse), inversion_force=(force + reverse).abs().max().item(),
                cyclic_energy=abs(energy - rotated), cyclic_force=(force[:, axes] - turned).abs().max().item(),
                rotation_energy=abs(energy - energy_r), rotation_force=(force @ rotation - force_r).abs().max().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["upstream", "native", "recipe"], default="upstream")
    parser.add_argument("--norm-type", choices=["nonorm", "layer", "batch"], default="nonorm")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--smoothing", type=float)
    parser.add_argument("--offsets", type=float, nargs="+", default=[0., 1e-12, 1e-9, 1e-6, 1e-3, .1])
    args = parser.parse_args()
    if any(not math.isfinite(v) for v in args.offsets):
        parser.error("Offsets must be finite.")
    torch.set_default_dtype(getattr(torch, args.dtype))
    model = make_model(args.source, args.norm_type, args.seed, args.smoothing).eval().to(args.device)
    options = {k: v for k, v in vars(args).items() if k != "offsets"}
    for d in args.offsets:
        x = torch.tensor([[-1., 0., 0.], [0., d, 0.], [1., 0., 0.]], device=args.device)
        row = measure(model, args.source, x)
        print(json.dumps(dict(**options, offset=d, **row), allow_nan=False))


if __name__ == "__main__":
    main()
