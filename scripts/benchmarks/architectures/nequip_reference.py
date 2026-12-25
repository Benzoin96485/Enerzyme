"""Match the S and M presets from mir-group/nequip, including loss gradients."""

from copy import deepcopy

import torch
from nequip.model import PresetNequIPGNNModel
from nequip.utils.global_state import set_global_state

from enerzyme.models.pipeline import build_model
from enerzyme.models.presets import default_params


SPECIES = (1, 6, 7, 8, 16)


def models(size, dtype):
    original = torch.get_default_dtype()
    set_global_state()
    try:
        ref = PresetNequIPGNNModel(
            preset=size,
            seed=123,
            model_dtype=str(dtype).split(".")[-1],
            type_names=["H", "C", "N", "O", "S"],
            r_max=5.0,
            avg_num_neighbors=20.0,
            per_type_energy_scales=1.0,
            per_type_energy_shifts=0.0,
            do_derivatives=False,
        )
        torch.set_default_dtype(dtype)
        params, layers = deepcopy(default_params("nequip"))
        for mode in ("shifts", "scales"):
            next(layer for layer in layers if layer["name"] == "AtomicAffine")["params"][mode]["Ea"][
                "learnable"
            ] = False
        next(layer for layer in layers if layer["name"] == "Core")["params"] = dict(
            preset=size, avg_num_neighbors=20.0
        )
        params.update(block_backend="recipe", max_Za=max(SPECIES))
        ours = build_model("nequip", layers, params, verbose=0)
        return ref, ours, transfer(ref, ours)
    finally:
        torch.set_default_dtype(original)


def channels(source, dest):
    """Map whole uvu blocks, retaining channel order inside each path."""
    from math import prod

    paths = {}
    start = 0
    for ins in source.instructions:
        key = (ins.i_in1, ins.i_in2, ins.i_out)
        end = start + prod(ins.path_shape)
        paths[key] = (ins, range(start, end))
        start = end
    order = []
    for ins in dest.instructions:
        other, span = paths.pop((ins.i_in1, ins.i_in2, ins.i_out))
        if ins != other:
            raise ValueError(f"incompatible coupling: {ins}, {other}")
        order.extend(span)
    if paths or len(order) != source.weight_numel or len(order) != dest.weight_numel:
        raise ValueError("tensor product path mismatch")
    return torch.tensor(order)


def transfer(ref, ours):
    # Transformations are performed once, before moving either network to GPU.
    # Use the very same transformation's adjoint to compare training gradients.
    src = {k: p.detach().clone().requires_grad_() for k, p in ref.named_parameters() if p.requires_grad}
    dst = {k: p for k, p in ours.named_parameters() if p.requires_grad}
    transformed = {}

    def bind(key, value):
        if key in transformed or value.shape != dst[key].shape:
            raise ValueError(f"invalid transfer {key}: {value.shape}, {dst[key].shape}")
        transformed[key] = value
        with torch.no_grad():
            dst[key].copy_(value)

    def linear(layer):
        return (src[layer + ".weight"] * ref.get_submodule(layer).alpha.clone()).T

    (base,) = [key.split("type_embed.")[0] for key in src if "type_embed." in key]
    (embed,) = [key for key in dst if key.startswith("pre_sequence.")]
    z = torch.tensor(SPECIES)
    bind(embed, torch.zeros_like(dst[embed]).index_copy(0, z, src[base + "type_embed.embed_module.weight"]))
    for i, block in enumerate(ours.blocks):
        left = base + f"layer{i}_convnet.conv."
        right = f"blocks.{i}.module.interaction."
        for name in ("linear_1.weight", "linear_2.weight", "sc.weight"):
            if left + name in src:
                bind(right + name, src[left + name])
        order = channels(ref.get_submodule(left + "tp_scatter.tp"), block.module.interaction.tp)
        bind(right + "radial_mlp.net.0.weight", linear(left + "edge_mlp.mlp.0"))
        bind(right + "radial_mlp.net.2.weight", linear(left + "edge_mlp.mlp.2")[order])

    (readout,) = dst.keys() - transformed.keys()
    bind(readout, linear(base + "per_atom_energy_readout.mlp_module.mlp.0"))

    def pullback(grads):
        if grads.keys() != transformed.keys() or any(g is None for g in grads.values()):
            raise ValueError("missing gradients in Enerzyme")
        result = torch.autograd.grad(
            tuple(transformed.values()),
            tuple(src.values()),
            tuple(grads[k].detach().cpu() for k in transformed),
            retain_graph=True,
        )
        return dict(zip(src, result))

    return pullback


def optimized(ref):
    from nequip.model import modify

    model = modify(deepcopy(ref), modifiers=[{"modifier": "enable_OpenEquivariance"}])
    count = sum(type(m).__name__ == "OpenEquivarianceTensorProductScatter" for m in model.modules())
    expected = sum(hasattr(m, "tp_scatter") for m in ref.modules())
    if not count or count != expected:
        raise ValueError("Incomplete upstream OpenEquivariance substitution.")
    return model


def prepare(model, batch, training):
    x = batch["Ra"]
    indices = [SPECIES.index(z) for z in batch["Za"].tolist()]
    data = dict(atom_types=batch["Za"].new_tensor(indices), batch=batch["batch_seg"],
                num_atoms=batch["Za"].new_tensor(batch["N"]),
                edge_index=torch.stack((batch["idx_i"], batch["idx_j"])))
    if "cell" in batch:
        cell = batch["cell"]
        shifts = torch.linalg.solve(cell.double().T, batch["offsets"].double().T).T.round().to(x)
        torch.testing.assert_close(shifts @ cell, batch["offsets"], atol=1.e-5, rtol=1.e-6)
        data.update(cell=cell[None], edge_cell_shift=shifts)

    def evaluate(positions):
        energy = model(dict(data, pos=positions))["total_energy"]
        forces = -torch.autograd.grad(energy.sum(), positions, create_graph=training)[0]
        return energy, forces

    return evaluate
