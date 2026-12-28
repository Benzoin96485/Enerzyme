"""Match NequIP and Allegro, including the adjoint of each weight transfer."""

from contextlib import ExitStack
from copy import deepcopy

import torch

from enerzyme.models.pipeline import build_model
from enerzyme.models.presets import default_params


SPECIES = (1, 6, 7, 8, 16)


def models(size, dtype, *, seed=123, allegro_lmax=1):
    from nequip.utils.global_state import set_global_state

    original = torch.get_default_dtype()
    set_global_state()
    try:
        options = dict(
            seed=seed,
            model_dtype=str(dtype).split(".")[-1],
            type_names=["H", "C", "N", "O", "S"],
            r_max=5.0,
            avg_num_neighbors=20.0,
            per_type_energy_scales=1.0,
            per_type_energy_shifts=0.0,
        )
        if size == "allegro":
            from allegro.model import AllegroEnergyModel

            ref = AllegroEnergyModel(
                **options, l_max=allegro_lmax, parity=True, num_tensor_features=32,
                readout_mlp_hidden_layers_width=64,
                radial_chemical_embed=dict(_target_="allegro.nn.TwoBodyBesselScalarEmbed"),
            )
        else:
            from nequip.model import PresetNequIPGNNModel

            ref = PresetNequIPGNNModel(**options, preset=size, do_derivatives=False)
        torch.set_default_dtype(dtype)
        name = "allegro" if size == "allegro" else "nequip"
        params, layers = deepcopy(default_params(name))
        for mode in ("shifts", "scales"):
            next(layer for layer in layers if layer["name"] == "AtomicAffine")["params"][mode]["Ea"][
                "learnable"
            ] = False
        if name == "nequip":
            next(layer for layer in layers if layer["name"] == "Core")["params"] = dict(
                preset=size, avg_num_neighbors=20.0
            )
        else:
            params["avg_num_neighbors"] = 20.
            core = next(layer for layer in layers if layer["name"] == "Core")
            core.setdefault("params", {})["l_max"] = allegro_lmax
        params.update(block_backend="recipe", max_Za=max(SPECIES))
        ours = build_model(name, layers, params, verbose=0)
        return ref, ours, transfer(ref, ours, name)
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


def _species(model):
    from ase.data import atomic_numbers

    names = getattr(model, "type_names", None)
    if not names:
        return SPECIES
    z = tuple(atomic_numbers[s] for s in names)
    if len(set(z)) != len(z) or min(z) < 1:
        raise ValueError("Expected unique atomic species.")
    return z


def _allegro(ours, src, species, bind, linear, ref=None):
    # The two-body embedding and every MLP belong to the same transfer,
    # including when the source tables use a nonmonotone order.
    z = torch.tensor(species)
    for role in ("center", "neighbor"):
        key = f"pre_sequence.3.{role}.weight"
        table = src[f"model.radial_chemical_embed.type_embed.{role}_embed.weight"]
        bind(key, torch.zeros_like(ours.get_parameter(key)).index_copy(0, z, table))
    if ours.pre_sequence[2].bessel_weights.requires_grad:
        key = "model.radial_chemical_embed.bessel_encode.bessel_weights"
        bind("pre_sequence.2.bessel_weights", src[key].flatten())
    # The publisher uses n sinc(n r / r_max) without the basis prefactor.
    radial = linear("model.radial_chemical_embed.type_embed.basis_linear.mlp.0")
    bind("pre_sequence.3.basis.net.0.weight", radial / float(ours.pre_sequence[2].prefactor))
    bind("embed.tensor_weight.net.0.weight", linear("model.tensor_embed.env_embed_linear.mlp.0"))
    bind("embed.pair_projection.net.0.weight", linear("model.allegro.first_layer_env_embed_projection.mlp.0"))
    maps = {"embed.scalar_mlp": "scalar_embed_mlp.mlp_module",
            "post_sequence.0.head": "edge_readout.mlp_module"}
    for i, block in enumerate(ours.blocks):
        maps[f"blocks.{i}.latent"] = f"allegro.latents.{i}"
        b = block.product
        terms = b.base_in1, b.base_in2, b.base_out
        if ref is not None:
            a = ref.model.allegro.tps[i]
        if ref is not None and (terms != (a.irreps_in1, a.irreps_in2, a.irreps_out) or a.instructions is not None):
            raise ValueError("Expected default channel paths and matching irreps.")
        paths = [
            (j, k, output)
            for output, (_, out) in enumerate(terms[2])
            for j, (_, left) in enumerate(terms[0])
            for k, (_, right) in enumerate(terms[1])
            if out in left * right
        ]
        weights = src[f"model.allegro.tps.{i}.weights"]
        if [(p.i_in1, p.i_in2, p.i_out) for p in b.tp.instructions] != paths or weights.shape[1] != len(paths):
            raise ValueError("Allegro channel path mismatch.")
        bind(f"blocks.{i}.product.tp.weight", weights.T.reshape(-1))
    for key, source in maps.items():
        for pos, layer in enumerate(ours.get_submodule(key).net):
            if type(layer) is torch.nn.Linear:
                bind(f"{key}.net.{pos}.weight", linear(f"model.{source}.mlp.{pos}"))


def transfer(ref, ours, name="nequip"):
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
        return (src[layer + ".weight"] * float(ref.get_submodule(layer).alpha)).T

    if name == "allegro":
        _allegro(ours, src, _species(ref), bind, linear, ref)
    else:
        z = torch.tensor(SPECIES)
        (base,) = [key.split("type_embed.")[0] for key in src if "type_embed." in key]
        (embed,) = [key for key in dst if key.startswith("pre_sequence.")]
        bind(embed, torch.zeros_like(dst[embed]).index_copy(0, z, src[base + "type_embed.embed_module.weight"]))
        for i, block in enumerate(ours.blocks):
            left = base + f"layer{i}_convnet.conv."
            right = f"blocks.{i}.module.interaction."
            for key in ("linear_1.weight", "linear_2.weight", "sc.weight"):
                if left + key in src:
                    bind(right + key, src[left + key])
            order = channels(ref.get_submodule(left + "tp_scatter.tp"), block.module.interaction.tp)
            bind(right + "radial_mlp.net.0.weight", linear(left + "edge_mlp.mlp.0"))
            bind(right + "radial_mlp.net.2.weight", linear(left + "edge_mlp.mlp.2")[order])

        (readout,) = dst.keys() - transformed.keys()
        bind(readout, linear(base + "per_atom_energy_readout.mlp_module.mlp.0"))
    if dst.keys() != transformed.keys():
        raise ValueError(f"Unmapped Enerzyme weights {dst.keys() ^ transformed.keys()}")

    def pullback(grads):
        if grads.keys() != transformed.keys() or any(g is None for g in grads.values()):
            raise ValueError("missing gradients in Enerzyme")
        result = torch.autograd.grad(
            tuple(transformed.values()),
            tuple(src.values()),
            tuple(grads[k].detach().to(v) for k, v in transformed.items()),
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


def cueq(ref):
    from cuequivariance_torch.primitives.segmented_polynomial_uniform_1d import SegmentedPolynomialFromUniform1dJit
    from nequip.model import modify

    model = modify(deepcopy(ref), modifiers=[{"modifier": "enable_CuEquivarianceContracter"}])
    modules = model.model.allegro.tps
    if not modules or len(modules) != len(ref.model.allegro.tps) or any(
        type(m).__name__ != "CuEquivarianceContracter" or m.num_paths < 1 for m in modules
    ):
        raise ValueError("Incomplete Allegro cuEquivariance substitution.")
    # cuEq 0.6 can retain the public wrapper while silently selecting a naive
    # inner module. Its method string also predates default resolution.
    for m in modules:
        backend = getattr(getattr(m, "cuet_sp", None), "m", None)
        if type(backend) is not SegmentedPolynomialFromUniform1dJit:
            raise ValueError(f"Unverified Allegro cuEquivariance backend: {type(backend).__name__}")
    return model


def cueq_dispatch(model, warmup):
    """Check the CUDA implementation reached by each product outside timing."""
    import allegro
    import cuequivariance
    import cuequivariance_ops_torch
    import cuequivariance_torch
    import nequip

    kernels = [m.cuet_sp.m for m in model.model.allegro.tps]
    seen = []

    def observe(module, inputs, outputs):
        if len(outputs) != 1 or not outputs[0].is_cuda:
            raise ValueError("Expected a single CUDA tensor from the Allegro polynomial.")
        seen.append(module)

    with ExitStack() as hooks:
        for kernel in kernels:
            hooks.enter_context(kernel.register_forward_hook(observe))
        warmup()
    if seen != kernels:
        raise ValueError("Incomplete Allegro cuEquivariance execution.")
    packages = (nequip, allegro, cuequivariance, cuequivariance_torch, cuequivariance_ops_torch)
    return dict(backend=type(kernels[0]).__name__, calls=len(seen),
                versions={p.__name__: p.__version__ for p in packages})


def prepare(model, batch, training, *, copies=None):
    if ("offsets" in batch) != ("cell" in batch):
        raise ValueError("NequIP and Allegro need both cell and offsets for periodic edges.")
    x = batch["Ra"]
    species = _species(model)
    indices = [species.index(z) for z in batch["Za"].tolist()]
    data = dict(atom_types=batch["Za"].new_tensor(indices), batch=batch["batch_seg"],
                num_atoms=batch["Za"].new_tensor(batch["N"]),
                edge_index=torch.stack((batch["idx_i"], batch["idx_j"])))
    if "cell" in batch:
        cell = batch["cell"]
        shifts = torch.linalg.solve(cell.double().T, batch["offsets"].double().T).T.round().to(x)
        torch.testing.assert_close(shifts @ cell, batch["offsets"], atol=1.e-5, rtol=1.e-6)
        data.update(cell=cell[None], edge_cell_shift=shifts)

    if copies is not None:
        from .capture import stage_pairs

        stage_pairs(data, copies)

    def evaluate(positions):
        energy = model(dict(data, pos=positions))["total_energy"]
        forces = -torch.autograd.grad(energy.sum(), positions, create_graph=training)[0]
        return energy, forces

    return evaluate
