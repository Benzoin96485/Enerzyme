"""Cutoff probes for the released material models and EquFlashV2 OAM."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import explain_continuity

CONFIG = Path(__file__).resolve().parents[3] / "enerzyme" / "config"


def build(name, bound=False):
    doc = yaml.safe_load((CONFIG / f"{name}_layers_example.yaml").read_text())
    ff = doc["Modelhub"]["internal_FFs"]["FF01"]
    params = ff["build_params"]
    if bound:
        params["block_backend"] = "recipe"
    return build_model(ff["architecture"], ff["layers"], params, verbose=0).eval()


@torch.no_grad()
def load_matter(model, checkpoint):
    """Map the raw model state, excluding only the analytic basis buffers."""
    state = {k: v for k, v in checkpoint["model"].items() if not k.startswith(("rbf.", "sbf."))}

    def linear(layer, name):
        for k, p in layer.named_parameters():
            p.copy_(state.pop(f"{name}.linear.{k}"))

    def gated(layer, name):
        for branch, net in (("g", layer.value_net), ("sigma", layer.gate_net)):
            for index, op in enumerate(m for m in net if isinstance(m, nn.Linear)):
                linear(op, f"{name}.{branch}.{index}")

    model.atom_embedding.embedding.weight.copy_(state.pop("atom_embedding.mlp.0.linear.weight").T)
    linear(model.embed.edge_embed[0], "edge_encoder.mlp.0")
    for index, block in enumerate(model.blocks):
        name = f"graph_conv.{index}."
        linear(block.atom_to_basis, name + "three_body.atom_mlp")
        gated(block.bond_update, name + "three_body.edge_gate_mlp")
        for suffix, field in (("atom", "node"), ("edge", "edge")):
            gated(getattr(block, field + "_mlp"), name + "gated_mlp_" + suffix)
            linear(getattr(block, field + "_weight"), name + "edge_layer_" + suffix)
    head, affine = model.post_sequence[:2]
    gated(head.head, "final")
    affine.scales["Ea"].copy_(state.pop("normalizer.scale").reshape_as(affine.scales["Ea"]))
    affine.shifts["Ea"].copy_(state.pop("normalizer.shift").reshape_as(affine.shifts["Ea"]))
    if state:
        raise ValueError(f"Unused MatterSim tensors {list(state)}")


def _copy_gate_projection(target, source):
    """GGNN groups the two copies by degree. Enerzyme stores each complete copy."""
    if source.irreps_out == target.irreps_out:
        target.load_state_dict(source.state_dict())
        return
    # Each non-scalar source block has 2C output columns. Split columns
    # within each input channel, then pack by destination instruction.
    parts = []
    for ins, w in zip(source.instructions, source.weight_views(), strict=True):
        parts.extend(w.chunk(2 if ins.i_out else 1, dim=-1))
    for dst, src in zip(target.weight_views(), parts, strict=True):
        if dst.shape != src.shape:
            raise ValueError("Incompatible EquFlashV2 gate projection")
        dst.copy_(src)


@torch.no_grad()
def load_flash(model, reference):
    """Map the frozen release adapter back onto the independently built named model."""
    table = model.pre_sequence[3].embedding.weight
    model.pre_sequence[2].prefactor.fill_(2.0 / reference.cutoff)
    z = torch.where(reference.lookup >= 0)[0]
    idx = reference.lookup[z]
    table[z] = reference.node(torch.eye(len(reference.shift), dtype=table.dtype))[idx]
    model.pre_sequence[2].bessel_weights.copy_(reference.coeffs.reshape_as(model.pre_sequence[2].bessel_weights))
    for dst, src in zip(model.blocks, reference.blocks, strict=True):
        block, ff = dst.interaction, dst.feedforward
        for a, b in (
            (block.norm, src.norm), (block.linear_in, src.first), (block.conv.radial.net, src.radial),
            (block.linear_out, src.last), (ff.norm, src.ffnorm), (ff.linear_2, src.down),
        ):
            a.load_state_dict(b.state_dict())
        _copy_gate_projection(block.linear_mid, src.mid)
        _copy_gate_projection(ff.linear_1, src.up)
        block.conv.denominator.copy_(src.denominator.reshape_as(block.conv.denominator))
    head, affine = model.post_sequence[:2]
    for layer, source in zip(head.head, (reference.out1, reference.out2), strict=True):
        layer.weight.copy_(source.weight.view(layer.weight.shape[1], -1).T / layer.weight.shape[1] ** 0.5)
    affine.scales["Ea"].view(-1)[z] = reference.scale[idx]
    affine.shifts["Ea"].view(-1)[z] = reference.shift[idx]


@torch.no_grad()
def load_mp(model, tensors, config):
    """Read NumPy arrays exported from the MP-2021.2.8-EFS TensorFlow bundle."""
    state = {k.removesuffix("/.ATTRIBUTES/VARIABLE_VALUE"): torch.as_tensor(v) for k, v in tensors.items()}
    if config["mean"] != 0:
        raise ValueError("Only the zero-mean extensive MP release is supported")

    def linear(layer, name):
        layer.weight.copy_(state.pop(name + "/kernel").T)
        if layer.bias is not None:
            layer.bias.copy_(state.pop(name + "/bias"))

    def gated(layer, name):
        for branch, net in (("pipe", layer.value_net), ("gate", layer.gate_net)):
            for index, op in enumerate(m for m in net if isinstance(m, nn.Linear)):
                linear(op, f"{name}/{branch}/layers/{index}")

    model.atom_embedding.embedding.weight.copy_(state.pop("featurizer/atom_network/embedding/embeddings"))
    linear(model.embed.edge_embed[0], "feature_adjust/update_func/pipe/layers/0")
    for index, block in enumerate(model.blocks):
        three = f"three_interactions/{index}"
        linear(block.atom_to_basis, three + "/update_network/pipe/layers/0")
        gated(block.bond_update, three + "/update_network2")
        graph = f"graph_layers/{index}"
        gated(block.node_mlp, graph + "/atom_network/bond_dense")
        gated(block.edge_mlp, graph + "/bond_network/update_func")
        linear(block.node_weight, graph + "/atom_network/weight_update")
        linear(block.edge_weight, graph + "/bond_network/weight_func")
    head, affine = model.post_sequence[:2]
    gated(head.head, "final/layers/0/atom_network/update_func")
    affine.scales["Ea"].fill_(config["std"])
    shift = affine.shifts["Ea"]
    shift.copy_(torch.as_tensor(config["element_refs"], dtype=shift.dtype).reshape_as(shift))
    if state:
        raise ValueError(f"Unused M3GNet tensors {list(state)}")


def molybdenum():
    """Two-atom BCC Mo regression system from the original M3GNet test_potential."""
    a = 3.30
    pos = torch.tensor([[0.0, 0, 0], [a / 2] * 3], dtype=torch.float64, requires_grad=True)
    axis = torch.arange(-2, 3)
    offsets = torch.cartesian_prod(axis, axis, axis).to(pos) * a
    d = (pos[:, None, None] - pos[None, :, None] - offsets).norm(dim=-1)
    i, j, k = torch.where((d > 0) & (d < 5))
    return dict(Ra=pos, Za=torch.tensor([42, 42]), idx_i=i, idx_j=j, offsets=offsets[k],
                batch_seg=torch.zeros(2, dtype=torch.long), N=[2])


def contact(distance, cutoff):
    """Only the last atom and the origin cross a cutoff. Rebuild directed edges each time."""
    pos = torch.tensor([[0., 0., 0.], [1.8, .2, .1], [.5, 1.4, -.3], [-.8 * distance, -.6 * distance, 0.]],
                       dtype=torch.float64, requires_grad=True)
    d = torch.cdist(pos.detach(), pos.detach())
    i, j = torch.where((d > 0) & (d < cutoff))
    return dict(Ra=pos, Za=torch.tensor([6, 8, 1, 7]), idx_i=i, idx_j=j,
                N=[4], batch_seg=torch.zeros(4, dtype=torch.long))


def prediction(model, frame):
    out = model(dict(frame))
    return out["E"].detach().sum(), out["Fa"].detach()


def periodic_frames(path, cutoff):
    """First, middle and last frames of an unwrapped fixed-cell trajectory."""
    from ase import Atoms
    from enerzyme.models.mp.recipe.contacts import Pairs
    from scripts.audits.contacts.check_crystal_releases import _fixed_cell

    xyz, z, cell = _fixed_cell(path)
    for index in sorted({0, len(xyz) // 2, len(xyz) - 1}):
        pos = xyz[index]
        pairs = Pairs(Atoms(numbers=z, positions=pos, cell=cell, pbc=True), cutoff)
        (j, i), shifts = pairs.directed(pairs.active(pos))
        yield index, dict(
            Ra=torch.tensor(pos, dtype=torch.double, requires_grad=True),
            Za=torch.tensor(z, dtype=torch.long), N=[len(z)], batch_seg=torch.zeros(len(z), dtype=torch.long),
            idx_i=torch.tensor(i), idx_j=torch.tensor(j), offsets=torch.tensor(shifts, dtype=torch.double),
        )


def audit(model, name, reference=None, trajectories=()):
    from enerzyme.models.mp.fusion import compile_layers
    from scripts.audits.contacts.check_crystal_releases import _max_error

    model = model.double()
    bound = build(name, bound=True).double()
    bound.load_state_dict(model.state_dict(), strict=True)
    compile_layers(bound)
    radii = (6.,) if name.startswith("equflash") else (4., 5.)
    result = dict(status=explain_continuity(bound)["status"], contacts=[], max_energy_error=0., max_force_error=0.)
    if name == "m3gnet_mp":
        energy, force = prediction(bound, molybdenum())
        result.update(mo_energy=energy.item(), mo_force_max=force.abs().max().item())
        if abs(energy.item() + 21.3307) > 5e-4 or force.abs().max() > 1e-3:
            raise ValueError("Failed the MP BCC Mo reference")
    def check(frame):
        actual = prediction(bound, frame)
        torch.testing.assert_close(actual, prediction(model, frame), atol=1e-9, rtol=1e-9)
        if reference is not None:
            expected = reference(frame)
            for key, a, b in zip(("max_energy_error", "max_force_error"), actual, expected, strict=True):
                result[key] = max(result[key], _max_error(key, a, b))
        return actual

    for path in trajectories:
        for index, frame in periodic_frames(path, radii[-1]):
            e, f = check(frame)
            result.setdefault("periodic", []).append(dict(
                trajectory=path.name, frame=index, edges=len(frame["idx_i"]),
                energy=e.item(), max_force=f.abs().max().item(),
            ))
    for radius in radii:
        for h in (1e-3, 1e-5, 1e-6):
            pair = []
            for sign in (-1, 1):
                frame = contact(radius + sign * h, radii[-1])
                pair.append(check(frame))
            (em, fm), (ep, fp) = pair
            # Trapezoidal work of the moving atom along (-0.8, -0.6, 0).
            work = h * (fp[-1] + fm[-1]) @ fp.new_tensor([-.8, -.6, 0.])
            result["contacts"].append(dict(radius=radius, h=h, energy_residual=abs(ep - em + work).item(),
                                           force_difference=(fp - fm).abs().max().item()))
    if reference is None:
        del result["max_energy_error"], result["max_force_error"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mp", type=Path, help="NPZ export of the TensorFlow variables")
    parser.add_argument("--mp-config", type=Path, help="m3gnet.json from the MP release")
    parser.add_argument("--matter-1m", type=Path)
    parser.add_argument("--matter-5m", type=Path)
    parser.add_argument("--flash", type=Path)
    parser.add_argument("--trajectory", type=Path, action="append", default=[], help="Fixed cell NPZ with R, z, cell")
    args = parser.parse_args()
    if bool(args.mp) != bool(args.mp_config) or not any((args.mp, args.matter_1m, args.matter_5m, args.flash)):
        parser.error("Supply at least one checkpoint, including --mp-config when using --mp")
    torch.set_num_threads(1)
    results = {}
    if args.mp:
        config = json.loads(args.mp_config.read_text())
        if isinstance(config, str):
            config = json.loads(config)
        model = build("m3gnet_mp").double()
        with np.load(args.mp, allow_pickle=False) as data:
            load_mp(model, data, config.get("config", config))
        results["m3gnet_mp"] = audit(model, "m3gnet_mp", trajectories=args.trajectory)
    for name, path in (("mattersim_v1_1m", args.matter_1m), ("mattersim_v1_5m", args.matter_5m)):
        if path:
            model = build(name)
            load_matter(model, torch.load(path, map_location="cpu", weights_only=True, mmap=True))
            results[name] = audit(model, name, trajectories=args.trajectory)
    if args.flash:
        from scripts.audits.contacts.uno_crystal_models import Flash, release

        from scripts.audits.contacts.check_crystal_models import flash_reference

        checkpoint = release(args.flash, "flash")
        adapter = Flash(checkpoint).double().eval()
        dense = flash_reference(checkpoint)
        model = build("equflashv2_ggnn").double()
        load_flash(model, adapter)

        def reference(frame):
            r, i, j = frame["Ra"], frame["idx_i"], frame["idx_j"]
            vec = r[j] - r[i] + frame.get("offsets", 0)
            vec = torch.where((i == j)[:, None], vec.detach(), vec)
            dtype = torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.float64)
                energy = dense(frame["Za"], torch.stack([j, i]), vec)
            finally:
                torch.set_default_dtype(dtype)
            return energy.detach(), -torch.autograd.grad(energy, r)[0]

        results["equflashv2_ggnn"] = audit(model, "equflashv2_ggnn", reference, args.trajectory)
    args.output.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
