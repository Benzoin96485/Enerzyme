"""Replay identical V3 predictions and training derivatives on a selected device."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import torch

from enerzyme.models.equiformer_v3.defaults import DEFAULT_BUILD_PARAMS, DEFAULT_LAYER_PARAMS
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import analyze_rewrites, require_rewrites
from enerzyme.diagnostics.harness import build, with_core_params
from .backend import compare, environment, measure
from .ethanol import ENERGY_WEIGHT, TRAIN, VALIDATION, WIDTH, batch, digest, forward, load, losses, recipe
from .weights import native_name


def native(source):
    """Transfer each parameter once and check the nonpersistent grid tables."""
    params = dict(DEFAULT_BUILD_PARAMS, dim_embedding=WIDTH)
    sizes = dict(sphere_channels=WIDTH, attn_hidden_channels=WIDTH, edge_channels=WIDTH,
                 attn_alpha_channels=WIDTH//2, attn_value_channels=WIDTH//4, ffn_hidden_channels=4*WIDTH)
    layers = with_core_params("equiformer_v3", DEFAULT_LAYER_PARAMS, sizes)
    result = build("equiformer_v3", layers, params).double().eval()
    transferred = {native_name(k): v for k, v in source.state_dict().items()}
    if len(transferred) != len(source.state_dict()):
        raise ValueError("Multiple recipe slots mapped to one native tensor.")
    for i, block in enumerate(source.blocks[1:]):
        for op, field in ((block.fn.op_grid, "to_grid_mat"), (block.fn.op_coefficients, "from_grid_mat")):
            transferred[f"blocks.{i}.module.ffn.so3_grid.{field}"] = op.matrix
    result.load_state_dict(transferred, strict=True)
    return result


def variants(source):
    def copy_recipe(optimize):
        model = recipe(optimize=optimize)
        if model.recipe_spec != source.recipe_spec:
            raise ValueError("This comparison requires the current V3 recipe. Check the frame convention.")
        model.load_state_dict(source.state_dict(), strict=True)
        # Fixed global grid matrices are nonpersistent in the recipe.
        for old, new in zip(source.blocks[1:], model.blocks[1:], strict=True):
            new.fn.op_grid.matrix.copy_(old.fn.op_grid.matrix)
            new.fn.op_coefficients.matrix.copy_(old.fn.op_coefficients.matrix)
        return model

    plain, optimized = copy_recipe(False), copy_recipe(True)
    require_rewrites(analyze_rewrites(optimized))
    return {"native": native(source), "plain": plain, "optimized": compile_layers(optimized)}


def ordered_parameters(model, variant):
    named = {name if variant == "native" else native_name(name): p for name, p in model.named_parameters()}
    if len(named) != len(list(model.parameters())):
        raise ValueError("Ambiguous parameter alignment.")
    return dict(sorted(named.items()))


def run_step(model, parameters, inputs, labels, train, *, autocast=False):
    """Exercise both individual VJPs and the combined training objective."""
    with torch.autocast("cuda", dtype=torch.float16) if autocast else nullcontext():
        out = forward(model, inputs)
    values = {k: out[k].detach() for k in ("E", "Fa")}
    if train:
        energy, force = losses(out, labels)
        joint = force + ENERGY_WEIGHT * energy
        for name, loss in (("grad_energy_loss", energy), ("grad_force_loss", force), ("grad_joint", joint)):
            grads = torch.autograd.grad(loss, tuple(parameters.values()), retain_graph=loss is not joint,
                                        allow_unused=True)
            values[name] = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten()
                                      for g, p in zip(grads, parameters.values(), strict=True)])
            values[name + "_used"] = torch.tensor([g is not None for g in grads])
    return values


def metrics(reference, observed, scale):
    def physical(values):
        return {k: x.detach().cpu().double()*scale if k in ("E", "Fa") else x for k, x in values.items()}

    errors = compare(physical(reference), physical(observed))
    for key, row in errors.items():
        if key.endswith("_used"):
            if row["max_abs"]:
                raise ValueError(f"Different unused gradients for {key}.")
            continue
        x, y = (v[key].detach().cpu().double().flatten() for v in (observed, reference))
        if key in ("E", "Fa"):
            x, y = x*scale, y*scale
        absolute = (x-y).abs()
        row.update(p99_abs=float(absolute.quantile(.99)),
                   above_screen=int((absolute > 1.e-4*(1+y.abs())).sum()), count=x.numel())
        if key.startswith("grad_") and min(x.norm(), y.norm()) > 0:
            row["unit_vector_distance"] = float((x/x.norm() - y/y.norm()).norm())
    return errors


def audit(data, source, device, size=12, repeats=5, *, autocast=False):
    if size < 1 or size > VALIDATION:
        raise ValueError("Choose a nonempty validation batch.")
    if autocast and device.type != "cuda":
        raise ValueError("FP16 autocast requires a CUDA device.")
    ids = list(range(TRAIN, TRAIN + size))
    info = environment(device)
    names = ordered_parameters(source, "optimized")
    models = variants(source)
    reference = {}
    for key, model in models.items():
        params = ordered_parameters(model, key)
        if names.keys() != params.keys() or any(not torch.equal(names[k], p) for k, p in params.items()):
            raise ValueError("Variants must start with identical parameters.")
    for train in (False, True):
        inputs, labels = batch(data, ids)
        cpu = models["native"].train(train)
        reference[train] = run_step(cpu, ordered_parameters(cpu, "native"), inputs, labels, train)
    for dtype in ((torch.float32,) if autocast else (torch.float64, torch.float32)):
        inputs, labels = batch(data, ids, device, dtype)
        for train in (False, True):
            plain = None
            for key in ("native", "plain", "optimized"):
                model = models[key].to(device, dtype).train(train)
                params = ordered_parameters(model, key)

                def run():
                    return run_step(model, params, inputs, labels, train, autocast=autocast)

                values, timing = measure(run, device, repeats)
                if key == "plain":
                    plain = values
                row = dict(variant=key, dtype=str(dtype), train=train, environment=info, batch=size,
                           forward_autocast="float16" if autocast else None,
                           indices=data["ids"][ids].tolist(), edges=len(inputs["idx_i"]),
                           cpu_reference=metrics(reference[train], values, data["scale"]), **timing)
                if key == "optimized":
                    row["same_device_plain"] = metrics(plain, values, data["scale"])
                    row["rewrites"] = {k: v["rewrites"] for k, v in model.recipe_plan["blocks"].items()}
                if train:
                    row["joint_linearity"] = compare(
                        {"joint": values["grad_force_loss"] + ENERGY_WEIGHT*values["grad_energy_loss"]},
                        {"joint": values["grad_joint"]})["joint"]
                    row["unused"] = {k: [n for n, live in zip(params, mask.tolist(), strict=True) if not live]
                                     for k, mask in values.items() if k.endswith("_used")}
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--size", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--autocast", action="store_true", help="Probe CUDA FP16 autocast with FP32 weights.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    data, source = load(args.data, args.checkpoint)
    checkpoint = digest(args.checkpoint)
    for row in audit(data, source, torch.device(args.device), args.size, args.repeats, autocast=args.autocast):
        print(json.dumps(dict(checkpoint=checkpoint, **row), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
