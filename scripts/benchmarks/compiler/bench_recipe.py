"""Compare both execution plans of one recipe with identical inputs and weights."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.mp.recipe import load_recipe


def benchmark(args):
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    cuda = device.type == "cuda"
    torch.set_num_threads(1)
    torch.manual_seed(56)
    spec = load_recipe(args.recipe)
    if args.width:
        spec["channels"] = args.width
    params = dict(
        dim_embedding=spec["channels"], num_rbf=spec["num_rbf"], cutoff_sr=spec["cutoff"], max_Za=94, recipe=spec
    )
    native_v2 = getattr(args, "native_v2", False)
    native_v3 = getattr(args, "native_v3", False)
    native_ops = getattr(args, "native_ops", False)
    edge_fusion = getattr(args, "edge_fusion", False)
    cartesian = getattr(args, "cartesian", False)
    if native_v2:
        from enerzyme.models.equiformer_v2.defaults import DEFAULT_BUILD_PARAMS

        if (
            edge_fusion
            or cartesian
            or spec["cutoff"] != DEFAULT_BUILD_PARAMS["cutoff_sr"]
            or spec["channels"] != 64
        ):
            raise ValueError("Native V2 only compares edge fusion on the default 64-channel, 5 angstrom graph")
        models = [
            build_model(
                "equiformer_v2", build_params=dict(DEFAULT_BUILD_PARAMS, use_fused_edges=use), verbose=0
            ).to(device=device, dtype=dtype)
            for use in (False, True)
        ]
        assert all(b.module.ga.fuse_edges for b in models[1].blocks)
    elif native_v3 or native_ops:
        from enerzyme.models.equiformer_v3.defaults import DEFAULT_BUILD_PARAMS
        from enerzyme.models.equiformer_v3.recipe import RecipeAttention

        models = []
        for candidate in (False, True):
            cfg = dict(
                DEFAULT_BUILD_PARAMS,
                use_cartesian=candidate and cartesian,
                use_fused_edges=native_ops and candidate,
                use_fused_grid=native_ops and (candidate or edge_fusion),
            )
            models.append(build_model("equiformer_v3", build_params=cfg, verbose=0).to(device=device, dtype=dtype))
        assert not cartesian or models[1].embed.rotation.cartesian is not None
        if native_ops:
            assert all(b.module.ga.fuse_edges and b.module.ga.act.optimize_grid for b in models[1].blocks)
    else:
        models = [
            build_model(
                "recipe",
                build_params=dict(
                    params, optimize=opt or edge_fusion, fuse_edges=opt, use_cartesian=opt and cartesian
                ),
                verbose=0,
            ).to(device=device, dtype=dtype)
            for opt in (False, True)
        ]
    models[1].load_state_dict(models[0].state_dict(), strict=True)
    if native_v3 or native_ops:
        for block in models[1].blocks:
            # Validate the same recipe and consume identical RNG draws for
            # the graph fixture even when retaining the native sublayers.
            compiled = RecipeAttention(block.module.ga)
            if spec != compiled.spec:
                raise ValueError("V3 requires the default equivariant_attention.yaml without overrides")
            if native_v3:
                block.module.ga = compiled
            del compiled
        if native_v3 and edge_fusion:
            # Keep the synthetic graph identical across the two comparison modes.
            with torch.random.fork_rng(devices=[]):
                for block in models[0].blocks:
                    block.module.ga = RecipeAttention(block.module.ga, fuse_edges=False)

    def gradients(model):
        out = {}
        for name, parameter in model.named_parameters():
            if native_v3 and ".ga.fn." in name:
                prefix, key = name.split(".ga.")
                name = prefix + ".ga." + RecipeAttention.native_name(key)
            out[name] = parameter.grad
        return out

    frame = getattr(args, "hcg_frame", None)
    if frame is None:
        n, degree = args.atoms, args.degree
        i = torch.arange(n).repeat_interleave(degree)
        j = (i + torch.arange(1, degree + 1).repeat(n)) % n
        coords = torch.rand(n, 3, dtype=dtype) * (spec["cutoff"] / 2)
        z = torch.randint(1, 9, (n,))
    else:
        from scripts.benchmarks.dynamics.hcg_md_frames import trajectory

        elements, positions = trajectory(545)
        n, degree = len(elements), None
        coords = torch.as_tensor(positions[frame], dtype=dtype)
        z = torch.as_tensor(elements, dtype=torch.long)
        # Construct the heterogeneous neighbor list once, in double precision.
        delta = coords.double()[:, None] - coords.double()[None, :]
        i, j = torch.where((delta.square().sum(-1) < spec["cutoff"] ** 2) & ~torch.eye(n, dtype=torch.bool))
    fields = dict(
        Ra=coords.to(device),
        Za=z.to(device),
        batch_seg=torch.zeros(n, dtype=torch.long, device=device),
        N=[n],
        idx_i=i.to(device),
        idx_j=j.to(device),
    )
    target = torch.randn_like(coords).to(device)

    def run(model, train):
        model.zero_grad(set_to_none=True)
        data = dict(fields, Ra=fields["Ra"].detach().requires_grad_())
        # An explicit False also disables training-safe contractions.
        with nullcontext() if train else md_inference_kernels():
            out = model(data)
        if train:
            (out["Fa"] - target).square().mean().backward()
        return out["E"].detach(), out["Fa"].detach()

    def sync():
        if cuda:
            torch.cuda.synchronize()

    if native_v2:
        comparison = "equiformer_v2_edge_fusion"
    elif native_ops:
        comparison = "native_grid_vs_fused_edges" if edge_fusion else "native_vs_fused_ops"
    elif native_v3:
        comparison = "equiformer_v3_edge_fusion" if edge_fusion else "equiformer_v3_native_vs_recipe"
    else:
        comparison = "recipe_edge_fusion" if edge_fusion else "reference_vs_optimized"
    result = dict(
        recipe=Path(args.recipe).name,
        comparison=comparison,
        cartesian=cartesian,
        width=spec["channels"],
        atoms=n,
        degree=degree,
        edges=i.numel(),
        hcg_frame=frame,
        device=torch.cuda.get_device_name() if cuda else "CPU",
        torch=str(torch.__version__),
        dtype=args.dtype,
        samples=2 * args.reps,
        seed=56,
        training_kernels="normal eager dispatch",
    )
    for train in (False, True):
        for m in models:
            m.train(train).requires_grad_(train)
        times, peaks = [[], []], [[], []]
        reference, candidate = [run(m, train) for m in models]
        if train:
            ga, gb = map(gradients, models)
            assert ga.keys() == gb.keys()
            reference += tuple(ga.values())
            candidate += tuple(gb[key] for key in ga)
            del ga, gb
        tol = 1e-4 if dtype == torch.float32 else 1e-9
        torch.testing.assert_close(reference, candidate, atol=tol, rtol=tol)
        errors = [(a - b).abs().max().item() for a, b in zip(reference, candidate) if a is not None]
        del reference, candidate
        for model in models:
            model.zero_grad(set_to_none=True)
        for index in (0, 1, 1, 0):
            model = models[index]
            for _ in range(2):
                run(model, train)
            model.zero_grad(set_to_none=True)
            sync()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
                baseline = torch.cuda.memory_allocated()
            for _ in range(args.reps):
                start = perf_counter()
                run(model, train)
                sync()
                times[index].append((perf_counter() - start) * 1000)
            if cuda:
                peaks[index].append((torch.cuda.max_memory_allocated() - baseline) / 2**20)
            model.zero_grad(set_to_none=True)
        stats = dict(
            max_abs_energy=errors[0],
            max_abs_force=errors[1],
            reference_ms=median(times[0]),
            optimized_ms=median(times[1]),
            speedup=median(times[0]) / median(times[1]),
        )
        if train:
            stats.update(max_abs_gradient=max(errors[2:]), gradients=len(errors) - 2)
        if cuda:
            stats.update(reference_peak_MiB=max(peaks[0]), optimized_peak_MiB=max(peaks[1]))
        result["force_loss" if train else "energy_forces"] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument(
        "--edge-fusion", action="store_true", help="keep earlier optimizations enabled in both arms"
    )
    parser.add_argument(
        "--cartesian", action="store_true", help="use Cartesian Wigner polynomials in the candidate"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--native-v2", action="store_true", help="test shared edge operations on native V2")
    mode.add_argument("--native-ops", action="store_true", help="enable native V3 grid and edge fusion in place")
    mode.add_argument(
        "--native-v3", action="store_true", help="replace both attention sublayers in native EquiformerV3"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--atoms", type=int, default=128)
    parser.add_argument(
        "--hcg-frame", type=int, choices=range(7), help="use a 545-atom HcgC frame instead of the synthetic graph"
    )
    parser.add_argument("--degree", type=int, default=24)
    parser.add_argument("--width", type=int)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    if not 0 < args.degree < args.atoms or args.reps < 1:
        parser.error("require 0 < degree < atoms and positive reps")
    print(json.dumps(benchmark(args), indent=2))
