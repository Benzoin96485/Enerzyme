"""Check one preset's compiled energy, forces and force-loss parameter gradients.

Run each preset in a separate process to isolate compiler caches and failures.
For example, from the checkout:

    PYTHONPATH=. enerzyme audit forces so3krates --dtype float64
    enerzyme audit forces recipe --recipe-config enerzyme/config/recipe_m3gnet.yaml
    enerzyme audit forces recipe --recipe-config enerzyme/config/recipe_spookynet.yaml --activate-zero-matrices 0.08 --probe-charge-spin
"""

import argparse
import copy
import json
import math
import random
from contextlib import nullcontext

import numpy as np
import torch

from enerzyme.diagnostics.harness import (
    build, forward, make_batch, random_molecules, recipe_pipeline, role_probe_inputs, with_core_params,
)


class PreparedEnergyForces(torch.nn.Module):
    """Return only the loss inputs from the compiled, differentiable part of the preset."""

    def __init__(self, model, backend, device):
        super().__init__()
        from enerzyme.models.layers.compiled_grad import forward_with_coordinate_gradients

        dtype = next(model.parameters()).dtype
        native = getattr(model, "_native_cpu_inductor_forces", False)
        if isinstance(native, torch.dtype):
            native = native == dtype
        native_norm = device.type in ("cpu", "cuda") and getattr(model, "_partitioned_norm_force_dtype", None) == dtype
        native_vjp = dtype in getattr(model, "_native_force_training_dtypes", ())
        key = f"_{device.type}_force_training_option"
        options = getattr(model, key, None) and getattr(model, key + "_dtype", dtype) == dtype
        if (native_vjp or native_norm or getattr(model, "_scripted_force_kernels", False)
                or (device.type == "cpu" and native) or options):
            raise ValueError("This preset requires its specialized force-training entry point")
        self.model = model

        def select(inputs, edges, topology, post_pairs):
            out = forward_with_coordinate_gradients(model, inputs, edges, topology, post_pairs)
            return {"E": out["E"], "Fa": out["Fa"]}

        self.compiled = torch.compile(select, backend=backend, fullgraph=True)

    def forward(self, inputs):
        from torch._dynamo import config
        from enerzyme.models.layers.compiled_grad import _post_pair_indices, _prepare_radius_graph

        edges, topology = _prepare_radius_graph(self.model, inputs)
        post_pairs = _post_pair_indices(self.model, inputs)
        with config.patch(capture_dynamic_output_shape_ops=True, capture_scalar_outputs=True):
            return self.compiled(inputs, edges, topology, post_pairs)


def step(model, runner, batch, dtype, mode="training", *, probe_magnetic=False):
    torch.manual_seed(22)
    np.random.seed(22)
    random.seed(22)
    model.zero_grad(set_to_none=True)
    out = forward(runner, batch, dtype, train=mode == "training")
    if probe_magnetic and "Ma" not in out:
        raise ValueError("the magnetic probe requires an Ma output")
    fields = ("E", "Fa", "Ma") if probe_magnetic else ("E", "Fa")
    values = {key: out[key].detach().clone() for key in fields}
    if mode == "inference":
        from torch._functorch import config

        # These two additional backwards belong to the caller after the
        # ordinary inference call returns. Both need the saved tensors.
        with config.patch(donated_buffer=False) if hasattr(config, "donated_buffer") else nullcontext():
            for key in ("energy_coordinate_gradient", "repeated_energy_coordinate_gradient"):
                gradient = torch.autograd.grad(out["E"].sum(), out["Ra"], retain_graph=True, allow_unused=True)[0]
                values[key] = gradient.detach().clone() if gradient is not None else None
        return values
    loss = out["E"].square().sum() + out["Fa"].square().sum()
    if probe_magnetic:
        loss = loss + out["Ma"].square().sum()
    loss.backward()
    values.update({name: p.grad.detach().clone() if p.grad is not None else None
                   for name, p in model.named_parameters()})
    return values


def compare_fields(expected, actual, atol, rtol):
    errors, changed_participation, failed = {}, {}, []
    for name, reference in expected.items():
        value = actual[name]
        if (reference is None) != (value is None):
            available = reference if value is None else value
            changed_participation[name] = {
                "absent_in": "compiled" if value is None else "eager",
                "other_is_zero": bool(torch.count_nonzero(available) == 0),
            }
            continue
        if reference is None:
            continue
        if value.shape != reference.shape or value.dtype != reference.dtype:
            errors[name] = {
                "max_abs": None, "relative_l2": None,
                "actual_shape": list(value.shape), "reference_shape": list(reference.shape),
                "actual_dtype": str(value.dtype), "reference_dtype": str(reference.dtype),
            }
            failed.append(name)
            continue
        delta = value.double() - reference.double()
        norm = reference.double().norm()
        max_abs = float(delta.abs().max()) if delta.numel() else 0.0
        rel_l2 = float(delta.norm() / norm) if norm > 0 else None
        errors[name] = {"max_abs": max_abs if math.isfinite(max_abs) else None,
                        "relative_l2": rel_l2 if rel_l2 is not None and math.isfinite(rel_l2) else None}
        if not math.isfinite(max_abs) or not torch.allclose(value, reference, rtol=rtol, atol=atol):
            failed.append(name)
    return errors, changed_participation, failed


@torch.no_grad()
def _activate_zero_matrices(model, std):
    """Exercise initially dormant projections without changing the model's initializers."""
    if not math.isfinite(std) or std <= 0:
        raise ValueError("expected a positive finite standard deviation")
    generator = torch.Generator().manual_seed(100)
    names = []
    for name, weight in model.named_parameters():
        if weight.requires_grad and weight.ndim >= 2 and weight.numel() and not torch.count_nonzero(weight):
            weight.normal_(std=std, generator=generator)
            names.append(name)
    return names


_PROJECTIONS = {"embedding", "linear", "addmm", "mm", "matmul", "einsum", "bmm"}


class GraphRecorder:
    """Track successful backend calls separately from compiler retries."""

    def __init__(self, compiler):
        self.compiler_fn = compiler
        self.attempts = 0
        self.graphs = []

    def lower(self, graph, inputs):
        self.attempts += 1
        # The backend can mutate the graph or request a fresh Dynamo trace.
        ops = [getattr(n.target, "__name__", str(n.target)) for n in graph.graph.nodes
               if n.op.startswith("call_")]
        learned = _PROJECTIONS | {"index_add_", "scatter_add_"}
        compiled = self.compiler_fn(graph, inputs)
        self.graphs.append({"operations": len(ops), "learned_operators": sorted(set(ops) & learned)})
        return compiled

    __call__ = lower

    def compile(self, model):
        from torch._dynamo.backends.registry import lookup_backend

        if self.compiler_fn in (lookup_backend("eager"), lookup_backend("aot_eager")):
            # Preserve the backend identity seen by coordinate-derivative
            # guards. torch.compile would wrap the recorder a second time
            # and make an eager backend look like an unknown kernel compiler.
            return torch._dynamo.optimize(self)(model)
        return torch.compile(model, backend=self.lower)


def projection_graphs(graphs):
    """Count graphs with embedding or dense arithmetic, excluding index-only traces."""
    return sum(not _PROJECTIONS.isdisjoint(graph["learned_operators"]) for graph in graphs)


def check(architecture, dtype, atol, rtol, device, *, e3nn_codegen=None, match_rng=False,
          mode="training", prepared_energy_forces=False, recipe_config=None, activate_zero_matrices=None,
          probe_charge_spin=False, block_backend=None, inference_path=None, probe_magnetic=False, backend="auto",
          core_params=None, build_params=None):
    from torch._dynamo.backends.registry import lookup_backend
    from enerzyme.models.ff import get_ff_core

    torch.manual_seed(142)
    np.random.seed(142)
    random.seed(142)
    if recipe_config is None:
        _, defaults, layers = get_ff_core(architecture)
        layers = with_core_params(architecture, layers, core_params)
    else:
        if core_params is not None:
            raise ValueError("--core-params requires a named preset")
        if architecture != "recipe":
            raise ValueError("--recipe-config requires a recipe pipeline")
        layers, defaults = recipe_pipeline(recipe_config)
    if build_params is not None:
        if recipe_config is not None or architecture == "recipe" or not isinstance(build_params, dict):
            raise ValueError("--build-params requires a JSON object and a named preset")
        if {"block_backend", "cuda_force_inference", "e3nn_codegen"} & build_params.keys():
            raise ValueError("keep execution settings outside --build-params and use the corresponding CLI flags")
        defaults = {**defaults, **build_params}
    if block_backend is not None:
        defaults = {**defaults, "block_backend": block_backend}
    if e3nn_codegen is None:
        e3nn_codegen = defaults.get("e3nn_codegen", "default")
    model = build(architecture, layers, {**defaults, "e3nn_codegen": e3nn_codegen})
    if inference_path is not None:
        if mode != "inference" or inference_path not in ("split", "joint"):
            raise ValueError("inference_path requires inference mode and a split or joint path")
        setattr(model, f"_joint_{device.type}_force_inference", inference_path == "joint")
    if probe_magnetic and prepared_energy_forces:
        raise ValueError("the prepared energy and force graph omits Ma")
    probe = {"probe_magnetic": True} if probe_magnetic else {}
    if build_params is not None:
        probe["build_params"] = build_params
    if core_params is not None:
        probe["core_params"] = core_params
    if activate_zero_matrices is not None:
        names = _activate_zero_matrices(model, activate_zero_matrices)
        probe.update(activated_matrices=names, activation_std=activate_zero_matrices)
    model = model.float().to(device=device, dtype=dtype)
    molecules = random_molecules(107, [5, 4], density=0.12)
    if probe_charge_spin:
        # Neutral, spin-free examples leave entire electronic branches dormant.
        for mol, charge, spin in zip(molecules, (1.0, -1.0), (1.0, 2.0), strict=True):
            mol.update(Q=charge, S=spin)
        probe["electronic_states"] = [{"Q": m["Q"], "S": m["S"]} for m in molecules]
    batch = role_probe_inputs(model, make_batch(molecules, torch.float32))
    if "hoh_o_mask" in batch:
        probe["water_oxygens"] = int(batch["hoh_o_mask"].sum())
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    weights = copy.deepcopy(model.state_dict())
    if block_backend == "recipe":
        # Include the rewrite and binding in the comparison. The original
        # named stack remains the reference for the compiled alternative.
        reference = build(architecture, layers, {**defaults, "e3nn_codegen": e3nn_codegen, "block_backend": "native"})
        reference = reference.float().to(device=device, dtype=dtype)
        reference.load_state_dict(weights, strict=True)
        expected = step(reference, reference, batch, dtype, mode, probe_magnetic=probe_magnetic)
        del reference
    else:
        expected = step(model, model, batch, dtype, mode, probe_magnetic=probe_magnetic)
        model.load_state_dict(weights, strict=True)

    from torch._inductor import config
    if backend == "auto":
        key = "_force_training_backends" if mode == "training" else "_force_inference_backends"
        backends = getattr(model, key, {})
        backend = backends.get((device.type, dtype), "inductor")
    recorder = GraphRecorder(lookup_backend(backend))
    from enerzyme.models.layers.compiled_grad import cpu_scatter_risk

    options = {"fallback_random": True} if match_rng else {}
    if backend == "inductor" and device.type == "cpu" and cpu_scatter_risk():
        options["cpp.dynamic_threads"] = True
    with config.patch(options) if options else nullcontext():
        runner = (PreparedEnergyForces(model, recorder.lower, device) if prepared_energy_forces
                  else recorder.compile(model))
        actual = step(model, runner, batch, dtype, mode, probe_magnetic=probe_magnetic)
    errors, changed_participation, failed = compare_fields(expected, actual, atol, rtol)
    if probe and mode == "training":
        probe["nonzero_gradients"] = sum(
            int(value is not None and bool(torch.count_nonzero(value)))
            for key, value in expected.items() if key not in ("E", "Fa", "Ma")
        )
    return {"architecture": architecture, "torch": str(torch.__version__), "device": str(device),
            **probe,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            **({"block_backend": block_backend} if block_backend is not None else {}),
            **({"inference_path": inference_path} if inference_path is not None else {}),
            **({"recipe_config": str(recipe_config)} if recipe_config is not None else {}),
            "dtype": str(dtype), "atol": atol, "rtol": rtol, "graphs": recorder.graphs,
            "compile_attempts": recorder.attempts, "projection_graphs": projection_graphs(recorder.graphs),
            "e3nn_codegen": e3nn_codegen, "matched_rng": match_rng,
            "mode": mode, "backend": backend, "inductor_options": options,
            "prepared_energy_forces": prepared_energy_forces,
            "parameter_gradients_compared": len(errors) - 2 - int(probe_magnetic) if mode == "training" else 0,
            "changed_gradient_participation": changed_participation,
            "outside_tolerance": failed, "errors": errors}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="enerzyme audit forces", description=__doc__)
    parser.add_argument("architecture")
    parser.add_argument("--build-params", type=json.loads, help="JSON pipeline overrides for both preset stacks.")
    parser.add_argument("--core-params", type=json.loads, help="JSON overrides for both preset Cores.")
    parser.add_argument("--backend", choices=("auto", "eager", "aot_eager", "inductor"), default="auto",
                        help="Follow the force backend policy or probe one compiler backend directly.")
    parser.add_argument("--block-backend", choices=("native", "recipe"),
                        help="Compare the selected preset block implementation with the native eager stack.")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--mode", choices=("training", "inference"), default="training",
                        help="Check force-loss weight gradients or repeated derivatives of the inference energy.")
    parser.add_argument("--inference-path", choices=("split", "joint"),
                        help="Request separate or joint coordinate derivatives for this device.")
    parser.add_argument("--prepared-energy-forces", action="store_true",
                        help="Prepare discrete neighbors before tracing a training graph returning only E and Fa.")
    parser.add_argument("--atol", type=float)
    parser.add_argument("--rtol", type=float)
    parser.add_argument("--recipe-config", help="Load a standalone recipe or the FF01 pipeline in a Modelhub file.")
    parser.add_argument("--require-projection", action="store_true",
                        help="Fail if no graph contains an embedding, dense map or matrix contraction.")
    parser.add_argument("--activate-zero-matrices", metavar="STD", type=float,
                        help="Initialize trainable all-zero matrices with normal noise for this check only (seed 100).")
    parser.add_argument("--probe-magnetic", action="store_true",
                        help="Compare the Ma output and include its squared norm in the training loss.")
    parser.add_argument("--probe-charge-spin", action="store_true",
                        help="Use charged molecules with nonzero spin for the electronic embedding checks.")
    parser.add_argument("--e3nn-codegen", choices=("default", "dual", "fx"),
                        help="Override the preset or recipe's e3nn code generator.")
    parser.add_argument("--match-rng", action="store_true",
                        help="Use native random draws in Inductor to compare identical dropout masks.")
    parser.add_argument("--deterministic", action="store_true",
                        help="Use deterministic algorithms in both the eager and compiled runs.")
    args = parser.parse_args(argv)
    from ..._execution import execution

    with execution(args.deterministic):
        return _run(parser, args)


def _run(parser, args):
    if args.activate_zero_matrices is not None and not (0 < args.activate_zero_matrices < math.inf):
        parser.error("--activate-zero-matrices expects a positive finite standard deviation")
    if args.prepared_energy_forces and args.probe_magnetic:
        parser.error("--prepared-energy-forces omits the Ma output required by --probe-magnetic")
    if args.prepared_energy_forces and args.mode != "training":
        parser.error("--prepared-energy-forces requires --mode training")
    if args.inference_path and args.mode != "inference":
        parser.error("--inference-path requires --mode inference")
    double = args.dtype == "float64"
    atol = args.atol if args.atol is not None else (1e-10 if double else 7e-4)
    rtol = args.rtol if args.rtol is not None else (1e-8 if double else 1e-3)
    report = check(args.architecture, getattr(torch, args.dtype), atol, rtol, torch.device(args.device),
                   e3nn_codegen=args.e3nn_codegen, match_rng=args.match_rng, mode=args.mode,
                   prepared_energy_forces=args.prepared_energy_forces, recipe_config=args.recipe_config,
                   activate_zero_matrices=args.activate_zero_matrices, probe_charge_spin=args.probe_charge_spin,
                   block_backend=args.block_backend, inference_path=args.inference_path,
                   probe_magnetic=args.probe_magnetic, backend=args.backend, core_params=args.core_params,
                   build_params=args.build_params)
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(bool(report["outside_tolerance"] or report["changed_gradient_participation"]
                    or (args.require_projection and not report["projection_graphs"])))


if __name__ == "__main__":
    raise SystemExit(main())
