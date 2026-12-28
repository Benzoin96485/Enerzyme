"""Report preset construction, layer planning and rewrite coverage without timing.

Run from the checkout with enerzyme audit coverage --probe-rbf --out coverage.json.
The optional CPU probe observes direct F.linear calls on pipeline basis outputs.
It does not certify equivalence, dispatch or profitability of a grouped projection.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import copy
import gc
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

from enerzyme.models import layers
from enerzyme.models.mp.block import FnBlock, InteractionBlock
from enerzyme.models.mp.core import ComposableCore
from enerzyme.models.mp.fusion import explain_layers
from enerzyme.models.mp.recipe import (
    build_recipe, check_recipe, explain_contractions, explain_rewrites, load_recipe, rules,
)
from enerzyme.models.mp.recipe.optimize import greedy
from enerzyme.models.presets import available_architectures, default_params, get_architecture
from enerzyme.diagnostics.audit.forces import compare_fields, step
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules


class BasisReads(TorchFunctionMode):
    """Group distinct named weights by exact live input tensor and bias convention."""

    def __init__(self, model):
        super().__init__()
        self.names = {id(p): name for name, p in model.named_parameters()}
        self.sources = []
        self.groups = defaultdict(set)

    def capture(self, layer, args, result):
        field = layer._name_mapping["rbf"]
        if torch.is_tensor(result.get(field)):
            self.sources.append((field, result[field]))

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.nn.functional.linear:
            x = args[0] if args else kwargs["input"]
            weight = args[1] if len(args) > 1 else kwargs["weight"]
            bias = args[2] if len(args) > 2 else kwargs.get("bias")
            for index, (_, source) in enumerate(self.sources):
                if x is source and id(weight) in self.names:
                    self.groups[index, bias is not None].add(self.names[id(weight)])
                    break
        return func(*args, **kwargs)


def probe_basis(model, name):
    # Some providers consume displacements and share a smoothed distance
    # with a window. Observe the pipeline field even without a DistanceBasis.
    bases = [m for m in model.pre_sequence if "rbf" in getattr(m, "_output_fields", ())]
    if not bases:
        return None
    (sample,) = random_molecules(19, [6])
    if "hoh_o_mask" in getattr(model, "_input_fields", ()):
        sample["hoh_o_mask"] = np.zeros_like(sample["Za"])
    model.double().eval()
    reads = BasisReads(model)
    with ExitStack() as handles:
        for basis in bases:
            handles.callback(basis.register_forward_hook(reads.capture).remove)
        with reads:
            result = forward(model, make_batch([sample]), torch.float64)
        if not all(torch.isfinite(result[k]).all() for k in ("E", "Fa")):
            raise ValueError("nonfinite probe energy or forces")
    # An inactive provider can be present in the stack without having
    # emitted a basis. An empty list is reserved for a live basis with
    # no directly observed linear reads.
    if not reads.sources:
        return None
    return [
        dict(field=reads.sources[i][0], bias=bias, weights=sorted(weights))
        for (i, bias), weights in sorted(reads.groups.items())
    ]


def block_name(block):
    if isinstance(block, FnBlock):
        return f"FnBlock({type(block.module).__name__})"
    if isinstance(block, InteractionBlock):
        return f"InteractionBlock({type(block.message).__name__}, {type(block.update).__name__})"
    cls = type(block)
    return f"{cls.__module__.removeprefix('enerzyme.models.')}.{cls.__name__}"


def force_training_guards(model):
    """Static reasons for native derivatives during ordinary Inductor training."""
    guards = {}
    if getattr(model, "_scripted_force_kernels", False):
        guards["scripted"] = sorted(
            {
                type(module).__name__
                for module in model.modules()
                if any(
                    isinstance(getattr(module, k), torch.jit.ScriptModule)
                    for k in getattr(module, "__codegen__", ())
                )
            }
        )
    if native := getattr(model, "_native_cpu_inductor_forces", False):
        guards["native_cpu"] = True
        if isinstance(native, torch.dtype):
            guards["native_cpu_dtype"] = str(native)
    if dtypes := getattr(model, "_native_force_training_dtypes", ()):
        guards["native_force_training_dtypes"] = list(map(str, dtypes))
    if backends := getattr(model, "_force_training_backends", {}):
        guards["training_backends"] = {f"{device}_{dt}": backend for (device, dt), backend in backends.items()}
    if dtype := getattr(model, "_partitioned_norm_force_dtype", None):
        guards["native_norm_dtype"] = str(dtype)
    return guards


def cpu_training_options(model):
    """Report scoped compiler options separately from native derivative guards."""
    from enerzyme.models.layers.compiled_grad import cpu_force_options

    return cpu_force_options(getattr(model, "_cpu_force_training_option", None))


def inspect_model(model):
    plan = explain_layers(model)
    row = dict(
        core=type(model).__name__,
        composable=isinstance(model, ComposableCore),
        recipe=hasattr(model, "recipe_plan"),
        force_guards=force_training_guards(model),
        cpu_training_options=cpu_training_options(model),
        pre=[type(m).__name__ for m in model.pre_sequence],
        post=[type(m).__name__ for m in model.post_sequence],
        window=plan["window_consumers"],
        projections=plan["projections"],
        projection_requires_calibration=plan.get("projection_requires_calibration", ()),
        projection_fields=[model._name_mapping[name] for name in plan["projection_fields"]],
        pairs=plan["pair_spans"],
        calibration=plan["calibration_candidates"],
        skipped=plan["skipped"],
    )
    if row["composable"]:
        row.update(
            embed=type(model.embed).__name__,
            blocks=[block_name(block) for block in model.blocks],
            schedule=model.schedule,
            head=type(model.head).__name__,
        )
    return row


def probe_forces(native, fx):
    """Record Dynamo graphs on guarded models. The backend does no kernel lowering."""
    batch = make_batch(random_molecules(107, [5, 4], density=0.12))
    if "hoh_o_mask" in getattr(native, "_input_fields", ()):
        batch["hoh_o_mask"] = torch.zeros_like(batch["Za"], dtype=torch.bool)
    native.double()
    weights = copy.deepcopy(native.state_dict())
    reference = step(native, native, batch, torch.float64)
    learned = {"embedding", "linear", "addmm", "mm", "matmul", "einsum", "bmm", "index_add_", "scatter_add_"}

    def capture(model):
        torch.compiler.reset()
        model.double().load_state_dict(weights, strict=True)
        graphs = []

        def record(graph, inputs):
            graphs.append(graph)
            return graph.forward

        result = step(model, torch.compile(model, backend=record), batch, torch.float64)
        operators = Counter(
            getattr(node.target, "__name__", str(node.target))
            for graph in graphs
            for node in graph.graph.nodes
            if node.op in ("call_function", "call_method")
        )
        errors, changed, failed = compare_fields(reference, result, 1e-8, 1e-8)
        return dict(
            graphs=len(graphs),
            learned_ops={k: operators[k] for k in sorted(learned & operators.keys())},
            gradients=len(errors) - 2,
            changed=list(changed),
            failed=failed,
        )

    try:
        captures = {"default": capture(native)}
        if fx is not None:
            captures["fx"] = capture(fx)
        return captures
    finally:
        torch.compiler.reset()


def contraction_counts(model):
    """Count reported equations separately from the paths in each angular product."""
    rows = [item for block in explain_contractions(model).values() for item in block]
    return dict(
        contractions=dict(sorted(Counter(r["equation"] for r in rows).items())),
        contraction_families=dict(sorted(Counter(r["family"] for r in rows).items())),
        coupling_paths=sum(len(r["paths"]) for r in rows if r["family"] == "cg"),
        # Count input pairs, not paths. Keep shared and dynamic banks
        # separate even when an architecture uses both.
        weighted_projection_groups=dict(Counter(
            r["weight"] for r in rows if r.get("mode") == "uvu"
            for group in r.get("projection_groups", ()) if len(group["terms"]) > 1
        )),
        full_channel_products=dict(Counter(
            r["channel_mix"] for r in rows if "channel_mix" in r
        )),
        # Additional paths with the same ordered input slots. Such
        # opportunities may still require a different weight lowering.
        repeated_cg_inputs=dict(Counter(
            r["operation"] for r in rows if r["family"] == "cg" for group in r["shared_pairs"]
            for _ in group[1:]
        )),
    )


def audit_presets(names, probe, forces=False, *, contractions=False):
    presets = {}
    for name in names:
        spec = get_architecture(name)
        row = presets[name] = dict(family=spec.family)
        if spec.family == "wrapper":
            continue
        torch.manual_seed(142)
        np.random.seed(142)
        random.seed(142)
        try:
            model = build(name)
        except ImportError as error:
            row["unavailable"] = str(error)
            continue
        row.update(inspect_model(model))
        fx = None
        if "scripted" in row["force_guards"]:
            params, _ = default_params(name)
            params["e3nn_codegen"] = "fx"
            fx = build(name, build_params=params)
            row["fx_force_guards"] = force_training_guards(fx)
        if forces and row["force_guards"]:
            row["force_capture"] = probe_forces(model, fx)
        if probe and spec.family != "recipe":
            row["basis_reads"] = probe_basis(model, name)
        del model, fx
        if contractions and spec.family != "recipe":
            params, layer_params = default_params(name)
            try:
                bound = build(name, layer_params, dict(params, block_backend="recipe"))
            except ImportError as error:
                row["unavailable"] = str(error)
            else:
                row.update(contraction_counts(bound))
                del bound
        gc.collect()
    return presets


def named_examples(modelhub):
    """Index shipped examples by preset identity, independent of native Core dispatch."""
    named = {k for k in available_architectures() if get_architecture(k).family not in ("recipe", "wrapper")}
    by_architecture, unassigned = defaultdict(list), []
    for stem in sorted(modelhub):
        name = stem.removeprefix("recipe_")
        name = {"newtonnet_repo": "newtonnet", "cace_ethanol": "cace", "grace_fs": "grace",
                "m3gnet_mp": "m3gnet", "mattersim_v1_1m": "mattersim", "mattersim_v1_5m": "mattersim",
                "gemnet_q": "gemnet-q"}.get(name, name)
        try:
            preset = get_architecture(name).name
        except NotImplementedError:
            preset = None
        if preset in named:
            by_architecture[preset].append(stem)
        else:
            unassigned.append(stem)
    return dict(
        by_architecture=dict(sorted(by_architecture.items())),
        without_example=sorted(named - by_architecture.keys()),
        unassigned=unassigned,
    )


def audit_examples(forces=False):
    root = Path(__file__).resolve().parents[2] / "config"
    examples = {}
    modelhub = {}
    for path in sorted((root / "recipes").glob("*.yaml")) + sorted(root.glob("recipe_*.yaml")):
        config = load_recipe(path)
        missing_provider = None
        if path.parent == root:
            ff = config["Modelhub"]["internal_FFs"]["FF01"]
            torch.manual_seed(82)
            params = ff["build_params"]
            try:
                model = build(ff["architecture"], ff.get("layers"), params)
            except ImportError as exc:
                if "XPaiNNEmbedding requires XequiNet" not in str(exc):
                    raise
                # The grammar and FX Core can be inspected without importing
                # this optional provider. Mark pipeline-only probes unavailable.
                missing_provider = str(exc)
                model = build_recipe(dict(params["recipe"], channels=params["dim_embedding"],
                                          num_rbf=params["num_rbf"], cutoff=params["cutoff_sr"]))
            spec = model.recipe_spec
        else:
            spec = config
            model = build_recipe(spec)
        _, programs = check_recipe(spec)
        search = explain_rewrites(model, max_variants=128, algebra=True)
        row = dict(
            ops=sorted({op.kind for p in programs.values() for op in p.ops}),
            **contraction_counts(model),
            greedy=sorted({rule.name for p in programs.values() for rule, _ in greedy(p, True)[1]}),
            explored=sorted({r for alt in search["candidates"] for r in alt["operations"]}),
            variants=len(search["candidates"]),
            truncated=search["truncated"],
        )
        if path.parent == root:
            modelhub[path.stem] = row
            plan = explain_layers(model)
            row.update(
                parameters=sum(p.numel() for p in model.parameters()),
                force_guards=force_training_guards(model),
                cpu_training_options=cpu_training_options(model),
                projections=plan["projections"],
                projection_requires_calibration=plan.get("projection_requires_calibration", ()),
                projection_fields=plan["projection_fields"],
                affine_sums={
                    k: v["affine_sums"] for k, v in model.recipe_plan["blocks"].items() if "affine_sums" in v
                },
            )
            if missing_provider:
                row.update(parameters=None, provider_error=missing_provider)
            if forces:
                row["force_capture"] = ({"error": missing_provider} if missing_provider
                                        else probe_forces(model, None)["default"])
        else:
            examples[path.stem] = row

    from enerzyme.models.mp.recipe.contracts import contract_coverage, grammar_operations

    ops = set().union(*grammar_operations().values())
    rewrites = {rule.name for phase in (*rules.PHASES, rules.ALGEBRA) for rule in phase}
    rows = [*examples.values(), *modelhub.values()]
    return dict(
        examples=examples,
        modelhub=modelhub,
        **named_examples(modelhub),
        grammar_ops=len(ops),
        operator_contracts=contract_coverage(),
        missing_ops=sorted(ops.difference(*(item["ops"] for item in rows))),
        rewrite_rules=len(rewrites),
        unobserved_rules=sorted(rewrites.difference(*(item["explored"] for item in rows))),
    )


def summarize(presets):
    named = {n: r for n, r in presets.items() if r["family"] not in ("recipe", "wrapper")}
    built = {n: r for n, r in named.items() if "core" in r}
    exports = {
        name
        for name, cls in vars(layers).items()
        if isinstance(cls, type) and issubclass(cls, layers.BaseFFLayer) and not name.startswith(("_", "Base"))
    }
    uses = {kind: sum(kind in r["pre"] + r["post"] for r in built.values()) for kind in sorted(exports)}
    matched = [n for n, r in built.items() if r["window"] or r["projections"] or r["pairs"]]
    calibration = [n for n, r in built.items() if r["calibration"]]
    repeated = {}
    for name, row in built.items():
        groups = [
            (field, {f"{path}.weight" for path in paths})
            for field, paths in zip(row["projection_fields"], row["projections"])
        ]
        for group in row.get("basis_reads") or ():
            weights = set(group["weights"])
            if len(weights) > 1 and not any(
                group["field"] == field and weights <= paths for field, paths in groups
            ):
                repeated.setdefault(name, []).append(len(weights))
    return dict(
        registered=len(presets),
        named=len(named),
        built=len(built),
        composable=sum(row["composable"] for row in built.values()),
        recipe_cores=[n for n, r in built.items() if r["recipe"]],
        force_guards=[n for n, r in built.items() if r["force_guards"]],
        layer_matches=matched,
        projection_groups=[n for n, r in built.items() if r["projections"]],
        projection_requires_calibration={
            n: r["projection_requires_calibration"]
            for n, r in built.items()
            if r.get("projection_requires_calibration")
        },
        calibration_candidates=calibration,
        no_layer_candidate=sorted(built.keys() - set(matched) - set(calibration)),
        contraction_probes=sum("contractions" in r for r in built.values()),
        with_contractions=[n for n, r in built.items() if r.get("contractions")],
        contraction_sites=sum(sum(r.get("contractions", {}).values()) for r in built.values()),
        contraction_families=dict(sum((Counter(r.get("contraction_families", {})) for r in built.values()), Counter())),
        coupling_paths=sum(r.get("coupling_paths", 0) for r in built.values()),
        full_channel_products=dict(sum(
            (Counter(r.get("full_channel_products", {})) for r in built.values()), Counter()
        )),
        weighted_projection_groups=dict(sum(
            (Counter(r.get("weighted_projection_groups", {})) for r in built.values()), Counter()
        )),
        repeated_cg_inputs=dict(sum((Counter(r.get("repeated_cg_inputs", {})) for r in built.values()), Counter())),
        basis_probes=sum(row.get("basis_reads") is not None for row in built.values()),
        ungrouped_basis_reads=repeated,
        presets_per_layer=uses,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="enerzyme audit coverage", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--probe-rbf", action="store_true", help="Probe direct basis reads on a six-atom CPU example"
    )
    parser.add_argument(
        "--probe-forces",
        action="store_true",
        help="Record training graphs for guarded presets and Modelhub recipes",
    )
    parser.add_argument(
        "--contractions", action="store_true", help="Also count typed equations in the recipe backend of each preset"
    )
    parser.add_argument("architectures", nargs="*", help="Limit the preset scan to these names or aliases")
    args = parser.parse_args(argv)
    names = sorted({get_architecture(n).name for n in args.architectures}) or available_architectures()
    presets = audit_presets(names, args.probe_rbf, args.probe_forces, contractions=args.contractions)
    report = dict(
        torch=str(torch.__version__),
        summary=summarize(presets),
        presets=presets,
        recipes=audit_examples(args.probe_forces),
    )
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    missing = [name for name, row in presets.items() if "unavailable" in row]
    if missing:
        raise SystemExit(f"Partial report, missing dependencies for {', '.join(missing)}")


if __name__ == "__main__":
    main()
