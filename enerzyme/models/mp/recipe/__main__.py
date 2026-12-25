"""Check a standalone recipe or Modelhub pipeline and print its execution plan."""

import argparse
import json

import yaml

from . import build_recipe, explain_continuity, explain_contractions, explain_rewrites
from .ir import load_model_document
from .preservation import analyze_rewrites, require_rewrites
from .derivatives import require_gradient_consistency
from .symmetry import ACTIONS, GROUPS, analyze_symmetry, require_symmetry
from ..fusion_cost import DEFAULT_MAX_VARIANTS, SEARCH_STRATEGIES


def _build_pipeline(entry, args):
    from ...pipeline import build_model

    if entry["architecture"] != "recipe":
        if args.reference or args.no_edge_fusion or args.cartesian or args.modelhub:
            raise ValueError("for named architectures set block_backend and fuse_layers in build_params")
        return build_model(entry["architecture"], entry.get("layers"), entry.get("build_params"), verbose=0)

    params = entry["build_params"]
    layers = entry.get("layers")
    overrides = {}
    if args.reference:
        overrides["optimize"] = False
    if args.no_edge_fusion:
        overrides["fuse_edges"] = False
    if args.cartesian:
        overrides["use_cartesian"] = True
    # Explicit Core parameters take precedence over build_params.
    params.update(overrides)
    for layer in layers or ():
        if layer["name"] == "Core" and overrides:
            layer["params"] = {**layer.get("params", {}), **overrides}
    return build_model("recipe", layers, params, verbose=0)


def _named_plan(core, entry, ff_id):
    from ..fusion import explain_layers

    binding = getattr(core, "block_recipe", None)
    plan = getattr(core, "layer_plan", None)
    return dict(
        ff=ff_id,
        architecture=entry["architecture"],
        block_backend="recipe" if binding is not None else "native",
        schedule=getattr(core, "schedule", None),
        rewrites=binding.get("rewrites", []) if binding is not None else [],
        layer_fusion="off" if plan is None else ("static" if plan.policy is None else "policy"),
        layer_candidates=explain_layers(core),
    )


def _trajectory_report(core, args, options):
    import numpy as np
    import torch
    from .contacts import calibrate_continuity

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("expected a PyTorch state dictionary")
    weights = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    try:
        core.double().load_state_dict(weights, strict=True)
    except RuntimeError as error:
        raise ValueError(f"checkpoint does not match the pipeline: {error}") from error
    scale = args.energy_scale or "1"
    if scale == "std":
        if "std" not in checkpoint:
            raise ValueError("--energy-scale std requires a checkpoint with std")
        scale = checkpoint["std"]
    with np.load(args.trajectory, allow_pickle=False) as data:
        required = {"R", "z"}
        if args.energy_balance:
            required.update({"U", "K"})
        if not required.issubset(data.files):
            raise ValueError(f"missing trajectory fields: {sorted(required-set(data.files))}")
        total = data["U"] + data["K"] if args.energy_balance else None
        return calibrate_continuity(
            core,
            data["R"],
            atomic_numbers=data["z"],
            cell=data.get("cell"),
            hoh_o_mask=data.get("hoh_o_mask"),
            cutoff=args.probe_cutoff,
            energy_scale=float(scale),
            total_energy=total,
            energy_tolerance=args.energy_tolerance,
            force_tolerance=args.force_tolerance,
            **options,
        )


def _continuity_report(spec, entry, args):
    if entry is None and getattr(args, "ff", None):
        raise ValueError("--ff requires a Modelhub document")
    order = 1 if args.continuity_order is None else args.continuity_order
    options = dict(
        order=order,
        max_neighbors=args.max_neighbors,
        external_cutoff=getattr(args, "external_cutoff", None),
        suggest=getattr(args, "suggest", False),
    )
    if getattr(args, "trajectory", None):
        if entry is None:
            raise ValueError("--trajectory needs a complete Modelhub pipeline")
        return _trajectory_report(_build_pipeline(entry, args), args, options)
    if entry is None:
        return explain_continuity(spec, **options)
    try:
        core = _build_pipeline(entry, args)
    except ImportError as error:
        # Still inspect an inline program if an optional embedding is unavailable.
        if entry["architecture"] != "recipe":
            raise ValueError(str(error)) from error
        from ...presets.recipe import resolve_recipe

        params = entry["build_params"].copy()
        for layer in entry.get("layers") or ():
            if layer["name"] == "Core":
                params.update(layer.get("params", {}))
        keys = ("dim_embedding", "num_rbf", "cutoff_sr", "recipe", "shallow_ensemble_size")
        source = resolve_recipe(**{k: params[k] for k in keys if k in params})
        report = explain_continuity(source, **options)
        report.update(source="recipe_only", unavailable_pipeline=str(error))
        if "design" in report:
            report["design"]["candidate"] = None
        if report["status"] == "guarded":
            report["status"] = "unknown"
        return report
    return explain_continuity(core, **options)


def _add_continuity_arguments(parser):
    parser.add_argument(
        "--continuity", action="store_true", help="audit topology changes on the source recipe"
    )
    parser.add_argument(
        "--continuity-order",
        type=int,
        choices=(0, 1, 2),
        help="test energy (0), force (1, default) or Hessian (2) continuity",
    )
    parser.add_argument("--max-neighbors", type=int, help="external graph builder's hard neighbor cap")
    parser.add_argument("--external-cutoff", type=float, help="actual radius of a supplied edge_set=lr list")
    parser.add_argument("--suggest", action="store_true", help="explain design changes without applying them")
    parser.add_argument("--trajectory", help="NPZ with unwrapped R, z and optional fixed periodic cell")
    parser.add_argument("--checkpoint", help="matching PyTorch weights for --trajectory")
    parser.add_argument("--probe-cutoff", type=float, help="choose one reported atomic boundary")
    parser.add_argument("--energy-scale", help="scale E and Fa by this factor or by checkpoint std")
    parser.add_argument(
        "--energy-balance", action="store_true", help="compare accumulated jumps to U+K from the same model"
    )
    parser.add_argument("--energy-tolerance", type=float, help="absolute tolerance on the fine work residual")
    parser.add_argument(
        "--force-tolerance", type=float, help="absolute tolerance on the fine force component difference"
    )


def _validate_continuity_options(parser, args):
    if bool(args.trajectory) != bool(args.checkpoint):
        parser.error("--trajectory and --checkpoint must be supplied together")
    if not args.trajectory and (
        args.energy_balance
        or any(
            v is not None
            for v in (args.energy_scale, args.probe_cutoff, args.energy_tolerance, args.force_tolerance)
        )
    ):
        parser.error("trajectory options require --trajectory")
    if args.continuity and (args.modelhub or args.variants or args.contractions):
        parser.error("--continuity requires separate JSON output")
    if not args.continuity and (
        args.suggest or args.trajectory or args.continuity_order is not None or args.max_neighbors is not None
        or args.external_cutoff is not None
    ):
        parser.error("topology options require --continuity")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="standalone YAML or JSON recipe, or a Modelhub pipeline")
    parser.add_argument("--ff", help="Modelhub force field ID (default FF01)")
    parser.add_argument("--reference", action="store_true", help="disable graph rewrites and radial caching")
    parser.add_argument(
        "--no-edge-fusion",
        action="store_true",
        help="disable species, gated reduction and spherical message fusion",
    )
    _add_continuity_arguments(parser)
    parser.add_argument("--cartesian", action="store_true", help="use Cartesian Wigner polynomials at low degrees")
    parser.add_argument("--modelhub", action="store_true", help="emit a Modelhub YAML fragment")
    parser.add_argument("--algebra", action="store_true", help="search transport, irreps and SO(2) identities")
    parser.add_argument("--search-strategy", choices=SEARCH_STRATEGIES,
                        help="candidate order (coverage with --algebra, otherwise breadth_first)")
    parser.add_argument(
        "--variants", action="store_true", help="show alternative recipe graphs without timing them"
    )
    parser.add_argument(
        "--max-variants", type=int, default=DEFAULT_MAX_VARIANTS, help="maximum candidates excluding the reference"
    )
    parser.add_argument("--contractions", action="store_true", help="show typed index equations and row maps")
    parser.add_argument("--verify-rewrites", action="store_true",
                        help="check static IR equivalence or annotate each candidate with --variants")
    parser.add_argument("--require-rewrites", action="store_true",
                        help="require equivalence of every static recipe block to its source")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--symmetry", action="store_true", help="inspect the source recipe Core without building it")
    scope.add_argument("--model-symmetry", action="store_true",
                       help="build a Modelhub force field and check its energy and force paths")
    parser.add_argument("--eval", action="store_true", help="inspect --model-symmetry in evaluation mode")
    parser.add_argument("--stress", action="store_true",
                        help="also check derived single-cell calibration stress with --model-symmetry")
    parser.add_argument("--assume-spherical-activation", action="store_true",
                        help="assume only unresolved actions of complete spherical activations")
    parser.add_argument("--bound-spherical-products", action="store_true",
                        help="bound the isolated bilinear products of stored spherical tables with --model-symmetry")
    parser.add_argument("--spherical-radius", type=float,
                        help="bound stored spherical SiLU paths on a coefficient ball (requires python-flint)")
    parser.add_argument("--frame-min-length", type=float,
                        help="bound local Wigner errors on smooth charts above this input length")
    parser.add_argument("--require-symmetry", action="append", choices=(*ACTIONS, *GROUPS, "gauge"),
                        help="require an action or group under the selected assumptions, repeatable (default Core)")
    parser.add_argument("--symmetry-output", help="apply --require-symmetry to just this output")
    parser.add_argument("--require-gradient-consistency", action="store_true",
                        help="require the source coordinate AD to differentiate the final energy on a smooth branch")
    args = parser.parse_args(argv)
    symmetry = args.symmetry or args.model_symmetry or args.require_symmetry or args.assume_spherical_activation
    verify = args.verify_rewrites or args.require_rewrites
    if args.continuity and (symmetry or verify):
        parser.error("--continuity requires separate JSON output")
    if verify and (args.contractions or args.modelhub or (symmetry and not args.model_symmetry)):
        parser.error("combine rewrite validation with --model-symmetry, --variants or the static plan")
    if args.require_rewrites and args.variants:
        parser.error("--require-rewrites applies to the static plan. Use --variants --verify-rewrites for candidates")
    if args.eval and not args.model_symmetry:
        parser.error("--eval requires --model-symmetry")
    if args.require_gradient_consistency and not args.model_symmetry:
        parser.error("--require-gradient-consistency requires --model-symmetry")
    if args.stress and not args.model_symmetry:
        parser.error("--stress requires --model-symmetry")
    if args.bound_spherical_products and not args.model_symmetry:
        parser.error("--bound-spherical-products requires --model-symmetry")
    if args.spherical_radius is not None and not args.model_symmetry:
        parser.error("--spherical-radius requires --model-symmetry")
    if args.frame_min_length is not None and not args.model_symmetry:
        parser.error("--frame-min-length requires --model-symmetry")
    if args.symmetry_output is not None and not args.require_symmetry:
        parser.error("--symmetry-output requires --require-symmetry")
    if symmetry and (args.contractions or args.variants or args.modelhub or args.reference
                     or args.no_edge_fusion or args.cartesian):
        parser.error("symmetry checks apply to the recipe source and require separate JSON output")
    if args.contractions and (args.modelhub or args.variants or args.reference):
        parser.error("--contractions requires an optimized plan and separate JSON output")
    if args.variants and (args.modelhub or args.reference):
        parser.error("--variants requires an optimized plan and JSON output")
    if args.algebra and not args.variants:
        parser.error("--algebra requires --variants")
    if args.search_strategy and not args.variants:
        parser.error("--search-strategy requires --variants")
    _validate_continuity_options(parser, args)
    try:
        if args.continuity:
            report = _continuity_report(*load_model_document(args.path, args.ff or "FF01"), args)
            print(json.dumps(report, indent=2, allow_nan=False))
            return
        spec, entry = load_model_document(args.path, args.ff or "FF01")
        if entry is None and args.ff:
            parser.error("--ff requires a Modelhub document")
        if symmetry:
            if args.model_symmetry:
                if entry is None:
                    parser.error("--model-symmetry needs a Modelhub document with a layer stack")
                spec = _build_pipeline(entry, args)
                if args.eval:
                    spec.eval()
            elif entry is not None and entry["architecture"] != "recipe":
                parser.error("use --model-symmetry for a named model or export its recipe first")
            report = analyze_symmetry(spec, ff_id=args.ff or "FF01", stress=args.stress,
                                      assume_spherical_activation=args.assume_spherical_activation,
                                      bound_spherical_products=args.bound_spherical_products,
                                      spherical_radius=args.spherical_radius, frame_min_length=args.frame_min_length)
            if verify:
                report["preservation"] = analyze_rewrites(spec)
            print(json.dumps(report, indent=2))
            if args.require_rewrites:
                require_rewrites(report["preservation"])
            if args.require_symmetry:
                require_symmetry(report, *args.require_symmetry, output=args.symmetry_output)
            if args.require_gradient_consistency:
                require_gradient_consistency(report)
            return
        if entry is None:
            core = build_recipe(
                spec, optimize=not args.reference, fuse_edges=not args.no_edge_fusion, use_cartesian=args.cartesian
            )
        else:
            core = _build_pipeline(entry, args)
            if entry["architecture"] != "recipe":
                if not (args.variants or args.contractions or verify):
                    print(json.dumps(_named_plan(core, entry, args.ff or "FF01"), indent=2))
                    return
                if not hasattr(core, "block_recipe"):
                    parser.error("inspection needs block_backend: recipe in build_params or Core.params")
        if args.contractions:
            print(json.dumps(explain_contractions(core), indent=2))
            return
        if args.variants:
            search = explain_rewrites(
                core, max_variants=args.max_variants, algebra=args.algebra, search_strategy=args.search_strategy,
                verify=verify,
            )
            print(json.dumps(search, indent=2))
            return
        if verify:
            report = analyze_rewrites(core)
            print(json.dumps(report, indent=2))
            if args.require_rewrites:
                require_rewrites(report)
            return
    except (OSError, ValueError, TypeError, NotImplementedError, yaml.YAMLError) as error:
        parser.error(f"{args.path} — {error}" if symmetry else str(error))
    if args.modelhub and entry is None:
        params = dict(
            dim_embedding=spec["channels"],
            num_rbf=spec["num_rbf"],
            max_Za=94,
            cutoff_sr=spec["cutoff"],
            optimize=not args.reference,
            fuse_edges=core.recipe_plan["fuse_edges"],
            use_cartesian=args.cartesian,
            recipe=spec,
        )
        entry = dict(
            architecture="recipe", active=True, suffix=None, build_params=params, loss={"mse": {"E": 1, "Fa": 1}}
        )
        if (
            "readout" in spec
            or spec.get("embedding_inputs")
            or spec.get("radial_inputs")
            or spec.get("triplets", {}).get("basis", {}).get("kind") == "zonal"
        ):
            from ...presets.recipe import default_layers

            try:
                entry["layers"] = default_layers(spec)
            except ValueError as error:
                parser.error(str(error))
    if args.modelhub:
        print(yaml.safe_dump({"Modelhub": {"internal_FFs": {args.ff or "FF01": entry}}}, sort_keys=False), end="")
    else:
        print(json.dumps({"recipe": core.recipe_spec, "plan": core.recipe_plan}, indent=2))


if __name__ == "__main__":
    main()
