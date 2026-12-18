"""Opt-in distance-dependent angular resolution for checked edge programs.

Khangeldin, Ignacz and Ghanem, arXiv:2612.19902, sections 3.3–3.4.
This pass changes the model. Run it before (and independently of) the
equivalence-preserving optimization and calibration passes.
"""

from dataclasses import replace

from ..dataflow import Dataflow, Op
from .ir import _positive, _require


PRESETS = {"esen", "nequip", "equflashv2"}


def enabled(options):
    if options is False:
        return False
    _require(
        isinstance(options, dict) and type(options.get("enabled")) is bool,
        "ral requires false or a mapping with explicit boolean enabled",
    )
    return options["enabled"]


def _settings(options, limit, cutoff):
    _require(limit >= 2, "ral keeps degrees 0 and 1 intact and needs lmax >= 2")
    radii = options.get("radii")
    _require(
        isinstance(radii, list) and len(radii) == limit - 1 and all(_positive(r) and r <= cutoff for r in radii),
        f"ral.radii needs {limit-1} positive radii for degrees 2..{limit} within cutoff {cutoff}",
    )
    mode = options.get("mode", "gated")
    _require(mode in ("gated", "bands"), "ral.mode must be gated or bands")
    fields = {"enabled", "radii", "mode", "reflection_symmetric"}
    settings = dict(radii=radii, mode=mode, reflection_symmetric=options.get("reflection_symmetric", False))
    _require(type(settings["reflection_symmetric"]) is bool, "ral.reflection_symmetric must be boolean")
    if mode == "gated":
        fields |= {"widths", "learnable"}
        widths = options.get("widths", [min(r, 2.0) for r in radii])
        _require(
            isinstance(widths, list) and len(widths) == len(radii) and all(map(_positive, widths)),
            "ral.widths needs one positive transition width per radius",
        )
        learnable = options.get("learnable", False)
        _require(type(learnable) is bool, "ral.learnable must be boolean")
        settings.update(widths=widths, learnable=learnable)
    else:
        fields |= {"experts", "transition_width", "sparse"}
        experts = options.get("experts", [k for k in (1, 2, 4) if k < limit] + [limit])
        _require(
            isinstance(experts, list)
            and len(experts) >= 2
            and all(type(k) is int for k in experts)
            and experts == sorted(set(experts))
            and experts[0] == 1
            and experts[-1] == limit,
            f"ral.experts must increase strictly from 1 to {limit}",
        )
        width = options.get("transition_width", 0.15)
        boundaries = [radii[k - 1] for k in experts[:-1]]
        _require(
            _positive(width)
            and width <= boundaries[-1]
            and all(a >= b + width for a, b in zip(boundaries, boundaries[1:])),
            "ral band boundaries must decrease with non-overlapping positive transition widths",
        )
        sparse = options.get("sparse", True)
        _require(type(sparse) is bool, "ral.sparse must be boolean")
        settings.update(experts=experts, transition_width=width, sparse=sparse)
    _require(not options.keys() - fields, f"invalid ral fields for {mode}: {options.keys() - fields}")
    return settings


def _sphere(program, maps, options, cutoff):
    # Only consume a private, degree-diagonal eSEN message. In particular an
    # S2 grid nonlinearity can feed removed degrees back into retained ones.
    flow = Dataflow(program.ops, program.returns)
    first, second = maps
    gate = flow.private(second.inputs[0], "sphere_gate")
    modulate = flow.private(first.inputs[0], "so2_modulate")
    rotate = modulate and flow.private(modulate.inputs[0], "rotate")
    _require(
        gate
        and rotate
        and gate.inputs == first.outputs
        and len(second.outputs) == 1
        and all(flow.private(name) is first for name in first.outputs)
        and not any("scalar_gain" in op.literal for op in (first, second)),
        "ral requires the eSEN rotate/modulate, two SO(2) maps and a private sphere_gate",
    )
    taper = next((op for op in program.ops if op.kind == "head_mul" and op.inputs == ("window", second.name)), None)
    tail = taper or second
    end = next(
        (op for op in program.ops if op.kind in ("rotate_inv", "rotate_transpose") and op.inputs == (tail.name,)), None
    )
    _require(
        end and flow.private(second.name) and flow.private(tail.name),
        "ral needs an unshared inverse rotation after the SO(2) maps",
    )
    remove = {op.name for op in (rotate, modulate, first, gate, second, tail)}
    inputs = (rotate.inputs[0], modulate.inputs[1]) + (("window",) if taper else ())
    info = dict(
        settings=_settings(options, program.sphere.lmax, cutoff),
        first=first.name,
        second=second.name,
        gate=gate.name,
        hidden=first.literal["width"],
        width=second.literal["width"],
        transpose=end.kind == "rotate_transpose",
    )
    message = Op(end.outputs, "ral_so2", inputs, info)
    return replace(program, ops=[message if op is end else op for op in program.ops if op.name not in remove])


def transform(programs, options, cutoff):
    """Specialize one supported message per block, leaving the embedding and node maps intact."""
    result = {}
    for name, program in programs.items():
        flow = Dataflow(program.ops)
        maps = [op for op in program.ops if op.kind == "so2_linear"]
        products = [
            op
            for op in program.ops
            if op.kind in ("irreps_tp", "irreps_channelwise")
            and flow.producer(op.inputs[1], "irreps_harmonics", "irreps_so3_harmonics")
        ]
        if not (maps or products):
            result[name] = program
            continue
        _require(
            "ral" not in program.ports and program.cutoff is None,
            "ral reserves the name ral and needs the main edge graph",
        )
        if len(maps) == 2 and not products:
            result[name] = _sphere(program, maps, options, cutoff)
        else:
            _require(not maps and len(products) == 1, "ral expects one angular convolution per block")
            (op,) = products
            limit = flow.producer(op.inputs[1]).literal
            settings = _settings(options, limit, cutoff)
            _require(not settings["reflection_symmetric"], "ral.reflection_symmetric requires eSEN")
            _require(op.kind == "irreps_tp" or op.literal["mode"] == "uvu", "ral requires a uvu edge product")
            info = dict(settings=settings, product=op.kind, options=op.literal)
            message = replace(op, kind="ral_product", literal=info)
            result[name] = replace(program, ops=[message if item is op else item for item in program.ops])
    _require(any(result[k] is not p for k, p in programs.items()), "ral found no compatible edge messages")
    return result


def _resolution(op, sphere, get):
    from ..equivariant.ral import ProductResolution, SO2Resolution

    info = op.literal
    if op.kind == "ral_product":
        return ProductResolution(info["settings"], get(op.name))
    return SO2Resolution(
        info["settings"], sphere, info["hidden"], info["width"], get(info["first"]), get(info["second"])
    )


def bind(block, program, paths):
    """The live block owns the radii, even when a different FX plan is replayed."""
    for op in program.ops:
        if op.kind in ("ral_so2", "ral_product"):
            block.ral = _resolution(op, program.sphere, lambda label: block.get_submodule(paths[label]))
            paths["ral"] = "ral"


def emit(graph, module, modules, op, inputs, args, sphere, distance, wigner, inverse):
    """Retain the original layer names so that experts share the live parameters."""
    info = op.literal
    if op.kind == "ral_product":
        from e3nn import o3
        from ..._e3nn_codegen import traceable_e3nn_kernels
        from .irreps import _flatten, _layout, edge_product

        def product():
            left, right = map(_layout, args[:2])
            options = info["options"]
            target = o3.Irreps(options["out"] if isinstance(options, dict) else options)
            with traceable_e3nn_kernels():
                return edge_product(info["product"], left, right, target, options)

        layers = (module(product, attribute=True),)
        values = tuple(_flatten(graph, x, p) for x, p in zip(inputs, args))
    else:
        from ..equivariant.so2.program import OrderLinear
        from ..equivariant.s2grid import SphericalGate

        lmax, mmax, hidden = sphere.lmax, sphere.mmax, info["hidden"]
        first = module(
            lambda: OrderLinear(args[0].width, hidden, lmax, mmax, lmax * hidden), name=info["first"], attribute=True
        )
        gate = module(lambda: SphericalGate(lmax, mmax, use_m_primary=True), name=info["gate"], attribute=True)
        second = module(lambda: OrderLinear(hidden, info["width"], lmax, mmax), name=info["second"], attribute=True)
        layers = first, gate, second
        if info["transpose"]:
            inverse = graph.call_method("transpose", (wigner, 1, 2))
        values = (*inputs[:2], wigner, inverse, *inputs[2:])

    return module(
        lambda: _resolution(op, sphere, lambda label: getattr(modules, "op_" + label)),
        distance,
        layers,
        *values,
        name="ral",
    )


def _router(block):
    if hasattr(block, "ral"):
        return block.ral
    return getattr(getattr(block, "fn", None), "op_ral", None)


def finalize(core):
    """Expose the training gates only for the explicit radius-learning stage."""
    steps = tuple(i for i in core.schedule if (router := _router(core.blocks[i])) is not None and router.learnable)
    if steps:
        _require(
            len({_router(core.blocks[i]).limit for i in steps}) == 1,
            "ral penalty needs the same degrees in each interaction",
        )
        core._ral_steps = steps
        core._output_fields.add("ral_gates")
        core._relevant_fields.add("ral_gates")
        core._name_mapping["ral_gates"] = "ral_gates"


def mean_gates(core, distance):
    # Recompute these small scalar masks instead of keeping activations on
    # modules across batches. Repeated calls to a tied block count separately.
    gates = [_router(core.blocks[i]).gates(distance) for i in core._ral_steps]
    return sum(gates) / len(gates)


def band_options(core, *, experts=None, transition_width=0.15, sparse=True):
    """Derive an explicit Band-MoE configuration from a trained gated Core.

    Average actual (possibly checkpoint-restored) radii over scheduled calls.
    Keep the degree labels intact and reject crossing band boundaries.
    """
    import torch

    spec = getattr(core, "block_recipe", {}).get("template", getattr(core, "recipe_spec", {}))
    source = spec.get("ral", False)
    _require(enabled(source) and source.get("mode", "gated") == "gated", "expected a gated ral model")
    routers = [_router(core.blocks[i]) for i in core.schedule]
    radii = torch.stack([r.radii.detach().double() for r in routers if r is not None]).mean(0).tolist()
    options = dict(
        enabled=True,
        mode="bands",
        radii=radii,
        transition_width=transition_width,
        sparse=sparse,
        reflection_symmetric=source.get("reflection_symmetric", False),
    )
    if experts is not None:
        options["experts"] = experts
    _settings(options, len(radii) + 1, spec["cutoff"])
    return options


def transfer_ral_weights(source, target):
    """Copy a matching backbone while keeping the target's explicit RAL settings."""
    from ..equivariant.ral import Resolution

    def router_keys(model):
        return tuple(path + "." for path, module in model.named_modules() if isinstance(module, Resolution))

    old, new = router_keys(source), router_keys(target)
    _require(new, "target must explicitly enable ral")
    state = {k: v for k, v in source.state_dict().items() if not k.startswith(old)}
    state.update({k: v for k, v in target.state_dict().items() if k.startswith(new)})
    target.load_state_dict(state, strict=True)
