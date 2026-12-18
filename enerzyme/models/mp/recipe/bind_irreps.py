"""Specialize O(3) message passing from the preset's actual e3nn layouts.

Only the generated standalone template has multiple state slots. Native
execution lends the current flat tensor to a single live subprogram, without
splitting, stacking or converting the representation between interactions.
"""

import math

import torch
from torch import nn

from ...mace.interaction import (
    AgnosticNonlinearInteractionBlock,
    RealAgnosticAttResidualInteractionBlock,
    RealAgnosticInteractionBlock,
    ResidualElementDependentInteractionBlock,
)
from ..block import BlockState, FnBlock
from .bind import _check_paths, _instrumented, _radial_cache
from .ir import check_recipe
from .irreps_templates import lower_products as _lower
from .lower import lower
from .optimize import plan, subprogram
from .rules import matches


def _layout(layer):
    return str(layer.irreps_out.simplify())


def _product(ops, tp, features, *, prefix="", window=False, **options):
    """Emit the same edge product for a merged or path-specific receiver projection."""
    types = list(dict.fromkeys(str(ir) for _, ir in tp.irreps_out))
    name = prefix + "neighbor"
    ops.append([name, "sender", features])
    if not prefix:
        layout = tp.irreps_in2
        kind = "irreps_so3_harmonics" if layout.lmax and layout[1].ir.p == 1 else "irreps_harmonics"
        ops.append(["sh", kind, layout.lmax] if layout.lmax else ["sh", "ones", "rbf"])
    message = prefix + "message"
    target = dict(out=types, **options) if options else types
    ops.append([message, "irreps_tp", name, "sh", prefix + "weights", target])
    if window:
        ops.append([prefix + "windowed", "irreps_scale", message, "window"])
        message = prefix + "windowed"
    ops.append([prefix + "aggregate", "sum_receiver", message])


def _convolution(ops, tp, linear, features):
    _product(ops, tp, features)
    ops.append(["mixed", "irreps_linear", "aggregate", _layout(linear)])


def _body(block, source):
    product = getattr(block, "product", None)
    layer = block.interaction if product is not None else block.module
    prefix = "interaction." if product is not None else "module."
    paths = dict(
        up=prefix + "linear_up", weights=prefix + "conv_tp_weights", message=prefix + "conv_tp", mixed=prefix + "linear"
    )
    ops = []
    selector = isinstance(layer, (RealAgnosticInteractionBlock, AgnosticNonlinearInteractionBlock))
    attention = isinstance(layer, RealAgnosticAttResidualInteractionBlock)
    if attention:
        ops.append(["skip", "irreps_linear", source, dict(out=_layout(layer.skip_linear), allow_missing=True)])
        paths.update(skip=prefix + "skip_linear", down=prefix + "linear_down")
    elif not selector:
        ops.append(["skip", "irreps_fc", source, "attributes", _layout(layer.skip_tp)])
        paths["skip"] = prefix + "skip_tp"

    up = ["up", "irreps_linear", source, _layout(layer.linear_up)]
    if not isinstance(layer, AgnosticNonlinearInteractionBlock):
        ops.append(up)
    if isinstance(layer, ResidualElementDependentInteractionBlock):
        ops.extend(
            [["species", "sender", "attributes"], ["weights", "bilinear", "species", "rbf", layer.conv_tp.weight_numel]]
        )
    else:
        radial = "rbf"
        if attention:
            down = _layout(layer.linear_down)
            ops.extend(
                [
                    ["down", "irreps_linear", source, down],
                    ["scalar_down", "irreps_unpack", "down"],
                    ["left", "sender", "scalar_down"],
                    ["right", "receiver", "scalar_down"],
                    ["pair", "concat", "rbf", "left"],
                    ["augmented", "concat", "pair", "right"],
                ]
            )
            radial = "augmented"
        widths = layer.conv_tp_weights.hs[1:]
        ops.append(["weights", "radial_mlp", radial, dict(widths=widths, style="e3nn")])
    if isinstance(layer, AgnosticNonlinearInteractionBlock):
        ops.append(up)

    _convolution(ops, layer.conv_tp, layer.linear, "up")
    result = "mixed"
    if product is not None or layer.avg_num_neighbors != 1:
        ops.append(["density", "divide", result, layer.avg_num_neighbors])
        result = "density"
    if selector:
        ops.append(["selected", "irreps_fc", result, "attributes", _layout(layer.skip_tp)])
        paths["selected"] = prefix + "skip_tp"
        result = "selected"
    out = _layout(layer.linear)
    if product is not None:
        out = _layout(product.linear)
        order = product.symmetric_contractions.contractions[0].correlation
        ops.extend(
            [
                ["contracted", "irreps_symmetric", result, "attributes", dict(out=out, correlation=order)],
                ["projected", "irreps_linear", "contracted", out],
            ]
        )
        paths.update(
            reshape=prefix + "reshape", contracted="product.symmetric_contractions", projected="product.linear"
        )
        result = "projected"
    if not selector:
        ops.append(["result", "add", result, "skip"])
        result = "result"
    return ops, paths, result, out


def _nequip(block, source):
    conv = block.module
    layer = conv.interaction
    prefix = "module.interaction."
    paths = dict(
        up=prefix + "linear_1",
        scaled=prefix + "neighbor_scale",
        message=prefix + "tp",
        mixed=prefix + "linear_2",
        activated="module.nonlin",
    )
    ops = []
    if layer.sc is not None:
        ops.append(["skip", "irreps_fc", source, "atom_embedding", _layout(layer.sc)])
        paths["skip"] = prefix + "sc"
    ops.extend(
        [
            ["up", "irreps_linear", source, _layout(layer.linear_1)],
            ["scaled", "scale", "up", float(layer.neighbor_scale)],
        ]
    )
    radial = "rbf"
    net = layer.radial_mlp.net
    for i, module in enumerate(net):
        name = "weights" if i == len(net) - 1 else f"radial{i}"
        if isinstance(module, nn.Linear):
            ops.append([name, "linear_no_bias", radial, module.out_features])
        elif isinstance(module, nn.SiLU):
            ops.append([name, "silu", radial])
        else:
            raise ValueError(f"unsupported NequIP radial module {module}")
        paths[name] = prefix + f"radial_mlp.net.{i}"
        radial = name
    _convolution(ops, layer.tp, layer.linear_2, "scaled")
    result = "mixed"
    if layer.sc is not None:
        ops.append(["total", "add", result, "skip"])
        result = "total"
    out = _layout(conv)
    ops.append(["activated", "irreps_gate", result, dict(out=out, **conv.activation_options)])
    if not conv.resnet:
        return ops, paths, "activated", out
    if source == "x":
        ops.append(["previous", "irreps_embed", source, out])
        source = "previous"
    ops.append(["result", "add", source, "activated"])
    return ops, paths, "result", out


def _linear(layer):
    out = _layout(layer)
    missing = any(ir not in layer.irreps_in for _, ir in layer.irreps_out)
    bias = bool(layer.bias.numel())
    return dict(out=out, allow_missing=missing, bias=bias) if missing or bias else out


def _gated(core, block, source):
    """A radial convolution with an independent skip, followed by a packed gate."""
    layer = block.module
    flash = core.architecture == "equflash"
    ops, paths = [], {"skip": "module.skip", "activated": "module.gate"}
    skip = ["skip", "irreps_linear", source, _linear(layer.skip)]
    if flash:
        ops.append(skip)
        paths.update(
            up="module.pre_linear",
            weights="module.conv.weight_nn",
            message="module.conv.tp",
            normalized="module.conv.denominator",
            mixed="module.post_linear",
        )
        radial = dict(widths=layer.conv.weight_nn.hs[1:], style="e3nn", activation=core.radial_activation)
        param = layer.conv.denominator
        divisor = dict(value=float(param.detach()), trainable=param.requires_grad, skip_empty=True)
        normalization = ["normalized", "divide", "aggregate", divisor]
        up, post, tp = layer.pre_linear, layer.post_linear, layer.conv.tp
    else:
        paths.update(up="module.linear_1", weights="module.radial_mlp", message="module.tp", mixed="module.linear_2")
        net = layer.radial_mlp
        radial = dict(widths=[m.weights.shape[-1] for m in net.layers], init_scale=net.init_scale)
        normalization = ["normalized", "scale", "aggregate", layer.inv_sqrt_neighbors]
        up, post, tp = layer.linear_1, layer.linear_2, layer.tp
    ops.extend([["up", "irreps_linear", source, _linear(up)], ["weights", "radial_mlp", "rbf", radial]])
    _product(ops, tp, "up", merge=flash)
    ops.extend([normalization, ["mixed", "irreps_linear", "normalized", _linear(post)]])
    if not flash:
        ops.append(skip)
    ops.append(["total", "add", "mixed", "skip"])
    incoming = "total"
    if not flash and layer.layer_norm is not None:
        ops.append(["balanced", "irreps_rms_norm", incoming, dict(balance="block", centering=False)])
        paths["balanced"] = "module.layer_norm"
        incoming = "balanced"
    out = _layout(layer)
    gate = dict(out=out, **getattr(core, "gate_options", {}))
    ops.append(["activated", "irreps_gate", incoming, gate])
    if not flash or layer.feed_forward is None:
        return ops, paths, "activated", out
    ff = layer.feed_forward
    paths.update(
        ff_up="module.feed_forward.linear_1", ff_gate="module.feed_forward.gate", ff_down="module.feed_forward.linear_2"
    )
    ops.extend(
        [
            ["ff_up", "irreps_linear", "activated", _linear(ff.linear_1)],
            ["ff_gate", "irreps_gate", "ff_up", gate],
            ["ff_down", "irreps_linear", "ff_gate", _linear(ff.linear_2)],
            ["result", "add", "activated", "ff_down"],
        ]
    )
    return ops, paths, "result", out


def _eqnorm(core, block, source):
    """Expose both convolutions, with a separate persistent invariant accumulator."""
    layer = block.module
    ops, paths = [], {}
    first = source == "x"
    if first:
        ops.extend(
            [["species", "irreps_linear", source, _linear(core.embed.projection)], ["base", "irreps_unpack", "species"]]
        )
        source = "species"
    if core.normalization == "degree":
        ops.extend(
            [
                ["ones", "ones", "rbf"],
                ["count", "sum_receiver", "ones"],
                ["safe", "clamp", "count", {"min": 1}],
                ["root", "sqrt", "safe"],
            ]
        )
    out = str(layer.irreps_tensor)
    for prefix, branch in (("", "tensor_conv"), ("scalar_", "scalar_conv")):
        conv = getattr(layer, branch)
        path = f"module.{branch}."
        for name, field in (("up", "linear_1"), ("weights", "fc"), ("message", "tp"), ("mixed", "linear_2")):
            paths[prefix + name] = path + field
        if conv.sc is not None:
            ops.append([prefix + "skip", "irreps_linear", source, _linear(conv.sc)])
            paths[prefix + "skip"] = path + "sc"
        ops.extend(
            [
                [prefix + "up", "irreps_linear", source, _linear(conv.linear_1)],
                [prefix + "weights", "radial_mlp", "rbf", dict(widths=conv.fc.hs[1:], style="e3nn")],
            ]
        )
        _product(ops, conv.tp, prefix + "up", prefix=prefix, window=core.message_envelope, order="input")
        if conv.normalization == "constant":
            kind, divisor = "divide", math.sqrt(conv.avg_num_neighbors)
        else:
            kind, divisor = "normalize_moment", "root"
        ops.extend(
            [
                [prefix + "normalized", kind, prefix + "aggregate", divisor],
                [prefix + "mixed", "irreps_linear", prefix + "normalized", _linear(conv.linear_2)],
            ]
        )
        source = prefix + "mixed"
        if conv.sc is not None:
            ops.extend(
                [
                    [prefix + "total", "add", source, prefix + "skip"],
                    [
                        prefix + "balanced",
                        "irreps_rms_norm",
                        prefix + "total",
                        dict(balance="channel", centering=False),
                    ],
                ]
            )
            paths[prefix + "balanced"] = path + "ln"
            source = prefix + "balanced"
        if not prefix:
            if layer.gate is not None:
                ops.append(["activated", "irreps_gate", source, dict(out=out)])
                paths["activated"] = "module.gate"
                source = "activated"
            hidden = source
    ops.extend(
        [
            ["scalar_value", "irreps_unpack", source],
            ["delta", "silu", "scalar_value"],
            ["accumulated", "add", "base" if first else "scalar_out", "delta"],
        ]
    )
    return ops, paths, hidden, out


def _template(core, cutoff):
    if cutoff is None:
        from ...presets import default_params

        cutoff = default_params(core.architecture)[0]["cutoff_sr"]
    architecture = core.architecture
    nequip = architecture == "nequip"
    body_ordered = architecture in ("mace", "botnet")
    dual = architecture == "eqnorm"
    layers = getattr(core, "output_mode", None) == "layers"
    spec = dict(
        schema=2,
        channels=core.dim_embedding,
        num_rbf=core.num_rbf,
        cutoff=cutoff,
        vectors=False,
        edge_convention=core.requires.edge_convention,
        state={},
        blocks={},
        output_mode="layers" if layers else "feature",
    )
    if nequip:
        spec["embedding_inputs"] = {"atom_embedding": "C"}
    elif dual:
        spec["state"]["scalar_out"] = dict(domain="node", irrep="0e", width=core.num_features)
        if core.message_envelope:
            spec["window_cutoff"], spec["window_exponent"] = core.embed.envelope
    elif architecture == "equflash":
        spec["normalize_harmonics"] = core.normalize_sph
    elif body_ordered:
        spec.update(
            harmonics_sign=-1, element_types=core.max_Za + 1, add_embeddings=["charge_embedding", "spin_embedding"]
        )
    programs = {}
    slots = {}
    source = "x"
    for i, block in enumerate(core.blocks):
        if nequip or body_ordered:
            ops, paths, result, layout = (_nequip if nequip else _body)(block, source)
            inputs = ("atom_embedding" if nequip else "attributes", "_atomic_numbers", source)
        elif dual:
            ops, paths, result, layout = _eqnorm(core, block, source)
            inputs = (source, "scalar_out") if i else ("species", "base")
        else:
            ops, paths, result, layout = _gated(core, block, source)
            inputs = (source,)
        name = f"layer{i}"
        dest = slots.setdefault(layout, f"features{i}")
        spec["state"][dest] = dict(domain="node", irreps=layout)
        returns = {dest: result}
        if layers and layout != str(core.feature_irreps):
            # BOTNet can introduce previously unreachable types. Keep the
            # unpadded tensor for the next interaction and pad only the tap.
            ops.append(["placed", "irreps_embed", result, str(core.feature_irreps)])
            returns["tap"] = "placed"
        if dual:
            returns["scalar_out"] = "accumulated"
        outputs = (result, "accumulated") if dual else (result,)
        programs[name] = (inputs, outputs, paths)
        spec["blocks"][name] = dict(ops=ops, returns=returns)
        source = dest
    if any("tap" in body["returns"] for body in spec["blocks"].values()):
        spec["state"]["tap"] = dict(domain="node", irreps=str(core.feature_irreps))
        for name, body in spec["blocks"].items():
            body["returns"].setdefault("tap", programs[name][1][0])
        source = "tap"
    spec["output_state"] = "scalar_out" if dual else source
    for body in spec["blocks"].values():
        for key in ("x", *spec["state"]):
            body["returns"].setdefault(key, key)
    spec["schedule"] = list(programs)
    return spec, programs


def _extract(program, inputs, outputs):
    program = subprogram(program, outputs, inputs=[k for k in inputs if k in program.ports])
    # Keep native MACE's eager species lookup. Compiled force graphs pass
    # None for the index and use the same dense contraction as the preset.
    for rule, edit in matches(program, True, algebra=True):
        if rule.name == "indexed_contraction":
            return edit.apply(program)
    return program


def bind_irreps(core, cutoff, preset, *, ral=False):
    spec, layers = _template(core, cutoff)
    if ral:
        spec["ral"] = ral
    _, programs = check_recipe(spec)
    bindings, ports, rewrites = {}, {}, []
    metadata = {}
    if core.architecture == "eqnorm":
        seed = subprogram(programs["layer0"], ("species",))
        projection = {"species": "projection"}
        _check_paths(core.embed, projection, "embed")
        core.embed.fn = lower(seed, (), True, bindings=projection)
        metadata["embedding_bindings"] = projection
    for i, (name, (inputs, outputs, paths)) in enumerate(layers.items()):
        block = core.blocks[i]
        if core.architecture == "botnet":
            block = core.blocks[i] = _BodyBlock(block.module, block._fn)
        elif core.architecture in ("eqnorm", "equflash", "nequix"):
            block = core.blocks[i] = _ConvolutionBlock(block.module, block._fn)
            block.architecture = core.architecture
        program, edits = plan(_extract(programs[name], inputs, outputs), True)
        edits += [f"indexed_contraction {op.name}" for op in program.ops if op.kind == "irreps_symmetric_indexed"]
        if ral:
            from .ral import bind as bind_ral

            bind_ral(block, program, paths)
        _check_paths(block, paths, name)
        block.recipe_angular = any(op.kind in ("irreps_harmonics", "irreps_so3_harmonics") for op in program.ops)
        block.fn = _lower(program, inputs, paths)
        bindings[name] = paths
        ports[name] = (inputs, outputs)
        rewrites.extend(f"{name}: {edit}" for edit in edits)
    core.block_recipe = dict(
        preset=preset,
        template=spec,
        schedule=core.schedule.copy(),
        bound_blocks=list(range(len(core.blocks))),
        bindings=bindings,
        rewrites=rewrites,
        irreps_ports=ports,
        **metadata,
    )


def _run(block, ctx, extra, angular, **options):
    if hasattr(block, "ral"):
        options["ral_distance"] = ctx.edge_length()
    if block.recipe_angular:
        options["sh"] = angular
    code = None if torch.compiler.is_compiling() else ctx.cache.get(("recipe_execution", block))
    fn = block.fn if code is None else code.fn
    return fn(block, rbf=ctx.rbf, i=ctx.receiver, j=ctx.sender, n=ctx.num_nodes, extra=extra, **options)


class _ConvolutionBlock(FnBlock):
    def forward(self, state, ctx):
        layer = self.module
        # Native empty-edge paths deliberately disconnect the radial network.
        if not ctx.num_edges:
            return super().forward(state, ctx)
        if self.architecture == "eqnorm":
            tensor, scalar = layer.tensor_conv, layer.scalar_conv
            if _instrumented(layer, tensor, tensor.tp, scalar, scalar.tp):
                return super().forward(state, ctx)
            window = state.aux["envelope"]
            options = {} if window is None else {"window": window.reshape(-1, 1)}
            hidden, value = _run(self, ctx, (state.equi, state.scalar), state.edge, **options)
            return state._replace(scalar=value, equi=hidden)
        if self.architecture == "equflash":
            if (
                _instrumented(layer, layer.conv, layer.conv.tp)
                or (layer.feed_forward is not None and _instrumented(layer.feed_forward))
                or (
                    not torch.compiler.is_compiling()
                    and layer.conv.stream_budget(state.equi, ctx.num_edges) is not None
                )
            ):
                return super().forward(state, ctx)
        elif _instrumented(layer, layer.tp):
            return super().forward(state, ctx)
        (out,) = _run(self, ctx, (state.equi,), state.edge)
        return state._replace(equi=out)


class _BodyBlock(FnBlock):
    def forward(self, state, ctx):
        if _instrumented(self.module, self.module.conv_tp):
            return super().forward(state, ctx)
        (out,) = _run(self, ctx, (state.scalar, ctx.inputs["Za"], state.equi), state.edge)
        return BlockState(scalar=state.scalar, equi=out, edge=state.edge)


def mace_step(block, state, ctx, attrs, angular):
    if _instrumented(block.interaction, block.interaction.conv_tp, block.product):
        return None
    species = None if torch.compiler.is_compiling() else ctx.inputs["Za"]
    (out,) = _run(block, ctx, (attrs, species, state.equi), angular)
    return state._replace(equi=out)


def nequip_step(block, state, ctx):
    layer = block.module.interaction
    # The native empty-edge path leaves the radial weights disconnected.
    if not ctx.num_edges or (not hasattr(block, "ral") and
                             _instrumented(block.module, layer, layer.tp, layer.radial_mlp, layer.radial_mlp.net)):
        return None
    extra = (ctx.inputs["atom_embedding"], None, state.equi)
    (out,) = _run(block, ctx, extra, state.edge, radial_cache=_radial_cache(ctx))
    return BlockState(equi=out, edge=state.edge)
