"""Lower edge-frame programs against the native convolution, attention and grid weights."""

import torch

from ..block import FnBlock
from ..equivariant import SO3_Embedding
from ..equivariant.so2.program import OrderLayout, apply_orders
from ..equivariant.so2.radial import gather_degree_rotate
from ..equivariant.sph.linear import degree_linear
from ..message.receiver_tiles import use_receiver_tiles
from ..message.so2 import smooth_window
from ..ops import batch_size_from_counts
from .bind import _fn, _instrumented, _radial_cache, bind_interactions
from .lower import lower
from .lower_v2 import _with_local_degrees
from .rotary import _OrderModulation
from .so2_templates import make_template


def _grid(matrix, values, order, axis):
    # Permute the small quadrature matrix, never the edge x channel tensor.
    if order is not None:
        matrix = matrix.index_select(axis, order.to(matrix.device))
    return torch.einsum("ij,njc->nic", matrix.to(values), values)


def _gate(layer, x, scalars, order):
    # The eSEN gate owns degree-major indices for the nonscalar rows.
    if order is None:
        return layer(scalars, x)
    gates = layer.gate_act(scalars).unflatten(-1, (layer.lmax, x.shape[-1]))
    rows = layer.expand_index.index_select(0, order[1:] - 1)
    return torch.cat((layer.scalar_act(x[:, :1]), x[:, 1:] * gates.index_select(1, rows)), dim=1)


def _score(weight, value):
    return torch.einsum("ehd,hd->eh", value.unflatten(-1, weight.shape), weight)


def emit_module(graph, op, layer, nodes, owner):
    """Adapt differing native call signatures at lowering time."""
    call = graph.call_function
    if op.kind == "so3_linear":
        parameters = tuple(call(getattr, (layer, key)) for key in ("weight", "expand_index", "bias"))
        return call(degree_linear, (*nodes, *parameters))
    if op.kind == "so2_linear":
        return call(apply_orders, (layer, *nodes))
    if op.kind == "head_score":
        return call(_score, (layer, *nodes))
    grid = op.kind in ("s2_grid", "s2_project")
    if grid or op.kind == "sphere_gate":
        local = op.literal["local"] if grid else op.literal
        order = call(getattr, (call(getattr, (owner, "layout")), "order_index")) if local else None
        if grid:
            forward = op.kind == "s2_grid"
            matrix = call(getattr, (layer, "to_grid_mat" if forward else "from_grid_mat"))
            return call(_grid, (matrix, *nodes, order, int(forward)))
        return call(_gate, (layer, *nodes, order))
    return None


def _multiply(x, radial, index):
    return x.to(radial.dtype) * radial.index_select(1, index)


def emit_gate(graph, op, inputs, native, owner, wigner, i, j, sphere):
    """Both the compact radial MLP and expansion indices are owned by the attention layer."""
    x, weights = inputs
    options = op.literal
    name = op.name if op.kind == "degree_gate" else options["gate" if op.kind == "gather_degree_rotate" else "name"]
    index = native(name)
    radial = graph.call_method("unflatten", (weights, -1, (sphere.lmax + 1, -1)))
    if op.kind == "gather_degree_rotate":
        rows = tuple(j if k == "sender" else i for k in options["endpoints"])
        return graph.call_function(gather_degree_rotate, (x, radial, wigner, index, *rows))
    if op.kind == "local_degree_gate":
        index = graph.call_function(getattr, (owner, "local_degrees"))
    return graph.call_function(_multiply, (x, radial, index))


def validate_masked_seed(embed):
    # The node seed is outside the bound interaction stack. Only the known
    # degree reducers forward the masked sum while preserving physical gathers.
    from ...equiformer_v2.input_block import EdgeDegreeEmbedding as Degree
    from ...equiformer_v3.input_block import EdgeDegreeEmbedding as Fused
    from ...esen.native.interaction import EdgeDegreeEmbedding as Smooth
    from ..aggregate import Aggregate
    from ..fusion import _plain
    from ..message.so2 import ChannelEmbed, FusedChannelEmbed, SmoothChannelEmbed

    expected = {ChannelEmbed: Degree, FusedChannelEmbed: Fused, SmoothChannelEmbed: Smooth}
    if type(embed) is ChannelEmbed and embed.degree is None and _plain(embed):
        return
    if (type(embed) not in expected or not _plain(embed)
            or type(embed.degree) is not expected[type(embed)] or not _plain(embed.degree)
            or type(embed.degree.aggregate) is not Aggregate or embed.degree.aggregate.mode not in ("sum", "mean")
            or not _plain(embed.degree.aggregate, "reduce", "normalizer", "reduce_with_normalizer", "apply_normalizer")):
        raise ValueError("Masked receiver replay requires a verified spherical embedding.")


def lower_receiver_block(program, inputs, paths):
    # Fused gates and scores still read the original bound layers.
    live = {k for op in program.ops for k in op.outputs}
    for op in program.ops:
        if op.kind == "gather_degree_rotate":
            live.add(op.literal["gate"])
        elif op.kind in ("activation_head_score", "local_degree_gate"):
            live.add(op.literal["name"])
    subset = {k: path for k, path in paths.items() if k in live}
    return lower_block(program, inputs, subset, separate_receiver=True)


def lower_block(program, inputs, paths, *, separate_receiver=False):
    if any(op.kind == "s2_grid" and "projector" in op.literal for op in program.ops):
        # Two calls to the same native grid now share one projection.
        paths = {key: path for key, path in paths.items() if key != "incoming"}
    return lower(program, inputs, True, bindings=paths, functional_activations=True,
                 emit_bound_module=emit_module, separate_receiver=separate_receiver)


def bind(core, cutoff, name):
    spec, seed, paths, ports = make_template(core, cutoff)

    def prepare(current, program, local):
        layer = current.module
        if isinstance(current, FnBlock):
            current = _SphereStep(layer, current._fn)
        current.architecture = core.architecture
        sphere = program.sphere
        if core.architecture != "equiformer_v3":
            current.layout = OrderLayout(sphere.lmax, sphere.mmax)
        current.envelope = "window_exponent" in spec
        current.endpoints = any(op.kind == "species" for op in program.ops)
        for op in program.ops:
            if op.kind == "so2_modulate":
                current.modulation = _OrderModulation(sphere, op.literal)
                local[op.name] = "modulation"
            if op.kind == "degree_gate":
                _with_local_degrees(current, sphere)
        return current

    bindings = {key: {k: "module." + path for k, path in paths.items()} for key in ports}
    head = {"norm": "norm"} if core.head.norm is not None else {}
    bind_interactions(core, name, spec, ports, bindings, seed=seed, head=head, prepare=prepare)
    if "drop_path" in paths.values():
        core._match_training_dropout = True
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True


def _orders(block, state, ctx):
    # Wigner rows are shared by every layer of the same degree/order.
    layout = block.layout

    def prepare():
        rotation = state.aux["rotation"][0]
        return rotation.matrix(layout.lmax, layout.mmax).index_select(1, layout.order_index)

    return ctx.cached(("order_rotation", layout.lmax, layout.mmax), prepare)


def _native(module, ctx):
    if not ctx.num_edges or torch.is_autocast_enabled(ctx.rbf.device.type):
        return True
    return _instrumented(*module.modules())


def _wrapped(state, value):
    x = state.equi
    result = SO3_Embedding(0, x.lmax_list.copy(), x.num_channels, x.device, x.dtype)
    result.set_embedding(value)
    return state.with_equi(result)


def channel_step(block, state, ctx):
    layer = block.module
    if _native(layer, ctx) or (not torch.compiler.is_compiling() and use_receiver_tiles(layer.message_block, ctx.rbf)):
        return None
    wigner = _orders(block, state, ctx)
    z = state.aux["Za"]
    (value,) = _fn(block, ctx)(
        block,
        rbf=ctx.rbf,
        extra=(state.equi.embedding,),
        j=ctx.sender,
        i=ctx.receiver,
        n=ctx.num_nodes,
        source_z=z[ctx.sender],
        target_z=z[ctx.receiver],
        wigner=wigner,
        radial_cache=_radial_cache(ctx),
    )
    return _wrapped(state, value)


def _inverse(block, state, ctx, wigner):
    layout = block.layout
    if layout.lmax == layout.mmax:
        return wigner.transpose(1, 2)

    def prepare():
        rotation = state.aux["rotation"][0]
        return rotation.inverse_matrix(layout.lmax, layout.mmax).index_select(2, layout.order_index)

    return ctx.cached(("order_inverse", layout.lmax, layout.mmax), prepare)


class _SphereStep(FnBlock):
    def forward(self, state, ctx):
        layer, aux = self.module, state.aux
        if _native(layer, ctx):
            return super().forward(state, ctx)
        args = {}
        if self.architecture == "esen":
            wigner = _orders(self, state, ctx)
            extra = state.equi, aux["radial"]
            if self.envelope:
                args["window"] = smooth_window(layer.edge_wise, aux)
            if self.layout.lmax == self.layout.mmax:
                args["inverse"] = wigner.transpose(1, 2)
        elif not torch.compiler.is_compiling() and use_receiver_tiles(layer.ga, ctx.rbf):
            return super().forward(state, ctx)
        elif self.architecture == "equiformer_v2":
            wigner = _orders(self, state, ctx)
            args["inverse"] = _inverse(self, state, ctx, wigner)
            args["rbf"] = ctx.rbf
            extra = (state.equi.embedding,)
            if self.endpoints:
                args["source_z"] = aux["Za"][ctx.sender]
                args["target_z"] = aux["Za"][ctx.receiver]
        else:
            if not self.envelope and aux["window"] is not None:
                return super().forward(state, ctx)
            extra = (state.equi,)
            rotation = aux["rotation"]
            wigner = rotation.wigner
            args["inverse"] = rotation.wigner_inv
            args["rbf"] = ctx.rbf
            if self.envelope:
                args["window"] = aux["window"]
            if self.endpoints:
                args["source_z"] = aux["source_z"]
                args["target_z"] = aux["target_z"]
        if getattr(layer, "drop_path", None) is not None:
            args["batch"] = aux["batch"]
            args["num_graphs"] = batch_size_from_counts(ctx.inputs.get("N"))
        (value,) = _fn(self, ctx)(
            self, extra=extra, j=ctx.sender, i=ctx.receiver, n=ctx.num_nodes, wigner=wigner, **args
        )
        return _wrapped(state, value) if self.architecture == "equiformer_v2" else state.with_equi(value)
