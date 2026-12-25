"""Lower packed spherical and multi-head operations into individual FX nodes."""

import math
import operator

import torch
from torch import nn

from ..aggregate import EnvelopeGated
from ..equivariant.so2.radial import gather_degree_rotate
from ..equivariant.so2.utils import so3_expand_index
from ..equivariant.sph.l0_contraction import repeat_degree_weights
from ..nn.activation import SmoothLeakyReLU, resolve_scalar_activation
from ..nn.drop import NativeDropout
from ..nn.mlp import GatedMLP
from ..nn.radial_mlp import NequixRadialMLP, RadialMLP
from ..nn.species_projection import species_projection
from ..ops import attention, scatter_sum
from ..basis.cartesian import cartesian_dyads
from ..basis.envelope import power_window, windowed_sine
from ..ops.geometry import pair_distance
from ..ops.moments import density_sum, scalar_tp_sum
from ..ops.rotated_sum import rotated_sum
from .lower import make_linear
from . import biknn, directional
from . import line, sites, spin
from . import focus
from . import axial, density, ladder, neighbors, pair, powers, recouple, rotary, sphere_nn, stf, vector
from . import conditioning, moments, polar, roles
from . import cartesian_moments, descriptor, matrix, polynomial


_ACTIVATIONS = {
    "sigmoid": nn.Sigmoid,
    "gelu": nn.GELU,
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "softplus": nn.Softplus,
}


class _WindowedSine(nn.Module):
    def __init__(self, cutoff, modes):
        super().__init__()
        self.cutoff = cutoff
        self.register_buffer("modes", torch.arange(1, modes + 1), persistent=False)

    def forward(self, distance):
        return windowed_sine(distance, self.cutoff, self.modes).flatten(1)


def _select_species(z, element, yes, no):
    return torch.where(z[:, None] == element, yes, no)


def _dyad_sum(gate, feature, vectors, receiver, n, incoming, outgoing):
    # u^(a+b) = u^a ⊗ u^b. Only the first a indices contract with
    # the feature. Apply the radial gate to the resulting scalar channels.
    powers = cartesian_dyads(vectors.squeeze(-1), max(incoming, outgoing))
    return _dyad_power_sum(gate, feature, powers[incoming].flatten(1).unsqueeze(-1),
                           powers[outgoing].flatten(1).unsqueeze(-1), receiver, n)


def _dyad_power_sum(gate, feature, left, right, receiver, n):
    scalar = (feature * left).sum(1)
    message = (gate * scalar).unsqueeze(1) * right
    return scatter_sum(message, receiver, n)


def _packed_moment_sum(gate, harmonics, receiver, n, sizes):
    values = torch.cat(harmonics, dim=1) * gate.unsqueeze(1)
    return scatter_sum(values, receiver, n).split(sizes, dim=1)


def _edge_residual(x, update, receiver):
    # Preserve absent gradients for parameters belonging to an unused branch.
    return x + update if receiver.numel() else x


def _feature_norm(layer, x, rows=None):
    # No rows means no interaction, including no BatchNorm statistics update.
    return x if not x.shape[0] or (rows is not None and not rows.shape[0]) else layer(x)


def _gated_batch(layer, x, width):
    # A skipped convolution must not increment either BatchNorm counter.
    return layer(x) if x.shape[0] else x.new_empty((0, width))


def _dropout_if_edges(layer, x, receiver):
    # A skipped interaction must not advance the RNG before the next block.
    return layer(x) if receiver.numel() else x


def _index_add_receiver(x, receiver, n):
    # Retain the autograd edge even when there are no messages. An optimizer
    # can treat an explicit zero gradient differently from an absent one.
    return x.new_zeros((n, *x.shape[1:])).index_add_(0, receiver, x)


def _rotated_index_add(weights, local, inverse, receiver, n):
    if receiver.numel():
        return rotated_sum(weights, local, inverse, receiver, n)
    return _index_add_receiver(torch.bmm(inverse, attention.head_mul(weights, local)), receiver, n)


def _radial_mlp(width, options):
    if "init_scale" in options:
        return NequixRadialMLP([width, *options["widths"]], init_scale=options["init_scale"])
    layer = RadialMLP(
        [width, *options["widths"]], e3nn_style=options.get("style") == "e3nn",
        activation=resolve_scalar_activation(options.get("activation", "silu")),
    )
    if "output_gain" in options:
        with torch.no_grad():
            layer.net[-1].weight.mul_(options["output_gain"])
    return layer


def _with_local_degrees(layer, sphere):
    # Order-major Wigner rows are 0,+1,-1,+2,-2,... in increasing degree
    # within each signed order. Truncation drops whole signed orders.
    degrees = list(range(sphere.lmax + 1))
    for m in range(1, sphere.mmax + 1):
        degrees.extend(list(range(m, sphere.lmax + 1)) * 2)
    layer.register_buffer("local_degrees", torch.tensor(degrees, dtype=torch.long), persistent=False)
    return layer


def _local_gate(x, gates, layer):
    gates = gates.unflatten(-1, (layer.degrees, layer.width))
    return x.to(gates.dtype) * gates.index_select(1, layer.local_degrees)


def _local_linear(x, layer):
    weight = layer.weight.index_select(0, layer.local_degrees)
    values = torch.einsum("emi,moi->emo", x, weight)
    if layer.bias is None:
        return values
    return torch.cat((values[:, :1] + layer.bias, values[:, 1:]), dim=1)


class _DegreeGate(nn.Module):
    def __init__(self, lmax, width):
        super().__init__()
        self.width = width
        self.degrees, index = so3_expand_index(lmax, lmax)
        self.register_buffer("expand_index", index)

    def forward(self, x, gates, wigner=None, first=None, second=None):
        radial = gates.unflatten(-1, (self.degrees, self.width))
        if wigner is not None:
            return gather_degree_rotate(x, radial, wigner, self.expand_index, first, second)
        return x.to(radial.dtype) * radial.index_select(1, self.expand_index)


class _FocusWeights(EnvelopeGated):
    def __init__(self, width, focus, eps):
        super().__init__(ordered_sum=True)
        self.z_bias = nn.Parameter(torch.zeros(focus, width // focus))
        self.eps = eps

    def forward(self, logits, cutoff, receiver, num_nodes):
        logits = logits.unflatten(-1, self.z_bias.shape)
        return self.weights(logits, cutoff, receiver, num_nodes, self.z_bias, self.eps)


def _activation_score(x, activation, score):
    from ..nn.guards import can_inline

    if torch.is_tensor(score):
        from ..ops.head_score import activation_head_score

        return activation_head_score(x, score, activation)
    if type(score) is not _Score or not can_inline(score):
        return score(activation(x))
    from ..ops.head_score import activation_head_score

    return activation_head_score(x, score.weight, activation)


class _ScalarDivisor(nn.Module):
    """A scalar parameter shared by all coefficients and channels."""

    def __init__(self, value, trainable, skip_empty=False):
        super().__init__()
        self.denominator = nn.Parameter(torch.tensor(float(value)), requires_grad=trainable)
        self.skip_empty = skip_empty

    def forward(self, x, receiver):
        # An empty neighborhood does not train the normalization parameter.
        if self.skip_empty and not receiver.numel():
            return x
        return x / self.denominator


def head_linear(x, weight):
    """Apply a separate matrix to each head of a flattened scalar feature."""
    features = x.unflatten(-1, (weight.shape[0], weight.shape[1]))
    return torch.einsum("nhd,hde->nhe", features, weight).flatten(-2)


class _HeadLinear(nn.Module):
    """One bias-free square matrix per head, with no inter-head mixing."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.dim = heads, width // heads
        self.weight = nn.Parameter(torch.empty(heads, self.dim, self.dim))
        nn.init.normal_(self.weight, std=self.dim**-0.5)

    def forward(self, x):
        return head_linear(x, self.weight)


class _CoordinateGate(nn.Module):
    def __init__(self, degrees):
        super().__init__()
        self.degrees = degrees
        sizes = [2 * d + 1 for d in degrees]
        self.width = sum(sizes)
        self.register_buffer("repeats", torch.tensor(sizes), persistent=False)

    def forward(self, x, gates):
        return x * repeat_degree_weights(gates, self.degrees, self.repeats, self.width)


class _Score(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        glorot = isinstance(heads, dict)
        if glorot:
            heads = heads["heads"]
        self.heads, self.dim = heads, width // heads
        self.weight = nn.Parameter(torch.empty(heads, self.dim))
        bound = math.sqrt(6.0 / (heads + self.dim)) if glorot else 1 / math.sqrt(self.dim)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x):
        return torch.einsum("ehd,hd->eh", x.unflatten(-1, (self.heads, self.dim)), self.weight)


def emit(
    graph,
    module,
    op,
    inputs,
    args,
    sphere,
    optimize,
    i,
    j,
    n,
    source_z,
    target_z,
    wigner,
    inverse,
    positions=None,
    batch=None,
    num_graphs=None,
    molecule_mask=None,
    *,
    fuse_edges,
):
    kind, opt = op.kind, op.literal
    call = graph.call_function
    if kind in sites.PLAIN or kind in sites.LITERAL:
        return sites.emit(graph, op, inputs, i, j)
    if kind in directional.PLAIN or kind in directional.LITERAL:
        return directional.emit(graph, module, op, inputs, n)
    if kind in spin.PLAIN or kind in spin.LITERAL or kind in spin.REWRITES:
        return spin.emit(graph, module, op, inputs, args, i, j)
    if kind in line.LITERAL:
        return line.emit(graph, module, op, inputs)
    if kind in roles.PLAIN or kind in roles.LITERAL:
        return roles.emit(graph, module, op, inputs, i, j, n)
    if kind == "pair_distance":
        return call(pair_distance, inputs)
    if kind == "power_window":
        return call(power_window, (*inputs, opt["cutoff"], opt["power"]))
    if kind == "windowed_sine":
        return module(lambda: _WindowedSine(**opt), *inputs)
    if kind == "species_select":
        z = source_z if opt["endpoint"] == "sender" else target_z
        return call(_select_species, (z, opt["element"], *inputs))
    if kind == "dyad_sum":
        if len(inputs) == 4:
            return call(_dyad_power_sum, (*inputs, i, n))
        rank = cartesian_moments._rank(args[1])
        return call(_dyad_sum, (*inputs, i, n, rank, opt - rank))
    if kind == "packed_moment_sum":
        sizes = tuple(p.shape[0] for p in args[1:])
        result = call(_packed_moment_sum, (inputs[0], inputs[1:], i, n, sizes))
        return tuple(call(operator.getitem, (result, k)) for k in range(len(sizes)))
    if kind == "scalar_tp_sum":
        window = inputs[3] if len(inputs) == 4 else None
        if isinstance(opt, dict):
            return call(scalar_tp_sum, (*inputs[:3], i, n, opt["degrees"]), {"window": window, "order": opt["order"]})
        return call(scalar_tp_sum, (*inputs[:3], i, n, opt), {"window": window})
    if kind == "degree_modulate_sum":
        radial, features, harmonics = inputs
        return call(scalar_tp_sum, (features, harmonics, radial, i, n, tuple(range(opt + 1)), True))
    if kind == "density_sum":
        return call(density_sum, (*inputs[:3], i, n, opt, *inputs[3:]))
    if kind in axial.PLAIN or kind in axial.LITERAL or kind == "paired_neighbor_sum":
        return axial.emit(graph, module, op, inputs, args, sphere, n)
    if kind in pair.LITERAL or kind == "weighted_channels_sum":
        return pair.emit(graph, module, op, inputs, args, sphere, n, i)
    if kind in cartesian_moments.PLAIN or kind in cartesian_moments.LITERAL:
        return cartesian_moments.emit(graph, module, op, inputs, args, sphere, n, i)
    if kind in polynomial.PLAIN or kind in polynomial.LITERAL:
        return polynomial.emit(graph, module, op, inputs)
    if kind == "coupled_rms":
        from ..nn.field_norm import CoupledRMSNorm

        norm = module(
            lambda: CoupledRMSNorm(args[0].width, [p.width for p in args[1:]], opt), inputs[0], inputs[1:]
        )
        scalar = call(operator.getitem, (norm, 0))
        tensors = call(operator.getitem, (norm, 1))
        return (scalar, *(call(operator.getitem, (tensors, k)) for k in range(len(args) - 1)))
    if kind == "repeat_channels":
        return graph.call_method("repeat", (inputs[0], 1, opt))
    if kind in descriptor.PLAIN or kind in descriptor.LITERAL:
        return descriptor.emit(graph, module, op, inputs, args, sphere, n, i)
    if kind in density.PLAIN or kind in density.LITERAL or kind == "gated_density_product":
        return density.emit(graph, module, op, inputs, args, sphere, n, i)
    if kind in ladder.PLAIN or kind in ladder.LITERAL or kind in ("exchange_cg", "shared_cg"):
        return ladder.emit(graph, module, op, inputs, args, sphere, n, i)
    if kind in powers.PLAIN or kind in powers.LITERAL or kind in ("symmetric_powers", "power_density"):
        return powers.emit(graph, module, op, inputs, args, i)
    if kind in recouple.LITERAL:
        return recouple.emit(graph, module, op, inputs, sphere)
    if kind in biknn.PLAIN or kind in biknn.LITERAL:
        return biknn.emit(graph, module, op, inputs)
    if kind in sphere_nn.PLAIN or kind in sphere_nn.LITERAL:
        return sphere_nn.emit(graph, module, op, inputs, sphere)
    if kind in focus.LITERAL:
        return focus.emit(graph, module, op, inputs, args, sphere, fuse_edges)
    if kind in neighbors.PLAIN or kind in neighbors.LITERAL or kind in ("neighbor_degree_sum", "neighbor_qk"):
        return neighbors.emit(graph, module, op, inputs)
    if kind in vector.PLAIN or kind in vector.LITERAL:
        return vector.emit(graph, module, op, inputs, i, j, n)
    if kind in polar.PLAIN or kind in polar.LITERAL:
        return polar.emit(module, op, inputs, sphere)
    if kind in conditioning.PLAIN or kind in conditioning.LITERAL:
        return conditioning.emit(graph, module, op, inputs, batch, num_graphs)
    if kind in stf.PLAIN or kind in stf.LITERAL:
        return stf.emit(graph, module, op, inputs, args)
    if kind in matrix.PLAIN:
        return matrix.emit(graph, kind, inputs)
    if kind == "equilibrate_charge":
        from ...layers.electrostatics import neutral_charge_equilibration

        return call(neutral_charge_equilibration, (*inputs, batch), opt or {})
    if kind in rotary.PLAIN or kind in rotary.LITERAL:
        return rotary.emit(graph, module, op, inputs, sphere)
    if kind == "index_add_receiver":
        if len(inputs) == 2:
            # Accumulating into a nonzero residual preserves native rounding.
            return graph.call_method("index_add", (inputs[1], 0, i, inputs[0]))
        return call(_index_add_receiver, (*inputs, i, n))
    if kind == "ones":
        count = graph.call_method("size", (inputs[0], 0))
        return graph.call_method("new_ones", (inputs[0], (count, 1)))
    if kind == "ones_like":
        return call(torch.ones_like, inputs)
    if kind == "normalized_silu":
        from e3nn.math import normalize2mom

        return module(lambda: normalize2mom(nn.SiLU()), *inputs)
    if kind in ("irreps_to_sphere", "sphere_to_irreps"):
        from .irreps import layout_transform

        return module(lambda: layout_transform(kind, opt), *inputs)
    if kind == "normalized_smooth_leaky_relu":
        from e3nn.math import normalize2mom

        return module(lambda: normalize2mom(SmoothLeakyReLU()), *inputs)
    if kind in moments.PLAIN or kind in moments.LITERAL:
        return moments.emit(graph, module, op, inputs, args)
    if kind.startswith("irreps_"):
        from .irreps import emit as emit_irreps

        return emit_irreps(graph, module, op, inputs, args, i, n)
    if kind in ("mps_phase", "complex_contract", "rotary"):
        from .phases import emit as emit_phase

        return emit_phase(graph, module, op, inputs, args)
    if kind == "frame_pair":
        from ..message.frame.encoding import FramePair

        endpoint = "source_target" if opt["order"] == "sender_receiver" else "target_source"
        width = opt.get("projection_smoothing", 0.)
        return module(lambda: FramePair(args[0].width, opt["normalize"], endpoint, projection_smoothing=width),
                      *inputs, i, j)
    if kind == "frame_reduce":
        from ..message.frame.geometry import scalarize

        projection = call(scalarize, inputs, kwargs=opt or {})
        axes = graph.call_method("transpose", (projection, -1, -2))
        reduced = module(lambda: make_linear(3, 1, False), axes)
        return graph.call_method("squeeze", (reduced, -1))
    if kind in ("species", "species_table"):

        def embedding():
            if opt.get("init") == "padded_normal":
                size = opt["elements"] - 1
                layer = nn.Embedding(size + 1, opt["width"], padding_idx=size)
                nn.init.normal_(layer.weight[:size], std=1.0 / math.sqrt(size + opt["width"]))
                return layer
            layer = nn.Embedding(opt["elements"], opt["width"])
            if opt.get("init", "uniform") == "uniform":
                nn.init.uniform_(layer.weight, -0.001, 0.001)
            return layer

        if kind == "species_table":
            return module(embedding, attribute=True)
        if opt["endpoint"] == "node":
            return module(embedding, *inputs)
        return module(embedding, source_z if opt["endpoint"] == "sender" else target_z)
    if kind == "species_projection":
        width = sum(a.width for a in args)

        def layer():
            if opt["kind"] == "radial_mlp":
                return _radial_mlp(width, opt)
            return make_linear(width, opt.get("linear", opt["widths"][0]), opt["kind"] == "linear")

        ids = tuple(source_z if k == "sender" else target_z for k in opt["endpoints"])
        return call(
            species_projection,
            (inputs[0], inputs[1:], ids, module(layer, attribute=True), tuple(opt["order"])),
        )
    width = args[0].width
    if kind == "sphc_invariants":
        from ..equivariant import L0Contraction

        return module(lambda: L0Contraction(opt), *inputs)
    if kind == "sphc_gate":
        return module(lambda: _CoordinateGate(opt), *inputs)
    if kind == "sub":
        return call(operator.sub, inputs)
    if kind == "divide":
        if isinstance(opt, dict):
            return module(lambda: _ScalarDivisor(**opt), *inputs, i)
        return call(operator.truediv, (*inputs, opt))
    if kind == "head_linear":
        return module(lambda: _HeadLinear(width, opt), *inputs)
    if kind in ("channel_scale", "learned_scale"):
        from .residual import ChannelScale

        size = width if kind == "channel_scale" else None
        return module(lambda: ChannelScale(size, 1.0 if opt is None else opt), *inputs)
    if kind in ("residual_stack", "residual_mlp"):
        from .residual import residual

        return module(lambda: residual(width, opt, output=width if kind == "residual_mlp" else None), *inputs)
    if kind == "performer":
        from ..nonlocal_ import Performer

        return module(lambda: Performer(width, opt), *inputs, num_graphs, batch, molecule_mask)
    if kind == "euclidean_attention":
        from ..nonlocal_.attention import EuclideanAttentionAggregate

        return module(lambda: EuclideanAttentionAggregate(width, **opt), *inputs, positions, batch, num_graphs)
    if kind == "edge_residual":
        return call(_edge_residual, (*inputs, i))
    if kind == "row_residual":
        return call(_edge_residual, inputs)
    if kind == "abs":
        return call(torch.abs, inputs)
    if kind == "silut":
        from ..nn.activation import silut

        return call(silut, (*inputs, opt))
    if kind == "where_lt":
        return call(torch.where, (call(operator.lt, (inputs[0], opt)), *inputs[1:]))
    if kind == "clamp":
        return call(torch.clamp, inputs, opt)
    if kind == "scale":
        return call(operator.mul, (*inputs, opt))
    if kind == "dropout":
        def dropout():
            return NativeDropout(opt["p"])

        if opt.get("skip_empty"):
            return call(_dropout_if_edges, (module(dropout, attribute=True), *inputs, i))
        return module(dropout, *inputs)
    if kind in _ACTIVATIONS:
        return module(_ACTIVATIONS[kind], *inputs)
    if kind == "feature_norm":
        from ..nn.norm import feature_norm

        return call(_feature_norm, (module(lambda: feature_norm(opt, width), attribute=True), *inputs))
    if kind == "layer_norm":
        if isinstance(opt, dict):
            return module(
                lambda: nn.LayerNorm(width, eps=opt.get("eps", 1e-5), elementwise_affine=opt.get("affine", True)),
                *inputs, name=opt.get("share"),
            )
        return module(lambda: nn.LayerNorm(width, eps=opt if opt is not None else 1e-5), *inputs)
    if kind == "gated_mlp":
        widths = opt["widths"]
        def gated():
            return GatedMLP(
                width, widths[:-1], widths[-1], activate_last=opt["activate_last"], use_bias=opt["bias"],
                norm=opt.get("norm"), dropout=opt.get("dropout", 0.0),
            )

        if opt.get("norm") == "batch":
            return call(_gated_batch, (module(gated, attribute=True), *inputs, widths[-1]))
        return module(gated, *inputs)
    if kind == "radial_mlp":
        return module(lambda: _radial_mlp(width, opt), *inputs)
    if kind == "head_norm":
        from ..equivariant.sph.layer_norm import RMSNorm

        heads = opt["heads"] if isinstance(opt, dict) else opt
        dim = width // heads
        unpacked = graph.call_method("unflatten", (*inputs, -1, (heads, dim)))
        norm = RMSNorm if isinstance(opt, dict) else nn.LayerNorm
        normalized = module(lambda: norm(dim), unpacked)
        return graph.call_method("flatten", (normalized, -2))
    if kind == "smooth_leaky_relu":
        return module(SmoothLeakyReLU, *inputs)
    if kind == "head_score":
        return module(lambda: _Score(width, opt), *inputs)
    if kind == "activation_head_score":
        activation = SmoothLeakyReLU if opt["activation"] == "smooth_leaky_relu" else nn.SiLU
        # Keep the two named modules available to hooks, checkpoint adapters
        # and the fallback, even though FX executes just one operation.
        act = module(activation, name=opt["name"], attribute=True)
        score = module(lambda: _Score(width, opt["heads"]), attribute=True)
        return call(_activation_score, (*inputs, act, score))
    if kind == "head_dot":
        return call(attention.head_dot, (*inputs, opt))
    if kind == "sparse_head_dot":
        return call(attention.sparse_head_dot, (*inputs, i, j, opt))
    if kind == "attention":
        if opt["normalization"] == "dpa4":
            return module(lambda: _FocusWeights(width, opt["focus"], opt["eps"]), *inputs, i, n)
        options = {**opt, "cutoff": inputs[1]}
        if len(inputs) == 3:
            options["eta"] = inputs[2]
        return call(attention.attention_weights, (inputs[0], i, n), options)
    if kind == "head_mul":
        return call(attention.head_mul, inputs)
    if kind == "weighted_sum":
        return call(attention.weighted_sum, (*inputs, i, n))
    if kind == "rotated_sum":
        reduce = _rotated_index_add if opt == "index_add_receiver" else rotated_sum
        return call(reduce, (*inputs, inverse, i, n))
    if kind == "sparse_weighted_sum":
        return call(attention.sparse_weighted_sum, (*inputs, i, j, n))
    if kind == "rotate":
        return call(torch.bmm, (wigner, *inputs))
    if kind == "rotate_inv":
        return call(torch.bmm, (inverse, *inputs))
    if kind == "rotate_transpose":
        return call(torch.bmm, (graph.call_method("transpose", (wigner, 1, 2)), *inputs))
    if kind in ("zonal_seed", "zonal_inverse"):
        rows = sphere.lmax + 1
        zonal = graph.call_method("unflatten", (*inputs, -1, (rows, opt)))
        if kind == "zonal_inverse":
            return call(torch.bmm, (graph.call_method("narrow", (inverse, 2, 0, rows)), zonal))
        return call(torch.nn.functional.pad, (zonal, (0, 0, 0, sphere.local_size - rows)))
    if kind in ("sphere_seed", "so2_split", "so2_merge", "so2_complex", "s2_grid", "s2_project"):
        from .spherical import emit as emit_spherical

        return emit_spherical(graph, module, op, inputs, sphere)
    if kind in ("degree_gate", "local_degree_gate"):
        # The contracted implementation has no module. Keep the explicit
        # alternative stateless too, so replay can borrow either graph.
        if args[0].domain in (*neighbors.DOMAINS, "node") or (kind == "degree_gate" and width == 1 and opt != width):
            return call(neighbors.degree_gate, (*inputs, sphere.lmax))

        def gate():
            return _with_local_degrees(_DegreeGate(sphere.lmax, width), sphere)

        if kind == "local_degree_gate":
            return call(_local_gate, (*inputs, module(gate, name=opt["name"], attribute=True)))
        return module(gate, *inputs)
    if kind == "gather_degree_rotate":
        indices = tuple(j if name == "sender" else i for name in opt["endpoints"])
        return module(
            lambda: _with_local_degrees(_DegreeGate(sphere.lmax, width * len(indices)), sphere),
            *inputs,
            wigner,
            *indices,
            name=opt["gate"],
        )
    if kind == "degree":
        degree = slice(opt**2, (opt + 1) ** 2) if opt else 0
        return call(operator.getitem, (*inputs, (slice(None), degree)))
    if kind in ("so3_linear", "local_so3_linear"):
        from ..equivariant.sph.linear import SO3Linear

        def linear():
            options = opt if isinstance(opt, dict) else {"width": opt}
            layer = SO3Linear(width, options["width"], sphere.lmax, bias=options.get("bias", True))
            if "scalar_gain" in options:
                with torch.no_grad():
                    layer.weight[0].mul_(options["scalar_gain"])
            return _with_local_degrees(layer, sphere)

        if kind == "local_so3_linear":
            return call(_local_linear, (*inputs, module(linear, name=opt["name"], attribute=True)))
        if len(inputs) == 2:
            layer = module(linear, attribute=True)
            return tuple(graph.call_method("__call__", (layer, x)) for x in inputs)
        return module(linear, *inputs)
    if kind == "so2_linear":
        from ..equivariant.so2.program import OrderLinear

        extra = opt["extra"]

        def layer():
            linear = OrderLinear(
                width,
                opt["width"],
                sphere.lmax,
                sphere.mmax,
                sum(extra) or None,
                optimize=optimize,
                pack=fuse_edges,
            )
            if "scalar_gain" in opt:
                # Any extra outputs precede the l=0 block of the m=0 map.
                start = sum(extra)
                with torch.no_grad():
                    rows = opt.get("m0_gain_rows", opt["width"])
                    linear.fc_m0.weight[start : start + rows].mul_(opt["scalar_gain"])
            return linear

        out = module(layer, *inputs, opt["contraction"]) if "contraction" in opt else module(layer, *inputs)
        if not extra:
            return out
        local = call(operator.getitem, (out, 0))
        additional = call(operator.getitem, (out, 1))
        parts = call(torch.split, (additional, extra, -1))
        return (local, *(call(operator.getitem, (parts, k)) for k in range(len(extra))))
    if kind == "s2_swiglu":
        from ..equivariant.s2.activation_v3 import get_activation

        def activation():
            layer = get_activation(
                act_name="sep-merge_gates2_swiglu",
                lmax=sphere.lmax,
                mmax=sphere.mmax,
                grid_resolution_list=opt["grid"],
                use_m_primary=True,
            )
            layer.optimize_grid = optimize
            layer.packed_orders = bool(optimize and fuse_edges)
            return layer

        return module(activation, *inputs)
    raise AssertionError(f"missing lowering for {kind}")
