"""Interpret compiler-generated transfers on Arb jets, without recipe or temporary names."""

from flint import arb
from torch import nn

from enerzyme.models.mp.equivariant.s2.activation_v3 import SeparableGateS2Activation_SwiGLU_Merge, SwiGLU
from enerzyme.models.mp.equivariant.s2.grid import SO3Grid
from enerzyme.models.mp.equivariant.so2.ops import SO2MLinear
from enerzyme.models.mp.equivariant.so2.program import OrderLinear
from enerzyme.models.mp.equivariant.sph.layer_norm import (
    EquivariantMergeLayerNorm, EquivariantRMSNormArraySphericalHarmonicsV2,
)
from enerzyme.models.mp.equivariant.sph.linear import SO3Linear
from enerzyme.models.mp.equivariant.sph.l0_contraction import L0Contraction
from enerzyme.models.mp.nn.activation import SmoothLeakyReLU
from enerzyme.models.mp.nn.radial_mlp import RadialMLP
from enerzyme.models.mp.nonlocal_.attention import EuclideanAttentionAggregate
from enerzyme.models.mp.recipe import compile_rotation_bounds
from enerzyme.models.mp.recipe.lower_v2 import _CoordinateGate, _DegreeGate, _HeadLinear, _Score
from enerzyme.models.mp.recipe.rotary import _OrderModulation
from enerzyme.models.mp.recipe.spherical import _GridMap

from .ffn_grid import gated_grid
from .inputs import Graph, require
from .jets import Jet, activate, cat, constant, graph_attention, hypot, multiply, zeros
from .plane_wave import PlaneWaves, head_dot
from .scores import normalized_scores
from .silu_grid import GridSiLU
from .sphc import SIZES, gate as coordinate_gate, head_maps, invariants
from .network import (
    array, degree_linear, extra_maps, fresh_maps, grid_maps, layer_norm, linear, order_linear,
    product, scalar, scalar_branch, seed, sphere_norm, swiglu, total,
)


_DEGREES = [0, 1, 1, 1, 2, 2, 2, 2, 2]
_ORDERS = [0, 1, 2, 3, 4, 3, 4, 5, 5]
_NORMS = {"merge_layer_norm": EquivariantMergeLayerNorm, "rms_norm_sh": EquivariantRMSNormArraySphericalHarmonicsV2}


def _owner(block, op, cls):
    key = "op_" + op.name.lstrip("_")
    matches = [m.get_submodule(key) for m in (block.fn, block.radial) if m is not None and key in m._modules]
    require(len(matches) == 1 and type(matches[0]) is cls, f"Missing or replaced {cls.__name__} at {key}.")
    layer = matches[0]
    if cls in (SO3Linear, *_NORMS.values(), _DegreeGate):
        require(layer.expand_index.tolist() == _DEGREES, f"Anisotropic degree layout at {key}.")
    if cls is nn.Linear:
        require((layer.bias is None) == (op.kind == "linear_no_bias"), f"Different affine layout at {key}.")
    return layer


def _zonal(x):
    def pullback(z):
        y = zeros(x.a.shape)
        y[:, :3] = z.reshape(y[:, :3].shape)
        return (y,)

    out = Jet(x.a[:, :3].reshape(len(x.a), -1), x.r, x.g, x.gap)
    return out.connect((x,), pullback)


def _project(layer, op, rows):
    require(tuple(layer.block_sizes) == (3, 4, 2) and type(layer.fc_m0) is nn.Linear
            and layer.lmax == layer.mmax == 2
            and layer.fc_m0.bias is not None and len(layer.so2_m_linear) == 2
            and all(type(m) is SO2MLinear and m.m == k and type(m.fc) is nn.Linear and m.fc.bias is None
                    for k, m in enumerate(layer.so2_m_linear, 1)), "Unexpected signed-order layout.")
    widths = tuple(op.literal["extra"])
    if widths:
        require(layer.num_channels_m0_list == [sum(widths), 3 * layer.num_out_channels],
                "Different zero-order partition.")
    extras = extra_maps(layer, widths)
    return ([order_linear(x, layer) for x in rows], *([affine(_zonal(x)) for x in rows] for affine in extras))


def _scores(block, step, graph, inputs):
    ops = step.operands
    order = ops["projection"]
    layer = _owner(block, order, OrderLinear)
    index = order.outputs[1:].index(ops["normalization"].inputs[0])
    affine = extra_maps(layer, tuple(order.literal["extra"]))[index]
    norm = _owner(block, ops["normalization"], nn.LayerNorm)
    activation = _owner(block, ops["activation"], SmoothLeakyReLU)
    score = _owner(block, step.root, _Score)
    require(norm.normalized_shape == (score.dim,) and score.heads == step.root.literal
            and score.weight.shape == (score.heads, score.dim), "Unverified head widths.")
    args = (affine, array(norm.weight), array(norm.bias), norm.eps, arb(activation.alpha), array(score.weight))
    if "modulation" in ops:
        return [normalized_scores(_zonal(x), _zonal(rad.view(6, -1)), *args)
                for x, rad in zip(*inputs, strict=True)]
    return [normalized_scores(_zonal(frame.apply(x)), rad, *args)
            for frame, x, rad in zip(graph.frames, *inputs, strict=True)]


def _local(layer, graph, rows):
    grid = layer.so3_grid
    require(type(grid) is SO3Grid and layer.use_m_primary and grid.use_m_primary
            and type(layer.gate_act) is nn.Sigmoid and type(layer.scalar_act) is SwiGLU
            and layer.scalar_act.gate_first and type(layer.grid_drop) is nn.Identity, "Different local activation.")
    prod = product(grid.to_grid_mat, grid.from_grid_mat, local=True)
    result = []
    for frame, a, gates in zip(graph.frames, *rows, strict=True):
        width = a.v.shape[-1] // 2
        require(gates.v.size == 3 * width, "Unexpected number of scalar gates.")
        beta = activate(gates.part(slice(2 * width, None)), sigmoid=True)
        z = prod.split(a, frame.twist, fixed_pose=graph.fixed_pose, trace=graph.trace)
        result.append(multiply(z, beta) + seed(swiglu(gates, width)))
    return result


def _grid(block, step, inputs, *, fixed_pose, trace):
    def layer(role, cls=nn.Linear):
        return _owner(block, step.operands[role], cls)

    layer("sigmoid", nn.Sigmoid)
    layer("silu", nn.SiLU)
    world = product(layer("sample", _GridMap).matrix, layer("project", _GridMap).matrix)
    up, down = layer("up", SO3Linear), _owner(block, step.root, SO3Linear)
    expand, contract = grid_maps(up, down, layer("expand"), layer("compress"))
    gate_map, scalar_map = linear(layer("gate")), layer("scalar")
    result = []
    for x, degree_zero in zip(*inputs, strict=True):
        pair = degree_linear(x, up, expand, folded_bias=True)
        width = pair.v.shape[-1] // 2
        left, right = pair.part(slice(width)), pair.part(slice(width, None))
        raw = gate_map(degree_zero)
        gate = activate(raw, sigmoid=True)
        value = world.split(pair, fixed_pose=fixed_pose, trace=trace)
        out = degree_linear(multiply(value, gate), down, contract)
        y = out if fixed_pose else gated_grid(
            x, gate_map, expand, contract, left, right, gate, raw, world, value, out)
        result.append(y + seed(scalar_branch(scalar_map, down, degree_zero)))
    return result


def _radial(layer, rows):
    require(layer.offset is None and type(layer.net) is nn.Sequential, "Unsupported radial network.")
    for m in layer.net:
        if type(m) is nn.Linear:
            rows = [linear(m)(x) for x in rows]
        elif type(m) is nn.LayerNorm and m.normalized_shape == rows[0].v.shape:
            rows = [layer_norm(x, m) for x in rows]
        elif type(m) is nn.SiLU:
            rows = [activate(x) for x in rows]
        else:
            raise ValueError(f"Unsupported radial layer {type(m).__name__}.")
    return rows


def _single(block, step, graph, inputs, max_response):
    op, rule = step.root, step.rule
    if rule == "species":
        layer = _owner(block, op, nn.Embedding)
        require(layer.max_norm is None, "Embedding may update its weights.")
        indices = graph.senders if op.literal["endpoint"] == "sender" else graph.receivers
        return [constant(array(layer.weight[graph.species[k]]), graph.dim) for k in indices]
    rows = inputs[0]
    if rule in ("sender", "receiver"):
        return [rows[i] for i in (graph.senders if rule == "sender" else graph.receivers)]
    if rule == "sum_receiver":
        return [total([rows[i] for i in ids]) for ids in graph.incoming]
    if rule == "graph_attention":
        attn = step.operands["attention"]
        initial = None
        if len(op.inputs) == 2:
            *inputs, initial = inputs
        if attn.kind == "softmax_receiver":
            logits, messages = inputs
            one = constant(zeros((1,)) + 1, graph.dim)
            windows = [one] * len(logits)
        else:
            logits, windows, messages = inputs
        eps = arb(attn.literal.get("eps", 1e-16))
        world = [f.apply(x, inverse=True) for f, x in zip(graph.frames, messages, strict=True)]
        pooled = [graph_attention([logits[i] for i in ids], [windows[i] for i in ids], eps,
                                  [world[i] for i in ids], max_response=max_response) for ids in graph.incoming]
        if initial is not None:
            return [base + update for base, update in zip(initial, pooled, strict=True)]
        return pooled
    if rule == "normalized_scores":
        return _scores(block, step, graph, inputs)
    if rule == "gated_grid":
        return _grid(block, step, inputs, fixed_pose=graph.fixed_pose, trace=graph.trace)
    if rule == "s2_swiglu":
        return _local(_owner(block, op, SeparableGateS2Activation_SwiGLU_Merge), graph, inputs)
    if rule == "s2_silu":
        _owner(block, step.operands["activation"], nn.SiLU)
        sample = _owner(block, step.operands["sample"], _GridMap)
        project = _owner(block, op, _GridMap)
        require(not sample.lebedev and not project.lebedev, "Expected equiangular grid maps.")
        transform = GridSiLU(sample.matrix, project.matrix, op.literal)
        twists = [frame.twist for frame in graph.frames] if transform.local else [None] * len(rows)
        return [transform(x, twist, fixed_pose=graph.fixed_pose, trace=graph.trace)
                for x, twist in zip(rows, twists, strict=True)]
    if rule == "replace_scalar":
        def pullback(z):
            v = z.copy()
            v[:, 0] = arb(0)
            return v, z[:, 0]

        output = []
        for x, y in zip(*inputs, strict=True):
            a = x.a.copy()
            a[:, 0] = y.a
            out = Jet(a, hypot([x.r, y.r]), hypot([x.g, y.g]), hypot([x.gap, y.gap]))
            if x.bands is not None and y.bands is not None and x.bands.domain is y.bands.domain:
                x.bands.replace_scalar(y.bands).attach(out)
            output.append(out.connect((x, y), pullback))
        return output
    if rule == "radial_mlp":
        return _radial(_owner(block, op, RadialMLP), rows)
    if rule in ("silu", "sigmoid"):
        _owner(block, op, nn.SiLU if rule == "silu" else nn.Sigmoid)
        return [activate(x, sigmoid=rule == "sigmoid") for x in rows]
    if rule in ("linear", "linear_no_bias", "zero_linear"):
        affine = linear(_owner(block, op, nn.Linear))
        return [affine(x) for x in rows]
    if rule == "head_linear":
        layer = _owner(block, op, _HeadLinear)
        require(layer.heads == op.literal, "Different number of heads.")
        return head_maps(layer, rows)
    if rule == "head_dot":
        return [head_dot(q, k, op.literal) for q, k in zip(*inputs, strict=True)]
    if rule == "head_mul":
        return [multiply(v, w) for w, v in zip(*inputs, strict=True)]
    if rule == "sphc_gate":
        layer = _owner(block, op, _CoordinateGate)
        require(tuple(layer.degrees) == (1, 2, 3) and tuple(layer.repeats.tolist()) == SIZES and layer.width == 15,
                "Different spherical coordinate partition.")
        return [coordinate_gate(x, g) for x, g in zip(*inputs, strict=True)]
    if rule == "sphc_invariants":
        return invariants(_owner(block, op, L0Contraction), rows)
    if rule == "euclidean_attention":
        layer = _owner(block, op, EuclideanAttentionAggregate)
        require(layer.integration == op.literal.get("integration", "lebedev"),
                "The angular integration rule differs from the source.")
        require(block.needs_positions, "Missing ERoPE positions.")
        return PlaneWaves(graph.pos, layer, fixed_pose=graph.fixed_pose)(*inputs)
    if rule == "so3_linear":
        layer = _owner(block, op, SO3Linear)
        return [degree_linear(x, layer) for x in rows]
    if rule == "sphere_norm":
        layer = _owner(block, op, _NORMS[op.literal["norm_type"]])
        require(layer.centering and layer.std_balance_degrees and layer.normalization == "component"
                and layer.eps_mode == "inside" and layer.affine and layer.scope == "merged"
                and layer.num_channels == rows[0].v.shape[-1], "Unexpected normalization convention.")
        return [sphere_norm(x, layer) for x in rows]
    if rule == "degree":
        return [scalar(x) for x in rows]
    if rule == "sphere_seed":
        return [seed(x) for x in rows]
    if rule == "zonal_seed":
        result = []
        for x in rows:
            a = zeros((len(x.a), 9, op.literal))
            a[:, :3] = x.a.reshape(len(x.a), 3, -1)
            result.append(Jet(a, x.r, x.g, x.gap).connect((x,), lambda z: (z[:, :3].reshape(len(z), -1),)))
        return result
    if rule == "degree_gate":
        _owner(block, op, _DegreeGate)
        output = []
        for x, rad in zip(*inputs, strict=True):
            require(rad.r == 0 and rad.g == 0 and rad.gap == 0, "Expected invariant degree gates.")
            gates = rad.a.reshape(len(x.a), 3, -1)[:, _DEGREES]
            output.append(multiply(x.view(-1), Jet(gates.reshape(len(x.a), -1))).view(9, -1))
        return output
    if rule == "so2_modulate":
        mod = _owner(block, op, _OrderModulation)
        require(mod.rows == 6 and mod.width == op.literal and mod.index.tolist() == _ORDERS,
                "Expected shared radial weights on each signed order pair.")
        output = []
        for x, rad in zip(*inputs, strict=True):
            require(rad.r == 0 and rad.g == 0 and rad.gap == 0, "Expected invariant order gates.")
            gates = rad.a.reshape(len(x.a), mod.rows, mod.width)[:, _ORDERS]
            output.append(multiply(x.view(-1), Jet(gates.reshape(len(x.a), -1))).view(9, -1))
        return output
    if rule in ("rotate", "rotate_inv"):
        return [frame.apply(x, inverse=rule == "rotate_inv") for frame, x in zip(graph.frames, rows, strict=True)]
    if rule in ("scale", "divide"):
        scale = arb(op.literal)
        return [x.scale(1 / scale if rule == "divide" else scale) for x in rows]
    if rule == "concat":
        return [cat(pair) for pair in zip(*inputs, strict=True)]
    if rule in ("add", "sub"):
        return [x + (y if rule == "add" else y.scale(-1)) for x, y in zip(*inputs, strict=True)]
    if rule == "mul":
        return [multiply(x, y) if x.v.size >= y.v.size else multiply(y, x)
                for x, y in zip(*inputs, strict=True)]
    raise ValueError(f"Missing transfer for {rule}.")


@fresh_maps()
def evaluate(model, data, record=None, *, max_response=None, orientation=None, trace=False):
    """Execute the AD program by default. A list requests full maximum derivatives.

    Append the number of possible base maximizers per receiver/head.
    Overlapping intervals give a branch envelope, not differentiability.
    With orientation supplied the radii cover just that pose. Keep the
    Wigner and other representation residuals but omit changes of pose.
    Set trace=True for grid adjoints on the uniform, executed AD pass.
    Singleton replays and restored maximum derivatives use forward radii.
    """
    plan = compile_rotation_bounds(model)
    graph = Graph(model, data, orientation=orientation)
    graph.trace = trace and orientation is None and max_response is None
    state = graph.initial
    for call, index in enumerate(plan.schedule):
        program, block = plan.blocks[index], model.blocks[index]
        values = dict(state, window=graph.windows, rbf=graph.rbfs, **graph.fixed)
        for step in program.steps:
            op = step.root
            try:
                inputs = [values[k] for k in step.inputs]
                if step.rule == "so2_linear":
                    results = _project(_owner(block, op, OrderLinear), op, inputs[0])
                elif step.rule == "split_widths":
                    results, start = [], 0
                    for width in op.literal:
                        results.append([x.part(slice(start, start+width)) for x in inputs[0]])
                        start += width
                else:
                    results = (_single(block, step, graph, inputs, max_response),)
                for name, rows in zip(op.outputs, results, strict=True):
                    port = program.ports[name]
                    count = len(graph.senders) if port.domain == "edge" else len(graph.species)
                    require(len(rows) == count and all(x.v.shape == port.shape for x in rows),
                            f"Invalid transfer result for {name}.")
                    values[name] = rows
                    if record is not None:
                        record(call, program.name, step, name, rows)
            except (KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
                raise ValueError(f"{program.name}.{op.name} ({step.rule}): {exc}") from exc
        state = {k: values[v] for k, v in zip(plan.state, program.returns, strict=True)}
    result = total([linear(graph.readout)(x) for x in state["x"]])
    require(result.v.shape == (1,) and all(v.is_finite() for v in result.a.flat)
            and result.r.is_finite() and result.g.is_finite() and result.gap.is_finite(),
            "Missing finite energy or force enclosure.")
    return result
