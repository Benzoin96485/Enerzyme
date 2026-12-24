"""Export cluster-expansion programs from the live irreps, gates and radial maps."""

import math

from torch import nn

from ..equivariant.e3nn import ElementIrrepsLinear, IrrepsLinear
from ..nn.activation import ScaledSiLU


def _types(irreps):
    return list(dict.fromkeys(str(ir) for _, ir in irreps))


def _product_types(irreps, l1l2, *, width=None):
    types = _types(irreps)
    options = {k: v for k, v in (("l1l2", l1l2), ("width", width)) if v is not None}
    return dict(out=types, **options) if options else types


class _Stage:
    """Record each learned instruction together with its path in the native stage."""

    def __init__(self, owner):
        self.owner = owner
        self.paths = {}
        self.ops = []

    def emit(self, result, kind, *args, path=None):
        self.ops.append([result, kind, *args])
        if path:
            self.paths[result if isinstance(result, str) else result[0]] = path
        return result

    def affine(self, result, source, path, *, small=False):
        layer = self.owner.get_submodule(path)
        if isinstance(layer, nn.Identity):
            return source
        if not isinstance(layer, (IrrepsLinear, ElementIrrepsLinear)):
            if layer.irreps_in == layer.irreps_out:
                return source
            return self.emit(result, "irreps_embed", source, str(layer.irreps_out), path=path)
        spec = dict(out=str(layer.irreps_out.simplify()), bias=layer.bias is not None)
        if any(ir not in layer.irreps_in for _, ir in layer.irreps_out):
            spec["allow_missing"] = True
        if small:
            spec["init"] = "small_uniform"
        if isinstance(layer, ElementIrrepsLinear):
            return self.emit(result, "irreps_conditioned", source, "attributes", spec, path=path)
        return self.emit(result, "irreps_affine", source, spec, path=path)

    def endpoints(self, field, path, *, seed=False):
        if not hasattr(self.owner.get_submodule(path), "source_embedding"):
            return field
        for key, op in (("source", "sender"), ("target", "receiver")):
            attrs = self.emit(op + "_attrs", op, "attributes")
            self.affine(key, attrs, path + "." + key + "_embedding", small=True)
        order = ("source", "target") if seed else ("target", "source")
        pair = self.emit("elements", "concat", *order)
        return self.emit("inputs", "concat", field, pair)

    def linear(self, result, source, path):
        layer = self.owner.get_submodule(path)
        kind = "linear" if layer.bias is not None else "linear_no_bias"
        return self.emit(result, kind, source, dict(width=layer.out_features, init="torch"), path=path)

    def radial(self, value, path, output, prefix=""):
        net = self.owner.get_submodule(path).net
        for i, module in enumerate(net):
            if isinstance(module, nn.Linear):
                label = output if i == len(net) - 1 else f"{prefix}hidden{i // 2 + 1}"
                value = self.linear(label, value, f"{path}.net.{i}")
            else:
                if not isinstance(module, nn.SiLU):
                    raise ValueError("cluster recipe requires an SiLU radial MLP")
                value = self.emit(f"{prefix}act{i // 2 + 1}", "silu", value)
        return value

    def density(self, edge, path, apply_cutoff):
        """Share the message inputs, with an independent density projection."""
        raw = self.radial(edge, path, "density_logits", "density_")
        square = self.emit("density_square", "mul", raw, raw)
        density = self.emit("bounded_density", "tanh", square)
        if apply_cutoff:
            density = self.emit("edge_density", "mul", density, "window")
        return self.emit("node_density", "sum_receiver", density)


def _embedding(core, spec, tece):
    stage = _Stage(core.embed)
    op = stage.emit
    edge_path = "edge_embed" if tece else "edge_embedding"
    edge = getattr(core.embed, edge_path)
    spec["state"]["edge"] = dict(domain="edge", irrep="0e", width=edge.out_dim)
    features = stage.affine("node_projection", "x", "node_proj")
    encoded = "rbf"
    if hasattr(edge, "radial_proj"):
        radial = stage.affine("radial", "rbf", edge_path + ".radial_proj")
        encoded = op("encoded", "normalized_silu", radial, path=edge_path + ".act")
    returns = dict(edge=encoded)
    if tece:
        seed = core.embed.seed
        pair = stage.endpoints("rbf", "seed", seed=True)
        widths = [layer.out_features for layer in seed.edge_info.net if isinstance(layer, nn.Linear)]
        op("profile", "radial_mlp", pair, widths, path="seed.edge_info")
        op("weights", "mul", "profile", "window")
        op("unit", "ones_like", features)
        op("neighbor", "sender", "unit")
        op("sh", "irreps_harmonics", core.lmax)
        op("messages", "irreps_tp", "neighbor", "sh", "weights", _types(seed.irreps_out), path="seed.rejector.tp")
        op("aggregate", "sum_receiver", "messages")
        op("mean", "divide", "aggregate", seed.avg_num_neighbors)
        op("base", "irreps_embed", features, str(seed.irreps_out))
        returns["features"] = op("lift", "add", "mean", "base")
        source = "features"
    elif features != "x":
        spec["state"]["initial"] = dict(domain="node", irrep="0e", width=core.num_channel)
        returns["initial"] = features
        source = "initial"
    else:
        source = "x"
    spec["blocks"]["seed"] = dict(ops=stage.ops, returns=returns)
    return source, stage.paths


def _attention(stage, layer):
    op = stage.emit
    path = "interaction.rejector."
    projection = dict(width=layer.edge_wise_hidden, layout="local", weight_type=layer.so2_linear_type)
    op(["src_local", "dst_local"], "split", "local")
    op("key", "so2_uv", "src_local", projection.copy(), path=path + "key_proj")
    op("query", "so2_uv", "dst_local", projection, path=path + "query_proj")
    op("rotary", "zero_linear", "rbf", layer.radial_proj.out_features, path=path + "radial_proj")
    if layer.use_radial_phase:
        op(["bias", "offset"], "split", "rotary")
        op("phase_unit", "tanh", "offset")
        op("phase", "scale", "phase_unit", math.pi)
        bias = "bias"
    else:
        op("phase", "scale", "rotary", 0)
        bias = "rotary"
    normalization = "uniform" if layer.use_so2_edge_ace else "local"
    score = op("score", "rotary_dot", "query", "key", "phase", dict(normalization=normalization))
    if layer.use_temperature:
        bounds = dict(lower=layer.temperature_min, upper=layer.temperature_max, initial=1.0)
        score = op("tempered", "bounded_scale", score, bounds, path=path + "temperature_logit")
    op("logits", "add", score, bias)
    op("alpha", "attention", "logits", "window", dict(normalization="graph_softmax", eps=layer.graph_softmax.eps))


def _uv_message(stage, up, weights):
    op = stage.emit
    layer = stage.owner.interaction.rejector
    path = "interaction.rejector."
    op("nodes", "irreps_to_sphere", up, path=path + "reshape_in")
    op("src", "sender", "nodes")
    op("dst", "receiver", "nodes")
    op("pair", "concat", "src", "dst")
    op("local", "rotate", "pair")
    if layer.use_graph_softmax:
        _attention(stage, layer)
    op("filtered", "so2_modulate", "local", weights, path=path + "expand_index")
    gate = layer.nonlinearity
    acts = dict(
        scalar="silu" if isinstance(gate.scalar_act, ScaledSiLU) else "sigmoid",
        tensor="silu" if isinstance(gate.tensor_act, ScaledSiLU) else "sigmoid",
    )
    hidden = dict(
        width=gate.num_channel,
        layout="uniform" if layer.use_so2_edge_ace else "local",
        weight_type=layer.so2_linear_type,
    )
    if layer.use_so2_edge_ace:
        orders = [f"m{m}" for m in range(layer.mmax + 1)]
        op(orders if layer.mmax else "m0", "so2_split", "filtered")
        stage.linear("raw_coefs", "m0", path + "linear_coefs.m0_rlinear")
        op("coefs", "scaled_activation", "raw_coefs", acts["scalar"], path=path + "nonlinearity.scalar_act")
        op("right", "so2_uv", "filtered", hidden, path=path + "linear_glu")
    if layer.num_gates:
        left = dict(hidden, gates="all" if gate.gate_m0 else "positive")
        op(["left", "gates"], "so2_uv", "filtered", left, path=path + "linear_up")
        value = op("gated", "so2_gate", "left", "gates", acts, path=path + "nonlinearity")
    else:
        op("left", "so2_uv", "filtered", hidden.copy(), path=path + "linear_up")
        value = op("gated", "scaled_activation", "left", acts["scalar"], path=path + "nonlinearity.scalar_act")
    if layer.use_so2_edge_ace:
        op("product", "so2_product", "left", "right", "coefs", dict(m1m2=">="), path=path + "ece")
        op("activated", "add", "left", value)
        value = op("expanded", "add", "activated", "product")
    projection = dict(width=layer.edge_wise_hidden, layout="local", weight_type=layer.so2_linear_type)
    op("value", "so2_uv", value, projection, path=path + "linear_down")
    op("weighted", "head_mul", "alpha" if layer.use_graph_softmax else "window", "value")
    op("world", "rotate_inv", "weighted")
    op("pooled", "sum_receiver", "world")
    return op("flat", "sphere_to_irreps", "pooled", path=path + "reshape_out")


def _cg_message(stage, up, weights):
    op = stage.emit
    layer = stage.owner.interaction
    op("weights", "mul", weights, "window")
    op("neighbor", "sender", up)
    op("sh", "irreps_harmonics", layer.lmax)
    types = _product_types(layer.rejector.irreps_out, layer.l1l2)
    op("messages", "irreps_tp", "neighbor", "sh", "weights", types, path="interaction.rejector.tp")
    return op("aggregate", "sum_receiver", "messages")


def _update(stage, value, source, edge):
    """Share neighbor normalization, equivariant gates and cluster products."""
    layer, product = stage.owner.interaction, stage.owner.product
    op = stage.emit
    value = stage.affine("pre_gate", value, "interaction.linear_down")
    if hasattr(layer, "edge_density"):
        pooled = stage.density(edge, "interaction.edge_density", layer.apply_density_cutoff)
        init = dict(alpha=layer.avg_num_neighbors, beta=0.0)
        value = op("normalized", "density_normalize", value, pooled, init, path="interaction")
    elif layer.scatter_norm == "avg_num_neighbors":
        value = op("normalized", "divide", value, layer.avg_num_neighbors, path="interaction._avg_num_neighbors")
    elif layer.scatter_norm is not None:
        raise ValueError(f"unsupported cluster normalization {layer.scatter_norm!r}")
    if not isinstance(layer.nonlinearity, nn.Identity):
        activation = layer.nonlinearity.act_scalars.acts[0].f
        gate = dict(
            out=str(layer.nonlinearity.irreps_out), scalar="silu" if isinstance(activation, nn.SiLU) else "sigmoid"
        )
        op("gated_node", "irreps_sigmoid_gate", value, gate, path="interaction.nonlinearity")
        value = stage.affine("projected", "gated_node", "interaction.linear_nonlinearity")
    if product.correlation < 1:
        raise ValueError("cluster recipe requires positive correlation")
    value = stage.affine("expanded_node", value, "product.linear_up")
    mix = stage.affine("first_order", value, "product.coefs.0")
    power = value
    for order, ace in enumerate(product.aces, 2):
        types = _product_types(ace.irreps_out, product.l1l2, width=product.num_channel if order > 2 else None)
        path = f"product.aces.{order-2}"
        if order == 2:
            power = op("square", "irreps_square", value, types, path=path)
        else:
            power = op(f"product{order}", "irreps_uuu", power, value, types, path=path)
        label = "second_order" if order == 2 else f"coefficient{order}"
        term = stage.affine(label, power, f"product.coefs.{order-1}")
        mix = op("sum" if order == 2 else f"sum{order}", "add", mix, term)
    mix = stage.affine("mixed", mix, "product.linear")
    if hasattr(layer, "resnetBB"):
        skip = stage.affine("skip", source, "interaction.resnetBB")
        mix = op("result", "add", mix, skip)
    return mix


def make_template(core, cutoff, name):
    tece = name == "tece"
    if cutoff is None:
        from ...presets import default_params

        cutoff = default_params(name)[0]["cutoff_sr"]
    spec = dict(
        schema=2,
        channels=core.dim_embedding,
        num_rbf=core.num_rbf,
        cutoff=cutoff,
        vectors=False,
        edge_convention="swap",
        harmonics_sign=-1,
        window_kind="polynomial",
        window_input="cutoff_values_sr",
        element_types=core.num_elements,
        add_embeddings=["charge_embedding", "spin_embedding"],
        blocks={},
        state={},
    )
    if tece:
        spec.update(
            sphere=dict(lmax=core.Lmax, mmax=core.mmax, edge_sign=-1),
            sphere_backend=core.embed.wigner.wigner_type,
            sphere_channels=core.num_channel,
        )
        if core.embed.wigner.rotation_type != "quaternion":
            spec["rotation_type"] = core.embed.wigner.rotation_type
    source, seed = _embedding(core, spec, tece)
    if not tece and core.tensor_basis == "cartesian":
        from .cartesian_templates import expand

        return expand(core, spec, source, seed)
    ports, paths, slots = {}, {}, {}
    for i, block in enumerate(core.blocks):
        stage = _Stage(block)
        edge = stage.endpoints("edge", "edge_update")
        weights = stage.radial(edge, "interaction.edge_info", "radial_weights")
        up = stage.affine("up", source, "interaction.linear_up")
        aggregate = (_uv_message if tece else _cg_message)(stage, up, weights)
        output = _update(stage, aggregate, source, edge)
        layout = str(block.product.irreps_out)
        dest = slots.setdefault(layout, "features" if not slots else f"features{i}")
        spec["state"][dest] = dict(domain="node", irreps=layout)
        key = f"layer{i}"
        returns = {dest: output}
        if tece and i == len(core.blocks) - 1:
            returns["s"] = stage.emit("spectrum", "irreps_to_sphere", output)
        spec["blocks"][key] = dict(ops=stage.ops, returns=returns)
        ports[key] = ([source, "attributes", "edge"], [output])
        paths[key] = stage.paths
        source = dest
    spec["output_state"] = source
    for body in spec["blocks"].values():
        for field in ("x", *spec["state"], *(("s",) if tece else ())):
            body["returns"].setdefault(field, field)
    spec["schedule"] = list(spec["blocks"])
    return spec, seed, ports, paths
