"""Directed GemNet interactions on native radial projections and neighbor tables."""

import torch

from ...gemnet.layers import _INV_SQRT_2, _SILU_SCALE
from ..block import BlockState
from .bind import _fn, _instrumented, bind_interactions
from .lower import lower


class _Body:
    """Emit typed scalar operations and resolve parameters on their original owner."""

    def __init__(self, owner, ops):
        self.owner = owner
        self.ops = ops
        self.paths = {}

    def emit(self, label, kind, *args):
        self.ops.append([label, kind, *args])
        return label

    def layer(self, label, path):
        self.paths[label] = path
        return self.owner.get_submodule(path)

    def dense(self, label, value, path):
        layer = self.layer(label, path + ".linear")
        self.emit(label, "linear_no_bias", value, dict(width=layer.out_features, init="he_orthogonal"))
        if self.owner.get_submodule(path).activation is None:
            return label
        active = self.emit(label + "_act", "silu", label)
        return self.emit(label + "_value", "scale", active, _SILU_SCALE)

    def scale(self, label, value, path):
        self.layer(label, path)
        return self.emit(label, "variance_scale", value)

    def residual(self, name, x, delta, scale=_INV_SQRT_2):
        total = self.emit(name + "_sum", "add", x, delta)
        return self.emit(name, "scale", total, scale)

    def stack(self, label, x, path):
        for i, block in enumerate(self.owner.get_submodule(path)):
            value = x
            for j in range(len(block.layers)):
                value = self.dense(f"{label}_{i}_{j}", value, f"{path}.{i}.layers.{j}")
            x = self.residual(f"{label}_{i}", x, value)
        return x

    def edge(self, x, attr, path):
        dst = self.emit("dst", "row_gather", x, "main_receiver")
        src = self.emit("src", "row_gather", x, "main_sender")
        pair = self.emit("endpoints", "concat", dst, src)
        rows = self.emit("edge_input", "concat", pair, attr)
        return self.dense("edge_proj", rows, path + ".dense")

    def atoms(self, label, m, rbf, path):
        prefix = path + "." if path else ""
        gate = self.dense(label + "_gate", rbf, prefix + "dense_rbf")
        msg = self.emit(label + "_msg", "mul", m, gate)
        rows = self.emit(label + "_sum", "node_sum", msg, "main_receiver")
        values = self.scale(label + "_scale", rows, prefix + "scale")
        hidden = self.dense(label + "_dense", values, prefix + "dense")
        return self.stack(label, hidden, prefix + "residuals")


def _views(core):
    embed, orders = core.embed, core.embed.num_spherical
    edges, radial = {}, []
    angles = dict(triplet=dict(source="main", target="main", degrees=orders))
    spec = dict(schema=2, channels=core.dim_embedding, num_rbf=embed.num_rbf, cutoff=core.cutoff_sr,
                edge_convention="receiver_i", vectors=False, state={}, edge_views=edges, angle_views=angles,
                output_mode="feature" if core.head.last_only else "layers", output_state="prediction")
    if core.head.include_nodes:
        request = embed.graph_request
        # Each distinct radius uses its own Gaussian expansion. Reuse an
        # equal-radius field across graph roles, even with unequal caps.
        sources = {core.cutoff_sr: "rbf"}
        for role, view in (("main", request.main), ("aux", request.atom_edge),
                           ("pair", request.atom_atom), ("bridge", request.quadruplet)):
            if view is None:
                continue
            cutoff, limit = view
            edges[role] = dict(cutoff=cutoff, limit=limit)
            if request.symmetric_neighbors:
                edges[role]["limit_mode"] = "symmetric" if role == "main" else "include_ties"
            if cutoff not in sources:
                sources[cutoff] = role + "_radial"
                radial.append(dict(name=sources[cutoff], width=embed.num_rbf))
            if sources[cutoff] != "rbf":
                edges[role]["radial"] = sources[cutoff]
        edges["main"]["reverse" if request.symmetric_neighbors else "mirror"] = True
        if request.use_a2e:
            angles["a2e"] = dict(source="aux", target="main", degrees=orders)
        if request.use_e2a:
            angles["e2a"] = dict(source="main", target="aux", degrees=orders)
    else:
        edges["main"] = dict(cutoff=embed.emb_cutoff, reverse=True)
        angles["triplet"]["images"] = False
        radial.append(dict(name="circular_radial", width=orders * embed.num_rbf))
        if not embed.triplets_only:
            edges["bridge"] = dict(cutoff=embed.int_cutoff, radial="central_radial")
            radial.extend([dict(name="central_radial", width=orders * embed.num_rbf),
                           dict(name="spherical_radial", width=orders**2 * embed.num_rbf)])
    if "bridge" in edges:
        quad = dict(edge="main", bridge="bridge", degrees=orders)
        if not core.head.include_nodes:
            quad.update(images=False, basis="spherical_harmonics")
        spec["torsion_views"] = dict(quad=quad)
    if radial:
        spec["radial_inputs"] = radial
    return spec


def _seed(core, spec, ops):
    embed = core.embed
    oc = core.head.include_nodes
    body = _Body(embed, ops)
    state = spec["state"]
    features = dict(x="x")

    def keep(name, value, width, domain="edges:main"):
        state[name] = dict(domain=domain, irrep="0e", width=width)
        features[name] = value

    def project(name, path, role="main"):
        field = "pair_gate" if name == "pair" else name + "_rbf"
        value = body.dense(name + "_basis", role + "_rbf", path)
        keep(field, value, embed.get_submodule(path).linear.out_features, "edges:" + role)

    def angular(name, path, source, role="main"):
        label = name + "_basis"
        orders, _, width = body.layer(label, path).weight.shape
        options = dict(orders=orders, width=width)
        if oc:
            options["shared"] = True
        else:
            source = body.emit(name + "_rows", "row_gather", source, "main_rows")
        return body.emit(label, "basis_projection", source, options), orders * width

    project("triplet", "mlp_rbf_tint" if oc else "mlp_rbf3")
    project("atom", "mlp_rbf_h")
    project("output", "mlp_rbf_out")
    keep("circular", *angular("angular", "mlp_cbf_tint" if oc else "mlp_cbf3",
                              "main_rbf" if oc else "circular_radial"))
    if "bridge" in spec["edge_views"]:
        project("quad", "mlp_rbf_qint" if oc else "mlp_rbf4")
        if oc:
            weights, _ = angular("bridge_map", "mlp_cbf_qint", "bridge_rbf")
            selected = body.emit("bridge_angles", "row_gather", weights, "quad_center")
            central = body.emit("central_filter", "order_contract", selected, "quad_zonal")
            width = embed.emb_size_cbf
        else:
            # The order-major product R_ln Y_l has one head per degree l.
            # This leaves the original [out, orders * num_rbf] weight intact.
            rows = body.emit("central_rows", "row_gather", "bridge_rbf", "quad_center")
            joint = body.emit("central_joint", "head_mul", "quad_zonal", rows)
            central = body.dense("central_map", joint, "mlp_cbf4")
            width = embed.mlp_cbf4.linear.out_features
        keep("central", central, width, "torsions:quad")
        keep("spherical", *angular("spherical", "mlp_sbf_qint" if oc else "mlp_sbf4",
                                   "main_rbf" if oc else "spherical_radial"))
    if "a2e" in spec["angle_views"]:
        project("a2e", "mlp_rbf_aeint", "aux")
        keep("a2e_cbf", *angular("a2e_angular", "mlp_cbf_aeint", "main_rbf"))
    if "e2a" in spec["angle_views"]:
        project("e2a", "mlp_rbf_eaint")
        keep("e2a_cbf", *angular("e2a_angular", "mlp_cbf_eaint", "aux_rbf"), domain="edges:aux")
    if "pair" in spec["edge_views"]:
        project("pair", "mlp_rbf_aint", "pair")
    keep("bond", body.edge("x", "main_rbf", "edge_emb"), embed.edge_emb.dense.linear.out_features)
    keep("prediction", "prediction", core.dim_embedding, "node")
    return features, body.paths


def _directional(body, tag, path):
    """One angular aggregate, with optional bridge modulation or a node destination."""
    p = "interaction." + path
    label = tag + "_"
    dense = dict(triplet="dense_ba", quad="dense_db").get(tag, "dense")
    value = body.dense(label + "input", "x" if tag == "a2e" else "bond", p + "." + dense)
    if tag == "a2e":
        value = body.emit("a2e_src", "row_gather", value, "aux_sender")
    gate = body.dense(label + "filter", label + "rbf", p + ".mlp_rbf")
    filtered = body.emit(label + "gated", "mul", value, gate)
    value = body.scale(label + "filtered", filtered, p + ".scale_rbf")
    down = body.dense(label + "down", value, p + ".down")
    source = body.emit(label + "neighbors", "row_gather", down, label + "source")
    if tag == "quad":
        gate = body.dense("central_gate", "central", p + ".mlp_cbf")
        product = body.emit("central_product", "mul", source, gate)
        source = body.scale("central_scale", product, p + ".scale_cbf")

    name = label + "bilinear"
    bilinear = body.layer(name, p + ".bilinear")
    radial = dict(triplet="circular", quad="spherical").get(tag, label + "cbf")
    body.emit(name, "angular_bilinear", source, label + "angular", radial, label + "target", bilinear.units_out)
    total = body.scale(label + "scale", name, p + (".scale_sbf" if tag == "quad" else ".scale_cbf"))
    if tag == "e2a":
        pooled = body.emit("e2a_pooled", "node_sum", total, "aux_receiver")
        return body.dense("e2a_up", pooled, p + ".up")
    forward = body.dense(label + "up_ca", total, p + ".up_ca")
    backward = body.dense(label + "up_ac", total, p + ".up_ac")
    reverse = body.emit(label + "reverse", "row_gather", backward, "main_reverse")
    return body.residual(label + "update", forward, reverse)


def _update(block, oc, ops):
    body = _Body(block, ops)
    owner = block.interaction
    path = "interaction." if oc else "interaction.edges."
    skip = body.dense("edge_skip", "bond", path + "dense_ca")
    triplet = _directional(body, "triplet", "trip")
    atoms = "x"
    if oc:
        # OC adds the edge skip before the higher-order terms. T and Q
        # first accumulate their angular contributions and then add it.
        rows = body.emit("with_triplet", "add", skip, triplet)
        if owner.quad is not None:
            rows = body.emit("with_quad", "add", rows, _directional(body, "quad", "quad"))
        if owner.atom_edge is not None:
            update = _directional(body, "a2e", "atom_edge")
            rows = body.emit("with_a2e", "row_residual", rows, update, "aux_sender")
        merged = body.emit("merged", "scale", rows, owner.inv_sqrt_edge)
        if owner.edge_atom is not None:
            atoms = body.emit("with_e2a", "add", atoms, _directional(body, "e2a", "edge_atom"))
        if owner.pair is not None:
            down = body.dense("pair_down", atoms, "interaction.pair.down")
            sender = body.emit("pair_src", "row_gather", down, "pair_sender")
            product = body.emit("pair_outer", "channel_outer", "pair_gate", sender)
            pooled = body.emit("pair_pooled", "node_sum", product, "pair_receiver")
            mixed = body.dense("pair_bilinear", pooled, "interaction.pair.bilinear")
            scaled = body.scale("pair_scale", mixed, "interaction.pair.scale")
            delta = body.dense("pair_up", scaled, "interaction.pair.up")
            atoms = body.emit("with_pair", "add", atoms, delta)
        atoms = body.emit("atom_merged", "scale", atoms, owner.inv_sqrt_atom)
    else:
        if owner.quad is not None:
            triplet = body.emit("with_quad", "add", triplet, _directional(body, "quad", "quad"))
        merged = body.residual("merged", skip, triplet, owner.edges.merge_scale)

    before = body.stack("before", merged, path + "layers_before_skip")
    skip = body.residual("skip", "bond", before)
    edge = body.stack("after", skip, path + "layers_after_skip")
    if oc:
        atoms = body.stack("atom_emb", atoms, path + "atom_emb_layers")
    delta = body.atoms("atom", edge, "atom_rbf", path + "atom_update")
    nodes = body.residual("nodes", atoms, delta)
    feedback = body.edge(nodes, edge, path + "concat")
    update = body.stack("feedback", feedback, path + "residual_m")
    edges = body.residual("edges", edge, update)
    return nodes, edges, body.paths


def _readout(core, key, ops, features, index, head):
    tap = core.head.readouts[index]
    body = _Body(tap, ops)
    path = "update" if core.head.include_nodes else ""
    read = body.atoms("read", features["bond"], features["output_rbf"], path)
    if core.head.include_nodes and tap.n_after:
        read = body.residual("read_join", read, features["x"])
        read = body.stack("read_after", read, "after")
    if index and core.head.last_only:
        # Preserve the zero gradients of unused taps in the native stack.
        joined = body.emit("joined_prediction", "concat", "prediction", read)
        _, read = body.emit(["unused_prediction", "current_prediction"], "split", joined)
    features["prediction"] = read
    head.update({f"{key}.{tag}": f"readouts.{index}.{binding}" for tag, binding in body.paths.items()})


def _inputs(block, oc):
    # Keep this order aligned with GemNetEmbed and GemNetOCEmbed.
    fields = ["bond", "triplet_rbf", "atom_rbf", "circular", "triplet_angular",
              "triplet_target", "triplet_source", "main_reverse", "main_receiver", "main_sender"]
    extra = {}
    if block.quad is not None:
        extra.update(quad_rbf="rbf_q" if oc else "rbf4", central="cbf_q" if oc else "cbf4",
                     spherical="radial_w4", quad_angular="angular4", quad_source="edge_db", quad_target="edge_ca")
    if oc:
        if block.atom_edge is not None:
            extra.update(a2e_rbf="rbf_a2e", a2e_cbf="radial_a2e", a2e_angular="angular_a2e",
                         aux_sender="a2e_sender", a2e_source="a2e_other", a2e_target="a2e_edge")
        if block.edge_atom is not None:
            extra.update(e2a_rbf="rbf_e2a", e2a_cbf="radial_e2a", e2a_angular="angular_e2a",
                         e2a_source="e2a_other", e2a_target="e2a_edge", aux_receiver="e2a_receiver")
        if block.pair is not None:
            extra.update(pair_gate="rbf_a2a", pair_receiver="a2a_i", pair_sender="a2a_j")
    return [*fields, *extra], tuple(extra.values())


def bind(core, cutoff, name):
    spec = _views(core)
    ops = []
    features, seed = _seed(core, spec, ops)
    head, ports, bindings = {}, {}, {}
    _readout(core, "seed", ops, features, 0, head)
    blocks = {"seed": dict(ops=ops, returns=features)}
    oc = core.head.include_nodes
    for i, block in enumerate(core.blocks):
        key = f"layer{i}"
        ops = []
        nodes, edges, bindings[key] = _update(block, oc, ops)
        inputs, block.extra_fields = _inputs(block.interaction, oc)
        ports[key] = inputs, [nodes, edges]
        features = dict({field: field for field in spec["state"]}, x=nodes, bond=edges)
        _readout(core, key, ops, features, i + 1, head)
        blocks[key] = dict(ops=ops, returns=features)
    spec.update(blocks=blocks, schedule=list(blocks))
    bind_interactions(core, name, spec, ports, bindings, seed=seed, head=head)
    if not oc:
        # Native strict subgraphs supply the same rows as the named views.
        providers = {"circular_radial": ("triplet_rbf", "main", False)}
        if "bridge" in spec["edge_views"]:
            providers.update(central_radial=("central_rbf", "bridge", False),
                             spherical_radial=("spherical_rbf", "main", True))
        core.block_recipe["subgraph_radials"] = providers
    else:
        # The MD guard checks the module tree, including the stateless FX graphs.
        core.embed._md_module_types = tuple(type(m) for m in core.embed._tile_modules(core.blocks))
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True


def lower_block(program, inputs, paths):
    return lower(program, inputs, True, bindings=paths, functional_activations=True)


def execute(block, state, ctx, args, extra):
    # Tiled MD and empty main graphs have different native call boundaries.
    if (not state.edge.shape[0] or "oc_triplets" in extra or "quad_tiles" in extra or "packed_triplets" in extra
            or torch.is_autocast_enabled(state.edge.device.type)
            or _instrumented(*block.interaction.modules())):
        return None
    values = (state.edge, *args, *(extra[key] for key in block.extra_fields))
    values = tuple(value.flatten(1) if value.ndim == 3 else value for value in values)
    if not torch.compiler.is_compiling():
        execution = ctx.cache.get(("recipe_execution", block))
        if execution is not None and execution.angle_table is not None:
            values += (execution.angle_table.prepare(ctx, values),)
    nodes, edges = _fn(block, ctx)(block, x=state.scalar, extra=values, n=ctx.num_nodes)
    return BlockState(nodes, state.equi, edges, state.aux)
