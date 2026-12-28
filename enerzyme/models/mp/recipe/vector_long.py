"""Long-range graph, fragment attention and polarizable moments for vector stacks."""

from copy import deepcopy
import math

import torch

from ..block import FnBlock
from .bind import _fn, _instrumented, _template
from .vector_templates import _norm


def _fragments(core, spec, ports, bindings, head):
    graph = core.blocks[core.num_layers]
    if not graph.active:
        raise ValueError("ViSNet-LSRM recipe requires at least one fragment layer")
    spec["fragments"] = dict(
        mode=graph.mode,
        center=graph.center,
        cutoff=graph.cutoff_lr,
        min_nodes=graph.min_nodes_per_group,
        seed=graph.kmeans_random_state,
    )
    spec["output_state"] = "features"
    spec["output_features"] = {"atom_vector_feature": "vectors_out"}
    example = _template("visnet_lsrm")
    spec["state"].update(example["state"])
    blocks = spec["blocks"]
    # The fragment preset starts from zero angular features and does not
    # accept the optional external vectors of the other attention stacks.
    spec.pop("embedding_inputs")
    angular = "angular" if core.lmax == 2 else "v"
    blocks["embed"]["returns"][angular] = angular
    # The native graph stage builds geometry once. Keep the feature projection
    # here so the attention layers can consume the same differentiable links.
    params = dict(width=graph.long_rbf.num_rbf, cutoff=graph.cutoff_lr, trainable=graph.long_rbf.trainable)
    blocks["fragment_graph"] = dict(
        ops=[["long_rbf", "exp_normal", "fragment_distance", params], ["long_rbf_proj", "linear", "long_rbf", "C"]],
        returns=dict(links="long_rbf_proj", short_x="x", short_v="v"),
    )
    if core.lmax == 2:
        # The local stack and short readout keep both angular degrees.
        # Only their Cartesian vector enters the atom-fragment messages.
        spec["vectors"] = True
        spec["state"]["short_v"]["irrep"] = "polynomial:2"
        spec["state"]["quadrupole"] = dict(domain="node", irrep="polynomial_degree:2", width="C")
        spec["output_features"]["atom_l2_feature"] = "quadrupole"
        seed = blocks["fragment_graph"]
        seed["ops"].append([["long_input", "local_l2"], "split_degrees", "angular"])
        seed["returns"].update(short_v="angular", v="long_input")
    bindings["fragment_graph"] = dict(long_rbf="long_rbf", long_rbf_proj="long_rbf_proj")
    ports["fragment_graph"] = (["fragment_distance"], ["long_rbf_proj"])
    template = example["blocks"]["long1"]["ops"][0]["sequence"]
    for index, block in enumerate(core.blocks[core.num_layers + 1 :]):
        module = block.module
        if module.dropout_p:
            raise ValueError("ViSNet-LSRM recipe requires zero fragment dropout")
        key = f"long{index}"
        ops = deepcopy(template)
        paths = {}
        for row in ops:
            label = row[0]
            if label == "score":
                row[-1] = module.num_heads
            elif label == "scaled":
                row[-1] = math.sqrt(module.head_dim)
            elif label in ("pos1", "pos2", "vec1", "vec2"):
                paths[label] = f"module.mlp_{label[:-1]}.{0 if label[-1] == '1' else 2}"
            elif label.startswith("mix"):
                paths[label] = "module.mix." + label[3:]
            elif row[1] in ("layer_norm", "vector_norm", "linear"):
                paths[label] = "module." + label
        blocks[key] = dict(ops=ops, returns=dict(x="x_out", v="v_out"))
        ports[key] = (["links", "fragment_direction"], ["x_out", "v_out"])
        bindings[key] = paths
    # Standalone recipes emit both normalized streams. The bound program
    # stops before these operations and the original native head owns them.
    last = blocks[key]
    last["ops"].extend(
        [
            ["short_norm", "layer_norm", "short_x"],
            ["short_vec_norm", "vector_norm", "short_v", _norm(core.head.short.vec_out_norm)],
            ["long_norm", "layer_norm", "x_out"],
            ["long_vec_norm", "vector_norm", "v_out", _norm(core.head.vec_out_norm_long)],
            ["joined", "concat", "short_norm", "long_norm"],
        ]
    )
    short = "short_vec_norm"
    if core.lmax == 2:
        last["ops"].append([["short_xyz", "short_l2"], "split_degrees", short])
        last["returns"]["quadrupole"] = "short_l2"
        short = "short_xyz"
    last["ops"].append(["joined_v", "concat", short, "long_vec_norm"])
    last["returns"].update(features="joined", vectors_out="joined_v")
    head.update(
        short_norm="short.out_norm",
        short_vec_norm="short.vec_out_norm",
        long_norm="out_norm_long",
        long_vec_norm="vec_out_norm_long",
    )
    for block in blocks.values():
        for field in ("x", "v", *spec["state"]):
            block["returns"].setdefault(field, field)


def _polarization(core, spec, ports, bindings, head):
    """Unroll the moment response with independent weights and one shared operator."""
    block = core.blocks[-1]
    charges = block.charge is not None
    spec["multipoles"] = dict(cutoff=block.cutoff, charges=charges, backend=block.backend)
    if block.switch_width:
        spec["multipoles"]["switch_width"] = block.switch_width
    ops, paths = [], {}

    def emit(name, kind, *args, path=None):
        ops.append([name, kind, *args])
        if path:
            paths[name if isinstance(name, str) else name[0]] = path
        return name

    def project(label, x, path, *, xavier=False):
        def width(value):
            return value if xavier else dict(width=value, init="torch")

        hidden = emit(f"{label}_in", "linear", x, width("2C"), path=path + ".0")
        active = emit(f"{label}_act", "silu", hidden)
        return emit(f"{label}_out", "linear", active, width("C"), path=path + ".2")

    initial = emit("initial", "mul", project("pole", "x", "pole"), "v")
    if charges:
        monopole = emit("monopole", "mul", project("charge", "x", "charge"), "x")
    mu = initial
    for index, layer in enumerate((*block.responses, block.integration)):
        response = layer.q_proj is not None
        prefix = f"responses.{index}" if response else "integration"
        label = f"response{index}" if response else "integration"

        def step(key, *args, path=None):
            return emit(f"{label}_{key}", *args, path=f"{prefix}.{path}" if path else None)

        x = step("norm", "layer_norm", "x", path="layernorm")
        options = _norm(layer.vec_layernorm)
        if charges:
            norm, charge = emit(
                [f"{label}_dipole", f"{label}_charge"],
                "vector_norm",
                mu,
                monopole,
                options,
                path=prefix + ".vec_layernorm",
            )
        else:
            norm = step("dipole", "vector_norm", mu, options, path="vec_layernorm")
        target = project(label + "_pole", x, prefix + ".pole", xavier=True)
        gain = project(label + "_source", x, prefix + ".q_proj") if response else target
        source = step("source", "mul", gain, norm)
        if charges:
            q = step("monopole", "mul", gain, charge)
            field, potential = emit(
                [f"{label}_field", f"{label}_potential"], "multipole_field", source, q, "field_operator"
            )
        else:
            field = step("field", "multipole_field", source, "field_operator")
        if response:
            induced = step("induced", "mul", target, field)
            mu = step("relaxed", "add", mu, induced)
        else:
            energy = step("dipolar", "dot", source, field)
            if charges:
                contribution = step("scalar", "mul", q, potential)
                energy = step("energy", "add", contribution, energy)
            scalar = emit("updated", "add", "x", energy)
    # The charge-aware readout keeps the initial dipole.
    vector = initial if charges else mu
    emit("out_norm", "layer_norm", scalar)
    emit("vec_out_norm", "vector_norm", vector, _norm(core.head.vec_out_norm))
    spec["blocks"]["polarization"] = dict(ops=ops, returns=dict(x="out_norm", v="vec_out_norm", edge="edge"))
    ports["polarization"] = (["field_operator"], [scalar, vector])
    bindings["polarization"] = paths
    head.update(out_norm="out_norm", vec_out_norm="vec_out_norm")


def extend(core, name, spec, ports, bindings, head):
    extend_template = _fragments if name == "visnet_lsrm" else _polarization
    extend_template(core, spec, ports, bindings, head)
    spec["schedule"] = list(spec["blocks"])


def emit_module(graph, op, layer, nodes, owner):
    if op.kind == "exp_normal":
        distance = graph.call_method("squeeze", (nodes[0], -1))
        return graph.call_method("get_rbf", (layer, distance))
    return None


def prepare(block, program, paths):
    return _FragmentStep(block.module, block._fn) if isinstance(block, FnBlock) else block


def _native(features, *modules):
    return torch.is_autocast_enabled(features.device.type) or any(_instrumented(*layer.modules()) for layer in modules)


def fragment_links(block, ctx, distance):
    if _native(distance, block.long_rbf, block.long_rbf_proj):
        return block.long_rbf_proj(block.long_rbf.get_rbf(distance))
    (links,) = _fn(block, ctx)(block, extra=(distance[:, None],))
    return links


class _FragmentStep(FnBlock):
    def forward(self, state, ctx):
        if not ctx.num_nodes or _native(state.scalar, self.module):
            return super().forward(state, ctx)
        ids, atoms, fragments, links, direction = ctx.cache["fragment_graph"]
        scalar, vector = _fn(self, ctx)(
            self,
            x=state.scalar,
            v=state.equi,
            n=ctx.num_nodes,
            extra=(links, direction[:, :, None], ids, atoms, fragments),
            fragment_count=ctx.cache.get("lsrm_fragment_count"),
        )
        return state.with_updates(scalar=scalar, equi=vector)


def polarization_step(block, state, ctx, operator, i, j):
    modules = (block.pole, block.responses, block.integration)
    if block.charge is not None:
        modules += (block.charge,)
    if _native(state.scalar, *modules):
        return None
    scalar, vector = _fn(block, ctx)(block, x=state.scalar, v=state.equi, extra=((operator, i, j),))
    return state.with_updates(scalar=scalar, equi=vector)
