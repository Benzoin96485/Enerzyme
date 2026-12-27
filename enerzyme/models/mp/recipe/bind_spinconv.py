"""Bind the spin grid and both endpoint mixtures to each native edge update."""

import torch

from ..nn.md_kernels import md_cuda_enabled
from .bind import _fn, _instrumented, _template, bind_interactions
from .ir import _instructions
from .lower import lower


def _mixture(path, prefix="", *, project=True):
    layers = dict(gate="mixture", fc1="fc1", u="act", fc2="fc2", stack="act")
    if project:
        layers["fc3"] = "fc3"
    return {prefix + name: f"{path}.{layer}" for name, layer in layers.items()}


def _specialize(body, owner, paths):
    """Derive each exported width from the same live layer used by the binding."""
    for _, line in _instructions(body["ops"], 2):
        name, kind = line[:2]
        if kind == "linear":
            layer = owner.get_submodule(paths[name])
            line[-1] = dict(line[-1], width=layer.out_features)
        elif kind == "species_gates":
            gate = owner.get_submodule(paths[name])
            line[-1] = dict(line[-1], hidden=gate.source.out_features, experts=gate.logits.out_features)
        elif kind == "spin_convolution":
            spin = owner.get_submodule(paths[name])
            line[-1] = dict(width=spin.mid_channels, group_channels=spin.hidden_channels // spin.groups)
        elif kind == "divide":
            line[-1] = owner.divisor


def bind(core, cutoff, name):
    spec = _template(name)
    spec.update(channels=core.dim_embedding, num_rbf=core.num_rbf, cutoff=core.cutoff_sr)
    spec["spin_grid"].update(latitude=core.sphere_size_lat, longitude=core.sphere_size_long,
                             max_neighbors=core.max_num_neighbors)
    if core.embed.projection.angular_smoothing:
        spec["spin_grid"]["angular_smoothing"] = core.embed.projection.angular_smoothing
    spec["state"]["bond"]["width"] = core.hidden_channels
    spec["state"]["radial"]["width"] = core.mid_hidden_channels
    spec["state"]["energy"]["width"] = core.mid_hidden_channels
    seed = dict(distance="distance_map", first="init_fc1", a="act", second="init_fc2", h="act",
                **_mixture("init_mix"))
    head = _mixture("mixture", project=False)
    paths = dict(spin="message.spin", dist1="message.dist1", dist_act="message.act",
                 dist2="message.dist2", h="message.act", **_mixture("message.mix_spin", "sp_"),
                 **_mixture("message.mix_out"))
    _specialize(spec["blocks"]["seed"], core.embed, seed)
    _specialize(spec["blocks"]["pool"], core.head, head)
    for key in ("update", "second"):
        _specialize(spec["blocks"][key], core.blocks[0], paths)
    blocks, ports = {}, {}
    for index, block in enumerate(core.blocks):
        key = f"layer{index}"
        body = spec["blocks"]["second" if block.residual else "update"]
        blocks[key] = body
        ports[key] = (["bond", "radial", "spin_frame"], [body["returns"]["bond"]])
    # The embedding reuses the selected radial rows and participates in
    # the same gate rewrite. Only the updates consume a frame sample.
    spec["blocks"] = dict(seed=spec["blocks"]["seed"], **blocks, pool=spec["blocks"]["pool"])
    spec["schedule"] = ["seed", *(f"layer{i}" for i in core.schedule), "pool"]
    bind_interactions(core, name, spec, ports, dict.fromkeys(ports, paths), seed=seed, head=head,
                      embedding_program="seed", embedding_ports=([], ["distance", "fc3"]))
    if core.embed._scaled_basis is not None:
        # initialize receives this basis after selecting the capped graph.
        # The ordinary rbf is only a shape check on this path.
        core.block_recipe["radial_sources"] = {"rbf": "scaled_rbf"}
    core._joint_cuda_force_inference = True


def _emit(graph, op, layer, nodes, owner):
    if op.kind == "spin_convolution":
        # The projection includes the selected graph and per-step interpolation.
        return graph.call_method("__call__", (layer, nodes[0]), {"projection": nodes[1]})
    return None


def lower_block(program, inputs, paths):
    return lower(program, inputs, True, bindings=paths, emit_bound_module=_emit)


def initialize(embed, ctx, atoms, basis, receiver, sender):
    if (torch.is_autocast_enabled(basis.device.type)
            or (not torch.compiler.is_compiling() and md_cuda_enabled(basis))
            or _instrumented(*embed.init_mix.modules())):
        return None
    return _fn(embed, ctx)(embed, x=atoms, rbf=basis, i=receiver, j=sender)


def execute(block, state, ctx, projection):
    # Large MD calls can tile the grid and checkpoint the expert matrices.
    if (torch.is_autocast_enabled(state.edge.device.type)
            or (not torch.compiler.is_compiling() and md_cuda_enabled(state.edge))
            or _instrumented(*block.message.modules())):
        return None
    distance_embed, atoms, receiver, sender = ctx.cache["spin_graph"][:4]
    messages, = _fn(block, ctx)(
        block, x=atoms, extra=(state.edge, distance_embed, projection), i=receiver, j=sender,
    )
    return state.with_updates(edge=messages)
