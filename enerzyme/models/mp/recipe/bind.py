"""Lower a shipped block against the original preset's parameter tree.

The embedding, feature head, optimizer order and layer stack remain native.
The generated graph has no copies of parameters, even for tied interactions.
"""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from ..._e3nn_codegen import IRREPS_PRESETS
from ...newtonnet.interaction import NewtonBlock
from ...painn.interaction import PaiNNBlock
from ..block import BlockState, InteractionBlock
from ..dataflow import Dataflow
from ..nn.activation import BaseScaledTemperedActivation, ShiftedSoftplus, Swish
from ..nn.guards import can_inline, has_hooks
from ..nn.md_kernels import md_cuda_enabled
from .ir import Port, check_recipe, load_recipe, modelhub_entry
from .lower import lower
from .optimize import plan, split_radial, subprogram


def _template(name):
    path = Path(__file__).parents[3] / "config" / f"recipe_{name}.yaml"
    return modelhub_entry(load_recipe(path))["build_params"]["recipe"]


def bind_training_backends(core, overrides):
    """Record only the derivative backend changes introduced by the binding."""
    core._force_training_backends = {**getattr(core, "_force_training_backends", {}), **overrides}
    core.block_recipe["training_backends"] = {
        f"{device}_{dtype}": backend for (device, dtype), backend in overrides.items()
    }


def drop_path(ops, paths, source, layer, path):
    """Each call draws a fresh mask from the same native stochastic-depth module."""
    if layer is None:
        return source
    name = source + "_path"
    paths[name] = path
    ops.append([name, "graph_drop_path", source, layer.drop_prob])
    return name


def concat_ports(ops, prefix, columns):
    """Emit the public binary form. The planner can join a private chain."""
    result, *tail = columns
    for k, column in enumerate(tail):
        label = f"{prefix}_{k}"
        ops.append([label, "concat", result, column])
        result = label
    return result


def _check_paths(owner, paths, label):
    """A binding can refer to a submodule, a parameter or a buffer."""
    for path in paths.values():
        parent, _, name = path.rpartition(".")
        if not hasattr(owner.get_submodule(parent), name):
            raise ValueError(f"missing native path {path} in {label}")


def _step_source(name, channels, radial, cutoff, specialize=None, **options):
    # These presets repeat a homogeneous template. The native schedule
    # independently controls depth and sharing.
    spec = _template(name)
    body = spec["blocks"][spec["schedule"][0]]
    if any(other != body for other in spec["blocks"].values()):
        raise ValueError(f"{name} no longer has a single interaction template")
    spec.update(channels=channels, num_rbf=radial, cutoff=cutoff, blocks={"step": body}, schedule=["step"], **options)
    if specialize is not None:
        specialize(body["ops"])
    return spec


def _plan_step(spec):
    _, programs = check_recipe(spec)
    program, rewrites = plan(programs["step"], True)
    return spec, program, rewrites


def residual_template(core, name, cutoff, num_rbf, *, feature_mode):
    """Expand the residual interaction template for independent per-layer weights."""
    if cutoff is None:
        from ...presets import default_params

        cutoff = default_params(name)[0]["cutoff_sr"]
    spec = _template(name)
    body = spec["blocks"]["layer0"]
    keys = [f"layer{i}" for i in range(len(core.blocks))]
    spec.update(channels=core.dim_feature_out, num_rbf=num_rbf, cutoff=cutoff,
                blocks={key: body for key in keys}, schedule=[keys[i] for i in core.schedule])
    if core.output_mode == "direct":
        if core.shallow_ensemble_size > 1:
            spec["readout"]["ensemble_size"] = core.shallow_ensemble_size
    else:
        del spec["readout"]
        spec["output_mode"] = feature_mode
    return spec


def activation_op(op, activation, kind, params):
    """Describe a native scalar activation, preserving learned scales and temperatures."""
    name, _, source = op
    if activation is None:
        return [name, "scale", source, 1.0]
    if isinstance(activation, ShiftedSoftplus) and activation.simple:
        return [name, "shifted_softplus", source]
    if isinstance(activation, torch.nn.SiLU) or isinstance(activation, Swish) and activation.simple:
        return [name, "silu", source]
    if isinstance(activation, BaseScaledTemperedActivation):
        key = "shifted_softplus" if kind == "ssp" else kind
        return [name, "tempered", source, dict(kind=key, params=dict(params))]
    raise ValueError(f"unsupported recipe activation {kind!r}")


def activated_projections(program, paths, *, only=None):
    """Let each native DenseLayer apply its own activation, including any hooks."""
    flow = Dataflow(program.ops, program.returns)
    aliases, ops = {}, []
    for op in program.ops:
        activation = op.kind in ("silu", "shifted_softplus", "tempered") or (op.kind == "scale" and op.literal == 1.0)
        if activation and (only is None or op.name in only):
            source, = op.inputs
            if not flow.private(source, "linear", "linear_no_bias"):
                raise ValueError(f"expected one activated projection for {op.name}")
            if source in paths:
                aliases[op.name] = source
            elif op.name in paths and ops and ops[-1].name == source:
                # PaiNN names the native DenseLayer after its activated output.
                ops[-1] = replace(ops[-1], outputs=op.outputs)
            else:
                raise ValueError(f"missing activated projection binding for {op.name}")
        else:
            ops.append(replace(op, inputs=tuple(aliases.get(k, k) for k in op.inputs)))
    return replace(program, ops=ops, returns=tuple(aliases.get(k, k) for k in program.returns))


def with_neighbor_scale(program, kind):
    """Use the embedding's live neighbor factor in place of exported constants."""
    ports = dict(program.ports, _neighbor_scale=Port("node", "0e", 1))
    ops = [
        replace(op, kind="mul", inputs=(*op.inputs, "_neighbor_scale"), literal=None)
        if op.kind == kind else op for op in program.ops
    ]
    return replace(program, ops=ops, ports=ports)


def _instrumented(*modules):
    # Preserve the original call boundaries for container hooks.
    if torch.compiler.is_compiling():
        return any(has_hooks(m) for m in modules)
    return not all(can_inline(m) for m in modules)


def _radial_cache(ctx):
    return ctx.cache if not torch.compiler.is_compiling() and "_projection_group" in ctx.cache else None


def _sender_indices(ctx):
    # PaiNN and spherical attention use Python indexing. Convert negative
    # senders once per graph before handing them to index_select.
    j = ctx.sender
    return ctx.cached("_recipe_sender_indices", lambda: torch.where(j < 0, j + ctx.num_nodes, j))


class _ScalarStep(InteractionBlock):
    def __init__(self, source, fn):
        super().__init__(source.message, source.update, source.aggregate)
        self.fn = fn

    def named_radial_projections(self):
        if can_inline(self):
            first = self.message.radial_projection()
            if first is not None:
                yield "rbf", first

    def forward(self, state, ctx):
        if (_instrumented(self.message, self.message.filter, self.aggregate, self.update, self.update.net)
                or (not torch.compiler.is_compiling() and not self.training and md_cuda_enabled(state.scalar))):
            return super().forward(state, ctx)
        (scalar,) = _fn(self, ctx)(self, rbf=ctx.rbf, window=state.edge, x=state.scalar,
                            i=ctx.receiver, j=ctx.sender, n=ctx.num_nodes, radial_cache=_radial_cache(ctx))
        return BlockState(scalar, state.equi, state.edge, state.aux)


class _VectorStep(PaiNNBlock):
    def __init__(self, source, fn):
        super().__init__(source.message, source.update)
        self.fn = fn

    def forward(self, state, ctx):
        if _instrumented(self.message, self.update, self.message.interatomic_context_net,
                         self.update.intraatomic_context_net):
            return super().forward(state, ctx)
        scalar, vector = _fn(self, ctx)(self, x=state.scalar, v=state.equi, extra=state.edge,
                                 unit=ctx.unit(), i=ctx.receiver, j=_sender_indices(ctx), n=ctx.num_nodes)
        return BlockState(scalar, vector, state.edge[1:] if len(state.edge) > 1 else state.edge)


def _scalar_source(core):
    first = core.blocks[0].message
    channels = first.pre.in_features
    filters = first.pre.out_features

    def specialize(ops):
        for op in ops:
            if op[0] in ("w0", "w2", "h"):
                op[-1] = filters

    return _step_source("schnet", channels, first.filter[0].in_features, core.embed.envelope.cutoff, specialize)


def _scalar(core):
    spec, program, edits = _plan_step(_scalar_source(core))
    paths = dict(w0="message.filter.0", w1="message.filter.1", w2="message.filter.2", h="message.pre",
                 s1="update.net.0", s2="update.net.1", delta="update.net.2")
    return _ScalarStep, lower(program, (), True, bindings=paths), paths, spec, edits


def _vector_source(core):
    first = core.blocks[0]
    embed = core.embed

    def specialize(ops):
        for line in ops:
            if line[1] == "norm":
                line[-1] = first.update.epsilon
        if not first.message.propagate_vectors:
            index = next(k for k, line in enumerate(ops) if line[0] == "dv")
            ops[index:index + 1] = [["direct", "mul", "a", "direction"], ["dv", "sum_receiver", "direct"]]
        if not first.update.use_vector_scalar_product:
            ops[:] = [line for line in ops if line[0] not in ("inner", "product", "delta")]
            next(line for line in ops if line[0] == "x_out")[-1] = "shift"

    return _step_source("painn", embed.width, embed.num_rbf, embed.cutoff, specialize,
                        schema=2, window_input="cutoff_values_sr")


def _vector(core):
    spec, program, edits = _plan_step(_vector_source(core))
    # The native embedding projects all layers together and passes a tuple
    # of views. Take the boundary after applying the radial window.
    radial, program = split_radial(program)
    if radial is None or radial.returns != ("w",) or [op.kind for op in radial.ops] != ["linear", "mul"]:
        raise ValueError("PaiNN expects one radial projection followed by a window")
    paths = dict(activated="message.interatomic_context_net.0", h="message.interatomic_context_net.1",
                 mixed="update.mu_channel_mix", act="update.intraatomic_context_net.0",
                 coeff="update.intraatomic_context_net.1")
    return _VectorStep, lower(activated_projections(program, paths), radial.returns, True, bindings=paths), paths, spec, edits


class _NewtonStep(NewtonBlock):
    def __init__(self, source, fn):
        super().__init__(source.module)
        self.fn = fn

    def radial_projection(self):
        layer = self.module.phi_rbf
        if type(layer) is torch.nn.Linear and all(can_inline(m) for m in (self, self.module, layer)):
            return layer
        return None

    def forward(self, state, ctx):
        if _instrumented(self.module, *[m for m in self.module.children() if isinstance(m, torch.nn.Sequential)]):
            return super().forward(state, ctx)
        args = dict(x=state.scalar, v=state.equi, rbf=ctx.rbf, window=state.edge, unit=ctx.unit(),
                    i=ctx.receiver, j=ctx.sender, n=ctx.num_nodes, radial_cache=_radial_cache(ctx))
        if self.paper:
            extra = state.aux["displacement"], state.aux["latent"].unsqueeze(-1)
            atom, force, displacement, latent = _fn(self, ctx)(self, extra=extra, **args)
            return BlockState(atom, force, state.edge, {"displacement": displacement, "latent": latent.squeeze(-1)})
        atom, force = _fn(self, ctx)(self, **args)
        return BlockState(atom, force, state.edge)


def _newton(core):
    paper = core.variant == "paper"
    embed = core.embed
    spec = _step_source("newtonnet" if paper else "newtonnet_repo", embed.width, embed.num_rbf,
                        embed.cutoff, window_exponent=embed.order)
    spec, program, edits = _plan_step(spec)
    paths = {"radial": "module.phi_rbf"}
    mlps = {"a": "phi_a"}
    if paper:
        paths["magnitude"] = "module.phi_force"
        mlps.update(f="phi_f", r="phi_r", ext="phi_r_ext", u="phi_u")
    else:
        paths["mixed"] = "module.equiv_update"
        mlps.update(dir="equiv_direction", gate="equiv_neighbor")
    for key, attr in mlps.items():
        for idx, suffix in enumerate(("_hidden", "_act", "")):
            label = "dir_gate" if key == "dir" and not suffix else key + suffix
            paths[label] = f"module.{attr}.{idx}"
    extra = ("displacement", "latent") if paper else ()
    return _NewtonStep, lower(program, extra, True, bindings=paths), paths, spec, edits


_HOMOGENEOUS = {"schnet": _scalar, "painn": _vector, "newtonnet": _newton}
SPHERICAL_PRESETS = {"so3krates", "so3lr", "efa", "so3lr_efa"}
MATERIAL_PRESETS = {"m3gnet", "mattersim"}
LINE_PRESETS = {"alignn", "chgnet"}
SO2_PRESETS = {"escn", "esen", "equiformer_v2", "equiformer_v3"}
FOCUS_PRESETS = {"dpa4", "dpa4c"}
CLUSTER_PRESETS = {"tace", "tece"}
VECTOR_PRESETS = {"et", "quinnet", "visnet", "freecg", "visnet_lsrm", "visnet_pima"}
TENSOR_PRESETS = {"tensornet", "tensornet2"}
E2FORMER_PRESETS = {"e2former", "e2former_lsr", "e2former_v2"}
E2ROLE_PRESETS = {"e2former_v3", "e2former_v3_flash"}
INTERACTION_PRESETS = (SO2_PRESETS | FOCUS_PRESETS | CLUSTER_PRESETS | VECTOR_PRESETS | TENSOR_PRESETS
                       | E2FORMER_PRESETS | E2ROLE_PRESETS
                       | {"alphanet", "camp", "facto", "geodite", "penne"}
                       | {"equiformer", "equflashv2", "gemnet", "gemnet-q", "gemnet-oc"}
                       | {"dpa3", "spinconv", "allscaip", "hyff"}
                       | {"physnet", "spookynet", "xpainn", "allegro", "grace", "leftnet", "reann", "equireann"})
PATH_PRESETS = {"dimenet", "dimenet++"}
BINDINGS = (_HOMOGENEOUS.keys() | SPHERICAL_PRESETS | MATERIAL_PRESETS | LINE_PRESETS
            | INTERACTION_PRESETS | PATH_PRESETS | IRREPS_PRESETS | {"cace", "tucip"})


def embedding_paths(binding, program):
    """Select live operands when a single template spans native and lowered stages."""
    paths = binding["embedding_bindings"]
    if binding["embedding_program"] != binding.get("interaction_program"):
        return paths
    return {key: paths[key] for op in program.ops for key in op.outputs if key in paths}


def interactions(binding, *, include_embedding=False):
    """Extract the scheduled blocks and any separately lowerable embedding."""
    spec = binding["template"]
    _, programs = check_recipe(spec)
    parts = {
        name: subprogram(programs[binding.get("interaction_program", name)], outputs, inputs=inputs)
        for name, (inputs, outputs) in binding["interaction_ports"].items()
    }
    if include_embedding and "embedding_program" in binding:
        key = binding["embedding_program"]
        inputs, outputs = binding["embedding_ports"]
        parts[key] = subprogram(programs[key], outputs, inputs=inputs)
    return parts


def register_stage(core, key, owner, source, extra, paths, *, outputs=None, inputs=(), attr="fn",
                   functional_activations=False, radial_sources=None, activated=False, layout=None):
    """Describe a live FX call independently of block and parameter ownership."""
    binding = core.block_recipe
    stages = binding.setdefault("stages", {})
    if key in stages or any((stage["owner"], stage["attr"]) == (owner, attr) for stage in stages.values()):
        raise ValueError(f"duplicate recipe stage {key} or target {owner}.{attr}")
    if source not in binding["template"]["blocks"] or (inputs and outputs is None):
        raise ValueError(f"invalid source or boundary for recipe stage {key}")
    if not isinstance(getattr(core.get_submodule(owner), attr, None), torch.fx.GraphModule):
        raise ValueError(f"missing graph at {owner}.{attr}")
    stages[key] = dict(owner=owner, attr=attr, source=source, paths=paths, extra=tuple(extra),
                       inputs=tuple(inputs), outputs=None if outputs is None else tuple(outputs),
                       activated=activated, functional_activations=functional_activations,
                       radial_sources=radial_sources, layout=layout)


def install_stages(core, family, stages, program, paths, extra, outputs, *, inputs=(),
                   activated=False, functional_activations=False, layout=None):
    """Lower a repeated fragment once and register the live owner of each call."""
    fragment = subprogram(program, outputs, inputs=inputs)
    if activated:
        fragment = activated_projections(fragment, paths)
    fragment, edits = plan(fragment, True)
    fn = lower(fragment, extra, True, bindings=paths, functional_activations=functional_activations)
    for index, (key, path, source) in enumerate(stages):
        owner = core.get_submodule(path)
        _check_paths(owner, paths, f"{core.architecture} {key}")
        owner.fn = deepcopy(fn) if index else fn
        register_stage(core, key, path, source, extra, paths, outputs=outputs, inputs=inputs,
                       activated=activated, functional_activations=functional_activations, layout=layout)
    info = core.block_recipe
    if family == "seed":
        info["embedding_bindings"] = paths
    else:
        info["bindings"][family] = paths
    info["rewrites"].extend(edits)


def stage_programs(binding):
    """Cut the checked, pre-optimization graphs at the same boundaries as the preset."""
    _, blocks = check_recipe(binding["template"])
    programs = {}
    for name, stage in binding["stages"].items():
        program = blocks[stage["source"]]
        if stage["outputs"] is not None:
            program = subprogram(program, stage["outputs"], inputs=stage["inputs"])
        if stage["activated"]:
            program = activated_projections(program, stage["paths"])
        programs[name] = program
    return programs


def lower_stage(program, stage):
    if "x" in program.ports and program.ports["x"].domain == "cloud":
        from .clouds import lower_clouds

        return lower_clouds(program)
    return lower(program, stage["extra"], True, bindings=stage["paths"],
                 functional_activations=stage["functional_activations"], radial_sources=stage["radial_sources"])


def execution_key(block, attr):
    return ("recipe_execution", block) if attr == "fn" else ("recipe_execution", block, attr)


def _fn(block, ctx, attr="fn"):
    code = None if torch.compiler.is_compiling() else ctx.cache.get(execution_key(block, attr))
    return getattr(block, attr) if code is None else code.fn


def interaction_adapter(name):
    """Use one adapter for preset construction and every measured alternative."""
    if name in SO2_PRESETS:
        from . import bind_so2 as adapter
    elif name in E2FORMER_PRESETS:
        from . import bind_e2former as adapter
    elif name in E2ROLE_PRESETS:
        from . import bind_e2roles as adapter
    elif name == "dpa3":
        from . import bind_dpa3 as adapter
    elif name == "allscaip":
        from . import bind_allscaip as adapter
    elif name == "spinconv":
        from . import bind_spinconv as adapter
    elif name == "hyff":
        from . import bind_hyff as adapter
    elif name == "physnet":
        from . import bind_physnet as adapter
    elif name == "spookynet":
        from . import bind_spookynet as adapter
    elif name in ("reann", "equireann"):
        from . import bind_orbital as adapter
    elif name == "allegro":
        from . import bind_allegro as adapter
    elif name == "grace":
        from . import bind_grace as adapter
    elif name in ("gemnet", "gemnet-q", "gemnet-oc"):
        from . import bind_gemnet as adapter
    elif name == "geodite":
        from . import bind_geodite as adapter
    elif name == "camp":
        from . import bind_camp as adapter
    elif name == "facto":
        from . import bind_facto as adapter
    elif name == "penne":
        from . import bind_penne as adapter
    elif name == "equiformer":
        from . import bind_equiformer as adapter
    elif name == "equflashv2":
        from . import bind_equflashv2 as adapter
    elif name in ("leftnet", "alphanet"):
        from . import bind_leftnet as adapter
    elif name == "xpainn":
        from . import bind_xpainn as adapter
    elif name in FOCUS_PRESETS:
        from . import bind_focus as adapter
    elif name in CLUSTER_PRESETS:
        from . import bind_cluster as adapter
    elif name in VECTOR_PRESETS:
        from . import bind_vector as adapter
    elif name in TENSOR_PRESETS:
        from . import bind_tensor as adapter
    else:
        raise ValueError(f"no interaction adapter for {name!r}")
    return adapter


def bind_interactions(core, name, spec, ports, bindings, *, seed, head=None, prepare=None,
                      interaction_program=None, embedding_program=None, embedding_ports=None, boundary=None):
    """Resolve the declared boundary once for execution, rewriting and calibration."""
    _check_paths(core.embed, seed, "embedding")
    if len(ports) != len(core.blocks) or ports.keys() != bindings.keys():
        raise ValueError(f"{name} requires ports and native bindings for each block")
    info = dict(
        preset=name,
        template=spec,
        schedule=core.schedule.copy(),
        bound_blocks=list(range(len(core.blocks))),
        bindings=bindings,
        embedding_bindings=seed,
        interaction_ports=ports,
        rewrites=[],
    )
    if interaction_program is not None:
        # Slices of a single checked program can have different state types
        # at each boundary (e.g. a growing history or changing irreps).
        info["interaction_program"] = interaction_program
    if boundary:
        # These declarations describe native inputs and parameter owners.
        # The checker must still verify the IR and live providers separately.
        info["boundary"] = boundary
    if head is not None:
        _check_paths(core.head, head, "head")
        info["head_bindings"] = head
    lower_block = interaction_adapter(name).lower_block
    if embedding_program is not None:
        if embedding_program in ports or embedding_ports is None:
            raise ValueError("an embedding program needs distinct ports outside the interaction schedule")
        info.update(embedding_program=embedding_program, embedding_ports=embedding_ports)
    programs = interactions(info, include_embedding=True)
    if embedding_program is not None:
        embedding, edits = plan(programs.pop(embedding_program), True)
        core.embed.fn = lower_block(embedding, embedding_ports[0], embedding_paths(info, embedding))
        info["rewrites"].extend(f"{embedding_program}: {edit}" for edit in edits)
    for index, (key, program) in enumerate(programs.items()):
        block, paths = core.blocks[index], bindings[key]
        if prepare is not None:
            block = core.blocks[index] = prepare(block, program, paths)
        _check_paths(block, paths, key)
        optimized, edits = plan(program, True)
        block.fn = lower_block(optimized, ports[key][0], paths)
        info["rewrites"].extend(f"{key}: {edit}" for edit in edits)
    core.block_recipe = info
    core._native_empty_short_range_forces = True


def bind_recipe_blocks(core, preset=None, *, cutoff=None):
    """Select a preset adapter once, before any hooks or execution plans are installed."""
    name = preset or getattr(core, "architecture", None)
    allow_empty = name in TENSOR_PRESETS or name in ("cace", "alignn", "reann", "equireann", "allscaip")
    if name not in BINDINGS or (not core.blocks and not allow_empty):
        raise ValueError(f"block_backend recipe requires a supported nonempty preset, got {name!r}")
    if name == "tucip":
        from .clouds import bind

        bind(core)
        return
    if name in INTERACTION_PRESETS:
        interaction_adapter(name).bind(core, cutoff, name)
        return
    if name in IRREPS_PRESETS:
        from .bind_irreps import bind_irreps

        bind_irreps(core, cutoff, name)
        return
    if name in PATH_PRESETS:
        from .bind_path import bind_path

        bind_path(core)
        return
    if name in LINE_PRESETS:
        from .bind_line import bind_line

        bind_line(core)
        return
    if name in MATERIAL_PRESETS:
        from .bind_material import bind_material

        bind_material(core)
        return
    if name == "cace":
        from .bind_density import bind_density

        bind_density(core)
        return
    if name in SPHERICAL_PRESETS:
        from .bind_spherical import bind_spherical_blocks

        bind_spherical_blocks(core, name)
        return
    step, fn, paths, spec, edits = _HOMOGENEOUS[name](core)
    if spec["edge_convention"] != core.requires.edge_convention:
        raise ValueError("recipe and preset disagree on the edge convention")
    indices = []
    for index, old in enumerate(core.blocks):
        # Optional atomwise normalizations are separate schedule entries.
        if step is _NewtonStep and not isinstance(old, NewtonBlock):
            continue
        indices.append(index)
        for path in paths.values():
            old.get_submodule(path)
        bound = step(old, deepcopy(fn) if index else fn)
        if [(k, id(p)) for k, p in bound.named_parameters()] != [(k, id(p)) for k, p in old.named_parameters()]:
            raise ValueError("recipe binding changed the parameter order")
        core.blocks[index] = bound
    core.block_recipe = dict(preset=name, template=spec, schedule=core.schedule.copy(), bound_blocks=indices,
                             bindings=paths, rewrites=edits)
    if name == "painn":
        core.block_recipe["radial"] = dict(path="embed.filter_net", shared=core.embed.shared_filters,
                                            slice_width=3 * core.embed.width, output="w")

    for index in indices:
        key, owner = f"step{index}", f"blocks.{index}"
        if name == "painn":
            register_stage(core, key, owner, "step", ("w",), paths, outputs=("x_out", "v_out"),
                           inputs=("w",), activated=True)
        else:
            extra = ("displacement", "latent") if name == "newtonnet" and core.variant == "paper" else ()
            register_stage(core, key, owner, "step", extra, paths)
