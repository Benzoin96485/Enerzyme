"""Validate a live FX realization, its stage interfaces and grouped radial reads."""

from collections import defaultdict
from types import CodeType

from torch import fx, nn

from ..nn.guards import can_inline
from ..nn.radial_projection import projection_key
from .algebra_preservation import _require, _same
from .lower import _affine_sum, _project_or_read, affine_sums, lower, radial_names
from .optimize import plan, split_radial


def _bytecode(code):
    # FX embeds synthetic filenames and line numbers. Compare executable
    # instructions and constants independently of those source locations.
    return (code.co_code, code.co_names, code.co_varnames, code.co_freevars,
            tuple(_bytecode(c) if isinstance(c, CodeType) else c for c in code.co_consts))


def _wiring(fn):
    positions = {}
    for node in fn.graph.nodes:
        args = fx.node.map_arg((node.args, node.kwargs), lambda x: ("input_node", positions[x]))
        positions[node] = len(positions)
        yield node.op, node.target, args


def _match(fn, expected):
    _require(isinstance(fn, fx.GraphModule) and can_inline(fn) and can_inline(expected),
             "Instrumented or missing FX function.")
    _require(_same(list(_wiring(fn)), list(_wiring(expected))), "Different live FX operands or outputs.")
    _require(fn.code == expected.code and _same(_bytecode(fn.forward.__code__), _bytecode(expected.forward.__code__)),
             "Different executable FX code.")
    for name in expected.forward.__code__.co_names:
        value = expected.forward.__globals__.get(name)
        if callable(value):
            _require(fn.forward.__globals__.get(name) is value, f"Replaced FX callable {name}.")
    for key in ("enerzyme_extra_inputs", "enerzyme_unused_views"):
        _require(_same(fn.meta.get(key), expected.meta.get(key)), f"Stale FX metadata for {key}.")
    return dict(nodes=len(fn.graph.nodes), inputs=[n.target for n in fn.graph.nodes if n.op == "placeholder"],
                extra=list(fn.meta.get("enerzyme_extra_inputs", ())))


def bound(core, name, source, target, paths, fn):
    from .bind import interaction_adapter, lower_stage
    from .irreps_templates import lower_products

    binding = core.block_recipe
    if "stages" in binding:
        stage = binding["stages"][name]
        expected = lower_stage(target, stage)
    elif "irreps_ports" in binding:
        if name == "embedding":
            expected = lower(target, (), True, bindings=paths)
        else:
            expected = lower_products(target, binding["irreps_ports"][name][0], paths)
    else:
        ports = (binding["embedding_ports"] if name == binding.get("embedding_program")
                 else binding["interaction_ports"][name])
        # These adapters specialize the typed cut inside lower_block. Feed
        # them the cut before substitution. The target has been separately
        # compared with the substituted program by boundary_preservation.
        program = plan(source, True)[0] if "boundary" in binding else target
        expected = interaction_adapter(binding["preset"]).lower_block(program, ports[0], paths)
    proof = _match(fn, expected)
    proof["returns"] = list(target.returns)
    return proof


def _radial_boundary(target, radial, dynamic):
    fixed = {"rbf", "window"}
    for op in radial.ops:
        _require(fixed.issuperset(op.inputs) and op.kind not in ("dropout", "graph_drop_path"),
                 "A cached projection depends on changing inputs.")
        fixed.update(op.outputs)
    produced = [k for op in radial.ops for k in op.outputs]
    reads = set(target.returns).union(*(op.inputs for op in dynamic.ops))
    _require(radial.returns == tuple(k for k in produced if k in reads)
             and dynamic.returns == target.returns
             and radial.ops == [op for op in target.ops if op.name in produced]
             and dynamic.ops == [op for op in target.ops if op.name not in produced],
             "Different radial split, transfer slots or returns.")


def inline(core, spec, state, saved, name, target, index):
    from .clouds import lower_clouds
    from .core import RecipeBlock, _RoutedBlock, _SpinBlock, matches_window

    block = core.blocks[index]
    if "clouds" in spec:
        return dict(_match(block.fn, lower_clouds(target)), returns=list(target.returns))
    cls = _SpinBlock if "spin_grid" in spec else _RoutedBlock if "roles" in spec else RecipeBlock
    extra = tuple((k, p.domain == "edge") for k, p in state.items() if k not in ("x", "v"))
    _require(type(block) is cls and can_inline(block) and block.vectors == ("v" in state)
             and _same(block.extra, extra) and _same(block.fixed_inputs, target.fixed_inputs)
             and block.cutoff == target.cutoff and matches_window(block, spec, target.cutoff)
             and getattr(block, "route", None) == spec["blocks"][name].get("route"),
             "Different block, state order, fixed inputs, window or edge subset.")
    optimize = saved["optimize"]
    shared = spec["schedule"].count(name) > 1
    radial, dynamic = split_radial(target) if shared else (None, target)
    key = ("recipe_radial", name) if optimize and radial is not None else None
    _require((block.radial is None) == (radial is None) and _same(block.cache_key, key)
             and saved["blocks"][name]["cache_radial"] == (key is not None)
             and _same(block.radial_inputs, {} if radial is None else radial_names(radial, optimize))
             and _same(block.fn_inputs, radial_names(dynamic, optimize))
             and _same(block.affine_sums, affine_sums(dynamic)), "Different radial owner, field or cache key.")
    transfers = [k for k, _ in extra] + list(target.fixed_inputs)
    radial_proof = None
    if radial is not None:
        _radial_boundary(target, radial, dynamic)
        expected = lower(radial, (), optimize, radial_only=True, replay_owner=block.radial)
        radial_proof = dict(_match(block.radial, expected), returns=list(radial.returns))
        transfers.extend(radial.returns)
    expected = lower(dynamic, transfers, optimize, fuse_edges=saved["fuse_edges"], replay_owner=block.fn)
    return dict(_match(block.fn, expected), extra=transfers, radial=radial_proof, returns=list(target.returns))


def _reads(owner, fn, extra):
    """Resolve actual cache accesses, including the value used on a miss."""
    import operator

    def resolve(node):
        if node.op == "get_attr":
            return fn.get_submodule(node.target)
        if node.op == "placeholder" and node.target == "owner":
            return owner
        if node.op == "call_function" and node.target in (getattr, operator.getitem):
            parent, key = node.args
            return resolve(parent)._modules[str(key)]
        raise ValueError("Indirect projection owner.")

    for node in fn.graph.nodes:
        if node.op != "call_function" or node.target not in (_affine_sum, _project_or_read):
            continue
        module, value, *_, cache, field = node.args
        if field is None:
            continue
        _require(cache.op == "placeholder" and cache.target == "radial_cache", "Unrecognized projection cache.")
        if value.op == "placeholder" and value.target == "rbf":
            source = "rbf"
        else:
            _require(value.op == "call_function" and value.target is operator.getitem
                     and value.args[0].op == "placeholder" and value.args[0].target == "extra"
                     and type(value.args[1]) is int, "Unknown projection input.")
            source = "recipe_" + extra[value.args[1]]
        yield resolve(module), field, source


def _embed_reads(embed):
    """Native preambles without an FX call. Only the original edge basis
    is eligible. Self-pair completion bypasses the cache on changed rows.
    """
    from ...geodite.interaction import GeoditeEmbed
    from ...tensornet.blocks import TensorNetEmbed
    from ..message.frame.block import FrameEmbed
    from ..message.vector import VectorAttentionEmbed

    if type(embed) is FrameEmbed:
        if FrameEmbed.radial_projection(embed) is not None:
            yield embed.radial.net[0]
    elif type(embed) is VectorAttentionEmbed:
        _require("_cached_projections" not in vars(embed), "Overridden projection reader.")
        if VectorAttentionEmbed.radial_projections(embed):
            yield embed.neighborhood.distance_proj
            if embed.edge_embedding is not None:
                yield embed.edge_embedding.edge_proj
    elif type(embed) is GeoditeEmbed and GeoditeEmbed.radial_projections(embed):
        yield embed.node_init.radial_proj.linear
        yield embed.node_init.density.linear
        yield embed.edge_init.radial_proj.linear
    elif type(embed) is TensorNetEmbed and TensorNetEmbed.radial_projections(embed):
        for i in range(1, 4):
            yield getattr(embed.embedding, f"distance_proj{i}")


def _shape(layer):
    from ..nn.mlp import DenseLayer

    if type(layer) is nn.Linear:
        return layer.out_features, layer.in_features
    _require(type(layer) is DenseLayer and layer.activation_fn is None and layer.shallow_ensemble_size == 1,
             "Expected a single affine projection without an activation.")
    return layer.dim_feature_out, layer.dim_feature_in


def projection_groups(core, reference, layers, static):
    from ..fusion import _radial_groups
    from .search import search_inputs

    _require(layers.projections and not layers.boundary_projection and can_inline(core),
             "Expected an internal radial projection group.")
    _require(static["status"] == "certified", "Static FX interfaces have not been validated.")
    if reference is not None:
        _, programs, _ = search_inputs(core)
        _require(list(programs) == list(reference.blocks) and _same(programs, reference.blocks),
                 "Projection grouping refers to another source.")
    live = core
    if static["scope"] == "native_layers":
        # Read ports from the same trusted preset adapter as the symmetry
        # check. Only the private inspection tree receives FX modules.
        from .named_symmetry import _adapter_view
        from .preservation import _check_regions

        core, _, backend, _ = _adapter_view(live)
        _require(backend == "native", "Expected the native preset adapter.")
        static = dict(_check_regions(core), scope="bound_recipe_ir")
        _require(static["status"] == "certified", "Cannot validate radial reads of the native adapter.")
    readers = defaultdict(set)
    if static["scope"] == "bound_recipe_ir":
        for layer in _embed_reads(core.embed):
            readers[layer, "rbf"].add("rbf")
    for index, (name, block) in enumerate(static["blocks"].items()):
        if "owner" in block:
            owner = core.get_submodule(block["owner"])
            fn = getattr(owner, block["attribute"])
        else:
            owner = core.blocks[index]
            fn = owner.fn
        functions = [(fn, block["fx"]["extra"])]
        if block["fx"].get("radial"):
            functions.append((owner.radial, ()))
        for graph, extra in functions:
            for layer, field, source in _reads(owner, graph, extra):
                if "owner" in block:
                    stage = core.block_recipe.get("stages", {}).get(name, {})
                    source = (stage.get("radial_sources") or {}).get(source, source)
                readers[layer, field].add(source)

    # The executor rediscovers owners on every call. Check both membership
    # and order, the actual miss path, and injectivity of publication keys.
    groups = _radial_groups(live)
    keys, facts = set(), []
    for paths, source, (field, modules) in zip(layers.projections, layers.projection_fields, groups, strict=True):
        _require(source == field and len(paths) >= 2 and len(paths) == len(modules),
                 "Different radial field or group cardinality.")
        widths, offset = [], 0
        for path, layer in zip(paths, modules):
            reader = core.get_submodule(path)
            _require(live.get_submodule(path) is layer and can_inline(layer)
                     and type(reader) is type(layer) and reader.weight is layer.weight and reader.bias is layer.bias
                     and readers[reader, field] == {field}, f"Unverified projection owner or cache read at {path}.")
            width, inputs = _shape(layer)
            _require(inputs == _shape(modules[0])[1] and width > 0
                     and layer.weight.shape == (width, inputs)
                     and (layer.bias is None) == (modules[0].bias is None)
                     and (layer.bias is None or layer.bias.shape == (width,)), f"Inconsistent affine rows at {path}.")
            key = projection_key(layer, source)
            _require(key not in keys, "Aliased radial cache slots.")
            keys.add(key)
            widths.append(dict(owner=path, begin=offset, end=offset + width))
            offset += width
        facts.append(dict(source=field, inputs=inputs, bias=modules[0].bias is not None, slices=widths))
    return facts
