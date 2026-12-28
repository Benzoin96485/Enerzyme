"""Bound edge intermediates without splitting a receiver's neighborhood.

A tile sees the whole sender table and a contiguous slice of receivers.
Only independent edge maps and complete receiver reductions run per tile.
Node projections and updates run once for the entire graph.
"""

from bisect import bisect_left
from dataclasses import dataclass, replace
from functools import partial

import torch

from ..graph import receiver_tile_ranges
from ..nn.guards import can_inline
from ..nn.recompute import tile_checkpoint
from ..nn.radial_projection import WindowedSlice
from .execution import BlockCode
from .lower import IMPLICIT_BINDINGS, lower
from .optimize import plan, split_radial, subprogram


# These operations have no hidden dependence on another row. Receiver
# softmax also stays local because a tile contains complete neighborhoods.
_EDGE_MAPS = {
    "ones", "linear", "linear_no_bias", "layer_norm", "silu", "softplus", "shifted_softplus",
    "add", "mul", "dot", "norm", "split", "split_widths", "irreps_scale", "concat", "concat_many", "radial_mlp",
    "irreps_tp", "irreps_harmonics", "irreps_so3_harmonics", "irreps_depthwise", "irreps_depthwise_shared",
    "irreps_channelwise", "irreps_linear_rs", "irreps_sigmoid_gate", "normalized_silu",
    "normalized_smooth_leaky_relu", "head_score", "head_mul", "irreps_head_mul", "head_split",
    "irreps_pack", "irreps_unpack", "softmax_receiver", "head_dot", "scale", "attention",
    "rotate", "rotate_inv", "rotate_transpose", "degree_gate", "so3_linear", "so2_linear", "s2_swiglu",
    "head_norm", "activation_head_score", "species", "species_table", "species_projection", "zonal_inverse",
    "so2_modulate", "s2_grid", "s2_project", "replace_scalar", "so2_split", "so2_complex", "so2_merge",
    "sphere_gate",
}
_SUMS = {"sum_receiver", "mean_receiver", "weighted_sum", "irreps_weighted_sum", "rotated_sum", "index_add_receiver"}
_EDGE_ROWS = {"rbf", "window", "unit", "sh", "j", "wigner", "inverse", "source_z", "target_z"}
_TRANSPORT = {"transport_sum", "scaled_transport_sum", "addcmul_transport_sum"}
_FIXED = ("rbf", "window", "x", "v", "extra", "unit", "i", "j", "n", "incoming", "outgoing", "ne",
          "sh", "rotation", "source_z", "target_z", "wigner", "inverse",
          "positions", "batch", "num_graphs", "molecule_mask")


def partition(program):
    """Cut one message pass. Allow explicit edge state along the same incidence."""
    ports = program.ports
    roles, pools, edges = {}, [], set()
    seeds = {}

    def endpoint(key, role):
        if role not in ("sender", "receiver") or ports[key].domain != "node":
            raise ValueError("Expected a node table and a pair endpoint.")
        if roles.setdefault(key, role) != role:
            roles[key] = "both"

    for op in program.ops:
        domains = {ports[k].domain for k in op.outputs}
        nodes = [k for k in op.inputs if ports[k].domain == "node"]
        if any(ports[k].domain not in ("node", "edge") for k in op.inputs):
            raise ValueError(f"Unsupported incidence in {op.kind}.")
        if domains == {"edge"}:
            if op.kind in ("sender", "receiver"):
                endpoint(*op.inputs, op.kind)
            elif op.kind == "gather_degree_rotate":
                for role in op.literal["endpoints"]:
                    endpoint(*nodes, role)
            elif op.kind == "sparse_head_dot":
                query, key = op.inputs
                endpoint(query, "receiver")
                endpoint(key, "sender")
            elif op.kind not in _EDGE_MAPS or nodes:
                raise ValueError(f"Nonlocal edge operator {op.kind}.")
            edges.update(op.outputs)
        elif domains == {"node"}:
            if len(nodes) == len(op.inputs):
                continue
            if op.kind in _TRANSPORT or op.kind == "sparse_weighted_sum":
                endpoint(*nodes, "sender")
            elif op.kind in ("factor_sum", "gather_weighted_sum") and op.literal["reduce"] == "sum_receiver":
                endpoint(*nodes, op.literal["gather"])
            elif op.kind == "index_add_receiver" and len(op.inputs) == 2:
                seeds[op.name] = op.inputs[1]
            elif op.kind not in _SUMS or nodes:
                raise ValueError(f"Unsupported receiver boundary {op.kind}.")
            pools.append(op.name)
        else:
            raise ValueError(f"Unsupported tiling domain in {op.kind}.")
    if not pools or any(ports[k].domain not in ("node", "edge") for k in program.returns):
        raise ValueError("Receiver tiling needs a complete receiver reduction.")
    # Each carried edge field must come from a local map or pass through
    # unchanged. Compute new edge rows alongside the receiver reductions.
    outputs = (*pools, *(k for k in program.returns if k in edges))
    # An initial value belongs to the output row, even when the same
    # node table is also read by a sender gather.
    for seed in seeds.values():
        roles.setdefault(seed, "receiver")
    before = subprogram(program, roles)
    after = subprogram(program, program.returns, inputs=outputs)
    if any(edges.intersection(op.outputs) or op.name in pools for op in (*before.ops, *after.ops)):
        raise ValueError("A second message pass crosses the receiver boundary.")
    body = subprogram(program, outputs, inputs=roles)
    if any(op.name not in edges and op.name not in pools for op in body.ops):
        raise ValueError("Unexpected node dependency inside the edge program.")
    # Avoid recomputing a shared prefix on a residual branch.
    shared = {k for op in before.ops for k in op.outputs}
    if shared:
        after = subprogram(program, program.returns, inputs=shared.union(outputs))
    live = set(program.returns).union(*(op.inputs for op in after.ops))
    taps = tuple(sorted(shared.intersection(live)))
    before = subprogram(program, dict.fromkeys((*roles, *taps)))
    # Node dropout is safe only when it still draws the same random masks.
    def stochastic(ops):
        return [op.name for op in ops if op.kind in ("dropout", "graph_drop_path")]

    if stochastic((*before.ops, *after.ops)) != stochastic(program.ops):
        raise ValueError("Receiver tiling would change random draw order.")
    # If even one table serves both endpoints, all gathers use global
    # node indices. Only reductions and normalizers receive local indices.
    access = tuple(roles.values())
    if "both" in access:
        access = ("both",) * len(access)
    # Preserve index_add rounding. A sum into zero followed by adding the
    # initial value would differ. Give a global gather table a second,
    # receiver-local view only if it also initializes a reduction.
    names = list(roles)
    sources = list(roles)
    for i, op in enumerate(body.ops):
        seed = seeds.get(op.name)
        if seed is None or access[names.index(seed)] == "receiver":
            continue
        alias = f"{op.name}:initial"
        if alias in ports:
            raise ValueError("Conflicting receiver initial slot.")
        body.ports = {**body.ports, alias: ports[seed]}
        body.ops[i] = replace(op, inputs=(op.inputs[0], alias))
        sources.append(seed)
        names.append(alias)
        access = (*access, "receiver")
    before.returns = (*sources, *before.returns[len(roles):])
    initial = tuple(names.index(seeds[k]) if k in seeds else None for k in pools)
    return before, body, after, access, taps, tuple(names), initial


class Layout:
    """One invocation shares row order and basis views across all blocks."""

    def __init__(self, i, n, limit, *, balance=False):
        # Read CSR offsets and the order test in one host transfer. The
        # common sorted case needs neither a permutation nor basis copies.
        offsets = i.new_zeros(n + 1, dtype=torch.long)
        offsets[1:].scatter_add_(0, i.long(), torch.ones_like(i, dtype=torch.long))
        offsets = offsets.cumsum(0)
        *offsets, sort = torch.cat([offsets, (i[1:] < i[:-1]).any().long().reshape(1)]).tolist()
        self.perm = torch.argsort(i, stable=True) if sort else None
        self.ranges = tuple(receiver_tile_ranges(offsets, limit))
        self.sizes = tuple(offsets[b] - offsets[a] for a, b in self.ranges)
        if balance and len(self.ranges) > 1:
            # A short tail can no longer amortize reordering the full
            # sender table. Cut at cumulative edge quantiles if that
            # improves the smallest tile without increasing the largest.
            count = len(self.ranges)
            cuts = [bisect_left(offsets, (k * len(i) + count - 1) // count) for k in range(1, count)]
            ranges = tuple(zip((0, *cuts), (*cuts, n)))
            sizes = tuple(offsets[b] - offsets[a] for a, b in ranges)
            if min(sizes) > min(self.sizes) and max(sizes) <= min(limit, max(self.sizes)):
                self.ranges, self.sizes = ranges, sizes
        self.receiver = i
        self.fields = {}
        self.i = tuple(row - a for (a, _), row in zip(self.ranges, self.split(i), strict=True))

    def split(self, field):
        if field not in self.fields:
            ordered = field if self.perm is None else field.index_select(0, self.perm)
            self.fields[field] = ordered.split(self.sizes)
        return self.fields[field]


@dataclass(frozen=True)
class Call:
    fn: torch.fx.GraphModule
    fields: tuple

    @classmethod
    def from_graph(cls, fn):
        return cls(fn, tuple(node.target for node in fn.graph.nodes if node.op == "placeholder"))

    def __call__(self, data):
        return self.fn(**{k: data[k] for k in self.fields if k != "radial_cache"})

    def tile(self, data):
        # Run deferred projections *inside* the checkpoint to avoid storing
        # either their forward output or its full-graph cotangent.
        if any(isinstance(v, WindowedSlice) for v in data["extra"]):
            extra = tuple(v.materialize() if isinstance(v, WindowedSlice) else v for v in data["extra"])
            data = dict(data, extra=extra)
        return self(data)


@dataclass(frozen=True)
class Region:
    before: Call
    body: Call
    after: Call
    roles: tuple
    taps: tuple
    extra: int
    edge_extra: tuple
    initial: tuple  # One optional node table index per reduction.

    def inputs(self, owner, args, kwargs):
        # Standalone recipes use the positional layer ABI. Named bindings
        # supply live tensors by keyword and may pass a longer state tuple.
        fields = dict(zip(_FIXED, args), owner=owner, **kwargs)
        fields["extra"] = tuple(fields.get("extra", ()))[:self.extra]
        return fields, self.before(fields)

    def finish(self, fields, tables, pooled):
        fields["extra"] = (*fields["extra"], *(tables[k] for k in self.taps), *pooled)
        return self.after(fields)

    def masked(self, index, receiver, n, owner, /, *args, **kwargs):
        """Discard the padding receiver *before* any node update or readout."""
        fields, tables = self.inputs(owner, args, kwargs)
        if fields.get("i", receiver) is not receiver:
            raise ValueError("The receiver binding selected another graph.")
        # Duplicate one finite receiver feature just for masked queries.
        # The extra receiver is absent from every sender table.
        inputs = tuple(torch.cat((x, x[:1])) if role == "receiver" else x for x, role in zip(tables, self.roles))
        extra = (*inputs, *(fields["extra"][k] for k in self.edge_extra))
        pooled = self.body(dict(fields, read_i=receiver, i=index, n=n + 1, extra=extra))
        # Keep edge state aligned to the same padded rows at the next
        # layer. Only the additional receiver row is discarded here.
        values = tuple(x[:n] if k < len(self.initial) else x for k, x in enumerate(pooled))
        return self.finish(fields, tables, values)

    def run(self, layout, retain, owner, *args, **kwargs):
        fields, tables = self.inputs(owner, args, kwargs)
        if fields.get("i", layout.receiver) is not layout.receiver:
            raise ValueError("The receiver binding selected another graph.")
        extra = fields["extra"]
        rows = {k: layout.split(fields[k]) for k in self.body.fields if k in _EDGE_ROWS}
        if "read_i" in self.body.fields:
            rows["read_i"] = layout.split(layout.receiver)
        edge_extra = [v.tiles(layout.split) if isinstance(v, WindowedSlice) else layout.split(v)
                      for v in (extra[t] for t in self.edge_extra)]
        recompute = tile_checkpoint(self.body.tile, owner) if torch.is_grad_enabled() and not retain else None
        pieces = []
        for t, (a, b) in enumerate(layout.ranges):
            if not layout.sizes[t]:
                pieces.append(None)
                continue
            tile = {k: values[t] for k, values in rows.items()}
            inputs = tuple(x[a:b] if role == "receiver" else x for x, role in zip(tables, self.roles))
            tile.update(owner=owner, i=layout.i[t], n=b-a, extra=(*inputs, *(v[t] for v in edge_extra)))
            if recompute is not None:
                part = recompute(tile)
            else:
                part = self.body.tile(tile)
            pieces.append(part)
        sample = next(x for x in pieces if x is not None)
        pooled = []
        for k, x in enumerate(sample):
            if k < len(self.initial):
                seed = self.initial[k]
                pooled.append(torch.cat([
                    tile[k] if tile is not None else (
                        tables[seed][a:b] if seed is not None else x.new_zeros(b-a, *x.shape[1:])
                    )
                    for (a, b), tile in zip(layout.ranges, pieces, strict=True)
                ]))
            else:
                rows = torch.cat([tile[k] for tile in pieces if tile is not None])
                if layout.perm is not None:
                    rows = torch.empty_like(rows).index_copy_(0, layout.perm, rows)
                pooled.append(rows)
        return self.finish(fields, tables, pooled)


def _check_node_inputs(call, edge_extra):
    """The padded incidence may only answer whether a neighborhood exists."""
    import operator
    from .lower_v2 import _dropout_if_edges, _edge_residual, _feature_norm

    allowed = {"owner", "x", "v", "n", "batch", "num_graphs", "positions", "molecule_mask", "radial_cache"}
    for node in call.fn.graph.nodes:
        if node.op != "placeholder" or not node.users or node.target in allowed:
            continue
        if node.target == "extra" and all(
            u.target is operator.getitem and (u.args[1] not in edge_extra or all(v.op == "output" for v in u.users))
            for u in node.users
        ):
            continue
        if node.target == "i" and all(
            u.target in (_dropout_if_edges, _edge_residual, _feature_norm) and u.args[-1] is node
            for u in node.users
        ):
            continue
        raise ValueError(f"Hidden edge dependency in a node program ({node.target}).")


def _region(program, extra, paths, adapter=None):
    before, body, after, roles, taps, names, initial = partition(program)
    shared = "both" in roles
    split = getattr(adapter, "lower_receiver_block", None)
    if shared and paths is not None and split is None:
        raise ValueError("This binding cannot separate gather and reduction indices.")

    def emit(p, inputs):
        if paths is None:
            fn = lower(p, inputs, True, borrowed=True, prune_inputs=True, separate_receiver=shared and p is body)
        elif shared and p is body:
            fn = split(p, inputs, paths)
        else:
            live = {k for op in p.ops for k in op.outputs}
            implicit = IMPLICIT_BINDINGS if adapter is None else getattr(adapter, "IMPLICIT_BINDINGS", {})
            for op in p.ops:
                live.update(implicit.get(op.kind, ()))
            subset = {k: v for k, v in paths.items() if k in live}
            fn = (adapter.lower_block(p, inputs, subset) if adapter is not None
                  else lower(p, inputs, True, bindings=subset))
        return Call.from_graph(fn)

    # Species-indexed node maps read an implicit input, even if an
    # individual block does not consume it. Keep it out of edge tiles.
    domains = tuple(program.ports[k].domain if k in program.ports else
                    "node" if k == "_atomic_numbers" else None for k in extra)
    edge = tuple(i for i, domain in enumerate(domains) if domain == "edge")
    if any(domain not in ("node", "edge") for domain in domains):
        raise ValueError("Unknown incidence at receiver boundary.")
    body_inputs = (*names, *(extra[k] for k in edge))
    region = Region(emit(before, extra), emit(body, body_inputs), emit(after, (*extra, *taps, *body.returns)),
                    roles, tuple(before.returns.index(k) for k in taps), len(extra), edge,
                    initial)
    if shared and paths is not None and "read_i" not in region.body.fields:
        raise ValueError("A shared node table needs a separate receiver gather.")
    if set(region.body.fields) - _EDGE_ROWS - {"owner", "extra", "read_i", "i", "n", "radial_cache"}:
        raise ValueError("Unexpected inputs in the receiver region.")
    _check_node_inputs(region.before, edge)
    _check_node_inputs(region.after, edge)
    return region


@dataclass(frozen=True)
class SumChain:
    """A full padded program, with a private receiver for each reduction."""

    program: Call

    def masked(self, index, receiver, n, owner, /, *args, **kwargs):
        fields = dict(zip(_FIXED, args), owner=owner, **kwargs)
        if fields.get("i", receiver) is not receiver:
            raise ValueError("The receiver binding selected another graph.")
        return self.program(dict(fields, read_i=receiver, i=index, n=n + 1))


def _sum_chain(program, extra):
    """Keep dependent sums in one graph. Never tile across a second pass."""
    import operator

    from ..equivariant.product_sum import product_sum
    from ..ops.scatter import component_sum, scatter_sum
    from .lower import _affine_sum

    sums = sum(op.kind == "sum_receiver" for op in program.ops)
    local = _EDGE_MAPS | {"sender", "receiver", "degree_modulate", "weighted_channels", "sum_receiver"}
    if sums < 2 or any(op.kind not in local for op in program.ops):
        return
    if any(program.ports[k].domain not in ("node", "edge") for op in program.ops for k in (*op.inputs, *op.outputs)):
        return
    fn = lower(program, extra, True, borrowed=True, prune_inputs=True, separate_receiver=True)
    graph = fn.graph
    args = {node.target: node for node in graph.nodes if node.op == "placeholder"}
    # All endpoint reads still use the original (valid) atoms. Only sums
    # may see the redirected receivers and the extra row. In particular
    # no normalization or implicit edge reader can share these arguments.
    if not {"i", "n"} <= args.keys():
        return
    writes = args["i"].users.keys()
    if (len(writes) != sums or writes != args["n"].users.keys()
            or any(v.op != "call_function" or v.target not in (scatter_sum, component_sum, product_sum, _affine_sum)
                   for v in writes)):
        return
    # The next gather, node update, or readout must see only physical
    # nodes. Reverse mode therefore supplies zero to every padding row.
    for write in writes:
        users = tuple(write.users)
        with graph.inserting_after(write):
            physical = graph.call_function(operator.getitem, (write, slice(None, -1)))
        for user in users:
            user.replace_input_with(write, physical)
    graph.lint()
    fn.recompile()
    return SumChain(Call.from_graph(fn))


def _check_source(model):
    # An unchanged FX call does not guarantee the same module at its target.
    # A replacement that mixes rows can silently change both tiles and padding.
    from ...preset_source import checked_source, matches_recipe

    if hasattr(model, "_preset_source"):
        checked_source(model)
    elif not matches_recipe(model):
        raise ValueError("Receiver execution requires the original recipe module structure and settings.")


def _regions(model, *, masked=False):
    from .bind import interaction_adapter

    if getattr(model, "_precision_steps", None) is not None or getattr(model, "_precision_radial", False):
        raise ValueError("A receiver plan cannot cross a precision span.")
    binding = getattr(model, "block_recipe", None)
    adapter = interaction_adapter(binding["preset"]) if binding and "interaction_ports" in binding else None
    if masked:
        from .preservation import analyze_rewrites, require_rewrites

        # Name a modified degree reducer before checking the full source.
        if hasattr(adapter, "lower_receiver_block"):
            adapter.validate_masked_seed(model.embed)
        require_rewrites(analyze_rewrites(model))
    if binding:
        owners = [f"blocks.{k}" for k in range(len(model.blocks))]
        if "embedding_program" in binding:
            owners.append("embed")
        if ("stages" in binding and [(s["owner"], s["attr"]) for s in binding["stages"].values()]
                != [(name, "fn") for name in owners]):
            raise ValueError("Receiver tiling requires a fully bound interaction stack.")
        for name in owners:
            fn = getattr(model.get_submodule(name), "fn", None)
            info = getattr(fn, "meta", {}).get("enerzyme_bound_ir")
            if not info or info[2] != fn.code:
                raise ValueError(f"Expected a typed static recipe for {name}.")
            yield name, _region(info[0], fn.meta["enerzyme_extra_inputs"], info[1], adapter)
    else:
        from .core import RecipeBlock
        from .ir import check_recipe

        saved = getattr(model, "recipe_plan", None)
        if not getattr(model, "recipe_spec", None) or not saved or not saved["optimize"]:
            raise ValueError("Receiver tiling requires an optimized or bound recipe.")
        _, programs = check_recipe(model.recipe_spec)
        for k, (program, block) in enumerate(zip(programs.values(), model.blocks, strict=True)):
            if (type(block) is not RecipeBlock or program.cutoff is not None or block.isolated_shift is not None
                    or block.fixed_inputs or block.triplets):
                raise ValueError("Receiver tiling requires a common edge set without auxiliary incidences.")
            if (block.radial is None and not any(edge for _, edge in block.extra) and
                    all(program.ports[n].domain == "node" for op in program.ops for n in (*op.inputs, *op.outputs))):
                # A node-only initializer needs no replacement. Still inspect
                # implicit FX inputs before admitting the padded schedule.
                _check_node_inputs(Call.from_graph(block.fn), ())
                continue
            program, _ = plan(program, True, fuse_edges=saved["fuse_edges"])
            radial, program = split_radial(program) if block.radial is not None else (None, program)
            extra = tuple(k for k, _ in block.extra) + (radial.returns if radial else ())
            chain = _sum_chain(program, extra) if masked else None
            yield f"blocks.{k}", chain or _region(program, extra, None)


def _radial(owner, *args, **kwargs):
    return owner(*args, **kwargs)


class ReceiverPlan:
    """Explicit memory schedule. Runtime tensors never survive an invocation."""

    def __init__(self, model, limit, retain):
        if (type(limit) is not int or limit < 1 or type(retain) is not tuple
                or any(type(k) is not int or k < 0 for k in retain) or len(set(retain)) != len(retain)):
            raise ValueError("Invalid receiver schedule.")
        self.limit, self.retain = limit, retain
        _check_source(model)
        self.regions = tuple(_regions(model))
        self.radial = getattr(model, "block_recipe", {}).get("radial", {}).get("path")
        if not self.regions or any(i >= len(self.regions) for i in retain):
            raise ValueError("Invalid retained receiver region.")

    def describe(self):
        return dict(edges=self.limit, retain=list(self.retain), regions=[k for k, _ in self.regions], radial=self.radial)

    def prepare(self, model, ctx):
        from ..nn.md_kernels import channel_schedule, md_cuda_enabled

        if (ctx.num_edges <= self.limit or not ctx.num_nodes or ctx.rbf is None
                or torch.is_autocast_enabled(ctx.rbf.device.type) or md_cuda_enabled(ctx.rbf)
                or torch.jit.is_tracing() or torch._C._are_functorch_transforms_active()
                or getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0
                or (ctx.rbf.is_cuda and torch.cuda.is_current_stream_capturing())
                or getattr(model, "_precision_steps", None) is not None or getattr(model, "_precision_radial", False)
                or any(not can_inline(m) for m in model.modules())):
            return
        _check_source(model)
        balance = ctx.rbf.is_cuda and ctx.rbf.dtype == torch.float64 and channel_schedule(receiver=True) == "segmented"
        layout = Layout(ctx.receiver, ctx.num_nodes, self.limit, balance=balance)
        ctx.cache["tile_edges"] = (ctx.receiver, ctx.sender)
        if self.radial is not None:
            ctx.cache["tile_radial"] = model.get_submodule(self.radial)
        for k, (name, region) in enumerate(self.regions):
            owner = model.get_submodule(name)
            fn = partial(region.run, layout, k in self.retain)
            ctx.cache["recipe_execution", owner] = BlockCode(fn, _radial)


class MaskedReceivers:
    """Captured variant of the same cut. Each extra row reduces only into slot N."""

    def __init__(self, model):
        from ...equiformer.embedding import EquiformerNodeEmbedding
        from ...layers.atom_embedding import NuclearEmbedding, OneHotAtomEmbedding, RandomAtomEmbedding
        from ...layers.denormalize import AtomicAffineLayer
        from ...layers.gradient import ForceLayer
        from ...layers.readout import SimpleReadout
        from ...layers.reduce import EnergyReduceLayer
        from ..fusion import _plain
        from ...layers.rbf import BesselRBFLayer, ExpNormalSmearing, GaussianRBFLayer, SmoothBesselRBFLayer

        # The edge basis must be row-local. No pair term after the Core may
        # read even a single inactive edge. Atom-only pre-layers are unchanged.
        bases = (BesselRBFLayer, ExpNormalSmearing, GaussianRBFLayer, SmoothBesselRBFLayer)
        atoms = (NuclearEmbedding, OneHotAtomEmbedding, RandomAtomEmbedding, EquiformerNodeEmbedding)
        if any(type(layer) not in (*bases, *atoms) for layer in model.pre_sequence[2:]):
            raise ValueError("Unknown edge consumer before the Core.")
        readouts = (SimpleReadout, AtomicAffineLayer, EnergyReduceLayer, ForceLayer)
        if any(type(layer) not in readouts or
               not layer._input_fields <= {"E", "Ea", "Ra", "Za", "N", "batch_seg", "atom_feature"}
               for layer in model.post_sequence):
            raise ValueError("Unsupported readout after the receiver boundary.")
        # A remapped node field could silently read a padded edge tensor.
        layers = (model, *model.pre_sequence[2:], *model.post_sequence)
        if (any(not _plain(m) or any(k != v for k, v in m._name_mapping.items()) for m in layers)
                or not model._input_fields <= {
                    "idx_i_sr", "idx_j_sr", "Dij_sr", "vij_sr", "cutoff_values_sr", "rbf",
                    "atom_embedding", "Za", "N", "batch_seg", "edge_rot_mat", "edge_envelope_weight",
                }):
            raise ValueError("Expected a standard field flow for masked receivers.")
        self.regions = tuple(_regions(model, masked=True))
        if not self.regions:
            raise ValueError("Expected at least one receiver region.")
        replaced = {path for path, _ in self.regions}
        self.expected = [f"blocks.{k}" for k in model.schedule if f"blocks.{k}" in replaced]
        if "embed" in replaced:
            self.expected.insert(0, "embed")
        self.calls = []

    def _call(self, path, region, *args, **kwargs):
        self.calls.append(path)
        return region.masked(*args, **kwargs)

    def prepare(self, model, ctx):
        self.calls.clear()
        index = torch.where(self.active, ctx.receiver, ctx.num_nodes)
        # Edge-derived node seeds can be formed before the first block.
        # Give them the same boundary without changing gather indices.
        ctx.cache["_masked_receiver"] = index
        for path, region in self.regions:
            fn = partial(self._call, path, region, index, ctx.receiver, ctx.num_nodes)
            ctx.cache["recipe_execution", model.get_submodule(path)] = BlockCode(fn, _radial)
