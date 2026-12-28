"""Lower search results ahead of time without creating or retaining model weights."""

from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import math
from typing import TYPE_CHECKING

import torch
from torch import fx

from ..fusion_cost import resolve_search_strategy
from ..nn.guards import can_inline
from .geometry import triplet_indices
from .lower import lower
from .optimize import split_radial
from .search import enumerate_rewrites, reciprocal_eligible, search_inputs


if TYPE_CHECKING:
    from .angle_bmm import AngleTable


@dataclass(frozen=True)
class BlockCode:
    fn: fx.GraphModule
    radial: fx.GraphModule | None
    angle_table: "AngleTable | None" = None


def _lower_block(program, block, shared, fuse_edges):
    radial, dynamic = split_radial(program) if shared else (None, program)
    if (radial is None) != (block.radial is None):
        raise ValueError("rewrite changed radial parameter ownership")
    extra = [k for k, _ in block.extra] + list(block.fixed_inputs)
    fixed = None
    if radial is not None:
        fixed = lower(radial, (), True, radial_only=True, borrowed=True)
        extra.extend(radial.returns)
    fn = lower(dynamic, extra, True, fuse_edges=fuse_edges, borrowed=True)
    return BlockCode(fn, fixed)


def _edge_input(ctx):
    # Pair potentials may expose the precomputed edge embedding alone.
    if ctx.rbf is not None:
        return ctx.rbf
    slots = ctx.inputs.get("biknn_graph")
    return slots.edge_distance_expansion if slots is not None else ctx.inputs.get("edge_embedding")


@dataclass(frozen=True)
class Execution:
    key: dict
    blocks: tuple[BlockCode, ...]
    grouped: bool
    fixed: int
    packed_columns: int
    per_node: int
    per_edge: tuple[int, ...]
    per_triplet: tuple[int, ...]
    per_slot: int = 0
    node_local: bool = False
    edge_kernel: bool = False
    atomic_products: bool = False
    reciprocal: bool = False

    def rewrite(self, blocks, rule, sites, *, version="v1", atomic=True, node_local=False, edge_kernel=False, **features):
        """Extend a lowered plan at disjoint sites, preserving the parent graph identity."""
        if self.key["operations"]:
            # Do not allow a later backend to overwrite a measured site while
            # continuing to attribute the timing to both transformations.
            claimed = {s.rsplit(":", 1)[0] for s in self.key["sites"]}
            if any(s.rsplit(":", 1)[0] in claimed for s in sites):
                raise ValueError("Overlapping execution rewrites")
            # Both kinds of transfer keep N and the live program fixed.
            # An edge rewrite additionally needs two measured endpoints.
            # If either site needs an exact match, keep that restriction.
            transferable = (node_local or edge_kernel) and (self.node_local or self.edge_kernel)
            node_local = node_local and self.node_local
            edge_kernel = transferable and not node_local
        key = dict(self.key, graph_id=sha256((self.key["graph_id"] + f"/{rule}/{version}").encode()).hexdigest(),
                   operations=[*self.key["operations"], rule], sites=[*self.key["sites"], *sites], **features)
        return replace(self, blocks=tuple(blocks), key=key, node_local=node_local,
                       edge_kernel=edge_kernel, atomic_products=self.atomic_products or atomic)

    def workspace(self, ctx, layout, *, nodes=None):
        # Additional table, projected and packed values. CUDA calibration
        # also checks the measured extra peak of the entire step.
        nodes = ctx.num_nodes if nodes is None else nodes
        if self.per_slot:
            # A fixed-capacity slot graph also projects its padded atom rows.
            nodes = ctx.inputs["biknn_graph"].neighbor_index.shape[1]
        elements = self.fixed + self.per_node * nodes + self.packed_columns * ctx.num_edges
        elements += sum(width * edges for width, (edges, _) in zip(self.per_edge, layout))
        elements += sum(width * paths for width, (_, paths) in zip(self.per_triplet, layout))
        if self.per_slot:
            elements += self.per_slot * ctx.inputs["biknn_graph"].neighbor_index[0].numel()
        x = _edge_input(ctx)
        if self.reciprocal:
            from ..nn.radial_projection import reciprocal_projection_bytes

            # This isolated schedule has the original blocks and one pack.
            has_bias = self.fixed > x.shape[1] * self.packed_columns
            return reciprocal_projection_bytes(x, self.packed_columns, bias=has_bias)
        size = x.element_size()
        return elements * size + sum(
            code.angle_table.workspace(nodes, edges, paths, size)
            for code, (edges, paths) in zip(self.blocks, layout) if code.angle_table is not None
        )


# Only row-preserving operators whose entire computation is accounted for by
# their typed inputs and outputs. A reduction also returns nodes, but depends
# on a second domain. New operators default to exact workload matching.
_ROW_LOCAL = frozenset((
    "sparse_cg", "exchange_cg", "shared_cg", "irreps_symmetric", "irreps_symmetric_indexed",
    "linear", "linear_no_bias", "parallel_linear", "contract", "mul", "dot", "shared_outer",
    "cartesian_contract", "component_head_dot", "irreps_fc", "irreps_fc_rs", "project_uvw",
    "irreps_tp", "irreps_channelwise", "irreps_depthwise", "irreps_depthwise_shared", "project_uvu", "factor_uvu",
))


def _row_domain(reference, alt):
    """All changed inputs and outputs on both sides must share one row domain."""
    if alt.grouped or not alt.sites:
        return
    domain = None
    for name, program in alt.blocks.items():
        original = reference.blocks[name]
        if original is program:
            continue
        if original.returns != program.returns or any(
            original.ports[k] != program.ports[k] for k in original.ports.keys() & program.ports.keys()
        ):
            return
        before = {op.name: op for op in original.ops}
        after = {op.name: op for op in program.ops}
        for ops, other, ports in ((before, after, original.ports), (after, before, program.ports)):
            for key, op in ops.items():
                if op == other.get(key):
                    continue
                if op.kind not in _ROW_LOCAL:
                    return
                for k in (*op.inputs, *op.outputs):
                    port = ports.get(k)
                    if port is None or port.domain not in ("node", "edge") or domain not in (None, port.domain):
                        return
                    domain = port.domain
    return domain


def _compile(alt, code, packed, columns, *, reference, packed_shells=0):
    fixed = packed if alt.grouped else 0
    per_node = 0
    per_edge = [0] * len(code)
    per_triplet = [0] * len(code)
    per_slot = 0
    for i, program in enumerate(alt.blocks.values()):
        for op in program.ops:
            if op.kind == "parallel_linear":
                outputs = sum(program.ports[k].width for k in op.outputs)
                fixed += (program.ports[op.inputs[0]].width + 1) * outputs
            elif op.kind == "gaussian_overlap" and op.literal:
                per_edge[i] += 9
            elif op.kind == "shared_outer":
                port = program.ports[op.name]
                width = math.prod(port.shape)
                if port.domain == "triplet":
                    per_triplet[i] += width
                elif port.domain == "edge":
                    per_edge[i] += width
                else:
                    per_node += width
            elif op.kind in ("project_uvu", "factor_uvu", "project_uvw", "reduce_product"):
                fixed += op.literal["fixed"]
                width = op.literal["per_row"]
                # A fused sum retains intermediates on its input rows.
                domain = program.ports[op.inputs[0]].domain
                if op.kind == "reduce_product":
                    pooled = op.literal["pooled"]
                    if op.literal["reduce"] == "sum_triplets":
                        per_edge[i] += pooled
                    else:
                        per_node += pooled
                if domain == "edge":
                    per_edge[i] += width
                elif domain == "triplet":
                    per_triplet[i] += width
                else:
                    per_node += width
            elif op.kind in ("exchange_cg", "shared_cg"):
                from .products import sparse_workspace

                banks, rows = sparse_workspace(op, program.ports)
                fixed += banks
                if program.ports[op.name].domain == "node":
                    per_node += rows
                else:
                    per_edge[i] += rows
            elif op.kind == "factored_contraction":
                # Pool one complete argument before contracting at the destination.
                width = math.prod(program.ports[op.inputs[1]].shape)
                if op.literal["reduce"] == "sum_triplets":
                    per_edge[i] += width
                else:
                    per_node += width
            elif op.kind == "compact_cloud_pairs":
                # Upper bound at full occupancy, including three int64 indices.
                per_edge[i] += 6 + 3 + 2 + sum(math.prod(program.ports[k].shape) for k in op.inputs[-2:])
            elif op.kind == "species_projection":
                fixed += op.literal["elements"] * op.literal["widths"][0]
            elif op.kind == "gather_concat_projection":
                # Each selected side has one projected node table and one
                # gather. Slot grids can be larger than the radius graph.
                port = program.ports[op.name]
                columns_gathered = sum(port.width for k in op.literal["gathers"] if k)
                per_node += columns_gathered
                if port.domain == "slot":
                    per_slot += columns_gathered
                else:
                    per_edge[i] += columns_gathered
            elif op.kind == "triplet_projection":
                width = program.ports[op.name].width
                per_edge[i] += width * sum(bool(k) for k in op.literal["gathers"])
                per_triplet[i] += width * (len(op.inputs) - 1)
            elif op.kind == "bilinear_sum":
                # Materialize the outer product both before and after pooling.
                left, right, _ = op.literal["shape"]
                per_edge[i] += left * right
                if op.literal["reduce"] == "sum_triplets":
                    per_triplet[i] += left * right
                else:
                    per_node += left * right
            elif op.kind == "gated_density_product":
                # Rematerialize the radial basis and scale the chemical
                # channels before expanding from shells to monomials.
                per_edge[i] += program.ports[op.name].coefficients + program.ports[op.inputs[3]].width
            elif op.kind in ("weighted_channels_sum", "scalar_tp_sum", "degree_modulate_sum", "density_sum"):
                # Reduced components remain live until the flat output is assembled.
                per_node += math.prod(program.ports[op.name].shape)
                if op.kind in ("scalar_tp_sum", "degree_modulate_sum"):
                    radial = op.inputs[2] if op.kind == "scalar_tp_sum" else op.inputs[0]
                    per_edge[i] += program.ports[radial].width
                    if op.kind == "scalar_tp_sum" and len(op.inputs) == 4:
                        per_edge[i] += program.ports[op.inputs[0]].width
                elif op.kind == "density_sum":
                    per_edge[i] += program.ports[op.inputs[0]].width * sum(op.literal)
                    if len(op.inputs) == 4:
                        per_edge[i] += program.ports[op.inputs[3]].width
            elif op.kind == "power_density" and packed_shells:
                # A packed projection indexes one matrix per representative
                # Cartesian monomial, retained by the batched product.
                fixed += packed_shells * program.ports[op.inputs[0]].width * program.ports[op.name].width
            elif op.kind == "packed_moment_sum":
                # The concatenated angular coordinates have one channel.
                per_edge[i] += sum(program.ports[key].shape[0] for key in op.inputs[1:])
            elif op.kind == "dyad_sum":
                # A contracted scalar and a gated scalar per channel, plus
                # the powers used to project and expand the message.
                from .cartesian_moments import _rank

                feature = program.ports[op.inputs[1]]
                rank = _rank(feature)
                per_edge[i] += feature.width + program.ports[op.name].width
                if len(op.inputs) == 3:  # Otherwise both powers are already live.
                    per_edge[i] += sum(3**j for j in range(1, max(rank, op.literal - rank) + 1))
            elif op.kind == "paired_neighbor_sum":
                # Concatenating both banks creates an extra source tensor.
                # A fragment bank has at most one source per atom.
                per_node += sum(math.prod(program.ports[key].shape) for key in op.inputs[:2])
            elif op.kind == "irreps_weighted_sum":
                from .irreps import _layout

                layout = _layout(program.ports[op.inputs[1]])
                active = op.literal or (True,) * len(layout)
                width = sum(term.dim for term, live in zip(layout, active) if live)
                per_edge[i] += width
                per_node += width
            elif op.kind == "so2_linear" and "contraction" in op.literal:
                method = op.literal["contraction"]
                for m in range(1, program.sphere.mmax + 1):
                    degrees = program.sphere.lmax + 1 - m
                    inputs = degrees * program.ports[op.inputs[0]].width
                    outputs = degrees * op.literal["width"]
                    if method == "packed":
                        fixed += 6 * inputs * outputs
                        # With one degree, a grid's two signs may still be
                        # separated by the edge axis after the order reshape.
                        if degrees == 1:
                            per_edge[i] += 2 * inputs
                    elif method == "separate":
                        per_edge[i] += 2 * outputs
                    elif method == "gauss":
                        fixed += inputs * outputs
                        per_edge[i] += 2 * inputs + outputs
            elif op.kind == "factor_species_gates":
                # Two hidden tables, their logits and the two endpoint gathers.
                per_node += 2 * (op.literal["hidden"] + op.literal["experts"])
                per_edge[i] += 2 * op.literal["experts"]
            elif op.kind == "spin_fft":
                # Full-length impulse, complex spectra and their contiguous copies.
                frame = program.ports[op.inputs[1]]
                length = frame.coefficients
                spectral = 4 * (length // 2 + 1)
                channels = program.ports[op.inputs[0]].width * frame.width
                outputs = op.literal["width"]
                groups = program.ports[op.inputs[0]].width // op.literal["group_channels"]
                fixed += (length + spectral) * channels * (outputs // groups)
                per_edge[i] += spectral * (channels + outputs)
            elif op.kind == "local_so3_linear":
                per_edge[i] += math.prod(program.ports[op.name].shape)
            elif op.name.startswith("_"):
                port = program.ports[op.name]
                if port.domain == "node":
                    per_node += math.prod(port.shape)
                else:
                    per_edge[i] += math.prod(port.shape)
    domain = None if any(per_triplet) or per_slot else _row_domain(reference, alt)
    return Execution(
        alt.describe(), code, alt.grouped, fixed, columns if alt.grouped else 0,
        per_node, tuple(per_edge), tuple(per_triplet), per_slot,
        node_local=domain == "node" and not any(per_edge),
        edge_kernel=domain == "edge", reciprocal=alt.reciprocal,
    )


def _stage_layout(model, ctx, binding):
    """Count the same rows as each live kernel, reusing its cached topology."""
    preset = binding["preset"]
    if "alignn_tiles" in ctx.cache:
        return None
    if not ctx.num_edges and preset in ("cace", "alignn", "chgnet", "mattersim", "m3gnet", "dimenet", "dimenet++"):
        return None
    if preset in ("dimenet", "dimenet++") and not model.embed.training:
        from ...dimenet.grouped import grouped_md_enabled

        if grouped_md_enabled(ctx):
            return None
    if preset == "schnet" and not model.training:
        from ..nn.md_kernels import md_cuda_enabled

        if md_cuda_enabled(ctx.rbf):
            return None
    rows = {None: [ctx.num_edges, 0], "node": [0, 0]}
    layout = []
    for stage in binding["stages"].values():
        kind = stage["layout"]
        if kind not in rows:
            if kind == "line_graph":
                paths = ctx.triplets("line_graph", exclude_backtracking=not model.embed.backtracking)[0]
            elif kind == "chgnet":
                _, angles = model.requires.topology[0].prepare(ctx)
                paths = angles.idx_ij
            elif kind == "receiver":
                paths = ctx.triplets("receiver", cutoff=model.threebody_cutoff)[0]
            elif kind == "path":
                paths = ctx.triplets("path", exclude_backtracking=True)[0]
            else:
                raise ValueError(f"unknown recipe stage layout {kind!r}")
            rows[kind] = [ctx.num_edges, paths.numel()]
        layout.append(rows[kind])
    return layout


def _layout(model, ctx, binding):
    from ..ops.self_pairs import SelfPairInput, self_pair_mask

    if "stages" in binding:
        return _stage_layout(model, ctx, binding)
    preset = binding.get("preset")
    layout = []
    main = None
    if (isinstance(model.embed, SelfPairInput) and model.embed.include_self
            and ctx.inputs.get("idx_added_self_sr") is None):
        # A custom radial stack can leave insertion to the embedding. Its
        # inputs alone do not say how many distinct on-site pairs are missing.
        # Reuse the integer result, including the zero-length case, so this
        # adds no extra CUDA nonzero synchronization to the ordinary forward.
        if ctx.vec.dtype != ctx.inputs[model.node_field].dtype:
            return None
        present = self_pair_mask(ctx.num_nodes, ctx.receiver, ctx.sender, ctx.vec)
        missing = (~present).nonzero(as_tuple=False).flatten()
        ctx.cache["missing_self_pairs"] = missing
        main = [ctx.num_edges + len(missing), 0]
    elif preset in ("gemnet", "gemnet-q"):
        local = ctx.within(model.emb_cutoff)
        from ...gemnet.stages import _use_md_batched_sums

        if _use_md_batched_sums(model.embed, local.vec):
            return None  # The MD adapter can route the full block to native tiles.
        main = [local.num_edges, local.triplets("receiver", exclude_same_sender=True)[0].numel()]
    elif preset == "gemnet-oc":
        indices = model.embed.graph_request.prepare(ctx)
        if indices.triplets is None:
            return None  # Native MD kernels tile the interactions.
        main = [2 * indices.canonical.numel(), indices.triplets[0].numel()]
    elif getattr(model, "recipe_spec", {}).get("edge_views") and not binding:
        # A standalone program can have the same capped or mirrored bond
        # graph as a bound interaction. Reuse its prepared integer tables.
        views = model.embed.geometry.views
        homogeneous = [(k, t) for k, t, s, *_ in views.angles if t == s]
        edge = homogeneous[0][1] if len(homogeneous) == 1 else "main"
        if edge in model.recipe_spec["edge_views"]:
            selection, pairs, _ = views.prepare(ctx)
            rows, reverse = selection[edge]
            count = rows.numel() if reverse is None else reverse.numel()
            paths = next((pairs[k][0].numel() for k, t in homogeneous if t == edge), 0)
            main = [count, paths]
    for block in model.blocks:
        if main is not None:
            layout.append(main)
        elif preset in ("hyff", "penne"):
            local = ctx.within(block.cutoff) if getattr(block, "prune", False) else ctx
            layout.append([local.num_edges, 0])
        elif preset == "dpa3":
            local = ctx.within(model.e_rcut)
            triplets = triplet_indices(ctx, model.requires.topology[0]) if model.embed.update_angle else None
            layout.append([local.num_edges, 0 if triplets is None else len(triplets[0])])
        elif binding:
            layout.append([ctx.num_edges, 0])
        else:
            local = ctx.within(block.cutoff)
            layout.append([local.num_edges, len(triplet_indices(ctx, block.request)[0]) if block.triplets else 0])
    return layout


def _active_variants(stages, layout, reference, candidates):
    """Ignore edits to skipped paths, including duplicates of the reference."""
    active = []
    has_angles = any(paths for _, paths in layout)
    for i, stage in enumerate(stages.values()):
        if stage["attr"] in ("atom_fn", "pair_fn"):
            if has_angles:
                continue
        elif stage["layout"] in ("path", "receiver", "chgnet", "line_graph") and not layout[i][1]:
            # ALIGNN still embeds atoms and bonds on an empty line graph.
            if stage["layout"] != "line_graph" or stage["owner"] != "embed":
                continue
        active.append(i)
    if len(active) == len(stages):
        return candidates

    # compile_search shares BlockCode for identical per-stage graphs.
    def signature(execution):
        return execution.grouped, execution.reciprocal, tuple(execution.blocks[i] for i in active)

    # The static plan gets enumerated first. If a simpler candidate has
    # identical live code, prefer it so dormant edits get no timing credit.
    unique = {}
    for candidate in candidates:
        key = signature(candidate)
        if key not in unique or len(candidate.key["sites"]) < len(unique[key].key["sites"]):
            unique[key] = candidate
    unique.pop(signature(reference), None)
    return unique.values()


def _indexed_layout(model, ctx, binding, layout, nodes, endpoints, budget, *, pad):
    """Record the exact degree histogram and the contraction it induces."""
    from ..equivariant._packed_cg import _indexed_rows

    shapes, histograms = [], []
    for block, end, a, c in endpoints:
        local = ctx if binding else ctx.within(model.blocks[block].cutoff)
        edges = local.num_edges
        if edges != layout[block][0]:
            return
        plan = _indexed_rows(getattr(local, end, None), False, nodes, edges, a, c, budget, pad=pad)
        if plan is None:
            return
        counts = plan.counts if plan.counts is not None else torch.bincount(plan.index, minlength=nodes)
        hist = torch.bincount(counts)
        degrees = hist.nonzero().flatten()
        histograms.append([degrees.tolist(), hist[degrees].tolist()])
        shuffled = bool((plan.index[1:] < plan.index[:-1]).any())
        direct = plan.rows * plan.width == edges and not shuffled
        shapes.append([plan.rows, plan.width, plan.blocks is not None, shuffled, direct])
    return dict(indexed_layout=shapes, indexed_histograms=histograms)


def _vector_target(x):
    # Explicit MD execution owns its tiles and local kernels. In
    # particular a tiled block may never enter its measured FX graph.
    from ..nn.md_kernels import md_kernel_settings

    return (x.is_cuda and torch.version.cuda is not None and x.dtype in (torch.float32, torch.float64)
            and md_kernel_settings()["enabled"] is None)


def _can_retry(model):
    # A late refusal may require another forward. RNG state is restored,
    # but module hooks and running statistics cannot be undone. e3nn
    # BatchNorm has the buffers without the PyTorch tracking flag.
    # Scripted submodules expose a mapping without dict.get().
    if any(not can_inline(m) for owner in (model.embed, model.head) for m in owner.modules()):
        return False
    return not any(
        "parametrizations" in m._modules  # e.g. spectral norm updates power iterates on access
        or (m.training and (getattr(m, "track_running_stats", False)
                            or ("running_mean" in m._buffers and m._buffers["running_mean"] is not None)
                            or ("running_var" in m._buffers and m._buffers["running_var"] is not None)))
        for m in model.modules()
    )


@dataclass(frozen=True)
class RecipeSearch:
    reference: Execution
    candidates: tuple[Execution, ...]
    truncated: bool
    strategy: str = "breadth_first"
    workspace_bytes: int | None = None

    def describe(self):
        return dict(
            strategy=self.strategy,
            reference=self.reference.key,
            candidates=[c.key for c in self.candidates],
            truncated=self.truncated,
        )

    def choose(self, model, ctx, policy):
        # Several lowered calls carry literal scratch limits. Changing only
        # the selector would leave these calls on their previous budget.
        if self.workspace_bytes is not None and self.workspace_bytes != policy.workspace_bytes:
            raise ValueError("Workspace limit changed. Reinstall with compile_layers(model, policy=policy).")
        x = _edge_input(ctx)
        eligible = policy.recipe_graph_ids(getattr(getattr(model, "layer_plan", None), "signature", None))
        if (
            x is None
            or (eligible is not None and not eligible)
            or x.dtype not in (torch.float32, torch.float64)
            or x.device.type not in ("cpu", "cuda")
            or torch.is_autocast_enabled(x.device.type)
            or torch.jit.is_tracing()
            or torch._C._are_functorch_transforms_active()
            or getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0
            or (x.is_cuda and torch.cuda.is_current_stream_capturing())
            or not policy.may_match_rows(eligible, x, self.candidates)
            or not can_inline(model)
            or not can_inline(model.embed)
            or any(not can_inline(m) for m in model.blocks.modules())
        ):
            return self.reference
        binding = getattr(model, "block_recipe", {})
        preset = binding.get("preset")
        if preset == "grace" and not ctx.num_edges:
            # The empty GRACE graph returns through the native path.
            return self.reference
        if "stages" in binding:
            if any(not can_inline(m) for owner in (model.embed, model.head) for m in owner.modules()):
                return self.reference
        elif "embedding_program" in binding and any(not can_inline(m) for m in model.embed.modules()):
            return self.reference
        if preset == "spinconv" or "spin_grid" in getattr(model, "recipe_spec", {}):
            # Key calibration by the number of rows actually entering the
            # block, including both directions of symmetrically kept pairs.
            request = model.embed.projection if preset == "spinconv" else model.embed.spin
            selected, _ = request.prepare(ctx)
            ctx = request.selected_graph(ctx, selected)
        nodes = ctx.num_nodes
        if model.node_field == "edge_embedding":
            # The pair embedding is edge-indexed. The reduction still needs
            # a row for every center, including atoms with no neighbors.
            if ctx.inputs.get("Za") is None:
                return self.reference
            nodes = ctx.inputs["Za"].shape[0]
        layout = _layout(model, ctx, binding)
        if layout is None:
            return self.reference
        candidates = self.candidates
        if "clouds" in getattr(model, "recipe_spec", {}):
            from .clouds import support_mismatch

            if support_mismatch(model, model.recipe_spec):
                candidates = tuple(c for c in candidates if "compact_cloud_pairs" not in c.key["operations"])
        if "stages" in binding:
            candidates = _active_variants(binding["stages"], layout, self.reference, candidates)
        elif "embedding_program" in binding:
            layout.append([ctx.num_edges, 0])
        variants = []
        node_graphs = set()
        edge_kernels = set()
        moment_degree = None
        retry_safe = None
        # A pair program has an edge-indexed state, so its local maps
        # cannot borrow timings by node count. Edge-local rewrites and
        # channel trials interpolate only between two checked counts. The
        # workload keeps the actual center count and checks every layout.
        plain_rows = "stages" not in binding and "biknn_graph" not in ctx.inputs
        # A staged program can also have one edge domain. Check the
        # declaration as well as today's sizes: a dormant triplet stage
        # can report zero paths on a graph that happens to be sparse.
        edge_rows = plain_rows or (
            "stages" in binding and "biknn_graph" not in ctx.inputs and x is ctx.rbf
            and 0 < len(x) == ctx.num_edges and all(row == [len(x), 0] for row in layout)
            and all(s["layout"] is None for s in binding["stages"].values())
        )
        wide_steps = getattr(model, "_precision_steps", None)
        subnormal = None
        for c in candidates:
            key = c.key
            # Canonicalize dormant stages first. An unmeasured equivalent
            # may be the canonical live graph and must not be displaced.
            if eligible is not None and key["graph_id"] not in eligible:
                continue
            if "cpu_basis_linear" in key["operations"] or "cpu_basis_layout" in key["operations"]:
                from .basis_linear import _scale_range

                # Equal shapes alone do not distinguish a slow subnormal
                # radial tail from an ordinary basis. Keep both trials
                # eligible since weight pullbacks can win independently.
                if (x.device.type != "cpu" or x.layout != torch.strided or x.is_nested
                        or torch._is_zerotensor(x) or torch._C._functorch.is_legacy_batchedtensor(x)
                        or not x.numel() or (x.numel() + 2) * x.element_size() > policy.workspace_bytes):
                    continue
                if subnormal is None:
                    subnormal = _scale_range(x.detach(), down=False)
                key = dict(key, basis_subnormal=subnormal)
            if not ctx.num_edges and ("receiver_moments_bmm" in key["operations"] or "weighted_lift" in key["operations"]):
                continue
            if "cuda_transport_sum" in key["operations"] or "cuda_rejection_inner" in key["operations"]:
                if c.grouped:
                    if (not plain_rows or x is not ctx.rbf or len(x) != ctx.num_edges
                            or wide_steps is not None or any(row != [len(x), 0] for row in layout)):
                        continue
                    # Exact-only records lack this check on the radial pack.
                    key = dict(key, radial_rows="edges")
                if (not _vector_target(x) or not ctx.num_edges
                        or ("cuda_transport_sum" in key["operations"] and torch.are_deterministic_algorithms_enabled())):
                    continue
            if c.atomic_products and any(b.angle_table is not None for b in c.blocks) and (
                not any(paths for _, paths in layout) or torch.are_deterministic_algorithms_enabled()
            ):
                continue
            if c.reciprocal and (x.ndim != 2 or x.device.type != "cpu" or not x.numel() or x.shape[0] % 2):
                continue
            if "missing_self_pairs" in ctx.cache:
                added = len(ctx.cache["missing_self_pairs"])
                if added and c.grouped:
                    # A projection of the old radial rows cannot be consumed.
                    continue
                key = dict(key, appended_self_pairs=added)
            if "indexed_endpoints" in key:
                if (x.device.type != "cpu" or not plain_rows or not 0 < nodes <= ctx.num_edges
                        or getattr(model, "recipe_spec", {}).get("edge_views")):
                    continue
                signature = _indexed_layout(
                    model, ctx, binding, layout, nodes, key["indexed_endpoints"], policy.workspace_bytes,
                    pad=key.get("indexed_padding", False),
                )
                if signature is None:
                    continue
                key = dict(key, **signature)
            if c.per_slot:
                key = dict(key, slot_shape=list(ctx.inputs["biknn_graph"].neighbor_index.shape[1:]))
            if c.node_local and plain_rows and model.node_field != "edge_embedding":
                # The domain proof is relative to the search reference. An
                # installed block can also change the edge work, e.g. a
                # grouped radial map disappears when selecting a node edit.
                # Require both endpoints for that comparison.
                (edge_kernels if policy.keep_recipe else node_graphs).add(key["graph_id"])
            if c.edge_kernel and edge_rows:
                if "angular_bmm" in key["operations"]:
                    # Only a common unrestricted row layout may transfer.
                    # N and K fix both padded BMM shapes. Also bracket T.
                    if (layout and layout[0][1] > 0 and ctx.num_edges == len(x) > 0
                            and all(row == [len(x), layout[0][1]] for row in layout)):
                        key = dict(key, angular_degree=int(ctx.csr().counts.max().item()))
                        edge_kernels.add(key["graph_id"])
                elif "receiver_moments_bmm" in key["operations"]:
                    # Compare only identical padded N x K shapes. Use the
                    # real center count even for an edge-indexed state.
                    if (not getattr(model, "recipe_spec", {}).get("edge_views") and ctx.num_edges == len(x) > 0
                            and 0 < nodes <= 3 * len(x) and ctx.receiver is not None
                            and ctx.receiver.dtype == torch.long and ctx.receiver.shape == (len(x),)
                            and all(row == [len(x), 0] for row in layout)):
                        if moment_degree is None:
                            i = ctx.receiver
                            counts = i.new_zeros(nodes).scatter_add_(0, i, torch.ones_like(i))
                            moment_degree = int(counts.max().item())
                        key = dict(key, moment_degree=moment_degree)
                        edge_kernels.add(key["graph_id"])
                else:
                    edge_kernels.add(key["graph_id"])
            if c.atomic_products:
                if retry_safe is None:
                    retry_safe = _can_retry(model)
                if not retry_safe:
                    continue
            workspace = c.workspace(ctx, layout, nodes=nodes)
            if "basis_subnormal" in key:
                # Both CPU projections run this probe. Its storage is
                # released before transposes or dynamic product scratch.
                workspace = max(workspace, (x.numel() + 2) * x.element_size())
            if wide_steps is not None:
                # A mixed block schedule can use eight bytes per element
                # even with FP32 inputs. Never reuse a pre-span timing.
                key = dict(key, wide_steps=list(wide_steps))
                workspace *= 8 // x.element_size()
            variants.append((c, key, workspace))
        if not variants:
            return self.reference
        winner = policy.select(
            model,
            "recipe_contractions",
            x,
            variants,
            node_graphs=node_graphs,
            edge_kernels=edge_kernels,
            nodes=nodes,
            layout=layout,
        )
        if winner is not None and winner.grouped and winner.atomic_products:
            # Packed weights and outputs can outlive a local kernel call.
            ctx.cache["_reserved_workspace"] = next(size for candidate, _, size in variants if candidate is winner)
        return winner or self.reference


def _channel_choice(reference, budget, schedule, *, cuda, indexed_padding=False):
    """Try a backend on the unmodified program. Reuse live modules and weights."""
    from copy import deepcopy

    from ..equivariant.product_sum import channel_product, product_sum
    from ..nn.md_kernels import GATHER_SCHEDULES

    indexed = schedule == "indexed_cg"
    packed = indexed or schedule == "packed_cg"
    polynomial = schedule == "polynomial"
    # A bank of row-local products and a gathered receiver reduction
    # write disjoint sites. Try the full graph as a separate measurement.
    composed = schedule in GATHER_SCHEDULES and reference.key["operations"] == ["polynomial_channel_products"]
    rule = schedule if packed else "channel_products" if schedule == "joint" else schedule + "_channel_products"
    endpoints = set()
    sites, code, domains = [], [], set()
    gated = False
    # On CPU, group row products sharing a right factor together with
    # the packed receiver schedule. Keep the receiver-only trial too.
    grouped_cpu = schedule == "grouped" and not cuda
    atomic = composed or packed or polynomial or grouped_cpu or schedule == "bmm"

    # Here cuda means the full FP32 kernel set. The separate FP64
    # receiver trial can only run sites with a gathered source tensor.
    gathered_only = composed or (schedule == "segmented" and not cuda)

    def gathered(n):
        return n.target is product_sum and len(n.args) == 7 and n.args[6] is not None

    def channel_node(n):
        if gathered_only:
            return gathered(n)
        if polynomial:
            return cuda and "polynomial_uuu" in n.meta and n.target is channel_product
        if indexed:
            return n.target is channel_product and "indexed_cg" in n.meta
        if packed:
            return "packed_cg" in n.meta
        if "packed_cg" in n.meta and not n.meta.get("analytic_uuu"):
            return False
        if grouped_cpu:
            return n.op == "call_function" and (n.target is product_sum or n.meta.get("grouped_uuu", False))
        if schedule == "bmm":
            return n.op == "call_function" and n.target is product_sum
        return (n.op == "call_function" and n.target in (channel_product, product_sum)
                and ((cuda and schedule != "direct") or n.meta.get("analytic_uuu", False)))

    nodes = (n for block in reference.blocks for n in block.fn.graph.nodes)
    if schedule == "joint" and torch.are_deterministic_algorithms_enabled():
        # A single declined site invalidates the whole trial. Receiver
        # reductions and CUDA float32 external weights require _accelerated.
        # The shared-weight and CPU analytic paths still run in PyTorch.
        if any(channel_node(n) and (n.target is product_sum or (cuda and len(n.args) == 4))
               for n in nodes):
            return
    if polynomial:
        # Include terminal scalar contractions once a single site needs
        # general terms. Preserve the shorter schedule for simple-only graphs.
        if not any(channel_node(n) and not n.meta.get("analytic_uuu") for n in nodes):
            return
    elif grouped_cpu:
        if not any(n.meta.get("grouped_uuu", False) for n in nodes):
            return
    elif not packed and schedule not in ("joint", "direct") and not any(
        channel_node(n) and n.target is product_sum and (schedule not in GATHER_SCHEDULES or gathered(n))
        for n in nodes
    ):
        return
    for index, block in enumerate(reference.blocks):
        if not any(map(channel_node, block.fn.graph.nodes)):
            code.append(block)
            continue
        # Only clone the stateless FX graph. A guarded decline at even
        # one site disqualifies this trial from calibration.
        graph = deepcopy(block.fn.graph)
        for n in graph.nodes:
            if not channel_node(n):
                continue
            sites.append(f"block{index}.{n.name}:{rule}")
            n.kwargs = dict(n.kwargs, budget=budget)
            if packed:
                from ..equivariant._packed_cg import packed_cg

                domains.add(n.meta["packed_cg"])
                if indexed:
                    endpoints.add((index, n.meta["indexed_cg"], *n.meta["cg_widths"]))
                    n.kwargs = dict(n.kwargs, indexed=True, pad=indexed_padding)
                n.op, n.target = "call_function", packed_cg
                n.meta["is_wrapped"] = True
                continue
            if atomic:
                n.kwargs = dict(n.kwargs, atomic=True)
            if polynomial:
                domains.add(n.meta["polynomial_uuu"])
            gated |= "post_scale" in n.kwargs
            if grouped_cpu or polynomial or n.target is product_sum or schedule == "direct":
                n.kwargs = dict(n.kwargs, schedule=schedule)
        code.append(replace(block, fn=fx.GraphModule(block.fn, graph)))
    if not sites:
        return
    version = "v3" if grouped_cpu else "v2" if gated else "v1"
    if indexed and indexed_padding:
        version = "padded-v1"
    features = {}
    if indexed:
        features["indexed_endpoints"] = [list(pair) for pair in sorted(endpoints)]
        if indexed_padding:
            features["indexed_padding"] = True
    return reference.rewrite(code, rule, sites, version=version, atomic=atomic, node_local=domains == {"node"},
                             edge_kernel=not (packed or polynomial) or domains == {"edge"}, **features)


def _mixed_shapes(model):
    from e3nn import o3

    for m in model.modules():
        if type(m) is not o3.TensorProduct or m.internal_weights or m.shared_weights:
            continue
        shapes = {((m.irreps_in1[i.i_in1].mul - 1).bit_length(),
                   (m.irreps_out[i.i_out].ir.dim - 1).bit_length())
                  for i in m.instructions if i.connection_mode == "uvu"}
        if len(shapes) > 1:
            return True
    return False


def compile_search(model, groups, max_variants, *, algebra=False, search_strategy=None,
                   workspace_bytes=None, fields=(), recorded=None, recorded_recipes=(), indexed_padding=False):
    """Share stateless code between alternatives and scheduled uses of each block."""
    if recorded_recipes:
        recorded = set().union(*recorded_recipes)
    bound = getattr(model, "block_recipe", {})
    spec, programs, fuse_edges = search_inputs(model)
    strategy = resolve_search_strategy(search_strategy, algebra)
    reference, candidates, truncated = enumerate_rewrites(
        programs,
        fuse_edges=fuse_edges,
        projections=bool(groups),
        reciprocal=(algebra and (recorded is None or "reciprocal_projection" in recorded)
                    and reciprocal_eligible(model, groups, fields)),
        max_variants=max_variants,
        algebra=algebra,
        search_strategy=strategy,
    )
    channels = algebra and fuse_edges and workspace_bytes is not None and any(
        op.kind in ("irreps_tp", "irreps_channelwise", "channel_product", "sparse_cg")
        for program in programs.values() for op in program.ops
    )
    # A backend with an unconditional veto must not consume a search
    # slot. Keep the runtime checks in case the execution context changes.
    per_edge = algebra and workspace_bytes is not None
    matrix = per_edge and not torch.are_deterministic_algorithms_enabled()
    angular = matrix and (recorded is None or "angular_bmm" in recorded) and any(
        op.kind == "angular_bilinear" for p in programs.values() for op in p.ops
    )
    lifts = per_edge and any(op.kind in ("weighted_channels", "degree_modulate")
                             for p in programs.values() for op in p.ops)
    moments = matrix and lifts and (recorded is None or "receiver_moments_bmm" in recorded)
    cuda = (channels or lifts) and any(p.is_cuda and p.dtype == torch.float32 for p in model.parameters())
    rows = cuda and lifts and (recorded is None or "weighted_lift" in recorded)
    # Vector transport can also consume FP64 gates. A row-local inner
    # product has no atomic reduction and remains eligible in strict mode.
    transport = matrix and fuse_edges and (recorded is None or "cuda_transport_sum" in recorded) and any(
        op.kind in ("transport_sum", "sum_receiver") and
        (p.ports[op.name].irrep == "1o" or p.ports[op.name].irrep.startswith("polynomial:"))
        for p in programs.values() for op in p.ops
    )
    rejection = per_edge and (recorded is None or "cuda_rejection_inner" in recorded) and any(
        op.kind == "rejection_inner" for p in programs.values() for op in p.ops
    )
    vectors = (transport or rejection) and any(_vector_target(p) for p in model.parameters())
    cpu_basis = per_edge and (recorded is None or {"cpu_basis_linear", "cpu_basis_layout"} & recorded) and any(
        p.device.type == "cpu" and p.dtype in (torch.float32, torch.float64) for p in model.parameters()
    )
    if not (candidates or channels or angular or moments or rows or vectors or cpu_basis):
        return None
    packed = columns = 0
    for group in groups:
        for path in group:
            layer = model.get_submodule(path)
            packed += layer.weight.numel() + (layer.bias.numel() if layer.bias is not None else 0)
            # nn.Linear and DenseLayer both store rows in output-channel order.
            columns += layer.weight.shape[0]
    calls = Counter(spec["schedule"])
    shells = getattr(model.embed, "packed_shells", None)
    cache = {}
    if "stages" in bound:
        from .bind import lower_stage
    elif "interaction_ports" in bound:
        from .bind import embedding_paths, interaction_adapter

        ports = bound["interaction_ports"]
        lower_bound = interaction_adapter(bound["preset"]).lower_block
    elif bound:
        from .bind_irreps import _lower as lower_bound

        ports = bound["irreps_ports"]

    def compile_one(alt):
        code = []
        for index, (name, program) in enumerate(alt.blocks.items()):
            key = name, repr(program.ops)
            if key not in cache:
                if "stages" in bound:
                    cache[key] = BlockCode(lower_stage(program, bound["stages"][name]), None)
                elif bound:
                    if name == bound.get("embedding_program"):
                        inputs, _ = bound["embedding_ports"]
                        paths = embedding_paths(bound, program)
                    else:
                        inputs, _ = ports[name]
                        paths = bound["bindings"][name]
                    cache[key] = BlockCode(lower_bound(program, inputs, paths), None)
                else:
                    cache[key] = _lower_block(program, model.blocks[index], calls[name] > 1, fuse_edges)
            code.append(cache[key])
        return _compile(
            alt, tuple(code), packed, columns, reference=reference,
            packed_shells=0 if shells is None else shells.numel(),
        )

    baseline = compile_one(reference)
    choices, layouts = [], ()

    def include(trial):
        nonlocal truncated
        if trial is not None:
            if len(choices) >= max_variants:
                truncated = True
                return False
            choices.append(trial)
        return True

    if vectors:
        from .vector_contractions import vector_choices

        for trial in vector_choices(reference, compile_one, workspace_bytes, transport=transport, rejection=rejection):
            if not include(trial):
                break
    if angular:
        from .angle_bmm import angle_choice

        include(angle_choice(baseline, spec, [calls[name] for name in reference.blocks]))
    if channels:
        from ..nn.md_kernels import CUDA_CHANNEL_SCHEDULES

        layouts = CUDA_CHANNEL_SCHEDULES if cuda else ("joint",)
        if not cuda and any(p.is_cuda and p.dtype == torch.float64 for p in model.parameters()):
            # Only the gathered receiver kernel has an FP64 CUDA reduction.
            # Do not advertise unrelated FP32 kernels or select row products.
            layouts = ("segmented", "joint")
        if not cuda and all(p.device.type == "cpu" for p in model.parameters()):
            # A complete bank can also cover a simple scalar readout.
            # Try it before the trial that only accelerates the latter.
            layouts = ("packed_cg", "indexed_cg", "joint", "bmm", "grouped")
            if recorded is not None and "indexed_cg" not in recorded:
                layouts = tuple(k for k in layouts if k != "indexed_cg")
        if torch.are_deterministic_algorithms_enabled():
            layouts = tuple(k for k in layouts if k in ("joint", "polynomial"))
        if recorded is not None and "polynomial_channel_products" not in recorded:
            layouts = tuple(k for k in layouts if k != "polynomial")
        for layout in layouts:
            if layout == "grouped" and cuda and not _mixed_shapes(model):
                continue
            trial = _channel_choice(baseline, workspace_bytes, layout, cuda=cuda, indexed_padding=indexed_padding)
            if not include(trial):
                break
    # Gather and lift rewrites act on sites disjoint from the row products.
    # Retain individual controls and benchmark each composition on its own.
    products = next((c for c in choices if c.key["operations"] == ["polynomial_channel_products"]), None)
    if moments or rows:
        from .moment_bmm import moment_choice

        def add_lifts(per_row):
            for base in (baseline, products):
                if base is not None and not include(moment_choice(base, workspace_bytes, per_row=per_row)):
                    break

        if moments:
            add_lifts(False)
    if (vectors and len(groups) == 1 and tuple(fields) == ("rbf",) and "stages" not in bound
            and not spec.get("edge_views") and (recorded is None or any(
                "radial_projection" in ops and ("cuda_transport_sum" in ops or "cuda_rejection_inner" in ops)
                for ops in recorded_recipes))):
        # Keep the first three controls. A composition has its own timing,
        # even if each of its parts already appeared in a shorter profile.
        head = min(max(0, min(3, max_variants) - len(choices)), len(candidates))
        choices.extend(map(compile_one, candidates[:head]))
        candidates = candidates[head:]
        if len(choices) < max_variants or not (truncated or candidates):
            def compile_grouped(alt):
                # The only added read is a single pack of the original RBF.
                # Require its live rows to match every vector site in choose().
                return replace(compile_one(alt), edge_kernel=True)

            joint = next(vector_choices(reference.group(), compile_grouped, workspace_bytes,
                                        transport=transport, rejection=rejection), None)
            if joint is not None and (recorded is None or tuple(joint.key["operations"]) in recorded_recipes):
                include(joint)
    if cpu_basis:
        from .basis_linear import basis_choice

        # Preserve the static and reciprocal controls at small caps. Old
        # measured profiles omit this rule and keep their entire prefix.
        head = min(max_variants - len(choices), 2)
        choices.extend(map(compile_one, candidates[:head]))
        candidates = candidates[head:]
        if recorded is None or "cpu_basis_linear" in recorded:
            include(basis_choice(baseline, workspace_bytes, model))
        if recorded is None or "cpu_basis_layout" in recorded:
            uses = [calls[name] for name in reference.blocks]
            include(basis_choice(baseline, workspace_bytes, model, uses=uses))
    remaining = max_variants - len(choices)
    truncated = truncated or len(candidates) > remaining
    choices.extend(map(compile_one, candidates[:remaining]))
    if rows:
        add_lifts(True)
    if products is not None:
        from ..nn.md_kernels import GATHER_SCHEDULES

        for layout in GATHER_SCHEDULES:
            if layout not in layouts or (recorded is not None and layout + "_channel_products" not in recorded):
                continue
            if not include(_channel_choice(products, workspace_bytes, layout, cuda=True)):
                break
    return RecipeSearch(baseline, tuple(choices), truncated, strategy, workspace_bytes) if choices else None
