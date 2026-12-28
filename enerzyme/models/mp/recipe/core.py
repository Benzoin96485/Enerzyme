"""Assemble checked recipe blocks into the standard Enerzyme Core."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from functools import partial
from dataclasses import asdict, replace

import torch

from ...allscaip.geometry import BiKNNTopology
from ..basis.envelope import Envelope
from ..block import Block, BlockState
from ..core import ComposableCore, FieldEmbed
from ..graph import EdgeSelectionRequest, GraphRequires, HarmonicsRequest, ReverseEdgeRequest, RotationRequest
from ..head import FeatureHead, Head
from ..nn.element_experts import element_groups, numbered_groups
from ..nn.guards import can_inline
from ..ops import batch_size_from_counts
from . import axial, neighbors, roles
from .geometry import Geometry, build_stack, triplet_indices, triplet_request
from .ir import _width, check_recipe
from .lower import affine_sums, lower, radial_names
from .optimize import plan, split_radial


_FRAME_OPS = {"rotate", "rotate_inv", "rotate_transpose", "gather_degree_rotate", "rotated_sum", "zonal_inverse"}


def _window(spec, cutoff=None):
    exponent = spec.get("window_exponent")
    kind = "polynomial_p" if exponent else spec.get("window_kind", "cosine")
    # A shorter window must not prune edges used by a softmax or a biased map.
    return Envelope(kind, cutoff or spec.get("window_cutoff", spec["cutoff"]), exponent=exponent or 5)


def matches_window(owner, spec, cutoff=None):
    """Verify a live window against the geometry assumed by a source analysis."""
    window = getattr(owner, "window", None)
    if (type(window) is not Envelope or not can_inline(window) or "on_graph" in vars(window)
            or getattr(owner, "window_input", None) != spec.get("window_input")):
        return False
    expected = _window(spec, cutoff)
    if any(getattr(window, key) != getattr(expected, key) for key in ("kind", "cutoff", "cuton", "exponent")):
        return False
    if expected.c3 is None:
        return window.c3 is None
    return (type(window.c3) is type(expected.c3) and can_inline(window.c3)
            and window.c3.rcut == expected.c3.rcut and window.c3.p == expected.c3.p)


def _window_values(ctx, window, field, parent=None):
    if field == "cutoff_values_sr" and ctx.cutoff_values is not None:
        if ctx.cutoff_values.shape not in ((ctx.num_edges,), (ctx.num_edges, 1)):
            raise ValueError("cutoff_values_sr needs one weight per edge")
        return ctx.cutoff_values.reshape(ctx.num_edges, 1).to(ctx.dist.dtype)
    if field and (values := ctx.inputs.get(field)) is not None:
        full = parent if parent is not None else ctx
        if values.shape not in ((full.num_edges,), (full.num_edges, 1)):
            raise ValueError(f"{field} needs one weight per edge")
        if full is not ctx:
            values = values.index_select(0, full.edge_indices(window.cutoff, strict=True))
        # Geometry and the network can use different floating-point types.
        # Keep the external gate in the same type as the graph's radial input.
        return values.reshape(-1, 1).to(ctx.rbf.dtype)
    return ctx.cached(("recipe_window", window.cutoff), lambda: window.on_graph(ctx).reshape(-1, 1))


class _RecipeEmbed(FieldEmbed):
    node_species = False

    def __init__(self, state, rotation, spec, fixed):
        width = state["x"].width
        super().__init__(
            width=width,
            vector_channels=state["v"].width if "v" in state else None,
            add_fields=spec.get("add_embeddings", ()),
        )
        fields = spec.get("embedding_inputs", {})
        self.edge_only = "edge_embedding" in fields and "atom_embedding" not in fields
        self.isolated_references = spec.get("isolated_references", False)
        self.shared_shift = False
        self.isolated_nodes = False
        if "edge_embedding" in fields:
            fixed.add("edge_embedding")
        if self.edge_only:
            self.input_fields = ("edge_embedding", "Za")
        self.extra = {k: p for k, p in state.items() if k not in ("x", "v")}
        self.rotation = rotation
        self.node_species = "_atomic_numbers" in fixed
        self.route_experts = "_element_groups" in fixed
        self.numbered_experts = False
        self.window = None
        self.window_input = spec.get("window_input")
        if spec.get("sphc", {}).get("init") == "weighted_sum":
            self.window = _window(spec)
            fixed.add("sh")
        self.geometry = Geometry(spec, fixed) if fixed or "edge_views" in spec or "bond_graph" in spec else None
        self.request = triplet_request(spec)

    def radial_window(self):
        return self.window.signature() if self.window is not None else None

    def forward(self, inputs, ctx):
        if self.edge_only:
            # The input has one row per bond. Za supplies the node axis,
            # including isolated atoms that never appear in either index.
            x = inputs["edge_embedding"].new_zeros((ctx.num_nodes, self.width))
            v = x.new_zeros((ctx.num_nodes, 3, self.vector_channels)) if self.vector_channels else None
            state = BlockState(x, v)
        else:
            for key in self.add_fields:
                extra = inputs.get(key)
                if extra is not None and (not torch.is_tensor(extra) or extra.shape != inputs[self.field].shape):
                    raise ValueError(f"{key} must have the same shape as {self.field}")
            state = super().forward(inputs, ctx)
        if self.shared_shift or self.isolated_nodes:
            ctx.cache["isolated_layers"] = [state.scalar]
        elif self.isolated_references:
            # Keep the edge list unchanged. The second copy has degree zero
            # and follows exactly the same local maps and shared parameters.
            state = BlockState(torch.cat((state.scalar, state.scalar), dim=0))
        if self.node_species:
            ctx.cache["recipe_input", "_atomic_numbers"] = ctx.inputs["Za"].reshape(-1).long()
        if self.route_experts:
            groups = ctx.cache.get("element_groups")
            if groups is None:
                prepare = numbered_groups if self.numbered_experts else _recipe_element_groups
                groups = prepare(ctx.inputs["Za"])
            ctx.cache["recipe_input", "_element_groups"] = groups
        if self.geometry is not None:
            self.geometry(ctx)
        if not self.extra:
            return state
        edge, aux = {}, {}
        for name, port in self.extra.items():
            if port.irrep == "sphc" and self.window is not None:
                weights = _window_values(ctx, self.window, self.window_input).to(state.scalar.dtype)
                aux[name] = ctx.sum_receiver(weights * ctx.cache["recipe_input", "sh"])
                continue
            # A wider/narrower tower starts empty until an explicit scalar projection seeds it.
            if name == "s" and port.irrep == "sphere" and port.width == state.scalar.shape[-1]:
                n = port.coefficients
                aux[name] = torch.nn.functional.pad(state.scalar.unsqueeze(1), (0, 0, 0, n - 1))
                continue
            if port.domain == "slot":
                shape = inputs["biknn_graph"].neighbor_index.shape[1:]
                aux[name] = state.scalar.new_zeros((*shape, port.width))
                continue
            if port.domain == "edge":
                count = ctx.num_edges
            elif port.domain in ("bond", "bond_angle"):
                key = "bond_representative" if port.domain == "bond" else "angle_left"
                count = ctx.cache["recipe_input", key].shape[0]
            elif port.domain.startswith("edges:"):
                count = ctx.cache["recipe_input", port.domain[6:] + "_receiver"].shape[0]
            elif port.domain.startswith(("angles:", "torsions:")):
                count = ctx.cache["recipe_input", port.domain.split(":", 1)[1] + "_target"].shape[0]
            elif port.domain == "fragment_edge":
                count = ctx.cache["recipe_input", "_atoms"].shape[0]
            elif port.domain in neighbors.DOMAINS:
                count = ctx.cache["recipe_input", port.domain + "_source"].shape[0]
            elif port.domain == "triplet":
                count = triplet_indices(ctx, self.request)[0].shape[0]
            else:
                count = state.scalar.shape[0]
            target = edge if port.domain == "edge" else aux
            target[name] = state.scalar.new_zeros((count, *port.shape))
        if self.isolated_nodes:
            ctx.cache["isolated_aux"] = tuple(aux.values())
        return BlockState(state.scalar, state.equi, edge, aux)


def _recipe_element_groups(Za):
    return element_groups(Za.reshape(-1).long() - 1)


class _SpinEmbed(_RecipeEmbed):
    def forward(self, inputs, ctx):
        selection, frames = self.spin.prepare(ctx)
        edges = self.spin.selected_graph(ctx, selection)
        ctx.cache["spin_frames"] = self.spin, edges, frames
        ctx.cache["spin_index"] = 0
        return super().forward(inputs, edges)


class _ElementEmbed(_RecipeEmbed):
    # Split sizes depend on species alone. Compute outside coordinate VJPs.
    topology_fields = ("Za",)

    def prepare_force_topology(self, Za):
        return numbered_groups(Za) if self.numbered_experts else _recipe_element_groups(Za)


class _BiKNNEmbed(BiKNNTopology, _RecipeEmbed):
    def __init__(self, state, rotation, spec, fixed):
        from .biknn import graph_params

        super().__init__(state, rotation, spec, fixed)
        self.input_fields += BiKNNTopology.input_fields
        self.graph_params = graph_params(spec)

    def forward(self, inputs, ctx):
        from .biknn import prepare

        graph = inputs["biknn_graph"]
        prepare(ctx, graph)
        state = super().forward(inputs, ctx)
        if self.graph_params.use_padding:
            padded = torch.nn.functional.pad(state.scalar, (0, 0, 0, graph.max_num_nodes - graph.num_nodes))
            state = state.with_scalar(padded)
        return state


class _PaddedSlotHead(FeatureHead):
    def forward(self, state, ctx, taps, inputs):
        outputs = super().forward(state, ctx, taps, inputs)
        return {key: feature[:ctx.num_nodes] for key, feature in outputs.items()}


class _NeighborhoodEmbed(_RecipeEmbed):
    limit = None
    bounded = False

    def __init__(self, state, rotation, spec, fixed):
        super().__init__(state, rotation, spec, fixed)
        self.limit = spec.get("neighbors", {}).get("max_neighbors")
        self.bounded = neighbors.bounded(spec)
        self.axial = axial.AxialFrame(spec["sphere"]["lmax"]) if "_axial_frame" in fixed else None

    def forward(self, inputs, ctx):
        if self.limit or self.bounded:
            neighbors.prepare(ctx, self.limit, self.fragments if self.bounded else None)
        if self.axial is not None:
            ctx.cache["recipe_input", "_axial_frame"] = self.axial(ctx.cache["recipe_input", "node_position"])
        return super().forward(inputs, ctx)


class _FragmentEmbed(_NeighborhoodEmbed):
    topology_fields = ("Ra", "Za", "batch_seg", "cluster_ids")

    def __init__(self, state, rotation, spec, fixed):
        super().__init__(state, rotation, spec, fixed)
        self.fragments = dict(spec["fragments"])

    def prepare_force_topology(self, Ra, Za, batch_seg, cluster_ids):
        from .fragments import topology

        if Ra is None or not Ra.shape[0] or torch.is_autocast_enabled(Ra.device.type):
            return None
        if self.bounded:
            return neighbors.topology(self.fragments, Ra, batch_seg, cluster_ids)
        return topology(self.fragments, Ra, Za, batch_seg, cluster_ids)

    def forward(self, inputs, ctx):
        from .fragments import prepare

        if not self.bounded:
            prepare(ctx, self.fragments)
        return super().forward(inputs, ctx)


class _EdgeOutput(Head):
    output_fields = ("edge_feature",)

    def __init__(self, source):
        super().__init__()
        self.source = source

    def forward(self, state, ctx, taps, inputs):
        return {"edge_feature": state.edge[self.source]}


class _FeatureOutputs(FeatureHead):
    def __init__(self, *args, outputs, flat_layout=None, matrix_outputs=(), split_angular=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.flat_layout = flat_layout
        self.matrix_outputs = matrix_outputs
        self.split_angular = split_angular
        self.outputs = tuple(
            (name, key["state"], True) if isinstance(key, dict) else (name, key, False)
            for name, key in outputs.items()
        )
        self.output_fields += tuple(outputs)
        if split_angular:
            self.output_fields += ("atom_l2_feature",)

    def forward(self, state, ctx, taps, inputs):
        out = super().forward(state, ctx, taps, inputs)
        if self.flat_layout is not None:
            feature = out["atom_feature"]
            if self.output_mode == "layers":
                rows = feature.movedim(-1, 1)
                flat = self.flat_layout(rows.flatten(0, 1))
                out["atom_feature"] = flat.unflatten(0, rows.shape[:2]).transpose(1, 2)
            else:
                out["atom_feature"] = self.flat_layout(feature)
        for field, key, reduce_channels in self.outputs:
            value = state.equi if key == "v" else state.aux[key]
            if field in self.matrix_outputs:
                value = value.unflatten(1, (3, 3))
            if field == "atom_vector_feature" and self.split_angular:
                out["atom_l2_feature"] = value[:, 3:].contiguous()
                value = value[:, :3].contiguous()
            elif field == "atom_l2_feature":
                value = value.contiguous()
            out[field] = value.sum(dim=-1) if reduce_channels else value
        return out


class _ReferenceHead(_FeatureOutputs):
    def __init__(self, source, outputs, matrix_outputs, split_angular):
        super().__init__("layers", source=source, outputs=outputs, matrix_outputs=matrix_outputs,
                         split_angular=split_angular)
        self.output_fields += ("isolated_atom_feature",)

    def forward(self, state, ctx, taps, inputs):
        out = super().forward(state, ctx, taps, inputs)
        if "isolated_layers" in ctx.cache:
            isolated = torch.stack(ctx.cache["isolated_layers"][1:], dim=-1)
        else:
            isolated = out["atom_feature"].chunk(2, dim=0)[1]
            out = {key: value.chunk(2, dim=0)[0] for key, value in out.items()}
        out["isolated_atom_feature"] = isolated
        return out


class RecipeBlock(Block):
    _runtime_rows = None
    precision_cache_inputs = (("recipe_input", "_atomic_numbers"),)

    @property
    def precision_fields(self):
        # State enters and leaves through the explicit block result. A
        # private cache can then safely recompute geometry and radial banks.
        if (type(self) is not RecipeBlock or not self._precision_local or self.triplets
                or self.cutoff is not None or self.frame is not None or self.rotation
                or self.needs_mask or self.needs_positions or self.needs_batch
                or self.isolated_shift is not None or self.isolated_nodes is not None
                or any(key != "_atomic_numbers" for key in self.fixed_inputs)):
            return None
        return ("dist", "vec", "rbf", "cutoff_values")

    def __init__(self, program, state, spec, optimize, shared_name, frame, fuse_edges):
        super().__init__()
        self.vectors = "v" in state
        self.extra = tuple((k, p.domain == "edge") for k, p in state.items() if k not in ("x", "v"))
        self.cutoff = program.cutoff
        self.window = _window(spec, self.cutoff)
        self.window_input = spec.get("window_input")
        ops = program.ops
        self._precision_local = not any(op.kind in ("irreps_batch_norm", "dropout", "graph_drop_path")
                                        or isinstance(op.literal, dict) and op.literal.get("dropout") for op in ops)
        self.needs_positions = any(op.kind == "euclidean_attention" for op in ops)
        self.needs_mask = any(op.kind == "performer" for op in ops)
        self.needs_batch = any(op.kind in ("equilibrate_charge", "graph_softmax", "graph_drop_path") for op in ops)
        reads = {k for op in ops for k in op.inputs}.union(program.returns)
        self.needs_window = "window" in reads
        self.needs_unit = "direction" in reads or any(op.kind == "transport_sum" and len(op.inputs) == 3 for op in ops)
        self.triplets = any(program.ports[k].domain == "triplet" for k in reads)
        self.request = triplet_request(spec, self.cutoff)
        self.fixed_inputs = program.fixed_inputs
        self.harmonics_sign = spec.get("harmonics_sign", 1)
        self.normalize_harmonics = spec.get("normalize_harmonics", True)
        self.harmonics = max(
            (
                op.literal
                for op in ops
                if op.kind in ("harmonics", "unit_harmonics", "irreps_harmonics", "irreps_so3_harmonics")
            ),
            default=0,
        )
        self.rotation = max((program.ports[op.name].degree for op in ops if op.kind == "axial_linear"), default=0)
        self.species = any(
            op.kind in ("species", "species_table", "species_select") and op.literal["endpoint"] != "node" for op in ops
        )
        self.frame = frame if any(op.kind in _FRAME_OPS for op in ops) else None
        self.radial = None
        self.radial_inputs = {}
        self.cache_key = None
        extra_names = [name for name, _ in self.extra] + list(self.fixed_inputs)
        if shared_name:
            radial, program = split_radial(program)
            if radial is not None:
                self.radial = lower(radial, (), optimize, radial_only=True)
                self.radial_inputs = radial_names(radial, optimize)
                extra_names.extend(radial.returns)
                if optimize:
                    self.cache_key = ("recipe_radial", shared_name)
        self.nonself_rows = self.cutoff is None and any(op.kind == "sum_other_receiver" for op in ops)
        self.fragment_count = "fragment_position" not in extra_names and any(op.kind == "fragment_mean" for op in ops)
        self.fn = lower(program, extra_names, optimize, fuse_edges=fuse_edges)
        self.fn_inputs = radial_names(program, optimize)
        self.affine_sums = affine_sums(program)
        self.isolated_shift = None
        self.isolated_nodes = None

    def radial_window(self):
        if self.needs_window and self.cutoff is None:
            return self.window.signature()

    def named_radial_projections(self):
        if self.cutoff is not None or not can_inline(self):
            return
        for owner, names in ((self.radial, self.radial_inputs), (self.fn, self.fn_inputs)):
            if names and can_inline(owner):
                for key, source in names.items():
                    layer = getattr(owner, key)
                    if type(layer) is torch.nn.Linear and can_inline(layer):
                        yield source, layer

    def forward(self, state, ctx, *, prefix=None):
        parent = ctx
        ctx = ctx.within(self.cutoff)
        wigner = inverse = source_z = target_z = None
        if self.frame is not None:
            external = ctx.inputs.get(self.frame.frame_field) if self.frame.frame_field else None
            if self.cutoff and external is not None:

                def selected_frame():
                    indices = parent.edge_indices(self.cutoff, strict=True)
                    req = self.frame
                    return ctx.edge_rotation(
                        req.lmax,
                        req.backend,
                        mmax=req.mmax,
                        edge_sign=req.edge_sign,
                        frame=external.index_select(0, indices),
                    )

                wigner, inverse = ctx.cached(("recipe_frame", self.frame), selected_frame)
            else:
                wigner, inverse = self.frame.prepare(ctx)
        if self.species:

            def gather_species():
                z = ctx.inputs["Za"].long()
                return z[ctx.sender], z[ctx.receiver]

            source_z, target_z = ctx.cached("recipe_species", gather_species)
        extra = tuple((state.edge if edge else state.aux)[k] for k, edge in self.extra)
        # Narrow bond geometry in the same order as the block's radial features.
        for key in self.fixed_inputs:
            value = parent.cache["recipe_input", key]
            if self.cutoff is not None and key in ("bond_direction", "bond_length", "bond_vector"):
                value = value.index_select(0, parent.edge_indices(self.cutoff, strict=True))
            extra += (value,)
        cache = ctx.cache if not torch.compiler.is_compiling() and "_projection_group" in ctx.cache else None
        incoming, outgoing = triplet_indices(parent, self.request) if self.triplets else (None, None)
        execution = None
        radial, dynamic = self.radial, self.fn
        if prefix is not None:
            dynamic = partial(prefix, self.fn)
        elif not torch.compiler.is_compiling():
            execution = parent.cache.get(("recipe_execution", self))
            if execution is not None:
                dynamic = partial(execution.fn, self.fn)
                if self.radial is not None:
                    radial = partial(execution.radial, self.radial)
        window = _window_values(ctx, self.window, self.window_input, parent) if self.needs_window else None
        molecules = ()
        if self.needs_positions or self.needs_mask or self.needs_batch:
            batch = ctx.batch if ctx.batch is not None else ctx.receiver.new_zeros(ctx.num_nodes)
            positions = ctx.inputs["Ra"].to(state.scalar.dtype) if self.needs_positions else None
            if self.needs_mask:
                from ..nonlocal_.performer import molecule_mask

                count, mask = molecule_mask(parent, state.scalar.dtype)
                molecules = (positions, batch, count, mask)
            else:
                molecules = (positions, batch, batch_size_from_counts(ctx.inputs.get("N")))
        if self.radial is not None:

            def project():
                if cache is not None and self.radial_inputs:
                    return radial(ctx.rbf, window, source_z, target_z, radial_cache=cache)
                return radial(ctx.rbf, window, source_z, target_z)

            extra += ctx.cached(self.cache_key, project) if self.cache_key else project()
        options = {"radial_cache": cache} if cache is not None and self.fn_inputs else {}
        if self.nonself_rows and "nonself_rows" in ctx.cache:
            options["nonself_rows"] = ctx.cache["nonself_rows"]
        if self.fragment_count and "lsrm_fragment_count" in ctx.cache:
            options["fragment_count"] = ctx.cache["lsrm_fragment_count"]
        if execution is not None and execution.angle_table is not None:
            extra += (execution.angle_table.prepare(parent, extra, incoming),)
        receiver, sender = ctx.receiver, ctx.sender
        if self._runtime_rows is not None:
            if dynamic is not self.fn:
                raise ValueError("runtime rows require the frozen FX block")
            rows = self._runtime_rows(self, ctx)
            receiver, sender = rows.layout.i, rows.layout.j
            dynamic = partial(dynamic, rows)
        result = dynamic(
            ctx.rbf,
            window,
            state.scalar,
            state.equi,
            extra,
            ctx.unit() if self.needs_unit else None,
            receiver,
            sender,
            state.scalar.shape[0],
            incoming,
            outgoing,
            ctx.num_edges,
            ctx.spherical_harmonics(self.harmonics, normalize=self.normalize_harmonics, edge_sign=self.harmonics_sign)
            if self.harmonics else None,
            ctx.edge_rotation(self.rotation).wigner if self.rotation else None,
            source_z,
            target_z,
            wigner,
            inverse,
            *molecules,
            **options,
        )
        if prefix is not None:
            return result
        if self.isolated_shift is not None:
            references = parent.cache["isolated_layers"]
            references.append(self.isolated_shift(self.fn, references[-1]))
        elif self.isolated_nodes is not None:
            references = parent.cache["isolated_layers"]
            isolated = self.isolated_nodes(self.fn, references[-1], parent.cache["isolated_aux"])
            references.append(isolated[0])
            parent.cache["isolated_aux"] = isolated[1:]
        vector = result[1] if self.vectors else None
        if not self.extra:
            return BlockState(result[0], vector)
        edge, aux = {}, {}
        for (key, is_edge), value in zip(self.extra, result[2 if self.vectors else 1 :]):
            target = edge if is_edge else aux
            target[key] = value
        return BlockState(result[0], vector, edge, aux)


class _SpinBlock(RecipeBlock):
    def named_radial_projections(self):
        # A symmetric cap can select fewer rows than the pre-Core basis.
        return ()

    def forward(self, state, ctx, *, prefix=None):
        request, edges, frames = ctx.cache["spin_frames"]
        if not torch.compiler.is_compiling() and edges is not ctx:
            execution = ctx.cache.get(("recipe_execution", self))
            if execution is not None:
                edges.cache["recipe_execution", self] = execution
        if "spin_frame" in self.fixed_inputs:
            index = ctx.cache["spin_index"]
            edges.cache["recipe_input", "spin_frame"] = request.for_step(edges, frames, index)
            ctx.cache["spin_index"] = index + 1
        return super().forward(state, edges, prefix=prefix)


class _RoutedBlock(RecipeBlock):
    def __init__(self, *args, route):
        super().__init__(*args)
        self.route = route

    def named_radial_projections(self):
        # A bank's edges are a strict subset of the global projection input.
        return ()

    def forward(self, state, ctx):
        return roles.routed(self, super().forward, state, ctx)


def _requires(blocks, spec):
    main = [b for b in blocks if b.cutoff is None]
    # Requests on a narrower graph must use its local edge ids.
    topology = tuple(dict.fromkeys(b.request for b in blocks if b.triplets))
    reverse = any("_reverse" in b.fixed_inputs for b in blocks)
    if reverse:
        topology += (ReverseEdgeRequest(),)
    if "edge_views" in spec:
        from .views import Views

        topology += (Views.from_spec(spec),)
    if "bond_graph" in spec:
        from . import bonds

        topology += (bonds.request(spec),)
    if "neighbors" in spec:
        from ..nonlocal_.neighbors import TopKRequest

        topology += (TopKRequest(spec["neighbors"]["max_neighbors"]),)
    role_fields = ()
    if "roles" in spec:
        from ...e2former.roles import BankTopology

        banks = BankTopology(
            spec["roles"]["water"], tuple(dict.fromkeys(b.route for b in blocks)),
            spec["roles"].get("source_union_ratio", 0),
        )
        topology += (banks,)
        role_fields = banks.force_input_fields
    radial = tuple("recipe_" + entry["name"] for entry in spec.get("radial_inputs", ()))
    if (spec.get("triplets", {}).get("basis", {}).get("kind") == "spherical_bessel"
            and any("angular" in b.fixed_inputs for b in blocks)):
        radial += ("triplet_rbf",)
    positions = any(b.needs_positions for b in blocks)
    frames = "local_frame" in spec
    fragments = "fragments" in spec
    neighborhood = fragments or "neighbors" in spec
    species = any(
        b.species or "_atomic_numbers" in b.fixed_inputs or "_element_groups" in b.fixed_inputs for b in blocks
    )
    mask = any(b.needs_mask for b in blocks)
    charge = any("total_charge" in b.fixed_inputs for b in blocks)
    batch = mask or neighborhood or charge or "graph_state" in spec.get("embedding_inputs", {}) or any(b.needs_batch for b in blocks)
    coordinates = "sphc" in spec and (
        spec["sphc"]["init"] == "weighted_sum" or any("sh" in b.fixed_inputs for b in blocks)
    )
    return GraphRequires(
        edge_set=spec.get("edge_set", "sr"),
        edge_convention=spec["edge_convention"],
        optional_cutoff_values=spec.get("window_input") == "cutoff_values_sr",
        fields=radial
        + role_fields
        + (("idx_i", "idx_j", "vij_lr") if "multipoles" in spec else ())
        + tuple(k for k in spec.get("embedding_inputs", {}) if k != "atom_vector_embedding")
        + (("Za",) if fragments or "element_types" in spec or species else ())
        + (("Ra", "batch_seg") if positions or frames else (("Ra",) if neighborhood else ())),
        optional_fields=(("edge_rot_mat",) if any(b.frame is not None and b.frame.frame_field for b in blocks) else ())
        + (("atom_vector_embedding",) if "atom_vector_embedding" in spec.get("embedding_inputs", {}) else ())
        + (("edge_frame_vector", "smooth_edge_length") if spec.get("sphere_backend") == "quaternion" else ())
        + (("edge_envelope_weight",) if spec.get("window_input") == "edge_envelope_weight" else ())
        + (("batch_seg",) if batch and not (positions or frames) else ())
        + (("Q",) if charge else ())
        + (("cluster_ids",) if fragments else ())
        + (("N",) if positions or mask or any(b.needs_batch for b in blocks) or (frames and spec["local_frame"]["center"] == "molecule") else ()),
        vectors=coordinates or reverse or "spin_grid" in spec
        or "bond_graph" in spec
        or "edge_views" in spec
        or any("bond_direction" in b.fixed_inputs or "bond_vector" in b.fixed_inputs for b in blocks)
        or "neighbors" in spec
        or frames
        or any(b.needs_unit or b.harmonics or b.rotation or b.triplets or b.frame is not None for b in blocks),
        unit=any(b.needs_unit for b in main),
        topology=topology,
        harmonics=tuple(
            HarmonicsRequest(degree, spec.get("harmonics_sign", 1), normalize=spec.get("normalize_harmonics", True))
            for degree in sorted({b.harmonics for b in main if b.harmonics})
        ),
        rotations=tuple(RotationRequest(degree) for degree in sorted({b.rotation for b in main if b.rotation}))
        + tuple(dict.fromkeys(b.frame for b in main if b.frame is not None)),
    )


def build_recipe(spec, *, optimize=True, fuse_edges=True, use_cartesian=False) -> ComposableCore:
    """Build an unwrapped Core. Set optimize=False for the explicit PyTorch graph.

    Disable fuse_edges to isolate spherical message fusion from earlier rewrites.
    Cartesian rotation is an independent opt-in for low degrees.
    """
    for name, flag in (("optimize", optimize), ("fuse_edges", fuse_edges), ("use_cartesian", use_cartesian)):
        if type(flag) is not bool:
            raise ValueError(f"{name} must be boolean")
    fuse_edges = optimize and fuse_edges
    state, programs = check_recipe(spec)
    if "clouds" in spec:
        from .clouds import build

        if use_cartesian:
            raise ValueError("clouds already use Cartesian moments")
        return build(spec, programs, optimize, fuse_edges)
    planned = {name: plan(program, optimize, fuse_edges=fuse_edges) for name, program in programs.items()}
    sphere = next(iter(programs.values())).sphere
    frame = rotation = None
    if any(op.kind in _FRAME_OPS for program, _ in planned.values() for op in program.ops):
        from ..equivariant.rotation import SO3RotationFused

        backend = spec.get("sphere_backend", "fused")
        if backend != "fused" and use_cartesian:
            raise ValueError("use_cartesian requires the fused sphere backend")
        if backend == "fused":
            rotation = SO3RotationFused(sphere.lmax, sphere.mmax, use_cartesian=use_cartesian)
        elif backend == "polar":
            from .polar import polar_request

            frame = polar_request(sphere)
            rotation = frame.backend
        elif backend == "quaternion":
            from .focus import quaternion_request

            frame = quaternion_request(sphere, spec["edge_convention"] == "swap",
                                       spec.get("inverse_rescale", "retained"))
            rotation = frame.backend
        else:
            from ..equivariant import WignerD

            rotation = WignerD(sphere.mmax, sphere.lmax, wigner_type=backend,
                               rotation_type=spec.get("rotation_type", "quaternion"))
        if frame is None:
            frame = RotationRequest(sphere.lmax, rotation, sphere.mmax, sphere.edge_sign, "edge_rot_mat")
    calls = Counter(spec["schedule"])
    block = _RoutedBlock if "roles" in spec else RecipeBlock
    if "spin_grid" in spec:
        block = _SpinBlock
    blocks = [
        block(program, state, spec, optimize, name if calls[name] > 1 else None, frame, fuse_edges,
              **({"route": spec["blocks"][name]["route"]} if "roles" in spec else {}))
        for name, (program, _) in planned.items()
    ]
    requires = _requires(blocks, spec)
    indices = {name: index for index, name in enumerate(programs)}
    schedule = [indices[key] for key in spec["schedule"]]
    mode = spec.get("output_mode", "feature")
    source = spec.get("output_state", "x")
    width = state["s" if "roles" in spec else source].width * (len(schedule) if mode == "concat" else 1)
    feature_irreps = f"{width}x0e"
    if state[source].irrep.startswith("irreps:"):
        from .irreps import _layout

        layout_out = _layout(state[source])
        feature_irreps = str(layout_out)
        width = layout_out.count("0e")
    vectors = spec["vectors"]
    source_key = "scalar" if source == "x" else source
    readout = spec.get("readout")
    outputs = dict(spec.get("output_features", {}))
    angular = outputs.get("atom_vector_feature")
    split_angular = angular is not None and state[angular].irrep == "polynomial:2"
    matrix_outputs = tuple(
        name for name, key in outputs.items()
        if isinstance(key, str) and state[key].irrep in ("matrix", "stf_matrix")
    )
    if "roles" in spec:
        from ...e2former.roles import RoleFeatures

        head = RoleFeatures()
    elif readout:
        from .residual import direct_readout

        head = direct_readout(readout, source_key, width, len(schedule))
    elif spec.get("isolated_references"):
        head = _ReferenceHead(source_key, outputs, matrix_outputs, split_angular)
    elif state[source].domain == "edge":
        head = _EdgeOutput(source)
    else:
        if sphere or "sphc" in spec:
            outputs["atom_sphere_feature"] = "s" if sphere else "chi"
        layout = None
        if state[source].irrep == "sphere":
            from .irreps import layout_transform, sphere_layout

            _, feature_irreps = sphere_layout("sphere_to_irreps", state[source], sphere)
            layout = layout_transform("sphere_to_irreps", feature_irreps)
        factory = partial(
            _FeatureOutputs, outputs=outputs, flat_layout=layout, matrix_outputs=matrix_outputs,
            split_angular=split_angular,
        ) if outputs else FeatureHead
        if "max_atoms" in spec.get("biknn", {}):
            factory = _PaddedSlotHead
        emit_v = vectors and "atom_vector_feature" not in outputs
        head = factory(mode, source=source_key, equi_field="atom_vector_feature" if emit_v else None)
    rotations = tuple(
        replace(r, backend=spec.get("sphere_backend", "fused")) if r is frame else r for r in requires.rotations
    )
    operations = [op for program in programs.values() for op in program.ops]
    kinds = {op.kind for op in operations}
    guards = {}
    if "irreps_batch_norm" in kinds:
        # Running statistics are mutable and cannot be captured by a functional VJP.
        guards["_native_force_training_dtypes"] = (torch.float32, torch.float64)
    if "irreps_dot" in kinds and "edge_harmonics" in spec.get("embedding_inputs", {}):
        guards.update(_calibrate_fp32_projections=True, _joint_cpu_force_inference=True,
                      _joint_cuda_force_inference=True)
    if spec.get("triplets", {}).get("basis", {}).get("kind") == "spherical_bessel":
        from ..radial_stack import path_force_options

        guards.update(path_force_options(bilinear="bilinear" in kinds))
    if "irreps_tp" in kinds:
        # The bundled force pipelines opt into the joint CUDA graph in
        # build_params. Keep uncalibrated stacks on the split path.
        guards.update(_joint_cuda_force_inference=False, _native_empty_short_range_forces=True)
        if {"irreps_fc", "irreps_harmonics"} <= kinds:
            guards["_joint_cpu_force_inference_if_fx"] = True
    if "degree_rms" in kinds:
        # The shared degree norm deliberately reduces in FP32, even in a
        # double stack. Preserve its native second derivatives in FP64.
        guards.update(_partitioned_norm_force_dtype=torch.float64, _calibrate_fp32_projections=True)
    if "roles" in spec:
        guards.update(role_widths=roles.widths(spec), lmax=sphere.lmax,
                      _joint_cpu_force_inference=True, _joint_cuda_force_inference=True)
        high, low = roles.widths(spec)
        if high != low and "bank_join" in kinds:
            guards.update(roles.bank_force_options())
    if "cartesian_contract" in kinds:
        guards["_cpu_force_training_option"] = "cpp.simdlen"
    if {"density_invariants", "sparse_cg"} & kinds:
        # Match the CPU vectorization guard on the native Cartesian density
        # derivatives in both training and retained force inference.
        guards["_cpu_force_training_option"] = "cpp.simdlen"
        guards["_cpu_force_inference_option"] = "cpp.simdlen"
    if (
        not readout
        and mode == "feature"
        and set(outputs) == {"atom_vector_feature"}
        and isinstance(outputs["atom_vector_feature"], str)
        and blocks[schedule[-1]].radial is None
    ):
        from .vector import split_terminal_vector

        terminal = planned[spec["schedule"][-1]][0]
        split = split_terminal_vector(
            terminal, tuple(state), source, outputs["atom_vector_feature"], optimize, fuse_edges
        )
        if split is not None:
            guards["_terminal_vector"] = split
    if (
        {"density_invariants", "shell_mix"} <= kinds
        or {"channel_product", "weighted_channels"} <= kinds
        or "spin_grid" in spec
        or "biknn" in spec
        or {"cross_gram", "channel_scale"} <= kinds
        or {"species_mlp", "stf_outer"} <= kinds
        or {"power_filter", "power_mix", "power_norm"} <= kinds
        or ("frame_pair" in kinds and spec.get("local_frame", {}).get("center") == "molecule")
        or (readout and readout["mode"] in ("per_block", "sum_taps") and "residual_stack" in kinds)
        or "bond_graph" in spec
        or spec.get("triplets", {}).get("basis", {}).get("kind") == "zonal"
    ):
        # Prepare discrete topology once and differentiate the continuous
        # basis and the energy together on either Inductor target.
        guards.update(_joint_cpu_force_inference=True, _joint_cuda_force_inference=True)
    if {"sparse_cg", "degree_mix", "degree_modulate"} <= kinds:
        guards["_joint_cuda_force_inference"] = True
    if spec.get("triplets", {}).get("basis", {}).get("kind") == "gaussian_cosine":
        # The line graph can require substantially more memory in a joint VJP.
        guards.setdefault("_joint_cuda_force_inference", False)
    if (
        "fragments" in spec
        or "neighbors" in spec
        or "edge_views" in spec
        or ("sphc" in spec and "head_linear" in kinds)
        or "edge_reverse" in kinds
        or "species_mlp" in kinds
        or spec.get("triplets", {}).get("kind") == "line_graph"
        or spec.get("triplets", {}).get("include_self", False)
    ):
        # Prepare memberships and diagonal receiver pairs once, outside
        # the differentiable CPU trace, including retained energy VJPs.
        guards["_joint_cpu_force_inference"] = True
    if any(op.kind == "divide" and isinstance(op.literal, dict) and op.literal.get("skip_empty")
           for op in operations):
        guards["_joint_cpu_force_inference_if_fx"] = True
    if any(op.kind == "vector_norm" and op.literal["norm_type"] == "max_min" for op in operations):
        # Tiny changes in the shared basis gradient can be amplified in
        # sparse neighborhoods near the cutoff. Require measured FP32 replay.
        guards["_calibrate_fp32_projections"] = True
        if "fragment_residual" in kinds:
            # Even with individual projections, CPU Inductor changes eight
            # bias gradients beyond tolerance in the joint FP32 force loss.
            # FP64 training and both inference dtypes can still compile.
            guards["_native_cpu_inductor_forces"] = torch.float32
    if {"mps_phase", "rotary", "complex_contract"} <= kinds:
        guards.update(_native_cpu_inductor_forces=torch.float32, _calibrate_fp32_projections=True)
    # PyTorch 2.13 CPU Inductor miscompiles the force-training graph of
    # nonlinear direct-sum attention in both precisions. Check the original
    # operations, before any optional attention reduction rewrite.
    if {"irreps_depthwise", "irreps_layer_norm", "irreps_head_mul"} <= kinds:
        guards["_native_cpu_inductor_forces"] = True
    if {"wigner_sum", "neighbor_softmax"} <= kinds:
        if neighbors.bounded(spec):
            guards.setdefault("_force_training_backends", neighbors.fragment_force_backends())
        else:
            guards["_cpu_force_training_option"] = {"pattern_matcher": False}
    diagnostics = {}
    for index, (name, (program, changes)) in enumerate(planned.items()):
        # Keep a reference to the same description on its actual owner.
        # A shape-compatible replacement can have different reductions.
        blocks[index]._recipe_program = program.describe()
        diagnostics[name] = {
            "index": index,
            "rewrites": changes,
            "order_packing_candidates": [
                op.name for op in program.ops if fuse_edges and op.kind == "so2_linear" and sphere.mmax
            ],
            "program": blocks[index]._recipe_program,
            "cache_radial": blocks[index].cache_key is not None,
            "parameters": {k.split(".op_", 1)[1]: f"blocks.{index}.{k}" for k, _ in blocks[index].named_parameters()},
        }
        if blocks[index].affine_sums:
            diagnostics[name]["affine_sums"] = blocks[index].affine_sums.copy()
        if "roles" in spec:
            diagnostics[name]["route"] = blocks[index].route
    if terminal := guards.get("_terminal_vector"):
        diagnostics[spec["schedule"][-1]]["terminal_vector"] = {
            "inputs": terminal.inputs,
            "operations": terminal.operations,
        }
    embed = _ElementEmbed if "species_mlp" in kinds else _RecipeEmbed
    if "spin_grid" in spec:
        embed = _SpinEmbed
    elif "biknn" in spec:
        embed = _BiKNNEmbed
        guards["_cuda_mix_order_reduction"] = False
    elif "fragments" in spec:
        embed = _FragmentEmbed
    elif "neighbors" in spec:
        embed = _NeighborhoodEmbed
    fixed = {k for b in blocks for k in b.fixed_inputs}
    directional_slots = "slot_harmonics" in fixed and spec.get("biknn", {}).get("edge_lmax", 0) > 0
    component_norm = any(op.kind == "norm" and op.literal == "l1" for op in operations)
    if directional_slots or component_norm:
        # Raw harmonics and component L1 norms depend on the laboratory axes.
        feature_irreps = None
    embedding = roles.BankEmbedding(spec, fixed) if "roles" in spec else embed(state, rotation, spec, fixed)
    if any(getattr(block, "nonself_rows", False) for block in blocks):
        from ..message.vector import _NonselfRows

        embedding._vjp_rows = (_NonselfRows(),)
    multipoles = getattr(getattr(embedding, "geometry", None), "multipoles", None)
    if multipoles is not None and multipoles.get("backend") != "dense":
        from ..nonlocal_.pima import _MultipoleRows

        embedding._vjp_rows = (*getattr(embedding, "_vjp_rows", ()), _MultipoleRows(multipoles["cutoff"]))
    # Older coordinate VJPs cannot capture nonzero() on the live
    # distances. Only normal blocks index the root graph. A spin cap
    # or a routed bank can change the edge order and the local row ids.
    radii = dict.fromkeys(b.cutoff for b in blocks if type(b) is RecipeBlock and b.cutoff is not None)
    if radii:
        embedding._vjp_rows = (*getattr(embedding, "_vjp_rows", ()),
                               *(EdgeSelectionRequest(r) for r in radii))
    if "species_mlp" in kinds:
        embedding.numbered_experts = any(op.kind == "species_mlp" and "atomic_numbers" in op.literal for op in operations)
    if "spin_grid" in spec:
        from .spin import request

        steps = sum("spin_frame" in blocks[index].fixed_inputs for index in schedule)
        embedding.spin = request(spec, steps)
        requires = replace(requires, topology=(*requires.topology, embedding.spin))
    if embedding.isolated_references and source == "x":
        from .isolated import isolated_nodes, isolated_shift

        shifts = [isolated_shift(programs[name], state, blocks[index].fn) for name, index in indices.items()]
        if all(shift is not None for shift in shifts):
            embedding.shared_shift = True
            guards["_joint_cpu_force_inference"] = True
            for (name, index), shift in zip(indices.items(), shifts, strict=True):
                blocks[index].isolated_shift = shift
                diagnostics[name]["isolated_shift"] = True
        elif any(p.domain == "edge" for p in state.values()):
            paths = [isolated_nodes(programs[name], state, blocks[index].fn) for name, index in indices.items()]
            if all(path is not None for path in paths):
                embedding.isolated_nodes = True
                # Trace both uses of the borrowed modules with one coordinate
                # VJP, as for shared shifts. Separate CPU inference graphs
                # can change the reference-subtracted energy and forces.
                guards["_joint_cpu_force_inference"] = True
                for (name, index), path in zip(indices.items(), paths, strict=True):
                    blocks[index].isolated_nodes = path
                    diagnostics[name]["isolated_nodes"] = True
    edge_width = spec.get("embedding_inputs", {}).get("edge_embedding")
    core = ComposableCore(
        embedding,
        blocks,
        head,
        requires,
        builder=build_stack,
        node_field="Za" if embedding.edge_only else "atom_embedding",
        schedule=schedule,
        architecture="recipe",
        _match_training_dropout=spec.get("sphere_backend") == "quaternion" or "axial_product" in kinds
        or bool(kinds & {"dropout", "graph_drop_path"})
        or bool(spec.get("biknn", {}).get("attention_dropout"))
        or bool(readout and (readout.get("dropout") or readout.get("block_keep_prob", 1) < 1))
        or any(op.kind in ("mps_phase", "gated_mlp", "residual_stack", "residual_mlp") and op.literal.get("dropout")
               for op in operations),
        **guards,
        # A scalar channel in an SO(3) program can carry a signed volume.
        is_parity=(
            spec.get("equivariance_group", "O(3)") == "O(3)"
            and sphere is None
            and "irreps_so3_harmonics" not in kinds
            and not (directional_slots or component_norm)
        ),
        dim_embedding=spec["channels"],
        **({"dim_edge": _width(edge_width, spec["channels"])} if edge_width is not None else {}),
        **({"shallow_ensemble_size": head.ensemble_size, "output_mode": "direct"} if readout else {}),
        dim_feature_out=width,
        emits_isolated_atom_feature=spec.get("isolated_references", False),
        feature_irreps=feature_irreps,
        num_output_blocks=len(schedule) if mode == "layers" or (readout and head.mode == "per_block") else 1,
        vector_feature_layout="cartesian_n3f" if vectors or split_angular else None,
        **({"tensor_feature_layout": "cartesian_n33f"} if "atom_tensor_feature" in matrix_outputs else {}),
        **({"charge_channels_dim": state[outputs["charge_channels"]].width} if "charge_channels" in outputs else {}),
        _affine_sum_paths=tuple(
            f"blocks.{index}.fn.op_{name}" for index, block in enumerate(blocks) for name in block.affine_sums
        ),
        recipe_spec=deepcopy(spec),
        recipe_plan={
            "schema": spec["schema"],
            **{
                key: deepcopy(spec[key])
                for key in (
                    "output_state",
                    "roles",
                    "bond_graph",
                    "edge_views",
                    "angle_views",
                    "torsion_views",
                    "radial_inputs",
                    "triplets",
                    "multipoles",
                    "sphc",
                    "sphere_backend",
                    "rotation_type",
                    "inverse_rescale",
                    "sphere_channels",
                    "harmonics_sign",
                    "normalize_harmonics",
                    "element_types",
                    "neighbors",
                    "biknn",
                    "fragments",
                    "window_kind",
                    "window_input",
                    "window_exponent",
                    "window_cutoff",
                    "readout",
                    "edge_set",
                    "spin_grid",
                    "embedding_inputs",
                    "add_embeddings",
                    "output_field",
                    "isolated_references",
                    "local_frame",
                    "output_features",
                )
                if key in spec
            },
            **({"readout_parameters": {k: f"head.{k}" for k, _ in head.named_parameters()}} if readout else {}),
            "optimize": optimize,
            "fuse_edges": fuse_edges,
            "use_cartesian": use_cartesian,
            "requires": asdict(replace(requires, rotations=rotations)),
            "blocks": diagnostics,
            "schedule": schedule.copy(),
        },
    )
    if "biknn" in spec:
        from ...allscaip.geometry import register_biknn

        core.cutoff_sr = spec["cutoff"]
        register_biknn(core, invariant_input="slot_invariants" in kinds)
    if "triplet_rbf" in requires.fields:
        from ..radial_stack import register_path_radial

        core.cutoff_sr = spec["cutoff"]
        register_path_radial(core, embedding.geometry.spherical, "embed.geometry.spherical")
    # A typed edge operator may run on a subset of its rows only while
    # it still has the module structure produced by its original lowering.
    from ...preset_source import record_recipe

    record_recipe(core)
    return core
