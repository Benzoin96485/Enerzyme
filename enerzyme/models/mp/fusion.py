"""Compile a built pipeline, including operations on both sides of the Core.

Plans store positions and names, never parameters, tensors or bound methods.
They can survive a state_dict reload, deepcopy or device change. At execution
the same predicates guard against remapping, instrumentation and mixed precision.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING
import math

import torch

from ..layers._base_layer import BaseFFCore
from ..layers.dispersion import GrimmeD3EnergyLayer, GrimmeD4EnergyLayer
from ..layers.dispersion.ts_qdo import TSQDODispersionEnergyLayer
from ..layers.electrostatics import AtomicCharge2DipoleLayer, ElectrostaticEnergyLayer, WeightedCoulombEnergyLayer
from ..layers.denormalize import AtomicAffineLayer
from ..layers.geometry import DistanceLayer, RangeSeparationLayer
from ..layers.drude import DrudeEnergyLayer
from ..layers.rbf import ExponentialGaussianRBFLayer
from ..layers.zbl import ZBLRepulsionEnergyLayer
from .basis.envelope import CUTOFF_REGISTER
from .block import InteractionBlock
from .dataflow import layer_flow as _layer_flow
from .fusion_cost import FusionPolicy, declined, program_signature, run_kernel
from .nn.guards import can_inline, has_forward_override
from .nn.md_kernels import allow_eager_kernels, md_edge_limit
from .nn.radial_projection import project_radial_group, projection_budget, projection_key, reciprocal_projection_bytes


if TYPE_CHECKING:
    from .recipe.receivers import ReceiverPlan
    from .recipe.execution import RecipeSearch


def _active(model, layer):
    return not (
        (layer.test_only and not model.test_mode)
        or (layer.test_exclude and model.test_mode)
        or (layer.train_only and not layer.training)
        or (layer.eval_only and layer.training)
    )


def _plain(layer, *methods):
    return can_inline(layer) and not any(k in vars(layer) for k in ("get_output", "_forward", *methods))


def _fields(layer, names):
    return tuple(layer._name_mapping[name] for name in names)


def direct_range(model, *, allow_added_self=False):
    """Recognize the input distance and strict cutoff.

    Coverage checks may ignore the extra zero-distance rows synthesized
    after masking. Rewrites requiring a one-to-one row map may not.
    """
    pre = getattr(model, "pre_sequence", ())
    if len(pre) < 2:
        return None
    return _direct_range(model, pre[0], pre[1], allow_added_self)


def coverage_range(model):
    """Find the same graph contract across independent input layers, without moving them."""
    pre = getattr(model, "pre_sequence", ())
    ranges = [m for m in pre[1:] if type(m) is RangeSeparationLayer]
    if len(ranges) != 1:
        return None
    r, = ranges
    # Do not accept a second writer to the raw or selected geometry.
    geometry = {"Ra", "idx_i", "idx_j", "offsets", "Dij_lr", "vij_lr",
                "idx_i_sr", "idx_j_sr", "Dij_sr", "vij_sr"}
    if any(not hasattr(m, "_output_fields") or not _plain(m)
           or geometry.intersection(_fields(m, m._output_fields)) for m in pre[1:] if m is not r):
        return None
    return _direct_range(model, pre[0], r, True)


def _direct_range(model, d, r, allow_added_self):
    if (type(d) is DistanceLayer and type(r) is RangeSeparationLayer
            and _plain(d) and _plain(r, "_edge_indices", "_select_edges")
            and _active(model, d) and _active(model, r) and (allow_added_self or not r.include_self)
            and d._name_mapping["Dij"] == r._name_mapping["Dij_lr"]
            and _fields(r, ("idx_i_lr", "idx_j_lr")) == ("idx_i", "idx_j")
            and not any(k != v for k, v in r._name_mapping.items() if k not in ("idx_i_lr", "idx_j_lr"))
            and (not d._with_vector or d._name_mapping["vij"] == r._name_mapping["vij_lr"])
            and _fields(d, ("Ra", "idx_i", "idx_j", "offsets")) == ("Ra", "idx_i", "idx_j", "offsets")):
        return d, r
    return None


def _window_source(model):
    """Track the last definitions of both distance and window at the Core."""
    if not getattr(getattr(model, "requires", None), "distances", False):
        return None
    if model.requires.edge_set != "sr":
        return None
    distance = model._name_mapping["Dij_sr"]
    flow = _layer_flow(model.pre_sequence)
    index = flow.last.get(distance)
    if index is None:
        return None
    layer = model.pre_sequence[index]
    if type(layer) is not RangeSeparationLayer or layer._name_mapping["Dij_sr"] != distance:
        return None
    window = layer._name_mapping["cutoff_values_sr"]
    if window != distance and flow.last.get(window) == index:
        return index
    return None


def _windows(model):
    """Consumers declare the exact transition, radius and lower endpoint."""
    for name, module in [
        ("embed", model.embed),
        *((f"blocks.{i}", model.blocks[i]) for i in dict.fromkeys(model.schedule)),
    ]:
        if hasattr(module, "radial_window"):
            key = module.radial_window()
            if key is not None:
                yield name, key


def _radial_reads(owner):
    if type(owner) is InteractionBlock and can_inline(owner):
        owner = owner.message
    if hasattr(owner, "named_radial_projections"):
        yield from owner.named_radial_projections()
    elif hasattr(owner, "radial_projections"):
        for layer in owner.radial_projections():
            yield "rbf", layer
    elif hasattr(owner, "radial_projection"):
        layer = owner.radial_projection()
        if layer is not None:
            yield "rbf", layer


def _radial_groups(model):
    groups = defaultdict(list)
    blocks = (model.blocks[i] for i in dict.fromkeys(model.schedule))
    for owner in (model.embed, *blocks, model.head):
        for source, layer in _radial_reads(owner):
            group = groups[source, layer.bias is not None]
            if layer not in group:
                group.append(layer)
    return [(source, layers) for (source, _), layers in groups.items() if len(layers) > 1]


def _basis_input(ctx, source):
    return ctx.rbf if source == "rbf" else ctx.inputs.get(source)


def projection_probe(ctx, fields, budget, probes):
    """Record the CPU range of each packed basis once per selection."""
    from .recipe.basis_linear import basis_probe

    classes = {}
    scratch = 0
    for source in fields:
        if source not in probes:
            x = _basis_input(ctx, source)
            probes[source] = basis_probe(x, budget) if x is not None else None
        if probes[source] is None:
            return None
        classes[source], size = probes[source]
        # The scan releases its scratch before the next field or contraction.
        scratch = max(scratch, size)
    if not classes:
        return None
    return (classes["rbf"] if classes.keys() == {"rbf"} else classes), scratch


def _projection_barrier(*roots):
    """A callback before a later affine read can change its live parameters."""
    # can_inline(model) already checked global hooks. Walk the live children
    # without constructing qualified names or retaining modules in the plan.
    pending = list(roots)
    while pending:
        module = pending.pop()
        if module is None:
            continue
        if module._forward_pre_hooks or module._forward_hooks or has_forward_override(module):
            return True
        pending.extend(module._modules.values())
    return False


def _boundary_group(model):
    """Only move a read across the last pre-Core layer on the identical input."""
    if not len(model.pre_sequence) or not can_inline(model):
        return None
    layer = model.pre_sequence[-1]
    # Both endpoints must opt into the private prefix arguments. Ordinary
    # radial_projection() readers only understand graph-local cache entries.
    if (not hasattr(layer, "boundary_radial_projection") or not hasattr(model.embed, "boundary_radial_projection")
            or not _active(model, layer) or not _plain(layer)
            or not can_inline(model.embed) or "rbf" not in layer._input_fields
            or layer._name_mapping["rbf"] != model._name_mapping.get("rbf")
            or layer._name_mapping["rbf"] in _fields(layer, layer._output_fields)):
        return None
    left, right = layer.boundary_radial_projection(), model.embed.boundary_radial_projection()
    if (left is not None and right is not None and left is not right
            and (left.bias is None) == (right.bias is None) and left.in_features == right.in_features):
        return left, right


def _pair_order(left, right):
    """Match a directed pair domain by field identity, independently of model name."""
    order = (type(left), type(right))
    expected = (ElectrostaticEnergyLayer, TSQDODispersionEnergyLayer)
    if order != expected and order != expected[::-1]:
        return None
    electro, disp = (left, right) if order == expected else (right, left)
    axes = ("idx_i", "idx_j", "Dij_lr")
    if electro.flavor != "SO3LR" or _fields(electro, axes) != _fields(disp, axes):
        return None
    # Neither stage may overwrite a value consumed or produced by the other.
    for a, b in ((left, right), (right, left)):
        if set(_fields(a, a._output_fields)).intersection(_fields(b, b._relevant_fields)):
            return None
    return electro, disp


# Only move the second evaluation across stages known to use declared
# fields without mutating inputs. Dynamic collectors and unknown layers
# remain barriers even when their current field names look independent.
_INDEPENDENT_STAGES = {
    AtomicAffineLayer: (),
    AtomicCharge2DipoleLayer: ("get_M2",),
    ZBLRepulsionEnergyLayer: ("get_E_zbl_a",),
}


def _span_barrier(layers, start, end):
    if end == start + 1:
        return None
    for i in range(start + 1, end):
        stage = layers[i]
        methods = _INDEPENDENT_STAGES.get(type(stage))
        if methods is None or not _plain(stage, "get_relevant_input_fields", *methods):
            return f"post_sequence.{i} has untracked effects"
    flow = _layer_flow(layers[i] for i in range(start, end + 1))
    field = flow.conflict(1, end - start)
    if field is not None:
        return f"dependency on {field}"
    return None


def _joint_pairs(model, position, end, state, policy=None):
    if policy is not None and not policy.considering("pair_energies"):
        return None
    if type(state) is not dict or end >= len(model.post_sequence):
        return None
    match = _pair_order(model.post_sequence[position], model.post_sequence[end])
    if match is None or _span_barrier(model.post_sequence, position, end):
        return None
    electro, disp = match
    if (
        not all(_active(model, m) for m in match)
        or not _plain(electro, "get_E_ele_a", "_get_E_ele_a_so3lr", "_erf_shifts", "_erf_potential")
        or not _plain(disp, "get_E_disp_a", "_atomic_parameters", "_mixing", "_pair_energy", "_gamma_from_root")
        or state.get(electro._name_mapping["_md_dense_coulomb"]) is not None
        or electro._switch is not CUTOFF_REGISTER["smooth"]
        or disp._switch is not CUTOFF_REGISTER["smooth"]
    ):
        return None
    i, j, r, q = (state.get(k) for k in _fields(electro, ("idx_i", "idx_j", "Dij_lr", "Qa")))
    z, h = (state.get(k) for k in _fields(disp, ("Za", "ha")))
    if not all(torch.is_tensor(t) for t in (i, j, r, q, z, h)):
        return None
    if (
        (r.numel() < 4096 if policy is None else r.numel() == 0)
        or md_edge_limit(i.numel())
        or i.ndim != 1
        or i.shape != j.shape
        or r.numel() != i.numel()
        or i.dtype != torch.long
        or j.dtype != torch.long
        or z.dtype != torch.long
        or z.ndim != 1
        or not z.numel()
        or any(x.shape not in (z.shape, (*z.shape, 1)) for x in (q, h))
        or r.dtype not in (torch.float32, torch.float64)
        or q.dtype != r.dtype
        or h.dtype != r.dtype
        or any(t.device != r.device for t in (i, j, q, z, h))
        or torch.is_autocast_enabled(r.device.type)
        or torch._C._are_functorch_transforms_active()
        or getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0
        or torch.jit.is_tracing()
    ):
        return None

    def profitable(remaining=None):
        if policy is None:
            return True
        workspace = 0 if remaining is None else remaining * (i.element_size() * 3 + r.element_size()) + r.numel()
        return policy.choose(
            model,
            "pair_energies",
            r,
            position=position,
            nodes=len(z),
            retained=remaining,
            cutoffs=[electro.cutoff_lr, disp.cutoff_lr, disp.cutoff_lr_damping],
            parameters=[
                electro.sigma,
                electro.dielectric_constant,
                electro.pair_kehalf,
                disp.pair_factor,
                disp.gamma_scale,
                disp.Hartree_in_E,
                disp.Bohr_in_R,
            ],
            trainable=[q.requires_grad, h.requires_grad],
            workspace=workspace,
            traffic=r.numel() * (r.element_size() + 2 * i.element_size()),
        )

    if r.is_cuda:
        if (
            not allow_eager_kernels()
            or torch.version.cuda is None
            or torch.cuda.is_current_stream_capturing()
            or torch.are_deterministic_algorithms_enabled()
            or torch.is_inference_mode_enabled()
            or not profitable()
        ):
            return None
        from .pair_program import pair_energies

        a, b = pair_energies(electro, disp, i, j, r, q, z, h)
    elif r.device.type == "cpu":
        # Only the intersection of the two zero tails can be deleted. Keep
        # both switches, their individual endpoint laws and image counting.
        cutoffs = (electro.cutoff_lr, disp.cutoff_lr)
        if not all(c and 0 < c < math.inf for c in cutoffs) or not disp.cutoff_lr_damping > 0:
            return None
        keep = (r.reshape(-1) < max(cutoffs)).nonzero(as_tuple=True)[0]
        if not 0 < keep.numel() < i.numel() * (0.75 if policy is None else 1.0) or not profitable(keep.numel()):
            return None
        i, j, r = (t.reshape(-1).index_select(0, keep) for t in (i, j, r))
        a = electro.get_E_ele_a(r, q, i, j)
        b = disp.get_E_disp_a(z, h, r, i, j)
    else:
        return None
    terms = ((electro._name_mapping["E_ele_a"], a), (disp._name_mapping["E_disp_a"], b))
    # Publish at the original positions, including the insertion order of
    # energy fields consumed by downstream collectors.
    first, last = terms if model.post_sequence[position] is electro else reversed(terms)
    result = state.copy()
    result[first[0]] = first[1]
    for index in range(position + 1, end):
        stage = model.post_sequence[index]
        if _active(model, stage):
            result = stage(result)
    result[last[0]] = last[1]
    return result


def _periodic_drude(model, layer, state, policy, pos, sites, cell):
    """Delay the cost lookup until the real-space and mesh sizes are known.

    Use the layer's existing handling of PBC flags, image selection and grid
    rounding. Reading the flags or lengths here would synchronize CUDA again.
    A cell with PBC disabled never reaches the callback.
    """
    rule = "drude_mesh_field"
    if (
        not torch.is_tensor(pos)
        or not policy.considering(rule, exact_input=pos)
        or not layer.polarization
        or getattr(layer, "analytic_mesh_field", False)
        or not torch.is_tensor(cell)
        or cell.shape not in ((3, 3), (1, 3, 3))
        or not pos.numel()
        or pos.device.type not in ("cpu", "cuda")
        or pos.dtype not in (torch.float32, torch.float64)
        or torch.is_autocast_enabled(pos.device.type)
        or torch.is_inference_mode_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or (pos.is_cuda and torch.cuda.is_current_stream_capturing())
        or torch.jit.is_tracing()
        or torch._C._are_functorch_transforms_active()
        or getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0
    ):
        return layer(state)
    fields = _fields(layer, ("core_charge", "site_charge", "site_width", "atomic_alpha", "vij_lr"))
    inputs = [sites, cell, *(state.get(k) for k in fields)]
    if not all(torch.is_tensor(x) and x.dtype == pos.dtype and x.device == pos.device for x in inputs):
        return layer(state)
    offsets = state.get("offsets")

    def choose(mesh, real_pairs):
        # Additional fixed charge grid plus two 6^3 stencil products, 6^2
        # partial contractions and one-axis spline derivatives per receiver.
        # Force training also differentiates the full relaxed-site stencil.
        receivers = len(pos) * (sites.shape[1] + int(layer.training and torch.is_grad_enabled()))
        workspace = math.prod(mesh.shape) + receivers * (2 * 6**3 + 4 * 6**2 + 4 * 6)
        return policy.choose(
            model,
            rule,
            pos,
            mesh=list(mesh.shape),
            series_terms=mesh.terms,
            cell_grad=cell.requires_grad,
            offsets_grad=torch.is_tensor(offsets) and offsets.requires_grad,
            trainable=[x.requires_grad for x in inputs],
            sites=sites.shape[1],
            edges=len(inputs[-1]),
            real_pairs=real_pairs,
            split=layer.split,
            spacing=layer.mesh_spacing,
            scf=[layer.scf_depth, layer.scf_tol, layer.scf_steps],
            tile=layer.pair_chunk,
            ke=layer.ke,
            layer_training=layer.training,
            workspace=workspace * pos.element_size(),
        )

    return run_kernel(rule, layer, state, choose=choose)


_SCORE_LAYERS = {
    GrimmeD3EnergyLayer: ("get_E_disp_a",),
    GrimmeD4EnergyLayer: ("get_E_disp_a", "_charge_weights", "_coordination_weights"),
    WeightedCoulombEnergyLayer: ("get_E_coul_a",),
}


def _pair_scores(model, layer, state, policy):
    """Measure the real banks after species projection and pair filtering."""
    rule = "dense_pair_scores"
    if not policy.algebra or not policy.considering(rule) or not _plain(layer, *_SCORE_LAYERS[type(layer)]):
        return layer(state)

    def choose(query, key, receiver, sender, workspace):
        # Bind even repeated layers separately. A measurement includes
        # all outputs and the pullback through this specific occurrence.
        path = next(name for name, m in model.named_modules() if m is layer)
        return policy.choose(
            model, rule, query, position=path, operation=type(layer).__name__,
            key_shape=list(key.shape), key_stride=list(key.stride()), key_grad=key.requires_grad,
            edges=receiver.numel(), indices=[[str(i.dtype), i.stride(0)] for i in (receiver, sender)],
            layer_training=layer.training, pairs=getattr(layer, "pairs", "directed"),
            cutoff=getattr(layer, "cutoff", getattr(layer, "cutoff_lr", None)),
            workspace=workspace, flops=2 * len(query) * len(key) * key.shape[1],
        )

    return run_kernel(rule, layer, state, choose=choose)


@dataclass(frozen=True)
class LayerPlan:
    window_source: int | None
    window_consumers: tuple[str, ...]
    projections: tuple[tuple[str, ...], ...]
    pairs: tuple[int, ...]
    skipped: tuple[str, ...]
    policy: FusionPolicy | None = field(default=None, repr=False)
    signature: str | None = field(default=None, repr=False)
    pair_spans: tuple[tuple[int, int], ...] = ()
    recipe_search: "RecipeSearch | None" = field(default=None, repr=False, compare=False)
    projection_fields: tuple[str, ...] = ()
    boundary_projection: bool = False
    receiver_plan: "ReceiverPlan | None" = field(default=None, repr=False, compare=False)

    def describe(self):
        result = {k: v for k, v in vars(self).items() if k not in ("policy", "signature", "recipe_search", "receiver_plan")}
        if self.receiver_plan is not None:
            result["receiver_plan"] = self.receiver_plan.describe()
        if self.recipe_search is not None:
            result["recipe_search"] = self.recipe_search.describe()
        return result

    def core_inputs(self, model, state):
        if self.window_source is None or type(state) is not dict or _window_source(model) != self.window_source:
            return None
        source = model.pre_sequence[self.window_source]
        if (
            not _active(model, source)
            or not _plain(source, "_select_edges")
            or source.cutoff_fn is None
            or not all(can_inline(model.get_submodule(name)) for name in self.window_consumers)
            or not can_inline(model)
            or any(not can_inline(layer) for layer in model.pre_sequence)
        ):
            return None
        dist, values = (state.get(k) for k in _fields(source, ("Dij_sr", "cutoff_values_sr")))
        if not torch.is_tensor(dist) or not torch.is_tensor(values) or dist.shape != values.shape:
            return None
        return {"_shared_window": ((source.cutoff_fn, source.cutoff_sr, source.cuton), dist, values)}

    def project_boundary(self, model, layer, state):
        """Run a shared prefix once, keeping its second result local to this call."""
        modules = _boundary_group(model)
        if modules is not None and type(state) is dict:
            x = state.get(layer._name_mapping["rbf"])
            atoms = state.get(model._name_mapping[model.node_field])
            if (torch.is_tensor(x) and x.ndim == 2 and torch.is_tensor(atoms)
                    and x.dtype == atoms.dtype and not md_edge_limit(len(x))):
                values = self._project(model, "rbf", x, len(atoms), modules)
                if values is not None:
                    return layer._forward(state, extra_inputs={"_projected": values[0]}), values[1]
        return layer(state), None

    def prepare(self, model, ctx, *, reference=False):
        if self.receiver_plan is not None:
            self.receiver_plan.prepare(model, ctx)
            return
        # Respect the MD edge budget before materializing full-graph projections,
        # including projections selected by a measured recipe plan.
        if self.projections and md_edge_limit(ctx.num_edges):
            return
        if self.recipe_search is not None:
            search = self.recipe_search
            execution = search.reference if reference else search.choose(model, ctx, self.policy)
            if execution.grouped and not self._project_recipe(model, ctx, reciprocal=execution.reciprocal):
                declined("recipe_contractions")
                execution = self.recipe_search.reference
            # On a miss leave the original block callable in place. This
            # includes static rewrites performed at model construction.
            if execution is search.reference and self.policy.keep_recipe:
                if self.policy.keep_projections:
                    self._prepare_projections(model, ctx, static_budget=self.policy.workspace_bytes)
                return
            if execution.atomic_products:
                ctx.cache["_atomic_products"] = True
                if "receiver_moments_bmm" in execution.key["operations"]:
                    ctx.cache["_moment_tables"] = True
            binding = getattr(model, "block_recipe", {})
            if "stages" in binding:
                from .recipe.bind import execution_key

                for stage, code in zip(binding["stages"].values(), execution.blocks, strict=True):
                    owner, attr = model.get_submodule(stage["owner"]), stage["attr"]
                    if can_inline(getattr(owner, attr)):
                        ctx.cache[execution_key(owner, attr)] = code
                return
            owners = model.blocks
            if "embedding_program" in binding:
                owners = (*owners, model.embed)
            for block, code in zip(owners, execution.blocks, strict=True):
                # Preserve hooks on the FX containers themselves.
                radial = getattr(block, "radial", None)
                if can_inline(block.fn) and (radial is None or can_inline(radial)):
                    ctx.cache[("recipe_execution", block)] = code
            return
        elif self.policy is not None and not self.policy.considering("radial_projection"):
            return
        self._prepare_projections(model, ctx)

    def _prepare_projections(self, model, ctx, *, static_budget=None):
        if self.boundary_projection or not self.projections or not can_inline(model) or not can_inline(model.embed):
            return
        for source, modules in _radial_groups(model):
            x = _basis_input(ctx, source)
            if x is None:
                continue
            outputs = self._project(model, source, x, ctx.num_nodes, modules, ctx=ctx, static_budget=static_budget)
            if outputs is not None:
                if static_budget is not None:
                    # Earlier outputs stay live in the cache. The temporary
                    # packed parameter matrix can be reused for the next group.
                    static_budget -= sum(o.numel() * o.element_size() for o in outputs)
                ctx.cache["_projection_group"] = True
                for m, output in zip(modules, outputs):
                    ctx.cache[projection_key(m, source)] = output

    def run_products(self, model, inputs, ctx):
        """Only return the measured product plan or the complete reference graph."""
        from .equivariant.product_sum import RetryProducts

        # Identical graph sizes can require different receiver padding.
        # A late refusal must also discard successful earlier rewrites.
        rng = torch.get_rng_state()
        device = ctx.receiver.device
        cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        try:
            # A joined precision span consumes its private FP64 geometry.
            # Preserve the original arguments for a possible full retry.
            if "_reserved_workspace" in ctx.cache:
                from .fusion_cost import reserve_workspace

                with reserve_workspace(ctx.cache["_reserved_workspace"]):
                    return model._run_core(inputs.copy(), ctx)
            if "_moment_tables" in ctx.cache:
                from .recipe.moment_bmm import moment_tables

                with moment_tables():
                    return model._run_core(inputs.copy(), ctx)
            return model._run_core(inputs.copy(), ctx)
        except RetryProducts:
            torch.set_rng_state(rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, device)
        # Drop failed activations after leaving the exception handler.
        # A configured fallback can construct its own full projection.
        ctx.cache.clear()
        fresh = model.context(inputs)
        self.prepare(model, fresh, reference=True)
        return model._run_core(inputs, fresh)

    def _project(self, model, source, x, nodes, modules, *, ctx=None, static_budget=None):
        # On a recipe miss apply the same hooks, FP32 sensitivity rules
        # and output cap as the statically configured model.
        policy = None if static_budget is not None else self.policy
        if policy is not None and not policy.considering("radial_projection", exact_input=x):
            return None
        # In sensitive stacks a different GEMM shape can perturb forces
        # even with deterministic reductions. Keep the measured policy
        # path available on every device, including during calibration.
        if policy is None and x.dtype == torch.float32 and getattr(model, "_calibrate_fp32_projections", False):
            return None
        biases = tuple(m.bias for m in modules) if modules[0].bias is not None else None
        weights = tuple(m.weight for m in modules)
        reciprocal = None
        if policy is not None:
            widths = [len(w) for w in weights]
            packed = sum(w.numel() for w in (*weights, *(biases or ())))
            workspace = (len(x) * sum(widths) + packed) * x.element_size()
            variants = [("full", {}, workspace)]
            if (
                policy.algebra and ctx is not None and x.device.type == "cpu"
                and x.ndim == 2 and x.dtype in (torch.float32, torch.float64)
                and 0 < len(x) == ctx.num_edges and len(x) % 2 == 0 and ctx.sender is not None
            ):
                # Pair construction and validation belong to the measured path.
                size = reciprocal_projection_bytes(x, sum(widths), bias=biases is not None)
                variants.append(("reciprocal", {"reciprocal": True}, size))
            features = {"basis": source} if source != "rbf" else {}
            if x.device.type == "cpu":
                from .recipe.basis_linear import basis_probe

                probe = basis_probe(x, policy.workspace_bytes)
                if probe is None:
                    return None
                subnormal, scratch = probe
                features["basis_subnormal"] = subnormal
                variants = [(name, fields, max(size, scratch)) for name, fields, size in variants]
            choice = policy.select(
                model,
                "radial_projection",
                x,
                variants,
                widths=widths,
                bias=biases is not None,
                nodes=nodes,
                trainable=[w.requires_grad for w in (*weights, *(biases or ()))],
                traffic=(x.numel() * (len(weights) - 1)) * x.element_size(),
                flops=2 * x.numel() * sum(widths),
                **features,
            )
            if choice is None:
                return None
            if choice == "reciprocal":
                reciprocal = ctx.receiver, ctx.sender, nodes
        elif x.ndim == 2:
            # Avoid walking every module for a group that cannot fit. Explicit
            # policies have their own workspace and must still report refusals.
            width = sum(w.shape[0] for w in weights if w.ndim == 2)
            elements = x.shape[0] * width
            if elements * x.element_size() > projection_budget(x):
                return None
            if static_budget is not None:
                packed = sum(w.numel() for w in (*weights, *(biases or ())))
                if (elements + packed) * x.element_size() > static_budget:
                    return None
        # Recheck only on the selected path, including hooks added after planning.
        roots = (model.pre_sequence[-1], model.embed) if self.boundary_projection else (
            model.embed, model.blocks, model.head
        )
        if _projection_barrier(*roots):
            if policy is not None:
                declined("radial_projection")
            return None
        outputs = project_radial_group(
            x,
            weights,
            biases=biases,
            max_output_bytes=policy.workspace_bytes if policy else None,
            **({"reciprocal": reciprocal} if reciprocal is not None else {}),
        )
        if outputs is None and policy is not None:
            declined("radial_projection")
        return outputs

    def _project_recipe(self, model, ctx, *, reciprocal=False):
        """Publish grouped projections only if the entire measured graph can run."""
        cache = {}
        groups = _radial_groups(model)
        if len(groups) != len(self.projections):
            return False
        for paths, source, (current, modules) in zip(self.projections, self.projection_fields, groups, strict=True):
            if current != source or tuple(model.get_submodule(path) for path in paths) != tuple(modules):
                return False
            outputs = project_radial_group(
                _basis_input(ctx, source),
                tuple(m.weight for m in modules),
                biases=tuple(m.bias for m in modules) if modules[0].bias is not None else None,
                max_output_bytes=self.policy.workspace_bytes,
                reciprocal=(ctx.receiver, ctx.sender, ctx.num_nodes) if reciprocal else None,
            )
            if outputs is None:
                return False
            cache.update({projection_key(m, source): output for m, output in zip(modules, outputs)})
        ctx.cache.update(cache)
        ctx.cache["_projection_group"] = True
        return True

    def pair_end(self, position):
        return next((end for start, end in self.pair_spans if start == position), position + 1)

    def pairs_at(self, model, position, state):
        if position in self.pairs:
            return _joint_pairs(model, position, self.pair_end(position), state, self.policy)
        return None

    def invoke(self, model, layer, state):
        """Offer optional physical kernels to the same policy as graph rewrites."""
        if (
            type(layer) not in (ExponentialGaussianRBFLayer, DrudeEnergyLayer, *_SCORE_LAYERS)
            or self.policy is None
            or type(state) is not dict
            or not _active(model, layer)
            or not allow_eager_kernels()
            or not _plain(layer)
        ):
            return layer(state)
        if type(layer) in _SCORE_LAYERS:
            return _pair_scores(model, layer, state, self.policy)
        if type(layer) is ExponentialGaussianRBFLayer:
            rule = "exponential_gaussian"
            x = state.get(layer._name_mapping["Dij_sr"])
            if (
                getattr(layer, "use_fused_rbf", False)
                or not layer.apply_cutoff_fn
                or not _plain(layer, "get_rbf", "inner_fn", "_get_rbf")
            ):
                return layer(state)
            options = dict(
                width=layer.num_rbf,
                weighting=layer.exp_weighting,
                cutoff=layer.cutoff_sr,
                trainable=[p.requires_grad for p in layer.parameters()],
            )
        else:
            pos, offsets, counts, cell, pbc = (
                state.get(k) for k in _fields(layer, ("Ra", "site_offset", "N", "cell", "pbc"))
            )
            if (
                getattr(layer, "replay_converged", None) is not None
                or not torch.is_tensor(offsets)
                or offsets.ndim != 3
                or offsets.shape[1] not in (2, 4)
                or not _plain(layer, "_pairs", "_field", "_system", "_pair_energy")
            ):
                return layer(state)
            if cell is not None:
                return _periodic_drude(model, layer, state, self.policy, pos, offsets, cell)
            rule = "drude_pairs"
            if (
                getattr(layer, "fused_pairs", False)
                or pbc is not None
                or not isinstance(counts, (list, tuple))
                or len(counts) != 1
            ):
                return layer(state)
            x = pos
            options = dict(
                sites=offsets.shape[1],
                polarized=layer.polarization,
                trainable=offsets.requires_grad,
                split=layer.split,
                scf=[layer.scf_depth, layer.scf_tol, layer.scf_steps],
                tile=layer.pair_chunk,
            )
        if (
            torch.is_tensor(x)
            and self.policy.considering(rule, exact_input=x)
            and x.is_cuda
            and torch.version.cuda is not None
            and x.numel()
            and x.dtype in (torch.float32, torch.float64)
            and not torch.cuda.is_current_stream_capturing()
            and not torch.are_deterministic_algorithms_enabled()
            and not torch.is_autocast_enabled()
            and not torch.jit.is_tracing()
            and not torch._C._are_functorch_transforms_active()
            and self.policy.choose(model, rule, x, **options)
        ):
            return run_kernel(rule, layer, state)
        return layer(state)


def supports_recipe_search(model, *, algebra):
    """Determine eligibility from the model, even before installing a policy."""
    binding = getattr(model, "block_recipe", {})
    return (
        bool(getattr(model, "recipe_plan", {}).get("optimize"))
        or "stages" in binding
        or "interaction_ports" in binding
        or (algebra and "irreps_ports" in binding)
    )


def plan_layers(model, *, policy=None):
    """Analyze the actual resolved stack, including field aliases and block schedule."""
    if not isinstance(model, BaseFFCore):
        raise TypeError("A built Enerzyme Core is required")
    if getattr(policy, "receiver_tile_edges", None) is not None:
        from .recipe.receivers import ReceiverPlan

        plan = ReceiverPlan(model, policy.receiver_tile_edges, policy.retain_regions)
        return replace(plan_layers(model), projections=(), projection_fields=(),
                       boundary_projection=False, receiver_plan=plan)
    source = None
    consumers = []
    groups = []
    projection_fields = []
    boundary_projection = False
    spans = []
    skipped = []
    from .core import ComposableCore

    if getattr(model, "_precision_steps", None) is not None or getattr(model, "_precision_radial", False):
        # A projection or a window evaluated before a dtype boundary has
        # already rounded. Never lend it to an FP64 consumer.
        skipped.append("cross-layer projections and windows cross a precision span")
    elif isinstance(model, ComposableCore):
        window = _window_source(model)
        for path, key in _windows(model):
            if window is not None:
                layer = model.pre_sequence[window]
                if key == (layer.cutoff_fn, layer.cutoff_sr, layer.cuton):
                    source = window
                    consumers.append(path)
                    continue
            skipped.append(f"{path} has no matching short-range window")
        grouped = _radial_groups(model)
        if not grouped and (boundary := _boundary_group(model)) is not None:
            grouped = [("rbf", boundary)]
            boundary_projection = True
        if grouped:
            paths = {m: k for k, m in model.named_modules()}
            for basis, group in grouped:
                projection_fields.append(basis)
                groups.append(tuple(paths[m] for m in group))
    layers = model.post_sequence
    laws = {ElectrostaticEnergyLayer, TSQDODispersionEnergyLayer}
    for position, a in enumerate(layers):
        if type(a) not in laws or (spans and spans[-1][1] >= position):
            continue
        end = next((i for i in range(position + 1, len(layers)) if type(layers[i]) in laws), None)
        if end is None or type(a) is type(layers[end]):
            continue
        if not _pair_order(a, layers[end]):
            skipped.append(f"post_sequence.{position} has incompatible pair fields, law or dependencies")
        elif reason := _span_barrier(layers, position, end):
            skipped.append(f"post_sequence.{position} to {end} blocked by {reason}")
        else:
            spans.append((position, end))
    search = None
    signature = program_signature(model) if policy is not None else None
    if policy is not None and supports_recipe_search(model, algebra=policy.algebra):
        from .recipe.execution import compile_search

        # A projection shared with the embedding runs before the first
        # interaction. It is calibrated independently by project_boundary.
        interaction_groups = () if boundary_projection else groups
        search = compile_search(
            model, interaction_groups, policy.max_variants, algebra=policy.algebra,
            fields=projection_fields, recorded_recipes=policy.recorded_recipes(signature),
            indexed_padding=policy.indexed_padding,
            workspace_bytes=policy.workspace_bytes,
            search_strategy=getattr(policy, "search_strategy", "breadth_first"),
        )
    return LayerPlan(
        source,
        tuple(consumers),
        tuple(groups),
        tuple(start for start, _ in spans),
        tuple(skipped),
        policy,
        signature,
        tuple(spans),
        search,
        tuple(projection_fields),
        boundary_projection,
    )


def explain_layers(model):
    """Show matched modules and their resolved stack fields without running a batch."""
    plan = plan_layers(model)
    report = plan.describe()
    if plan.projections and getattr(model, "_calibrate_fp32_projections", False):
        report["projection_requires_calibration"] = ("float32",)
    layers = {}
    if plan.window_source is not None:
        source = model.pre_sequence[plan.window_source]
        layers[f"pre_sequence.{plan.window_source}"] = {
            "layer": type(source).__name__,
            "distance": source._name_mapping["Dij_sr"],
            "window": source._name_mapping["cutoff_values_sr"],
            "cutoff": source.cutoff_sr,
            "cuton": source.cuton,
        }
    for source, group in zip(plan.projection_fields, plan.projections, strict=True):
        for name in group:
            layer = model.get_submodule(name)
            layers[name] = {
                "layer": type(layer).__name__,
                "basis": model._name_mapping[source],
                "weight_shape": tuple(layer.weight.shape),
                "bias": layer.bias is not None,
            }
    for start, end in plan.pair_spans:
        for i in (start, end):
            layer = model.post_sequence[i]
            layers[f"post_sequence.{i}"] = {
                "layer": type(layer).__name__,
                "inputs": {k: layer._name_mapping[k] for k in sorted(layer._input_fields)},
                "outputs": {k: layer._name_mapping[k] for k in sorted(layer._output_fields)},
                "cutoff": layer.cutoff_lr,
            }
    report["layers"] = layers
    candidates = {}
    if hasattr(model, "recipe_plan"):
        for block in model.recipe_plan["blocks"].values():
            i = block["index"]
            if block["rewrites"]:
                candidates[f"blocks.{i}"] = "recipe_contractions"
                layers[f"blocks.{i}"] = {"layer": type(model.blocks[i]).__name__, "operations": block["rewrites"]}
    for sequence in ("pre_sequence", "post_sequence"):
        for i, layer in enumerate(getattr(model, sequence)):
            if (
                type(layer) is ExponentialGaussianRBFLayer
                and layer.apply_cutoff_fn
                and not getattr(layer, "use_fused_rbf", False)
            ):
                candidates[f"{sequence}.{i}"] = "exponential_gaussian"
            elif type(layer) in _SCORE_LAYERS:
                candidates[f"{sequence}.{i}"] = "dense_pair_scores"
            elif type(layer) is DrudeEnergyLayer and getattr(layer, "replay_converged", None) is None:
                if not getattr(layer, "fused_pairs", False):
                    candidates[f"{sequence}.{i}"] = "drude_pairs"
                if layer.polarization and not getattr(layer, "analytic_mesh_field", False):
                    candidates[f"{sequence}.{i}.periodic"] = "drude_mesh_field"
    from .precision import precision_regions
    from .precision_core import core_regions

    report["calibration_candidates"] = candidates
    report["precision_regions"] = precision_regions(model)
    report["core_precision_regions"] = [r.describe(model) for r in core_regions(model)]
    return report


def compile_layers(model, *, enabled=True, policy=None):
    """Install an opt-in plan in place. No parameters or buffers are replaced."""
    if type(enabled) is not bool:
        raise ValueError("fuse_layers must be boolean")
    if policy is not None and not isinstance(policy, FusionPolicy):
        raise TypeError("policy must be a FusionPolicy")
    model.layer_plan = plan_layers(model, policy=policy) if enabled else None
    return model
