"""CUDA Graph execution for moving atoms and fixed-composition force training."""

from typing import Callable, Mapping, Optional

import torch
from torch import Tensor

from .backend_precision import cudnn_precision, matmul_precision
from .nn.md_kernels import md_kernel_settings, stage_md_tables


class EnergyForceReplay:
    """Capture one energy/force step and replay it at new positions.

    Subclasses prepare and retain all static tensors (including model weights)
    for the graph lifetime, then call ``_record`` with a step reading
    ``self.positions``. Override ``_evaluate`` for model-specific validity
    checks and eager retries. Calls on the same graph must be serialized.
    Capture a new graph after changing deterministic or MD kernel settings.
    """

    def __init__(self, positions: Tensor, *, skin: Optional[float] = None):
        if not positions.is_cuda:
            raise ValueError(f"{type(self).__name__} requires CUDA positions")
        if skin is not None:
            if not 0 < skin < float("inf"):
                raise ValueError("skin must be finite and positive")
            self.skin = skin
            self.reference = positions.detach().clone()
        self.positions = positions.detach().clone().requires_grad_()

    def _record(self, step: Callable[[], Mapping[str, Tensor]]) -> None:
        # Replay bypasses Python dispatch. A stricter request after capture
        # cannot turn off atomic reductions in an already recorded graph.
        self._determinism = torch.get_deterministic_debug_mode()
        self._kernel_settings = md_kernel_settings()
        # Force layers differentiate energy wrt positions, even in eval mode.
        # Tables start on the host. A process-wide cache risks freeing pointers
        # held by another graph or reusing a lower-precision conversion.
        with torch.cuda.device(self.positions.device), torch.enable_grad(), stage_md_tables() as self._tables:
            stream = torch.cuda.Stream(device=self.positions.device)
            current = torch.cuda.current_stream()
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    step()
            current.wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                out = step()
                self.energy, self.forces = out["E"].detach(), out["Fa"].detach()

    def _skin_expired(self, positions: Tensor) -> Tensor:
        """Keep the predicate on device so it can be combined with other checks."""
        return (positions - self.reference).square().sum(-1).amax() >= (0.5 * self.skin) ** 2

    def _replay(self, positions: Tensor) -> None:
        self.positions.copy_(positions)
        self.graph.replay()

    def _outputs(self) -> tuple[Tensor, Tensor]:
        # The next replay will overwrite the graph's output buffers.
        return self.energy.clone(), self.forces.clone()

    def _evaluate(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        self._replay(positions)
        return self._outputs()

    def _check(self, positions: Tensor) -> None:
        if (positions.shape != self.positions.shape or positions.device != self.positions.device
                or positions.dtype != self.positions.dtype):
            raise ValueError("Expected the captured position shape, device and dtype")
        if (torch.get_deterministic_debug_mode() != self._determinism
                or md_kernel_settings() != self._kernel_settings):
            raise ValueError("Capture a new CUDA graph after changing deterministic or MD kernel settings")

    def __call__(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        self._check(positions)
        with torch.cuda.device(self.positions.device), torch.no_grad():
            return self._evaluate(positions)


_TRAVERSAL = {name: getattr(torch.nn.Module, name) for name in (
    "modules", "parameters", "buffers", "named_parameters", "named_buffers", "_named_members"
)}
_NAMED_MODULES = torch.nn.Module.named_modules


def _training_state(model):
    """Walk plain registries once. Retain every slot since rebinding a tied weight can leave parameters() unchanged."""
    from .nn.guards import can_inline

    def custom():
        # Respect public iterators (including virtual parameters), but keep
        # the bindings they normally deduplicate as part of the signature.
        slots = []
        for m in model.modules():
            if not m.training or not can_inline(m):
                raise ValueError("Restore the captured training state or recapture the model.")
            slots.append((id(m), *(tuple((k, id(t)) for k, t in registry.items())
                                   for registry in (m._modules, m._parameters, m._buffers))))
        return slots, tuple(model.parameters()), model.buffers()

    if any(name in vars(model) or getattr(type(model), name) is not fn for name, fn in _TRAVERSAL.items()):
        return custom()
    seen, stack, slots, params, buffers = set(), [model], [], [], []
    while stack:
        m = stack.pop()
        # A descendant may override named_modules and yield an entirely different subtree.
        if m is not None and (type(m).named_modules is not _NAMED_MODULES or "named_modules" in vars(m)
                              or type(m).__getattribute__ is not object.__getattribute__):
            return custom()
        if m is None or m in seen:
            slots.append(id(m))
            continue
        if type(m._modules) is not dict or type(m._parameters) is not dict or type(m._buffers) is not dict:
            return custom()
        if not m.training or not can_inline(m):
            raise ValueError("Restore the captured training state or recapture the model.")
        seen.add(m)
        slots.append((id(m), tuple(m._modules), tuple(m._parameters), tuple(m._buffers)))
        stack.extend(reversed(m._modules.values()))
        params.extend(m._parameters.values())
        buffers.extend(m._buffers.values())
    return slots, params, buffers


def _check_parameter_hooks(params):
    # deepcopy drops parameter hooks, and replay bypasses Python autograd.
    # Check both the original model and the public trainable snapshot.
    if any(p._backward_hooks or getattr(p, "_post_accumulate_grad_hooks", None) for p in params if p is not None):
        raise ValueError("Remove parameter gradient hooks before training replay.")


def _shared_snapshot(model):
    """Own module state and buffers but borrow versioned, read-only weight storage."""
    from .calibration import _copy_model

    params = tuple(model.parameters())
    if not params or any(type(t) is not torch.nn.Parameter or t.requires_grad or t.is_inference()
                         or t.layout != torch.strided or t.is_meta for t in params):
        raise ValueError("Sharing requires ordinary frozen parameters with version counters.")
    # max_norm renormalizes weights even in eval mode. Reject it before
    # warmup can change the source. A parameter registered as a buffer would
    # also bypass the private buffer copy through deepcopy's memo.
    if any(isinstance(layer, (torch.nn.Embedding, torch.nn.EmbeddingBag)) and layer.max_norm is not None
           for layer in model.modules()):
        raise ValueError("Embedding max_norm writes to shared weights during forward.")
    # A detached alias has its own metadata. Replacing a source parameter
    # cannot redirect the pointers already embedded in the CUDA graph.
    aliases = {id(t): torch.nn.Parameter(t.detach(), requires_grad=False) for t in params}
    if any(id(t) in aliases for t in model.buffers()):
        raise ValueError("Shared parameters cannot also be registered as buffers.")
    bindings = tuple((t, t._version, t.data_ptr(), t.untyped_storage().nbytes()) for t in aliases.values())
    snapshot = _copy_model(model, parameters=aliases)
    if tuple(map(id, snapshot.parameters())) != tuple(map(id, aliases.values())):
        raise ValueError("Cannot verify shared parameter bindings on the copy.")

    def check():
        # A packed projection or a basis table may outlive the value from
        # which it was derived. Check even when this frame will retry eagerly.
        for t, version, ptr, size in bindings:
            if t._version != version or t.untyped_storage().nbytes() != size or t.data_ptr() != ptr:
                raise ValueError("Shared frozen weights changed. Capture a new graph.")

    check()
    return snapshot, check


def _compact_rows(active, slots):
    """Pack the true entries in input order without allocating a dynamic-size tensor.

    The first prefix count strictly greater than rank k identifies entry k.
    Mask missing ranks and borrow an in-range row even on a rejected replay.
    """
    prefix = active.cumsum(0)
    rows = torch.searchsorted(prefix, slots, right=True)
    present = rows < len(active)
    valid = present[0] & (prefix[-1] <= len(slots))
    first = rows[0].clamp_max(len(active) - 1)
    return torch.where(present, rows, first), present, valid


class _RadiusReplay(EnergyForceReplay):
    """Guard the geometry and keep capture and eager retries on the same model."""

    _training = False

    def __init__(self, model, batch, *, edge_capacity=None, active_capacity=None, share_frozen_weights=False):
        from ..layers.geometry import RangeSeparationLayer
        from ..layers.gradient import ForceLayer
        from .calibration import _copy_model
        from .core import ComposableCore
        from .fusion import direct_range
        from .nn.guards import can_inline

        if active_capacity is not None and (type(edge_capacity) is not int or type(active_capacity) is not int
                                            or not 0 < active_capacity <= edge_capacity):
            raise ValueError("Use a positive active_capacity no larger than edge_capacity.")
        x = batch["Ra"]
        if (torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cuda")
                or x.ndim != 2 or x.shape[1] != 3 or not len(x) or x.dtype not in (torch.float32, torch.float64)):
            raise ValueError("Supply floating coordinates outside inference mode and autocast.")
        super().__init__(x)
        if (not isinstance(model, ComposableCore) or len(model.pre_sequence) < 2
                or not len(model.post_sequence) or type(model.post_sequence[-1]) is not ForceLayer
                or any(m.training != self._training or not can_inline(m) for m in model.modules())):
            raise ValueError("Capture requires an uninstrumented potential in the requested mode with a final Force layer.")
        plan = getattr(model, "layer_plan", None)
        if plan is not None and (plan.policy is not None or plan.receiver_plan is not None):
            raise ValueError("Capture the static layer plan without dynamic dispatch or receiver tiling.")
        req = model.requires
        if (direct_range(model) is None
                or req.edge_set != "sr" or req.topology or req.path_triplets or req.csr
                or any(type(layer) is RangeSeparationLayer for layer in model.pre_sequence[2:])):
            raise ValueError("Expected a single short-range distance cutoff and a pair graph.")
        pos, z = self.positions, batch["Za"]
        seg, counts = batch.get("batch_seg"), batch.get("N")
        sizes = [len(z)] if counts is None else torch.as_tensor(counts).reshape(-1).tolist()
        if (set(batch) - {"Ra", "Za", "idx_i", "idx_j", "N", "batch_seg", "offsets"}
                or z.shape != (len(pos),) or z.device != pos.device or z.dtype != torch.long
                or any(type(n) is not int or n <= 0 for n in sizes) or sum(sizes) != len(z)
                or (len(sizes) != 1 and (not self._training or seg is None))):
            raise ValueError("Expected fixed atom counts with positions, species and candidate pairs.")
        expected = torch.arange(len(sizes), device=pos.device).repeat_interleave(z.new_tensor(sizes))
        if seg is not None and (seg.dtype != torch.long or seg.device != pos.device or not torch.equal(seg, expected)):
            raise ValueError("Supply contiguous batch segments consistent with N.")
        if self._training:
            _check_parameter_hooks(model.parameters())
        self._check_weights = None
        if type(share_frozen_weights) is not bool or (share_frozen_weights and self._training):
            raise ValueError("Weight sharing is an explicit frozen inference option.")
        if share_frozen_weights:
            self._model, self._check_weights = _shared_snapshot(model)
        else:
            self._model = _copy_model(model)
        if not self._training:
            self._model.requires_grad_(False)
        original = getattr(self._model, "layer_plan", None)
        self._static = dict(Za=z.detach().clone(), batch_seg=expected, N=sizes)
        self._precision = self._settings()
        self._images = batch.get("offsets") is not None
        pairs = self._pairs(batch["idx_i"], batch["idx_j"], batch.get("offsets"))
        d, r = self._model.pre_sequence[:2]
        self._variable = edge_capacity is not None
        if self._variable:
            from dataclasses import replace
            from .fusion import plan_layers
            from .recipe.receivers import MaskedReceivers

            if type(edge_capacity) is not int or edge_capacity < max(1, len(pairs["idx_i"])):
                raise ValueError("edge_capacity must cover the initial candidate graph.")
            settings = md_kernel_settings()
            # Every masked reduction must still run through the validated
            # receiver boundary. Check the actual calls after capture below.
            if settings["edge_limit"] or (settings["enabled"] and self._training):
                raise ValueError("Use one untiled receiver schedule and keep MD kernels off in training.")
            schedule = MaskedReceivers(self._model)
            self._model.layer_plan = replace(plan_layers(self._model), projections=(), projection_fields=(),
                                             boundary_projection=False, receiver_plan=schedule)
        else:
            edge_capacity = len(pairs["idx_i"])
        self._buffers = {k: v.new_zeros(edge_capacity, *v.shape[1:]) for k, v in pairs.items()}
        self._length = pos.new_zeros((), dtype=torch.long)
        self._load(pairs)
        with torch.no_grad():
            mask = d.get_output(pos, **self._buffers)["Dij"] < r.cutoff_sr
            if self._variable:
                mask = mask & (torch.arange(edge_capacity, device=pos.device) < self._length)
            self._mask = mask
            self._rows = torch.arange(edge_capacity, device=pos.device) if self._variable else mask.nonzero().flatten()
        if not mask.any():
            raise ValueError("Capture a graph with at least one edge inside the cutoff.")
        if active_capacity is not None and int(mask.sum()) > active_capacity:
            raise ValueError("active_capacity must cover the initial short-range graph.")

        def select(distances):
            current = distances < r.cutoff_sr
            if self._variable:
                active = current & (self._rows < self._length)
                if active_capacity is not None:
                    # Keep the full candidate geometry for differentiation.
                    # Only short-range fields enter the smaller receiver graph.
                    rows, schedule.active, self._valid = _compact_rows(active, self._rows[:active_capacity])
                    return rows
                schedule.active = active
                self._valid = active.any()
                # Unused rows borrow legal geometry, even for singular radial
                # maps. Their reductions are isolated from all physical rows.
                return torch.where(active, self._rows, active.int().argmax())
            self._valid = (current == self._mask).all()
            return self._rows

        # Replace only the synchronization in nonzero during capture of a
        # private snapshot. Restore ordinary selection for every eager retry.
        # Record only stateless execution, including for a model with a
        # custom stochastic operator in eval mode. Restore the caller's RNG.
        from .recipe.precision_report import _fixed_execution

        from ..layers.geometry import _CAPTURE_ROWS

        token = _CAPTURE_ROWS.set((r, select))
        try:
            with _fixed_execution((pos.device, pos.dtype), models=(self._model,)):
                self._capture(dict(self._static, Ra=pos, **self._buffers))
            if self._check_weights is not None:
                self._check_weights()
            if self._variable and schedule.calls != schedule.expected:
                raise ValueError("A block bypassed the checked receiver schedule.")
        finally:
            _CAPTURE_ROWS.reset(token)
            self._model.layer_plan = original
        self.hits = self.misses = 0

    @staticmethod
    def _settings():
        return (matmul_precision(), cudnn_precision(),
                torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)

    def _load(self, pairs):
        length = len(pairs["idx_i"])
        for k, v in pairs.items():
            self._buffers[k][:length].copy_(v.detach())
        if self._variable:
            if self._images and length < len(self._buffers["offsets"]):
                # The virial contracts every image offset. A failed previous
                # call may have left NaN in an otherwise inactive row.
                self._buffers["offsets"][length:].zero_()
            self._length.fill_(length)

    def _pairs(self, i, j, offsets):
        device = self.positions.device
        if (i.ndim != 1 or j.shape != i.shape or any(t.device != device or t.dtype != torch.long for t in (i, j))
                or (offsets is not None) != self._images):
            raise ValueError("Expected matching long indices and the captured image convention.")
        pairs = dict(idx_i=i, idx_j=j)
        if offsets is not None:
            if offsets.shape != (len(i), 3) or offsets.device != device or offsets.dtype != self.positions.dtype:
                raise ValueError("Supply one Cartesian image offset per candidate on the captured target.")
            pairs["offsets"] = offsets
        return pairs

    def _dispatch(self, positions, idx_i, idx_j, offsets):
        self._check(positions)
        if self._check_weights is not None:
            self._check_weights()
        if (self._settings() != self._precision
                or torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cuda")):
            raise ValueError("Use the captured arithmetic without inference mode or autocast.")
        pairs = self._pairs(idx_i, idx_j, offsets)
        if len(idx_i) == len(self._mask) or (self._variable and 0 < len(idx_i) < len(self._mask)):
            with torch.cuda.device(positions.device), torch.no_grad():
                self._load(pairs)
                self._replay(positions)
                if self._valid.item():
                    self.hits += 1
                    return self._outputs()
        self.misses += 1
        with torch.enable_grad():
            x = positions.detach().requires_grad_()
            result = self._fallback(dict(self._static, Ra=x, **pairs))
        if self._check_weights is not None:
            self._check_weights()
        return result


class RadiusGraphReplay(_RadiusReplay):
    """Snapshot a short-range potential on one molecule or periodic cell.

    Supply the current candidate pairs and Cartesian image offsets on *every*
    call. Species, atom count and model weights are fixed. The endpoints and
    images may change even on a replay hit. A different number of candidates
    or a changed strict-cutoff mask normally triggers ordinary evaluation on
    the same snapshot. Supply `edge_capacity` for a checked receiver program
    to redirect inactive rows into a separate receiver. This keeps every
    physical attention denominator and mean unchanged. Optionally set
    active_capacity to pack just the short-range rows in input order.
    Exceeding either capacity retries the complete input eagerly.

    By default the snapshot owns all its weights. Set share_frozen_weights
    only for a read-only source with requires_grad disabled. Its parameter
    storage must stay immutable, including between calls. In-place version
    changes require recapture. Never write through .data, foreign memory or
    an alias without a shared version counter. All operators, including
    custom forwards and hooks, must leave parameters untouched during
    capture and execution. The guard detects changes but cannot undo them.

    Only capture-safe, deterministic-in-eval operators are supported. Run
    outside inference mode and autocast. Serialize calls on the same stream.
    """

    def _capture(self, batch):
        from ..layers.gradient import single_force_output

        self._record(lambda: single_force_output(self._model, dict(batch)))

    def _fallback(self, batch):
        from ..layers.gradient import single_force_output

        out = single_force_output(self._model, batch)
        return out["E"].detach(), out["Fa"].detach()

    def __call__(self, positions, idx_i, idx_j, offsets=None):
        return self._dispatch(positions, idx_i, idx_j, offsets)


class PeriodicStressReplay(_RadiusReplay):
    """Replay energy, force and full stress for a changing periodic cell.

    Keep species and composition fixed. Pass the current row lattice,
    endpoints and Cartesian image displacements on every step. Without
    edge_capacity, changing the edge count or cutoff mask retries eagerly.
    With a capacity, the verified receiver schedule isolates padding from
    all physical sums, including derivatives through image displacements.
    An optional active_capacity limits the short-range rows after masking.
    The read-only share_frozen_weights option and single-stream contract
    are the same as for RadiusGraphReplay.
    """

    def __init__(self, model, batch, *, edge_capacity=None, active_capacity=None, share_frozen_weights=False):
        from .stress import _validate_stress_batch

        _validate_stress_batch(batch)
        fields = dict(batch)
        self._cell = fields.pop("cell").detach().clone().requires_grad_()
        pbc = fields.pop("pbc", None)
        self._periodic = {} if pbc is None else {"pbc": torch.as_tensor(pbc, device=self._cell.device).clone()}
        super().__init__(model, fields, edge_capacity=edge_capacity, active_capacity=active_capacity,
                         share_frozen_weights=share_frozen_weights)

    def _capture(self, batch):
        from .stress import _stress_output

        if self._images:
            batch["offsets"].requires_grad_()
        batch.update(cell=self._cell, **self._periodic)

        def step():
            result = _stress_output(self._model, dict(batch))
            self._stress = result["stress"].detach()
            # A bad replacement must go through eager validation even
            # when its affected edges were outside the initial cutoff.
            volume = torch.linalg.det(self._cell.reshape(3, 3)).abs()
            finite = torch.isfinite(self.positions).all() & torch.isfinite(self._cell).all()
            if self._images:
                finite = finite & torch.isfinite(batch["offsets"]).all()
            self._valid = self._valid & finite & torch.isfinite(volume) & (volume > 0)
            return result

        self._record(step)

    def _outputs(self):
        return (*super()._outputs(), self._stress.clone())

    def _fallback(self, batch):
        from .stress import energy_forces_stress

        out = energy_forces_stress(self._model, dict(batch, cell=self._cell, **self._periodic))
        return tuple(out[k].detach() for k in ("E", "Fa", "stress"))

    def __call__(self, positions, idx_i, idx_j, offsets, cell):
        if (cell.shape != self._cell.shape or cell.dtype != self._cell.dtype or cell.device != self._cell.device):
            raise ValueError("Match the shape, dtype and device of the captured cell.")
        with torch.no_grad():
            self._cell.copy_(cell)
        return self._dispatch(positions, idx_i, idx_j, offsets)


class ForceLossReplay(_RadiusReplay):
    """A CUDA training step for a fixed composition and changing configurations.

    The step owns a private trainable copy. Construct the optimizer on
    ``step.model.parameters()``. Each call replaces their gradients with
    the derivatives of ``energy_weight * MSE(E) + MSE(Fa)``, returning the
    detached loss, energies and forces. Clip or update parameters in place
    outside the graph. Recapture after structural changes, device moves
    or edits to buffers, including loading a checkpoint with new coefficients.

    Omit ``edge_capacity`` to capture a fixed candidate count and cutoff
    mask, including for programs without masked reductions. Changed counts
    or masks use eager execution on the supplied pairs. A positive capacity
    requests the checked variable-size receiver plan. The optional
    active_capacity limits the packed short-range rows of the whole batch.

    The model must be in training mode with no random draws or mutable
    statistics. Keep atom order, species and batch segmentation fixed and
    supply current directed pairs within each structure. As with inference,
    serialize calls on one stream. No gradient accumulation or AMP.
    """

    _training = True

    def __init__(self, model, batch, *, edge_capacity=None, active_capacity=None, energy_weight=1.):
        if edge_capacity is not None and (type(edge_capacity) is not int or edge_capacity < 1):
            raise ValueError("Use a positive edge capacity or omit it for fixed-size capture.")
        if type(energy_weight) not in (float, int) or not 0 < energy_weight < float("inf"):
            raise ValueError("Use a finite positive energy weight.")
        self._energy_weight = float(energy_weight)
        super().__init__(model, batch, edge_capacity=edge_capacity, active_capacity=active_capacity)

    @property
    def model(self):
        """Owned training weights. Optimizers must operate on these parameters."""
        return self._model

    def _loss(self, batch):
        out = self.model(dict(batch))
        e, f = out["E"], out["Fa"]
        if e.shape != self._target_e.shape or f.shape != self._target_f.shape:
            raise ValueError("Expected one total energy per structure and one force vector per atom.")
        loss = self._energy_weight * (e - self._target_e).square().mean() + (f - self._target_f).square().mean()
        grads = torch.autograd.grad(loss, self._params, allow_unused=True)
        return loss.detach(), grads, {"E": e.detach(), "Fa": f.detach()}

    def _layout(self):
        # A graph reads live parameter values at fixed addresses. A
        # constant buffer may instead have been lowered to a lookup table
        # during warmup. Even an in-place edit then requires recapture.
        def entry(t):
            return id(t), t.data_ptr(), t.requires_grad, t.shape, t.stride(), t.dtype, t.device

        slots, params, buffers = _training_state(self.model)
        _check_parameter_hooks(params)
        params = tuple(entry(t) if t is not None else None for t in params)
        versions = []
        for t in buffers:
            if t is not None and t.is_inference():
                raise ValueError("Training replay requires versioned buffers.")
            versions.append((entry(t), t._version) if t is not None else None)
        return slots, params, tuple(versions)

    def _capture(self, batch):
        self._params = tuple(p for p in self.model.parameters() if p.requires_grad)
        if not self._params:
            raise ValueError("Use a model with trainable parameters.")
        self._captured_layout = self._layout()
        self._target_e = self.positions.new_zeros(len(batch["N"]))
        self._target_f = torch.zeros_like(self.positions)

        def step():
            self._value, self._grads, out = self._loss(batch)
            return out

        self._record(step)

    def _publish(self, value, grads, e, f):
        # The next replay owns all graph outputs. An in-place optimizer
        # or a saved gradient must never alias this storage.
        for p, g in zip(self._params, grads, strict=True):
            p.grad = g.clone() if g is not None else None
        return value.clone(), e.clone(), f.clone()

    def _outputs(self):
        return self._publish(self._value, self._grads, self.energy, self.forces)

    def _fallback(self, batch):
        loss, grads, out = self._loss(batch)
        return self._publish(loss, grads, out["E"], out["Fa"])

    def __call__(self, positions, idx_i, idx_j, target_e, target_f, offsets=None):
        """Targets have shapes [structures] and [atoms, 3] in model units."""
        if self._layout() != self._captured_layout:
            raise ValueError("Restore the captured training state or recapture the model.")
        for src, dst in ((target_e, self._target_e), (target_f, self._target_f)):
            if src.shape != dst.shape or src.dtype != dst.dtype or src.device != dst.device:
                raise ValueError("Match the number of labels, dtype and device to the captured batch.")
            dst.copy_(src.detach())
        return self._dispatch(positions, idx_i, idx_j, offsets)
