"""CUDA Graph execution for frozen models with mutable Cartesian positions."""

from typing import Callable, Mapping, Optional

import torch
from torch import Tensor

from .nn.md_kernels import md_kernel_settings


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
        with torch.cuda.device(self.positions.device), torch.enable_grad():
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


class RadiusGraphReplay(EnergyForceReplay):
    """Snapshot a short-range potential on one molecule or periodic cell.

    Supply the current candidate pairs and Cartesian image offsets on *every*
    call. Species, atom count and model weights are fixed. The endpoints and
    images may change even on a replay hit. A different number of candidates
    or a changed strict-cutoff mask normally triggers ordinary evaluation on
    the same snapshot. Supply `edge_capacity` for a checked receiver program
    to redirect inactive rows into a separate receiver. This keeps every
    physical attention denominator and mean unchanged.

    Only capture-safe, deterministic-in-eval operators are supported. Run
    outside inference mode and autocast. Serialize calls on the same stream.
    """

    def __init__(self, model, batch, *, edge_capacity=None):
        from ..layers.geometry import DistanceLayer, RangeSeparationLayer
        from ..layers.gradient import ForceLayer
        from .calibration import _copy_model
        from .core import ComposableCore
        from .fusion import _active, _fields, _plain
        from .nn.guards import can_inline

        x = batch["Ra"]
        if (torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cuda")
                or x.ndim != 2 or x.shape[1] != 3 or not len(x) or x.dtype not in (torch.float32, torch.float64)):
            raise ValueError("Supply floating coordinates outside inference mode and autocast.")
        super().__init__(x)
        if (not isinstance(model, ComposableCore) or len(model.pre_sequence) < 2
                or not len(model.post_sequence) or type(model.post_sequence[-1]) is not ForceLayer
                or any(m.training or not can_inline(m) for m in model.modules())):
            raise ValueError("Capture requires an uninstrumented eval potential with a final Force layer.")
        plan = getattr(model, "layer_plan", None)
        if plan is not None and (plan.policy is not None or plan.receiver_plan is not None):
            raise ValueError("Capture the static layer plan without dynamic dispatch or receiver tiling.")
        d, r = model.pre_sequence[:2]
        req = model.requires
        if (type(d) is not DistanceLayer or type(r) is not RangeSeparationLayer
                or not _plain(d) or not _plain(r, "_edge_indices", "_select_edges")
                or not _active(model, d) or not _active(model, r) or r.include_self
                or d._name_mapping["Dij"] != r._name_mapping["Dij_lr"]
                or _fields(r, ("idx_i_lr", "idx_j_lr")) != ("idx_i", "idx_j")
                or any(k != v for k, v in r._name_mapping.items() if k not in ("idx_i_lr", "idx_j_lr"))
                or (d._with_vector and d._name_mapping["vij"] != r._name_mapping["vij_lr"])
                or _fields(d, ("Ra", "idx_i", "idx_j", "offsets")) != ("Ra", "idx_i", "idx_j", "offsets")
                or req.edge_set != "sr" or req.topology or req.path_triplets or req.csr
                or any(type(layer) is RangeSeparationLayer for layer in model.pre_sequence[2:])):
            raise ValueError("Expected a single short-range distance cutoff and a pair graph.")
        pos, z = self.positions, batch["Za"]
        seg, counts = batch.get("batch_seg"), batch.get("N")
        if (set(batch) - {"Ra", "Za", "idx_i", "idx_j", "N", "batch_seg", "offsets"}
                or z.shape != (len(pos),) or z.device != pos.device or z.dtype != torch.long
                or (seg is not None and (seg.shape != z.shape or seg.device != pos.device
                                         or seg.dtype != torch.long or seg.any()))
                or (counts is not None and torch.as_tensor(counts).reshape(-1).tolist() != [len(z)])):
            raise ValueError("Expected one nonempty system with positions, species and candidate pairs.")
        self._model = _copy_model(model).requires_grad_(False)
        original = getattr(self._model, "layer_plan", None)
        self._static = dict(Za=z.detach().clone(), batch_seg=torch.zeros_like(z), N=[len(z)])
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
            if md_kernel_settings()["enabled"] or md_kernel_settings()["edge_limit"]:
                raise ValueError("Use a single receiver schedule without separate MD kernels.")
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

        def select(distances, *_):
            current = distances < r.cutoff_sr
            if self._variable:
                active = schedule.active = current & (self._rows < self._length)
                self._valid = active.any()
                # Unused rows borrow legal geometry, even for singular radial
                # maps. Their reductions are isolated from all physical rows.
                return torch.where(active, self._rows, active.int().argmax())
            self._valid = (current == self._mask).all()
            return self._rows

        # Replace only the synchronization in nonzero during capture of a
        # private snapshot. Restore ordinary selection for every eager retry.
        r._edge_indices = select
        try:
            self._record(lambda: self._model(dict(self._static, Ra=pos, **self._buffers)))
            if self._variable and schedule.calls != schedule.expected:
                raise ValueError("A block bypassed the checked receiver schedule.")
        finally:
            del r._edge_indices
            self._model.layer_plan = original
        self.hits = self.misses = 0

    @staticmethod
    def _settings():
        return (torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32,
                torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)

    def _load(self, pairs):
        length = len(pairs["idx_i"])
        for k, v in pairs.items():
            self._buffers[k][:length].copy_(v.detach())
        if self._variable:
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

    def __call__(self, positions, idx_i, idx_j, offsets=None):
        self._check(positions)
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
            out = self._model(dict(self._static, Ra=x, **pairs))
            return out["E"].detach(), out["Fa"].detach()
