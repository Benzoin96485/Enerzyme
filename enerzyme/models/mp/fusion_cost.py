"""Portable fusion decisions. No timing, synchronization or tuning in a forward.

The target and workload must both match. A profile is data, never executable
code. All timings are paired wall-clock measurements in milliseconds.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import statistics
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import torch

from .backend_precision import matmul_precision
from .ops import batch_size_from_counts


FORMAT = 1
DEFAULT_MAX_VARIANTS = 16
SEARCH_STRATEGIES = ("breadth_first", "coverage")
MAX_ADJUSTED_TAIL = 0.05
_AUDIT = ContextVar("enerzyme_fusion_audit", default=None)
_ENUMERATE = ContextVar("enerzyme_fusion_enumerate", default=False)
_KERNEL = ContextVar("enerzyme_layer_kernel", default=None)
_MODEL_INPUTS = ContextVar("enerzyme_workload_inputs", default=None)
_RESERVED = ContextVar("enerzyme_recipe_reserve", default=0)


@contextmanager
def reserve_workspace(size):
    """Account for intermediate storage shared by all local backend calls."""
    token = _RESERVED.set(size)
    try:
        yield
    finally:
        _RESERVED.reset(token)


def force_mode_overrides(model):
    """List nonstandard force modes and whether they write the ordinary Fa field."""
    changed = []
    for index, layer in enumerate(getattr(model, "post_sequence", ())):
        if layer.training == model.training:
            continue
        from ..layers.gradient import ForceLayer

        if (not isinstance(layer, ForceLayer) or (layer.test_only and not model.test_mode)
                or (layer.test_exclude and model.test_mode)):
            continue
        # BaseFFLayer chooses its branch with its own training flag. A
        # disabled train-only force also changes the work being timed.
        skipped = layer.eval_only if layer.training else layer.train_only
        changed.append([index, not skipped and layer._name_mapping["Fa"] == "Fa"])
    return changed


@contextmanager
def workload_inputs(model, fields, *, readout=None):
    """Keep input precision and periodic derivatives visible inside the core."""
    # The core can cast an FP64 geometry to the same edge dtype as an
    # ordinary FP32 graph. Capture the inputs before any layer runs.
    ra, cell, offsets = fields.get("Ra"), fields.get("cell"), fields.get("offsets")
    dtype = ra.dtype if torch.is_tensor(ra) else None
    inputs = dict(input_dtype=str(dtype) if dtype is not None else None)
    if readout is not None:
        # A terminal derivative can free saved projections during the VJP.
        # Record the request here, before the core. The consumer can still
        # decline on seeing a multi-head energy or a changed layer.
        inputs["force_readout"] = readout[3] if len(readout) == 4 else "custom"
    if overrides := force_mode_overrides(model):
        inputs["force_mode_overrides"] = overrides
    if dtype is not None:
        # Match structure_sum. A scalar N may count the atoms of a packed
        # batch. Never read device segment IDs to infer a missing size.
        size = batch_size_from_counts(fields.get("N"))
        if size is None and fields.get("batch_seg") is None and fields.get("batch") is None:
            size = int(bool(ra.numel()))
        inputs["structures"] = size
    if (boundary := getattr(model, "_precision_after_geometry", None)) is not None:
        inputs["graph_after_geometry"] = str(boundary.dtype)
    if torch.is_tensor(offsets):
        inputs["offsets_grad"] = offsets.requires_grad
        if offsets.dtype != dtype:
            inputs["offsets_dtype"] = str(offsets.dtype)
    if torch.is_tensor(cell):
        inputs["cell_grad"] = cell.requires_grad
        if cell.dtype != dtype:
            inputs["cell_dtype"] = str(cell.dtype)
    token = _MODEL_INPUTS.set((model, inputs))
    try:
        yield
    finally:
        _MODEL_INPUTS.reset(token)


@dataclass
class _Dispatch:
    layer: torch.nn.Module
    used: bool = False
    choose: Callable[..., bool] | None = None


def planned_kernel(layer):
    active = _KERNEL.get()
    return active if active is not None and active.layer is layer else None


def run_kernel(rule, layer, state, *, choose=None):
    """Allow selection after a layer has built its actual workload, e.g. a mesh."""
    dispatch = _Dispatch(layer)
    selected = choose is None
    if choose is not None:

        def decide(*args, **kwargs):
            nonlocal selected
            selected = choose(*args, **kwargs)
            return selected

        dispatch.choose = decide
    token = _KERNEL.set(dispatch)
    try:
        result = layer(state)
        if selected and not dispatch.used:
            declined(rule)
        return result
    finally:
        _KERNEL.reset(token)


@contextmanager
def trace_fusions(*, include_unmeasured=True):
    """Record choices without keeping tensors.

    Calibration needs to enumerate all candidates. For a deployment probe
    retain the usual shortlist with ``include_unmeasured=False``.
    """
    rows = []
    token = _AUDIT.set(rows)
    enumerate_token = _ENUMERATE.set(include_unmeasured)
    try:
        yield rows
    finally:
        _ENUMERATE.reset(enumerate_token)
        _AUDIT.reset(token)


def _active_trial(rule):
    rows = _AUDIT.get()
    if rows is not None:
        for row in reversed(rows):
            if row["workload"]["rule"] == rule and row["selected"]:
                return row


class BackendTrial:
    """Hold one selection across autograd workers without retaining a model or a trace.

    CUDA pullbacks can run outside the caller's context. Even on the
    original thread, a later forward may have selected the same rule.
    Capture this exact row while running the selected forward.
    """

    def __init__(self, rule, *, counts=None, counter="backward_fallback"):
        self.row = _active_trial(rule) if rule is not None else None
        # Keep the same reservation on an autograd worker even without a trace.
        self.reserved = _RESERVED.get() if rule == "recipe_contractions" else 0
        self.counts = counts
        self.counter = counter

    def workspace(self, size):
        required = self.reserved + size
        if self.row is not None:
            self.row["backend_workspace_bytes"] = max(required, self.row.get("backend_workspace_bytes", 0))
        return required

    def decline(self):
        if self.row is not None:
            self.row.update(selected=False, reason="backend declined")
            self.row.pop("startup_alternative", None)
        if self.counts is not None:
            self.counts[self.counter] = self.counts.get(self.counter, 0) + 1


def backend_workspace(rule, size):
    """Record the strictest live scratch requirement across all selected sites."""
    BackendTrial(rule).workspace(size)


def declined(rule):
    """A backend guard won after selection. Never attribute that time to fusion."""
    BackendTrial(rule).decline()


@lru_cache(maxsize=1)
def _cpu():
    name = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            name = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), name)
    except OSError:
        pass
    return name or platform.machine()


def _hardware(device):
    device = torch.device(device)
    info = dict(
        device=device.type,
        torch=str(torch.__version__),
        cpu=_cpu(),
        threads=torch.get_num_threads(),
        precision=matmul_precision(),
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(
            accelerator=props.name,
            capability=[props.major, props.minor],
            multiprocessors=props.multi_processor_count,
            memory=props.total_memory,
            cuda=torch.version.cuda,
            hip=torch.version.hip,
        )
    return info


def target(device):
    """Keep timing records local to the measured arithmetic and backend."""
    from .precision_identity import backend_controls

    info = _hardware(device)
    info.update(backend_controls(info["device"]))
    return info


def program_signature(model):
    """Separate model layouts and schedules, without depending on learned values."""
    signature = dict(
        modules=[(path, type(m).__module__, type(m).__qualname__) for path, m in model.named_modules()],
        parameters=[(path, tuple(p.shape)) for path, p in model.named_parameters()],
        schedule=getattr(model, "schedule", ()),
        recipe=getattr(model, "recipe_plan", None),
    )
    # A different arithmetic schedule can change force targets even when
    # the mathematical function and the checkpoint are the same.
    from ..layers.geometry import DistanceLayer
    from .basis.envelope import Envelope, cosine_multiply_first
    from .basis.radial import DistanceBasis
    from .precision_identity import source_options

    geometry = []
    for path, m in model.named_modules():
        if isinstance(m, DistanceBasis):
            # One module type can implement several radial formulas with
            # identical widths and parameter shapes but different tails.
            geometry.append((path, "distance_basis", source_options(m)))
        if isinstance(m, DistanceLayer) and m.distance_reduction != "sum_squares":
            geometry.append((path, m.distance_reduction, "rational"))
        if (getattr(m, "cutoff_fn", None) is cosine_multiply_first
                or isinstance(m, Envelope) and m.kind == "cosine_multiply_first"):
            geometry.append((path, "cosine_multiply_first"))
    if geometry:
        signature["geometry"] = geometry
    partitions = [name for name, m in model.named_modules() if getattr(m, "_partitioned_linear", False)]
    if partitions:
        signature["linear_partitions"] = partitions
    if getattr(model, "precision_spans", None):
        signature["precision_spans"] = model.precision_spans
    precision = [(path, m.accumulation_precision, getattr(m, "include_readout", False))
                 for path, m in model.named_modules()
                 if getattr(m, "accumulation_precision", "native") != "native"]
    if precision:
        signature["accumulation_precision"] = precision
        spans = [(path, layer.include_affines) for path, layer in model.named_modules()
                 if getattr(layer, "include_affines", 0)]
        if spans:
            signature["include_affines"] = spans
    # Adding a pre-sum scale or post-sum shift changes the program even
    # though the layer types, parameter shapes and schedule are identical.
    calibration = [path for path, _ in model.named_buffers()
                   if path.rsplit(".", 1)[-1] in ("atomic_scale", "molecular_shift")]
    if calibration:
        signature["energy_calibration"] = calibration
    stages = getattr(model, "block_recipe", {}).get("stages")
    if stages:
        # A graph can run on different native owners or use different slices
        # of one owner. Include the ordered binding in the workload identity.
        signature["stages"] = list(stages.items())
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def variant_limit(value):
    limit = _positive(value, "max_variants")
    if limit > 128:
        raise ValueError("max_variants must be at most 128")
    return limit


def resolve_search_strategy(strategy, algebra):
    if type(algebra) is not bool:
        raise ValueError("algebra must be boolean")
    if strategy is None:
        return "coverage" if algebra else "breadth_first"
    if strategy not in SEARCH_STRATEGIES:
        raise ValueError(f"search_strategy must be one of {SEARCH_STRATEGIES}")
    return strategy


def _number(x):
    try:
        return type(x) in (int, float) and math.isfinite(x) and x > 0
    except OverflowError:
        return False


@dataclass(frozen=True)
class Estimate:
    """Conservative saving from paired steps and a one-time startup charge."""

    saving_ms: float
    startup_ms: float
    break_even_calls: int | None
    peak_extra_bytes: int
    adjusted_tail: float | None = None
    source_edges: tuple[int, ...] = ()
    source_triplets: tuple[int, ...] = ()
    # Only a trace needs the worst saving before charging startup. For
    # transfer it need not come from the endpoint returned by _transfer.
    warm_floor_ms: float | None = None

    def net(self, calls):
        return self.saving_ms - self.startup_ms / calls


def _explain_startup(selected, prices, calls):
    """Report a strict reversal among admitted graphs of equal priority."""
    if selected is None or len(prices) < 2:
        return
    other, (_, warm), net = max(prices, key=lambda p: p[1])
    for entry, (_, current_warm), current_net in prices:
        if entry is selected and warm > current_warm and net < current_net:
            x, y = selected["workload"], other["workload"]
            if x.get("graph_id") and y.get("graph_id") and x["graph_id"] != y["graph_id"]:
                selected["startup_alternative"] = dict(
                    graph_id=y["graph_id"], operations=y.get("operations"), expected_calls=calls,
                    selected_net_saving_ms=current_net, alternative_net_saving_ms=net,
                    selected_warm_saving_ms=current_warm, alternative_warm_saving_ms=warm,
                )
            return


def _paired_cost(row, first):
    """Discount one median absolute deviation and require a majority of wins."""
    ref, alt = row.get("plain_ms"), row.get("candidate_ms")
    peak = row.get("peak_extra_bytes", 0)
    if (
        not isinstance(ref, list)
        or not isinstance(alt, list)
        or len(ref) != len(alt)
        or len(ref) < 3
        or any(not _number(t) for t in ref + alt)
        or not _number(first)
        or type(peak) is not int
        or peak < 0
    ):
        raise ValueError("Invalid fusion timings, first call or memory estimate")
    deltas = [a - b for a, b in zip(ref, alt)]
    center = statistics.median(deltas)
    mad = statistics.median(abs(d - center) for d in deltas)
    saving = center - mad if sum(d > 0 for d in deltas) > len(deltas) / 2 else 0.0
    startup = max(0.0, first - statistics.median(alt))
    return saving, startup, peak


def _loss_tail(pairs, losses, comparisons):
    """Bonferroni-adjusted probability of at most this many losses under a fair coin."""
    tail = sum(math.comb(pairs, i) for i in range(losses + 1)) / (1 << pairs)
    return min(1.0, variant_limit(comparisons) * tail)


def _win_tail(first, second, comparisons):
    """One-sided sign-test screen. Count ties as losses and include every graph tried."""
    wins = pairs = 0
    for sample in (first, second):
        pairs += len(sample["plain_ms"])
        wins += sum(a > b for a, b in zip(sample["plain_ms"], sample["candidate_ms"]))
    return _loss_tail(pairs, pairs - wins, comparisons)


def estimate(row, *, comparisons=None):
    """For a retested graph both rounds must pay off within the horizon."""
    first = row.get("first_ms")
    saving, startup, peak = _paired_cost(row, first)
    # A smaller total peak than the baseline can still need substantial
    # scratch at one site. Reject a partial implementation before dispatch.
    scratch = row.get("backend_workspace_bytes", 0)
    if type(scratch) is not int or scratch < 0:
        raise ValueError("Invalid backend workspace")
    peak = max(peak, scratch)
    count = row.get("comparisons") if comparisons is None else comparisons
    adjusted_tail = None
    if "confirmation" in row:
        check = row["confirmation"]
        if not isinstance(check, dict):
            raise ValueError("Invalid fusion confirmation")
        second, cold, extra = _paired_cost(check, first)
        saving = min(saving, second)
        startup = max(startup, cold)
        peak = max(peak, extra)
        if count is not None:
            adjusted_tail = _win_tail(row, check, count)
    elif count is not None and saving > 0:
        # A truncated profile must not turn a first-round result into a winner.
        adjusted_tail = 1.0
    # Strictly profitable after paying startup, including a tie at an exact integer.
    ratio = startup / saving if saving > 0 else None
    if not all(math.isfinite(t) for t in (saving, startup, ratio or 0)):
        raise ValueError("Invalid fusion cost estimate")
    calls = math.floor(ratio) + 1 if ratio is not None else None
    if adjusted_tail is not None and adjusted_tail > MAX_ADJUSTED_TAIL:
        calls = None
    return Estimate(saving, startup, calls, peak, adjusted_tail)


def _row_workload(key):
    """Normalize a single edge layout, keeping any dense receiver width fixed.

    The caller checks the live rewrite. Keep the node count, strides,
    feature sizes, stage count, model, graph, gradient modes and every
    other workload field intact.
    """
    shape, layout = key.get("shape"), key.get("layout")
    if (
        key.get("rule") != "recipe_contractions"
        or not isinstance(key.get("program"), str)
        or not isinstance(key.get("graph_id"), str)
        or type(key.get("nodes")) is not int or key["nodes"] <= 0
        or "slot_shape" in key
        or not isinstance(shape, list) or len(shape) < 2
        or type(shape[0]) is not int or shape[0] <= 0
        or not isinstance(layout, list) or not layout
    ):
        return None
    paths = 0
    if "moment_degree" in key:
        width = key["moment_degree"]
        if type(width) is not int or not 0 < width <= shape[0] <= key["nodes"] * width:
            return None
    if "angular_degree" in key:
        degree = key["angular_degree"]
        if (type(degree) is not int or not 0 < degree <= shape[0] <= key["nodes"] * degree
                or not isinstance(layout[0], list) or len(layout[0]) != 2):
            return None
        paths = layout[0][1]
        if type(paths) is not int or not 0 < paths <= shape[0] * degree:
            return None
    if any(row != [shape[0], paths] for row in layout):
        return None
    normalized = dict(key, shape=shape[1:], layout=len(layout))
    if key.get("operations") == ["indexed_cg"] and key.get("indexed_layout"):
        # Exact records include the histogram. Between two independently
        # confirmed edge counts require identical matrix dimensions,
        # splitting, input grouping and unpadded fast path at every site.
        normalized.pop("indexed_histograms", None)
    return normalized


def _incomplete_key(key):
    # Full-model records carry 'frozen'. A FP32 internal tensor can come
    # from FP64 geometry, even with no parameters requiring gradients.
    return "frozen" in key and (
        "input_dtype" not in key
        or (key["input_dtype"] is not None and type(key.get("structures")) is not int)
        or (not key["frozen"] and "parameter_grad" not in key)
    )


class FusionPolicy:
    """Choose measured rewrites on this target and decline unsupported transfers."""

    # Restoring a serialized pre-flag layer plan bypasses __init__.
    keep_recipe = False
    keep_projections = False

    def __init__(
        self, profile=None, *, expected_calls=1, workspace_bytes=32 * 1024**2, max_variants=None,
        algebra=None, search_strategy=None, receiver_tile_edges=None, retain_regions=(),
    ):
        self.receiver_tile_edges = receiver_tile_edges
        if receiver_tile_edges is not None:
            _positive(receiver_tile_edges, "receiver_tile_edges")
            if profile is not None or max_variants is not None or algebra or search_strategy:
                raise ValueError("A receiver schedule and a measured fusion search are separate plans.")
        if (not isinstance(retain_regions, (list, tuple)) or any(type(k) is not int or k < 0 for k in retain_regions)
                or len(set(retain_regions)) != len(retain_regions) or (retain_regions and receiver_tile_edges is None)):
            raise ValueError("Use distinct nonnegative retain_regions with receiver_tile_edges.")
        self.retain_regions = tuple(retain_regions)
        self.expected_calls = _positive(expected_calls, "expected_calls")
        self.workspace_bytes = _positive(workspace_bytes, "workspace_bytes")
        if isinstance(profile, (str, Path)):
            profile = json.loads(Path(profile).read_text())
        if profile is None:
            profile = {"format": FORMAT, "records": []}
        elif isinstance(profile, dict) and search_strategy is None:
            # Older profiles encode a prefix of the original breadth-first
            # traversal. Keep every measured graph reachable at the same cap.
            search_strategy = profile.get("search_strategy", "breadth_first")
        if (
            not isinstance(profile, dict)
            or type(profile.get("format")) is not int
            or profile.get("format") != FORMAT
            or not isinstance(profile.get("records"), list)
        ):
            raise ValueError("Invalid fusion profile format")
        if max_variants is None:
            max_variants = profile.get("max_variants", DEFAULT_MAX_VARIANTS)
        self.max_variants = variant_limit(max_variants)
        # Evidence for assess only. Never use a dataset match for dispatch.
        self.frame_checks = deepcopy(profile.get("frame_checks"))
        self.calibration_tensors = profile.get("execution_tensors_sha256")
        self.calibration_source = profile.get("execution_source_sha256")
        self.calibration_request = {key: deepcopy(profile[key]) for key in
                                    ("mode", "stress", "train_batch_size", "training_loss") if key in profile}
        self.algebra = profile.get("algebra", False) if algebra is None else algebra
        self.md_inference = profile.get("mode") == "md"
        self.keep_recipe = profile.get("keep_recipe", False)
        if type(self.keep_recipe) is not bool:
            raise ValueError("keep_recipe must be boolean")
        self.keep_projections = profile.get("keep_projections", False)
        if type(self.keep_projections) is not bool or (self.keep_projections and not self.keep_recipe):
            raise ValueError("keep_projections requires a boolean and a retained recipe.")
        self.interpolate_edges = self.algebra and profile.get("interpolate_edges") is True
        self.indexed_padding = self.interpolate_edges and profile.get("indexed_padding") is True
        self.search_strategy = resolve_search_strategy(search_strategy, self.algebra)
        if "independent_test" in profile:
            test = profile["independent_test"]
            if not isinstance(test, dict) or test.get("status") != "pass":
                raise ValueError("Fusion profile did not pass its independent test.")
            # Old reports only recorded some of these settings at the top level.
            tested = test.get("settings", profile)
            if not isinstance(tested, dict):
                raise ValueError("Invalid independent test settings.")
            if not self._same_fallback(tested):
                raise ValueError("Recipe fallback differs from the independent test.")
            changed = [k for k, v in self.replay_settings().items() if k in tested and tested[k] != v]
            if changed:
                warnings.warn(f"Fusion settings differ from the independent test ({', '.join(changed)}). "
                              "Retest before relying on these results.", stacklevel=2)
        self.records = []
        self.rejections = []
        skipped = profile.get("skipped", [])
        if not isinstance(skipped, list):
            raise ValueError("Invalid skipped fusion records")
        for row in skipped:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("target"), dict)
                or not isinstance(row.get("workload"), dict)
                or not isinstance(row.get("reason"), str)
            ):
                raise ValueError("Invalid skipped fusion record")
            self.rejections.append((deepcopy(row["target"]), deepcopy(row["workload"]), row["reason"]))
        # A combined calibration can explore a different number of graphs
        # for each architecture, even with a common search budget.
        searches = profile.get("searches", {})
        if not isinstance(searches, dict) or not all(isinstance(info, dict) for info in searches.values()):
            raise ValueError("Invalid per-model fusion searches")
        for row in profile["records"]:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("target"), dict)
                or not isinstance(row.get("workload"), dict)
                or type(row.get("verified")) is not bool
            ):
                raise ValueError("Invalid fusion calibration record")
            workload = row["workload"]
            count = None
            if profile.get("algebra") and workload.get("rule") == "recipe_contractions":
                details = searches.get(workload.get("architecture"), profile)
                search = details.get("search")
                if isinstance(search, dict) and search.get("candidates"):
                    count = variant_limit(len(search["candidates"]))
            cost = estimate(row, comparisons=count)
            self.records.append((deepcopy(row["target"]), deepcopy(row["workload"]), row["verified"], cost))
        # A profile cannot change its unselected graph after fitting, even
        # when all of its attempted rewrites were declined.
        for rows in (self.records, self.rejections):
            if any(not self._same_fallback(key) for _, key, *_ in rows):
                raise ValueError("Recipe fallback differs from the measured workload.")
        if any(_incomplete_key(key) for _, key, *_ in self.records):
            warnings.warn("Fusion records lack the input precision, structure count or parameter gradient mask. "
                          "Recalibrate to use those workloads.", stacklevel=2)
        # The graph ID only narrows the lookup. Target, workload and
        # duplicate checks still happen in decide().
        self._graph_records = {}
        self._graph_rejections = {}
        self._recipe_options = {}
        self._targets = []
        for record in self.records:
            if record[0] not in self._targets:
                self._targets.append(record[0])
            graph = record[1].get("graph_id")
            if isinstance(graph, str):
                self._graph_records.setdefault(graph, []).append(record)
                _, key, verified, cost = record
                program = key.get("program")
                if (verified and cost.break_even_calls is not None and isinstance(program, str)
                        and key.get("rule") == "recipe_contractions"):
                    self._recipe_options.setdefault(program, []).append((graph, cost))
        for row in self.rejections:
            graph = row[1].get("graph_id")
            if isinstance(graph, str):
                self._graph_rejections.setdefault(graph, []).append(row)
        self._trial = None

    def _same_fallback(self, key):
        return (key.get("keep_recipe", False) is self.keep_recipe
                and key.get("keep_projections", False) is self.keep_projections)

    def fallback_settings(self):
        return {k: True for k in ("keep_recipe", "keep_projections") if getattr(self, k)}

    def replay_settings(self):
        """Dispatch settings that can change which rewrites run on the same test inputs."""
        return dict(expected_calls=self.expected_calls, workspace_bytes=self.workspace_bytes,
                    max_variants=self.max_variants, algebra=self.algebra, search_strategy=self.search_strategy,
                    interpolate_edges=self.interpolate_edges, indexed_padding=self.indexed_padding,
                    **self.fallback_settings())

    def recorded_recipes(self, signature):
        """Keep combinations distinct when rebuilding a bounded candidate list."""
        return tuple(
            tuple(key.get("operations", ())) for _, key, *_ in (*self.records, *self.rejections)
            if key.get("program") == signature and key.get("rule") == "recipe_contractions"
        )

    def recorded_operations(self, signature):
        recipes = self.recorded_recipes(signature)
        return set().union(*recipes) if recipes else None

    def recipe_graph_ids(self, signature):
        """Return a shortlist for workspace estimation, or None for a full trace.

        Admission still goes through decide() with the live target, workload,
        workspace, skipped records and all duplicates. Never cache a winner.
        """
        if _ENUMERATE.get():
            return None
        if self._trial is not None:
            if self._trial.get("rule") != "recipe_contractions":
                return ()
            return (self._trial.get("graph_id"),)
        if signature is None or not hasattr(self, "_recipe_options"):
            return None if self.considering("recipe_contractions") else ()
        return {
            graph for graph, cost in self._recipe_options.get(signature, ())
            if cost.break_even_calls <= self.expected_calls and cost.peak_extra_bytes <= self.workspace_bytes
        }

    def may_match_rows(self, graphs, x, candidates):
        """Reject only impossible edge counts before probing modules and layouts.

        A trace still needs the full reason. Node-only rewrites without a
        retained edge projection can transfer outside any measured range.
        A plausible row count never authorizes a selection.
        """
        if (graphs is None or self._trial is not None or _AUDIT.get() is not None
                or not hasattr(self, "_graph_records") or not x.ndim or type(x.shape[0]) is not int):
            return True
        if not self.keep_recipe and any(c.node_local and c.key["graph_id"] in graphs for c in candidates):
            return True
        rows = x.shape[0]
        for graph in graphs:
            below = above = False
            for _, key, _, _ in self._graph_records.get(graph, ()):
                shape = key.get("shape")
                if type(shape) is not list or not shape or type(shape[0]) is not int or shape[0] == rows:
                    return True
                if self.interpolate_edges:
                    below |= shape[0] < rows
                    above |= shape[0] > rows
                    if below and above:
                        return True
        return False

    def considering(self, rule, *, exact_input=None):
        """Skip impossible measurements before inspecting backend and gradient state.

        Supply an input only at sites requiring an exact shape match. A
        transferable recipe graph must still reach the full decision.
        """
        if _ENUMERATE.get():
            return True
        if self._trial is not None:
            return self._trial["rule"] == rule
        shape = list(exact_input.shape) if exact_input is not None and _AUDIT.get() is None else None
        return any(
            verified
            and cost.break_even_calls is not None
            and cost.break_even_calls <= self.expected_calls
            and cost.peak_extra_bytes <= self.workspace_bytes
            and w.get("rule") == rule
            and (shape is None or w.get("shape") == shape)
            for _, w, verified, cost in self.records
        )

    def decide(self, device, workload, workspace, *, node_local=False, edge_kernel=False):
        if workspace > self.workspace_bytes:
            return False, "workspace budget", None
        if _incomplete_key(workload):
            return False, "incomplete calibration key", None
        if self._trial is not None:
            return self._trial == workload, "calibration", None
        graph = workload.get("graph_id")
        indexed = isinstance(graph, str) and hasattr(self, "_graph_records")
        rejected = self._graph_rejections.get(graph, ()) if indexed else getattr(self, "rejections", ())
        for target_key, key, reason in rejected:
            if target_key == device and key == workload:
                return False, reason, None
        if not self.records:
            return False, "no measurements", None
        records = self._graph_records.get(graph, ()) if indexed else self.records
        matches = [r for r in records if r[0] == device and r[1] == workload]
        if not matches:
            here = device in self._targets if indexed else any(r[0] == device for r in self.records)
            if not here:
                return False, "target mismatch", None
            if node_local or (edge_kernel and self.interpolate_edges):
                key = _row_workload(workload)
                if key is not None:
                    return self._transfer(device, key, records, rejected, None if node_local else workload)
            return False, "unmeasured workload", None
        if len(matches) > 1:
            return False, "ambiguous measurements", None
        return self._admit(*matches[0][2:])

    def _transfer(self, device, key, records, rejected, destination):
        # Never cherry-pick a geometry. Every matching measurement must
        # survive independent confirmation, budgets and the search screen.
        for hardware, source, reason in rejected:
            if hardware == device and _row_workload(source) == key:
                return False, reason, None
        costs, paths = {}, {}
        for hardware, source, verified, cost in records:
            if hardware != device or _row_workload(source) != key:
                continue
            edges = source["shape"][0]
            if edges in costs:
                return False, "ambiguous measurements", None
            apply, reason, _ = self._admit(verified, cost)
            if not apply:
                return False, reason, cost
            if cost.adjusted_tail is None:
                return False, "unconfirmed node saving" if destination is None else "unconfirmed edge saving", cost
            costs[edges] = cost
            if "angular_degree" in key:
                paths[edges] = source["layout"][0][1]
        if not costs:
            return False, "unmeasured workload", None
        if destination is not None and not min(costs) < destination["shape"][0] < max(costs):
            return False, "outside measured edge range", None
        worst = min(costs.values(), key=lambda c: c.net(self.expected_calls))
        floor = min(c.saving_ms for c in costs.values()) if _AUDIT.get() is not None else None
        reason = "measured node saving" if destination is None else "between measured edge counts"
        if paths:
            # Both sparse input dimensions must lie between the SAME two
            # measurements. The dense N x K x K layout stays unchanged.
            if destination is None or len(paths) != 2 or not (
                paths[min(costs)] < destination["layout"][0][1] < paths[max(costs)]
            ):
                return False, "outside measured triplet range", None
            reason = "between measured edge and triplet counts"
        return True, reason, replace(worst, source_edges=tuple(sorted(costs)),
                                     source_triplets=tuple(sorted(paths.values())), warm_floor_ms=floor)

    def _admit(self, verified, cost):
        if not verified:
            return False, "validation failed", cost
        if cost.peak_extra_bytes > self.workspace_bytes:
            return False, "measured memory budget", cost
        if cost.saving_ms > 0 and cost.adjusted_tail is not None and cost.adjusted_tail > MAX_ADJUSTED_TAIL:
            return False, "inconclusive after graph search", cost
        if cost.break_even_calls is None:
            return False, "no consistent saving", cost
        if cost.break_even_calls > self.expected_calls:
            return False, "startup cost", cost
        return True, "measured saving", cost

    def choose(self, model, rule, x, *, workspace=0, traffic=0, flops=0, **features):
        """Keep cost features separate from semantic and backend guards."""
        return (
            self.select(model, rule, x, [(True, {}, workspace)], traffic=traffic, flops=flops, **features) is True
        )

    def select(self, model, rule, x, variants, *, traffic=0, flops=0, node_graphs=(), edge_kernels=(), **features):
        """Select one measured variant by net savings over the requested horizon.

        Each entry supplies a return value, workload fields and workspace.
        Never compose independent measurements into an unverified variant.
        """
        if not self.records and self._trial is None and not _ENUMERATE.get():
            return None
        hardware = target(x.device)
        inputs = _MODEL_INPUTS.get()
        if inputs is not None and inputs[0] is model:
            for name, value in inputs[1].items():
                features.setdefault(name, value)
        # A standalone plan can start from supplied intermediates. It never
        # has evidence for a complete potential receiving coordinates.
        features.setdefault("input_dtype", None)
        # A physical kernel may have been timed alongside different core
        # operations. Never transfer those timings between the two controls.
        if self.keep_recipe:
            features["keep_recipe"] = True
        if self.keep_projections:
            features["keep_projections"] = True
        # Presets such as E2Former and V2 can share a factory and runtime
        # architecture. Keep their calibration records with their own search.
        preset = getattr(model, "block_recipe", {}).get("preset")
        # Calibration validates a whole backward pass. Unfreezing an embedding
        # or readout changes that pass even if every rewritten block is fixed.
        parameter_grad = [p.requires_grad for p in model.parameters()]
        frozen = not any(parameter_grad)
        if not frozen:
            features["parameter_grad"] = parameter_grad
        base = dict(
            rule=rule,
            architecture=preset or getattr(model, "architecture", type(model).__name__),
            program=getattr(getattr(model, "layer_plan", None), "signature", None) or program_signature(model),
            frozen=frozen,
            training=model.training,
            test_mode=model.test_mode,
            grad=torch.is_grad_enabled(),
            requires_grad=x.requires_grad,
            dtype=str(x.dtype),
            shape=list(x.shape),
            stride=list(x.stride()),
            **features,
        )
        rows = _AUDIT.get()
        winner, best = None, (False, -math.inf)
        prices = [] if rows is not None else None
        selected = None
        for value, extra, workspace in variants:
            key = {**base, **extra}
            # This proof comes from the live compiler, never from the profile.
            node_local = key.get("graph_id") in node_graphs
            edge_kernel = key.get("graph_id") in edge_kernels
            apply, reason, cost = self.decide(hardware, key, workspace, node_local=node_local, edge_kernel=edge_kernel)
            entry = None
            if rows is not None:
                entry = dict(
                    target=hardware,
                    workload=key,
                    workspace_bytes=workspace,
                    traffic_bytes=traffic,
                    flops=flops,
                    selected=apply,
                    reason=reason,
                    break_even_calls=cost.break_even_calls if cost else None,
                )
                if rule == "recipe_contractions":
                    entry["node_local"] = node_local
                    if edge_kernel:
                        entry["edge_kernel"] = True
                if cost and cost.source_edges:
                    entry["source_edges"] = list(cost.source_edges)
                    if cost.source_triplets:
                        entry["source_triplets"] = list(cost.source_triplets)
                rows.append(entry)
            if apply:
                # An exact measurement outranks extrapolated savings.
                net = cost.net(self.expected_calls) if cost else 0.0
                score = (not (cost and cost.source_edges), net)
                if prices is not None and cost:
                    warm = cost.saving_ms if cost.warm_floor_ms is None else cost.warm_floor_ms
                    prices.append((entry, (score[0], warm), net))
                if score > best:
                    winner, best = value, score
                    selected, entry = entry, selected
                if entry is not None:
                    exact = best[0] and entry.get("source_edges")
                    entry.update(selected=False, reason="exact workload preferred" if exact else "another variant saves more")
        if prices is not None:
            _explain_startup(selected, prices, self.expected_calls)
        return winner
