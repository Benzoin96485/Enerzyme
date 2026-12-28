"""Compare a potential's source contracts with actual observations on specified graphs.

No model fitting, candidate generation, compiler search or implicit accuracy cutoffs.
"""

from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from sys import float_info

from ..certification import certify
from ..certification.api import _resolve
from ..certification.controls import _ACTIONS, _TRANSLATION, _check_pair, _gaps, _member_gaps, _pose, _probe
from ..certification.frames import frames
from ..certification.inputs import _real, _with_precision, edge_multiset_digest, embedding_inputs, molecular_graph, tensor_digest
from ..certification.report import _source_reasons
from .labels import graph_and_labels, label_arguments, model_targets, training_batch, units


# Keep the ordinary report short. An action-specific limit exposes just
# the requested entry from control_maxima as a metric.
_ACTION_METRICS = {f"{a}_{k}": (a, k) for a in (*_ACTIONS, "reimage") for k in ("E", "Fa", "stress")}
_REPEATED = {
    "fp64_dL": ("fp64_repeat_dL", "unstable_fp64_gradient"),
    "device_dL": ("device_repeat_dL", "unstable_reference_gradient"),
    **{f"fp64_{k}": (f"fp64_repeat_{k}", f"unstable_fp64_{k}") for k in ("E", "Fa", "stress")},
}
_POSE_LIMITS = tuple(prefix + field for prefix in ("fp64_", "fp64_repeat_") for field in ("E", "Fa", "stress"))
_WARMUP = 3
_LABEL_METRICS = {"energy_mae_per_atom": "E", "force_mae": "Fa", "stress_mae": "stress"}
_LIMITS = {
    "Labels": tuple(_LABEL_METRICS),
    "Fixed controls": ("symmetry_E", "symmetry_Fa", "symmetry_stress", "cutoff_flips"),
    "Repeatability": ("repeat_E", "repeat_Fa", "repeat_stress"),
    "FP64 control": _POSE_LIMITS,
    "Molecular pairs": ("batch_E", "batch_Fa", "batch_cross_Fa"),
    "--reference-device": ("device_E", "device_Fa", "device_stress"),
    "--mode train": ("repeat_dL", "device_dL", "fp64_dL", "fp64_repeat_dL", "reverse_edges_dL", "device_repeat_dL"),
    "--mode md": ("kernel_E", "kernel_Fa", "kernel_stress"),
    "--trajectory": ("contact_work", "contact_dF", "contact_dstress", "contact_unresolved"),
    "Directed swaps": ("swap_E", "swap_Fa", "swap_stress"),
    "--repeats": ("median_ms", "incremental_peak_mib"),
}
METRICS = tuple(name for group in _LIMITS.values() for name in group)
_LIMIT_NAMES = (*METRICS, *_ACTION_METRICS)
# Early reports kept only the final values of these reductions.
_LEGACY_REDUCTIONS = (*_LABEL_METRICS, "cutoff_flips", *_LIMITS["--reference-device"], *_LIMITS["--mode md"])


def _boundaries(report):
    """Keep the first witness and count repeats of each distinct cause."""
    rows = report["checks"]
    actions = {a["check"]: a for a in report["design"]["actions"] if "check" in a}
    groups = {}
    for i, row in enumerate(rows):
        if row["status"] == "guarded":
            continue
        key = tuple(row.get(k) for k in ("status", "graph", "cutoff", "reason", "block", "operation",
                                         "output", "role", "leg", "power"))
        if key not in groups:
            action = actions.get(i, {})
            groups[key] = dict(witness=row, count=0, action=action.get("action"), advice=action.get("advice"))
        groups[key]["count"] += 1
    candidate = report["design"]["candidate"]
    return dict(status=report["status"], scope=report["scope"], order=report["order"],
                source=report["source"], boundary_scope=report.get("boundary_scope"),
                source_limitation=report.get("source_limitation"), domains=report.get("domains", []),
                counts=dict(Counter(r["status"] for r in rows)),
                input_pair_consumers=report.get("input_pair_consumers", []),
                molecular_pair_outputs=report.get("molecular_pair_outputs", []),
                pair_energies=[r for r in rows if r.get("role") == "pair_energy"],
                input_contract=report["design"].get("input_contract"),
                issues=list(groups.values()), proposed_edits=candidate["edits"] if candidate else [],
                edit_effect={k: candidate[k] for k in ("changes_function", "requires_retraining", "applied")}
                if candidate else None)


class _CutoffMonitor:
    """Track edge membership at the first strict cutoff using the actual prepared inputs."""

    def __init__(self, model, prefix):
        from ..models.mp.recipe.contacts import _cutoff_dtype
        from ..models.mp.recipe.precision_report import _format

        self.distance, layer = prefix
        self.cutoff = float(layer.cutoff_sr)
        self.input_dtype = _format(model)[1]
        self.distance_dtype = _cutoff_dtype(model, self.input_dtype)
        self.totals = Counter()
        self.maximum = 0
        self.witness = None

    def start(self, index, graph):
        self.index, self.graph = index, graph
        self.reimage_flips = None
        return self

    def __call__(self, label, data):
        import torch

        if label not in ("identity", "rotation", "translation", "inversion", "reference_device", "reimage"):
            return

        def lengths(args):
            with torch.no_grad():
                return self.distance.get_output(
                    args["Ra"], args["idx_i"], args["idx_j"], args["offsets"]
                )["Dij"]

        dist = lengths(data).to(dtype=self.distance_dtype)
        if label == "identity":
            self.base = dist
            # Keep the supplied FP64 reference independent of both the
            # coordinate conversion and the optional post-geometry cast.
            label = "input_precision"
            previous = lengths(self.graph)
        else:
            previous = self.base
        # The comparison itself must use the execution dtype on each side.
        changed = (previous < self.cutoff).to(dist.device) != (dist < self.cutoff)
        count = int(changed.sum())
        if label == "reimage":
            # Report this independent control with its own E/F/stress witness.
            self.reimage_flips = count
            return
        self.totals[label] += count
        if count > self.maximum:
            self.maximum = count
            edge = int(changed.to(torch.int8).argmax())
            self.witness = dict(frame=self.index, action=label, directed_row=edge, count=count,
                                i=int(self.graph["idx_i"][edge]), j=int(self.graph["idx_j"][edge]),
                                before=float(previous[edge]), after=float(dist[edge]))

    def report(self):
        result = dict(cutoff=self.cutoff, directed_flips=dict(self.totals), witness=self.witness,
                      scope="first strict cutoff on the supplied candidates")
        if self.distance_dtype != self.input_dtype:
            result["distance_dtype"] = str(self.distance_dtype)
        return result


def _gradient_probe(model, graph, frame, scale):
    """Explain one conditional force path without a full Jacobian sweep."""
    from ..certification.api import _response

    probe = _response(model, graph, ("Fa",))
    result = dict(frame=frame, status=probe.status,
                  scope="Omitted terms on one CPU FP64 source branch in reported force units")
    if probe.status == "diagnostic":
        check = probe.checks["Fa"]
        result.update(omitted_Fa=scale * check["gap"], sites=check["sites"], held_poles=check["held_poles"],
                      kinds=sorted({site["kind"] for site in probe.evidence["sites"]}))
    else:
        result["reason"] = probe.evidence["reason"]
    return result


def _comparison_gap(row):
    return row["value"] if "value" in row else row["worst"]["error"]


def _swap_coverage(row):
    """All observed rank changes were either measured or explicitly excluded."""
    counts = tuple(row.get(key) for key in ("replacements", "examined", "probed", "excluded"))
    if any(type(n) is not int or n < 0 for n in counts):
        return False
    replacements, examined, probed, excluded = counts
    return probed > 0 and replacements == examined == probed + excluded


def _check_predictions(high, rounded, calls, fields, index, scale):
    """Check both identity calls on this frame and keep the first FP64 force for replay."""
    import torch

    from ..models.mp.recipe.precision_report import _format, _prepare

    def evaluate():
        args = _prepare(rounded, *_format(high), None)
        return _pose(high, args, torch.eye(3, dtype=torch.double), stress="stress" in fields, require_double=True)

    rows = {}
    reference = evaluate()
    for name, run, values in (("fp64_", 0, calls[0]), ("fp64_", 1, calls[1]), ("fp64_repeat_", 1, evaluate())):
        for field, x, y, (member, gap) in zip(fields, values, reference, _member_gaps(values, reference), strict=True):
            key = name + field
            value = gap * scale
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite {key} comparison on frame {index}.")
            if key not in rows or value > rows[key]["value"]:
                delta = (x - y).flatten()
                # Keep the signed component in the member that set the budget metric.
                start, width = (0, delta.numel()) if member is None else (member * x[0].numel(), x[0].numel())
                component = start + int(delta[start:start + width].abs().argmax())
                rows[key] = dict(value=value, frame=index, repetition=run,
                                 shape=list(x.shape), index=component, difference=float(delta[component]) * scale)
                if member is not None and len(x) > 1:
                    rows[key]["member"] = member
    return reference[1], rows


def _explain_force(model, high, witness, scale, *, stress):
    """Separate input rounding from execution on one observed force pair."""
    import torch

    from ..models.mp.recipe.precision_report import _fixed_execution, _format, _prepare

    fmt, wide = _format(model), _format(high)

    def evaluate(graph, q, rounded_force=None):
        original = _prepare(graph, *wide, q)
        rounded = _prepare(_prepare(graph, *fmt, q), *wide, None)
        # The same graph supplies all discrete inputs. Compare every
        # floating operand, including cell, offsets and signed zeros.
        same = all(x.stride() == rounded[k].stride() and x.view(torch.int64).equal(rounded[k].view(torch.int64))
                   for k, x in original.items() if torch.is_tensor(x) and x.is_floating_point())
        if rounded_force is None:
            rounded_force = _pose(high, rounded, q, stress=stress, require_double=True)[1]
        raw_force = rounded_force if same else _pose(high, original, q, stress=stress, require_double=True)[1]
        return raw_force, rounded_force

    with _fixed_execution(wide, models=(high,)):
        base, rounded_base = evaluate(witness["base"], torch.eye(3, dtype=torch.double), witness["rounded_force"])
        other, rounded_other = evaluate(witness["transformed"], witness["q"])
    if (inverse := witness["inverse"]) is not None:
        other, rounded_other = other[:, inverse], rounded_other[:, inverse]
    unrounded, rounded = other - base, rounded_other - rounded_base
    observed = witness["residual"]
    if observed.shape != unrounded.shape or observed.shape != rounded.shape:
        raise ValueError("The FP64 control changed the force layout.")
    # Rounded norms can tie even when the budget distinguished two members.
    member = witness["member"]

    def norm(v):
        value = float(v[member].norm()) * scale
        if not math.isfinite(value):
            raise ValueError("Nonfinite value in FP64 force replay.")
        return value

    return dict(frame=witness["frame"], action=witness["action"], member=member, observed=witness["rank"][0] * scale,
                promoted=norm(unrounded), input_rounding=norm(rounded - unrounded),
                execution=norm(observed - rounded),
                scope="One force pair with stored coefficients. Vector contributions can cancel.")


def _samples(model, stream, symmetry, scale, shift, initialized, repeats, mode, reference_device, proof,
             compare_fp64, observables, loss_weights, check_batch, train_batch_size, policy_graphs, coverage, limits, translation):
    """One tensor and RNG integrity check for the entire stream of observations."""
    import torch

    from ..models.mp.calibration import _copy_model
    from ..models.mp.recipe.precision_report import _fixed_execution, _format, _parameter_format, _promoted

    reference = None
    # Mixed policies retain FP64 inputs even when the network runs in FP32.
    if compare_fp64 and _parameter_format(model)[1] != torch.float32:
        raise ValueError("Use --compare-fp64 for an FP32 model, including mixed policies with FP64 inputs.")
    # Use the same private module and dispatch for observations and timing.
    # Training timings still need a fresh copy per graph for mutable statistics.
    if mode in ("frozen", "md"):
        model.requires_grad_(False)
    if reference_device is not None:
        target = torch.device(reference_device)
        if target.type not in ("cpu", "cuda"):
            raise ValueError("Use a CPU or CUDA reference device.")
        from ..models.mp.precision_tables import _pin_lookups

        reference = _copy_model(model).to(target)
        _pin_lookups(reference, model)
    models = (model,) if reference is None else (model, reference)
    with torch.enable_grad(), _fixed_execution(*map(_format, models), models=models) as digests:
        if len(set(digests)) != 1:
            raise ValueError("Device transfer changed model parameters or effective coefficient tables.")
        # A final digest alone misses a parameter modified and restored in place.
        versions = [(t, t._version) for m in models for t in (*m.parameters(), *m.buffers()) if not t.is_inference()]
        witness = {} if compare_fp64 else None
        high = _promoted(model)[0] if compare_fp64 else None
        if high is not None:
            versions.extend((t, t._version) for t in (*high.parameters(), *high.buffers()) if not t.is_inference())
        with _fixed_execution(_format(high), models=(high,)) if high is not None else nullcontext():
            report = _observe(model, stream, symmetry, scale, shift, initialized, repeats, mode,
                              reference, proof, witness, observables, loss_weights, check_batch, high,
                              train_batch_size, policy_graphs, coverage, limits, translation)
        if witness is not None and "prediction_failure" not in report:
            report["fp64_control"] = _explain_force(model, high, witness, scale, stress="stress" in observables)
        if any(t._version != version for t, version in versions):
            raise ValueError("Model tensors were mutated during assessment.")
        return report


def _complete_pairs(graph):
    """Check only user-supplied graphs whose completeness is otherwise unknown."""
    import torch

    n = len(graph["Za"])
    i, j = graph["idx_i"], graph["idx_j"]
    return (len(i) == n * (n - 1) and not graph["offsets"].any() and not (i == j).any()
            and torch.unique(i * n + j).numel() == len(i))


def _input_radius(model, graph_radius, max_neighbors, dataset):
    """Check list coverage and expose any externally truncated interaction."""
    external = None
    if graph_radius is not None:
        if type(graph_radius) not in (int, float) or not 0 < graph_radius < math.inf or max_neighbors is not None:
            raise ValueError("Use a finite positive graph_radius for an uncapped list.")
        if getattr(getattr(model, "requires", None), "edge_set", None) == "lr":
            external = graph_radius
        else:
            from ..models.mp.fusion import coverage_range
            from ..models.mp.recipe.continuity import input_pair_consumers

            prefix = coverage_range(model)
            if input_pair_consumers(model):
                external = graph_radius
            if not prefix or graph_radius < prefix[1].cutoff_sr or dataset is None and external is None:
                raise ValueError("For a short-range model, use a dataset and graph_radius covering its first cutoff.")
    return external


def _pair_scope(model, boundary, graph_radius):
    """The declared graph and every direct reader of input pairs, independent of fusion."""
    from ..models.layers.reduce import EdgeEnergyReduceLayer
    from ..models.mp.fusion import _active

    rows = boundary["checks"]
    readers = boundary.get("input_pair_consumers", ())
    radii = [r.get("radius") for r in readers]
    known = [float(r) for r in radii if r is not None and 0 < r < math.inf]
    unknown = len(known) != len(readers) or any(r.get("requires") for r in readers)
    # A standalone multipole reduction masks zero displacements. Do not
    # generalize this to Ewald real-space terms or local message passing.
    field_only = (bool(rows) and len(readers) == 1 and readers[0]["layer"] == "multipole_field"
                  and all(row.get("operation") == "multipole_field" for row in rows))
    short = any(row["graph"] == "short" and row.get("role") == "pair_energy" for row in rows)
    edges = [m for m in getattr(model, "post_sequence", ()) if type(m) is EdgeEnergyReduceLayer and _active(model, m)]
    atomic = (not edges and not readers and not any(row.get("max_neighbors") for row in rows)
              and getattr(getattr(model, "requires", None), "edge_set", None) == "sr")
    return dict(external=graph_radius, radius=max(known, default=0.), unknown=unknown, atomic=atomic,
                symmetric=short or any(m.pair_symmetry for m in edges), field_only=field_only)


def _pair_issue(graph, prefix, *, external, radius, unknown, atomic, symmetric, field_only):
    """Keep a missing physical neighbour distinct from an unproved support radius."""
    import numpy as np
    from ..data.neighbor_list import cutoff_neighbor_list

    if external is not None and external < radius:
        return dict(cutoff=radius, reason=f"graph_radius {external} truncates an input pair term")
    if external is not None and not unknown:
        return
    cell = graph.get("cell")
    pbc = graph["pbc"].numpy() if cell is not None else False
    images = bool(graph["offsets"].any())
    periodic = np.any(pbc) or images
    if images and cell is None:
        return dict(cutoff=None, reason="image offsets without a cell")
    if periodic and unknown:
        return dict(cutoff=None, reason="unknown periodic pair support or direction")
    if external is not None:
        return
    molecular = not (symmetric or periodic or radius)
    if molecular and (not atomic or _complete_pairs(graph)):
        return
    if not prefix:
        return dict(cutoff=None, reason="unknown short-range graph")
    cutoff = radius if field_only else max(radius, float(prefix[1].cutoff_sr))
    if molecular:
        # Count strictly interior neighbors before materializing a possibly
        # dense list. Leave cutoff ties and the actual verdict to active().
        from scipy.spatial import cKDTree

        tree = cKDTree(graph["Ra"].numpy())
        interior = cutoff * (1 - 8 * np.finfo(float).eps)
        if tree.count_neighbors(tree, interior) - tree.n > len(graph["idx_i"]):
            return dict(cutoff=cutoff, reason="too few directed neighbors inside the short-range cutoff")
    x, i, j, offsets = (graph[k].numpy() for k in ("Ra", "idx_i", "idx_j", "offsets"))

    def active(i, j, shifts):
        # Ignore skin and rows at a strict cutoff, but retain self images.
        r2 = np.square(x[j] - x[i] + shifts).sum(axis=1)
        keep = (r2 > 0) & (r2 < cutoff * cutoff) if field_only else np.sqrt(r2) < cutoff
        rows = np.column_stack((i[keep], j[keep], shifts[keep]))
        return rows[np.lexsort(rows.T)]

    lattice = cell.numpy().reshape(3, 3) if cell is not None else None
    expected = active(*cutoff_neighbor_list(x, cutoff, lattice, pbc))
    supplied = active(i, j, offsets)
    if np.array_equal(supplied, expected):
        return
    if np.any(pbc) and len(supplied) == len(expected):
        # A representative change adds two lattice shifts. On a skew cell
        # that can round differently from constructing their sum directly.
        # Only rebuild active shifts within FP64 arithmetic error. Membership,
        # multiplicity, measured coordinates and input digests stay exact.
        shifts = supplied[:, 2:]
        units = np.zeros_like(shifts)
        units[:, pbc] = np.rint(shifts @ np.linalg.pinv(lattice[pbc]))
        rebuilt = units @ lattice
        extent = (np.abs(units) + pbc) @ np.abs(lattice)
        error = 8 * np.finfo(float).eps * np.minimum(extent, cutoff)
        if np.all(np.abs(shifts - rebuilt) <= error):
            shifts[:] = rebuilt
            if np.array_equal(supplied[np.lexsort(supplied.T)], expected):
                return
    return dict(cutoff=cutoff, reason="missing, repeated or mismatched directed neighbors")


def _coverage_cell(sample):
    """E/F-only input metadata for supplied rows. Never feed it to a molecular model."""
    import torch

    if not {"idx_i", "idx_j", "offsets"} <= sample.keys():
        raise ValueError("A cell needs graph_radius or explicit edges with Cartesian offsets.")
    cell = _real(sample.pop("cell"), "cell")
    pbc = torch.as_tensor(sample.pop("pbc", True), device="cpu")
    if cell.shape not in ((3, 3), (1, 3, 3)):
        raise ValueError("Expected a (3, 3) cell.")
    if (pbc.shape not in ((), (3,)) or pbc.is_floating_point() or pbc.is_complex()
            or not ((pbc == 0) | (pbc == 1)).all()):
        raise ValueError("Expected boolean pbc flags.")
    return dict(cell=cell.reshape(3, 3), pbc=pbc.bool().expand(3).contiguous())


def _control_stream(stream, selected):
    """Keep label coverage independent of the budget for deployment checks."""
    pending = None if selected is None else set(selected)
    for index, frame in stream:
        check = pending is None or index in pending
        if pending is not None:
            pending.discard(index)
        yield index, frame, check
    if pending:
        raise ValueError("All control_indices must occur among the selected dataset frames.")


def _record_controls(maxima, controls, index, scale, force):
    # Keep a separate witness for each action. A large inversion error
    # should not conceal a permutation problem or identical-input noise.
    # Norms are context, never a divisor or a replacement for the budget.
    size = force.shape[1]
    reference = force.flatten(1).norm(dim=1).max().item() * scale
    if not math.isfinite(reference):
        raise ValueError(f"Nonfinite reference force norm at frame {index}.")
    for action, fields in controls["errors"].items():
        worst = maxima.setdefault(action, {})
        for field, value in fields.items():
            if field not in worst or value * scale > worst[field]["value"]:
                worst[field] = dict(frame=index, value=value * scale)
                if action == "translation":
                    worst[field]["relative_input_max"] = controls["relative_input_max"]
                if action == "reimage":
                    worst[field].update(controls["reimage"])
                if action == "rotation":
                    worst[field]["poses"] = controls["poses"]
                if action == "shuffle_atoms" and "shuffle_shift" in controls:
                    worst[field]["shuffle_shift"] = controls["shuffle_shift"]
                if field == "Fa":
                    worst[field].update(atoms=size, reference_norm=reference)


def _periodic_graph(raw):
    """Attach an explicit 3D cell to a graph with known Cartesian offsets."""
    import torch

    from ..models.mp.stress import _validate_stress_batch

    if raw.get("cell") is None or not {"idx_i", "idx_j", "offsets"} <= raw.keys():
        raise ValueError("Stress needs a cell and --graph-radius or explicit edges with Cartesian offsets.")
    cell = _real(raw.pop("cell"), "cell")
    pbc = torch.as_tensor(raw.pop("pbc", True), device="cpu")
    if pbc.shape not in ((), (3,)) or not (pbc == 1).all():
        raise ValueError("Stress requires a fully periodic cell.")
    graph = molecular_graph(raw)
    graph.update(cell=cell, pbc=torch.ones(3, dtype=torch.bool))
    _validate_stress_batch(graph)
    return graph


def _mode_dependent_fields(model):
    """Find optional layers that can freeze a different lazy input schema on the first eval."""
    from ..models.layers.reduce import EnergyReduceLayer
    from ..models.layers.gather_embedding import GatherAtomEmbedding

    optional = set()
    for layer in (*getattr(model, "pre_sequence", ()), *getattr(model, "post_sequence", ())):
        if ((getattr(layer, "test_only", False) and not getattr(model, "test_mode", False))
                or (getattr(layer, "test_exclude", False) and getattr(model, "test_mode", False))):
            continue
        if isinstance(layer, (EnergyReduceLayer, GatherAtomEmbedding)):
            changed = layer.get_relevant_input_fields(optional)
            if changed:
                return sorted(changed)
        if bool(getattr(layer, "train_only", False)) != bool(getattr(layer, "eval_only", False)):
            optional.update(layer._name_mapping[k] for k in layer._output_fields)
    return []


def _observe(model, stream, symmetry, scale, shift, initialized, repeats, mode, reference, proof, witness,
             observables, loss_weights, check_batch, high, train_batch_size, policy_graphs, coverage, limits, translation):
    import torch

    from ..models.mp.precision_identity import numerical_target
    from ..models.mp.fusion import coverage_range
    from ..models.mp.recipe.precision_report import MutableExecution, NonfinitePrediction, _dtypes, _format, _prepare
    from ..models.mp.recipe.symmetry import GROUPS
    from ..models.mp.recipe.contacts import requires_cell
    from ..models.mp.calibration import DisconnectedLoss
    from .benchmark import NonfiniteTraining, _benchmark_copy, _compare_training_gradients, _loss_signals, _measure

    from ..models.mp.nn.md_kernels import md_inference_kernels

    device, dtype = _format(model)
    maxima, pose_gaps, timings = {}, {}, []
    unresolved_translation = 0
    skipped_permutations = Counter()
    actions = GROUPS[symmetry] + ("permutation",)
    if any(k.startswith("reimage_") for k in limits):
        actions += ("reimage",)
    reimaged = 0
    errors = dict.fromkeys(observables, 0.)
    n, atoms, count = 0, 0, 0
    inputs, edge_sets, targets = sha256(), sha256(), sha256()
    ordered, multisets, casts, views = policy_graphs or ({}, {}, {}, {})
    matches = dict.fromkeys(ordered, 0)
    reordered = dict.fromkeys(multisets, 0)
    input_matches = dict.fromkeys((split for group in casts.values() for split in group), 0)
    fields = None
    worst_device, worst_labels, worst_kernel = {}, {}, {}
    precision = {}
    pending = []
    gradients = {} if mode == "train" else None
    gradient_issue = {}
    changed = _mode_dependent_fields(model) if mode == "train" else []
    if changed:
        # The first forward binds lazy inputs. Copies of this eval model
        # would time a different training program and can drop a loss term.
        gradient_issue = dict(reason="Training and eval expose different inputs to a lazy reduction.",
                         fields=changed)
    signals = {}
    ref = _format(reference) if reference is not None else None
    prefix = coverage_range(model)
    monitor = _CutoffMonitor(model, prefix) if prefix else None
    needs_cell, incomplete = requires_cell(model), None
    stress = "stress" in observables
    build = _periodic_graph if stress else molecular_graph
    if mode == "md" and coverage["external"] is not None and not stress:
        # Match the ASE cutoff inputs, including the empty nonperiodic box.
        # A lattice in the model inputs does not request a strain derivative.
        from functools import partial
        from .calibration import _radius_input

        build = partial(_radius_input, md=True)
    cells = short_issue = None
    probe = failure = None
    previous = previous_digest = None
    batch_check = dict(pairs=0)
    checked, checked_pairs, nonzero, cyclic_shuffles = 0, 0, 0, 0
    eye = torch.eye(3, dtype=torch.double)

    stable, drift = {}, set()

    def collect(maxima, rows):
        # Keep the raw maxima for diagnosis. Qualify each direct comparison
        # using repeats of that same pose or collated training step.
        for key, row in rows.items():
            if key not in maxima or _comparison_gap(row) > _comparison_gap(maxima[key]):
                maxima[key] = row
            if key not in _REPEATED or (key not in limits and not key.endswith("_dL")):
                continue
            repeat, _ = _REPEATED[key]
            cap = 1.e-8 if key == "fp64_dL" else math.inf
            bound = min(cap, limits.get(key, math.inf), limits.get(repeat, math.inf))
            if repeat not in rows:
                continue
            if _comparison_gap(rows[repeat]) > bound:
                drift.add(key)
            elif key not in stable or _comparison_gap(row) > _comparison_gap(stable[key]):
                stable[key] = row

    def compare_pose(net, fmt, label, worst):
        args = _prepare(graph, *fmt, eye)
        if monitor:
            monitor("reference_" + label, args)
        other = _pose(net, args, eye, stress=stress)
        for field, first, second in zip(observables, _gaps(predictions, other), _gaps(repeated, other), strict=True):
            name = label + "_" + field
            if not math.isfinite(first) or not math.isfinite(second):
                raise ValueError(f"Non-finite {label} difference.")
            pair = [first * scale, second * scale]
            if name not in pose_gaps or max(pair) > max(pose_gaps[name]):
                pose_gaps[name] = pair
                worst[name] = index

    scalars = embedding_inputs(model)
    for index, sample, check in stream:
        if not isinstance(sample, dict):
            raise ValueError("Provide graph mappings with Ra and Za and optional E and Fa labels.")
        has_cell = "cell" in sample
        box = {}
        if "cell" in sample and build is molecular_graph and not needs_cell:
            sample = dict(sample)
            box = _coverage_cell(sample)
            if cells is None:
                cells = sha256()
            cells.update(f"{index}/{tensor_digest(box.items())}".encode())
        graph, labels = graph_and_labels(sample, observables, index, build, needs_cell=needs_cell, scalars=scalars)
        if "idx_i" in sample:
            supplied = {**graph, **box} if box else graph
            if (coverage["unknown"] and coverage["external"] is None and incomplete is None
                    and not ("pbc" in supplied and supplied["pbc"].any()) and not _complete_pairs(graph)):
                incomplete = index
            if short_issue is None and (issue := _pair_issue(supplied, prefix, **coverage)):
                short_issue = dict(frame=index, **issue)
        size = len(graph["Za"])
        if fields is None:
            fields = sorted(labels)
        if fields != sorted(labels):
            raise ValueError("Provide the same labels for every selected frame.")
        terms = model_targets(labels, loss_weights, scale, shift, index)
        inputs.update(f"{index}/".encode())
        digest = tensor_digest((k, v) for k, v in graph.items() if torch.is_tensor(v))
        inputs.update(digest.encode())
        # Libraries can enumerate the same directed images differently.
        # Keep the ordered identity for pairing and kernel selection.
        unordered = edge_multiset_digest(graph)
        edge_sets.update(f"{index}/{unordered}".encode())
        for kind, splits in views.items():
            candidate = _calibration_view(graph, box, has_cell, kind)
            exact = digest if candidate is graph else tensor_digest(
                (k, v) for k, v in candidate.items() if torch.is_tensor(v))
            multiset = None
            if multisets:
                multiset = unordered if candidate is graph else edge_multiset_digest(candidate)
            by_dtype = {dt: edge_multiset_digest(candidate, input_dtype=dt) for dt in casts}
            for split in splits:
                if exact in ordered[split]:
                    matches[split] += 1
                elif multiset in multisets.get(split, ()):
                    reordered[split] += 1
                elif any(key in casts[dt].get(split, ()) for dt, key in by_dtype.items()):
                    input_matches[split] += 1
        targets.update(tensor_digest(labels.items()).encode())
        count += len(graph["idx_i"])
        atoms += size
        n += 1
        # Finish validating and identifying the selected dataset after a bad
        # prediction, without measuring a faster, truncated workload.
        if failure is not None:
            continue
        if check and not checked and proof.evidence.get("gradient_consistency") == "conditional":
            from ..models.mp.recipe.symmetry import _source_view

            view = _source_view(model) if "layer_transfers" in proof.checks.get("rewrites", {}) else model
            probe = _gradient_probe(view, graph, index, scale)
        try:
            if check:
                controls, predictions, repeated = _probe(
                    model, graph, actions, seed=(419 + index) % 2**32,
                    rotate=True, fields=observables, monitor=monitor.start(index, graph) if monitor else None,
                    witness=witness, translation=translation,
                )
            else:
                predictions = _pose(model, _prepare(graph, device, dtype, eye), eye, stress=stress)
        except NonfinitePrediction as exc:
            failure = dict(frame=index, graph_sha256=digest, completed_frames=n - 1, **exc.witness)
            timings.clear()
            continue
        if check:
            if witness is not None:
                rounded = _prepare(graph, device, dtype, eye)
                reference_force, frame = _check_predictions(
                    high, rounded, (predictions, repeated), observables, index, scale
                )
                collect(precision, frame)
                if witness["base"] is graph:
                    witness.update(frame=index, rounded_force=reference_force)
            force = predictions[1]
            if "reimage" in controls and monitor and monitor.reimage_flips is not None:
                controls["reimage"]["directed_flips"] = monitor.reimage_flips
            _record_controls(maxima, controls, index, scale, force)
            unresolved_translation += controls["unresolved_translation"]
            cyclic_shuffles += "shuffle_shift" in controls
            skipped_permutations.update(controls.get("skipped_permutations", ()))
            reimaged += "reimage" in controls
            nonzero += int(force.any())
            checked += 1
            checked_pairs += len(graph["idx_i"])
            if check_batch:
                current = index, graph, predictions
                if previous is not None:
                    try:
                        _check_pair(model, (device, dtype), previous, current, scale, batch_check)
                    except NonfinitePrediction as exc:
                        failed = digest if exc.witness["frame"] == index else previous_digest
                        failure = dict(graph_sha256=failed, completed_frames=n - 1, **exc.witness)
                        timings.clear()
                        continue
                previous, previous_digest = current, digest
        if check and ref is not None:
            compare_pose(reference, ref, "device", worst_device)
        # Rotation and label checks are per graph. Only the force-loss
        # backward and its timer run on the requested batches of controls.
        step = check
        ids, inputs_step = dict(frame=index), graph
        if check and train_batch_size > 1:
            pending.append((index, graph, terms))
            step = len(pending) == train_batch_size
            if step:
                ids, inputs_step, terms = training_batch(pending, scalars=scalars)
                pending.clear()
        time_step = step and repeats and not changed and "failure" not in gradient_issue
        if step and not changed and gradients is not None and "failure" not in gradient_issue:
            try:
                comparisons, gaps = _compare_training_gradients(
                    model, reference, inputs_step, repeats, terms, high=high, limits=limits
                )
                collect(gradients, {k: dict(**ids, **row) for k, row in comparisons.items()})
                if gaps and not gradient_issue:
                    gradient_issue = dict(**ids, reason=" ".join(f"{k} — {v}" for k, v in gaps.items()))
                _loss_signals(model, inputs_step, terms, signals, ids)
            except NonfiniteTraining as exc:
                gradient_issue = dict(**ids, failure=exc.witness)
                timings.clear()
                time_step = False
            except (DisconnectedLoss, MutableExecution) as exc:
                # Missing evidence on one frame must not erase or preclude
                # a counterexample on another. Report the first gap.
                if not gradient_issue:
                    gradient_issue = dict(**ids, reason=str(exc))
                if isinstance(exc, DisconnectedLoss):
                    time_step = False
        if check and mode == "md":
            with md_inference_kernels(False):
                compare_pose(model, (device, dtype), "kernel", worst_kernel)
        energy, force = predictions[:2]
        for key, y in labels.items():
            if not initialized:
                if energy.numel() != 1:
                    raise ValueError("Label errors require one energy and force prediction per graph.")
                if key == "E":
                    # Form the physical residual before dividing by the
                    # atom count. A large offset can erase a small prediction.
                    difference = math.fsum((shift, -float(y), float(energy[0]) * scale))
                    residual = energy.new_tensor([difference / size])
                else:
                    value = (force[0] if key == "Fa" else predictions[2]) * scale
                    residual = (value - y).flatten()
                errors[key] += float(residual.abs().sum())
                k = int(residual.abs().argmax())
                if key not in worst_labels or abs(float(residual[k])) > abs(worst_labels[key]["error"]):
                    worst_labels[key] = dict(frame=index, error=float(residual[k]))
                    if key == "Fa":
                        worst_labels[key].update(atom=k // 3, axis="xyz"[k % 3])
                    elif key == "stress":
                        worst_labels[key].update(component="xyz"[k // 3] + "xyz"[k % 3])
        if time_step:
            if mode == "md":
                # Measure both configurations on this exact graph. Alternate
                # the first arm to distribute warm-cache effects across frames.
                rows = {}
                for enabled in ((False, True) if checked % 2 else (True, False)):
                    with md_inference_kernels(enabled):
                        rows[enabled] = _measure(
                            model, graph, "frozen", repeats, _WARMUP, compact=True, stress=stress
                        )
                timings.append(dict(frame=index, **rows[True], disabled=rows[False]))
            else:
                net = _benchmark_copy(model, mode) if mode == "train" else model
                try:
                    measured = _measure(net, inputs_step, mode, repeats, _WARMUP, compact=True,
                                        terms=terms, stress=stress)
                    timings.append(dict(**ids, **measured))
                except NonfiniteTraining as exc:
                    gradient_issue = dict(**ids, failure=dict(exc.witness, phase="timing"))
                    timings.clear()
                except (DisconnectedLoss, MutableExecution) as exc:
                    if mode != "train":
                        raise
                    if not gradient_issue:
                        gradient_issue = dict(**ids, reason=str(exc))
                finally:
                    del net
    if pending and failure is None:
        raise ValueError("Select a whole number of training batches among the control frames.")
    if not n:
        raise ValueError("Select at least one graph.")
    result = dict(mode=mode, frames=n, atoms=atoms, directed_pairs=count, graphs_sha256=inputs.hexdigest(),
                  graph_multisets_sha256=edge_sets.hexdigest(),
                  frozen=not any(p.requires_grad for p in model.parameters()),
                  labels=fields, labels_sha256=targets.hexdigest() if fields else None,
                  label_errors="untrained" if initialized else "measured" if fields else "unavailable",
                  nonzero_force_controls=nonzero,
                  control_maxima=maxima, checked_frames=checked, translation=translation,
                  target=numerical_target(device), **_dtypes(model, (device, dtype)))
    if failure is not None:
        result.update(prediction_failure=failure, label_errors="incomplete")
    elif not initialized and fields:
        result["label_absolute_sums"] = {k: errors[k] for k in fields}
    if unresolved_translation:
        result["unresolved_translation"] = unresolved_translation
    if "reimage" in actions:
        result["reimage_frames"] = reimaged
    # With the same ordered inputs and seeds, older reports differ only
    # when at least one draw repeated the identity or reverse order.
    if cyclic_shuffles:
        result["cyclic_shuffles"] = cyclic_shuffles
    if skipped_permutations:
        result["skipped_permutations"] = dict(skipped_permutations)
    if policy_graphs is not None:
        result["policy_graph_matches"] = matches
        if multisets:
            result["policy_reordered_graph_matches"] = reordered
        if input_matches:
            result["policy_input_graph_matches"] = input_matches
    if mode in ("eval", "train"):
        names = sorted(k for k, p in model.named_parameters() if p.requires_grad)
        result["trainable_parameters_sha256"] = sha256(json.dumps(names).encode()).hexdigest()
    if check_batch:
        if failure is not None:
            batch_check["reason"] = "Incomplete predictions."
        elif checked < 2:
            batch_check["reason"] = "Select at least two control frames."
        result["batch_check"] = batch_check
    if mode == "train":
        result["training_objective"] = "supervised" if loss_weights else "zero_target"
    if loss_weights:
        result["training_loss"] = dict(mean_square=loss_weights, scale=scale, shift=shift)
    if cells is not None:
        result["periodic_cells_sha256"] = cells.hexdigest()
    if incomplete is not None:
        result["first_noncomplete_graph"] = incomplete
    if short_issue is not None:
        result["short_pair_issue"] = short_issue
    if probe is not None:
        result["gradient_probe"] = probe
    if checked_pairs:
        # Distinguish a model without a strict cutoff monitor from missing evidence.
        result["neighborhood"] = monitor.report() if monitor else None
    if precision:
        result["fp64_predictions"] = precision
    if drift:
        result["partial_references"] = {key: stable.get(key) for key in sorted(drift)}
    if worst_labels:
        result["label_witnesses"] = worst_labels
    if ref is not None or mode == "md":
        result["target_pose_calls"] = 2
        result["pose_gaps"] = pose_gaps
    if ref is not None:
        result["reference_target"] = numerical_target(ref[0])
        # Tensor devices resolve aliases such as cpu:0 and the current CUDA index.
        result["same_device"] = device == ref[0]
        result["device_witnesses"] = worst_device
    if gradients is not None:
        result["training_gradients"] = {**gradient_issue, **gradients}
        if gradients:
            result["training_gradients"]["repetitions"] = max(2, repeats)
        if signals:
            result["loss_signals"] = signals
    if mode == "md":
        result["kernel_witnesses"] = worst_kernel
        result["kernel_dispatch"] = "untraced"
    if train_batch_size > 1:
        result["train_batch_size"] = train_batch_size
    if timings and len(timings) * train_batch_size == checked:
        result["timing"] = dict(mode=mode, warmup=_WARMUP, repeats=repeats, graphs=timings)
        if mode == "md":
            ratios = (row["disabled"]["median_ms"] / row["median_ms"] for row in timings)
            result["timing"]["median_speedup"] = median(ratios)
    return result


def _contacts(model, trajectory, cutoff, scale, max_probes, external, stress, max_neighbors, splits):
    from ..models.mp.recipe.contacts import _calibrate_file
    from ..models.mp.precision_identity import numerical_target
    from ..models.mp.recipe.precision_report import _format

    # Trajectory probes use neighboring rows in file order, independently
    # of any sparse frame selection for labels or device controls.
    source_ids = {} if splits else None
    result = _calibrate_file(model, trajectory, cutoff=cutoff, energy_scale=scale, suggest=True, source_ids=source_ids,
                             max_probes=max_probes, external_cutoff=external, stress=stress, max_neighbors=max_neighbors)
    observations = result.pop("swaps" if max_neighbors is not None else "calibration")
    if splits:
        observations["fit_id_matches"] = _split_matches(splits, source_ids, None, True)
    observations.update(target=numerical_target(_format(model)[0]), dtype="torch.float64")
    with Path(trajectory).open("rb") as stream:
        checksum = sha256()
        for block in iter(lambda: stream.read(1024**2), b""):
            checksum.update(block)
    observations["trajectory_sha256"] = checksum.hexdigest()
    if max_neighbors is not None:
        return result, observations
    measurements = observations.pop("measurements")
    for key in ("checks", "balance", "above_tolerance", "energy_tolerance", "force_tolerance"):
        observations.pop(key)
    isolated = [row for row in measurements if row["probes"][-1]["isolated"]]
    for row in isolated:
        if "group" in row:
            row["group_size"] = len(row["group"])
            row["group"] = row["group"][:8]
    if isolated:
        worst = max(isolated, key=lambda row: row["resolution"]["max_jump"])
        observations["worst_work"] = worst
        observations["worst_dF"] = max(isolated, key=lambda row: row["resolution"]["max_dF"])
        if "max_dstress" in isolated[0]["probes"][-1]:
            observations["worst_dstress"] = max(isolated, key=lambda row: row["resolution"]["max_dstress"])
    return result, observations


def _split_matches(splits, source_ids, indices, all_frames):
    """Compare explicit IDs only. File row numbers have no meaning across data subsets."""
    if "index" not in source_ids:
        return {}
    import numpy as np

    ids = source_ids["index"]
    if not all_frames:
        ids = ids[indices if indices is not None else [0]]
    return {key: int(np.isin(ids, stored.numpy()).sum()) for key, stored in splits.items()}


def _calibration_view(graph, box, has_cell, kind):
    """Recreate only the cell fields of a calibration input, without touching model inputs."""
    import torch

    # Rotation selection accepts molecular graphs. MD can add an empty
    # ASE box even for a molecule that supplied no lattice or PBC flags.
    if kind == "none" or (not has_cell and kind != "md"):
        if "cell" in graph:
            return {k: v for k, v in graph.items() if k not in ("cell", "pbc")}
        return graph
    if box or "cell" in graph:
        cell = box or graph
        return dict(graph, cell=cell["cell"], pbc=cell["pbc"].to(torch.bool if kind == "stress" else torch.long))
    if kind == "md":
        return dict(graph, cell=graph["Ra"].new_zeros(3, 3), pbc=graph["Za"].new_zeros(3))
    return graph


def _policy_graphs(policies, fusion_checks=None):
    """Index all recorded selection graphs, including earlier policies on this model."""
    if not policies and not fusion_checks:
        return None
    ordered, multisets, casts = {}, {}, {}
    for policy in policies:
        n, size = policy["calibration"], policy["holdout"]
        cast = casts.setdefault(policy["input_dtype"], {})
        for key, groups in (("graph_sha256", ordered), ("edge_multiset_sha256", multisets),
                            ("input_multiset_sha256", cast)):
            hashes = policy["hashes"].get(key, ())
            if n and len(hashes) == n + size:
                groups.setdefault("calibration", set()).update(hashes[:n])
                groups.setdefault("holdout", set()).update(hashes[n:])
    cell_input = None
    if fusion_checks:
        import torch

        cell_input = fusion_checks.get("cell_input")
        if cell_input not in ("none", "radius", "md", "stress"):
            raise ValueError("Invalid calibration cell input.")

        frames = fusion_checks.get("frames")
        dtype = {"float32": torch.float32, "float64": torch.float64}.get(fusion_checks.get("input_dtype"))
        if not (dtype and isinstance(frames, dict) and frames and len(frames) == fusion_checks.get("graphs")):
            raise ValueError("Incomplete fusion calibration frame checks.")
        cast = casts.setdefault(dtype, {})
        for row in frames.values():
            if not isinstance(row, dict) or row.get("split") not in ("calibration", "holdout", "test"):
                raise ValueError("Missing fusion calibration split.")
            split = "fusion_" + row["split"]
            for key, groups in (("graph_sha256", ordered), ("edge_multiset_sha256", multisets),
                                ("input_multiset_sha256", cast)):
                digest = row.get(key)
                if not isinstance(digest, str) or len(digest) != 64 or digest.strip("0123456789abcdef"):
                    raise ValueError(f"Invalid calibration {key}.")
                groups.setdefault(split, set()).add(digest)
    views = {}
    for split in ordered:
        view = cell_input if split.startswith("fusion_") else "none"
        views.setdefault(view, []).append(split)
    return ordered, multisets, {k: v for k, v in casts.items() if v}, views


def _finite_number(value):
    # A JSON integer may be too large for float() or math.isfinite().
    return type(value) in (int, float) and abs(value) <= float_info.max


def _check_limits(limits):
    for key, value in limits.items():
        if key not in _LIMIT_NAMES or not _finite_number(value) or value < 0:
            raise ValueError(f"Unknown metric or invalid upper limit for {key}.")


def _timed_frames(sample):
    return [row.get("frames", [row.get("frame")]) for row in sample.get("timing", {}).get("graphs", ())]


def _timing_metrics(sample):
    """Replay graph medians, including the paired disabled run for MD."""
    timing = sample["timing"]
    rows, repeats = timing["graphs"], timing["repeats"]
    size = sample.get("train_batch_size", 1)
    if (type(repeats) is not int or repeats < 1 or type(size) is not int or size < 1
            or not rows or len(rows) * size != sample["checked_frames"]
            or (size > 1 and timing["mode"] != "train")):
        raise ValueError("Incomplete timing coverage. Check train_batch_size and controls.")
    # Older reports saved medians alone and always used three warmups.
    warmup = timing.get("warmup", 3)
    if timing["mode"] != sample.get("mode") or type(warmup) is not int or warmup != _WARMUP:
        raise ValueError("Inconsistent timing mode or warmup.")
    frames = []
    md = timing["mode"] == "md"
    if not isinstance(sample.get("target"), dict) or not sample["target"].get("device"):
        raise ValueError("Missing timing target.")
    cuda = sample["target"]["device"] == "cuda"
    for row, batch in zip(rows, _timed_frames(sample)):
        if (not isinstance(batch, list) or len(batch) != size or ("frame" in row) != (size == 1)
                or ("frames" in row) != (size > 1) or any(type(i) is not int or i < 0 for i in batch)):
            raise ValueError("Invalid timing frame or batch.")
        frames.extend(batch)
        if ("disabled" in row) != md:
            raise ValueError("MD timing needs a disabled control for every frame.")
        trials = (row, row["disabled"]) if md else (row,)
        for result in trials:
            ms, peak = result["median_ms"], result.get("incremental_peak_mib")
            if (not _finite_number(ms) or ms <= 0 or (peak is not None) != cuda
                    or cuda and (not _finite_number(peak) or peak < 0)):
                raise ValueError("Invalid timing or memory observation.")
            if "warmup" in timing or "samples_ms" in result:
                times = result.get("samples_ms")
                if (not isinstance(times, list) or len(times) != repeats
                        or any(not _finite_number(t) or t <= 0 for t in times) or median(times) != ms):
                    raise ValueError("Incomplete timing samples or stale median_ms.")
    selected = sample.get("control_indices")
    complete = len(frames) == sample["frames"] if selected is None else frames == selected
    if not complete or frames != sorted(set(frames)):
        raise ValueError("Timing frames must cover the controls once in dataset order.")
    if md and (not _finite_number(timing.get("median_speedup"))
               or timing["median_speedup"] != median(t["disabled"]["median_ms"] / t["median_ms"] for t in rows)):
        raise ValueError("Stale MD median_speedup.")
    metrics = dict(median_ms=median(t["median_ms"] for t in rows))
    if cuda:
        metrics["incremental_peak_mib"] = max(t["incremental_peak_mib"] for t in rows)
    return metrics


def _training_loss(sample):
    loss = sample.get("training_loss")
    # Older reports identify supervised objectives by training_loss alone.
    kind = "supervised" if loss else "zero_target"
    if sample.get("training_objective", kind) != kind:
        raise ValueError("Inconsistent training_objective and training_loss.")
    # A total-energy offset never enters a force or stress target.
    if (isinstance(loss, dict) and isinstance(loss.get("mean_square"), dict)
            and not {"E", "E_per_atom"}.intersection(loss["mean_square"])):
        return dict(loss, shift=0.)
    return loss


def _request_changes(calibration, sample, stress):
    # A forward can match the same graph and weights even when the loss
    # later invokes an untested force or stress pullback.
    changed = [k for k, default in (("mode", None), ("train_batch_size", 1))
               if calibration.get(k, default) != sample.get(k, default)]
    if calibration.get("stress", False) != stress:
        changed.append("stress")
    if _training_loss(calibration) != _training_loss(sample):
        changed.append("training_loss")
    return changed


def _verdict(report):
    """Derive the same metrics, coverage and decision from live or archived observations."""
    limits, model = report["limits"], report.get("model", {})
    sample, boundary = report.get("sample", {}), report["continuity"]
    contacts, swaps = report.get("contacts"), report.get("swaps")
    metrics = {}
    if report["schema"] == 1:
        metrics.update({k: v for k, v in report["metrics"].items() if k in _LEGACY_REDUCTIONS})
    elif sample:
        if sample.get("label_errors") == "measured":
            sums = sample["label_absolute_sums"]
            n = sample["frames"]
            counts = {"E": n, "Fa": 3 * sample["atoms"], "stress": 9 * n}
            metrics.update({name: sums[k] / counts[k] for name, k in _LABEL_METRICS.items() if k in sample["labels"]})
        for name, gaps in sample.get("pose_gaps", {}).items():
            if (name not in (*_LIMITS["--reference-device"], *_LIMITS["--mode md"])
                    or name not in sample[name.partition("_")[0] + "_witnesses"]
                    or len(gaps) != 2 or any(not math.isfinite(g) or g < 0 for g in gaps)):
                raise ValueError("Invalid comparison of repeated poses.")
            metrics[name] = max(gaps)
        if neighborhood := sample.get("neighborhood"):
            witness = neighborhood["witness"]
            metrics["cutoff_flips"] = witness["count"] if witness else 0
    missing, invalid = [], []
    review = [k for k, v in report["contracts"].items() if v["status"] != "certified"]

    if swaps:
        if not _swap_coverage(swaps):
            missing.append("swap_coverage")
        metrics.update({k: v[k] for k, v in swaps["worst"].items()})
    if contacts:
        if contacts["coverage"] != "complete":
            missing.append("contact_coverage")
        elif "input_resolution" in contacts:
            bracket = contacts["input_resolution"]["summary"][-1]
            metrics["contact_unresolved"] = bracket["tested"] - bracket["resolved"]
        if contacts["isolated"] or contacts["coincident_groups"]:
            # Legacy reports have only per-scale maxima. New observations
            # compare the same event across scales before taking maxima.
            fine = contacts.get("resolution", contacts["summary"][-1])
            if fine.get("unresolved"):
                review.append("contact_resolution")
            metrics.update(contact_work=fine["max_jump"], contact_dF=fine["max_dF"])
            if "max_dstress" in fine:
                metrics["contact_dstress"] = fine["max_dstress"]

    maxima = sample.get("control_maxima", {})
    witnesses = {}
    for field, row in maxima.get("repeat", {}).items():
        metrics[f"repeat_{field}"] = row["value"]
        action = max((k for k in _ACTIONS if k in maxima), key=lambda k: maxima[k][field]["value"])
        metrics[f"symmetry_{field}"] = maxima[action][field]["value"]
        witnesses[f"symmetry_{field}"] = dict(frame=maxima[action][field]["frame"], action=action)
    if sample:
        report = dict(report, sample=dict(sample, symmetry_witnesses=witnesses))
    for key in limits:
        if key in _ACTION_METRICS:
            action, field = _ACTION_METRICS[key]
            if row := maxima.get(action, {}).get(field):
                metrics[key] = row["value"]
        elif key in sample.get("fp64_predictions", {}):
            metrics[key] = sample["fp64_predictions"][key]["value"]

    batch = sample.get("batch_check", {})
    if "E" in batch:
        metrics.update(batch_E=batch["E"]["value"], batch_Fa=batch["Fa"]["value"])
        cross = batch.get("cross_Fa")
        # A measured violation survives a missing or disconnected reverse order.
        if cross and ("disconnected" not in batch or cross["value"] > limits.get("batch_cross_Fa", math.inf)):
            metrics["batch_cross_Fa"] = cross["value"]
    if "reason" in batch or ("disconnected" in batch and "batch_cross_Fa" in metrics):
        missing.append("batch_check")
    if "disconnected" in batch and "batch_cross_Fa" not in limits:
        missing.append("batch_cross_Fa")
    gradients = sample.get("training_gradients", {})
    metrics.update({k: row["worst"]["error"] for k, row in gradients.items() if k.endswith("_dL")})
    if "reason" in gradients:
        missing.append("training_gradients")
    for key, row in sample.get("loss_signals", {}).items():
        if not row["active"]:
            missing.append(f"{key}_loss_signal")
    if "short_pair_issue" in sample or (
            report.get("graph_radius") is None and boundary.get("input_pair_consumers")
            and "first_noncomplete_graph" in sample):
        missing.append("input_pair_coverage")
    if "timing" in sample:
        metrics.update(_timing_metrics(sample))

    for key, row in sample.get("partial_references", {}).items():
        review.append(_REPEATED[key][1])
        # A stable counterexample survives drift elsewhere. Partial evidence cannot prove a pass.
        if row is not None and _comparison_gap(row) > limits.get(key, math.inf):
            metrics[key] = _comparison_gap(row)
        else:
            metrics.pop(key, None)
    if sample.get("unresolved_translation"):
        review.append("unresolved_translation")
        for key in limits:
            if key.startswith("translation_") and metrics.get(key, 0) <= limits[key]:
                metrics.pop(key, None)
    if "first_periodic_molecular_graph" in sample:
        review.append("molecular_pairs_in_cell")
    trajectory = contacts or swaps or {}
    if model.get("weights_changed") and (sample.get("labels") or trajectory):
        review.append("weights_changed")
    if model.get("fit", {}).get("train_valid_overlap"):
        review.append("fit_split_overlap")
    if sample.get("label_errors") == "measured" and any(sample.get("fit_id_matches", {}).values()):
        review.append("checkpoint_frame_overlap")
    if any(trajectory.get("fit_id_matches", {}).values()):
        review.append("checkpoint_trajectory_overlap")
    overlaps = {split for k in ("policy_graph_matches", "policy_reordered_graph_matches", "policy_input_graph_matches")
                for split, count in sample.get(k, {}).items() if count}
    if overlaps & {"calibration", "holdout"}:
        review.append("precision_policy_overlap")
    if any(split.startswith("fusion_") for split in overlaps):
        review.append("fusion_policy_overlap")
    if report.get("fusion_policy", {}).get("same_source") is False:
        review.append("fusion_source_mismatch")
    if report.get("fusion_policy", {}).get("request_changes"):
        review.append("fusion_request_mismatch")
    if (sample.get("checked_frames") and sample.get("nonzero_force_controls") == 0
            and metrics["symmetry_Fa"] == metrics["repeat_Fa"] == 0):
        review.append("zero_force_controls")
    if (sample or trajectory) and any(term.get("requires") == "one_direction_per_pair"
                                      for group in ("pair_energies", "input_pair_consumers")
                                      for term in boundary.get(group, ())):
        review.append("pair_counting")
    if report.get("embedding_inputs"):
        review.append("fixed_embedding_inputs")
    if "unsupported" in report:
        review.append("unsupported")
    if report.get("branch_risks"):
        review.append("branch_risks")
    if boundary["status"] != "guarded":
        review.append("continuity")
    if "prediction_failure" in sample:
        invalid.append("prediction")
    if "failure" in gradients:
        invalid.append("training_gradients")
    if not all(map(math.isfinite, metrics.values())):
        raise ValueError("Nonfinite assessment metric.")
    failed = [k for k, threshold in limits.items() if k in metrics and metrics[k] > threshold]
    missing.extend(k for k in limits if k not in metrics)
    status = "fail" if failed or invalid else "review" if missing or review else "pass"
    return dict(report, metrics=metrics, exceeded=failed, invalid=invalid, missing=missing, review=review, status=status)


def _translation_vector(values):
    if (not isinstance(values, (tuple, list)) or len(values) != 3
            or not all(map(_finite_number, values)) or not any(values)):
        raise ValueError("Use a nonzero translation of three finite Cartesian displacements.")
    return list(map(float, values))


def assess(source, *, dataset=None, indices=None, all_frames=False, control_indices=None, checkpoint=None, init_seed=None,
           ff_id="FF01", block_backend=None, dtype=None, device=None, weights="inference", test_mode=False,
           symmetry="E(3)", trajectory=None, cutoff=None, graph_radius=None, max_neighbors=None, max_probes=None,
           energy_scale=None, energy_shift=None, repeats=0, mode=None, limits=None, reference_device=None,
           compare_fp64=False, stress=False, loss_weights=None, check_batch=False, train_batch_size=1,
           precision_policy=None, fusion_profile=None, translation=None):
    """Assess one fixed design in evaluation mode and return a compact JSON-compatible report.

    Accept a built Enerzyme model, preset name, YAML file or definition mapping. All requested
    limits are absolute upper bounds. Missing evidence keeps a case open.
    For a dataset, translation overrides the fixed Cartesian displacement
    in coordinate units. It changes only the translation control.
    A pass is scoped to requested checks, never a statement of physical accuracy.
    fusion_profile accepts a calibration report or its JSON path. Install
    its measured plan on the evaluation copy with its recorded budget.
    Supply the model, mode, objective and weights independently.
    A measured module must be self-contained and free of module hooks.
    For training use a uniform module mode and no parameter gradient hooks.
    precision_policy accepts a saved rotation precision report or its JSON path.
    This selects eval mode on the original target. The default without a policy
    is frozen mode. Repeated policy inputs trigger review. Version 3 also
    detects permutations of directed edge rows with their image offsets.
    New selections check overlaps at the input precision and keep these
    fingerprints on returned modules. No past verdict is inherited.
    Zero matches leave independence unverified.
    For graphs with labels supply total E and Cartesian Fa. Prediction units are
    converted with E' = scale E + shift and Fa' = scale Fa before comparison.
    Defaults are scale 1 and shift 0. Specify them explicitly if the
    readout already converts predictions to physical units.
    The first frame is used unless indices or all_frames are specified.
    Use control_indices to restrict symmetry, device and timing probes
    to selected dataset indices while still evaluating every requested label.
    Trajectory probes always use the entire file in row order. ID matches
    against checkpoint splits are reported separately for each data source.
    check_batch compares consecutive molecular controls run separately
    and packed together in both orders through the training collator.
    It also differentiates each energy against the other molecule.
    train_batch_size groups consecutive control frames for the training
    backward and timer only. Select full batches of molecular graphs.
    graph_radius builds a sparse list on the supplied coordinates before
    conversion. For a Core using the original list this declares its boundary.
    reference_device evaluates a copy of the same tensors on the same
    graphs without changing precision or rebuilding coefficient tables.
    When sample.same_device is true this tests a local copy only.
    MD mode compares the enabled and disabled inference settings.
    Either setting can use the same fallback. Kernel dispatch is not traced.
    Train mode checks finite and repeatable parameter gradients on
    private training copies for each control. A reference device adds
    an independent comparison of the same energy and force loss.
    Limits on device_repeat_dL and reverse_edges_dL also request
    repeated reference steps and a separate target probe with reversed
    edge rows respectively. Edge endpoints and offsets stay paired.
    The default uses zero targets even when the graphs include labels.
    Set loss_weights to a mapping such as {"E": .05, "Fa": 1.} to use
    weighted mean-square errors against labels in model units for both
    gradient comparison and timing. E_per_atom uses total E labels and
    divides each energy residual by its atom count before squaring.
    Omitted fields carry no loss.
    compare_fp64 checks predictions on each original rounded input and
    replays the largest force discrepancy on two pairs of FP64 inputs
    to distinguish input rounding from execution differences.
    In training it also compares active parameter gradients to repeated
    FP64 steps on the rounded inputs of every control graph or batch.
    stress requests all nine components of the homogeneous strain derivative
    per unit volume for one fully periodic cell per graph.
    mode="md" uses frozen inference kernels and compares the same inputs
    with those kernels disabled, independently of reference_device.
    """
    from ..models.mp.calibration import _check_probe_model, _copy_model
    from ..models.mp.recipe import explain_continuity
    from ..models.mp.recipe.contacts import requires_cell
    import torch

    if torch.is_inference_mode_enabled() and (dataset is not None or trajectory is not None):
        raise ValueError("Measuring forces requires leaving torch.inference_mode().")

    if type(stress) is not bool:
        raise ValueError("stress must be boolean.")
    observables = ("E", "Fa", "stress") if stress else ("E", "Fa")
    if type(compare_fp64) is not bool or compare_fp64 and dataset is None:
        raise ValueError("Use a boolean compare_fp64 with a dataset.")
    if translation is not None and dataset is None:
        raise ValueError("Use a dataset for a translation control.")
    translation = _translation_vector(_TRANSLATION if translation is None else translation)
    if symmetry not in ("E(3)", "SE(3)"):
        raise ValueError("Use E(3) or SE(3).")
    if mode is None:
        mode = "eval" if precision_policy is not None else "frozen"
    if type(repeats) is not int or repeats < 0 or mode not in ("frozen", "eval", "train", "md"):
        raise ValueError("Use a nonnegative repeat count and frozen, eval, train or md timing.")
    if type(train_batch_size) is not int or train_batch_size < 1:
        raise ValueError("Use a positive integer train_batch_size.")
    if train_batch_size > 1 and (mode != "train" or stress):
        raise ValueError("Training batches require train mode without stress.")
    if loss_weights is not None:
        if mode != "train":
            raise ValueError("A supervised loss requires train mode.")
        from ..models.mp.calibration import _loss_weights

        loss_weights = _loss_weights(loss_weights, True, stress)
    if mode in ("md", "train") and dataset is None:
        raise ValueError(f"Assessing {mode} mode requires a dataset.")
    if control_indices is not None:
        control_indices = list(control_indices)
        if (dataset is None or not control_indices or any(type(k) is not int or k < 0 for k in control_indices)
                or len(set(control_indices)) != len(control_indices)):
            raise ValueError("Use distinct nonnegative control_indices with a dataset.")
        control_indices.sort()
    if dataset is None and (indices is not None or all_frames or repeats or reference_device is not None):
        raise ValueError("Frame selection, timing and device comparisons require a dataset.")
    if (cutoff is not None or max_probes is not None) and trajectory is None:
        raise ValueError("Select a trajectory before choosing a contact cutoff or budget.")
    if max_neighbors is not None and trajectory is not None and (cutoff is None or dataset is not None):
        raise ValueError("Use a trajectory with an explicit cutoff and no dataset to probe directed neighbor swaps.")
    limits = dict(limits or {})
    if (dataset is not None and limits.keys() & set(_POSE_LIMITS)
            or mode == "train" and {"fp64_dL", "fp64_repeat_dL"} & limits.keys()):
        compare_fp64 = True
    _check_limits(limits)
    if type(check_batch) is not bool or check_batch and dataset is None:
        raise ValueError("Use a boolean check_batch with a dataset.")
    check_batch = check_batch or bool({"batch_E", "batch_Fa", "batch_cross_Fa"} & limits.keys())
    if check_batch and stress:
        raise ValueError("The batch check needs molecular inputs without stress.")
    if precision_policy is not None and (mode != "eval" or dataset is None or trajectory is not None
                                         or stress or check_batch or reference_device is not None):
        raise ValueError("Use --precision-policy with a dataset in eval mode on the selected device, "
                         "without trajectory, stress, batch or reference-device checks.")
    from ..models.mp.precision_identity import calibration_source_digest, dispatch_digest, options_digest

    model = _resolve(source, "static", checkpoint, ff_id, init_seed, dtype, device, weights, block_backend, test_mode)
    if dataset is not None or trajectory is not None or mode == "train":
        _check_probe_model(model, mode == "train", loss_weights, reset_mode=True)
    # Source analysis reads the live eval module. Contact probes already run
    # on their own FP64 copy. Only a mode change or an observed forward needs
    # isolation here, especially for potentials with large parameter tables.
    if model is source and (dataset is not None or any(m.training for m in model.modules())):
        model = _copy_model(model).eval()
    if fusion_profile is not None:
        from ..models.mp.fusion import compile_layers
        from ..models.mp.fusion_cost import FusionPolicy

        if dataset is None:
            raise ValueError("Use --fusion-profile with a dataset.")
        if isinstance(fusion_profile, (str, Path)):
            fusion_profile = json.loads(Path(fusion_profile).read_text(encoding="utf8"))
        if not isinstance(fusion_profile, dict) or not {"expected_calls", "workspace_bytes"} <= fusion_profile.keys():
            raise ValueError("Use a calibration report with expected_calls and workspace_bytes.")
        policy = FusionPolicy(fusion_profile, expected_calls=fusion_profile["expected_calls"],
                              workspace_bytes=fusion_profile["workspace_bytes"])
        original = dict(options_sha256=options_digest(model), dispatch_sha256=dispatch_digest(model))
        compile_layers(model, policy=policy)
    model = _with_precision(model, precision_policy)
    if (fusion_profile is not None and precision_policy is not None
            and getattr(getattr(model, "layer_plan", None), "policy", None) is None):
        raise ValueError("The precision policy removed the requested fusion plan. Evaluate the policies separately.")
    external = _input_radius(model, graph_radius, max_neighbors, dataset)
    compiled = (hasattr(model, "block_recipe") or getattr(model, "recipe_spec", None) is not None
                or getattr(model, "layer_plan", None) is not None)
    proof = certify(model, symmetry=symmetry, observables=observables, permutation=True,
                    gradient_consistency=True, verify_rewrites=compiled)
    # Use only metadata that still belongs to the tensors we just checked.
    splits = getattr(model, "_certification_splits", None) if "fit" in proof.metadata else None
    if proof.metadata.get("weights_changed") and (energy_scale == "std" or energy_shift == "mean"):
        raise ValueError("Weights changed after loading. Supply numeric units or reload the matching checkpoint.")
    stats = proof.metadata.get("normalization", {})
    implicit = {"std": energy_scale is None, "mean": energy_shift is None}
    energy_scale, energy_shift = units(1. if energy_scale is None else energy_scale,
                                      0. if energy_shift is None else energy_shift, stats)
    from ..models.mp.fusion_cost import program_signature
    # Two Python-built models can have the same name, parameter shapes
    # and even checkpoint tensors but use different message equations.
    proof.metadata.update(program_sha256=program_signature(model), options_sha256=options_digest(model))
    if (dispatch := dispatch_digest(model)) is not None:
        proof.metadata["dispatch_sha256"] = dispatch
    # Count the supplied parameters before the execution probe makes its
    # own frozen copy. Tied parameters occur once in model.parameters().
    total = trainable = 0
    for p in model.parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    weights_source = proof.metadata.setdefault("weights", "caller supplied")
    report = dict(schema=2, model=proof.metadata, total_parameters=total, trainable_parameters=trainable,
                  symmetry=symmetry, limits=limits,
                  max_neighbors=max_neighbors, graph_radius=graph_radius,
                  contracts=proof.checks, scope="source rules and requested observations only",
                  assumptions=proof.assumptions,
                  energy_scale=energy_scale, energy_shift=energy_shift)
    scalars = embedding_inputs(model)
    if scalars:
        report["embedding_inputs"] = scalars
        if trajectory is not None:
            raise ValueError(f"Use --dataset for fixed embedding inputs {sorted(scalars)}. "
                             "A trajectory needs a rule for their values between frames.")
    if hasattr(model, "block_recipe") or getattr(model, "recipe_spec", None) is not None:
        from ..models.mp.recipe.locality import _require_local_structure, require_center_local

        # A full E/F source and rewrite proof leaves only the extra locality
        # checks. A weaker or different request must not imply eligibility.
        try:
            if proof.status == "certified" and symmetry == "E(3)" and not stress:
                _require_local_structure(model)
            else:
                require_center_local(model)
        except ValueError as exc:
            report["local_energy_tiles"] = dict(eligible=False, reason=str(exc))
        else:
            report["local_energy_tiles"] = dict(eligible=True, scope="whole receivers, eager E/F training")
    policy = getattr(getattr(model, "layer_plan", None), "policy", None)
    if policy is not None and (fusion_profile is not None or policy.records or policy.rejections):
        report["fusion_policy"] = policy.replay_settings()
        if fusion_profile is not None:
            report["fusion_policy"]["before_install"] = original
            if fusion_profile.get("independent_test", {}).get("status") == "pass":
                seconds = fusion_profile.get("calibration_seconds")
                if _finite_number(seconds) and seconds > 0:
                    report["fusion_policy"]["calibration_seconds"] = seconds
        if policy.calibration_tensors is not None:
            report["fusion_policy"]["same_tensors"] = policy.calibration_tensors == proof.metadata["tensors_sha256"]
        if policy.calibration_source is not None:
            report["fusion_policy"]["same_source"] = policy.calibration_source == calibration_source_digest(model)
    fusion_checks = getattr(policy, "frame_checks", None)
    if not isinstance(fusion_checks, dict) or "frames" not in fusion_checks:
        fusion_checks = None
        if "fusion_policy" in report:
            report["fusion_inputs_unverified"] = True
    policies = getattr(model, "_certification_policies", ())
    if policies:
        report["precision_policy"] = {k: policies[-1][k] for k in ("format", "selected", "policy_sha256")}
        report["precision_policy"].update(
            source="replay" if precision_policy is not None else "attached",
            selections=len(policies), scope="Only the current assessment contributes to this verdict.",
        )
    # A differentiable-branch contract does not establish smoothness at
    # every point inside a fixed neighbor list. Keep these sites separate
    # from the edge insertion and removal checks.
    branches = proof.evidence.get("continuity", {})
    risks = {k: branches[k] for k in ("scalar_cusps", "axial_cusps") if branches.get(k)}
    if risks:
        report["branch_risks"] = risks
    elif "source_branch_risks" in proof.evidence:
        report["branch_risks"] = proof.evidence["source_branch_risks"]
        report["branch_risk_scope"] = "source only"
    if trajectory is not None:
        boundary, obs = _contacts(model, trajectory, cutoff, energy_scale, max_probes, external, stress,
                                  max_neighbors, splits)
        report["swaps" if max_neighbors is not None else "contacts"] = obs
    else:
        boundary = explain_continuity(model, suggest=True, max_neighbors=max_neighbors, external_cutoff=external)
    report["continuity"] = _boundaries(boundary)
    if dataset is not None:
        initialized = weights_source.startswith("untrained")
        source_ids = {} if splits else None
        periodic = [] if boundary.get("molecular_pair_outputs") else None
        if splits and indices is not None:
            indices = list(indices)
        keep_box = not requires_cell(model) or (mode == "md" and graph_radius is not None)
        stream = frames(dataset, indices, all_frames, with_labels=True, graph_radius=graph_radius,
                        allow_images=stress or keep_box, stress=stress, source_ids=source_ids,
                        periodic_frames=periodic, scalars=scalars, keep_cell=keep_box)
        from ..models.mp.nn.md_kernels import md_inference_kernels

        with md_inference_kernels() if mode == "md" else nullcontext():
            report["sample"] = _samples(
                model, _control_stream(stream, control_indices), symmetry, energy_scale, energy_shift,
                initialized, repeats, mode, reference_device, proof, compare_fp64, observables, loss_weights, check_batch,
                train_batch_size, _policy_graphs(policies, fusion_checks),
                _pair_scope(model, boundary, graph_radius), limits, translation,
            )
        report["sample"]["control_indices"] = control_indices
        if "fusion_policy" in report and "mode" in policy.calibration_request:
            report["fusion_policy"]["request_changes"] = _request_changes(
                policy.calibration_request, report["sample"], stress
            )
        if periodic:
            report["sample"]["first_periodic_molecular_graph"] = periodic[0]
        if splits:
            report["sample"]["fit_id_matches"] = _split_matches(splits, source_ids, indices, all_frames)
    if proof.status == "unsupported":
        report["unsupported"] = proof.evidence.get("reason")
    report = _verdict(report)
    if stats:
        unused = _unused_normalization(report, report["metrics"])
        report["unused_normalization"] = {k: v for k, v in unused.items() if implicit[k]}
    return report


def _same_device(sample):
    """Older reports omit CUDA ordinals, so matching hardware can mean two cards."""
    ref = sample.get("reference_target")
    if "same_device" in sample or ref is None:
        return sample.get("same_device")
    if ref != sample.get("target"):
        return False
    return True if isinstance(ref, dict) and ref.get("device") == "cpu" else None


class _IncompleteCandidate(ValueError):
    """Keep the candidate's measurements when coverage prevents a paired estimate."""


def _check_saved_verdict(r, *, incomplete=ValueError):
    """Detect stale decisions and omitted comparison inputs, without re-running either model."""
    _check_limits(r["limits"])
    sample = r.get("sample", {})
    if sample.get("mode") == "train" and r.get("model", {}).get("test_mode"):
        raise ValueError("Reassess training without --test-mode before comparing.")
    calls = sample.get("target_pose_calls", 1)
    if type(calls) is not int or calls not in (1, 2):
        raise ValueError("Invalid number of target_pose_calls.")
    if (not all(isinstance(sample.get(field, {}), dict)
                for field in ("training_gradients", "batch_check", "loss_signals"))
            or any(not isinstance(x, dict) for x in sample.get("loss_signals", {}).values())):
        raise ValueError("Invalid gradient or batch evidence.")
    if any(not isinstance(rows, list) or not all(isinstance(k, str) for k in rows)
           for rows in (r.get("exceeded"), r.get("invalid", []), r.get("missing"), r.get("review"))):
        raise ValueError("Missing assessment decision fields.")
    if "unsupported" not in r and not {"E", "Fa", "gradient_consistency"} <= r["contracts"].keys():
        raise ValueError("Missing assessment contracts.")
    try:
        expected = _verdict(r)
    except (AttributeError, KeyError, IndexError, TypeError, ArithmeticError) as exc:
        raise ValueError("Incomplete assessment evidence. Reassess with the recorded inputs.") from exc
    if "swap_coverage" in expected["missing"]:
        raise ValueError("Incomplete neighbor swap coverage. Examine every replacement before comparing.")
    if r["status"] != expected["status"] or any(
            sorted(r.get(k, [])) != sorted(expected[k]) for k in ("exceeded", "invalid", "missing", "review")):
        raise ValueError("Stale assessment verdict. Reassess with the recorded limits and inputs.")
    if sample or any(not k.startswith(("contact_", "swap_")) for k in r["metrics"]):
        if not (sample.get("target") and sample.get("graphs_sha256") and sample.get("dtype")):
            raise ValueError("Missing sample target, graphs_sha256 or dtype.")
        if (sample.get("labels") or r["metrics"].keys() & set(_LIMITS["Labels"])) and not sample.get("labels_sha256"):
            raise ValueError("Missing sample labels_sha256.")
        if any(k.startswith("device_") for k in r["metrics"]) and not sample.get("reference_target"):
            raise ValueError("Missing sample reference_target.")

    if failure := _comparison_failure(expected):
        raise ValueError(failure)
    if sample.get("partial_references"):
        raise incomplete("Incomplete reference coverage. Compare on common stable controls.")
    metrics = r["metrics"]
    gradients = any(k.endswith("_dL") or k == "median_ms" for k in metrics)
    incomplete_batch = {"reason", "disconnected"}.intersection(sample.get("batch_check", {}))
    if (incomplete_batch and any(k.startswith("batch_") for k in metrics)
            or "training_gradients" in expected["missing"] and gradients):
        raise incomplete("Incomplete gradient or batch coverage. Compare on common valid controls.")
    if gradients and any(key.endswith("_loss_signal") for key in expected["missing"]):
        raise incomplete("Incomplete gradient coverage. Check the loss signals for each term.")
    if (expected["metrics"] != metrics or "symmetry_witnesses" in sample
            and sample["symmetry_witnesses"] != expected["sample"]["symmetry_witnesses"]):
        raise ValueError("Stale assessment metrics. Reassess with the recorded limits and inputs.")


def _comparison_failure(report):
    # Nonfinite targets are observations worth saving, even when they
    # make a paired estimate impossible.
    invalid = report.get("invalid", ())
    if report.get("sample", {}).get("unresolved_translation"):
        return "Unresolved translation at input precision. Use a larger shift."
    if "prediction" in invalid:
        return "Incomplete target predictions. Inspect sample.prediction_failure."
    if "training_gradients" in invalid:
        return "Incomplete gradient coverage. Inspect sample.training_gradients.failure."


def _warmup_choices(rows):
    """Return one list per step. An empty list means a recorded fallback."""
    choices = []
    for row in rows:
        probe = row.get("fusion_warmup")
        selected = probe.get("selected") if isinstance(probe, dict) else None
        if not isinstance(selected, list) or any(
            not isinstance(s, dict) or not isinstance(s.get("rule"), str) or not s["rule"] for s in selected
        ):
            return None
        choices.append(selected)
    return choices


def _selection_mix(left, right, setup):
    """Vary the share of selected calls, keeping each group's observed mix."""
    from statistics import mean

    chosen, fallback = [], []
    for a, b in zip(left, right, strict=True):
        group = chosen if b["fusion_warmup"]["selected"] else fallback
        group.append(a["median_ms"] - b["median_ms"])
    hit, miss = mean(chosen), mean(fallback)
    mix = dict(selected_saving_ms=hit, fallback_saving_ms=miss, setup_ms_per_call=setup)
    if min(hit, miss) <= setup <= max(hit, miss) and hit != miss and math.isfinite(hit - miss):
        mix["equal_cost_fraction"] = (setup - miss) / (hit - miss)
    return mix


def _paired_cost(baseline, candidate):
    """Charge one warm call per matched batch, including fallbacks."""
    from statistics import mean

    from .calibration import _payback

    left, right = (report["sample"]["timing"]["graphs"] for report in (baseline, candidate))
    ref, new = (mean(row["median_ms"] for row in graph) for graph in (left, right))
    cost = dict(steps=len(left), baseline_mean_ms=ref, candidate_mean_ms=new,
                faster_steps=sum(b["median_ms"] < a["median_ms"] for a, b in zip(left, right, strict=True)))
    policy = candidate.get("fusion_policy", {})
    if "before_install" not in policy:
        return cost
    a, b = baseline["model"], candidate["model"]
    seconds = policy.get("calibration_seconds")
    calls = policy.get("expected_calls")
    choices = _warmup_choices(right)
    if choices is not None:
        cost["selected_warmups"] = hits = sum(map(bool, choices))
    if (not policy.get("same_tensors") or not all(a.get(k) and a[k] == b.get(k)
                                                for k in ("program_sha256", "tensors_sha256"))
            or policy["before_install"] != {k: a.get(k) for k in ("options_sha256", "dispatch_sha256")}):
        payback = dict(reason="need the same model before installing this profile")
    elif a.get("dispatch_sha256") and a["dispatch_sha256"] == b.get("dispatch_sha256"):
        payback = dict(reason="the baseline already uses this policy")
    elif policy.get("same_source") is not True:
        payback = dict(reason="missing or different calibration model options")
    elif policy.get("request_changes") != []:
        payback = dict(reason="missing or different calibration workload or training loss")
    elif ("fusion_policy_overlap" in candidate["review"] or candidate.get("fusion_inputs_unverified")
          or "fusion_calibration" not in candidate["sample"].get("policy_graph_matches", {})):
        payback = dict(reason="use fresh frames with recorded calibration inputs")
    elif not _finite_number(seconds) or seconds <= 0 or type(calls) is not int or not 0 < calls <= float_info.max:
        payback = dict(reason="missing calibration cost or deployment horizon")
    elif choices is None:
        payback = dict(reason="missing policy choices on the final warmups")
    elif not hits:
        payback = dict(reason="no selection on the final warmups")
    else:
        payback = _payback(ref, new, seconds, calls)
        charge = 1000. * seconds / calls
        if hits < len(right) and math.isfinite(charge):
            cost["selection_mix"] = _selection_mix(left, right, charge)
    cost["calibration_payback"] = payback
    return cost


def compare_assessments(baseline, candidate):
    """Compare fixed assessments without ranking models or pooling targets.

    A comparison spans one experimental setting. Different model-specific
    normalizations are fine if both predictions are in the same label units.
    Use separate calls per device, precision and timing mode.
    """
    for r in (baseline, candidate):
        if (not isinstance(r, dict) or type(r.get("schema")) is not int or r["schema"] not in (1, 2)
                or r.get("status") not in ("pass", "review", "fail")
                or type(r.get("trainable_parameters")) is not int or r["trainable_parameters"] < 0
                or ("total_parameters" in r and (type(r["total_parameters"]) is not int
                                                 or r["total_parameters"] < r["trainable_parameters"]))
                or "symmetry" not in r
                or not all(isinstance(r.get(name), dict) for name in ("limits", "metrics", "contracts", "continuity"))
                or any(not isinstance(v, dict) or "status" not in v for v in (*r["contracts"].values(), r["continuity"]))
                or any(not isinstance(r.get(name, {}), dict) for name in ("model", "sample", "contacts", "swaps", "embedding_inputs"))
                or not isinstance(r.get("contacts", {}).get("input_resolution", {}), dict)
                or not isinstance(r.get("sample", {}).get("timing", {}), dict)
                or any(k not in _LIMIT_NAMES or not _finite_number(v) or v < 0
                       for k, v in r["metrics"].items())):
            raise ValueError("Expected an assessment report.")
    if baseline["symmetry"] != candidate["symmetry"]:
        raise ValueError("Use the same symmetry group.")
    if baseline.get("graph_radius") != candidate.get("graph_radius"):
        raise ValueError("Use the same graph radius.")
    if baseline.get("max_neighbors") != candidate.get("max_neighbors"):
        raise ValueError("Use the same external neighbor cap.")
    if baseline["limits"] != candidate["limits"]:
        raise ValueError("Use identical limits to compare verdicts.")
    a, b = baseline.get("sample", {}), candidate.get("sample", {})
    if a or b:
        if baseline.get("embedding_inputs") != candidate.get("embedding_inputs"):
            raise ValueError("Use identical atom and graph scalar fields for paired measurements.")

        def controls(sample):
            # graphs_sha256 includes each frame ID in dataset order. An
            # explicit complete selection probes exactly the default stream.
            count = sample.get("frames")
            chosen = sample.get("control_indices")
            if (sample.get("graphs_sha256") and count and sample.get("checked_frames") == count
                    and isinstance(chosen, list) and len(chosen) == count):
                return None
            return chosen

        if _training_loss(a) != _training_loss(b):
            raise ValueError("Incompatible assessment samples (training_loss).")

        def shift(s):
            # Older reports used the same fixed translation for every dataset.
            maxima = s.get("control_maxima", {})
            rows = maxima.get("translation", {}) if isinstance(maxima, dict) else None
            if not isinstance(rows, dict) or not all(isinstance(t, dict) for t in rows.values()):
                raise ValueError("Invalid translation controls in assessment.")
            if "translation" not in s:
                if any("relative_input_max" in t for t in rows.values()):
                    raise ValueError("Missing translation vector in assessment.")
                return list(_TRANSLATION)
            if any(not _finite_number(t.get("relative_input_max")) or t["relative_input_max"] < 0
                   for t in rows.values()):
                raise ValueError("Invalid translation input evidence.")
            return _translation_vector(s["translation"])

        if shift(a) != shift(b):
            raise ValueError("Use the same translation for paired controls.")
        if controls(a) != controls(b):
            raise ValueError("Incompatible assessment samples (control_indices).")
        for key in ("graphs_sha256", "labels_sha256", "target", "reference_target", "dtype", "input_dtype", "frozen",
                    "graph_after_geometry", "frames", "checked_frames", "cyclic_shuffles", "skipped_permutations", "mode",
                    "train_batch_size", "reimage_frames", "periodic_cells_sha256", "unresolved_translation"):
            if a.get(key) != b.get(key):
                if (key == "graphs_sha256" and a.get("graph_multisets_sha256")
                        and a["graph_multisets_sha256"] == b.get("graph_multisets_sha256")):
                    raise ValueError("Incompatible assessment samples (graphs_sha256). The same directed edges "
                                     "and images appear in a different order. Reuse one ordered graph on both sides.")
                raise ValueError(f"Incompatible assessment samples ({key}).")
        if a.get("target_pose_calls", 1) != b.get("target_pose_calls", 1):
            # Earlier device and MD reports used the first call. A matching
            # repeat proves that including the second leaves that maximum intact.
            old = baseline if a.get("target_pose_calls", 1) == 1 else candidate
            if any(old["metrics"].get("repeat_" + key.split("_", 1)[1]) != 0.
                   for key in old["metrics"] if key.startswith(("device_", "kernel_")) and not key.endswith("_dL")):
                raise ValueError("Different target_pose_calls with nonzero or missing repeat evidence. Reassess.")
        if _same_device(a) != _same_device(b):
            raise ValueError("Incompatible reference devices (same_device). Reassess if device identity is unknown.")
        for key in ("mode", "repeats"):
            if a.get("timing", {}).get(key) != b.get("timing", {}).get(key):
                raise ValueError(f"Incompatible timing {key}.")
    x, y = baseline.get("contacts", {}), candidate.get("contacts", {})
    if x or y:
        # A single physical crossing can affect several internal graphs in one design.
        # Pair the complete trajectory and final probe window across both designs.
        if (x.get("coverage") != "complete" or y.get("coverage") != "complete" or
                any(k not in x or x[k] != y.get(k)
                    for k in ("trajectory_sha256", "frames", "cutoff", "input_pairs", "events", "target", "dtype"))):
            raise ValueError("Use the same fully probed contact trajectory, cutoff and target.")

        def probe(contact):
            rows = contact.get("summary")
            final = rows[-1] if isinstance(rows, list) and rows and isinstance(rows[-1], dict) else {}
            eps = final.get("eps")
            if final.get("isolated") != contact["events"] or not _finite_number(eps) or eps <= 0:
                raise ValueError("The final probe window must isolate every contact.")
            steps = contact.get("input_resolution", {})
            dtype = steps.get("dtype")
            return dtype, steps.get("distance_dtype", dtype), eps

        if probe(x) != probe(y):
            raise ValueError("Use the same input precision, distance arithmetic and final probe window for contacts.")
    x, y = baseline.get("swaps", {}), candidate.get("swaps", {})
    if x or y:
        if not x.get("probed") or any(k not in x or x[k] != y.get(k) for k in (
                "trajectory_sha256", "frames", "cutoff", "max_neighbors", "probed", "probes_sha256", "target", "dtype")):
            raise ValueError("Use the same neighbor swap probes, input cap and target.")
    _check_saved_verdict(baseline)
    _check_saved_verdict(candidate, incomplete=_IncompleteCandidate)
    if a.get("timing") and b.get("timing") and _timed_frames(a) != _timed_frames(b):
        raise ValueError("Use the same timed frames and batch boundaries.")
    different = baseline["metrics"].keys() ^ candidate["metrics"].keys()
    if different - {"cutoff_flips"}:
        raise ValueError("Missing comparison evidence. Check weights, labels and timing options.")
    # Only a common strict cutoff gives a paired membership count. An old
    # report with no neighborhood key cannot establish an unavailable monitor.
    unpaired = {}
    if different or "cutoff_flips" in baseline["metrics"]:
        def radius(report, sample):
            row = sample.get("neighborhood", {})
            if row is None and report["schema"] == 2 and "cutoff_flips" not in report["metrics"]:
                return None
            value = row.get("cutoff") if isinstance(row, dict) else None
            if "cutoff_flips" not in report["metrics"] or not _finite_number(value) or value <= 0:
                raise ValueError("Missing or invalid cutoff_flips evidence. Reassess both models.")
            return value

        r, s = radius(baseline, a), radius(candidate, b)
        if r != s:
            programs = [side.get("model", {}).get("program_sha256") for side in (baseline, candidate)]
            if "cutoff_flips" in baseline["limits"] or not all(programs) or programs[0] == programs[1]:
                raise ValueError("Use the same measured cutoff for a cutoff_flips comparison.")
            for key, side, value in (("baseline", baseline, r), ("candidate", candidate, s)):
                unpaired[key] = None if value is None else dict(cutoff=value, count=side["metrics"]["cutoff_flips"])
    # Distinct fits can need distinct conversions. Changing the units of
    # one fixed predictor cannot establish a smaller error.
    a, b = baseline.get("model", {}), candidate.get("model", {})
    same_weights = a.get("tensors_sha256") and a["tensors_sha256"] == b.get("tensors_sha256")
    if a.get("program_sha256") and b.get("program_sha256"):
        # A different preset spelling can resolve to the same program.
        identity = ("program_sha256", "options_sha256")
        # A buffer edit can leave the predictor unchanged. Keep the units
        # fixed when comparing the same program and nonempty parameter set.
        params = a.get("parameters_sha256")
        if (a.get("options_sha256") and params and params != sha256().hexdigest()
                and params == b.get("parameters_sha256")):
            same_weights = True
    else:  # Earlier reports identify the definition by its configuration.
        identity = ("architecture", "config_sha256", "ff_id", "block_backend", "test_mode")
    conversions = _normalization_keys(baseline, baseline["metrics"])
    # Loading the same predictor through another backend or prediction
    # branch can change both execution fingerprints without changing units.
    # This also applies to a fixed initialization before fitting.
    # For mixed preset/document pairs only, old documents cannot prove
    # an override. Ask for a fresh report if changing the units matters.
    mixed = ("config_sha256" in a) != ("config_sha256" in b)
    defaults = all(side.get("uses_preset_defaults", mixed) for side in (a, b))
    same_source = (
        all(side.get("weights") in ("stored", "EMA") or str(side.get("weights")).startswith("untrained, seed ")
            for side in (a, b))
        and a.get("architecture") and a["architecture"] == b.get("architecture")
        and (defaults or a.get("definition_sha256") and a["definition_sha256"] == b.get("definition_sha256")
             or all(a.get(k) == b.get(k) for k in ("config_sha256", "ff_id")))
    )
    if (baseline["metrics"] and same_weights
            and (same_source or all(a.get(k) == b.get(k) for k in identity))
            and any(baseline.get(k) != candidate.get(k) for k, _ in conversions)):
        if mixed and any("config_sha256" in s and "uses_preset_defaults" not in s for s in (a, b)):
            raise ValueError("Reassess the older document to check --energy-scale and --energy-shift against a preset.")
        raise ValueError("Use the same --energy-scale and --energy-shift for the same model and weights.")
    # Only a shared program gives parameter names the same meaning. Older
    # reports record just the all-frozen flag checked above.
    if a.get("program_sha256") and a["program_sha256"] == b.get("program_sha256"):
        masks = [r.get("sample", {}).get("trainable_parameters_sha256") for r in (baseline, candidate)]
        if all(masks) and masks[0] != masks[1]:
            raise ValueError("Use the same trainable parameters for the same program.")
    delta = {k: v - baseline["metrics"][k] for k, v in candidate["metrics"].items()
             if not (unpaired and k == "cutoff_flips")}

    def checks(r):
        return dict({k: v["status"] for k, v in r["contracts"].items()}, continuity=r["continuity"]["status"])

    left, right = checks(baseline), checks(candidate)
    changes = {k: [left.get(k), right.get(k)] for k in sorted(left.keys() | right.keys())
               if left.get(k) != right.get(k)}
    result = dict(baseline=baseline["status"], candidate=candidate["status"], candidate_minus_baseline=delta,
                  changed_checks=changes, parameter_change=candidate["trainable_parameters"] - baseline["trainable_parameters"])
    if unpaired:
        result["unpaired_cutoff_flips"] = unpaired
    if "median_ms" in delta:
        result["timing"] = _paired_cost(baseline, candidate)
    if "total_parameters" in baseline and "total_parameters" in candidate:
        result["total_parameter_change"] = candidate["total_parameters"] - baseline["total_parameters"]
    # Equal counts or a shared seed do not imply equal parameters. Older
    # schema-1 reports only identify their combined evaluation tensors.
    if all(a.get(k) and b.get(k) for k in ("parameters_sha256", "buffers_sha256")):
        result["same_tensors"] = {k: a[k + "_sha256"] == b[k + "_sha256"] for k in ("parameters", "buffers")}
    # A checkpoint may already incorporate the affine conversion. Expose
    # unchecked defaults on both sides without guessing the intended units.
    unused = {side: pending for side, r in (("baseline", baseline), ("candidate", candidate))
              if (pending := _unused_normalization(r, delta))}
    if unused:
        result["unused_normalization"] = unused
    return result


def add_arguments(subparsers):
    from argparse import RawDescriptionHelpFormatter
    from textwrap import fill

    from ..certification.cli import model_arguments

    metrics = "\n".join(fill(", ".join(group), width=79, initial_indent=f"  {label:<20}", subsequent_indent=" "*22)
                        for label, group in _LIMITS.items())
    parser = subparsers.add_parser(
        "assess", usage="%(prog)s SOURCE [options]", formatter_class=RawDescriptionHelpFormatter,
        help="check one design against source rules and explicit budgets",
        description="Check a fixed potential. Start with the source alone. Add a checkpoint\n"
                    "and labeled frames for accuracy, or a separate trajectory for topology.",
        epilog=f"Metrics accepted by --limit\n{metrics}\n"
               "  For one transformation use ACTION_FIELD, e.g. rotation_Fa.\n"
               "  " + fill("Actions include " + ", ".join(_ACTIONS), width=76, subsequent_indent="  ") +
               "\n\nExamples\n  enerzyme assess schnet --block-backend recipe\n"
               "  enerzyme assess model.yaml --checkpoint fit.pt --dataset test.npz \\\n"
               "      --all-frames --limit force_mae=0.1 --require-pass --json\n"
               "  enerzyme assess model.yaml --trajectory path.npz --cutoff 5 --max-neighbors 12",
    )
    model_arguments(parser.add_argument_group("Model, frames and report"))
    controls = parser.add_argument_group("Observables and controls")
    controls.add_argument("--symmetry", choices=("E(3)", "SE(3)"), default="E(3)", help="E(3) includes inversion")
    controls.add_argument("--stress", action="store_true", help="include full stress on one periodic cell per step. "
                          "Set a reimage_E, reimage_Fa or reimage_stress limit to shift one atom by a lattice vector")
    controls.add_argument("--translation", type=float, nargs=3, metavar=("DX", "DY", "DZ"),
                          help="global shift in coordinate units for the dataset control (default .25 -.5 .75)")
    controls.add_argument("--graph-radius", type=float, help="build uncapped sparse inputs or declare an external radius")
    controls.add_argument("--control-frames", nargs="+", type=int, metavar="I",
                          help="limit transformations, device comparisons and timing to these selected indices")
    controls.add_argument("--check-batch", action="store_true", help="compare molecules alone and paired in both orders")
    controls.add_argument("--reference-device", help="compare a copy on this device (same device for a self-check)")
    controls.add_argument("--fusion-profile", type=Path, metavar="JSON",
                          help="evaluate with a saved calibration profile and its deployment budget")
    controls.add_argument("--precision-policy", type=Path, metavar="JSON",
                          help="replay a saved inference precision policy on this dataset in eval mode")
    controls.add_argument("--compare-fp64", action="store_true",
                          help="compare FP32 or mixed predictions and training gradients to FP64")
    events = parser.add_argument_group("Topology along a trajectory")
    events.add_argument("--trajectory", type=Path, help="NPZ with unwrapped R, z and optional cell. Uses all rows in file order.")
    events.add_argument("--cutoff", type=float, help="atomic boundary to probe or external swap radius")
    events.add_argument("--max-neighbors", type=int, metavar="K",
                        help="flag a cap, or test directed replacements with --trajectory and --cutoff alone")
    events.add_argument("--max-probes", type=int, help="limit crossings or swap candidates, zero counts only")
    steps = parser.add_argument_group("Units, training and cost")
    label_arguments(steps, stress=True)
    steps.set_defaults(energy_scale=None, energy_shift=None)
    steps.add_argument("--mode", choices=("frozen", "eval", "train", "md"),
                       help="default frozen, eval with --precision-policy. md compares the MD kernel setting "
                            "on and off without tracing kernel dispatch. "
                            "train checks gradients against zero targets even on labeled data unless --loss is set")
    steps.add_argument("--train-batch-size", type=int, default=1, metavar="N",
                       help="group controls in batches of N for loss gradients and training time")
    steps.add_argument("--repeats", type=int, default=0, help="time synchronized steps per graph or training batch")
    verdict = parser.add_argument_group("Decision and comparison")
    verdict.add_argument("--limit", action="append", default=[], metavar="METRIC=VALUE",
                         help="set an absolute upper limit, repeat for each metric below")
    verdict.add_argument("--require-pass", action="store_true", help="exit 1 for a failed or incomplete check")
    verdict.add_argument("--baseline", type=Path, help="compare a saved report on the same limits and inputs")


def _normalization_keys(report, metrics):
    """Conversions affecting the selected observables, including supervised derivatives."""
    loss = report.get("sample", {}).get("training_loss") or {}
    targets = loss.get("mean_square", {}) if any(k.endswith("_dL") for k in metrics) else {}
    if targets or any(k not in ("median_ms", "incremental_peak_mib", "cutoff_flips", "contact_unresolved")
                      and not k.endswith("_dL") for k in metrics):
        yield "energy_scale", "std"
    if "energy_mae_per_atom" in metrics or {"E", "E_per_atom"}.intersection(targets):
        yield "energy_shift", "mean"


def _unused_normalization(report, metrics):
    """Which unconfirmed defaults affect these measurements? Older files lack explicit unit choices."""
    stats = report.get("unused_normalization", report["model"].get("normalization", {}))
    unused = {}
    for key, name in _normalization_keys(report, metrics):
        default = 1 if name == "std" else 0
        if (report.get(key) == default and stats.get(name, default) != default
                and (name != "std" or stats[name] > 0)):
            unused[name] = stats[name]
    return unused


def _fp64_location(row):
    member = f"member {row['member']}  " if "member" in row else ""
    return (f"on frame {row['frame']}  call {row['repetition'] + 1}  {member}"
            f"component {row['index']} changed by {row['difference']:.5g}")


def _failure_location(sample, key):
    """Identify the measurement that crossed this limit, including a stable subset."""
    if row := sample.get("label_witnesses", {}).get(_LABEL_METRICS.get(key)):
        parts = [f"worst residual {row['error']:+.5g} on frame {row['frame']}"]
        if "atom" in row:
            parts.append(f"atom {row['atom']} {row['axis']}")
        if "component" in row:
            parts.append(f"component {row['component']}")
        return "  ".join(parts)
    if key in sample.get("fp64_predictions", {}):
        row = sample.get("partial_references", {}).get(key, sample["fp64_predictions"][key])
        return _fp64_location(row) if row else ""
    group, _, field = key.partition("_")
    if group == "batch" and (row := sample.get("batch_check", {}).get(field)):
        return f"on frame {row['frame']} (slot {row['slot']}) with frame {row['partner']}"
    if group in ("device", "kernel") and key in sample.get(group + "_witnesses", {}):
        return f"on frame {sample[group + '_witnesses'][key]}"
    prefix, _, field = key.rpartition("_")
    action = sample.get("symmetry_witnesses", {}).get(key, {}).get("action", prefix)
    if row := sample.get("control_maxima", {}).get(action, {}).get(field):
        location = f"on frame {row['frame']}"
        if action == "reimage":
            return (f"{location}  shift atom {row['atom']} by {row['shift']}  "
                    f"{row['incident_rows']} incident directed edges")
        return location + (f"  {action}" if action != prefix else "")
    return ""


def _summary(report):
    model, boundary = report["model"], report["continuity"]
    trainable = report["trainable_parameters"]
    counts = f"{trainable:,} trainable parameters"
    if report.get("total_parameters", trainable) != trainable:
        counts += f" of {report['total_parameters']:,} total"
    trajectory = report.get("contacts", report.get("swaps", {}))
    scope = "" if report.get("sample") or trajectory else "  source checks only"
    lines = [
        f"{report['status'].upper()}{scope}  {model['architecture']} ({model['weights']})  {counts}",
        "  ".join(f"{k}={v['status']}" for k, v in report["contracts"].items()),
    ]
    if scalars := report.get("embedding_inputs"):
        fields = ", ".join(f"{k} (per {v})" for k, v in scalars.items())
        lines.append(f"  Additional scalar inputs held fixed for derivatives: {fields}")
    if overlap := model.get("fit", {}).get("train_valid_overlap"):
        lines.append(f"  Training and validation share {overlap} distinct frame IDs.")
    if "molecular_pairs_in_cell" in report.get("review", ()):
        outputs = ", ".join(boundary["molecular_pair_outputs"])
        lines.append(f"  Molecular interactions in {outputs} ignore periodic images.")
    if fusion := report.get("fusion_policy"):
        lines.append(f"Fusion profile  {fusion['expected_calls']} calls  {fusion['workspace_bytes']} workspace bytes")
        if fusion.get("same_source") is False:
            lines.append("  The model configuration differs from calibration. Repeat the numerical controls.")
        if fusion.get("same_tensors") is False:
            lines.append("  Model tensors differ from calibration. Check warmup selections and fresh timings.")
        if changed := fusion.get("request_changes"):
            lines.append(f"  Recalibrate for the changed {', '.join(changed)} before estimating payback.")
    if policy := report.get("precision_policy"):
        lines.append(f"Precision policy {policy['selected']}  {policy['policy_sha256'][:12]}  current assessment only")
    scale, shift = report["energy_scale"], report["energy_shift"]
    unused = _unused_normalization(report, report["metrics"])
    if report["metrics"] and ((scale, shift) != (1, 0) or unused):
        lines.append(f"Prediction conversion  energy_scale={scale}  energy_shift={shift}")
        if unused:
            flags = {"std": "--energy-scale", "mean": "--energy-shift"}
            hints = [f"{k}={v} ({flags[k]} {k})" for k, v in unused.items()]
            lines.append("  Check units. Unused checkpoint values  " + "  ".join(hints))
    lines.extend(_source_reasons(report["contracts"], report.get("unsupported")))
    risks = report.get("branch_risks", {})
    if report.get("branch_risk_scope") == "source only":
        lines.append("  These sites belong to the source. Check the selected path on the failing input.")
    if sites := risks.get("scalar_cusps"):
        site = sites[0]
        lines.append(f"  Check {len(sites)} scalar norm sites for sign changes, starting at "
                     f"{site['source']} near {site['threshold']:g}. Repeat forces on a fixed graph.")
    if sites := risks.get("axial_cusps"):
        lines.append(f"  Check {len(sites)} axial projection sites near zero, starting at {sites[0]}.")
    lines.append(f"Local topology  {boundary['status']}")
    # A stack of repeated blocks can otherwise exhaust all three lines
    # with the same path. The detailed report keeps every block witness.
    paths = Counter()
    for issue in boundary["issues"]:
        row = issue["witness"]
        leg = f"leg={row['leg']}" if row.get("leg") else ""
        cutoff = f"cutoff={row['cutoff']}" if row.get("cutoff") is not None else ""
        condition = row.get("condition", {})
        threshold = condition.get("threshold", row.get("threshold"))
        switch = condition.get("kind", "")
        if threshold is not None:
            switch += f"={threshold:g}"
        cause = " ".join(filter(None, (row.get("graph"), leg, cutoff, row.get("role"), switch, row["reason"])))
        path = f"{cause}  {' -> '.join(row.get('path', []))}  {issue['advice'] or ''}".rstrip()
        paths[path] += issue["count"]
    for path, count in list(paths.items())[:3]:
        lines.append(f"  {path}" + (f"  ({count} checks)" if count > 1 else ""))
    if len(paths) > 3:
        lines.append(f"  {len(paths) - 3} more paths in continuity.issues")
    if boundary.get("proposed_edits"):
        lines.append("  Proposed edits change the potential and require retraining. No edits applied.")
    if "swaps" in report:
        obs = report["swaps"]
        lines.append(f"Directed rank-{obs['max_neighbors']} swaps  {obs['probed']}/{obs['replacements']} tested"
                     f"  {obs['excluded']} excluded, {obs['replacements'] - obs['examined']} unexamined")
        if obs["exclusions"]:
            lines.append("  " + "  ".join(f"{k}={v}" for k, v in obs["exclusions"].items()))
    if "contacts" in report:
        obs = report["contacts"]
        lines.append(f"Isolated crossings  {obs['isolated']}/{obs['events']} ({obs['coverage']})")
        if detail := obs.get("resolution"):
            lines.append(f"  FP64 switches  {detail['unresolved']}/{detail['tested']} unresolved"
                         f"  {detail['rechecked']} rechecked  {detail['confirmed']} confirmed at larger steps")
            if first := detail.get("first_unresolved"):
                lines.append(f"  First unresolved step {first['step']}  {first['reason']}")
        if "input_resolution" in obs:
            resolution = obs["input_resolution"]
            fmt = resolution["dtype"]
            if "distance_dtype" in resolution:
                fmt += " -> " + resolution["distance_dtype"]
            for row in resolution["summary"]:
                lines.append(f"  {fmt}  eps={row['eps']:g}  resolved {row['resolved']}/{row['tested']}"
                             f"  (rounded inputs in FP64 {row['rounded']}/{row['tested']})")
        if obs["coincident_groups"]:
            lines.append(f"  Measured together  {obs['coincident_groups']} group(s)  individual jumps unresolved")
    if "fit_id_matches" in trajectory:
        matches = "  ".join(f"{k} {v}" for k, v in trajectory["fit_id_matches"].items())
        lines.append("  Trajectory frame ID matches  " + (matches or "unverified (no source indices)"))
    if "sample" in report:
        data = report["sample"]
        fmt = data["dtype"]
        if "input_dtype" in data:
            fmt += f"  inputs {data['input_dtype']}"
            if "graph_after_geometry" in data:
                fmt += f"  after geometry {data['graph_after_geometry']}"
        fields = f" ({', '.join(data['labels'])})" if data.get("labels") else ""
        lines.append(f"{data['frames']} graph(s)  {data['target']['device']}  {fmt}  "
                     f"control frames {data['checked_frames']}  label errors {data['label_errors']}{fields}")
        if "reference_target" in data:
            scope = {True: "same-device copy only", False: "different device", None: "device identity unknown"}
            lines.append(f"  Reference {data['reference_target']['device']}  {scope[_same_device(data)]}")
        if issue := data.get("short_pair_issue"):
            lines.append(f"  Input pairs on frame {issue['frame']}  {issue['reason']}")
        if "fit_id_matches" in data:
            matches = "  ".join(f"{k} {v}" for k, v in data["fit_id_matches"].items())
            lines.append("  Checkpoint frame ID matches  " + (matches or "unverified (no source indices)"))
        if report.get("fusion_inputs_unverified"):
            lines.append("  Calibration inputs unavailable for overlap checks.")
        if "policy_graph_matches" in data:
            matches = "  ".join(f"{k} {v}" for k, v in data["policy_graph_matches"].items())
            lines.append("  Exact policy graph matches  " + (matches or "unverified"))
            if "policy_reordered_graph_matches" in data:
                reordered = "  ".join(f"{k} {v}" for k, v in data["policy_reordered_graph_matches"].items())
                lines.append("  Additional matches after reordering edges  " + reordered)
            else:
                lines.append("  Different edge orders can hide overlap in older policies.")
            if "policy_input_graph_matches" in data:
                casts = "  ".join(f"{k} {v}" for k, v in data["policy_input_graph_matches"].items())
                lines.append("  Additional matches at policy input precision  " + casts)
        if "prediction_failure" in data:
            w = data["prediction_failure"]
            batch = f" with frame {w['partner']} in slot {1 - w['slot']}" if "partner" in w else ""
            lines.append(f"  Non-finite {w['field']} on frame {w['frame']}  {w['action']}{batch}  "
                         f"index {w['index']} of shape {w['shape']}  {w['value']}  "
                         f"stopped after {w['completed_frames']} complete frames")
        if data["checked_frames"]:
            action = data["symmetry_witnesses"]["symmetry_Fa"]["action"]
            worst = data["control_maxima"][action]["Fa"]
            lines.append(f"Symmetry  frame {worst['frame']}  {action} on {worst['atoms']} atoms  "
                         f"force difference {worst['value']:.5g}  original norm {worst['reference_norm']:.5g}")
        if "translation" in data and (tuple(data["translation"]) != _TRANSLATION
                                      or data.get("unresolved_translation")
                                      or any(k.startswith("translation_") for k in report["limits"])):
            lines.append(f"  Translation {data['translation']} in input units")
            if row := data["control_maxima"].get("translation", {}).get("Fa"):
                lines.append(f"  At worst translated force on frame {row['frame']}  "
                             f"max input change relative to atom 0 {row['relative_input_max']:.5g}")
            if data.get("unresolved_translation"):
                lines.append(f"  No representable change on {data['unresolved_translation']} controls")
        if "reimage_frames" in data:
            lines.append(f"  Lattice shift of one atom on {data['reimage_frames']}/{data['checked_frames']} controls")
        for action, count in data.get("skipped_permutations", {}).items():
            lines.append(f"  {action} skipped on {count}/{data['checked_frames']} controls without a distinct order")
        if choices := _warmup_choices(data.get("timing", {}).get("graphs", ())):
            hits = sum(map(bool, choices))
            rules = sorted({op for group in choices for s in group for op in (s.get("operations") or [s["rule"]])})
            lines.append(f"  Policy selected on {hits}/{len(choices)} final warmups" + ("  " + ", ".join(rules) if rules else ""))
            sensitive = sum(any("startup_alternative" in event for event in selection) for selection in choices)
            if sensitive:
                lines.append(f"  First-call cost changes the ranking on {sensitive}/{len(choices)} warmups")
            misses = Counter()
            for row, selected in zip(data["timing"]["graphs"], choices, strict=True):
                if not selected:
                    observation = row["fusion_warmup"]
                    if observation.get("considered") == 0:
                        misses["no candidates reached the policy"] += 1
                    elif isinstance(observation.get("declined"), dict):
                        # Count each reason once per warmup, even if several
                        # alternatives missed for the same reason.
                        misses.update(observation["declined"].keys())
            if misses:
                lines.append("  Fallback warmups by reason (may overlap)  " +
                             ", ".join(f"{reason} {n}" for reason, n in misses.most_common()))
        if data.get("mode") == "md":
            lines.append("  MD setting  enabled vs disabled. Kernel dispatch was not traced.")
            if "median_speedup" in data.get("timing", {}):
                ratio = data["timing"]["median_speedup"]
                outcome = "enabled faster" if ratio > 1 else "enabled slower" if ratio < 1 else "tie"
                lines.append(f"  Median paired time ratio (disabled/enabled) {ratio:.5g}x  {outcome}")
        if "batch_check" in data:
            b = data["batch_check"]
            if "reason" in b:
                lines.append(f"  Batch check incomplete  {b['reason']}")
            if b["pairs"]:
                w = b["Fa"]
                lines.append(f"  Batch check  {b['pairs']} pairs in both orders  "
                             f"worst force on frame {w['frame']} (slot {w['slot']}) with {w['partner']}")
            if "disconnected" in b:
                lines.append(f"  Cross derivative unavailable on frame {b['disconnected']['frame']}")
        if "training_loss" in data:
            lines.append("  Training loss  weighted MSE against labels in model units "
                         f"{data['training_loss']['mean_square']}")
        elif data.get("mode") == "train":
            objective = "mean(E^2) + mean(Fa^2)"
            if "symmetry_stress" in report["metrics"]:
                objective += " + sum(stress^2)"
            hint = ". Use --loss for supervised gradients." if data.get("labels") else ""
            lines.append(f"  Training loss  zero targets in model units  {objective}{hint}")
        if "training_gradients" in data:
            if trainable and "stress" not in report["contracts"] and (tiles := report.get("local_energy_tiles")):
                if tiles["eligible"]:
                    lines.append("  E/F training can use local_energy_forces with whole receiver neighborhoods.")
                elif "aggregated sender" in tiles["reason"]:
                    lines.append("  " + tiles["reason"])

            def location(row):
                return f"frames {row['frames']}" if "frames" in row else f"frame {row['frame']}"

            rows = data["training_gradients"]
            if "failure" in rows:
                w = rows["failure"]
                lines.append(f"  Non-finite training {w['kind']} on {location(rows)}  "
                             f"{w['name']}[{w['index']}] = {w['value']}")
            elif "reason" in rows:
                where = ", ".join(rows["fields"]) if "fields" in rows else location(rows)
                lines.append(f"  Training comparison unavailable on {where}  {rows['reason']}")
            for key, g in rows.items():
                if not key.endswith("_dL"):
                    continue
                worst = g["worst"]
                if worst["error"] == 0:
                    # Every component ties at zero. The first index is arbitrary.
                    if key not in report["limits"] and key in report["metrics"]:
                        continue
                    detail = "all compared components agree"
                else:
                    ratio = "outside FP64 range" if g["relative_l2"] is None else f"{g['relative_l2']:.5g}"
                    detail = f"{worst['name']}[{worst['index']}]  relative L2 {ratio}"
                lines.append(f"  Training gradient {key}  {location(g)}  {detail}")
                if split := g.get("split"):
                    lines.append(f"    Signed error  loss signal {split['loss_signal']:+.5g}  "
                                 f"model response {split['model_response']:+.5g}")
                    if parts := split.get("loss_signal_by_output"):
                        values = "  ".join(f"{k} {v:+.5g}" for k, v in parts.items())
                        lines.append(f"    Loss signal by output  {values}")
                    if reason := split.get("by_output_unavailable"):
                        lines.append(f"    Loss signal by output unavailable  {reason}")
                if reason := g.get("split_unavailable"):
                    lines.append(f"    Gradient split unavailable  {reason}")
                samples = g.get("samples", ())
                if key in report["limits"] and samples:
                    counts = ", ".join(str(s["outside"]) for s in samples)
                    lines.append(f"    Components over limit per comparison  [{counts}] of {g['elements']}")
            for key, row in data.get("loss_signals", {}).items():
                signal = f"{row['parameter']} (peak {row['peak']:.5g})" if row["active"] else row["reason"]
                lines.append(f"  {key} loss gradient on {location(row)}  {signal}")
        gaps = data.get("fp64_predictions", {})
        if gaps and gaps.keys().isdisjoint(report["exceeded"]) and "fp64_Fa" not in data.get("partial_references", {}):
            row = gaps["fp64_Fa"]
            lines.append(f"  Original pose vs FP64  force gap {row['value']:.5g} {_fp64_location(row)}")
        for key, stable in data.get("partial_references", {}).items():
            if stable is None:
                lines.append(f"  No stable reference for {key}")
            else:
                where = f"frames {stable['frames']}" if "frames" in stable else f"frame {stable['frame']}"
                lines.append(f"  {key} with stable references only  {_comparison_gap(stable):.5g} on {where}")
        if "fp64_control" in data:
            split = data["fp64_control"]
            member = f"member {split['member']}  " if "member" in gaps.get("fp64_Fa", {}) else ""
            lines.append(f"  Force replay on frame {split['frame']}  {split['action']}  {member}"
                         f"FP64 residual {split['promoted']:.5g}  input rounding {split['input_rounding']:.5g}  "
                         f"execution {split['execution']:.5g}  (vector contributions can cancel)")
        if "zero_force_controls" in report["review"]:
            lines.append("All tested poses have zero force. Check an off-equilibrium input and the output head.")
        if "gradient_probe" in data:
            probe = data["gradient_probe"]
            lines.append(f"Frame {probe['frame']}  CPU FP64 omitted force response  "
                         + (f"{probe['omitted_Fa']:.5g}" if "omitted_Fa" in probe else probe["reason"]))
    # Rounding a budgeted value can make a strict violation look like a tie.
    values = [f"{k}={v}" if k in report["limits"] else f"{k}={v:.5g}"
              for k, v in report["metrics"].items() if k not in report["exceeded"]]
    if values:
        lines.append("  ".join(values))
    if "comparison_skipped" in report:
        lines.append(f"Comparison skipped  {report['comparison_skipped']}")
    if "comparison" in report:
        diff = report["comparison"]
        change = f"trainable parameter change {diff['parameter_change']:+,}"
        if diff.get("total_parameter_change", diff["parameter_change"]) != diff["parameter_change"]:
            change += f"  total parameter change {diff['total_parameter_change']:+,}"
        lines.append(f"Baseline {diff['baseline']}  {change}")
        if "same_tensors" in diff:
            lines.append("Tensor comparison  " + "  ".join(
                f"{k}={'same' if same else 'changed'}" for k, same in diff["same_tensors"].items()))
        for name, (old, new) in diff["changed_checks"].items():
            lines.append(f"  {name}  {old} -> {new}")
        if counts := diff.get("unpaired_cutoff_flips"):
            for side, row in counts.items():
                value = f"{row['count']} at cutoff {row['cutoff']}" if row else "unavailable"
                lines.append(f"  Unpaired cutoff_flips  {side}  {value}")
        for side, pending in diff.get("unused_normalization", {}).items():
            lines.append(f"  Check {side} units before using the change. Unused " + ", ".join(pending))
        if timing := diff.get("timing"):
            lines.append(f"  Mean of step medians  {timing['baseline_mean_ms']:.5g} -> "
                         f"{timing['candidate_mean_ms']:.5g} ms  faster on "
                         f"{timing['faster_steps']}/{timing['steps']} steps")
            if payback := timing.get("calibration_payback"):
                if "reason" in payback:
                    lines.append("  No calibration payback estimate  " + payback["reason"])
                else:
                    lines.append(f"  Estimated calibration payback on this mix  {payback['break_even_calls']} calls  "
                                 f"{payback['speedup_at_expected_calls']:.4g}x at the requested horizon")
            if mix := timing.get("selection_mix"):
                lines.append(f"  Mean savings  selected {mix['selected_saving_ms']:+.5g} ms  "
                             f"fallback {mix['fallback_saving_ms']:+.5g} ms  "
                             f"setup {mix['setup_ms_per_call']:.5g} ms/call")
                if "equal_cost_fraction" in mix:
                    lines.append(f"  Equal cost near {mix['equal_cost_fraction']:.3%} selected calls "
                                 "if each group's mean saving holds")
        if diff["candidate_minus_baseline"]:
            lines.append("Change  " + "  ".join(f"{k}={v:+.5g}" for k, v in diff["candidate_minus_baseline"].items()))
    sample = report.get("sample", {})
    for key in report["exceeded"]:
        line = f"Exceeded  {key}={report['metrics'][key]} > {report['limits'][key]}"
        if where := _failure_location(sample, key):
            line += "  " + where
        lines.append(line)
    for key in ("invalid", "missing", "review"):
        if report.get(key):
            lines.append(f"{key.capitalize()}  {', '.join(report[key])}")
    return "\n".join(lines)


def run(args):
    import sys
    import yaml

    from ..certification.cli import _limits, _model_options
    from ..models.mp.calibration import LOSS_FIELDS

    try:
        report = assess(
            args.source, **_model_options(args), dataset=args.dataset, indices=args.frames, all_frames=args.all_frames,
            symmetry=args.symmetry, trajectory=args.trajectory, cutoff=args.cutoff, max_neighbors=args.max_neighbors,
            translation=args.translation, fusion_profile=args.fusion_profile,
            graph_radius=args.graph_radius, max_probes=args.max_probes, control_indices=args.control_frames,
            energy_scale=args.energy_scale, energy_shift=args.energy_shift,
            repeats=args.repeats, mode=args.mode, reference_device=args.reference_device, compare_fp64=args.compare_fp64,
            limits=_limits(args.limit, _LIMIT_NAMES), stress=args.stress, precision_policy=args.precision_policy,
            loss_weights=_limits(args.loss, LOSS_FIELDS) if args.loss else None,
            check_batch=args.check_batch, train_batch_size=args.train_batch_size,
        )
        if args.baseline:
            baseline = json.loads(args.baseline.read_text(encoding="utf8"))
            if failure := _comparison_failure(report):
                report["comparison_skipped"] = failure
            else:
                try:
                    report["comparison"] = compare_assessments(baseline, report)
                except _IncompleteCandidate as exc:
                    report["comparison_skipped"] = str(exc)
        encoded = json.dumps(report, allow_nan=False, indent=2)
        if args.output:
            with args.output.open("x", encoding="utf8") as stream:
                print(encoded, file=stream)
        print(encoded if args.json else _summary(report))
        return int(args.require_pass and report["status"] != "pass")
    except (ValueError, TypeError, KeyError, OverflowError, RuntimeError, OSError, ImportError, yaml.YAMLError) as error:
        if args.json:
            print(json.dumps(dict(status="error", error=str(error))))
        else:
            print(f"Assessment error  {error}", file=sys.stderr)
        return 2
