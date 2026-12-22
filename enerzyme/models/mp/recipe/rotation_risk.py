"""Fixed-sample tests for one predeclared rotation and drift failure event."""

import math

import torch

from ..fusion_cost import target
from .precision_report import _fixed_execution, _format, _haar, _pair, _tail, _validate_graph


def _probability(value, name):
    if type(value) not in (int, float) or not 0 < value < 1:
        raise ValueError(f"{name} must be strictly between zero and one.")


def rotation_pairs(max_probability, confidence=.95, *, comparisons=1):
    """Minimum fixed count that can pass with zero observed failures."""
    _probability(max_probability, "max_probability")
    _probability(confidence, "confidence")
    if type(comparisons) is not int or comparisons < 1:
        raise ValueError("comparisons must be a positive integer.")
    alpha = (1-confidence)/comparisons
    n = max(1, math.ceil(math.log(alpha)/math.log1p(-max_probability)))
    # Keep the suggested count consistent with the floating comparison
    # near an integral boundary.
    return n + int(_tail(0, n, alpha) > max_probability)


def _validate_limits(thresholds, reference):
    keys = {"rotation_E", "rotation_Fa"}
    if reference is not None:
        keys.update(("change_E", "change_Fa"))
    if not isinstance(thresholds, dict) or not thresholds or any(
        k not in keys or type(v) not in (float, int) or not math.isfinite(v) or v < 0
        for k, v in thresholds.items()
    ):
        raise ValueError("Specify finite nonnegative rotation limits and supply a reference for change limits.")


def _events(model, graphs, thresholds, *, reference, pairs, seed, stop=None):
    """One independent pair per trial shared by all frames and metrics.

    'stop' can discard a candidate. Never report a fixed-n confidence
    interval for a discarded prefix.
    """
    fmt = _format(model)
    ref = _format(reference) if reference is not None else None
    rng = torch.Generator().manual_seed(seed)
    counts = dict.fromkeys(thresholds, 0)
    maxima = dict.fromkeys(thresholds, 0.)
    failures = 0
    worst = {}
    members = None
    with _fixed_execution(fmt, ref):
        for index in range(pairs):
            q1, q2 = _haar(rng), _haar(rng)
            hit = set()
            for frame, data in enumerate(graphs):
                row, size = _pair(model, data, fmt, q1, q2, reference, ref)
                if members is not None and size != members:
                    raise ValueError("The number of ensemble members changed between samples.")
                members = size
                for metric, limit in thresholds.items():
                    value = row[metric]
                    if value > limit:
                        hit.add(metric)
                    if value > maxima[metric] or metric not in worst:
                        maxima[metric] = value
                        worst[metric] = dict(pair=index, frame=frame)
            failures += bool(hit)
            for metric in hit:
                counts[metric] += 1
            if hit and stop is not None and stop(failures):
                break
    return dict(pairs=index+1, planned_pairs=pairs, seed=seed, frames=len(graphs),
                complete=index+1 == pairs, failures=failures, thresholds=dict(thresholds),
                exceedances=counts, maxima=maxima, worst=worst, force_norm="frobenius",
                members=members, member_reduction="maximum_per_metric",
                candidate=dict(**target(fmt[0]), dtype=str(fmt[1])),
                reference=dict(**target(ref[0]), dtype=str(ref[1])) if ref else None)


def measure_rotation_risk(model, data, *, thresholds, reference=None, max_probability=.05,
                          confidence=.95, pairs=None, seed=419, comparisons=1, early_reject=False):
    """Test a joint failure budget on a fixed graph or fixed collection of graphs.

    A trial fails if *any* requested metric on *any* supplied graph exceeds
    its absolute threshold. The same two independent Haar rotations are
    used on every graph in one trial. Reference drift uses the first pose.
    Confidence applies to this single union event, conditional on the
    graphs, weights and execution policy. 'comparisons' allocates equal
    error probability across a predeclared set of validation candidates.
    """
    minimum = rotation_pairs(max_probability, confidence, comparisons=comparisons)
    if pairs is None:
        pairs = minimum
    if (type(pairs) is not int or pairs < 1 or type(seed) is not int or not 0 <= seed < 2**63
            or type(early_reject) is not bool):
        raise ValueError("Use a positive pair count, a nonnegative 63-bit seed and boolean early_reject.")
    _validate_limits(thresholds, reference)
    graphs = (data,) if isinstance(data, dict) else tuple(data)
    if not graphs:
        raise ValueError("Provide at least one graph.")
    for graph in graphs:
        _validate_graph(graph)
    alpha = (1-confidence)/comparisons

    def impossible(failures):
        # Monotone in failures for fixed n. A stopped candidate cannot
        # pass even if every remaining trial would have succeeded.
        return _tail(failures, pairs, alpha) > max_probability

    result = _events(model, graphs, thresholds, reference=reference, pairs=pairs, seed=seed,
                     stop=impossible if early_reject else None)
    upper = _tail(result["failures"], pairs, alpha) if result["complete"] else None
    return dict(**result, accepted=upper is not None and upper <= max_probability,
                max_probability=max_probability, probability_upper=upper, confidence=confidence,
                comparisons=comparisons, alpha=alpha, minimum_zero_failure_pairs=minimum,
                method="clopper_pearson_joint_event",
                assumption="Independent Haar pairs, fixed graphs and execution, thresholds chosen before sampling. "
                           "The event is a failure of any requested metric on any supplied graph. "
                           "No bound on unseen configurations or worst-case rotations.")
