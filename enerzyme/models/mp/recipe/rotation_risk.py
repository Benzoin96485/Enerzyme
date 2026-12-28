"""Rotation and drift risk tests with predeclared sampling plans."""

from fractions import Fraction
import math

import numpy as np
import torch

from ....certification._dyadic import DISTANCE_RULE, squared_gap_exceeds
from ....certification.inputs import _fixed_scope
from ..precision_identity import numerical_target
from .precision_report import (
    _check_seed, _control, _dtypes, _fixed_execution, _format, _fp64_fields, _haar, _member_rows, _needs_split,
    _fixed_fields, _pair, _run, _tail, _validate_graph,
)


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


def _validate_limits(thresholds, reference, fp64_mode):
    keys = {"rotation_E", "rotation_Fa"}
    keys.update("fp64_"+k for k in _fp64_fields(fp64_mode))
    if reference is not None:
        keys.update(("change_E", "change_Fa"))
    if not isinstance(thresholds, dict) or not thresholds or any(
        k not in keys or type(v) not in (float, int) or not math.isfinite(v) or v < 0
        for k, v in thresholds.items()
    ):
        raise ValueError("Specify finite nonnegative rotation limits and supply a reference for change limits.")


def _check_frame_sampling(mode):
    if type(mode) is not str or mode not in ("all", "uniform"):
        raise ValueError("Choose frame_sampling='all' or 'uniform'.")


def _trials(frames, layout, sampler, pairs, rng, early):
    """Keep the same random experiment while limiting ATen graph recapture.

    Decide the evaluation order from input layouts alone. Never select a
    trace from a random pose. Each tile contains complete trials, sharing
    the same two rotations across the specified frames within a trial.
    """
    order = range(frames)
    if layout is not None and sampler is None:
        order = sorted(order, key=layout.__getitem__)
    start = 0
    # Allow the first failure to discard a bad candidate immediately.
    width = 1 if early or layout is None else 128
    while start < pairs:
        size = min(width, pairs-start)
        poses = [(_haar(rng), _haar(rng)) for _ in range(size)]
        if sampler is None:
            work = ((i, k) for k in order for i in range(size))
        else:
            work = [(i, int(sampler.integers(frames))) for i in range(size)]
            if layout is not None:
                work.sort(key=lambda x: layout[x[1]])
        yield start, poses, work
        start += size
        if layout is not None:
            width = min(128, 8*width)


def _separated(left, right, squared_limit):
    """Exact comparison on stored aligned values, even across a norm rounding tie."""
    if left.shape != right.shape:
        raise ValueError("The energy or force shape changed between poses.")
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError("Non-finite aligned prediction.")
    a, b = _member_rows(left), _member_rows(right)
    return any(squared_gap_exceeds(x, y, squared_limit) for x, y in zip(a, b, strict=True))


def _replacement_floor(q):
    """Invert q <= p + b(1-b), maximized over drift risk 0 <= b <= p.

    A source pair separated by more than r + 2c forces a failure at
    the candidate (probability p) or a drift failure at the second
    pose alone. Given frame X, the latter has probability at most
    b_X(1-b_X), hence at most b(1-b) after averaging over frames.
    For all-frame trials, b is the union drift risk at one pose.
    """
    return q/(1 + math.sqrt(1-q)) if q <= .75 else q - .25


def _source_limit(hits, pairs, confidence, comparisons):
    """One-sided Clopper–Pearson lower limit at a predeclared sample size."""
    from scipy.special import betainccinv, betaincinv

    if not hits:
        return 0.
    if comparisons == 1:
        q = betainccinv(hits, pairs-hits+1, confidence)
    else:
        # Work in the lower tail so that 1 - alpha cannot round to one.
        q = betaincinv(hits, pairs-hits+1, (1-confidence)/comparisons)
    if not 0 <= q <= 1:
        raise ArithmeticError("Could not resolve the one-sided binomial lower limit.")
    return float(q)


def _conflicts(model, graphs, limits, *, plan, seed, confidence, frame_sampling, max_probability):
    """Use one random stream and split the error probability across all planned looks."""
    fmt = _format(model)
    sampler = np.random.Generator(np.random.PCG64(seed)) if frame_sampling == "uniform" else None
    rng = torch.Generator().manual_seed(seed)
    cuts = {k: (Fraction(limits["rotation_"+k]) + 2*Fraction(limits["change_"+k]))**2
            for k in ("E", "Fa") if "rotation_"+k in limits}
    counts = dict.fromkeys(cuts, 0)
    visits = [0]*len(graphs)
    members, hits, drawn = None, 0, 0
    looks = []
    with _fixed_execution(fmt, models=(model,)):
        for end in plan:
            for _, poses, work in _trials(len(graphs), None, sampler, end-drawn, rng, False):
                separated = [set() for _ in poses]
                for i, frame in work:
                    visits[frame] += 1
                    left, right = (_run(model, graphs[frame], fmt, pose) for pose in poses[i])
                    if members is not None and len(left[0]) != members:
                        raise ValueError("The number of ensemble members changed between samples.")
                    members = len(left[0])
                    for k, a, b in zip(("E", "Fa"), left, right, strict=True):
                        if k in cuts and _separated(a, b, cuts[k]):
                            separated[i].add(k)
                for hit in separated:
                    hits += bool(hit)
                    for k in hit:
                        counts[k] += 1
            drawn = end
            q = _source_limit(hits, end, confidence, len(plan))
            looks.append(dict(pairs=end, separated_pairs=hits, source_probability_lower=q,
                              probability_lower=_replacement_floor(q)))
            if looks[-1]["probability_lower"] > max_probability:
                break
    result = dict(**looks[-1], separated_by_field=counts, pairs_per_frame=visits, members=members)
    if len(plan) > 1:
        result.update(planned_pairs=plan[-1], check_at=list(plan[:-1]), stopped_early=drawn < plan[-1],
                      comparisons=len(plan), alpha=(1-confidence)/len(plan), looks=looks)
    return result


def _events(model, graphs, thresholds, *, reference, pairs, seed, stop=None, frame_sampling="all", fp64_mode="model"):
    """One independent pair per trial, testing every metric together.

    'stop' can discard a candidate. Never report a fixed-n confidence
    interval for a discarded prefix.
    """
    _check_frame_sampling(frame_sampling)
    fmt = _format(model)
    ref = _format(reference) if reference is not None else None
    # Keep both draws in _trials so first poses match runs with rotation limits.
    rotation = any(k.startswith("rotation_") for k in thresholds)
    check = any(k.startswith("fp64_") for k in thresholds)
    promoted, control = _control(model, graphs, check, fp64_mode, split_vjp=_needs_split(thresholds))
    layout = promoted.layout_groups(graphs) if check and fp64_mode != "model" else None
    rng = torch.Generator().manual_seed(seed)
    # Local generators keep the pose stream identical across designs.
    # Draw with replacement so the failure indicators are iid under
    # the sampling assumptions even when a frame is visited repeatedly.
    sampler = np.random.Generator(np.random.PCG64(seed)) if frame_sampling == "uniform" else None
    visits = [0]*len(graphs)
    counts = dict.fromkeys(thresholds, 0)
    maxima = dict.fromkeys(thresholds, 0.)
    failures = 0
    worst = {}
    members = None
    with _fixed_execution(fmt, ref, models=(model, reference, promoted)):
        for start, poses, work in _trials(len(graphs), layout, sampler, pairs, rng, stop is not None):
            hits = [set() for _ in poses]
            for i, frame in work:
                visits[frame] += 1
                row, size = _pair(model, graphs[frame], fmt, *poses[i], reference, ref, promoted=promoted,
                                  rotation=rotation)
                if members is not None and size != members:
                    raise ValueError("The number of ensemble members changed between samples.")
                members = size
                for metric, limit in thresholds.items():
                    value = row[metric]
                    if value > limit:
                        hits[i].add(metric)
                    # Report the earliest pair and frame even if layouts ran out of order.
                    previous = worst.get(metric)
                    if (previous is None or value > maxima[metric]
                            or (value == maxima[metric] and (start+i, frame) < (previous["pair"], previous["frame"]))):
                        maxima[metric] = value
                        worst[metric] = dict(pair=start+i, frame=frame)
            completed = start+len(poses)
            for hit in hits:
                failures += bool(hit)
                for metric in hit:
                    counts[metric] += 1
            if any(hits) and stop is not None and stop(failures):
                break
    return dict(pairs=completed, planned_pairs=pairs, seed=seed, frames=len(graphs),
                frame_sampling=frame_sampling, frame_pairs=sum(visits), pairs_per_frame=visits,
                complete=completed == pairs, failures=failures, thresholds=dict(thresholds),
                exceedances=counts, maxima=maxima, worst=worst, force_norm="frobenius",
                members=members, member_reduction="maximum_per_metric", distance_rule=DISTANCE_RULE,
                candidate=dict(**numerical_target(fmt[0]), **_dtypes(model, fmt)), fp64_control=control,
                reference=dict(**numerical_target(ref[0]), **_dtypes(reference, ref)) if ref else None)


def measure_rotation_risk(model, data, *, thresholds, reference=None, max_probability=.05,
                          confidence=.95, pairs=None, seed=419, comparisons=1, early_reject=False,
                          frame_sampling="all", fp64_mode="model"):
    """Test a joint failure budget on a fixed graph or fixed collection of graphs.

    A trial fails if any requested metric on any tested graph exceeds
    its absolute threshold. Each trial draws two independent Haar rotations
    and evaluates the second only for rotation limits. By default a trial
    visits every graph. With frame_sampling="uniform", each
    trial tests one frame drawn uniformly with replacement. This estimates
    mean risk over the supplied frames and can miss a rare bad frame.
    Reference drift and optional fp64_E or fp64_Fa comparisons use the
    first pose. The pair counts track trials and frame visits. Trace
    checked_poses counts first-pose comparisons. Each norm of aligned stored
    differences is rounded up to binary64 so a strict exceedance cannot round
    down to a tie.
    The promoted copy retains the candidate's stored inputs
    and tensors. These measurements have no exact-arithmetic guarantee.
    Select fp64_mode="trace" for an ATen replay with rounded literals.
    Both trace modes support fp64_forward_Fa and fp64_reverse_Fa limits
    at the saved-operand cut. With eager_trace the cut applies to the
    eager control. Use fp64_dispatch_E and fp64_dispatch_Fa to check
    the additional dispatch gap.
    Use "eager_trace" to request eager kernels and math SDPA in the control alone.
    Confidence applies to this single union event, conditional on the
    graphs, weights and execution policy. 'comparisons' allocates equal
    error probability across a predeclared set of validation candidates.
    """
    minimum = rotation_pairs(max_probability, confidence, comparisons=comparisons)
    if pairs is None:
        pairs = minimum
    _check_seed(seed)
    if type(pairs) is not int or pairs < 1 or type(early_reject) is not bool:
        raise ValueError("Use a positive pair count and boolean early_reject.")
    _validate_limits(thresholds, reference, fp64_mode)
    graphs = (data,) if isinstance(data, dict) else tuple(data)
    if not graphs:
        raise ValueError("Provide at least one graph.")
    scalars = _fixed_fields(model, reference)
    for graph in graphs:
        _validate_graph(graph, scalars)
    alpha = (1-confidence)/comparisons

    def impossible(failures):
        # Monotone in failures for fixed n. A stopped candidate cannot
        # pass even if every remaining trial would have succeeded.
        return _tail(failures, pairs, alpha) > max_probability

    result = _events(model, graphs, thresholds, reference=reference, pairs=pairs, seed=seed,
                     stop=impossible if early_reject else None, frame_sampling=frame_sampling, fp64_mode=fp64_mode)
    upper = _tail(result["failures"], pairs, alpha) if result["complete"] else None
    event = ("Each trial checks any requested metric on all supplied graphs."
             if frame_sampling == "all" else
             "Each trial independently draws one uniform frame with replacement (NumPy PCG64). "
             "Risk is averaged over the supplied frames. Individual frames can have larger risks.")
    return dict(**result, accepted=upper is not None and upper <= max_probability,
                max_probability=max_probability, probability_upper=upper, confidence=confidence,
                comparisons=comparisons, alpha=alpha, minimum_zero_failure_pairs=minimum,
                method="clopper_pearson_joint_event",
                assumption="Independent Haar pairs, fixed graphs and execution, thresholds chosen before sampling. "
                           f"{event} No bound on unseen configurations or worst-case rotations."
                           + _fixed_scope(scalars))
