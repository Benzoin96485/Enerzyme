"""Multi-output weighted Clebsch–Gordan contractions.

For one ordered pair of slots we have X[e,u,i], Y[e,v,j], and one
W[...,u,v] or W[...,u,v,w] per path. Concatenate the angular projection columns
before applying the independent channel weights. The sample axis may
represent edges, nodes or triplets.
"""

from math import sqrt

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

from ..ops.scatter import scatter_sum


def _project(x, y, bank, outer):
    # Keep v explicit until the weight consumes it. The common v=1
    # case avoids transposing an intermediate on the sample axis.
    a, b, columns = bank.shape
    if outer:
        pairs = x[:, :, None, :, None] * y[:, None, :, None, :]
        return pairs.flatten(-2) @ bank.flatten(0, 1)
    right = y @ bank.transpose(0, 1).flatten(1)
    if y.shape[1] == 1:
        return torch.bmm(x, right.reshape(x.shape[0], a, columns)).unsqueeze(2)
    matrix = right.unflatten(-1, (a, columns)).transpose(1, 2).flatten(2)
    return torch.bmm(x, matrix).unflatten(-1, (y.shape[1], columns))


def _compatible(layer, tp, plan):
    """Require the expected live instruction order and coefficient storage."""
    if (
        (getattr(layer, "use_bias", False) and not plan.get("rescale"))
        or not hasattr(tp, "_specialized_code")
        or not hasattr(tp, "_compiled_main_left_right")
        or tp.shared_weights != plan["shared"]
        or len(tp.instructions) != sum(map(len, plan["slots"]))
    ):
        return False
    full = "output" in plan
    if plan.get("conditioning") and not tp._specialized_code:
        return False
    kernel = tp._compiled_main_left_right
    for i, j, u, v, a, b, terms in plan["groups"]:
        for path, slot, _, width, name in terms:
            inst = tp.instructions[path]
            if (
                inst.connection_mode != ("uvw" if full else "uvu")
                or not inst.has_weight
                or inst.path_shape
                != ((u, v, plan["output"][slot][0]) if full else (u, v))
                or (inst.i_in1, inst.i_in2, inst.i_out) != (i, j, slot)
            ):
                return False
            if not (tp._specialized_code and 1 in (a, b, width)) and not hasattr(
                kernel, name
            ):
                return False
    return True


def _pool_paths(results, paths, index, size):
    """Pool the paths of a single left term, then keep only node views."""
    if len(paths) == 1:
        p = paths[0]
        results[p] = scatter_sum(results[p], index, size)
        return
    rows = [results[p] for p in paths]
    pooled = scatter_sum(torch.cat(rows, -1), index, size)
    for p, part in zip(paths, pooled.split([row.shape[-1] for row in rows], -1)):
        results[p] = part


def _channel_mix(value, weight, channels):
    value = value.flatten(1, 2)
    matrix = weight.unflatten(-1, (value.shape[1], channels)).transpose(-1, -2)
    return (matrix @ value).flatten(1)


def _conditioned(x, y, bank, terms, plan, tp, species, result):
    # Only a proven unit scalar or one-hot vector eliminates the
    # sum over v. Dense embeddings must retain all gradients.
    u, a = x.shape[1:]
    if plan["conditioning"] == "scalar":
        x = x * y.unsqueeze(-1)
    for path, slot, start, _, _ in terms:
        w = plan["output"][slot][0]
        v = tp.instructions[path].path_shape[1]
        matrix = bank.narrow(0, start, u * v * w).reshape(u, v, w)
        if plan["conditioning"] in ("unit", "scalar"):
            matrix = matrix[:, 0, :]
        elif plan["conditioning"] == "species":
            matrix = matrix.transpose(0, 1).index_select(0, species.reshape(-1).long())
        else:
            matrix = (y @ matrix.transpose(0, 1).flatten(1)).unflatten(-1, (u, w))
        mixed = matrix.transpose(-1, -2) @ x
        scale = tp.instructions[path].path_weight / sqrt(a)
        result[path] = (mixed if scale == 1 else mixed * scale).flatten(1)


def _original(layer, left, right, weights, plan, index, size, window):
    from ..fusion_cost import declined

    declined("recipe_contractions")
    if plan.get("rescale") and hasattr(layer, "forward_tp_rescale_bias"):
        # Some native owners also contain a gate after the product.
        out = layer.forward_tp_rescale_bias(left, right)
    else:
        out = layer(left, right) if weights is None else layer(left, right, weights)
    if window is not None:
        out = out * window
    return out if index is None else scatter_sum(out, index, size)


def weighted_product(
    layer,
    left,
    right,
    weights,
    plan,
    *,
    species=None,
    index=None,
    size=None,
    window=None,
):
    """Execute a checked schedule against the original e3nn module.

    Coefficients, normalization and weights are read on every call. A
    specialized scalar e3nn path omits its Wigner buffer altogether.
    """
    tp = getattr(layer, "tp", layer)
    conditioning = plan.get("conditioning")
    if (
        not _compatible(layer, tp, plan)
        or (conditioning == "species" and species is None)
        or (conditioning in ("unit", "species") and right.requires_grad)
    ):
        return _original(layer, left, right, weights, plan, index, size, window)
    full = "output" in plan
    if plan["shared"]:
        weights = tp.weight
    if window is not None:
        if sum(plan["left"]) <= sum(plan["right"]):
            left = left * window
        else:
            right = right * window
    xs = left.split(plan["left"], -1)
    ys = right.split(plan["right"], -1)
    result = [None] * len(tp.instructions)
    kernel = tp._compiled_main_left_right
    # Only row-independent channel mixing commutes with a reduction.
    # The scalar envelope above leaves shared weights row independent.
    # Empty scatter_sum returns a detached zero. Mixing it with a shared
    # matrix afterwards would turn an unused weight's grad=None into zeros.
    pool_first = (
        index is not None
        and full
        and plan["shared"]
        and not statically_known_true(index.numel() == 0)
    )
    pool_last = index is not None and not pool_first
    pending = []
    previous = None
    for i, j, u, v, a, b, terms in plan["groups"]:
        if pool_last:
            if previous != i and pending:
                _pool_paths(result, pending, index, size)
                pending = []
            pending.extend(term[0] for term in terms)
            previous = i
        x = xs[i].unflatten(-1, (u, a))
        if conditioning:
            _conditioned(x, right, weights, terms, plan, tp, species, result)
            continue
        y = ys[j].unflatten(-1, (v, b))
        if tp._specialized_code and (a == 1 or b == 1):
            # Multiplication by a scalar irrep needs no angular matrix.
            value = x.unsqueeze(2) * y.unsqueeze(1)
            if pool_first:
                value = scatter_sum(value, index, size)
            scales = (
                tp.instructions[path].path_weight / sqrt(max(a, b))
                for path, *_ in terms
            )
            values = tuple(value if scale == 1 else value * scale for scale in scales)
        else:
            banks = []
            for path, _, _, width, name in terms:
                scale = tp.instructions[path].path_weight
                if tp._specialized_code and width == 1:
                    coefficient = torch.eye(
                        a, dtype=x.dtype, device=x.device
                    ).unsqueeze(-1)
                    scale /= sqrt(a)
                else:
                    coefficient = getattr(kernel, name)
                banks.append(coefficient if scale == 1 else coefficient * scale)
            bank = banks[0] if len(banks) == 1 else torch.cat(banks, dim=-1)
            # Free individual scaled blocks before the factored schedule
            # packs its transpose of the concatenated coefficients.
            del banks
            projected = _project(x, y, bank, full or plan["method"] == "project_uvu")
            if pool_first:
                projected = scatter_sum(projected, index, size)
            values = projected.split([term[3] for term in terms], -1)
        for (path, slot, start, _, _), value in zip(terms, values):
            if full:
                w = plan["output"][slot][0]
                weight = weights.narrow(-1, start, u * v * w)
                result[path] = _channel_mix(value, weight, w)
                continue
            weight = weights.narrow(-1, start, u * v)
            if v == 1:
                weighted = value.squeeze(2) * weight.unsqueeze(-1)
            else:
                weight = weight.unflatten(-1, (u, v))
                weighted = (value * weight.unsqueeze(-1)).sum(2)
            result[path] = weighted.flatten(1)
    if pending:
        _pool_paths(result, pending, index, size)
    # Path order also fixes the summation order for a shared accumulator.
    outputs = []
    for slot, indices in enumerate(plan["slots"]):
        if not indices:
            w, k = plan["output"][slot]
            outputs.append(
                left.new_zeros((left.shape[0] if index is None else size, w * k))
            )
            continue
        total = result[indices[0]]
        for position in indices[1:]:
            total = total + result[position]
        outputs.append(total)
    out = torch.cat(outputs, -1)
    if getattr(layer, "use_bias", False):
        for span, bias in zip(layer.bias_slices, layer.bias):
            out.narrow(1, span.start, span.stop - span.start).add_(bias)
    return out
