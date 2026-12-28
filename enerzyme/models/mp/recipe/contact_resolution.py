"""Empirical evidence at a radius. This module never supplies a static proof."""

from hashlib import sha256

import numpy as np


def observe_masks(probe, cutoff):
    """Observe evaluated selectors on a private FP64 model, including tied calls.

    No second implementation of the window or the predicate is needed. A
    recipe's actual window port can round to zero even on a strictly live row.
    For comparisons and clamps internal to an operation, inspect the operand
    at the call itself. Only per-bracket counts leave the calibration batch.
    """
    import torch

    class Masks(torch.overrides.TorchFunctionMode):
        def __init__(self):
            super().__init__()
            self.rows = []

        def add(self, name, mask):
            data = mask.detach().cpu().numpy()
            # Bound retained memory even for large edge x channel guards.
            self.rows.append((name, data.shape, data.size, int(np.count_nonzero(data)),
                              sha256(np.packbits(data)).digest()))

        def window(self, module, args):
            if args[1] is not None:
                self.add("window", args[1] > 0)

        def __torch_function__(self, func, types, args=(), kwargs=None):
            opts = kwargs or {}
            if func is torch.where and len(args) == 3 and args[1] is not args[2]:
                self.add("where", args[0])
            elif args and func in (torch.clamp, torch.Tensor.clamp, torch.clamp_max, torch.Tensor.clamp_max):
                index = 2 if func in (torch.clamp, torch.Tensor.clamp) else 1
                upper = opts.get("max", args[index] if len(args) > index else None)
                if isinstance(upper, (int, float)) and upper == cutoff:
                    self.add("clamp_max", args[0] < upper)
            elif args and func in (torch.clamp_min, torch.Tensor.clamp_min):
                lower = opts.get("min", args[1] if len(args) > 1 else None)
                if isinstance(lower, (int, float)):
                    self.add("clamp_min", args[0] > lower)
            return func(*args, **opts)

    masks = Masks()
    for block in getattr(probe, "blocks", ()):
        if (not getattr(block, "needs_window", False) or getattr(block, "window_input", None)
                or getattr(getattr(block, "window", None), "cutoff", None) != cutoff):
            continue
        # Both source and optimized recipe blocks pass the evaluated window
        # as the second argument. Install hooks exclusively on the probe copy.
        for name in ("fn", "radial"):
            fn = getattr(block, name, None)
            if isinstance(fn, torch.fx.GraphModule):
                ports = [n for n in fn.graph.nodes if n.op == "placeholder"]
                if len(ports) > 1 and ports[1].target == "window" and ports[1].users:
                    fn.register_forward_pre_hook(masks.window)
    return masks


def compare_masks(before, after):
    """Row counts and true entries on each side, in actual invocation order."""
    switches = []
    for index, (left, right) in enumerate(zip(before, after)):
        op, shape, size, n, a = left
        other, target, length, m, b = right
        if op != other:
            break  # A change of code path cannot identify subsequent sites.
        # Compare masks elementwise only on a common row layout. On a
        # changing edge list, expose the population change independently.
        changed = a != b if shape == target else n != m
        if changed or op in ("window", "where"):
            switches.append(dict(call=index, operation=op, rows=[size, length], active=[n, m], changed=changed))
    return switches


def _switches(probe):
    return {(m["call"], m["operation"]): (m["rows"], m["active"])
            for m in probe.get("masks", ()) if m["changed"]}


def _lost(coarse, fine):
    return bool(_switches(coarse).keys() - _switches(fine).keys())


def _plateau(a, b):
    # Agreement in sign and magnitude over a decade of displacement.
    return a * b > 0 and abs(a - b) <= .02 * min(abs(a), abs(b))


def needs_recheck(row):
    coarse, fine = row["probes"]
    if not fine["isolated"]:
        return False
    return (not coarse["isolated"] or _lost(coarse, fine)
            or abs(coarse["jump"]) > 8 * max(abs(fine["jump"]), coarse["roundoff"]))


def resolve(row):
    """Keep the fine bracket unless a second scale confirms a lost switch.

    A large finite-step signal alone is insufficient: a smooth nonlinear
    energy has a nonzero trapezoidal residual. When a switch disappears,
    only two consistent brackets on that same switch can support a larger
    measurement. Neither the branch observation nor the plateau is a proof.
    """
    coarse, fine = row["probes"]
    keys = ["jump", "max_dF"] + (["max_dstress"] if "max_dstress" in fine else [])
    result = dict(status="observed", max_jump=abs(fine["jump"]), max_dF=fine["max_dF"])
    if "max_dstress" in fine:
        result["max_dstress"] = fine["max_dstress"]
    if any(m["operation"] == "window" and not m["changed"] for m in fine.get("masks", ())):
        result.update(status="unresolved", reason="inactive_window")
    check = row.get("recheck")
    if check is None:
        return result
    if not check["isolated"]:
        result.update(status="unresolved", reason="unisolated_recheck")
        return result
    lost = _lost(coarse, fine) or _lost(check, fine)
    if lost:
        result.update(status="unresolved", reason="lost_switch")
    if not coarse["isolated"]:
        return result
    # A window alone can saturate a *smooth* downstream nonlinearity
    # at both larger scales. Require an observed discrete selection too.
    large, middle = _switches(coarse), _switches(check)
    # Require an observed but unchanged decision on the finest bracket.
    # A missing call might reflect an entirely different execution path.
    inactive = {(m["call"], "where"): m["rows"] for m in fine.get("masks", ())
                if m["operation"] == "where" and not m["changed"]}
    selector = any(large[site] == middle.get(site) and large[site][0] == inactive.get(site)
                   for site in large)
    for key in keys:
        value = check[key]
        if not _plateau(coarse[key], value) or abs(value) <= 8 * abs(fine[key]):
            continue
        if key == "jump" and abs(value) <= max(coarse["roundoff"], check["roundoff"]):
            continue
        # A plateau followed by a collapse without mask evidence is ambiguous:
        # record it for review but do not replace the fine observation.
        result.update(status="unresolved", reason="lost_switch" if lost else "scale_disagreement")
        if selector:
            metric = "max_jump" if key == "jump" else key
            result[metric] = abs(value)
            result.setdefault("confirmed", []).append(metric)
    return result


def summarize(measured):
    results = [row["resolution"] for row in measured]
    summary = dict(tested=len(results), unresolved=sum(r["status"] == "unresolved" for r in results),
                   rechecked=sum("recheck" in row for row in measured),
                   confirmed=sum("confirmed" in r for r in results))
    if summary["unresolved"]:
        first = next(r for r in measured if r["resolution"]["status"] == "unresolved")
        summary["first_unresolved"] = dict(step=first["step"], alpha=first["alpha"],
                                           reason=first["resolution"]["reason"])
    if results:
        for name in ("max_jump", "max_dF", "max_dstress"):
            if name in results[0]:
                summary[name] = max(r[name] for r in results)
    return summary
