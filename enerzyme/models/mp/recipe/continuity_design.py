"""Read-only design advice for graph boundaries in checked source recipes."""

from copy import deepcopy
from types import SimpleNamespace

from .continuity import _SUM, _layers, explain_continuity
from .ir import _instructions, check_recipe

_ADVICE = {
    "affine_bias": ("gate_projection", "Apply the window after the last affine projection on this path."),
    "ungated_message": ("gate_message", "Multiply the message by a matching window before aggregation."),
    "last_neighbor": ("gate_message", "Gate the normalized message and probe removal of the last neighbor."),
    "insufficient_order": ("increase_order", "Use a window with a zero of higher order at this radius."),
    "window_too_wide": ("match_radius", "Match the window to this graph's shorter cutoff."),
    "nonzero_window": ("match_radius", "Choose a window that vanishes at this graph's cutoff."),
    "mean_degree": (
        "avoid_degree_jump",
        "Replace the discrete count by a fixed scale or smooth positive mass.",
    ),
    "hard_multipole_cutoff": (
        "inspect_field_boundary",
        "Keep the full field neighbor list and probe the field cutoff separately. Check physical accuracy before changing the kernel.",
    ),
    "neighbor_cap": (
        "check_replacements",
        "Test neighbor swaps at the cap. A radial window alone cannot protect these swaps.",
    ),
    "softmax_denominator": (
        "protect_normalization",
        "Window the denominator and test joint exits and the empty neighborhood.",
    ),
    "max_rescale_epsilon": (
        "measure_logit_gap",
        "Measure the exiting logit's advantage and the surviving mass in each head.",
    ),
    "unknown_row_coupling": ("inspect_rows", "Check whether this operation can change surviving rows."),
    "empty_graph_branch": (
        "check_empty_graph",
        "Compare the fallback with the limit of the nonempty update.",
    ),
    "external_window": ("inspect_window", "Identify the supplying layer, radius and vanishing order."),
    "unspecified_radial_gate": ("inspect_window", "Inspect the radial producer in the complete layer stack."),
}


def _gate(spec, program, row, at_sum):
    """Edit a single consumer in a private copy of the block."""
    if row["graph"] != "short" or row.get("operation") not in _SUM | {"transport_sum"} or row.get("role"):
        return None
    path = row["path"]
    if row["reason"] == "affine_bias" and len(path) >= 2 and not at_sum:
        source, target = path[:2]
    elif row["operation"] in _SUM and row["reason"] in {
        "affine_bias",
        "insufficient_order",
        "ungated_message",
        "last_neighbor",
    }:
        op = next((op for op in program.ops if op.name == row["output"]), None)
        if op is None:
            return None
        source, target = op.inputs[0], op.name
    else:
        return None
    if source not in program.ports or program.ports[source].domain != "edge":
        return None
    block = spec["blocks"][row["block"]]
    # Sequences may be YAML aliases shared by multiple blocks. Expand only
    # the edited block, replacing its instruction list instead of splicing an alias.
    ops = [line for _, line in _instructions(block["ops"], spec["schema"])]
    for i, op in enumerate(ops):
        if isinstance(op, (list, tuple)) and op[0] == target and source in op[2:]:
            name = f"{source}_tapered"
            while name in program.ports:
                name += "_"
            use = list(op)
            use[use.index(source, 2)] = name
            factors = [source, "window"] if program.ports[source].irrep == "0e" else ["window", source]
            ops[i : i + 1] = [[name, "mul", *factors], use]
            spec["blocks"][row["block"]] = {**block, "ops": ops}
            return dict(block=row["block"], before=target, input=source, insert=ops[i])
    return None


def _candidate(model, report, max_neighbors, *, at_sum=False):
    # Native bindings are templates. Editing a template cannot change a native block.
    if report["source"] != "recipe":
        return None
    spec = deepcopy(model if isinstance(model, dict) else model.recipe_spec)
    _, programs = check_recipe(spec)
    windows, _, _ = _layers(model)
    # Prefer the actual layer envelope only if no existing consumer would change.
    if (
        spec["schema"] == 2
        and "cutoff_values_sr" in windows
        and not any(k.startswith("window_") for k in spec)
        and not any("window" in op.inputs for p in programs.values() for op in p.ops)
    ):
        spec["window_input"] = "cutoff_values_sr"
    edits = []
    seen = set()
    for row in report["checks"]:
        key = (row.get("block"), row.get("output"))
        if row["status"] != "risk" or key in seen or key[0] not in programs:
            continue
        seen.add(key)
        edit = _gate(spec, programs[key[0]], row, at_sum)
        if edit:
            edits.append(edit)
    if not edits:
        return None
    # Re-use the original stack to resolve optional external windows and readouts.
    shadow = SimpleNamespace(
        recipe_spec=spec,
        pre_sequence=getattr(model, "pre_sequence", ()),
        post_sequence=getattr(model, "post_sequence", ()),
    )
    try:
        after = explain_continuity(shadow, order=report["order"], max_neighbors=max_neighbors)
    except (TypeError, ValueError, NotImplementedError):
        # The typed language need not support scalar multiplication for every port.
        return None
    # Never export an edit that did not eliminate the reported risks or that
    # introduced an unverified path elsewhere (including repeated blocks).
    if after["status"] != "guarded":
        return None
    return dict(
        recipe=spec,
        edits=edits,
        status=after["status"],
        changes_function=True,
        requires_retraining=True,
        applied=False,
    )


def design_advice(model, report, max_neighbors):
    actions = []
    for i, row in enumerate(report["checks"]):
        if row["status"] == "guarded":
            continue
        fallback = (
            "inspect_topology",
            "Check graph construction and the affected rows before changing the message.",
        )
        action, message = _ADVICE.get(row["reason"], fallback)
        if row.get("leg"):
            action, message = (
                "inspect_triplet_leg",
                "Check the window on the reported triplet leg at its own radius.",
            )
        actions.append(dict(check=i, action=action, advice=message))
    candidate = None
    if (
        actions
        and report["status"] == "risk"
        and not any(row["status"] == "unknown" for row in report["checks"])
    ):
        candidate = _candidate(model, report, max_neighbors)
        if candidate is None:
            # Several independent biased paths may feed the same receiver.
            candidate = _candidate(model, report, max_neighbors, at_sum=True)
    return dict(actions=actions, candidate=candidate)
