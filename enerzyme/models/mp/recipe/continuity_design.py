"""Read-only design advice for graph boundaries in checked source recipes."""

from copy import deepcopy
from types import SimpleNamespace

from .continuity import _POWERS, _SUM, explain_continuity
from .ir import _instructions

_ADVICE = {
    "live_recipe_mismatch": (
        "check_live_recipe",
        "Compare the installed blocks, local cutoffs and window modules to the source. Rebuild before rechecking.",
    ),
    "nonzero_radial": ("gate_basis", "For a new fit, use a windowed expansion or gate the affected edge path."),
    "affine_bias": ("gate_projection", "For a new fit, apply the window after the last affine projection on this path."),
    "ungated_message": ("gate_message", "For a new fit, multiply the message by a matching window before aggregation."),
    "last_neighbor": ("gate_message", "Probe removal of the last neighbor. For a new fit, gate the normalized message."),
    "insufficient_order": ("increase_order", "For a new fit, use a window with a zero of higher order at this radius."),
    "truncated_pair_term": (
        "restore_pairs", "Keep the pairs needed by this term. Probe the list radius separately from the Core.",
    ),
    "hard_pair_cutoff": (
        "check_pair_term", "Check the energy and force on both sides of the physical cutoff before changing it.",
    ),
    "ewald_real_cutoff": (
        "check_ewald", "Measure the erfc tail at the real-space cutoff. Check reciprocal mode changes separately.",
    ),
    "pair_species_support": (
        "check_pair_species", "Compare the list radius to the largest pair radius among the species in use.",
    ),
    "pair_term_boundary": (
        "check_pair_term", "Check the physical term and its image convention at the input list boundary.",
    ),
    "external_topology": (
        "declare_radius",
        "Provide the input list radius with external_cutoff and check any neighbor cap.",
    ),
    "window_radius_mismatch": (
        "match_radius",
        "Check both sides of the external list radius. An unclamped window can reopen.",
    ),
    "window_too_wide": ("match_radius", "Match the window to this graph's shorter cutoff."),
    "nonzero_window": ("match_radius", "Choose a window that vanishes at this graph's cutoff."),
    "mean_degree": (
        "avoid_degree_jump",
        "For a new fit, replace the discrete count by a fixed scale or smooth positive mass.",
    ),
    "hard_multipole_cutoff": (
        "inspect_field_boundary",
        "Keep the full field neighbor list and probe the field cutoff separately. Check physical accuracy before changing the kernel.",
    ),
    "neighbor_cap": (
        "check_replacements",
        "Test neighbor swaps at the cap. A radial window alone cannot protect these swaps.",
    ),
    "max_rescale_epsilon": (
        "measure_logit_gap",
        "Measure the exiting logit's advantage and the surviving mass in each head.",
    ),
    "unbounded_logit": (
        "bound_logit", "Check the score at the active-set boundary before relying on the mass window.",
    ),
    "unproved_growth": (
        "bound_growth", "Check the operand's growth and derivative bounds before applying the nonlinear map.",
    ),
    "unproved_domain": (
        "bound_operand", "Check the operand's range on both sides and bound the denominator away from zero.",
    ),
    "singular_factor": (
        "check_pole", "Compare the pole order with the complete product's vanishing order before pooling.",
    ),
    "interior_singularity": (
        "check_pole", "The operand reaches a singularity inside the live interval. Check its domain before pooling.",
    ),
    "unproved_row_mapping": (
        "trace_rows", "Check whether the gate and selection refer to the same atom or edge after pooling.",
    ),
    "branch_mismatch": (
        "compare_branches", "Compare both selected values and their derivatives on the same switching surface.",
    ),
    "uniform_fallback": (
        "inspect_fallback", "Compare the zero-mass correction with the positive-mass limit.",
    ),
    "signed_power_floor": (
        "inspect_readout", "Check both signs of a density near zero, including the magnitude floor.",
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
    if (
        row["reason"] in {"affine_bias", "nonzero_radial", "unspecified_radial_gate"}
        and len(path) >= 2
        and not at_sum
    ):
        source, target = path[:2]
    elif row["operation"] in _SUM and row["reason"] in {
        "affine_bias",
        "insufficient_order",
        "ungated_message",
        "last_neighbor",
        "unspecified_radial_gate",
        "nonzero_radial",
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


def _candidate(model, report, programs, windows, *, at_sum=False):
    # Native bindings are templates. Editing a template cannot change a native block.
    if report["source"] != "recipe":
        return None
    spec = deepcopy(model if isinstance(model, dict) else model.recipe_spec)
    # Prefer the actual layer envelope only if no existing consumer would change.
    if (
        spec["schema"] == 2
        and windows.get("cutoff_values_sr") is not None
        and not any(k.startswith("window_") for k in spec)
        and not any("window" in op.inputs for p in programs.values() for op in p.ops)
    ):
        spec["window_input"] = "cutoff_values_sr"
    edits = []
    seen = set()
    for row in report["checks"]:
        key = (row.get("block"), row.get("output"))
        if (
            (row["status"] != "risk" and row["reason"] != "unspecified_radial_gate")
            or key in seen
            or key[0] not in programs
        ):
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
        # Validate the same producer fields consumed by the real readout.
        energy_features=report.get("energy_features"),
        test_mode=getattr(model, "test_mode", False),
        pre_sequence=getattr(model, "pre_sequence", ()),
        post_sequence=getattr(model, "post_sequence", ()),
    )
    try:
        after = explain_continuity(shadow, order=report["order"], external_cutoff=report.get("external_cutoff"))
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


def _input_contract(model, report, max_neighbors):
    """Find a sufficient upstream interface without changing the diagnosis."""
    from .continuity import _inspect

    if report["source"] != "recipe" or report["status"] != "unknown":
        return None
    missing = [c for c in report["checks"] if c["status"] == "unknown"]
    inputs = {
        (c["path"][0], c["cutoff"])
        for c in missing
        if c["reason"] in {"unspecified_radial_gate", "external_window"}
    }
    if len(inputs) != 1:
        return None
    field, cutoff = inputs.pop()
    if field not in {"rbf", "edge_envelope_weight", "cutoff_values_sr"} or cutoff is None:
        return None
    # Use representatives of orders 1, 2, 3. Re-run every operation,
    # including products where several factors may share a single input.
    for kind in ("bessel_root", "cosine", "polynomial"):
        trial = _inspect(
            model,
            report["order"],
            max_neighbors,
            external_cutoff=report.get("external_cutoff"),
            assumed_input=(field, kind, cutoff),
        )
        if trial["status"] == "guarded":
            return dict(
                field=field,
                cutoff=cutoff,
                min_power=_POWERS[kind],
                requires_external_radius_graph=any(c["reason"] == "external_topology" for c in missing),
                verified=False,
            )
    return None


def design_advice(model, report, max_neighbors, programs, windows):
    actions = []
    for i, row in enumerate(report["checks"]):
        if row["status"] == "guarded":
            continue
        fallback = (
            "inspect_topology",
            "Check graph construction and the affected rows before changing the message.",
        )
        action, message = _ADVICE.get(row["reason"], fallback)
        if row.get("role") == "branch" and row.get("reason") == "insufficient_order":
            action = "compare_derivatives"
            message = ("Check the receiver sum at its floor, including the derivative on both sides."
                       if row["operation"] == "normalize_receiver" else
                       "Compare the first unmatched derivative at this switch.")
        elif row.get("role") == "denominator" and row["status"] == "risk":
            # The value path may already vanish. A disappearing row can
            # still change every surviving weight through normalization.
            action = "protect_normalization"
            message = (
                "For a new fit, window each edge's mass inside the denominator at this cutoff. "
                "Probe a crossing with a surviving neighbor and removal of the last neighbor."
            )
        elif row.get("role") == "inner_window":
            action, message = (
                "inspect_window",
                "Probe both sides of this inner radius with the outer list fixed. "
                "For a new fit, check the zero order of the final message here.",
            )
        elif row.get("leg") and row["graph"] != "triplet":
            action, message = (
                "inspect_view_leg",
                "Check the radial input and row map for this leg at the reported view radius.",
            )
        elif row.get("leg"):
            action, message = (
                "inspect_triplet_leg",
                "Check the window on the reported triplet leg at its own radius.",
            )
        actions.append(dict(check=i, action=action, advice=message))
    candidate = None
    # A radial gate cannot remove an external cap. Only changed recipes need rechecking.
    if actions and max_neighbors is None and not any(
        row["status"] == "unknown" and row["reason"] != "unspecified_radial_gate" for row in report["checks"]
    ):
        candidate = _candidate(model, report, programs, windows)
        if candidate is None:
            # Several independent biased paths may feed the same receiver.
            candidate = _candidate(model, report, programs, windows, at_sum=True)
    return dict(
        actions=actions, candidate=candidate, input_contract=_input_contract(model, report, max_neighbors)
    )
