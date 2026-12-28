"""Machine-readable premises and witnesses for fixed-branch source checks."""

from .dependencies import dependencies, outputs, paths, trace
from .symmetry import ACTIONS, symmetry_obligations


# These are requirements, never evidence that a boundary is smooth or reachable.
_DOMAIN = {
    "positive_root": "The square-root argument is strictly positive on the differentiated branch.",
    "positive_shift": "The operand plus the offset is strictly positive on the differentiated branch.",
    "nonzero_shift": "The denominator plus the offset is nonzero on the differentiated branch.",
    "nonzero_mass": "The normalizing mass is nonzero on the differentiated branch.",
    "nonzero_parameter": "The learned denominator is nonzero whenever division is executed.",
}
_BRANCH = {
    "predicate": "Keep the comparison fixed or show matching values and derivatives at the switch.",
    "radial_clip": "Stay on one side of the radial clamp or check matching at its radius.",
    "receiver_floor": "Keep each receiver sum on one side of its floor or check matching at the floor.",
    "empty_graph": "Keep the block edge list empty or nonempty, or check matching when its last edge leaves.",
    "empty_rows": "Keep the guarded rows empty or nonempty, or check matching when the last row leaves.",
    "switch": "Check the switch interval endpoints separately.",
    "kink": "Check both slopes when the activation input crosses zero.",
    "clamp": "Stay on a fixed clamp branch or justify its derivative at an endpoint.",
    "extremum": "Keep the same extremizer or prove the derivative independent of a tie.",
    "axial": "Exclude zero axial projections or justify the selected derivative.",
    "active_set": "Keep the same active attention rows.",
    "fractional": "Check each fractional power at its density floor.",
    "fallback": "Keep the same charge redistribution branch.",
    "branch": "Keep the selected rows, masks, charts and local branches fixed.",
}


def _domain(kind, node, row):
    item = dict(property="domain", kind=kind, reason=_DOMAIN[kind])
    if kind == "nonzero_parameter":
        item["parameter"], = row["parameters"]
        if "empty_graph" in row["branch_conditions"]:
            item.update(when="nonempty", row_guard=row["row_guard"])
    else:
        operand = node["inputs"][1 if kind in ("nonzero_shift", "nonzero_mass") else 0]
        item.update(operand=operand, offset=node.get("literal") if kind.endswith("_shift") else 0)
    return item


def _branch(kind, node, row):
    literal = node.get("literal")
    item = dict(property="branch", kind=kind, reason=_BRANCH[kind])
    if kind == "predicate":
        item.update(predicate=row["predicate"], predicate_activity=row["predicate_activity"],
                    comparison="lt", threshold=literal)
    if kind in ("radial_clip", "switch", "clamp"):
        item.update(operand=node["inputs"][0], parameters=literal)
    if kind == "kink":
        item.update(operand=node["inputs"][0], threshold=0)
    if kind == "receiver_floor":
        item.update(operand=node["inputs"][0], reduction="sum_receiver", receiver=node["inputs"][1],
                    threshold=literal)
    if kind in ("empty_graph", "empty_rows"):
        item.update(row_guard=row["row_guard"], comparison="row_count_eq", threshold=0)
    return item


def proof_obligations(report, *, output=None, actions=ACTIONS):
    """Return live hypotheses and failed checks for one or all output fields.

    Symmetry follows proof premises, including any composite proof. Domain,
    branch and gradient witnesses follow the actual operands. Hypotheses
    on the domain and branch remain assumptions even
    when every requested fixed-branch check succeeded. A trace is ordered
    from the witness to the output. It is not a numerical counterexample.
    """
    selected = outputs(report, output)
    requested = {actions} if isinstance(actions, str) else set(actions)
    if not requested <= set(ACTIONS):
        raise ValueError(f"Unknown symmetry actions: {sorted(requested - set(ACTIONS))}")
    result = []
    for cause in symmetry_obligations(report, output=output):
        affected = [a for a in cause["actions"] if a in requested]
        if affected:
            result.append({**cause, "property": "symmetry", "kind": "action", "actions": affected})

    values = report["values"]
    derivative = report.get("derivatives", {})
    for field, item in selected.items():
        successor = paths(values, item["inputs"])
        flow = dependencies(values, successor)
        for key, row in flow.items():
            node = values[key]
            for conditions, describe in ((row["domain_conditions"], _domain), (row["branch_conditions"], _branch)):
                for kind in conditions:
                    result.append(dict(describe(kind, node, row), output=field, value=key, status="assumed",
                                       location=node["location"], operation=node["operation"],
                                       activity=row["activity"], control_activity=row["control_activity"],
                                       trace=trace(successor, key)))
        if field not in ("Fa", "stress") or not derivative:
            continue
        if "reason" in derivative:
            result.append(dict(property="gradient_consistency", kind="binding", status="unknown",
                               output=field, reason=derivative["reason"], trace=item["inputs"]))
        for issue in derivative["diagnostics"]:
            key = issue["value"]
            if key in successor:
                status = "unknown" if issue["kind"] == "unreviewed" else "conditional"
                witness = issue["trace"]
                result.append(dict(issue, property="gradient_consistency", status=status,
                                   output=field, trace=witness[:-1] + trace(successor, witness[-1])))
    return result
