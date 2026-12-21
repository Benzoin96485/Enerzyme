"""Prove preservation across a fixed recipe search by closing each block separately."""

from collections import deque
from math import prod
import pickle

from .preservation import verify_alternative, verify_rewrite
from .rules import matches
from .search import Alternative, search_inputs


def _block_closure(source, edges, limit, catalog=None):
    """Overapproximate grouped searches by allowing every single matched edit.

    First exhaust ordinary single edits. These are independently reachable
    from the source and give a lower bound. Then include *all* grouped edits
    one at a time, ignoring family and prefix restrictions. This can only
    enlarge the set. Retain full typed states when testing closure, even
    if the production identity elides a dead port or a parameter binding.
    """
    queue = deque([source])
    # Only serialize in-memory compiler IR. The complete byte string
    # preserves tuple/list, numeric types and all Program fields.
    seen = {pickle.dumps(source)}
    deferred = deque()
    graphs = set()
    independent = set()
    failure = ""
    reverse = grouped = 0
    capped = False
    while queue or deferred:
        ordinary = bool(queue)
        state = (queue if ordinary else deferred).popleft()
        graph = Alternative({"block": state}).identity()
        graphs.add(graph)
        if ordinary:
            independent.add(graph)
        proof = verify_rewrite(source, state)
        if proof["status"] == "certified" and "reverse" in proof:
            reverse += 1
        elif not failure:
            failure = f"{graph} {proof.get('reason', 'Missing reverse proof.')}"
        if catalog is not None:
            transitions = []
            catalog[pickle.dumps(state)] = graph, transitions
        for rule, edit in matches(state, edges, algebra=True):
            child = edit.apply(state)
            key = pickle.dumps(child)
            if catalog is not None:
                node = rule.node_subset and state.ports[edit.replacement.name].domain == "node"
                transitions.append((rule, edit.group_by_rule, node, key))
            if key in seen:
                continue
            if len(seen) == limit:
                capped = True
                continue
            seen.add(key)
            grouped += int(edit.group_by_rule)
            (queue if ordinary and not edit.group_by_rule else deferred).append(child)
    reason = failure or ("Per-block limit reached with an unseen successor." if capped else "")
    return dict(status="unknown" if reason else "certified", reason=reason, states=len(seen),
                graphs=len(graphs), independent=len(independent), grouped=grouped,
                reverse=reverse, capped=capped)


def analyze_search_space(core, *, max_states_per_block=2048, count_reachable=False):
    """Cover all algebraic successors under the current rules and live layer plan.

    This includes the greedy endpoint, grouped edits and coverage probes.
    The upper bound counts a superset of graph identities. Only the
    independent single edits contribute to the lower bound. Neither
    count includes the reference. Optionally count the union of legal
    paths before graph-only traversal pruning, with the same budget for
    synchronized states. No alternatives are timed or installed.
    """
    from ..fusion import plan_layers

    if type(max_states_per_block) is not int or max_states_per_block < 1:
        raise ValueError("Expected a positive block-state budget.")
    layers = plan_layers(core)
    _, programs, edges = search_inputs(core)
    projection = bool(layers.projections) and not layers.boundary_projection
    reference = Alternative(programs)
    catalogs = {k: {} if count_reachable else None for k in programs}
    blocks = {k: _block_closure(p, edges, max_states_per_block, catalogs[k]) for k, p in programs.items()}
    capped = any(b["capped"] for b in blocks.values())
    problems = [f"{k} {b['reason']}" for k, b in blocks.items() if b["reason"]]
    if not blocks:
        problems.append("No searchable programs.")
    if projection:
        # The live projection obligation only depends on the reference,
        # layer plan and Core. Keep it separate from the IR.
        proof = verify_alternative(reference, reference.group(), core=core, layers=layers)
        if proof["status"] != "certified":
            problems.append(proof.get("reason", "Unverified radial projection."))
    lower = (1 + int(projection))*prod(b["independent"] for b in blocks.values()) - 1
    upper = (1 + int(projection))*prod(b["graphs"] for b in blocks.values()) - 1
    result = dict(scope="search_ir", blocks=blocks, projection=projection, max_states_per_block=max_states_per_block,
                  lower=lower, upper=None if capped else upper,
                  status="unknown" if problems else "certified", reason=" | ".join(problems))
    if count_reachable:
        from .search_counts import count_reachable as count

        try:
            if problems:
                raise ValueError("Incomplete preservation proof.")
            reachable = count(programs, edges, projection, catalogs, max_states_per_block)
            if not lower <= reachable["graphs"] <= upper:
                raise ValueError("Count outside the independent block bounds.")
            result["reachable"] = reachable
        except ValueError as exc:
            result["reachable"] = dict(status="unknown", reason=str(exc))
    return result
