"""Count legal search graphs as a union of products of local typed states."""

from collections import deque
from functools import lru_cache
from itertools import product
from math import prod
import pickle

from .search import Alternative, _coverage, _endpoints


def _union_size(boxes):
    """Partition each coordinate by its membership in the remaining products."""
    @lru_cache(None)
    def count(products):
        if not products:
            return 0
        if not next(iter(products)):
            return 1
        buckets = {}
        for head, *tail in products:
            rest = tuple(tail)
            for key in head:
                buckets.setdefault(key, set()).add(rest)
        return sum(count(frozenset(group)) for group in buckets.values())

    return count(frozenset(boxes))


def _close(machine, start):
    """Saturate the ungrouped single edits of one block."""
    states = set(start)
    queue = deque(states)
    while queue:
        for rule, grouped, node, child in machine[queue.popleft()][1]:
            if not grouped:
                if rule.split_family:
                    raise ValueError("Ungrouped edits with split history need a new control state.")
                if child not in states:
                    states.add(child)
                    queue.append(child)
    return frozenset(states)


def _transform(machine, state, rule, nodes):
    """Exhaust one synchronized action using the production match order."""
    for _ in range(len(machine)):
        child = next((dst for r, grouped, node, dst in machine[state][1]
                      if grouped and r is rule and (not nodes or node)), None)
        if child is None:
            return state
        state = child
    raise ValueError("Cyclic grouped edit.")


def _prefix(box, images, limit):
    # For a one-order rule a prefix uses half the *changed* blocks.
    # Partition each coordinate before choosing the prefix length.
    parts = []
    for states, mapping in zip(box, images, strict=True):
        fixed = frozenset(s for s in states if mapping[s] == s)
        parts.append([part for part in (fixed, states - fixed) if part])
    if prod(map(len, parts)) > limit:
        raise ValueError("Prefix partition limit reached.")
    for choice in product(*parts):
        indices = [i for i, group in enumerate(choice) if any(images[i][s] != s for s in group)]
        if len(indices) > 1:
            edited = set(indices[:len(indices)//2])
            yield tuple(frozenset(images[i][s] for s in group) if i in edited else group
                        for i, group in enumerate(choice))


def _restricted(roots, edges, projection, limit):
    """Multi-order prefixes can only start at an endpoint.

    Once split, only the competing contraction family may finish. Use
    production successors here, retaining the restricted family in the key.
    """
    seen = set()
    queue = deque(child for root in roots for child in root.successors(edges, projection, True, root=True)
                  if child.split_family)
    while queue:
        alt = queue.popleft()
        key = pickle.dumps(alt.blocks), alt.grouped, alt.split_family
        if key not in seen:
            if len(seen) >= limit:
                raise ValueError("Restricted prefix limit reached.")
            seen.add(key)
            yield alt
            for child in alt.successors(edges, projection, True):
                if not child.split_family:
                    raise ValueError("Unexpected escape from the prefix family.")
                queue.append(child)


def count_reachable(programs, edges, projection, catalogs, limit):
    """Count graph identities of legal rewrite paths before traversal pruning."""
    reference, default = _endpoints(programs, edges, projection)
    roots = [reference, default] if default.sites else [reference]
    machines = [catalogs[key] for key in programs]
    boxes = set()
    visited = set()
    queue = deque()

    def add(sets, used, projected):
        closed = tuple(_close(m, states) for m, states in zip(machines, sets, strict=True))
        key = closed, used, projected
        if key not in visited:
            if len(visited) >= limit:
                raise ValueError("Synchronized state limit reached.")
            visited.add(key)
            queue.append(key)

    for root in roots:
        initial = [{pickle.dumps(p)} for p in root.blocks.values()]
        if any(not states.issubset(m) for states, m in zip(initial, machines, strict=True)):
            raise ValueError("Typed endpoint missing from block closure.")
        add(initial, frozenset(r for _, r in root.sites), root.grouped)

    while queue:
        box, used, projected = queue.popleft()
        graphs = tuple(frozenset(m[s][0] for s in states) for m, states in zip(machines, box, strict=True))
        # The radial choice commutes with every unrestricted edit.
        boxes.add(graphs + (frozenset({projected, projection}),))
        active = {r for m, states in zip(machines, box, strict=True)
                  for s in states for r, grouped, _, _ in m[s][1] if grouped}
        for rule in active:
            for nodes in ((False, True) if rule.node_subset else (False,)):
                images = [{s: _transform(m, s, rule, nodes) for s in states}
                          for m, states in zip(machines, box, strict=True)]
                marked = used | {rule.name} if len(rule.split_family) == 1 else used
                add([set(mapping.values()) for mapping in images], marked, projected)
                if len(rule.split_family) == 1 and rule.name not in used:
                    if rule.node_subset:
                        raise ValueError("Combined prefix and domain constraints require separate tracking.")
                    for prefix in _prefix(box, images, limit):
                        add(prefix, marked, projected)

    # These are singletons. Coverage-only probes are not traversal roots.
    for extra in (_restricted(roots, edges, projection, limit), _coverage(roots, default, edges, True)):
        for alt in extra:
            row = tuple(frozenset({Alternative({"block": state}).identity()}) for state in alt.blocks.values())
            boxes.add(row + (frozenset({alt.grouped}),))
    return dict(status="counted", graphs=_union_size(boxes)-1, products=len(boxes), states=len(visited))
