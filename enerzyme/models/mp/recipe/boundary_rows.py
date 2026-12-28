"""Transport a predicate's row identity through a live recipe.

Each path maps the current row back to the row of *one* comparison.
The empty path is identity. For example, (outgoing, sender) denotes the
sender atom of a triplet's outgoing edge. Distinct paths need distinct
orders, even when their tensors have identical shapes.
"""

from math import inf

from .contracts import node_contract


SAME = ()
# A known projection mixed the switching row with other rows. None
# denotes a map with no incidence proof. Neither is a usable zero witness.
MIXED = ("mixed",)


def _transport(path, mapping, local):
    if path is None or path == MIXED:
        return path
    if not mapping:
        return path if local else None
    if mapping == ("reverse",):
        if not path:
            return ("reverse",)
        if path[0] == "reverse":
            return path[1:]
        opposite = {"sender": "receiver", "receiver": "sender"}
        return (opposite[path[0]], *path[1:]) if path[0] in opposite else None
    action, endpoint = mapping
    if action == "gather":
        return (endpoint, *path)
    if action in ("reduce", "segment"):
        # All edges in a receiver segment share a receiver, not a sender.
        if not path or path[0] != endpoint:
            return MIXED
        return path[1:] if action == "reduce" else path
    return None


def zeros(node, args):
    """Orders *conditional* on a projection landing on the switching row."""
    contract = node_contract(node)
    if not args or not contract:
        return {}
    if contract.row_map:
        if contract.row_map[0] == "segment":
            return {}  # A normalized output need not vanish with its input.
        orders = {dest: power for path, power in args[0].items()
                  if (dest := _transport(path, contract.row_map, False)) not in (MIXED, None)}
        # An optional initial value in an indexed sum is already on the
        # output rows. The update can vanish only if both terms vanish.
        if contract.row_map[0] == "reduce" and len(args) > 1:
            return {path: min(orders[path], args[1][path]) for path in orders.keys() & args[1].keys()}
        return orders
    if contract.boundary == "product":
        return {path: sum(arg.get(path, 0) for arg in args) for path in set().union(*args)}
    if contract.boundary in ("preserve", "mix"):
        return {path: min(arg[path] for arg in args) for path in set(args[0]).intersection(*args[1:])}
    return {}


def _label(path):
    if path is None:
        return "unknown"
    return ".".join(path) or "same"


def propagate(site, power, zero, values, flow, roots, evidence):
    """Bound the output difference independently for each incidence path.

    Expand each product difference by telescoping. A gate on an unrelated
    row cannot increase the order. Even when an operation mixes rows, it
    retains any smoothness already proved *before* the mixing.
    """
    changes = {site: {SAME: power}}
    for key, row in flow.items():
        data = row["data"]
        if key == site or not any(k in changes for k in data):
            continue
        node = values[key]
        contract = node_contract(node)
        if not contract or not node["rule"]:
            return None
        out = changes[key] = {}
        for i, source in enumerate(data):
            if source not in changes:
                continue
            local = (contract.boundary in ("product", "mix", "preserve", "affine", "select", "domain",
                                           "window", "local", "free")
                     and values[source]["port"]["domain"] == node["port"]["domain"])
            for path, order in changes[source].items():
                initial = i > 0 and contract.row_map[:1] == ("reduce",)
                dest = path if initial else _transport(path, contract.row_map, local)
                if contract.boundary == "product":
                    for j, factor in enumerate(data):
                        gates = zero.get(factor)
                        if i == j or not gates:
                            continue
                        credit = gates.get(dest, 0)
                        evidence.append(dict(product=key, factor=factor, change_row=_label(dest),
                                             zero_rows=sorted(map(_label, gates)),
                                             credit=credit if credit != inf else "exact_zero"))
                        order += credit
                out[dest] = min(out.get(dest, inf), order)
    return min((p for k in roots for p in changes.get(k, {}).values()), default=inf)
