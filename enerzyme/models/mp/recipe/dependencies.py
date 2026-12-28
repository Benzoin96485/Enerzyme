"""Reachability and coordinate dependence of a typed source report.

A quadrature or row-orientation proof can replace an entire subgraph by its
external premises. Numeric values and branch decisions still use the original
operands. A row template can carry row correspondence without a pullback.
"""

from collections import deque

from .contracts import grid_operand, node_contract, selects_branch


def premises(node):
    return node.get("premises", node["inputs"])


def paths(values, roots, *, through="inputs"):
    """Index one shortest witness to a requested root per reachable value."""
    successor = dict.fromkeys(roots)
    pending = deque(successor)
    while pending:
        key = pending.popleft()
        node = values[key]
        for source in premises(node) if through == "premises" else node[through]:
            if source not in successor:
                successor[source] = key
                pending.append(source)
    return successor


def trace(successor, key):
    result = []
    while key is not None:
        result.append(key)
        key = successor[key]
    return result


def outputs(report, output):
    fields = report["outputs"]
    if not fields:
        raise ValueError(report.get("unsupported", "no checked outputs"))
    if output is not None and output not in fields:
        raise ValueError(f"unknown output {output!r}, available fields are {', '.join(fields)}")
    return fields if output is None else {output: fields[output]}


def _discrete(node):
    irrep = node["port"]["irrep"]
    return irrep in ("index", "mask", "graph") or irrep.startswith("rows:")


def _merge(states):
    states = set(states)
    if "unknown" in states:
        return "unknown"
    return "tracked" if "tracked" in states else "fixed"


def dependencies(values, live, leaves=("input.Ra",)):
    """Propagate smooth data and discrete selection dependence separately."""
    result = {}
    for key, node in values.items():  # SSA insertion order, including tied calls.
        if key not in live:
            continue
        contract = node_contract(node)
        domains = contract.domains if contract else ()
        branches = contract.branches if contract else ()
        data, controls = [], []
        for index, source in enumerate(node["inputs"]):
            if contract and contract.layout == "rows":
                continue
            # A numerical gate can be used both in the formula and as a mask.
            if _discrete(values[source]) or (contract and index in (contract.predicate, contract.row_guard)):
                controls.append(source)
            else:
                data.append(source)
                if _discrete(node) or selects_branch(node, branches, index):
                    controls.append(source)

        if key in leaves:
            activity = "tracked"
        elif node["operation"] == "model_input":
            activity = "fixed"
        elif _discrete(node):
            activity = "discrete"
        elif not contract or (not node["rule"] and not grid_operand(node)):
            activity = "unknown"
        elif not node["inputs"] and node["operation"] in ("input", "initial") and node["rule"] not in (
                "zero", "atom_embedding"):
            # Standalone Core inputs lack their embedding/geometry producer.
            activity = "unknown"
        else:
            activity = _merge(result[k]["activity"] for k in data)

        # A row guard reads the shape, never the numerical values of the
        # guarded tensor. Follow the selections that produced those rows.
        guard = node["inputs"][contract.row_guard] if contract and contract.row_guard is not None else None
        control = _merge([result[k]["activity"] for k in controls if k != guard] +
                         [result[k]["control_activity"] for k in node["inputs"]])
        if node["rule"] == "receiver_rows" and node["operation"] == "input":
            control = "unknown"  # Standalone core without its edge provider.
        row = dict(data=data, controls=controls, layout=node.get("layout_inputs", []),
                   parameters=list(contract.parameters) if contract else [],
                   domain_conditions=list(domains), branch_conditions=list(branches),
                   premises=premises(node), activity=activity, control_activity=control)
        if guard is not None:
            row["row_guard"] = guard
        if contract and contract.predicate is not None:
            predicate = node["inputs"][contract.predicate]
            row.update(predicate=predicate, predicate_activity=result[predicate]["activity"])
        if len(domains) + len(branches) == 1:
            row["condition"] = (domains or branches)[0]  # Original single-condition view.
        result[key] = row
    return result


def analyze_dependencies(report, *, output=None):
    """Inspect live operand roles in the result of analyze_symmetry.

    Activity describes structural dependence on Ra on an open branch.
    Control activity also propagates through index and predicate producers.
    Neither is a test for a nonzero numerical derivative. Domain and branch
    conditions are separate lists. A row guard reads only the number of
    rows. Parameter names are local to the source operation.
    """
    roots = [key for item in outputs(report, output).values() for key in item["inputs"]]
    values = report["values"]
    return dependencies(values, paths(values, roots))
