"""Transport boundary powers through typed row maps.

A bond can be sampled at two different radii. An angle or a torsion can lose
several different rows at the same radius. Keep both distinctions until the
operation which reduces the rows.
"""

from .continuity import _Fact, _LOCAL, _edge, _inputs, _product


def _raw(name):
    return _Fact(0, "ungated_message", (name,))


def _leg(value, leg, name):
    return value.get(leg, _raw(name)) if isinstance(value, dict) else _raw(name)


class ViewTrace:
    def __init__(self, spec, windows, cutoff, record):
        self.spec = spec
        self.windows = windows
        self.axes = {}
        self.fixed = {}
        self.maps = {}
        if "bond_graph" in spec:
            inner = min(cutoff, spec["bond_graph"]["cutoff"])
            self.axes["bond"] = {"row": cutoff, "angle": inner}
            self.axes["bond_angle"] = {"left": inner, "right": inner}
            self.maps.update(angle_left="left", angle_right="right")
        for name, view in spec.get("edge_views", {}).items():
            domain = "edges:" + name
            radius = min(cutoff, view["cutoff"])
            self.axes[domain] = {"row": radius}
            self.fixed[name + "_rbf"] = (domain, view.get("radial", "rbf"))
            if "limit" in view:
                record(domain, radius, _Fact(0, "neighbor_cap", (name,)), max_neighbors=view["limit"])
        for kind, prefix in (("angle_views", "angles:"), ("torsion_views", "torsions:")):
            for name, view in spec.get(kind, {}).items():
                legs = (
                    {"source": view["source"], "target": view["target"]}
                    if kind == "angle_views"
                    else {"source": view["edge"], "target": view["edge"], "center": view["bridge"]}
                )
                self.axes[prefix + name] = {k: self.axes["edges:" + v]["row"] for k, v in legs.items()}
                self.maps.update({name + "_" + k: k for k in legs})

    def _basis(self, program, domain, key):
        facts = {}
        for leg, radius in self.axes[domain].items():
            # Re-evaluate at the subset boundary. A zero on the parent list
            # gives no guarantee on a shorter view of the same rows.
            inputs = _inputs(self.spec, program, radius, self.windows)
            facts[leg] = inputs.get(key, _Fact(None, "unknown_view_input", (key,)))
        return facts

    def inputs(self, program):
        return {
            name: {k: f.via(name) for k, f in self._basis(program, domain, key).items()}
            for name, (domain, key) in self.fixed.items()
        }

    def _gather(self, op, program, inputs, values, domain, source):
        name, index = op.inputs
        if index == "edge_bond":
            # The representative and its reverse image have equal lengths.
            values[op.name] = _leg(inputs[0], "row", name).via(op.name)
            return True
        if index == "bond_representative" or (domain.startswith("edges:") and index == domain[6:] + "_rows"):
            rows = self._basis(program, domain, name)
        elif domain.startswith("edges:") and index == domain[6:] + "_reverse":
            rows = {"row": _leg(inputs[0], "row", name)}
        elif index in self.maps:
            # Gathering on one endpoint gives no factor on the other ones.
            rows = {self.maps[index]: _leg(inputs[0], "angle" if source == "bond" else "row", name)}
        elif source == "node":
            rows = {}
        else:
            return False
        values[op.name] = {k: rows.get(k, _raw(name)).via(op.name) for k in self.axes[domain]}
        return True

    def apply(self, op, program, domains, args, values, record):
        out = program.ports[op.name].domain
        if out not in self.axes and not any(d in self.axes for d in domains):
            return False
        source = domains[0]

        def emit(fact, leg, *, domain=source, **extra):
            record(
                domain,
                self.axes[domain][leg],
                fact.via(op.name),
                leg=leg,
                operation=op.kind,
                output=op.name,
                **extra,
            )

        if op.kind == "row_gather" and self._gather(op, program, args, values, out, source):
            return True
        if op.kind == "node_sum" and source.startswith("edges:"):
            emit(_leg(args[0], "row", op.inputs[0]), "row")
            return True
        if op.kind == "angular_bilinear" and op.inputs[3] in self.maps and out.startswith("edges:"):
            # W[(sum_s m_s Y_st) * R_t]. Only the retained target can use R_t.
            target = self.maps[op.inputs[3]]
            for leg in self.axes[source]:
                fact = _product([_leg(x, leg, k) for x, k in zip(args[:2], op.inputs[:2])])
                if leg == target:
                    radial = _leg(args[2], "row", op.inputs[2])
                    values[op.name] = {"row": _product([fact, radial]).via(op.name)}
                else:
                    emit(fact, leg)
            return True
        if op.kind == "row_sum" and source == "bond_angle" and out == "bond":
            # An angle can disappear on either side while the receiving bond
            # survives. A later edge-to-atom gate cannot repair this sum.
            for leg in self.axes[source]:
                emit(_leg(args[0], leg, op.inputs[0]), leg)
            values[op.name] = {}
            return True
        if op.kind == "row_residual" and out == "bond" and domains[2] == "bond_angle":
            # Empty angle list skips the update. Trace bias-free projections
            # back to a sum on exactly that list.
            key = op.inputs[1]
            for previous in reversed(program.ops):
                if previous.name != key:
                    continue
                if previous.kind == "linear_no_bias":
                    key = previous.inputs[0]
                    continue
                if previous.kind == "row_sum" and previous.inputs[1] == op.inputs[2]:
                    values[op.name] = {}
                    return True
                break
            emit(_Fact(None, "empty_graph_branch", (key,)), "left", domain="bond_angle", role="empty_graph")
            values[op.name] = {}
            return True
        if out in self.axes and all(d == out for d in domains):
            for name in op.outputs:
                result = {}
                for leg, radius in self.axes[out].items():
                    facts = [_leg(v, leg, k) for v, k in zip(args, op.inputs)]
                    value = _edge(op, name, facts, radius)
                    if value is None and op.kind not in _LOCAL | {"fourier_basis"}:
                        emit(_Fact(None, "unknown_row_coupling", ()), leg, domain=out)
                    result[leg] = value or _Fact(None, "unknown_operation", (name,))
                values[name] = result
            return True
        # Do not infer locality from a matching row count.
        domain = next(d for d in (out, *domains) if d in self.axes)
        emit(_Fact(None, "unknown_row_mapping", op.inputs), next(iter(self.axes[domain])), domain=domain)
        for name in op.outputs:
            values[name] = (
                {} if program.ports[name].domain in self.axes else _Fact(None, "unknown_operation", (name,))
            )
        return True
