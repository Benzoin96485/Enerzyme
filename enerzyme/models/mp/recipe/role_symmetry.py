"""Row actions of routed, persistent spherical states."""

from .ir import Port
from .roles import widths
from .symmetry import _record


class Banks:
    """The query view changes on each route. The original scalar embedding never changes."""

    def __init__(self, spec, state, values, pipeline):
        self.values = values
        self.ports = {side: Port(side, "sphere", width, state["s"].coefficients)
                      for side, width in zip(("high", "low"), widths(spec))}
        keys = [] if pipeline is None else pipeline.partition_inputs()
        self.index = _record(values, "topology.roles", Port("node", "rows:joint", 1), keys,
                             "roles", "partition", "route", None)

    def initial(self):
        return {side: _record(self.values, f"initial.{side}", port, [self.index], "state.s",
                              "initial", "zero", None) for side, port in self.ports.items()}

    def bind(self, prefix, program, current, route):
        target = {"A2H": ["high"], "A2L": ["low"], "H2A": ["high", "low"]}[route]
        fields = {"x": ["x"], "source_x": ["x"], "s": target, "query_rows": [], "source_rows": []}
        if route != "H2A":
            fields["partner"] = ["low" if route == "A2H" else "high"]
        env = {}
        for name, sources in fields.items():
            if name in program.ports:
                inputs = [current[k] for k in sources] + [self.index]
                env[name] = _record(self.values, f"{prefix}.route.{name}", program.ports[name], inputs,
                                    f"roles.{name}", route, "route", None)
        return env, target

    def update(self, prefix, current, target, result):
        # Carry the untouched bank through the step, even for unequal bank widths.
        updated = current.copy()
        for side in target:
            updated[side] = _record(self.values, f"{prefix}.bank.{side}", self.ports[side],
                                    [result, self.index], "roles.s", "write_bank", "route", None)
        return updated


def outputs(values, final):
    scalars = []
    for side in ("high", "low"):
        key = final[side]
        port = Port(**values[key]["port"])
        yield f"{side}_sphere_feature", side, [key], "feature", port
        port = Port(side, "0e", port.width)
        scalar = _record(values, f"head.{side}", port, [key], "roles.head", "degree_zero", "route", None)
        scalars.append(scalar)
        yield f"{side}_atom_feature", side, [scalar], "feature", port
    index = "topology.roles"
    yield "atom_restore_index", "restore", [index], "feature", Port(**values[index]["port"])
    port = Port("node", "0e", values[scalars[0]]["port"]["width"])
    key = _record(values, "head.restored", port, [*scalars, index], "roles.head", "restore", "route", None)
    yield "atom_feature", "s", [key], "feature", port
