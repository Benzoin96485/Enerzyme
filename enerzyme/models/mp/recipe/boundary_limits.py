"""One-sided domain bounds and branch matching on the live source graph.

The graph is in call order, even for tied modules. A row's interval bounds
its value, independently of the order of a *difference* between two graphs.
Only an affine distance with an exact simple root licenses subtracting a
pole order. Merely excluding zero on an open branch gives no such bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import inf, isclose

from .contracts import node_contract
from .dependencies import analyze_dependencies, paths, trace
from .obligations import proof_obligations


@dataclass(frozen=True)
class Interval:
    lo: float = -inf
    hi: float = inf
    # y = slope * distance + offset on this row. Use exact literal values
    # for zero tests. Rounding a nearly cancelled denominator is unsound.
    affine: tuple | None = None

    def scale(self, k):
        if not k:
            return ZERO
        k = Fraction(k)
        a = tuple(x * k for x in self.affine) if self.affine else None
        lo, hi = self.lo * k, self.hi * k
        return Interval(min(lo, hi), max(lo, hi), a)

    def add(self, other):
        a = None
        if self.affine and other.affine:
            a = tuple(x + y for x, y in zip(self.affine, other.affine))
        return Interval(self.lo + other.lo, self.hi + other.hi, a)

    def root(self, threshold):
        if self.affine and self.affine[0]:
            return (Fraction(threshold) - self.affine[1]) / self.affine[0]


ANY = Interval()
ZERO = Interval(0, 0, (0, 0))
ONE = Interval(1, 1, (0, 1))
NONNEGATIVE = Interval(0)


def _range(node, name, args, radius, rule):
    op, opt = node["operation"], node.get("literal")
    if node["rule"] == "zero":
        return ZERO
    if op == "input":
        if name in ("bond_length", "fragment_distance"):
            return Interval(0, Fraction(radius), (1, 0))
        if name == "window":
            return NONNEGATIVE
    if node["family"] != "recipe":
        return ANY
    if op in ("ones", "ones_like"):
        return ONE
    if not args:
        return ANY
    x = args[0]
    if op in ("sender", "receiver", "split", "split_widths", "repeat_channels", "head_split"):
        # A gather does not turn a node's distance into this edge's distance.
        return Interval(x.lo, x.hi)
    if op == "scale":
        return x.scale(opt)
    if op == "divide" and isinstance(opt, (float, int)):
        return x.scale(1 / Fraction(opt))
    if op in ("add", "sub"):
        return x.add(args[1] if op == "add" else args[1].scale(-1))
    if op == "clamp":
        lo = Fraction(opt["min"]) if opt.get("min") is not None else -inf
        hi = Fraction(opt["max"]) if opt.get("max") is not None else inf
        return Interval(min(hi, max(lo, x.lo)), min(hi, max(lo, x.hi)))
    if op == "concat" or rule == "select":
        return Interval(min(a.lo for a in args), max(a.hi for a in args))
    if op in ("dot", "mul", "degree_dot", "irreps_dot") and node["inputs"][0] == node["inputs"][1]:
        return NONNEGATIVE
    if op == "tanh" and x.lo >= 0:
        return Interval(0, 1)
    if op == "mul":
        y = args[1]
        if x.lo == x.hi:
            return y.scale(x.lo)
        if y.lo == y.hi:
            return x.scale(y.lo)
        if min(x.lo, y.lo) >= 0:
            return Interval(x.lo * y.lo)
    if op in ("abs", "relu", "norm", "pair_distance", "power_window", "switch_window", "sigmoid",
              "softplus", "rsqrt_offset"):
        return NONNEGATIVE
    if op in ("sqrt", "sqrt_offset"):
        # Use a rational lower bound on sqrt(z) for z > 0.
        lo = x.lo + Fraction(opt or 0)
        return Interval(max(0, min(1, lo)))
    if rule == "sum" and x.lo >= 0:
        return NONNEGATIVE  # the receiver may have no incoming edges
    return ANY


def _domain(item, node, intervals, radius):
    """Return a bound, the signed order contributed at a simple root and its location."""
    kind = item["kind"]
    if kind == "nonzero_parameter":
        return "unknown", None, None
    value = intervals[item["operand"]]
    offset = Fraction(item["offset"])
    positive = kind in ("positive_shift", "positive_root")
    if value.lo + offset > 0 or (not positive and value.hi + offset < 0):
        return "bounded", 0, None
    root = value.root(-offset)
    if root is not None:
        if 0 < root < radius:
            return "interior_singularity", None, float(root)
        if root == radius and (not positive or value.affine[0] < 0):
            exponent = node_contract(node).exponent
            return "simple_root", exponent, radius
        if root == 0 and (not positive or value.affine[0] > 0):
            # Collisions are excluded. Every contact here has positive radius.
            return "bounded", 0, None
    if (positive and value.hi + offset <= 0) or value.lo == value.hi == -offset:
        return "invalid_domain", None, None
    return "unknown", None, None


def _call(key):
    parts = key.split(".", 2)
    if len(parts) == 3 and parts[0].isdigit():
        return int(parts[0]), parts[1], parts[2]
    return None, None, key


class BoundaryLimits:
    """Check obligations on exactly the numerical and control paths to the outputs."""

    def __init__(self, model, spec, programs, cutoff, repeats, windows):
        from ...layers import BaseFFCore
        from .symmetry import analyze_symmetry
        from .continuity import _input_window

        built = isinstance(model, BaseFFCore) and bool(getattr(model, "post_sequence", ()))
        if repeats and repeats != 1:
            spec = dict(spec, schedule=spec["schedule"] * repeats)
        # A bare Core and a proposed edit only have the source output contract.
        if built:
            source = analyze_symmetry(model, verify_rewrites=getattr(model, "layer_plan", None) is not None)
        else:
            source = analyze_symmetry(spec)
        self.unsupported = None
        if built and "E" not in source["outputs"]:
            self.unsupported = source.get("unsupported", "missing energy path")
            source = analyze_symmetry(spec)
        fields = getattr(model, "energy_features", None)
        if fields and all(field in source["outputs"] for field in fields):
            source["outputs"] = {field: source["outputs"][field] for field in fields}
        self.output = "E" if "E" in source["outputs"] else None
        self.values = source["values"]
        self.flow = analyze_dependencies(source, output=self.output)
        self.roots = [key for name, item in source["outputs"].items()
                      if self.output in (None, name) for key in item["inputs"]]
        # Numerical and control reachability can be strictly smaller than
        # source reachability. In particular ones_like needs a row shape,
        # never the value computed to supply that shape.
        operands = {}
        for key, row in self.flow.items():
            inputs = list(dict.fromkeys(row["data"] + row["controls"]))
            if "predicate" in row and len(set(row["data"])) == 1:
                inputs = row["data"]
            operands[key] = {"inputs": inputs}
        self.paths = paths(operands, self.roots)
        self.flow = {k: row for k, row in self.flow.items() if k in self.paths}
        self.features = sorted(key.split(".", 1)[1] for key in self.flow
                               if key.startswith("Core.") and self.values[key]["operation"] == "feature")
        self.obligations = [o for o in proof_obligations(source, output=self.output, actions=())
                            if o["property"] in ("branch", "domain") and o["value"] in self.flow]
        self.intervals = {}
        self.rules = {}
        self.radii = {}
        self.windows = {}
        # Multi-output operations preserve channel ranges only for actual
        # slices of a packed input. A reshuffle or projection loses the bound.
        columns = {}
        for block, program in programs.items():
            for op in program.ops:
                if op.kind not in ("split", "split_widths"):
                    continue
                source_field, = op.inputs
                packed = windows.get(source_field)
                if (source_field != "rbf" and source_field not in program.fixed_inputs) or not getattr(packed, "lower_bounds", ()):
                    continue
                lower = [lo for (width, *_), lo in zip(packed.fields, packed.lower_bounds, strict=True)
                         for _ in range(width)]
                start = 0
                for result in op.outputs:
                    end = start + program.ports[result].width
                    if end <= len(lower):
                        columns[block, result] = Interval(min(lower[start:end]))
                    start = end
        self.domains = {}
        self.by_value = {}
        for key, row in self.flow.items():
            node = self.values[key]
            step, block, name = _call(key)
            program = programs.get(block)
            radius = min(cutoff, program.cutoff or cutoff) if program else cutoff
            if node["port"]["domain"] == "fragment_edge":
                radius = spec["fragments"]["cutoff"]
            self.radii[key] = radius
            if name == "input.window" and program:
                self.windows[key] = _input_window(spec, windows, radius, program.cutoff)
            contract = node_contract(node)
            rule = self.rules[key] = contract.boundary if contract else None
            args = [self.intervals[k] for k in row["data"]]
            self.intervals[key] = columns.get((block, name)) or _range(
                node, name.removeprefix("input."), args, radius, rule
            )
        for item in self.obligations:
            key = item["value"]
            self.by_value.setdefault(key, []).append(item)
            if item["property"] == "domain":
                self.domains[key] = _domain(item, self.values[key], self.intervals, self.radii[key])

    def live(self, key):
        return key not in self.values or key in self.flow

    def evidence(self, key):
        node = self.values[key]
        output = dict(value=key, location=node["location"], trace=trace(self.paths, key))
        if self.output:
            output["target"] = self.output
        return output

    def _support(self, key):
        """Reduce positive rescalings of a single support or its sum to the gate."""
        while self.values[key]["operation"] == "scale" and self.values[key].get("literal"):
            key, = self.flow[key]["data"]
        if self.rules[key] == "sum":
            key = self.flow[key]["data"][0]
        fact = self.windows.get(key)
        if fact and fact.support and fact.support <= self.radii[key]:
            return fact.support, fact.clip[1] if fact.clip else fact.power
        node = self.values[key]
        if node["operation"] in ("power_window", "switch_window"):
            operand = self.flow[key]["data"][0]
            if self.intervals[operand].affine == (1, 0):
                opt = node["literal"]
                if opt["cutoff"] <= self.radii[key]:
                    return opt["cutoff"], node_contract(node).exponent
        return None, None

    def _zero_orders(self, predicate, power):
        """Orders of zero on the predicate surface, including shared state aliases."""
        zero = {predicate: power}
        while self.values[predicate]["operation"] == "scale" and self.values[predicate].get("literal"):
            predicate, = self.flow[predicate]["data"]
            zero[predicate] = power
        for key, row in self.flow.items():
            if key in zero:
                continue
            rule, data = self.rules[key], row["data"]
            if rule == "product":
                zero[key] = sum(zero.get(k, 0) for k in data)
            elif rule in ("preserve", "mix") and data:
                # Never transfer a pointwise zero across a gather or a sum
                # over unrelated rows, even when the tensor shapes agree.
                if self.values[key]["operation"] == "edge_reverse":
                    continue
                zero[key] = min(zero.get(k, 0) for k in data)
            elif self.values[key]["rule"] == "zero":
                zero[key] = inf
        return zero

    def _gap(self, left, right, zero):
        """Bound the order of the two expressions' difference after common terms cancel."""
        if left == right:
            return inf
        for key, other in ((left, right), (right, left)):
            op = self.values[key]["operation"]
            args = self.flow[key]["data"]
            if op == "add" and other in args:
                return zero.get(args[1 - args.index(other)], 0)
            if op == "sub" and args[0] == other:
                return zero.get(args[1], 0)
        return min(zero.get(left, 0), zero.get(right, 0))

    def _propagate(self, site, power, zero):
        """Propagate the jump through every use, counting all uses at a product.

        A shared smooth map preserves agreement to the requested order. For
        each differing factor subtract the two products by telescoping. A
        later predicate has a separate obligation. An unverified map cannot
        establish matching. Layout inputs never carry numerical jumps.
        """
        change = {site: power}
        for key, row in self.flow.items():
            if key == site:
                continue
            data = row["data"]
            if not any(k in change for k in data):
                continue
            node = self.values[key]
            if node_contract(node) is None or not node["rule"]:
                return None
            if self.rules[key] == "product":
                change[key] = min(change[k] + sum(zero.get(s, 0) for j, s in enumerate(data) if j != i)
                                  for i, k in enumerate(data) if k in change)
            else:
                change[key] = min(change[k] for k in data if k in change)
        return min((change.get(k, inf) for k in self.roots), default=inf)

    def _predicate(self, item):
        key = item["value"]
        test, threshold = item["predicate"], item["threshold"]
        left, right = self.flow[key]["data"]
        if left == right:
            return None, inf
        interval = self.intervals[test]
        if (item["predicate_activity"] == "fixed" and self._fixed(test)
                or interval.lo >= threshold or interval.hi < threshold):
            return None, inf
        radius = interval.root(threshold)
        power = 1
        if radius is not None:
            if not 0 < radius < self.radii[key]:
                return None, inf
            radius = float(radius)
        elif threshold == 0:
            radius, support_order = self._support(test)
            power = support_order or 1
        zero = self._zero_orders(test, power) if threshold == 0 else {}
        gap = self._gap(left, right, zero)
        return radius, self._propagate(key, gap, zero)

    def _fixed(self, key):
        """Species-only gathers remain fixed on a surviving row.

        A count, a row guard or another dynamic predicate can still change
        a value with no ordinary coordinate pullback.
        """
        pending, seen = [key], set()
        while pending:
            k = pending.pop()
            if k in seen:
                continue
            seen.add(k)
            flow = self.flow[k]
            if (flow["activity"] != "fixed" or "row_guard" in flow
                    or self.rules[k] in ("sum", "mean", "mass", "attention")):
                return False
            pending.extend(flow["data"])
            if "predicate" in flow and flow["predicate"] in self.flow:
                pending.append(flow["predicate"])
        return True

    def finish(self, report, record):
        from .continuity import _Fact

        checks = report["checks"]
        report["boundary_scope"] = self.output or "exposed_features"
        report["domains"] = [
            dict(self.evidence(key), operation=self.values[key]["operation"], result=state,
                 exponent=power, cutoff=radius, conditions=self.flow[key]["domain_conditions"])
            for key, (state, power, radius) in self.domains.items()
        ]
        # Attach actual output paths to the existing specialized leg proofs.
        for check in checks:
            if "step" not in check or "output" not in check:
                continue
            key = f'{check["step"]}.{check["block"]}.{check["output"]}'
            if key in self.flow:
                check.update(self.evidence(key))
                if items := self.by_value.get(key):
                    check["conditions"] = [i["kind"] for i in items]
                    if guard := self.flow[key].get("row_guard"):
                        check["row_guard"] = guard

        def emit(item, reason, power, radius=None, **details):
            if power == inf:
                return
            key = item["value"]
            step, block, name = _call(key)
            info = dict(self.evidence(key), operation=item["operation"], output=name, role=item["property"],
                        condition={k: v for k, v in item.items() if k in (
                            "kind", "operand", "threshold", "comparison", "predicate", "predicate_activity",
                            "offset", "row_guard", "when", "parameter", "reduction", "receiver", "parameters"
                        )}, **details)
            if step is not None:
                info.update(step=step, block=block)
            graph = "short" if radius is not None else "scalar"
            if radius is not None and self.values[key]["port"]["domain"] == "fragment_edge":
                graph = "fragment"
            record(graph, radius, _Fact(power, reason, tuple(item["trace"])), **info)

        seen = set()
        for item in self.obligations:
            key, kind = item["value"], item["kind"]
            if (key, kind) in seen:
                continue
            seen.add((key, kind))
            node = self.values[key]
            if kind in ("radial_clip", "switch"):
                radius = item["parameters"]["cutoff"]
                for check in checks:
                    if check.get("role") == "inner_window" and check["cutoff"] == radius:
                        if (check.get("value") in item["trace"] or check.get("output") == _call(key)[2]
                                or any(_call(k)[2] == "input." + check.get("output", "") for k in item["trace"])):
                            check["clip"] = dict(self.evidence(key), operation=item["operation"], cutoff=radius)
            if item["property"] == "domain":
                result, exponent, radius = self.domains[key]
                if result in ("unknown", "interior_singularity", "invalid_domain"):
                    emit(item, "unproved_domain" if result == "unknown" else result,
                         None if result == "unknown" else 0, radius)
                elif result == "simple_root" and node["port"]["domain"] != "edge":
                    emit(item, "unproved_domain", None, radius)
            elif kind in ("radial_clip", "switch") and node["family"] == "recipe":
                # A user can bind a scalar to the name of a distance. Its
                # threshold is only a radius if the operand proves that.
                operand = item["operand"]
                x = self.intervals[operand]
                threshold = item["parameters"]["cutoff"]
                if x.affine != (1, 0) and x.lo < threshold < x.hi and not self._fixed(operand):
                    root = x.root(threshold)
                    emit(item, "scalar_clip", node_contract(node).exponent,
                         float(root) if root is not None else None)
            elif kind == "predicate":
                radius, power = self._predicate(item)
                emit(item, "branch_mismatch" if not power else "matching_branches", power, radius,
                     alternatives=self.flow[key]["data"])
            elif kind == "receiver_floor":
                # The two branches agree at the positive floor but their
                # derivatives need not match. A sum threshold has no length unit.
                arg = item["operand"]
                if not self._fixed(key) and self.intervals[arg].hi > 0:
                    emit(item, "receiver_floor", 1)
            elif kind == "empty_rows" and node["operation"] == "feature_norm":
                guard = item["row_guard"]
                if self.values[guard]["port"]["domain"] != "node":
                    emit(item, "empty_graph_branch", 0, self.radii[key])
            elif kind == "kink" and report["order"] > 0 and not self._fixed(key):
                x = self.intervals[item["operand"]]
                if x.lo < 0 < x.hi:
                    root = x.root(0)
                    if root is None:
                        emit(item, "unproved_kink", None)
                    else:
                        emit(item, "activation_kink", 1, float(root))
            elif kind == "clamp" and not self._fixed(key):
                value = self.intervals[item["operand"]]
                for threshold in item["parameters"].values():
                    if threshold is not None and value.lo < threshold < value.hi:
                        root = value.root(threshold)
                        emit(item, "clamp", 1, float(root) if root is not None else None, threshold=threshold)
            elif kind == "fractional" and not self._fixed(key):
                opt = node["literal"]
                fractional = [x for x in opt["exponents"] if not isclose(x, round(x))]
                if fractional:
                    # sign(x) max(|x|, e)^m jumps by 2 e^m at zero when
                    # e > 0. Without a floor its order is m.
                    emit(item, "signed_power_floor", 0 if opt["epsilon"] else min(fractional),
                         floor=opt["epsilon"], exponents=fractional)
            elif kind == "fallback" and not self._fixed(key):
                # At zero mass a uniform correction replaces a vanishing
                # weighted correction. Only a strict mass bound rules it out.
                weights = node["inputs"][1]
                if self.intervals[weights].lo <= 0:
                    emit(item, "uniform_fallback", 0, weights=weights)
            elif kind in ("extremum", "axial") and not self._fixed(key):
                # Max and absolute value are continuous. Whether the extremum
                # changes or a nonsmooth projection reaches zero is unresolved.
                if report["order"] > 0:
                    emit(item, "unproved_" + kind, None)
        for key in self.flow:
            node = self.values[key]
            if not node["rule"] and node["family"] == "layer":
                record("source", None, _Fact(None, "unverified_layer", tuple(trace(self.paths, key))),
                       operation=node["operation"], **self.evidence(key))
        if not checks and all(self._fixed(k) for k in self.roots):
            record("fixed", None, _Fact(3, "fixed_output", tuple(self.roots)))
        if self.unsupported:
            report["source_limitation"] = self.unsupported
            if not any(r["status"] == "unknown" for r in checks):
                record("source", None, _Fact(None, "missing_output_path", ()), detail=self.unsupported)
