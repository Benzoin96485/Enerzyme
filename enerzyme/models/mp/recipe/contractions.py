"""Typed Einstein sums with a separate row domain and channel layout.

A free spatial index is carried from exactly one operand. A summed spatial
index pairs two copies of the same orthogonal representation. Treating
indices as types prevents e.g. contracting two different SO(2) orders just
because their real component axes both have length two.
"""

from collections import Counter
from dataclasses import dataclass, replace
from itertools import combinations
from math import prod
import re

from ..dataflow import Dataflow, Op
from ..ops import contraction
from .ir import Port, _require

# z denotes the implicit row. c is a channel, h a head, d its inner channel.
_SPATIAL = "ijklmnpqrstuvwxyabefgo"
_XYZ = ("1o", 3)
_PRODUCTS = (
    "contract",
    "mul",
    "dot",
    "head_mul",
    "head_dot",
    "component_head_dot",
    "cartesian_contract",
)
_READS = ("receiver", "sender", "incoming", "outgoing")
REDUCTIONS = {
    "sum_receiver": "receiver",
    "sum_sender": "sender",
    "sum_triplets": "outgoing",
}


def _axes(port):
    rep = port.irrep
    if rep == "0e" and port.coefficients is None:
        return ()
    if rep == "1o" and port.coefficients in (None, 3):
        return (_XYZ,)
    if rep.startswith("cartesian:"):
        rank = int(rep.split(":")[1])
        _require(
            1 <= rank <= 6 and port.coefficients == 3**rank, "invalid Cartesian layout"
        )
        return (_XYZ,) * rank
    if rep == "stf_matrix" or (port.domain == "cloud" and rep in ("covariance", "2e")):
        _require(port.coefficients == 9, "expected a full Cartesian matrix")
        return (_XYZ, _XYZ)
    if (
        rep.startswith("order:")
        or rep in ("local", "sphere")
        or re.fullmatch("[1-6][eo]", rep)
    ):
        return ((rep, port.shape[0]),)
    raise ValueError(f"contract does not support {rep} on {port.domain}")


def _suffix(term):
    if term.endswith("hd"):
        return "hd"
    _require(term.endswith(("c", "h")), "contract terms must end in c, h or hd")
    return term[-1]


def _spatial(term):
    return term[: -len(_suffix(term))]


def _path(terms, result, shapes):
    """Minimize the intermediate row size of a three-factor product."""

    def einsum(inputs, out):
        return ",".join("z" + word for word in inputs) + "->z" + out

    if len(terms) <= 2:
        return ((einsum(terms, result), tuple(range(len(terms)))),)
    choices = []
    for i, j in combinations(range(3), 2):
        k = 3 - i - j
        keep = set(result + terms[k])
        middle = "".join(a for a in dict.fromkeys(terms[i] + terms[j]) if a in keep)
        steps = (
            (einsum((terms[i], terms[j]), middle), (i, j)),
            (einsum((middle, terms[k]), result), (3, k)),
        )
        # A singleton channel can stay broadcast until the last factor.
        sizes = {}
        for pos in (i, j):
            for axis, n in zip(terms[pos], shapes[pos]):
                sizes[axis] = max(n, sizes.get(axis, 1))
        choices.append((prod(sizes[a] for a in middle), steps))
    return min(choices, key=lambda pair: pair[0])[1]


@dataclass(frozen=True)
class Contraction:
    terms: tuple[str, ...]
    result: str
    heads: int | None
    ports: tuple[Port, ...]
    output: Port

    @property
    def equation(self):
        return ",".join(self.terms) + "->" + self.result

    def literal(self):
        opts = dict(equation=self.equation)
        if self.heads is not None:
            opts["heads"] = self.heads
        return opts

    def layout(self):
        shapes = []
        for term, port in zip(self.terms, self.ports):
            shape = tuple(n for _, n in _axes(port))
            channels = (
                (self.heads, port.width // self.heads)
                if term.endswith("hd")
                else (port.width,)
            )
            shapes.append(shape + channels)
        return tuple(shapes), _path(self.terms, self.result, shapes), self.output.shape

    def bilinear_form(self):
        """Locate the row and column operands of xᵀ A y in any input order."""
        if self.result != "c" or len(self.terms) != 3:
            return None
        words = tuple(map(_spatial, self.terms))
        if sorted(map(len, words)) != [1, 1, 2]:
            return None
        for pos, word in enumerate(words):
            if len(word) == 2 and word[0] != word[1] and self.ports[pos].width == 1:
                return words.index(word[0]), pos, words.index(word[1])
        return None

    def specialize(self, op):
        """Select existing primitives from the normalized index incidence."""
        if self.output.domain == "cloud":
            return None  # Full matrix storage, handled by emit() below.
        if self.equation == "hd,hd->h" and self.output.domain == "edge":
            return replace(op, kind="head_dot", literal=self.heads)
        if len(self.terms) != 2:
            return None
        for scalar, value in ((0, 1), (1, 0)):
            if self.terms[value] != self.result:
                continue
            inputs = (op.inputs[scalar], op.inputs[value])
            if (
                self.terms[scalar] == "h"
                and self.result.endswith("hd")
                and self.output.domain == "edge"
            ):
                return Op(op.outputs, "head_mul", inputs)
            if self.terms[scalar] == "c":
                return Op(op.outputs, "mul", inputs)
        if self.heads is not None:
            if (
                self.result == "h"
                and self.terms[0] == self.terms[1]
                and _spatial(self.terms[0])
            ):
                return replace(op, kind="component_head_dot", literal=self.heads)
            return None
        left, right = map(_spatial, self.terms)
        if left and left == right and self.result == "c":
            return replace(op, kind="dot", literal=None)
        if (
            left
            and right == left + _spatial(self.result)
            and all(
                p.irrep == "1o" or p.irrep.startswith("cartesian:") for p in self.ports
            )
        ):
            return replace(op, kind="cartesian_contract", literal=None)
        return None


def check(ports, options):
    """Check one product, including channel broadcast and conservation of spatial indices."""
    _require(
        isinstance(options, dict)
        and set(options) in ({"equation"}, {"equation", "heads"}),
        "contract requires an equation and optional heads",
    )
    text = options["equation"]
    _require(
        isinstance(text, str) and re.fullmatch(r"[a-y]+(,[a-y]+){0,2}->[a-y]+", text),
        "contract needs an explicit equation with one to three operands",
    )
    lhs, out = text.split("->")
    terms = tuple(lhs.split(","))
    _require(len(ports) == len(terms), "wrong operand count for contract")
    domain = ports[0].domain
    _require(
        domain in ("node", "edge", "triplet", "cloud")
        and all(p.domain == domain for p in ports),
        "contract requires a common row domain",
    )
    suffixes = tuple(map(_suffix, (*terms, out)))
    _require(
        all(s == "c" for s in suffixes) or "c" not in suffixes,
        "contract cannot mix c with head channels",
    )
    heads = options.get("heads")
    if "heads" in options:
        _require(
            type(heads) is int and heads > 0 and "hd" in suffixes,
            "invalid contract heads",
        )
    if "c" in suffixes:
        width = max(p.width for p in ports)
        _require(
            all(p.width in (1, width) for p in ports),
            "incompatible contract channel widths",
        )
    else:
        blocks = [p.width for p, suffix in zip(ports, suffixes) if suffix == "hd"]
        counts = [p.width for p, suffix in zip(ports, suffixes) if suffix == "h"]
        heads = heads if heads is not None else (counts[0] if counts else None)
        _require(
            heads
            and blocks
            and all(n == heads for n in counts)
            and len(set(blocks)) == 1
            and blocks[0] % heads == 0,
            "contract needs matching head counts and divisible widths",
        )
        width = heads if suffixes[-1] == "h" else blocks[0]

    axes = {}
    occurrences = Counter()
    for term, port in zip(terms, ports):
        word, layout = _spatial(term), _axes(port)
        _require(
            len(word) == len(layout),
            f"wrong number of spatial indices for {port.irrep}",
        )
        for name, space in zip(word, layout):
            _require(name in _SPATIAL, "reserved index in contract spatial axes")
            _require(
                axes.setdefault(name, space) == space,
                f"mismatched representations on index {name}",
            )
            occurrences[name] += 1
    free = _spatial(out)
    _require(
        len(free) == len(set(free)) and set(free) <= axes.keys(),
        "invalid free contract indices",
    )
    _require(
        all(n == (1 if name in free else 2) for name, n in occurrences.items()),
        "each spatial index must occur once if free or twice if summed",
    )
    if not free:
        output = Port(domain, "0e", width)
    elif len(free) == 1:
        source = next(p for p, term in zip(ports, terms) if free in _spatial(term))
        output = (
            replace(source, width=width)
            if len(_axes(source)) == 1
            else Port(domain, "1o", width)
        )
    else:
        _require(
            len(free) <= 6 and all(axes[n] == _XYZ for n in free),
            "only Cartesian products of rank at most six can retain multiple spatial axes",
        )
        output = Port(domain, f"cartesian:{len(free)}", width, 3 ** len(free))

    # Alpha-renaming makes xᵀAy and uᵀΣv share the same execution plan.
    canonical = str.maketrans(dict(zip(axes, _SPATIAL)))
    return Contraction(
        tuple(term.translate(canonical) for term in terms),
        out.translate(canonical),
        heads,
        tuple(ports),
        output,
    )


def infer(ports, options):
    product = check(ports, options)
    return [product.output], product.literal()


def emit(graph, op, inputs, args):
    product = check(args, op.literal)
    call = graph.call_function
    if order := product.bilinear_form():
        left, matrix, right = (inputs[k] for k in order)
        if args[order[1]].irrep != "covariance":
            matrix = graph.call_method("reshape", (matrix, (-1, 3, 3)))
        return call(contraction.quadratic_form, (left, matrix, right))
    return call(contraction.contract, (inputs, *product.layout()))


def from_op(op, program):
    """Lift existing, typed primitives to the same representation as contract."""
    if op.kind not in _PRODUCTS:
        return None
    args = [program.ports[name] for name in op.inputs]
    if op.kind == "contract":
        return check(args, op.literal)
    try:
        x, y = args
        left = _SPATIAL[: len(_axes(x))]
        right = _SPATIAL[: len(_axes(y))]
        if op.kind in ("head_dot", "component_head_dot"):
            options = dict(equation=f"{left}hd,{right}hd->h", heads=op.literal)
        elif op.kind == "head_mul":
            options = dict(equation=f"h,{right}hd->{right}hd")
        elif op.kind == "mul":
            options = dict(equation=f"c,{right}c->{right}c")
        elif op.kind == "dot":
            options = dict(equation=f"{left}c,{right}c->c")
        else:
            options = dict(equation=f"{left}c,{right}c->{right[len(left):]}c")
        product = check(args, options)
    except ValueError:
        # Packed irreps and grids may require their own metric or storage.
        return None
    return product if product.output == program.ports[op.name] else None


def reads(op, flow):
    """Resolve row maps by definition. Keep names for all non-gathered operands."""
    result = []
    for name in op.inputs:
        source = flow.producer(name, *_READS)
        result.append((source.inputs[0], source.kind) if source else (name, "identity"))
    return tuple(result)


def reduction_operands(reduction, flow, *kinds):
    """Yield private reads and whether they are constant over the reduction."""
    op = flow.private(reduction.inputs[0], *kinds)
    if op is None or len(op.inputs) != 2:
        return
    row = reads(op, flow)
    for position in (1, 0):
        source, access = row[position]
        if access != "identity" and flow.private(op.inputs[position], access):
            yield op, position, source, access, access == REDUCTIONS[reduction.kind]


def gated_reduction(reduction, flow, program, kind):
    """Select a weighted gather or a factored sum from a scalar action."""
    for op, pos, source, access, constant in reduction_operands(
        reduction, flow, "mul", "contract"
    ):
        if constant != (kind == "factor_sum"):
            continue
        gate = op.inputs[1 - pos]
        ports = program.ports
        if ports[gate].irrep != "0e" or ports[gate].width > ports[source].width:
            continue
        # An explicit product must carry all feature axes through unchanged.
        # A checked mul also supports packed layouts without a spatial metric.
        if op.kind == "contract":
            product = from_op(op, program)
            if product.terms[pos] != product.result or product.terms[1 - pos] != "c":
                continue
        options = dict(gather=access, reduce=reduction.kind)
        return Op(reduction.outputs, kind, (gate, source), options)


def factor(reduction, flow, program):
    """Use bilinearity in either operand when its row index is the sum target."""
    for op, position, source, _, constant in reduction_operands(
        reduction, flow, *_PRODUCTS
    ):
        if not constant:
            continue
        product = from_op(op, program)
        if product is None:
            continue
        other = op.inputs[1 - position]
        # A scalar action on the shared feature already has factor_sum.
        if (
            product.terms[1 - position] == "c"
            and product.terms[position] == product.result
            and program.ports[other].width <= program.ports[source].width
        ):
            continue
        options = dict(reduce=reduction.kind, position=position, **product.literal())
        return Op(reduction.outputs, "factored_contraction", (source, other), options)
    return None


def emit_factored(graph, op, inputs, args, sums):
    index, size = sums[op.literal["reduce"]]
    pos = op.literal["position"]
    options = {k: v for k, v in op.literal.items() if k in ("equation", "heads")}
    ordered = [replace(args[0], domain=args[1].domain), args[1]]
    product = check(ordered[::-1] if pos else ordered, options)
    return graph.call_function(
        contraction.factored_sum, (*inputs, index, size, pos, *product.layout())
    )


def explain_contractions(core):
    """List row-local products and terms of composite operators before fusion."""
    from .products import composite
    from .search import search_inputs

    _, programs, _ = search_inputs(core)
    blocks = {}
    for key, program in programs.items():
        flow = Dataflow(program.ops, program.returns)
        rows = []
        for op in program.ops:
            product = from_op(op, program)
            if product is None:
                for detail in composite(op, program):
                    rows.append(dict(
                        operation=op.kind, output=op.name, domain=program.ports[op.name].domain,
                        inputs=[dict(value=name, access=access) for name,access in reads(op,flow)],
                        **detail,
                    ))
                continue
            shapes, steps, out = product.layout()
            operands = [
                dict(value=name, access=access, representation=port.irrep, shape=shape)
                for (name, access), port, shape in zip(
                    reads(op, flow), product.ports, shapes
                )
            ]
            reductions = [
                dict(output=user.name, operation=user.kind)
                for user in program.ops
                if user.kind in REDUCTIONS and user.inputs == op.outputs
            ]
            replacement = product.specialize(op) if op.kind == "contract" else op
            kernel = (
                "quadratic_form"
                if product.bilinear_form()
                else (replacement.kind if replacement is not None else "einsum")
            )
            rows.append(
                dict(
                    family="local",
                    output=op.name,
                    operation=op.kind,
                    domain=product.output.domain,
                    kernel=kernel,
                    **product.literal(),
                    inputs=operands,
                    output_shape=out,
                    reductions=reductions,
                    steps=steps,
                )
            )
        blocks[key] = rows
    return blocks
