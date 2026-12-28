"""Expose the angular and channel indices hidden inside direct-sum products.

One path consumes two specific input terms and contributes to one output
slot. The slot, the radial weight offset and the degree are distinct indices.
Do not simplify the layouts before assigning slots.
"""

from dataclasses import dataclass
from math import prod

from e3nn import o3

from ..equivariant.cg import exchange_groups, pair_groups, tower_paths


@dataclass(frozen=True)
class Coupling:
    left: o3.Irreps
    right: o3.Irreps
    output: o3.Irreps
    paths: tuple
    mode: str
    weight: str
    normalization: str

    @property
    def equation(self):
        # Row indices are implicit. The coefficient tensor includes the
        # path's normalization. 'u', 'v', 'w' are multiplicities.
        u, v, w = self.mode
        terms = [u + "i", v + "j", "ijk"]
        if self.weight not in ("none", "path"):
            terms.append("".join(dict.fromkeys(self.mode)))
        return ",".join(terms) + "->" + w + "k"

    def weights(self):
        """Contiguous offsets in instruction order, including shared weights."""
        start = 0
        for i, j, k in self.paths:
            widths = (self.left[i].mul, self.right[j].mul, self.output[k].mul)
            shape = tuple(dict(zip(self.mode, widths)).values())
            if self.weight == "path":
                shape = ()
            if self.weight == "none":
                yield None
            else:
                yield dict(offset=start, shape=shape)
                start += prod(shape)

    def weighted_groups(self):
        """Group angular projections while preserving each weight block.

        The two input channel counts belong to the pair. Only a full
        product has a third, independently sized output channel axis.
        """
        if self.mode not in ("uvu", "uvw") or self.weight not in ("row", "shared"):
            return ()
        weights = tuple(self.weights())
        groups = []
        for entries in pair_groups(self.paths):
            i, j, _ = self.paths[entries[0][0]]
            terms = []
            for index, _ in entries:
                k = self.paths[index][2]
                terms.append(
                    dict(
                        path=index,
                        output=k,
                        magnetic=self.output[k].ir.dim,
                        offset=weights[index]["offset"],
                        shape=weights[index]["shape"],
                    )
                )
            groups.append(
                dict(
                    inputs=(i, j),
                    channels=(self.left[i].mul, self.right[j].mul),
                    terms=terms,
                )
            )
        return tuple(groups)

    def conditioning(self, op, program):
        """The right operand's structure must follow from the typed graph."""
        if self.mode != "uvw" or self.weight != "shared":
            return None
        if fixed_species(op, program):
            return "species"
        if len(self.right) == 1 and self.right[0].ir.l == 0:
            if any(p.kind == "ones" and p.name == op.inputs[1] for p in program.ops):
                return "unit"
            return "scalar" if self.right[0].mul == 1 else "dense"
        return None

    def projection(self, method, *, conditioning=None):
        """Lower a weighted product to a schedule containing no tensor values."""
        groups = self.weighted_groups()
        full = self.mode == "uvw"
        if not groups or not method.endswith(self.mode):
            return None
        if conditioning is not None and (
            not full
            or self.weight != "shared"
            or method != "project_uvw"
            or len(self.right) != 1
            or self.right[0].ir.l != 0
            or conditioning not in ("unit", "scalar", "species", "dense")
            or (conditioning in ("unit", "scalar") and self.right[0].mul != 1)
        ):
            return None
        if not full:
            if not any(len(group["terms"]) > 1 for group in groups):
                return None
            if {k for _, _, k in self.paths} != set(range(len(self.output))):
                return None
            if any(self.left[i].mul != self.output[k].mul for i, _, k in self.paths):
                return None
        extra = {}
        if full:
            extra = dict(
                output=tuple((t.mul, t.ir.dim) for t in self.output),
                conditioning=conditioning,
                rescale=self.normalization == "rescale",
            )
        blocks = []
        slots = [[] for _ in self.output]
        for index, (_, _, k) in enumerate(self.paths):
            slots[k].append(index)
        fixed = rows = 0
        for group in groups:
            i, j = group["inputs"]
            u, v = group["channels"]
            a, b = self.left[i].ir, self.right[j].ir
            terms = tuple(
                (
                    term["path"],
                    term["output"],
                    term["offset"],
                    term["magnetic"],
                    f"_w3j_{a.l}_{b.l}_{self.output[term['output']].ir.l}",
                )
                for term in group["terms"]
            )
            blocks.append((i, j, u, v, a.dim, b.dim, terms))
            columns = sum(term[3] for term in terms)
            if full and conditioning is not None:
                # A single scalar scales the features and broadcasts the
                # shared matrix. Only multi-channel attributes require a
                # separate u-by-w matrix per row.
                if conditioning == "scalar":
                    rows += u * a.dim
                elif conditioning in ("species", "dense"):
                    channels = sum(u * self.output[k].mul for _, k, *_ in terms)
                    rows += channels
                    if conditioning == "dense":
                        fixed += v * channels  # Transposed channel bank.
                continue
            # The reference already stores a weighted result per path.
            # Budget for packed coefficients, projections and intermediates.
            # With multiple right channels the factored schedule can
            # materialize the transpose, and weighting needs a temporary
            # before the sum over v. Neither copy is needed at v=1.
            copies = 2 if v > 1 else 1
            if a.l and b.l:
                fixed += 2 * a.dim * b.dim * columns
                if method in ("project_uvu", "project_uvw", "reduce_uvw"):
                    rows += u * v * a.dim * b.dim
                else:
                    rows += copies * v * a.dim * columns
            rows += copies * u * v * columns
        if method.startswith("reduce_"):
            # Complete all paths reading one left term before packing
            # the next. Slots still accumulate in instruction order.
            blocks.sort(key=lambda group: group[0])
        return dict(
            method=method,
            **extra,
            shared=self.weight == "shared",
            left=tuple(term.dim for term in self.left),
            right=tuple(term.dim for term in self.right),
            groups=tuple(blocks),
            slots=tuple(tuple(indices) for indices in slots),
            fixed=fixed,
            per_row=rows,
        )

    def scalar_harmonics(self):
        """Find the degree and radial slot for each independent output term."""
        if (
            self.mode != "uvu"
            or self.weight != "row"
            or self.normalization != "component"
            or len(self.left) != 1
            or str(self.left[0].ir) != "0e"
            or len(self.paths) != len(self.output)
        ):
            return None
        slots = [None] * len(self.output)
        for slot, (_, j, k) in enumerate(self.paths):
            source, target = self.right[j], self.output[k]
            if (
                source.mul != 1
                or source.ir != target.ir
                or target.mul != self.left[0].mul
                or slots[k] is not None
            ):
                return None
            slots[k] = (source.ir.l, slot)
        return tuple(slots)

    def describe(self):
        groups = self.weighted_groups()
        extra = {}
        if groups:
            extra = dict(
                weight_axes=(("row",) if self.weight == "row" else ())
                + tuple(dict.fromkeys(self.mode)),
                projection_groups=groups,
            )
        return dict(
            equation=self.equation,
            layouts=[str(t) for t in (self.left, self.right, self.output)],
            mode=self.mode,
            weight=self.weight,
            normalization=self.normalization,
            **extra,
            paths=[
                dict(terms=indices, weight=weight)
                for indices, weight in zip(self.paths, self.weights())
            ],
        )


def fixed_species(op, program):
    """Only an element table from geometry has a proven integer index."""
    return (
        op.inputs[1] == "attributes"
        and "attributes" in program.fixed_inputs
        and program.ports["attributes"].domain == "node"
        and "_atomic_numbers" in program.fixed_inputs
    )


def coupling(op, ports):
    """Read the very same ordered instruction lists used to build the operators."""
    kind = op.kind
    if kind not in (
        "couple",
        "sparse_cg",
        "exchange_cg",
        "shared_cg",
        "channel_product",
        "irreps_tp",
        "irreps_channelwise",
        "irreps_square",
        "irreps_uuu",
        "irreps_fc",
        "irreps_fc_rs",
        "irreps_depthwise",
        "irreps_depthwise_shared",
    ):
        return None
    from .irreps import (
        _layout,
        _fc_paths,
        _uuu_layout,
        _tp_paths,
        _channelwise_paths,
        depthwise_paths,
        generate_paths,
    )

    left = _layout(ports[op.inputs[0]])
    right = left if kind == "irreps_square" else _layout(ports[op.inputs[1]])
    result = _layout(ports[op.name])
    opts = op.literal if isinstance(op.literal, dict) else {}
    if kind == "couple":
        return Coupling(left, right, result, ((0, 0, 0),), "uuu", "none", "orthonormal")
    if kind in ("sparse_cg", "exchange_cg", "shared_cg"):
        paths = tower_paths(left.lmax, right.lmax, result.lmax)
        return Coupling(left, right, result, paths, "uuu", "path", "path_norm")
    if kind == "channel_product":
        from ..equivariant.e3nn.channel_product import channel_paths

        instructions = channel_paths(left, right, result)
        weight = "shared" if opts.get("path_channel_coupling", True) else "path"
        normalization = "component_no_average"
    elif kind in ("irreps_fc", "irreps_fc_rs"):
        result = o3.Irreps(opts["out"] if opts else op.literal)
        if kind == "irreps_fc_rs" and opts.get("merge", True):
            left, right = left.simplify(), right.simplify()
        paths = _fc_paths(left, right, result, opts)
        normalization = "rescale" if kind == "irreps_fc_rs" else "component"
        return Coupling(
            left,
            right,
            result,
            paths,
            "uvw",
            "row" if len(op.inputs) == 3 else "shared",
            normalization,
        )
    else:
        target = o3.Irreps(opts["out"] if opts else op.literal)
        normalization = "component"
        if kind in ("irreps_uuu", "irreps_square"):
            left, right = (_uuu_layout(x, opts.get("width")) for x in (left, right))
            instructions, result = generate_paths(
                target,
                left,
                right,
                e3nn_mode="uuu",
                identical_inputs=kind == "irreps_square",
                l1l2=opts.get("l1l2"),
            )
            weight = "none"
        elif kind == "irreps_tp":
            result, instructions = _tp_paths(left, right, target, opts)
            weight = "row"
        elif kind == "irreps_channelwise":
            instructions, result = _channelwise_paths(left, right, target, opts)
            weight = "row"
        else:
            result, instructions = depthwise_paths(left, right, target)
            weight = "shared" if kind == "irreps_depthwise_shared" else "row"
            normalization = "rescale"
    return Coupling(
        left,
        right,
        result,
        tuple(tuple(p[:3]) for p in instructions),
        instructions[0][3],
        weight,
        normalization,
    )


def exchange(op, product):
    """Return summable pairs. Equal irreps alone do not imply equal slots."""
    if (
        op.inputs[0] != op.inputs[1]
        or product.weight != "path"
        or product.mode != "uuu"
        or product.left != product.right
    ):
        return ()
    return tuple((a, b) for a, b in exchange_groups(product.paths) if b is not None)


def shared_pairs(product, *, folded=False):
    """Indices projecting one ordered pair of input slots to multiple outputs."""
    entries = exchange_groups(product.paths) if folded else None
    return tuple(
        tuple(i for i, _ in group)
        for group in pair_groups(product.paths, entries)
        if len(group) > 1
    )


def sparse_workspace(op, ports):
    """Extra coefficient storage and row-dependent intermediates, in elements."""
    product = coupling(op, ports)
    fixed = per_row = 0
    folded = op.kind == "exchange_cg" or (
        op.kind == "shared_cg" and op.literal["exchange"]
    )
    if folded:
        for index, _ in exchange(op, product):
            i, j, k = product.paths[index]
            # Folded bank and the weighted first operand.
            fixed += (
                2
                * product.left[i].ir.dim
                * product.right[j].ir.dim
                * product.output[k].ir.dim
            )
    if op.kind == "shared_cg":
        for group in shared_pairs(product, folded=folded):
            i, j, _ = product.paths[group[0]]
            pair = product.left[i].ir.dim * product.right[j].ir.dim
            columns = sum(
                product.output[product.paths[index][2]].ir.dim for index in group
            )
            fixed += pair * columns
            per_row += product.left[i].mul * (pair + columns)
    return fixed, per_row


def symmetric_equation(order, scalar):
    """Direct (unrolled) term of a symmetric polynomial with element mixing.

    The stored U tensors omit the singleton magnetic axis for a scalar.
    The fast implementation contracts the same terms in Horner order.
    """
    indices = "ijkl"[:order]
    magnetic = "" if scalar else "m"
    terms = [magnetic + indices + "p", "epc", "e", *("c" + axis for axis in indices)]
    return ",".join(terms) + "->c" + magnetic


def quadratic_forms(op, program):
    """Named xᵀ A y terms, with the vector order determined by the matrix axes."""
    if op.kind == "gaussian_overlap":
        _, sigma, _, vector = op.inputs
        for name, side in zip(op.outputs[1:3], ("left", "right")):
            yield name, (vector, f"{side}({sigma})", vector)
    elif op.kind == "contract" and len(op.inputs) == 3:
        from .contractions import from_op

        order = from_op(op, program).bilinear_form()
        if order:
            yield op.name, tuple(op.inputs[i] for i in order)


def composite(op, program):
    """Yield logical per-row expressions, retaining original operand identities."""
    ports = program.ports
    kind = op.kind
    product = coupling(op, ports)
    if product is not None:
        detail = product.describe()
        if product.mode == "uvw":
            detail["channel_mix"] = product.conditioning(op, program) or product.weight
        yield dict(
            family="cg",
            **detail,
            exchange_pairs=exchange(op, product) if kind == "sparse_cg" else (),
            shared_pairs=shared_pairs(product),
        )
    elif kind == "cartesian_couple":
        from ..equivariant.cartesian_rank import cartesian_indices
        from .cartesian_moments import _rank
        from .contractions import check

        args = [ports[n] for n in op.inputs]
        a, b = map(_rank, args)
        k = (a + b - op.literal) // 2
        left, right, out, scale = cartesian_indices(a, b, op.literal, k)
        formula = check(args, dict(equation=f"{left}c,{right}c->{out}c"))
        yield dict(family="cartesian", equation=formula.equation, scale=scale)
    elif kind in ("irreps_symmetric", "irreps_symmetric_indexed"):
        from .irreps import _layout

        layout = _layout(ports[op.name])
        for slot, term in enumerate(layout):
            for order in range(1, op.literal["correlation"] + 1):
                yield dict(
                    family="symmetric",
                    equation=symmetric_equation(order, term.ir.l == 0),
                    order=order,
                    slot=slot,
                    irrep=str(term.ir),
                    channels=term.mul,
                    coefficient=f"U_matrix_{order}",
                    indexed=kind.endswith("_indexed"),
                )
    elif kind == "gaussian_overlap":
        _, sigma, d, _ = op.inputs
        precision, _, _, trace, stats = op.outputs
        a, b = f"left({sigma})", f"right({sigma})"
        for term, values in quadratic_forms(op, program):
            yield dict(
                family="gaussian", term=term, equation="ic,ijc,jc->c", operands=values
            )
        for term, equation, values in (
            (trace, "iic->c", (f"{a}+{b}",)),
            (f"{stats}.distance_squared", "ic,ic->c", (d, precision)),
            (f"{stats}.frobenius", "ijc,ijc->c", (a, b)),
        ):
            yield dict(family="gaussian", term=term, equation=equation, operands=values)
