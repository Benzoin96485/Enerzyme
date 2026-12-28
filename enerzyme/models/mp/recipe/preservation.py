"""Translation validation of typed recipe blocks under real arithmetic.

The trusted input is a Program from check_recipe, with optional live affine
bindings from search_inputs. Work backwards from the *target instructions*.
Never use a rule's name, match result or list of edits as proof of equality.
Unchanged operations retain their original inputs, options, names and order.
"""

from dataclasses import asdict, replace

from ..dataflow import Dataflow
from . import algebra_preservation, boundary_preservation, lowering_preservation
from .algebra_preservation import _require, _same
from .contractions import REDUCTIONS, from_op
from .ir import check_recipe
from .optimize import greedy, plan


_LAWS = {
    **boundary_preservation.LAWS,
    **algebra_preservation.LAWS,
    "radial_projection": "Split the stacked affine rows by owner. Reverse mode sums live input cotangents "
                         "and splits parameter cotangents, leaving unused branches disconnected.",
    "contract_kernel": "The same axes, channel partition and named factors define the same contraction.",
    "so2_contraction": "Keep order zero unchanged. Each signed pair maps to (Ax - By, Bx + Ay).",
    "rotate_before_map": "An order-independent channel map commutes with rotation and order selection "
                         "within each degree. The scalar bias is confined to degree zero.",
    "map_before_inverse": "Lift and degree rescaling commute with the channel map at each degree.",
    "factor_contraction": "A bilinear contraction with one constant operand distributes over its segment sum.",
    "sparse_head_dot": "Gather query at receiver and key at sender. The head dot is symmetric.",
    "sparse_weighted_sum": "Gather sender values, scale each complete head and sum by receiver.",
    "gather_weighted_sum": "Multiply gathered values by scalar channels before reducing the same rows.",
    "factor_sum": "Move a factor outside the sum only when it is constant on every reduction segment.",
    "weighted_sum": "Distribute a receiver sum over independently weighted heads.",
    "irreps_weighted_sum": "Apply the same head weight to every component of each multiplicity.",
    "rotated_sum": "A scalar per head commutes with the inverse on coefficients before receiver reduction.",
    "rotate_before_weight": "Apply the inverse on coefficients and the gate on channels in either order.",
    "parallel_linear": "Stack the bound weight rows and biases, then split into the original output widths.",
    "project_before_gather": "A shared affine map, including its bias, commutes with row selection.",
    "gather_degree_rotate": "Gather the same endpoint columns, scale by degree, then apply the forward frame.",
    "zonal_inverse": "Only the order-zero columns of the inverse multiply nonzero coefficients.",
    "activation_head_score": "Apply the same activation and the same bound per-head score in sequence.",
    "species_projection": "Partition the first affine by input columns, look up endpoint terms and add bias once.",
    "concat_many": "Flatten the private concatenations without permuting or duplicating feature columns.",
    "neighbor_degree_sum": "Move a scalar presence mask to the gates and contract each complete degree.",
    "weighted_channels_sum": "Reduce each weighted irrep over the same receivers before concatenating.",
    "degree_modulate_sum": "Sum each sender channel times its radial gate and harmonic over the same receivers.",
    "exchange_cg": "For the same input twice, add the weighted transposed reverse bank to the forward bank.",
    "shared_cg": "Reuse an ordered outer product across output banks, preserving all path weights and slots.",
    "transport_sum": "Sum the directional and sender contributions with their respective scalar gates.",
    "scaled_transport_sum": "Move the common scalar factor across the receiver sum of the two transport terms.",
    "gather_concat_projection": "Split the affine map at the original column boundary, gather the same rows "
                                "and add the bias once.",
    "share_outer": "Use the same dyad for both contractions u^T A u and u^T B u.",
    "compact_cloud_pairs": "Removed pairs have zero envelope, zero attention mass and zero messages. "
                           "Restoring the previous memories preserves their value and derivative.",
}


class _Check:
    def __init__(self, source, target):
        self.source, self.target = source, target
        self.old = Dataflow(source.ops, source.returns)
        self.new = Dataflow(target.ops, target.returns)
        self.covered = set()
        self.handled = set()
        self.retyped = set()
        self.elided_power_mixes = set()
        self.steps = []

    def boundary(self):
        a, b = self.source, self.target
        for key in ("returns", "fixed_inputs", "cutoff", "sphere", "affine_paths"):
            _require(_same(getattr(a, key), getattr(b, key)), f"Changed block {key}.")
        for name, port in a.ports.items():
            if not _same(b.ports.get(name), port):
                self.retyped.add(name)
        # Optimizers retain ports of eliminated values. They must never turn
        # such a value back into an input merely by deleting its producer.
        available = a.ports.keys() - self.old.last.keys()
        for op in b.ops:
            _require(type(op.inputs) is tuple and type(op.outputs) is tuple and op.outputs,
                     "Expected named input and output tuples.")
            _require(all(k in available for k in op.inputs), f"Unbound or late input at {op.name}.")
            for key in op.outputs:
                _require(key not in available and key in b.ports, f"Invalid definition of {key}.")
                available.add(key)
        _require(available.issuperset(b.returns), "Unbound block return.")

    def original(self, name, *kinds, private=False):
        op = self.old.producer(name, *kinds, private=private)
        _require(op is not None and op.outputs == (name,), f"Expected {'/'.join(kinds)} at {name}.")
        return op

    def consume(self, name, *kinds):
        op = self.original(name, *kinds, private=True)
        _require(name not in self.new.last, f"Absorbed {name} still has a definition.")
        self.covered.add(name)
        return op

    def outputs(self, op, law, **facts):
        self.steps.append(dict(law=law, outputs=list(op.outputs), inputs=list(op.inputs), **facts))
        self.covered.update(op.outputs)
        self.handled.update(op.outputs)

    def parallel(self, op):
        paths = self.source.affine_paths or {}
        _require(len(op.inputs) == 1 and len(op.outputs) > 1 and type(op.literal) is tuple
                 and len(op.literal) == len(op.outputs), "Invalid parallel projection arity.")
        widths = []
        for key, path in zip(op.outputs, op.literal):
            src = self.original(key, "linear", "linear_no_bias", "bond_projection",
                                "attention_projection", "message_projection")
            _require(src.inputs == op.inputs and paths.get(key) == (src.kind, path),
                     f"Projection input or parameter owner differs at {key}.")
            inp, out = (self.source.ports[n] for n in (op.inputs[0], key))
            _require(inp.irrep == out.irrep == "0e" and inp.domain == out.domain
                     and inp.coefficients is out.coefficients is None, "Expected flat scalar projection.")
            widths.append(out.width)
        self.outputs(op, op.kind, paths=list(op.literal), widths=widths)

    def reduction(self, op):
        if op.kind == "irreps_weighted_sum" and op.literal is not None:
            from .irreps import active_terms

            producer = self.original(op.inputs[1], "irreps_linear_rs", "irreps_fc_rs", "irreps_fc")
            mask = active_terms(producer, self.source.ports)
            _require(_same(mask, op.literal) and any(mask) and not all(mask), "Unproved zero terms.")
            plain = replace(op, literal=None)
            if not _same(self.old.producer(op.name), plain):
                self.reduction(plain)
            self.outputs(op, "prune_irreps_sum", mask=list(mask))
            return
        root = self.original(op.name, "sum_receiver", "index_add_receiver")
        _require(len(root.inputs) == 1, "A reduction with an initial value cannot discard it.")
        mode = "index_add_receiver" if op.literal == "index_add_receiver" else "sum_receiver"
        _require(mode == root.kind and (op.literal is None or
                 (op.kind == "rotated_sum" and op.literal == mode == "index_add_receiver")),
                 "Different reduction or an unverified term mask.")
        value = root.inputs[0]
        facts = dict(reduction=mode)
        if op.kind == "rotated_sum":
            if self.old.producer(value, "rotate_inv"):
                inv = self.consume(value, "rotate_inv")
                pair = self.consume(inv.inputs[0], "head_mul")
                expected = pair.inputs
            else:
                product = self.consume(value, "mul")
                gate, world = product.inputs
                _require(self.source.ports[gate].width in (1, self.source.ports[world].width),
                         "Cannot broadcast an inverse into more channels.")
                if self.old.producer(world, "so3_linear"):
                    # A second rewrite can consume the inverse itself.
                    layer = self.consume(world, "so3_linear")
                    moved = self.inverse_projection(layer)
                    expected = (gate, moved.name)
                    self.outputs(moved, "map_before_inverse", owner=world, frame=asdict(self.source.sphere))
                else:
                    inv = self.consume(world, "rotate_inv")
                    expected = (gate, inv.inputs[0])
            facts.update(frame=asdict(self.source.sphere))
        elif op.kind == "weighted_sum" and self.old.producer(value, "rotate_inv"):
            inv = self.original(value, "rotate_inv", private=True)
            pair = self.consume(inv.inputs[0], "head_mul")
            expected = (pair.inputs[0], value)
            _require(_same(self.new.producer(value), replace(inv, inputs=pair.inputs[1:])),
                     "The unweighted inverse lost its local value.")
            self.handled.add(value)
            self.covered.add(value)
            facts.update(frame=asdict(self.source.sphere))
        else:
            kind = "irreps_head_mul" if op.kind == "irreps_weighted_sum" else "head_mul"
            if kind == "head_mul" and self.old.producer(value, "contract"):
                # Reconstruct only this missing link. Other contractions
                # need not have been specialized in the greedy order.
                source = self.consume(value, "contract")
                pair = from_op(source, self.source).specialize(source)
                _require(pair is not None and pair.kind == kind, "Expected a head-wise product.")
                self.contraction(pair)
            else:
                pair = self.consume(value, kind)
            expected = pair.inputs
            if op.kind == "sparse_weighted_sum":
                gather = self.consume(pair.inputs[1], "sender")
                expected = (pair.inputs[0], gather.inputs[0])
                facts.update(endpoint="sender")
        _require(op.inputs == expected, "The head weights or values differ.")
        facts.update(heads=self.source.ports[expected[0]].width)
        law = "rotate_before_weight" if "frame" in facts and op.kind == "weighted_sum" else op.kind
        self.outputs(op, law, **facts)

    def columns(self, name):
        if self.old.producer(name, "concat") and name not in self.new.last:
            left, right = self.consume(name, "concat").inputs
            return self.columns(left) + self.columns(right)
        return [name]

    def species(self, op):
        root = self.original(op.name, "linear", "linear_no_bias", "radial_mlp")
        parts = self.columns(root.inputs[0])
        _require(parts.count("rbf") == 1 and op.inputs[0] == "rbf" and sorted(parts) == sorted(op.inputs),
                 "The projection column sources differ.")
        endpoints, elements = [], 0
        for key in op.inputs[1:]:
            src = self.original(key, "species", private=True)
            target = self.new.producer(key)
            _require(target == replace(src, kind="species_table") and _same(src.literal, target.literal),
                     f"Changed species table {key}.")
            self.handled.add(key)
            self.covered.add(key)
            endpoints.append(src.literal["endpoint"])
            elements += src.literal["elements"]
        options = dict(kind=root.kind, endpoints=endpoints, elements=elements,
                       order=[op.inputs.index(name) for name in parts])
        if root.kind == "radial_mlp":
            _require(root.literal.keys() <= {"widths", "output_gain"}, "Unverified radial activation.")
            options.update(root.literal)
        else:
            options["widths"] = [self.source.ports[root.name].width]
            if isinstance(root.literal, dict):
                options["linear"] = root.literal
        _require(_same(options, op.literal), "Projection order, endpoint or affine options differ.")
        self.outputs(op, op.kind, columns=parts)

    def gated(self, op):
        root = self.original(op.name, *REDUCTIONS)
        _require(len(root.inputs) == 1, "Cannot drop reduction operands.")
        product = self.consume(root.inputs[0], "mul")
        weight, value = op.inputs
        _require(weight in product.inputs and self.source.ports[weight].irrep == "0e",
                 "Missing scalar channel weights.")
        row = product.inputs[1 - product.inputs.index(weight)]
        gather = self.consume(row, "sender", "receiver", "incoming", "outgoing")
        _require(gather.inputs == (value,) and self.source.ports[weight].width in (1, self.source.ports[value].width)
                 and _same(op.literal, dict(gather=gather.kind, reduce=root.kind)), "Incorrect row map or gate width.")
        _require((op.kind == "factor_sum") == (REDUCTIONS[root.kind] == gather.kind),
                 "Only a constant segment factor can move outside the sum.")
        self.outputs(op, op.kind, endpoint=gather.kind, reduction=root.kind)

    def transport(self, op):
        if op.kind == "addcmul_transport_sum":
            plain = replace(op, kind="transport_sum")
            _require(len(op.inputs) == 3 and op.literal is None, "Unexpected fused transport options.")
            if not _same(plain, self.old.producer(op.name)):
                self.transport(plain)
            self.outputs(op, op.kind, axis="direction")
            return
        root = self.original(op.name, "sum_receiver")
        value = root.inputs[0]
        if op.kind == "scaled_transport_sum":
            scale = self.consume(value, "scale")
            _require(len(op.inputs) == 4 and type(scale.literal) in (int, float)
                     and _same(scale.literal, op.literal), "Different transport scale or missing explicit axis.")
            value = scale.inputs[0]
        else:
            _require(op.literal is None, "Unexpected transport options.")
        pair = self.consume(value, "add")
        terms = [self.consume(k, "mul").inputs for k in pair.inputs]
        vector, inject, carry, *extra = op.inputs
        axis = extra[0] if extra else "direction"
        _require(len(extra) <= 1 and (inject, axis) in terms,
                 "The injection gate or transport axis differs.")
        terms.remove((inject, axis))
        gate, src = terms[0]
        gather = self.consume(src, "sender")
        ports = self.source.ports
        _require(gate == carry and gather.inputs == (vector,) and ports[axis].width == 1
                 and ports[axis].domain == "edge" and ports[vector].domain == "node"
                 and ports[axis].irrep == ports[vector].irrep
                 and (ports[axis].irrep == "1o" or ports[axis].irrep.startswith("polynomial:"))
                 and ports[inject].irrep == ports[carry].irrep == "0e"
                 and ports[inject].width == ports[carry].width == ports[vector].width,
                 "Transport needs the original sender and matching gates.")
        self.outputs(op, op.kind, axis=axis, endpoint="sender", reduction="sum_receiver", scale=op.literal)

    def gather_projection(self, op):
        root = self.original(op.name, "linear", "linear_no_bias")
        cat = self.consume(root.inputs[0], "concat")
        ports = self.source.ports
        domain = ports[root.name].domain
        _require(domain in ("edge", "slot") and len(cat.inputs) == 2, "Expected two edge or slot columns.")
        sources, gathers, widths = [], [], []
        graph = ()
        for key in cat.inputs:
            col = ports[key]
            _require(col.domain == domain and col.irrep == "0e" and col.coefficients is None,
                     "Only flat scalar columns may be split.")
            widths.append(col.width)
            read = self.old.producer(key, "sender", "receiver", "slot_gather")
            if read is None:
                sources.append(key)
                gathers.append(None)
                continue
            value = read.inputs[0]
            _require(ports[value] == replace(col, domain="node"), "Expected a node gather with unchanged columns.")
            if read.kind == "slot_gather":
                _require(domain == "slot" and len(read.inputs) == 2 and (not graph or graph == read.inputs[1:]),
                         "Slot gathers require one common graph.")
                graph = read.inputs[1:]
            else:
                _require(domain == "edge" and len(read.inputs) == 1, "Expected a single endpoint gather.")
            # A shared gather can remain live. Its target definition is
            # checked separately even when this use has been absorbed.
            self.covered.add(key)
            sources.append(value)
            gathers.append(read.kind)
        options = dict(gathers=gathers, bias=root.kind == "linear", linear=root.literal)
        _require(any(gathers) and op.inputs == (*sources, *graph) and _same(op.literal, options),
                 "Changed projection, bias, endpoint, graph or column order.")
        self.outputs(op, op.kind, owner=root.name, widths=widths, gathers=gathers, bias=options["bias"])

    def cloud(self, op):
        src = self.old.producer(op.name)
        if op.kind == "gaussian_overlap":
            _require(src.literal is None and op == replace(src, literal={"shared_outer": True})
                     and _same(op.literal, {"shared_outer": True}), "Different Gaussian operands.")
            self.outputs(op, "share_outer", vector=op.inputs[3])
            return
        # Propagate what happens on a removed row. Only masked numerators
        # may enter a normalizer, and only zero messages may reach a sum.
        _require(src.kind == "cloud_pairs" and src.literal is True
                 and op == replace(src, kind="compact_cloud_pairs") and op.literal is True,
                 "Compaction needs the checked dropout-free cloud pair definition.")
        graph, scalar, vector, _, squared, *_ = src.outputs
        zero, unchanged = set(), {}
        for row in self.source.ops:
            kind, ins = row.kind, row.inputs
            if kind == "cloud_radial":
                _require(ins == (squared,), "The envelope must use the original squared distance.")
                zero.add(row.outputs[1])
            elif kind == "anchor_attention":
                _require(ins[0] == graph and ins[3] in zero, "Unmasked attention mass.")
                zero.add(row.outputs[0])
            elif kind == "cloud_filters":
                _require(ins[0] in zero, "Unmasked cloud filters.")
                zero.update(row.outputs)
            elif kind == "cloud_sum":
                _require(ins[0] == graph and zero.issuperset(ins[1:4]), "Unmasked cloud reduction.")
            elif kind == "scalar_memory":
                _require(ins[2] == scalar and ins[4] in zero, "Unmasked scalar memory update.")
                unchanged[row.outputs[0]] = src.inputs[3]
            elif kind == "vector_memory":
                _require(ins[0] == vector and ins[2] in zero, "Unmasked vector memory update.")
                unchanged[row.outputs[0]] = src.inputs[4]
            elif kind == "restore_edges":
                _require(ins[0] == graph and tuple(unchanged[k] for k in ins[3:]) == ins[1:3],
                         "The restored memories differ on removed rows.")
            elif any(self.source.ports[k].domain == "cloud_pair" for k in ins):
                _require(kind in ("gaussian_overlap", "cloud_moments", "gaussian_shells", "cloud_features",
                                  "bond_projection", "attention_projection", "message_projection"),
                         f"Unverified pair consumer {kind}.")
        _require(all(self.source.ports[k].domain != "cloud_pair" for k in self.source.returns),
                 "A compacted pair cannot escape its block.")
        self.outputs(op, op.kind, cutoff=self.source.cutoff, zero=sorted(zero), restored=unchanged)

    def contraction(self, op):
        src = self.original(op.name, "contract")
        product, kernel = from_op(src, self.source), from_op(op, self.target)
        if op.kind in ("head_dot", "component_head_dot"):
            _require(type(op.literal) is int and (op.kind == "head_dot") == (product.equation == "hd,hd->h"),
                     "Different spatial axes for a head dot.")
        else:
            _require(op.literal is None, "Unexpected product options.")
        _require(kernel is not None and product.result == kernel.result and product.heads == kernel.heads
                 and product.output == kernel.output
                 and sorted(zip(src.inputs, product.terms)) == sorted(zip(op.inputs, kernel.terms)),
                 "Different factors, axes or channel partition.")
        self.outputs(op, "contract_kernel", equation=product.equation, kernel=op.kind, heads=product.heads)

    def factor(self, op):
        root = self.original(op.name, *REDUCTIONS)
        _require(len(root.inputs) == 1, "Cannot factor an initial value.")
        pair = self.consume(root.inputs[0], "contract", "mul", "dot", "head_mul", "head_dot",
                            "component_head_dot", "cartesian_contract")
        product = from_op(pair, self.source)
        pos = op.literal["position"]
        _require(product is not None and len(pair.inputs) == 2 and type(pos) is int and pos in (0, 1),
                 "Expected a bilinear operation and a constant operand.")
        read = self.consume(pair.inputs[pos], REDUCTIONS[root.kind])
        _require(op.inputs == (*read.inputs, pair.inputs[1 - pos]) and
                 _same(op.literal, dict(reduce=root.kind, position=pos, **product.literal())),
                 "Different segment, operands or contraction indices.")
        self.outputs(op, "factor_contraction", equation=product.equation, constant=pos, reduction=root.kind)

    def local_port(self, name, layout, width):
        expected = replace(layout, width=width)
        producer = self.new.private(name)
        _require(_same(self.target.ports[name], expected) and producer is not None and producer.outputs == (name,),
                 f"Local temporary {name} must be private and retain the frame layout.")
        self.retyped.discard(name)
        self.covered.add(name)
        self.handled.add(name)
        return producer

    def gather_rotation(self, op, key):
        gate = self.consume(key, "degree_gate")
        x, radial = gate.inputs
        cols = self.consume(x, "concat").inputs if self.old.producer(x, "concat") else (x,)
        reads = [self.consume(k, "receiver", "sender") for k in cols]
        _require(all(g.inputs + (radial,) == op.inputs for g in reads)
                 and _same(op.literal, dict(gate=gate.name, endpoints=[g.kind for g in reads])),
                 "Different degree weights or endpoint order.")
        self.outputs(op, op.kind, frame=asdict(self.source.sphere), endpoints=op.literal["endpoints"])

    def rotate_map(self, op):
        frame = self.original(op.name, "rotate")
        key, = frame.inputs
        # A series of degree maps can move through the same rotation. The
        # original private names now hold intermediate *local* values.
        current = op
        owners = []
        while current.kind in ("local_degree_gate", "local_so3_linear"):
            layer = self.original(key, "degree_gate", "so3_linear", private=True)
            options = dict(name=key)
            if layer.kind == "so3_linear":
                options.update(layer.literal if isinstance(layer.literal, dict) else dict(width=layer.literal))
            _require(current.kind == "local_" + layer.kind and current.inputs == (key, *layer.inputs[1:])
                     and _same(current.literal, options), "Different local map, weights or parameter owner.")
            owners.append(key)
            source = layer.inputs[0]
            current = self.local_port(key, self.source.ports[op.name], self.source.ports[source].width)
            key = source
        if current.kind == "gather_degree_rotate" and frame.literal is None:
            self.gather_rotation(current, key)
        else:
            _require(current.kind == "rotate" and current.inputs == (key,)
                     and _same(current.literal, frame.literal), "Different frame input.")
        self.outputs(op, "rotate_before_map", owners=owners[::-1], frame=asdict(self.source.sphere))

    def inverse_projection(self, layer):
        key, = layer.inputs
        frame = self.original(key, "rotate_inv", private=True)
        moved = self.local_port(key, self.source.ports[frame.inputs[0]], self.source.ports[layer.name].width)
        options = layer.literal if isinstance(layer.literal, dict) else dict(width=layer.literal)
        _require(frame.literal is None
                 and moved.kind == "local_so3_linear" and moved.inputs == frame.inputs
                 and _same(moved.literal, dict(name=layer.name, **options)), "Different inverse or channel map.")
        return moved

    def lift_sum(self, op):
        root = self.original(op.name, "sum_receiver")
        _require(len(root.inputs) == 1 and root.literal is None, "Changed receiver reduction.")
        lift = self.consume(root.inputs[0], op.kind.removesuffix("_sum"))
        options = (dict(name=lift.name, width=lift.literal) if op.kind == "weighted_channels_sum"
                   else lift.literal)
        _require(op.inputs == lift.inputs and _same(op.literal, options),
                 "Different lift inputs, owner or degree layout.")
        self.outputs(op, op.kind, lift=lift.name, reduction=root.kind)

    def sparse_product(self, op):
        from .products import coupling, exchange, shared_pairs

        src = self.original(op.name, "sparse_cg", "exchange_cg")
        _require(op.inputs == src.inputs, "Changed ordered product inputs.")
        product = coupling(src, self.source.ports)
        if op.kind == "shared_cg":
            folded = op.literal["exchange"]
            _require(type(folded) is bool and _same(op.literal, dict(lmax=src.literal, exchange=folded))
                     and (folded or src.kind == "sparse_cg"), "Changed shared product options.")
        else:
            _require(src.kind == "sparse_cg" and _same(op.literal, src.literal), "Changed exchange layout.")
            folded = True
        # Search may apply both transformations to one instruction. Validate
        # the alias requirement even when the intermediate op has disappeared.
        pairs = exchange(src, product) if folded else ()
        _require(not folded or pairs, "Exchange requires a repeated input and reversed paths.")
        groups = shared_pairs(product, folded=folded) if op.kind == "shared_cg" else ()
        _require(op.kind != "shared_cg" or groups, "No common ordered pair to share.")
        self.outputs(op, op.kind, exchanged=len(pairs), shared=len(groups))

    def local(self, op):
        if op.kind == "so2_linear":
            src = self.old.producer(op.name, "so2_linear")
            method = op.literal.get("contraction")
            _require(src is not None and self.source.sphere.mmax > 0
                     and method in ("separate", "packed", "gauss") and "contraction" not in src.literal
                     and _same(op, replace(src, literal={**src.literal, "contraction": method})),
                     "Different order layout, extra scalar outputs or unverified SO(2) contraction.")
            self.outputs(op, "so2_contraction", method=method, frame=asdict(self.source.sphere))
            return
        if op.kind == "parallel_linear":
            return self.parallel(op)
        if op.kind in ("compact_cloud_pairs", "gaussian_overlap"):
            return self.cloud(op)
        if algebra_preservation.validate(self, op):
            return
        if op.kind in ("exchange_cg", "shared_cg"):
            return self.sparse_product(op)
        if op.kind in ("weighted_channels_sum", "degree_modulate_sum"):
            return self.lift_sum(op)
        if op.kind in ("head_dot", "component_head_dot", "head_mul", "mul"):
            return self.contraction(op)
        if op.kind == "factored_contraction":
            return self.factor(op)
        if op.kind in ("local_so3_linear", "local_degree_gate"):
            return self.rotate_map(op)
        if op.kind == "rotate_inv":
            moved = self.inverse_projection(self.original(op.name, "so3_linear"))
            _require(op.inputs == (moved.name,) and op.literal is None, "Different inverse input.")
            self.outputs(op, "map_before_inverse", owner=op.name, frame=asdict(self.source.sphere))
            return
        if op.kind in ("rotated_sum", "weighted_sum", "sparse_weighted_sum", "irreps_weighted_sum"):
            return self.reduction(op)
        if op.kind == "species_projection":
            return self.species(op)
        if op.kind in ("factor_sum", "gather_weighted_sum"):
            return self.gated(op)
        if op.kind in ("transport_sum", "scaled_transport_sum", "addcmul_transport_sum"):
            return self.transport(op)
        if op.kind == "gather_concat_projection":
            return self.gather_projection(op)
        if op.kind == "concat_many":
            src = self.original(op.name, "concat")
            cols = self.columns(src.inputs[0]) + self.columns(src.inputs[1])
            _require(op.inputs == tuple(cols) and op.literal is None, "Different concatenation order.")
            self.outputs(op, op.kind, widths=[self.source.ports[k].width for k in cols])
        elif op.kind == "neighbor_degree_sum":
            src = self.original(op.name, "sum_neighbors")
            gate = self.consume(src.inputs[0], "degree_gate")
            _require(op.inputs == (*gate.inputs, src.inputs[1]) and self.source.ports[gate.inputs[0]].width == 1
                     and _same(op.literal, self.source.sphere.lmax), "Different order, gate or neighbor mask.")
            self.outputs(op, op.kind, lmax=op.literal, mask=src.inputs[1])
        elif op.kind == "sparse_head_dot":
            root = self.original(op.name, "head_dot")
            reads = [self.consume(k, "receiver", "sender") for k in root.inputs]
            endpoints = {g.kind: g.inputs[0] for g in reads}
            _require(set(endpoints) == {"receiver", "sender"}
                     and op.inputs == (endpoints["receiver"], endpoints["sender"])
                     and _same(root.literal, op.literal), "Different query, key, head count or endpoint.")
            self.outputs(op, op.kind, heads=op.literal)
        elif op.kind == "gather_degree_rotate":
            root = self.original(op.name, "rotate")
            _require(root.literal is None, "Different frame options.")
            self.gather_rotation(op, root.inputs[0])
        elif op.kind == "activation_head_score":
            root = self.original(op.name, "head_score")
            act = self.consume(root.inputs[0], "smooth_leaky_relu", "silu")
            _require(op.inputs == act.inputs and _same(op.literal, dict(
                activation=act.kind, heads=root.literal, name=act.name)), "Different activation or score.")
            self.outputs(op, op.kind)
        elif op.kind == "zonal_inverse":
            root = self.original(op.name, "rotate_inv")
            seed = self.consume(root.inputs[0], "zonal_seed")
            _require(op.inputs == seed.inputs and _same(op.literal, seed.literal), "Different zonal seed.")
            self.outputs(op, op.kind, frame=asdict(self.source.sphere))
        elif op.kind in ("receiver", "sender", "incoming", "outgoing"):
            src = self.original(op.name, "linear", "linear_no_bias", "so3_linear", "irreps_affine")
            read = self.original(src.inputs[0], op.kind)
            temp = "_" + op.name
            moved = self.new.producer(temp)
            _require(op.inputs == (temp,) and op.literal is None
                     and moved == replace(src, outputs=(temp,), inputs=read.inputs)
                     and _same(moved.literal, src.literal), "Different gather or affine owner.")
            port = replace(self.source.ports[src.name], domain=self.source.ports[read.inputs[0]].domain)
            _require(_same(self.target.ports[temp], port), "Changed hoisted projection layout.")
            self.handled.add(temp)
            self.covered.add(read.name)
            self.outputs(op, "project_before_gather", endpoint=read.kind, owner=src.name)
        else:
            raise ValueError(f"No identity for {op.kind} at {op.name}.")

    def run(self):
        self.boundary()
        # A joint instruction may account for an earlier producer. Discharge
        # its obligation before visiting that producer in reverse order.
        unchanged = []
        for op in reversed(self.target.ops):
            if op.name in self.handled:
                continue
            old = self.old.producer(op.name)
            if op == old and _same(op.literal, old.literal):
                unchanged.append(op.name)
                self.covered.update(op.outputs)
                continue
            self.local(op)
        kept = set(unchanged)
        _require(unchanged[::-1] == [op.name for op in self.source.ops if op.name in kept],
                 "Changed execution order of unverified operations.")
        missing = self.old.last.keys() - self.covered
        _require(not missing, f"Unaccounted source values {sorted(missing)}.")
        _require(not self.retyped, f"Changed ports {sorted(self.retyped)}.")
        return self.steps[::-1]


def _prove(source, target):
    try:
        return _Check(source, target).run()
    except ValueError:
        # Some intermediate values disappear, e.g. contract -> head_mul
        # -> sparse_weighted_sum. A planner can propose intermediate graphs,
        # but each link and the final endpoint need independent checks.
        if not (any(op.kind == "contract" for op in source.ops)
                or any(op.kind == "gather_degree_rotate" for op in target.ops)):
            raise
        for fuse in (True, False):
            _, chain = greedy(source, fuse)
            _Check(source, target).boundary()
            steps, before = [], source
            for _, edit in chain:
                after = edit.apply(before)
                try:
                    steps.extend(_Check(before, after).run())
                except ValueError:
                    break
                before = after
                # Search can diverge from the default after any prefix.
                # Always compare the residual with the actual target.
                try:
                    return steps + _Check(before, target).run()
                except ValueError:
                    continue
        raise


def _reverse_sites(program):
    """Expose nonstandard pullbacks as independent, fixed inputs. A primal
    identity may be differentiated only with the same stop sites on both sides.
    """
    sites = []
    for op in program.ops:
        if op.kind in ("spin_convolution", "spin_fft"):
            # Both schedules consume precisely the supplied interpolation.
            kind = "detached_interpolation"
        elif op.kind in ("softmax_receiver", "attention", "graph_softmax"):
            options = op.literal or {}
            if options.get("normalization") == "dpa4":
                kind = "source_scale"
            elif options.get("normalization") == "softplus" or not options.get(
                    "detach_max", op.kind != "softmax_receiver"):
                continue
            else:
                kind = "detached_max"
        else:
            continue
        sites.append((kind, op.outputs, op.inputs, op.literal))
    return sites


def _proved(source, target, steps):
    frozen = _reverse_sites(source)
    _require(_same(frozen, _reverse_sites(target)), "Different frozen operands or stop-gradient sites.")
    return dict(status="certified", steps=steps,
                reverse=dict(scope="fixed_branch", frozen=[dict(kind=k, outputs=list(y), inputs=list(x))
                                                           for k, y, x, _ in frozen]))


def verify_rewrite(source, target):
    """Validate a candidate against a trusted, type-checked source block."""
    try:
        return _proved(source, target, _prove(source, target))
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        return dict(status="unknown", reason=str(exc))


def _report(blocks):
    used = {s["law"] for b in blocks.values() for s in b.get("steps", ())}
    ok = bool(blocks) and all(b["status"] == "certified" for b in blocks.values())
    return dict(status="certified" if ok else "unknown", blocks=blocks,
                laws={k: v for k, v in _LAWS.items() if k in used})


def verify_alternatives(reference, candidates, *, core=None, layers=None):
    """Share one live cache check across candidates from a single search."""
    groups, reason = None, "Projection grouping requires a live Core and its layer plan."
    if core is not None and layers is not None and any(c.grouped for c in candidates):
        try:
            groups = lowering_preservation.projection_groups(core, reference, layers, analyze_rewrites(core))
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
            reason = str(error)
    for candidate in candidates:
        if reference.grouped or list(candidate.blocks) != list(reference.blocks):
            yield dict(status="unknown", reason="Different block order or grouped reference.")
        elif candidate.grouped and not groups:
            yield dict(status="unknown", reason=reason)
        else:
            report = _report({k: verify_rewrite(src, candidate.blocks[k]) for k, src in reference.blocks.items()})
            if candidate.grouped:
                report["projection_groups"] = groups
                report["laws"]["radial_projection"] = _LAWS["radial_projection"]
                if candidate.reciprocal:
                    report["laws"]["reciprocal_projection"] = (
                        "A bijection of reverse edges with identical finite rows permits one affine "
                        "evaluation per pair. Expand before every consumer and retain each original "
                        "directed input for the full affine pullback."
                    )
            yield report


def verify_alternative(reference, candidate, *, core=None, layers=None):
    """Compare the actual search graphs, independent of the proposed edit labels."""
    return next(verify_alternatives(reference, [candidate], core=core, layers=layers))


def analyze_rewrites(core, *, layers=None):
    """Check the static program and optionally the proposed LayerPlan."""
    result = dict(scope="recipe_ir", status="unknown", assumptions=[
        "Real arithmetic on defined inputs and differentiable points. The same graph and module owners "
        "are used in both programs. Execution kernels and floating-point error require separate checks.",
    ])
    spec, saved = getattr(core, "recipe_spec", None), getattr(core, "recipe_plan", None)
    try:
        if not spec or not saved:
            if hasattr(core, "block_recipe") and hasattr(core, "_preset_source"):
                result["scope"] = "bound_recipe_ir"
                result["assumptions"].append(
                    "Compare each registered region after native port extraction and adapter specialization. "
                    "Check registered interfaces and replay the FX emitter. Trust adapter extraction, "
                    "native callers and fallbacks, the emitter's primitive semantics and the FX runtime."
                )
                result.update(_bound_blocks(core))
            elif spec is None and saved is None and layers is not None and hasattr(core, "_preset_source"):
                from ...preset_source import checked_source

                _, backend, _ = checked_source(core)
                _require(backend == "native", "Expected an unchanged native Core.")
                result.update(scope="native_layers", status="certified", blocks={})
                result["assumptions"].append(
                    "Only the layer operations are compared. The unchanged native Core remains a source assumption."
                )
            else:
                return dict(result, reason="Expected a built recipe with source and static block IR.")
        else:
            result.update(_static_blocks(core, spec, saved))
        if layers is not None and result["status"] == "certified":
            from .layer_preservation import validate

            result["layer_transfers"] = validate(core, layers, result)
        return result
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, RuntimeError) as exc:
        return dict(result, status="unknown", reason=f"Invalid source or static plan: {exc}")


def _regions(binding):
    """Use the same typed cuts as the adapters, before static optimization."""
    from .bind import embedding_paths, interactions, stage_programs

    if "stages" in binding:
        for key, source in stage_programs(binding).items():
            stage = binding["stages"][key]
            yield key, source, stage["owner"], stage["attr"], stage["paths"]
        return
    if "irreps_ports" in binding:
        from .bind_irreps import _extract
        from .optimize import subprogram

        _, programs = check_recipe(binding["template"])
        if "embedding_bindings" in binding:
            seed = subprogram(programs["layer0"], ("species",))
            yield "embedding", seed, "embed", "fn", binding["embedding_bindings"]
        programs = {name: _extract(programs[name], *ports) for name, ports in binding["irreps_ports"].items()}
    else:
        programs = interactions(binding, include_embedding=True)
        if "embedding_program" in binding:
            name = binding["embedding_program"]
            seed = programs.pop(name)
            yield name, seed, "embed", "fn", embedding_paths(binding, seed)
    for i, (name, source) in zip(binding["bound_blocks"], programs.items(), strict=True):
        yield name, source, f"blocks.{i}", "fn", binding["bindings"][name]


def _bound_proof(source, target, core, owner, name, paths, fn):
    # subprogram retains the parent symbol table. Two identical regions
    # can come from different parent blocks. Preserve every port used on
    # either side, including eliminated intermediates.
    used = set()
    for program in (source, target):
        used.update(program.returns)
        used.update(program.fixed_inputs)
        for op in program.ops:
            used.update(op.inputs)
            used.update(op.outputs)

    def region(program):
        return replace(program, ports={k: v for k, v in program.ports.items() if k in used})

    if "boundary" not in core.block_recipe:
        return verify_rewrite(region(source), region(target))
    try:
        # The planner proposes an intermediate, never a certificate. Verify
        # its input, the native substitutions, and the saved endpoint in turn.
        middle, _ = plan(source, True)
        steps = _prove(source, middle)
        supplied, facts = boundary_preservation.specialize(middle, core, owner, name, paths, fn)
        steps.extend(facts)
        steps.extend(_prove(region(supplied), region(target)))
        return _proved(supplied, target, steps)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        return dict(status="unknown", reason=str(exc))


def _bound_paths(source, target, paths, actual):
    if paths == actual:
        return True
    # Only a concat of two projections onto the same native grid may
    # discharge a binding by keeping its sibling's projector.
    expected = paths.copy()
    for op in target.ops:
        if op.kind != "s2_grid" or "projector" not in op.literal:
            continue
        concat = next((s for s in source.ops if s.outputs == op.outputs and s.kind == "concat"), None)
        if concat is None or len(concat.inputs) != 2:
            continue
        left, right = concat.inputs
        if (left == op.literal["projector"] and left in actual and paths.get(right) == actual[left]
                and sum(s.kind == "s2_grid" and s.name in (left, right) for s in source.ops) == 2):
            expected.pop(right, None)
    return expected == actual


def _bound_blocks(core):
    from ...preset_source import checked_source, matches_settings

    preset, backend, _ = checked_source(core, check_settings=False)
    binding = core.block_recipe
    _require(backend == "recipe" and binding["preset"] == preset and _same(core.schedule, binding["schedule"]),
             "Preset, backend or schedule differs from the binding.")
    # Preserve the local failure site when the checked region can
    # identify a changed provider or activation more precisely.
    result = _check_regions(core)
    if result["status"] == "certified":
        _require(matches_settings(core), "Named Core settings changed after construction.")
    return result


def _check_regions(core):
    from .bind import _check_paths

    binding = core.block_recipe
    blocks = {}
    for name, source, path, attr, paths in _regions(binding):
        owner = core.get_submodule(path)
        fn = getattr(owner, attr)
        _check_paths(owner, paths, name)
        target, actual, code = fn.meta["enerzyme_bound_ir"]
        valid = _bound_paths(source, target, paths, actual)
        if not valid or fn.code != code:
            proof = dict(status="unknown", reason="Different parameter paths or stale lowering metadata.")
        else:
            proof = _bound_proof(source, target, core, owner, name, paths, fn)
            if proof["status"] == "certified":
                proof["fx"] = lowering_preservation.bound(core, name, source, target, paths, fn)
        blocks[name] = dict(proof, owner=path, attribute=attr)
    return dict(_report(blocks), schedule=list(core.schedule))


def _static_blocks(core, spec, saved):
    from ...preset_source import matches_recipe

    state, programs = check_recipe(spec)
    names = list(programs)
    if "clouds" not in spec and core.requires.edge_convention != spec["edge_convention"]:
        return dict(status="unknown", reason="The endpoint convention differs from the source.")
    if (set(names) != saved["blocks"].keys() or len(names) != len(core.blocks)
            or not _same(core.schedule, saved["schedule"])
            or not _same([names.index(k) for k in spec["schedule"]], core.schedule)):
        return dict(status="unknown", reason="Different block schedule or module sharing.")
    if not matches_recipe(core):
        return dict(status="unknown", reason="Expected the original recipe module structure and settings.")
    blocks = {}
    for i, (name, src) in enumerate(programs.items()):
        target, _ = plan(src, saved["optimize"], fuse_edges=saved["fuse_edges"])
        entry = saved["blocks"][name]
        description = target.describe()
        if not _same(entry["index"], i) or not _same(description, entry["program"]):
            blocks[name] = dict(status="unknown", reason="Saved block or parameter owner differs from the plan.")
        else:
            blocks[name] = verify_rewrite(src, target)
            if blocks[name]["status"] == "certified":
                blocks[name]["fx"] = lowering_preservation.inline(core, spec, state, saved, name, target, i)
    return _report(blocks)


def require_rewrites(report):
    """Require all block identities, independently of source symmetry."""
    if report.get("status") != "certified":
        problem = next((f"{k}: {v['reason']}" for k, v in report.get("blocks", {}).items()
                        if v["status"] != "certified"), report.get("reason", "missing certificate"))
        raise ValueError(f"IR preservation unknown at {problem}")
