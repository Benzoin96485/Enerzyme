"""Lower a checked spherical program to value and coordinate-error transfers.

This pass consumes source operations before optimization. Each joint transfer has
a closed interior. A shared output must stay visible to the next transfer.
The optional Arb interpreter lives in enerzyme.certification.
"""

from collections import Counter
from dataclasses import dataclass
from math import isfinite

from ..dataflow import Dataflow, Op
from .ir import Port, _require, check_recipe
from .preservation import analyze_rewrites, require_rewrites


@dataclass(frozen=True)
class BoundStep:
    rule: str
    root: Op
    inputs: tuple[str, ...]
    operands: dict[str, Op]
    sources: tuple[str, ...]


@dataclass(frozen=True)
class BoundBlock:
    name: str
    ports: dict[str, Port]
    steps: tuple[BoundStep, ...]
    returns: tuple[str, ...]


@dataclass(frozen=True)
class RotationProgram:
    state: tuple[str, ...]
    blocks: tuple[BoundBlock, ...]
    schedule: tuple[int, ...]


class _Region:
    """Collect exact dependencies and check every internal result, including split siblings."""

    def __init__(self, flow, root):
        self.flow = flow
        self.root = root
        self.ops = {root.name: root}
        self.operands = {}

    def read(self, key, kind, role=None, *, external=False):
        op = self.flow.producer(key, kind)
        _require(op is not None, f"Expected {kind} at {key}.")
        if not external:
            self.ops[op.name] = op
        if role:
            self.operands[role] = op
        return op

    def finish(self, rule, inputs, *, recompute=()):
        # Every external value in a recognized subgraph must reach the
        # interpreter. A score may recompute part of a shared projection.
        ops = (*self.ops.values(), *recompute)
        produced = {k for op in ops for k in op.outputs}
        boundary = {k for op in ops for k in op.inputs} - produced
        _require(boundary == set(inputs), f"Incorrect inputs for {rule}: {sorted(boundary ^ set(inputs))}.")
        reads = Counter(k for op in self.ops.values() for k in op.inputs)
        for op in self.ops.values():
            if op is self.root:
                continue
            for key in op.outputs:
                _require(self.flow.uses[self.flow.last[key], key] == reads[key],
                         f"Intermediate {key} escapes {rule}.")
        return BoundStep(rule, self.root, inputs, self.operands, tuple(self.ops))


def _score(region):
    # Keep the other outputs of the order map in the program. The score
    # transfer recomputes only its own affine slice from the ungated input.
    score = region.root
    act = region.read(score.inputs[0], "smooth_leaky_relu", "activation")
    norm = region.read(act.inputs[0], "head_norm", "normalization")
    order = region.read(norm.inputs[0], "so2_linear", "projection", external=True)
    _require(norm.inputs[0] in order.outputs[1:] and type(score.literal) is int
             and norm.literal == score.literal, "Inconsistent projection or head partition.")
    modulation = region.flow.producer(order.inputs[0], "so2_modulate")
    if modulation:
        # The three zonal rows use different gates. The two signs of
        # each nonzero order share their gate and do not feed the score.
        region.operands["modulation"] = modulation
        return region.finish("normalized_scores", modulation.inputs, recompute=(order, modulation))
    rotate = region.read(order.inputs[0], "rotate", external=True)
    gate = region.read(rotate.inputs[0], "degree_gate", external=True)
    return region.finish("normalized_scores", gate.inputs, recompute=(order, rotate, gate))


def _receiver(region, inverse):
    weighted = region.read(inverse.inputs[0], "head_mul")
    if region.flow.producer(weighted.inputs[0], "softmax_receiver"):
        attn = region.read(weighted.inputs[0], "softmax_receiver", "attention")
        options = attn.literal or {}
        _require(len(attn.inputs) == 1 and set(options) == {"eps", "detach_max"}
                 and options["detach_max"] and 0 < options["eps"] < float("inf"),
                 "Expected receiver softmax with positive epsilon and detached maximum.")
    else:
        attn = region.read(weighted.inputs[0], "attention", "attention")
        options = attn.literal
        _require(len(attn.inputs) == 2 and options["normalization"] == "graph_softmax"
                 and set(options) <= {"normalization", "eps", "detach_max"} and options.get("detach_max", True)
                 and 0 < options.get("eps", 1e-16) < float("inf"),
                 "Expected windowed graph softmax with positive epsilon and detached maximum.")
    # A seeded index_add has a live node residual, outside the attention sum.
    return region.finish("graph_attention", (*attn.inputs, weighted.inputs[1], *region.root.inputs[1:]))


def _silu_grid(region):
    project = region.root
    act = region.read(project.inputs[0], "silu", "activation")
    grid = region.read(act.inputs[0], "s2_grid", "sample")
    _require(project.literal == grid.literal and "resolution" in grid.literal,
             "Expected a matching pair of equiangular spherical transforms.")
    return region.finish("s2_silu", grid.inputs)


def _grid(region, merge):
    """Move homogeneous channel maps through sampling, then bound the
    two branches with their actual output projection and a single bias.
    """
    project = region.read(merge.inputs[0], "s2_project", "project")
    compress = region.read(project.inputs[0], "linear_no_bias", "compress")
    product = region.read(compress.inputs[0], "mul")
    left = region.read(product.inputs[0], "mul")
    split = region.read(product.inputs[1], "split")
    _require(split.outputs == (left.inputs[1], product.inputs[1]) and split.literal is None,
             "Grid factors must use the two ordered halves of one expansion.")
    expand = region.read(split.inputs[0], "linear_no_bias", "expand")
    grid = region.read(expand.inputs[0], "s2_grid", "sample")
    _require(grid.literal.get("local") is False, "A world product requires an equiangular global grid.")
    up = region.read(grid.inputs[0], "so3_linear", "up")
    _require(len(up.inputs) == 1, "Tied projections need separate output bounds.")
    sigmoid = region.read(left.inputs[0], "sigmoid", "sigmoid")
    gate = region.read(sigmoid.inputs[0], "linear", "gate")
    scalar = region.read(gate.inputs[0], "degree", external=True)
    _require(scalar.literal == 0 and scalar.inputs == up.inputs, "Grid gate and expansion have different sources.")

    branch = region.read(merge.inputs[1], "sphere_seed")
    separate = region.read(branch.inputs[0], "mul")
    silu = region.read(separate.inputs[0], "silu", "silu")
    halves = region.read(separate.inputs[1], "split")
    _require(halves.outputs == (silu.inputs[0], separate.inputs[1]) and halves.literal is None,
             "Scalar product must use the ordered SiLU and value halves.")
    affine = region.read(halves.inputs[0], "linear", "scalar")
    _require(affine.inputs == gate.inputs, "Different scalar sources.")
    return region.finish("gated_grid", (*up.inputs, *gate.inputs))


_SIMPLE = frozenset("""
    linear linear_no_bias species concat radial_mlp sphere_seed zonal_seed mul add sub scale divide
    degree sender receiver sum_receiver sphere_norm degree_gate rotate rotate_inv so2_linear
    so3_linear s2_swiglu sigmoid silu so2_modulate replace_scalar
""".split())

_COORDINATE = frozenset("""
    linear linear_no_bias zero_linear concat mul add sub scale divide sender receiver sum_receiver
    head_linear head_dot head_mul sphc_gate sphc_invariants euclidean_attention split_widths silu sigmoid
""".split())


def _step(flow, op, ports, coordinates):
    region = _Region(flow, op)
    kind = op.kind
    if kind == "head_score":
        return _score(region)
    if kind == "s2_project":
        return _silu_grid(region)
    if kind in ("sum_receiver", "index_add_receiver"):
        inverse = flow.producer(op.inputs[0], "rotate_inv")
        if inverse and flow.producer(inverse.inputs[0], "head_mul"):
            return _receiver(region, region.read(inverse.name, "rotate_inv"))
    if kind == "so3_linear":
        _require(len(op.inputs) == 1, "Tied projections need separate output bounds.")
        merge = flow.producer(op.inputs[0], "add")
        if merge and flow.producer(merge.inputs[0], "s2_project"):
            return _grid(region, region.read(merge.name, "add"))
    _require(kind in (_COORDINATE if coordinates else _SIMPLE), f"No rotation bound for {kind}.")
    if kind in ("sphc_gate", "sphc_invariants"):
        _require(tuple(op.literal) == (1, 2, 3), "Unsupported spherical coordinate degrees.")
    if kind == "degree":
        _require(op.literal == 0, "Only a scalar degree can be extracted.")
    if kind in ("scale", "divide"):
        _require(type(op.literal) in (int, float) and isfinite(op.literal)
                 and (kind != "divide" or op.literal != 0), "Expected a finite constant scale.")
    if kind == "mul":
        _require(all(ports[k].irrep == "0e" for k in op.inputs), "Expected scalar channels.")
    if kind == "degree_gate":
        x, gate = (ports[k] for k in op.inputs)
        _require(x.domain == "edge" and gate.width == 3 * x.width, "Expected one gate per degree and edge channel.")
    if kind == "sphere_norm":
        _require(op.literal["norm_type"] in ("merge_layer_norm", "rms_norm_sh"),
                 "Unsupported spherical normalization.")
    if kind == "species":
        _require(op.literal["endpoint"] in ("sender", "receiver"), "Expected edge species.")
    return region.finish(kind, op.inputs)


def _block(name, program, coordinates):
    _require(program.cutoff is None and (not program.fixed_inputs or
             (coordinates and program.fixed_inputs == ("sh",))), f"Unsupported graph inputs in {name}.")
    flow = Dataflow(program.ops, program.returns)
    steps, covered = [], set()
    for op in reversed(program.ops):
        if op.name in covered:
            continue
        try:
            step = _step(flow, op, program.ports, coordinates)
            _require(covered.isdisjoint(step.sources), "Overlapping bound regions.")
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"Cannot bound {name}.{op.name} ({op.kind}): {exc}") from exc
        covered.update(step.sources)
        steps.append(step)
    return BoundBlock(name, program.ports, tuple(reversed(steps)), program.returns)


def compile_rotation_bounds(model):
    """Generate transfers for local frames or global spherical coordinates.

    Run again after editing the model. The target interpreter validates its
    own layer stack, parameter layouts and graph domain before execution.
    """
    spec = getattr(model, "recipe_spec", None)
    _require(spec is not None, "Expected an inline recipe.")
    # Masked rotations use a different chart. Report the unsupported
    # domain before a changed mask is caught by the general source guard.
    rotation = getattr(getattr(model, "embed", None), "rotation", None)
    _require(not getattr(rotation, "use_rotation_mask", False), "Expected an unmasked Wigner chart.")
    require_rewrites(analyze_rewrites(model))
    state, programs = check_recipe(spec)
    sphere = next(iter(programs.values())).sphere
    coordinates = "sphc" in spec
    if coordinates:
        _require(not sphere and tuple(state) == ("x", "chi") and state["chi"].irrep == "sphc"
                 and spec["sphc"] == dict(degrees=[1, 2, 3], edge_sign=-1, init="zeros"),
                 "Expected zero-initialized degree 1, 2, 3 spherical coordinates.")
    else:
        _require(sphere and sphere.lmax == sphere.mmax == 2 and spec.get("sphere_backend", "fused") == "fused"
                 and not model.recipe_plan["use_cartesian"], "Expected the full degree-two JD frame.")
        _require(tuple(state) == ("x", "s") and state["s"].irrep == "sphere", "Expected spherical state.")
    _require(state["x"].irrep == "0e" and spec.get("output_mode", "feature") == "feature"
             and spec.get("output_state", "x") == "x",
             "Expected scalar and spherical state with final scalar output.")
    blocks = tuple(_block(k, p, coordinates) for k, p in programs.items())
    for compiled, block in zip(blocks, model.blocks, strict=True):
        live = "window" in compiled.returns or any("window" in step.inputs for step in compiled.steps)
        _require(not live or (block.needs_window and block.window_input in (None, "edge_envelope_weight")
                 and (coordinates or spec.get("window_exponent") is not None)), "Missing internal radial window.")
    return RotationProgram(tuple(state), blocks, tuple(model.schedule))
