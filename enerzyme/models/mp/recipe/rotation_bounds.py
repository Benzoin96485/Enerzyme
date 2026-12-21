"""Lower a checked spherical program to value and coordinate-error transfers.

This pass consumes source operations before optimization. Each joint transfer has
a closed interior. A shared output must stay visible to the next transfer.
The optional Arb interpreter lives in scripts.rotation_orbit.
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

    def finish(self, rule, inputs):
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
    rotate = region.read(order.inputs[0], "rotate", external=True)
    gate = region.read(rotate.inputs[0], "degree_gate", external=True)
    return region.finish("normalized_scores", gate.inputs)


def _receiver(region, inverse):
    weighted = region.read(inverse.inputs[0], "head_mul")
    attn = region.read(weighted.inputs[0], "attention", "attention")
    options = attn.literal
    _require(len(attn.inputs) == 2 and options["normalization"] == "graph_softmax"
             and set(options) <= {"normalization", "eps", "detach_max"} and options.get("detach_max", True)
             and 0 < options.get("eps", 1e-16) < float("inf"),
             "Expected windowed graph softmax with positive epsilon and detached maximum.")
    return region.finish("graph_attention", (*attn.inputs, weighted.inputs[1]))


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
    so3_linear s2_swiglu sigmoid silu
""".split())


def _step(flow, op, ports):
    region = _Region(flow, op)
    kind = op.kind
    if kind == "head_score":
        return _score(region)
    if kind == "sum_receiver":
        inverse = flow.producer(op.inputs[0], "rotate_inv")
        if inverse and flow.producer(inverse.inputs[0], "head_mul"):
            return _receiver(region, region.read(inverse.name, "rotate_inv"))
    if kind == "so3_linear":
        _require(len(op.inputs) == 1, "Tied projections need separate output bounds.")
        merge = flow.producer(op.inputs[0], "add")
        if merge and flow.producer(merge.inputs[0], "s2_project"):
            return _grid(region, region.read(merge.name, "add"))
    _require(kind in _SIMPLE, f"No rotation bound for {kind}.")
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
        _require(op.literal["norm_type"] == "merge_layer_norm", "Unsupported spherical normalization.")
    if kind == "species":
        _require(op.literal["endpoint"] in ("sender", "receiver"), "Expected edge species.")
    return region.finish(kind, op.inputs)


def _block(name, program):
    _require(program.cutoff is None and not program.fixed_inputs, f"Unsupported graph inputs in {name}.")
    flow = Dataflow(program.ops, program.returns)
    steps, covered = [], set()
    for op in reversed(program.ops):
        if op.name in covered:
            continue
        try:
            step = _step(flow, op, program.ports)
            _require(covered.isdisjoint(step.sources), "Overlapping bound regions.")
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"Cannot bound {name}.{op.name} ({op.kind}): {exc}") from exc
        covered.update(step.sources)
        steps.append(step)
    return BoundBlock(name, program.ports, tuple(reversed(steps)), program.returns)


def compile_rotation_bounds(model):
    """Generate transfers for an inline recipe with a full degree-two frame.

    Run again after editing the model. The target interpreter validates its
    own layer stack, parameter layouts and graph domain before execution.
    """
    spec = getattr(model, "recipe_spec", None)
    _require(spec is not None, "Expected an inline recipe.")
    require_rewrites(analyze_rewrites(model))
    state, programs = check_recipe(spec)
    sphere = next(iter(programs.values())).sphere
    _require(sphere and sphere.lmax == sphere.mmax == 2 and spec.get("sphere_backend", "fused") == "fused"
             and not model.recipe_plan["use_cartesian"], "Expected the full degree-two JD frame.")
    _require(tuple(state) == ("x", "s") and state["x"].irrep == "0e" and state["s"].irrep == "sphere"
             and spec.get("output_mode", "feature") == "feature" and spec.get("output_state", "x") == "x",
             "Expected scalar and spherical state with final scalar output.")
    return RotationProgram(tuple(state), tuple(_block(k, p) for k, p in programs.items()), tuple(model.schedule))
