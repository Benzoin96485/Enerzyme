"""Deterministic execution plan and radial subgraph extraction."""

from dataclasses import replace

from .ir import Program
from .rules import matches


def greedy(program, fuse_edges):
    """Apply the first legal edit until no rule matches."""
    steps = []
    while (step := next(matches(program, fuse_edges), None)) is not None:
        steps.append(step)
        program = step[1].apply(program)
    return program, steps


def plan(program: Program, optimize: bool, *, fuse_edges=True):
    if not optimize:
        return program, []
    result, steps = greedy(program, fuse_edges)
    return result, [f"{edit.label or rule.name} {edit.replacement.name}" for rule, edit in steps]


def subprogram(program: Program, outputs, *, inputs=()):
    """Extract the producers of selected outputs up to a supplied state boundary.

    The original program has already passed shape and dependency checks. A
    supplied value replaces its producer and everything used only by it.
    """
    outputs = tuple(outputs)
    needed = set(outputs)
    boundary = set(inputs)
    unknown = (needed | boundary) - program.ports.keys()
    if unknown:
        raise ValueError(f"unknown subprogram ports {sorted(unknown)}")
    ops = []
    for op in reversed(program.ops):
        # A later layer may retain only one tap from an earlier split.
        # Dead siblings do not require state inputs or their producer.
        live = needed.intersection(op.outputs)
        if not live or boundary.issuperset(live):
            continue
        if not boundary.isdisjoint(op.outputs):
            raise ValueError(f"cannot split the outputs of {op.kind} at a state boundary")
        needed.difference_update(op.outputs)
        needed.update(op.inputs)
        ops.append(op)
    # Implicit inputs such as the reverse-edge index have no port in the IR.
    fixed = tuple(key for key in program.fixed_inputs if key in needed or key not in program.ports)
    return replace(program, ops=ops[::-1], returns=outputs, fixed_inputs=fixed)


def split_radial(program: Program):
    """Isolate pure functions of the radial inputs for reuse within one forward.

    Both execution modes use the same module ownership and checkpoint paths.
    Only the optimized mode caches the live boundary tensors.
    """
    radial, dynamic = [], []
    fixed = {"rbf", "window"}
    pointwise = (
        "linear",
        "linear_no_bias",
        "zero_linear",
        "zero_linear_no_bias",
        "silu",
        "shifted_softplus",
        "add",
        "mul",
        "split",
        "concat",
        "radial_mlp",
        "species",
        "species_table",
        "species_projection",
    )
    for op in program.ops:
        # An optimizer temporary (e.g. a projection hoisted across incoming)
        # belongs to the original dynamic module in both execution modes.
        node_table = op.kind == "species" and op.literal["endpoint"] == "node"
        # An explicit channel product can lower to mul. Both spellings
        # must retain the same parameter owner in a repeated block.
        channel_product = op.kind == "contract" and op.literal["equation"] == "c,c->c"
        if ((op.kind in pointwise or channel_product) and not node_table
                and not op.name.startswith("_") and fixed.issuperset(op.inputs)):
            radial.append(op)
            fixed.update(op.outputs)
        else:
            dynamic.append(op)
    used = set(program.returns).union(*(op.inputs for op in dynamic))
    boundary = tuple(key for op in radial for key in op.outputs if key in used)
    if not boundary:
        return None, program
    return replace(program, ops=radial, returns=boundary), replace(program, ops=dynamic)
