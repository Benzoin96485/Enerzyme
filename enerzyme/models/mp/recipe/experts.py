"""Atomwise scalar programs with independent parameters for each named element."""

import torch
from torch import nn

from .ir import Port, Program, _checked_op, _require


# Restrict each expert to pointwise operations. A reduction or a gather
# would require remapping the graph to the rows selected for that element.
_POINTWISE = {
    "linear", "linear_no_bias", "zero_linear", "zero_linear_no_bias",
    "layer_norm", "dropout", "tempered", "shifted_softplus", "silu",
    "mish", "tanh", "relu", "silut", "abs", "where_lt", "softplus", "gelu", "sigmoid", "leaky_relu",
    "scale", "add", "mul", "concat",
}


def expert_program(options):
    spec = dict(channels=options["channels"], schema=2)
    ports = {"x": Port("node", "0e", options["inputs"])}
    ops = []
    for line in options["ops"]:
        _require(isinstance(line, list) and len(line) >= 3 and isinstance(line[1], str)
                 and line[1] in _POINTWISE, "species_mlp experts need pointwise scalar operations")
        ops.append(_checked_op(line, ports, spec, None, ops))
    used = {key for op in ops for key in op.inputs}
    _require(all(op.name in used for op in ops[:-1]), "unused results in species_mlp")
    return Program(ports, ops, (ops[-1].name,), None)


def infer(source, options, channels):
    numbers = options.get("atomic_numbers")
    _require(
        source == Port("node", "0e", source.width) and options.keys() == {"atomic_numbers", "ops"}
        and isinstance(numbers, list) and numbers and all(type(z) is int and z >= 0 for z in numbers)
        and len(numbers) == len(set(numbers)) and isinstance(options["ops"], list) and options["ops"],
        "species_mlp needs node scalars, distinct nonnegative atomic_numbers and a nonempty list of ops",
    )
    options = dict(options, channels=channels, inputs=source.width)
    program = expert_program(options)
    output = program.ports[program.returns[0]]
    return [output], dict(options, width=output.width)


def apply_experts(experts, features, routing, width, fn=None):
    """Only call present experts, preserving native dropout order and absent gradients."""
    keys, (_, sizes, order, inverse) = routing
    if not keys:
        return features.new_zeros((features.shape[0], width))
    rows = features.index_select(0, order).split(sizes)
    results = []
    for key, values in zip(keys, rows):
        if key not in experts:
            raise ValueError(f"atomic number {key} has no network in species_mlp")
        expert = experts[key]
        result, = expert(values) if fn is None else fn(expert, x=values)
        results.append(result)
    return torch.cat(results).index_select(0, inverse)


class Experts(nn.ModuleDict):
    """One independently initialized instance of the checked program per element."""

    def __init__(self, options):
        from .lower import lower

        super().__init__()
        self.width = options["width"]
        program = expert_program(options)
        for number in options["atomic_numbers"]:
            self[str(number)] = lower(program, (), True, prune_inputs=True)

    def forward(self, features, routing):
        return apply_experts(self, features, routing, self.width)
