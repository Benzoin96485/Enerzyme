"""Live complex scalar maps carried as pairs of real channels."""

import math

from torch import nn

from ..message.frame.block import FrameBlock, FrameEmbed
from ..message.frame.message import AlphaNetMessage, MPSPhase
from .phases import _ComplexContract
from .sparse_symmetry import _check, _linear


def _phase(layer, inputs, op, inline):
    opt, width, gate = op.literal, inputs[0].width, inputs[1].width
    hidden, heads, channels, rank = (opt[k] for k in ("hidden", "heads", "channels", "rank"))
    shape = (heads + 1, hidden // heads, rank)
    _check(type(layer) is (MPSPhase if inline else AlphaNetMessage) and "_phase" not in vars(layer)
           and (layer.hidden, layer.hidden_chi, layer.head, layer.chi1, layer.chi2)
           == (width, hidden, heads, channels, rank) and layer.inv_sqrt_kernel == 1 / math.sqrt(width // heads)
           and layer.kernel_real.shape == layer.kernel_imag.shape == shape and layer.diachi1.shape == (channels,)
           and _linear(layer.scale, width, 2 * hidden)
           and _linear(layer.dia, channels, channels) and _linear(layer.fc_mps, channels, channels)
           and type(layer.diagonal) is nn.Sequential and len(layer.diagonal) == 3
           and _linear(layer.diagonal[0], gate, hidden // 2) and type(layer.diagonal[1]) is nn.SiLU
           and _linear(layer.diagonal[2], hidden // 2, rank) and type(layer.activation) is nn.SiLU
           and (type(layer.dropout) is nn.Dropout and layer.dropout.p == .5 if opt["dropout"]
                else type(layer.dropout) is nn.Identity), op.name + " phase")


def check(program, pipeline, name, index):
    for op in program.ops:
        if op.kind not in ("mps_phase", "complex_contract"):
            continue
        inputs = [program.ports[x] for x in op.inputs]
        if op.kind == "mps_phase":
            _phase(pipeline.bound_operand(name, index, op), inputs, op, pipeline.named is None)
            continue
        width, pairs = inputs[0].width, inputs[1].width // 2
        _check(0 < op.literal < math.inf, op.name + " floor")
        if pipeline.named is None:
            module = pipeline.bound_operand(name, index, op)
            _check(type(module) is _ComplexContract and module.eps == op.literal
                   and module.real.shape == module.imag.shape == (width, pairs, pairs), op.name)
            continue
        # Native recurrence borrows an indexed pair from the embedding,
        # outside the message's parameter tree.
        core = pipeline.core
        embed = core.embed
        keys = list(pipeline.binding["interaction_ports"])
        position = keys.index(name)
        block = core.blocks[pipeline.binding["bound_blocks"][position]]
        _check(type(embed) is FrameEmbed and embed.quantum and embed.kernel1.shape == (width, 2 * pairs)
               and embed.kernels_real.shape == embed.kernels_imag.shape == (len(keys), width, pairs, pairs)
               and type(block) is FrameBlock and block.quantum_layer == position and block.eps == op.literal
               and block.transition.scalarization == embed.scalarization and "_scalar" not in vars(block.transition),
               op.name + " temporal kernel")
