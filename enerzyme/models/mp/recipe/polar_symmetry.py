"""Check the shared polar layout before using its per-order and antipodal tables."""

import torch

from ...hyff.pro import ProBlock, ProInput
from ..equivariant.so2.ops import uvSO2MLinear
from ..equivariant.sph.polar import DegreeLinear, order_rows
from .cartesian_symmetry import _require, _table
from .sparse_symmetry import _linear


def check_named(pipeline, programs):
    """The embedding computes one polar transform shared by every interaction."""
    core = pipeline.core
    embed = core.embed
    _require(type(embed) is ProInput and pipeline.named["preset"] == "hyff"
             and len(programs) == len(core.blocks) and list(programs) == pipeline.spec["schedule"],
             "polar input and schedule")
    sphere = next(iter(programs.values())).sphere
    lmax, mmax = sphere.lmax, sphere.mmax
    _require(embed.lmax == lmax and sphere.edge_sign == 1, "polar bond convention")
    rows, radial = order_rows(lmax, mmax)
    _table(embed.rows, rows, "polar signed orders")
    _table(embed.radial, radial, "polar modulation")
    degrees = torch.tensor([j for j in range(lmax + 1) for _ in range(2*j + 1)])
    for index, (name, program) in enumerate(programs.items()):
        block = core.blocks[index]
        _require(type(block) is ProBlock and "transport" not in vars(block)
                 and pipeline.owners[index] == [f"blocks.{index}"]
                 and program.sphere == sphere and block.lmax == lmax and block.first == (index == 0),
                 "polar interaction")
        _table(block.degree, degrees, "polar degree gates")
        if not block.first:
            # Both signed components share the same real, bias-free
            # channel map. Mixing different absolute orders would fail.
            _require(len(block.transverse) == mmax, "polar order count")
            for m, layer in enumerate(block.transverse, 1):
                width = block.e * (lmax + 1 - m)
                _require(type(layer) is uvSO2MLinear and layer.m == m and layer.weight_type == "w1"
                         and "_w1_forward" not in vars(layer)
                         and _linear(layer.fc, width, width, bias=False), "polar signed-order map")
        for op in program.ops:
            if op.kind != "degree_projection":
                continue
            layer = pipeline.bound_operand(name, index, op)
            opts = op.literal
            _require(type(layer) is DegreeLinear and layer.eps == opts["eps"]
                     and layer.weight.shape == (lmax + 1, opts["inputs"], opts["outputs"])
                     and (layer.eps is None or layer.gain.shape == (lmax + 1, opts["inputs"])),
                     "polar degree projection")
    return embed
