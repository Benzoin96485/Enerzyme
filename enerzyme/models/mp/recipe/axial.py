"""First-order axial products and interleaved, head-last neighbor reductions."""

import operator
from dataclasses import replace

import torch
from torch import nn

from ..equivariant.kernels import sparse_v_agg
from ..equivariant.rotation.axial import build_so2_wigner_frames, finish_axial_product
from ..equivariant.so2.paths import SO2PathMix, path_layout, sparse_coefficients
from .ir import Port, _require, _width

PLAIN = {"axial_product": 2, "neighbor_value_sum": 3}
LITERAL = {"path_mix": 1}


def _layout(lmax):
    degrees = range(lmax + 1)
    return path_layout(degrees, 1, degrees)


def infer(kind, args, opt, channels, sphere):
    a = args[0]
    _require(sphere is not None, f"{kind} requires sphere")
    if kind == "neighbor_value_sum":
        weights, index = args[1:]
        domain = "fragment_neighbor" if a.domain == "fragment" else "neighbor"
        _require(
            a.domain in ("node", "fragment")
            and a.irrep in ("sphere", "axial_paths")
            and weights == Port(domain, "0e", weights.width)
            and index == Port(domain, "index", 1)
            and a.width % weights.width == 0,
            "neighbor_value_sum needs compatible sources, weights, indices and divisible channels",
        )
        return [replace(a, domain="node")], None
    if kind == "axial_product":
        value = args[1]
        _require(
            a == Port("node", "1o", 1) and value == Port("node", "sphere", value.width, sphere.global_size),
            "axial_product needs centered positions and global node coefficients",
        )
        _, groups = _layout(sphere.lmax)
        rows = sum((2 * degree + 1) * count for degree, count in groups)
        return [Port("node", "axial_paths", value.width, rows)], None
    _require(a.domain == "node" and a.irrep == "axial_paths", "path_mix needs node axial paths")
    width = _width(opt, channels)
    return [Port("node", "sphere", width, sphere.global_size)], width


class AxialFrame(nn.Module):
    """One roll per atom and forward, shared by all products on the same positions."""

    def __init__(self, lmax):
        super().__init__()
        self.lmax = lmax
        paths, self.groups = _layout(lmax)
        index, weight = sparse_coefficients(paths)
        self.register_buffer("index", index)
        self.register_buffer("weight", weight)

    def forward(self, positions):
        pos = positions.squeeze(-1)
        frame = build_so2_wigner_frames(pos, pos, self.lmax, self.groups, self.training)
        return frame["wigner"], frame["wigner_inv"], self.index, self.weight


def _product(positions, value, frame):
    rotation, inverse, index, weight = frame
    local = torch.bmm(rotation, value)
    expanded = local[:, index] * weight.reshape(1, -1, 1)
    return finish_axial_product(positions.squeeze(-1), value, expanded, inverse, index, weight)


def _sum(value, weights, index, n, use_triton=False):
    # Channels are interleaved [D,H]. head_mul instead acts on [H,D].
    heads = weights.shape[1]
    rows = (n, index.numel() // max(n, 1))
    values = value.flatten(1).unflatten(1, (value.shape[1] * (value.shape[2] // heads), heads))
    out = sparse_v_agg(values, weights.unflatten(0, rows), index.unflatten(0, rows), use_triton=use_triton)
    return out.reshape(n, *value.shape[1:])


def _paired_sum(first, second, weights, index, n):
    merged = _sum(torch.cat((first, second), dim=1), weights, index, n, use_triton=None)
    return merged.split((first.shape[1], second.shape[1]), dim=1)


def emit(graph, module, op, inputs, args, sphere, n):
    if op.kind == "axial_product":
        return graph.call_function(_product, inputs)
    if op.kind == "neighbor_value_sum":
        return graph.call_function(_sum, (*inputs, n))
    if op.kind == "paired_neighbor_sum":
        pair = graph.call_function(_paired_sum, (*inputs, n))
        return tuple(graph.call_function(operator.getitem, (pair, i)) for i in range(2))
    return module(lambda: SO2PathMix(_layout(sphere.lmax)[1], args[0].width, op.literal), *inputs)
