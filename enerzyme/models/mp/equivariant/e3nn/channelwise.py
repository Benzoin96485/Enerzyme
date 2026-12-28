"""Channelwise tensor-product paths, residual layouts and bilinear operands."""

from e3nn import o3
import torch
from torch import Tensor, nn


def embedding_pairs(irreps_in, irreps_out):
    """Match identical terms at most once, and reject multiplicity changes."""
    available = {}
    for sl, (mul, ir) in zip(irreps_in.slices(), irreps_in):
        available.setdefault(ir, []).append((mul, sl))
    pairs = []
    for sl, (mul, ir) in zip(irreps_out.slices(), irreps_out):
        choices = available.get(ir, [])
        match = next((i for i, (m, _) in enumerate(choices) if m == mul), None)
        if match is None:
            if choices:
                raise ValueError(
                    f"Cannot embed {mul}x{ir} into {irreps_out}; "
                    f"input multiplicities are {[m for m, _ in choices]}"
                )
            continue
        _, src = choices.pop(match)
        pairs.append((src.start, src.stop, sl.start, sl.stop))
    return tuple(pairs)


class IrrepsEmbed(nn.Module):
    """Copy matching ``(mul, ir)`` blocks and zero-fill irreps that are new.

    Extra input irreps are dropped. This is the identity skip when a layer
    grows from scalars to ``l > 0`` or shrinks back to scalars.
    """

    def __init__(self, irreps_in, irreps_out) -> None:
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in).simplify()
        self.irreps_out = o3.Irreps(irreps_out).simplify()
        self._pairs = embedding_pairs(self.irreps_in, self.irreps_out)
        self.output_width = self.irreps_out.dim
        self.is_identity = not self._pairs and self.irreps_in == self.irreps_out

    def forward(self, features: Tensor) -> Tensor:
        if self.is_identity:
            return features
        out = features.new_zeros(features.shape[0], self.output_width)
        for src_start, src_stop, dst_start, dst_stop in self._pairs:
            out[:, dst_start:dst_stop] = features[:, src_start:src_stop]
        return out


def uvu_instructions(irreps_x, irreps_filter, irreps_out):
    """Channelwise paths whose multiplicity already matches the output.

    Distinct from :func:`enerzyme.models.mp.equivariant.e3nn.tp_out_irreps_with_instructions`,
    which emits one output slot per path for a following linear (EquFlash and
    Nequix). Here an output irrep is kept only when its multiplicity equals
    the input multiplicity. A mismatch or a missing path raises.
    """
    irreps_x = o3.Irreps(irreps_x)
    irreps_filter = o3.Irreps(irreps_filter)
    irreps_out = o3.Irreps(irreps_out)
    raw = []
    covered = set()
    for i, (mul_x, ir_x) in enumerate(irreps_x):
        for j, (_, ir_f) in enumerate(irreps_filter):
            for produced in ir_x * ir_f:
                for k, (mul_o, ir_o) in enumerate(irreps_out):
                    if ir_o == produced and mul_o == mul_x:
                        raw.append((i, j, k))
                        covered.add(k)
                        break
    missing = []
    for k, (mul_o, ir_o) in enumerate(irreps_out):
        if k in covered:
            continue
        producer_muls = sorted(
            {mul_x for mul_x, ir_x in irreps_x for _, ir_f in irreps_filter if ir_o in ir_x * ir_f}
        )
        if producer_muls:
            missing.append(f"{mul_o}x{ir_o} (input multiplicities {producer_muls})")
        else:
            missing.append(f"{mul_o}x{ir_o} (no path through {irreps_filter})")
    if missing or not raw:
        detail = "; ".join(missing) if missing else "no Clebsch-Gordan paths"
        raise ValueError(
            "Channelwise convolution keeps an output irrep only when its "
            "multiplicity matches the input. "
            f"{irreps_x} x {irreps_filter} -> {irreps_out}: {detail}"
        )
    used = sorted({k for _, _, k in raw})
    remap = {old: new for new, old in enumerate(used)}
    instructions = [(i, j, remap[k], "uvu", True) for i, j, k in raw]
    actual = o3.Irreps([irreps_out[k] for k in used])
    return instructions, actual


def uuu_instructions(irreps_a, irreps_b, irreps_out, *, min_dim: bool = False):
    """Return reachable channel-aligned paths, optionally filtering by degree."""
    irreps_a = o3.Irreps(irreps_a)
    irreps_b = o3.Irreps(irreps_b)
    irreps_out = o3.Irreps(irreps_out)
    raw = []
    for i, (mul_a, ir_a) in enumerate(irreps_a):
        for j, (mul_b, ir_b) in enumerate(irreps_b):
            if mul_a != mul_b:
                continue
            if min_dim and ir_a.dim < ir_b.dim:
                continue
            for produced in ir_a * ir_b:
                for k, (mul_o, ir_o) in enumerate(irreps_out):
                    if ir_o == produced and mul_o == mul_a:
                        raw.append((i, j, k))
                        break
    if not raw:
        return [], o3.Irreps("")
    used = sorted({k for _, _, k in raw})
    remap = {old: new for new, old in enumerate(used)}
    instructions = [(i, j, remap[k], "uuu", True) for i, j, k in raw]
    actual = o3.Irreps([irreps_out[k] for k in used])
    return instructions, actual


def separate_paths(instructions, output):
    """Keep one output slot per coupling until the following linear map.

    Group slots stably by output degree. A uvu radial network emits weights
    in output order, while a uuu gate addresses the original input pairs.
    """
    order = sorted(range(len(instructions)), key=lambda n: output[instructions[n][2]].ir.l)
    index = {n: k for k, n in enumerate(order)}
    layout = o3.Irreps([output[instructions[n][2]] for n in order])
    weights = order if instructions and instructions[0][3] == "uvu" else range(len(order))
    paths = [(instructions[n][0], instructions[n][1], index[n], *instructions[n][3:]) for n in weights]
    return paths, layout


def bilinear_factors(rest, scalar_width, layout, copy_major):
    """Split higher degrees into two copies and prepend unit scalars to the second."""
    if copy_major:
        # irreps_in contains higher + higher in this order.
        left, right = rest.split(rest.shape[-1] // 2, dim=-1)
    else:
        first_parts = []
        second_parts = []
        offset = 0
        batch = rest.shape[0]
        for mul, dim in layout:
            width = 2 * mul * dim
            block = rest[:, offset : offset + width].reshape(batch, 2 * mul, dim)
            first_parts.append(block[:, :mul].reshape(batch, mul * dim))
            second_parts.append(block[:, mul:].reshape(batch, mul * dim))
            offset += width
        left = torch.cat(first_parts, dim=-1)
        right = torch.cat(second_parts, dim=-1)
    ones = rest.new_ones(rest.shape[0], scalar_width)
    right = torch.cat((ones, right), dim=-1)
    return left, right
