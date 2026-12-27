"""Differentiable atom-wise expert routing shared across message-passing layers."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class ElementGroups(NamedTuple):
    species: torch.Tensor
    sizes: list
    order: torch.Tensor
    inverse: torch.Tensor

    force_cache_key = "element_groups"

    def with_species(self, species):
        """Remap only the expert IDs. Keep the atom order and split sizes."""
        return ElementGroups(species, self.sizes, self.order, self.inverse)

    def apply(self, graph):
        """Install the discrete routing plan prepared outside the coordinate VJP."""
        graph.cache["element_groups"] = self


class NumberedGroups(NamedTuple):
    """Static module keys and a stable partition of the atom rows."""

    keys: tuple[str, ...]
    groups: ElementGroups

    force_cache_key = ElementGroups.force_cache_key

    def apply(self, graph):
        graph.cache["element_groups"] = self

    def indexed(self):
        # Tensor banks index species 1..max_Za at rows 0..max_Za-1.
        if self.keys and self.keys[0] == "0":
            raise ValueError("Element absent from the configured atomic_numbers")
        return self.groups.with_species(self.groups.species - 1)


def element_groups(z, *, numbered=False):
    """Group once per graph batch. Never materialize an expert matrix per atom."""
    order = z.argsort(stable=True) if numbered else z.argsort()
    species, sizes = torch.unique_consecutive(z.index_select(0, order), return_counts=True)
    # Combine validation and split sizes into the same host transfer.
    ids, counts = torch.stack((species, sizes)).tolist()
    if ids and ids[0] < 0:
        raise ValueError("Element absent from the configured atomic_numbers")
    groups = ElementGroups(species, counts, order, order.argsort())
    if numbered:
        return NumberedGroups(tuple(str(i) for i in ids), groups)
    return groups


def numbered_groups(Za):
    return element_groups(Za.reshape(-1).long(), numbered=True)


class ElementMLP(nn.Module):
    """Element-indexed SiLU MLP, optionally with low-rank conditioned SwiGLU."""

    def __init__(self, count, inputs, hidden, outputs, condition=0, rank=32):
        super().__init__()
        self.condition = nn.Linear(condition, rank, bias=False) if condition else None

        def bank(rows, cols):
            return nn.Parameter(torch.empty(count, rows, cols).uniform_(-(cols**-0.5), cols**-0.5))

        if condition:
            self.down = bank(rank, inputs)
            self.up = bank(outputs, rank)
            self.gain = nn.Parameter(torch.full((outputs,), 0.5))
            inputs = outputs = rank
        else:
            self.bias_out = nn.Parameter(torch.zeros(count, outputs))
        width = 2 * hidden if condition else hidden
        self.first = bank(width, inputs)
        self.bias = nn.Parameter(torch.zeros(count, width))
        self.second = bank(outputs, hidden)

    def forward(self, x, groups, condition=None):
        if isinstance(groups, NumberedGroups):
            groups = groups.indexed()
        species, sizes, order, inverse = groups
        if not sizes:
            return x.new_empty(0, self.second.size(1) if self.condition is None else self.up.size(1))
        params = (self.first, self.bias, self.second)
        parts = [x.index_select(0, order).split(sizes)]
        if self.condition is None:
            params += (self.bias_out,)
        else:
            params += (self.down, self.up)
            parts.append(self.condition(condition).index_select(0, order).split(sizes))
        # One index_select backward per bank, even for many active species.
        banks = [p.index_select(0, species).unbind() for p in params]
        results = []
        if self.condition is None:
            for values, w, b, v, c in zip(*parts, *banks):
                results.append(F.linear(F.silu(F.linear(values, w, b)), v, c))
        else:
            for values, shift, w, b, v, down, up in zip(*parts, *banks):
                gate, value = F.linear(F.linear(values, down) + shift, w, b).chunk(2, -1)
                results.append(F.linear(F.linear(F.silu(gate) * value, v), up))
        out = torch.cat(results).index_select(0, inverse)
        return out if self.condition is None else self.gain * out
