"""Data dependencies shared by the recipe and pipeline optimizers.

Recipe names have one definition. A layer stack may rebind a public field.
For that case we track the version seen at each read and require independent
reads and writes before scheduling a computation earlier.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Op:
    outputs: tuple[str, ...]
    kind: str
    inputs: tuple[str, ...]
    literal: int | float | str | dict | list | tuple | None = None

    @property
    def name(self):
        return self.outputs[0]


class Dataflow:
    """Index definitions by position. Exported values count as uses."""

    def __init__(self, ops, returns=()):
        self.ops = tuple(ops)
        self.last = {}
        self.reads = []
        self.uses = Counter()
        for index, op in enumerate(self.ops):
            sources = tuple(self.last.get(key) for key in op.inputs)
            self.reads.append(sources)
            self.uses.update(zip(sources, op.inputs))
            for key in op.outputs:
                self.last[key] = index
        self.uses.update((self.last.get(key), key) for key in returns)

    def private_input(self, index, name):
        """Position defining this particular read, provided it has no other uses."""
        for key, src in zip(self.ops[index].inputs, self.reads[index]):
            if key == name and self.uses[src, key] == 1:
                return src
        return None

    def producer(self, name, *kinds, private=False):
        """Find the final definition, optionally requiring a single consumer."""
        index = self.last.get(name)
        if index is None or (private and self.uses[index, name] != 1):
            return None
        op = self.ops[index]
        return op if not kinds or op.kind in kinds else None

    def private(self, name, *kinds):
        return self.producer(name, *kinds, private=True)

    def conflict(self, start, end):
        """First dependency preventing moving end before start, or None.

        The caller must also guard effects outside declared tensor fields.
        """
        op = self.ops[end]
        writes = set(op.outputs)
        for src, key in zip(self.reads[end], op.inputs):
            if src is not None and src >= start:
                return key
        for other in self.ops[start:end]:
            for key in (*other.inputs, *other.outputs):
                if key in writes:
                    return key
        return None


def layer_flow(layers):
    """Track versions of public tensor fields, including aliases and rebindings."""
    def fields(layer, names):
        return tuple(layer._name_mapping[name] for name in sorted(names))

    return Dataflow(
        Op(fields(m, m._output_fields), type(m).__name__, fields(m, m._input_fields))
        for m in layers
    )
