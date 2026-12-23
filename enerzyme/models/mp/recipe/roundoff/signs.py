"""Track ambiguous real signs jointly through a recorded coordinate derivative.

An abs pullback on a planar frame can have a coefficient in [-1, 1].
Use the same coefficient at all its consumers. A signed output pullback
can prove its complete contribution small without choosing a sign or
assuming the energy is differentiable at the pose.
"""

from flint import arb
import numpy as np
import torch

from .arithmetic import array, elementwise
from .linearized import Linearized, _Cell, _wrap
from .norms import Slot
from .tape import Tape


class _SignReference(Linearized):
    """Enclose a single real execution relative to dyadic centres."""

    def __init__(self, graph, dtype):
        super().__init__(graph, dtype, None)
        self.tape = Tape()
        self.signs = {}

    def run_node(self, n):
        self.site = n.name
        value = super().run_node(n)
        if n.target != torch.ops.aten.sgn.default or self.complex_op:
            return value
        count = sum(not t.is_exact() for t in value.flat)
        if not count:
            return value
        self.signs[n.name] = count
        # Distinct scalar occurrences have independent intervals. Reuse
        # of one slot through views and gathers preserves its identity.
        return self._store(value, value, np.full(value.shape, arb(0)), ())

    def _record(self, value, nominal, residual, sources, **kwargs):
        if not sources or not np.size(value):
            # A plain ball already carries the full interval. Its radius
            # is paid on entry to the next tracked expression.
            return array(value)
        return self._store(array(value), nominal, residual, sources)

    def _store(self, value, nominal, residual, sources):
        nominal = np.broadcast_to(array(nominal), value.shape)
        residual = np.broadcast_to(array(residual), value.shape)
        # Unlike the difference of two executions, the displacement of
        # one value from its centre includes the shift to that centre.
        local = elementwise(lambda r, c: (r.abs_upper() + c.rad()).upper(), residual, nominal)
        indices = self.tape.record(self.site, local, sources)
        return elementwise(lambda i, v, c: _wrap(Slot(i, arb(v), c.mid(), None)), indices, value, nominal)

    def tighten(self, direct, traced):
        if not any(isinstance(v, _Cell) for v in traced.flat):
            return direct
        radii, _ = self.reverse(traced)

        def intersect(old, value, radius):
            if not isinstance(value, _Cell) or not radius < old.rad():
                return old
            signed = value.slot.centre + arb(0, radius)
            if not old.overlaps(signed):
                raise ArithmeticError("Conflicting direct and signed real enclosures.")
            result = old.intersection(signed)
            return result if result.rad() < old.rad() else old

        return elementwise(intersect, direct, traced, radii)


def refine_signs(graph, dtype, inputs, reference):
    """Retain the direct ball wherever signed information has been lost."""
    engine = _SignReference(graph, dtype)
    replay = engine.run(inputs.copy())
    result = tuple(engine.tighten(x, y) for x, y in zip(reference, replay, strict=True))
    return result, dict(ambiguous=engine.signs, sites=len(engine.tape.entries), slots=engine.tape.size-1)
