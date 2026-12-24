"""Signed pullback for primitive error bounds on an ATen trace.

Each output has a unique integer label. A source is a triple of
(input slots, coefficients, destination). A destination of None means
pointwise broadcasting. An integer array encodes a gather, reduction
or scatter. 'left' and 'right' denote multiplication by a fixed matrix.
The ellipsoid pass consumes these same maps in the forward direction.
"""

from flint import arb, arb_mat
import numpy as np

from .arithmetic import array, contract, elementwise
from .norms import Slot


def _index(value):
    return value.index if isinstance(value, Slot) else 0


def _indices(source):
    return elementwise(_index, source).astype(np.intp)


def _push(pending, dual, sources):
    for indices, coefficient, target in sources:
        if target is None:
            if isinstance(coefficient, int):
                i, v = np.broadcast_arrays(indices, dual)
                weight = v if coefficient == 1 else -v if coefficient == -1 else v*coefficient
            else:
                i, v, w = np.broadcast_arrays(indices, dual, coefficient)
                weight = v*w
        elif isinstance(target, str):
            i = indices
            if isinstance(coefficient, arb_mat):
                block = arb_mat(dual.tolist())
                image = block * coefficient if target == "right" else coefficient * block
                weight = array(image.tolist())
            else:
                transposed = coefficient.swapaxes(-1, -2)
                weight = contract(dual, transposed) if target == "right" else contract(transposed, dual)
        else:
            i, k = np.broadcast_arrays(indices, target)
            weight = np.take(dual, k)
            if not isinstance(coefficient, int) or coefficient != 1:
                weight = weight*coefficient
        # Slot zero is a sink. Add repeated uses with their signs.
        np.add.at(pending, i, weight)


class Tape:
    def __init__(self):
        self.entries = []
        self.size = 1
        self.diameters = {}
        self.stops = {}
        self.dual_remainder = arb(0)
        # Bound extra native matrix storage independently of the trace size.
        self._cache_entries = 2_000_000

    def record(self, site, local, sources):
        start = self.size
        self.size += local.size
        maps = []
        for source, weight, dest in sources:
            indices = _indices(source)
            if indices.any():
                if (isinstance(dest, str) and local.ndim == weight.ndim == 2 and local.size
                        and 256 <= weight.size <= self._cache_entries):
                    # All components of the force share this pullback.
                    self._cache_entries -= weight.size
                    weight = arb_mat(weight.T.tolist())
                maps.append((indices, weight, dest))
        self.entries.append((slice(start, self.size), local, maps, site))
        return np.arange(start, self.size).reshape(local.shape)

    def enclose_difference(self, slots, *, limit_residual=False):
        """Use the intervals enclosing both executions at the just recorded site."""
        if not slots.size:
            return
        start = slots.flat[0].index
        if not limit_residual:
            self.diameters[start] = 2*max(v.ball.rad() for v in slots.flat)
            return
        section, local, maps, site = self.entries[-1]
        if section.start != start or slots.shape != local.shape:
            raise ValueError("Expected the output slots of the latest map.")
        diameter = elementwise(lambda v: 2*v.ball.rad(), slots)
        self.diameters[start] = max(diameter.flat)
        if maps:
            # Bound the entire difference at a component if even its
            # remainder costs more than the local interval diameter.
            # Its incoming linear map must then be dropped as well.
            stop = local > diameter
            if stop.any():
                self.stops[start] = stop
                self.entries[-1] = (section, np.where(stop, diameter, local), maps, site)

    def reverse(self, outputs):
        """Component bounds and per-site contributions to the output L1 budget."""
        pending = np.empty(self.size, dtype=object)
        zero = arb(0)
        self.dual_remainder = zero
        charges = {}
        radii = []
        for value in outputs.flat:
            if not isinstance(value, Slot):
                # The two executions are both inside the same interval.
                radii.append(2*value.rad())
                continue
            pending.fill(zero)
            pending[value.index] = arb(1)
            bound = zero
            for section, local, maps, site in reversed(self.entries):
                dual = pending[section].reshape(local.shape)
                if not any(not v.is_zero() for v in dual.flat):
                    continue
                diameter = self.diameters.get(section.start)
                padding = zero
                if diameter is not None:
                    # Split the *combined* adjoint before pushing it back.
                    # Charge its interval uncertainty against this site's
                    # difference bound to avoid wrapping the same width
                    # through many subsequent signed cancellations.
                    dual, width = np.frompyfunc(lambda v: (v.mid(), v.rad()), 1, 2)(dual)
                    dual = array(dual)
                    padding = array(width).sum()*diameter
                    self.dual_remainder += padding
                cost = (abs(dual)*local).sum() if dual.ndim else abs(dual.item())*local.item()
                cost += padding
                charges[site] = charges.get(site, zero) + cost
                bound += cost
                if section.start in self.stops:
                    dual = np.where(self.stops[section.start], zero, dual)
                _push(pending, dual, maps)
            radii.append(bound.abs_upper())
        return array(radii).reshape(outputs.shape), charges
