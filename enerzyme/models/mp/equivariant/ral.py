"""Range-adaptive edge operators. All experts borrow the original learned maps."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .so2.utils import complex_pair, so2_expand_index


def smoothstep(t):
    """Quintic C2 switch with compact support and stable values near both ends."""
    t = t.clamp(0, 1)
    x = torch.where(t <= 0.5, t, 1 - t)
    y = x.pow(3) * (10 + x * (6 * x - 15))
    return torch.where(t <= 0.5, y, 1 - y)


class Resolution(nn.Module):
    """One router per interaction, shared by all channels and magnetic orders."""

    def __init__(self, settings):
        super().__init__()
        radii = torch.tensor(settings["radii"], dtype=torch.get_default_dtype())
        self.limit = len(radii) + 1
        self.learnable = settings.get("learnable", False)
        if self.learnable:
            self.radii = nn.Parameter(radii)
        else:
            self.register_buffer("radii", radii)
        self.experts = tuple(settings.get("experts", ()))
        self.sparse = settings.get("sparse", False)
        if self.experts:
            self.transition_width = settings["transition_width"]
            self.register_buffer("boundaries", torch.tensor([k - 1 for k in self.experts[:-1]]), persistent=False)
        else:
            self.register_buffer("widths", radii.new_tensor(settings["widths"]), persistent=False)

    def gates(self, distance):
        """Only degrees two and above participate in the mean-gate penalty."""
        return smoothstep((self.radii - distance.reshape(-1, 1)) / self.widths)

    def partition(self, distance):
        radii = self.radii.index_select(0, self.boundaries)
        high = smoothstep((radii - distance.reshape(-1, 1)) / self.transition_width)
        return torch.cat((1 - high[:, :1], high[:, :-1] - high[:, 1:], high[:, -1:]), 1)

    def forward(self, distance, layers, *inputs):
        if not self.experts or distance.numel() == 0:
            gates = None if self.experts else F.pad(self.gates(distance), (2, 0), value=1.0)
            return self.evaluate(self.limit, layers, inputs, gates)
        weights = self.partition(distance)
        # Data-dependent row counts cannot be captured in a static force
        # graph. Trace the same smooth mixture on all rows in that case.
        sparse = self.sparse and not torch.compiler.is_compiling()
        result = None
        for i, degree in enumerate(self.experts):
            weight = weights[:, i]
            if sparse:
                rows = torch.nonzero(weight > 0, as_tuple=True)[0]
                if not rows.numel():
                    continue
                value = self.evaluate(degree, layers, tuple(x.index_select(0, rows) for x in inputs), None)
                weight = weight.index_select(0, rows)
            else:
                mask = distance.new_ones((distance.numel(), self.limit + 1))
                mask[:, degree + 1 :] = 0
                value = self.evaluate(self.limit, layers, inputs, mask)
            value = value * weight.to(value).view(-1, *([1] * (value.ndim - 1)))
            if sparse:
                if result is None:
                    result = value.new_zeros((distance.numel(), *value.shape[1:]))
                result = result.index_add(0, rows, value)
            else:
                result = value if result is None else result + value
        return result


def _orders(layer):
    return layer.so2_m_conv if hasattr(layer, "so2_m_conv") else layer.so2_m_linear


def _mix(layer, x, limit, degree, mmax, channels, reflection, *, gated):
    """Slice each order separately. The m=0 gate rows precede the feature rows."""
    edges = x.shape[0]
    width = degree + 1
    real = x[:, :width].flatten(1)
    offset = limit * channels if gated else 0
    fc = layer.fc_m0
    last = offset + width * channels
    bias = fc.bias[offset:last]
    if degree < mmax and layer.training and torch.is_grad_enabled():
        # A whole rank may have only distant neighbors. Keep explicit zero
        # gradients for unused order matrices without applying them to edges.
        bias = bias + sum(order.fc.weight[:0].sum() for m, order in enumerate(_orders(layer), 1) if m > degree)
    y = F.linear(real, fc.weight[offset:last, : real.shape[1]], bias)
    scalar = None
    if gated:
        stop = degree * channels
        scalar = F.linear(real, fc.weight[:stop, : real.shape[1]], fc.bias[:stop])
    values = [y.view(edges, width, channels)]
    start = width
    for m, order in enumerate(_orders(layer), 1):
        if m <= min(degree, mmax):
            size = width - m
            pair = x[:, start : start + 2 * size].reshape(edges, 2, size * x.shape[2])
            rows = size * channels
            weight = order.fc.weight[:, : pair.shape[-1]]
            if reflection:
                out = F.linear(pair, weight[:rows])
            else:
                a, b = weight.chunk(2)
                active = weight if degree == limit else torch.cat((a[:rows], b[:rows]))
                out = complex_pair(F.linear(pair, active))
            values.append(out.reshape(edges, 2 * size, channels))
            start += 2 * size
    return torch.cat(values, dim=1), scalar


class SO2Resolution(Resolution):
    """Truncate both Wigner actions, radial rows, gate rows and both SO(2) maps."""

    def __init__(self, settings, sphere, hidden, width, first, second):
        super().__init__(settings)
        self.hidden, self.width, self.mmax = hidden, width, sphere.mmax
        self.reflection = settings["reflection_symmetric"]
        if self.reflection:
            # Natural-parity eSEN. Only the real map acts on each signed pair.
            for layer in (first, second):
                for order in _orders(layer):
                    fc = order.fc
                    fc.out_features //= 2
                    fc.weight = nn.Parameter(fc.weight[: fc.out_features].detach().clone())
        _, radial = so2_expand_index(self.mmax, self.limit)
        degrees = torch.cat([torch.arange(m, self.limit + 1).repeat(2 if m else 1) for m in range(self.mmax + 1)])
        for k in set(self.experts) | {self.limit}:
            rows = torch.nonzero(degrees <= k, as_tuple=True)[0]
            self.register_buffer(f"rows{k}", rows, persistent=False)
            self.register_buffer(f"radial{k}", radial[rows], persistent=False)
            self.register_buffer(f"degree{k}", degrees[rows], persistent=False)

    def evaluate(self, k, layers, inputs, gates):
        first, activation, second = layers
        pair, radial, wigner, inverse, *window = inputs
        size = (k + 1) ** 2
        if k != self.limit:
            rows = getattr(self, f"rows{k}")
            wigner = wigner[:, :, :size].index_select(1, rows)
            inverse = inverse[:, :size].index_select(2, rows)
        degree = getattr(self, f"degree{k}")
        local = torch.bmm(wigner, pair[:, :size])
        radial = radial.unflatten(-1, (-1, pair.shape[-1])).index_select(1, getattr(self, f"radial{k}"))
        local = local * radial
        if gates is not None:
            mask = gates.index_select(1, degree).unsqueeze(-1).to(local)
            local = local * mask
        h, scalars = _mix(first, local, self.limit, k, self.mmax, self.hidden, self.reflection, gated=True)
        if gates is not None:
            h = h * mask.to(h)
        act = activation.gate_act(scalars).unflatten(-1, (k, self.hidden))
        x = torch.cat((activation.scalar_act(h[:, :1]), h[:, 1:] * act.index_select(1, degree[1:] - 1)), 1)
        y, _ = _mix(second, x, self.limit, k, self.mmax, self.width, self.reflection, gated=False)
        if gates is not None:
            y = y * mask.to(y)
        if window:
            y = y * window[0].reshape(-1, 1, 1)
        if gates is not None:
            # The pre-inverse gate is in addition to the post-mixing gate.
            y = y * mask.to(y)
        out = torch.bmm(inverse, y)
        return F.pad(out, (0, 0, 0, (self.limit + 1) ** 2 - size)) if k != self.limit else out


class ProductResolution(Resolution):
    """A uvu path needs all three degrees. Truncate before the receiver sum."""

    def __init__(self, settings, tp):
        from e3nn import o3
        from ..._e3nn_codegen import traceable_e3nn_kernels

        super().__init__(settings)
        degrees = []
        for ins in tp.instructions:
            if ins.connection_mode != "uvu" or not ins.has_weight:
                raise ValueError("ral requires external uvu tensor product weights")
            degrees.append(
                max(tp.irreps_in1[ins.i_in1].ir.l, tp.irreps_in2[ins.i_in2].ir.l, tp.irreps_out[ins.i_out].ir.l)
            )
        if max(degrees) > self.limit:
            raise ValueError("ral tensor product exceeds the edge harmonic cutoff")
        columns = [d for d, ins in zip(degrees, tp.instructions) for _ in range(math.prod(ins.path_shape))]
        self.register_buffer("degrees", torch.tensor(columns), persistent=False)
        for k in self.experts[:-1]:
            indices = [i for i, d in enumerate(columns) if d <= k]
            # Preserve the dense path normalization, including paths to the
            # same output that only exist in the higher-degree expert.
            paths = [
                (ins.i_in1, ins.i_in2, ins.i_out, "uvu", True, ins.path_weight**2)
                for d, ins in zip(degrees, tp.instructions)
                if d <= k
            ]
            self.register_buffer(f"columns{k}", torch.tensor(indices, dtype=torch.long), persistent=False)
            with traceable_e3nn_kernels():
                reduced = o3.TensorProduct(
                    tp.irreps_in1,
                    tp.irreps_in2[: k + 1],
                    tp.irreps_out,
                    paths,
                    irrep_normalization="none",
                    path_normalization="none",
                    shared_weights=False,
                    internal_weights=False,
                )
            self.add_module(f"product{k}", reduced)

    def evaluate(self, k, layers, inputs, gates):
        x, sh, weights = inputs
        if gates is not None:
            weights = weights * gates.index_select(1, self.degrees).to(weights)
        if k == self.limit:
            return layers[0](x, sh, weights)
        weights = weights.index_select(1, getattr(self, f"columns{k}"))
        return getattr(self, f"product{k}")(x, sh[:, : (k + 1) ** 2], weights)
