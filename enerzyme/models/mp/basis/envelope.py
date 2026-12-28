"""Radial cutoffs and polynomial envelopes.

Transition functions (:func:`polynomial_transition`, :func:`bump_transition`,
…) map a distance onto ``[0, 1]`` for RBF / physics layers. Envelope modules
(:class:`PolynomialEnvelope`, :class:`DimeNetEnvelope`,
:class:`C3CutoffEnvelope`) are the same family of smooth radial windows used
inside equivariant message passing (EquiformerV3, DimeNet, DPA4).
:func:`xplor_transition` is the CHARMM / XPLOR switch used by EquFlash
(``cuton`` / ``cutoff_on``). :func:`nequip_envelope` is the NequIP / Nequix
polynomial cutoff (``p = 6``), the same polynomial as
:class:`PolynomialEnvelope`. :func:`facto_polynomial_cutoff` is the separate
degree-9 window from FACTO. :func:`powered_cosine_window` is the GRACE
``(r/rc)^p`` cosine window. :func:`exponential_switch` is the DPA3 neighbor
gate (Zhang et al., arXiv:2506.01686, Eq. 12). The DeePMD polynomial gate on
``[r_cs, r_c]`` is :func:`polynomial_transition` with ``cuton=r_cs``.
"""

from __future__ import annotations

import math
from typing import Callable, Literal

import torch
from torch import Tensor


def _coordinate(x: Tensor, cutoff: float, cuton: float) -> Tensor:
    # A learnable cuton must keep its derivative even at zero.
    if isinstance(cuton, (float, int)) and cuton == 0:
        return x / cutoff
    return (x - cuton) / (cutoff - cuton)


def scale(cutoff_fn: Callable[[Tensor, Tensor, Tensor], Tensor]):
    def scaled_transition_fn(x: Tensor, cutoff: float, cuton: float=0) -> Tensor:
        zeros = torch.zeros_like(x)
        ones = torch.ones_like(x)
        x_ = _coordinate(x, cutoff, cuton)
        kernel = cutoff_fn(x_, zeros, ones)
        return torch.where(x_ > 0, torch.where(x_ < 1, kernel, zeros), ones)
    # A serialized layer resolves its cutoff by the decorated module-level
    # name. Keep the public (distance, cutoff, cuton) signature on the wrapper.
    scaled_transition_fn.__name__ = cutoff_fn.__name__
    scaled_transition_fn.__qualname__ = cutoff_fn.__qualname__
    return scaled_transition_fn


def validate_switch_width(width: float, cutoff: float) -> float:
    """Zero preserves a hard cutoff. A positive width defines a final taper."""
    if type(width) not in (int, float) or not 0 <= width <= cutoff < math.inf:
        raise ValueError("switch_width must be a finite number between zero and the cutoff")
    return float(width)


def smoothstep_window(r: Tensor, cutoff: float, width: float, c3: bool) -> Tensor:
    """Switch from one to zero over the final width with C² or C³ continuity."""
    # Evaluate from the outside to avoid cancellation near the cutoff.
    x = ((cutoff - r) / width).clamp(0, 1)
    if c3:
        return x**4 * (35 + x * (-84 + x * (70 - 20 * x)))
    return x**3 * (10 + x * (-15 + 6 * x))


def _window_series(x: Tensor, terms: int, order: int) -> Tensor | float:
    """First terms of (1-x)^(-order), evaluated by Horner's rule."""
    # c_k = binom(k + order - 1, k). Use exact integer recurrence.
    # Dynamo 2.5 cannot trace math.comb inside a dynamic selection.
    coefficients = [1]
    for k in range(1, terms):
        coefficients.append(coefficients[-1] * (order + k - 1) // k)
    result = float(coefficients[-1])
    for k in range(terms - 2, -1, -1):
        result = float(coefficients[k]) + x * result
    return result


def _polynomial_window(x: Tensor, p: int, q: int, *, complement: bool = False) -> Tensor:
    """Complementary beta polynomials with zeros of order p and q at the ends.

    Near zero factor 1-f, near one factor f. This also protects forces
    and mixed derivatives from cancellation in the expanded powers.
    """
    u = 1 - x
    left = x.pow(p) * _window_series(u, q, p)
    right = u.pow(q) * _window_series(x, p, q)
    if complement:
        return torch.where(x < 0.5, left, 1 - right)
    return torch.where(x < 0.5, 1 - left, right)


@scale
def polynomial_transition(x_: Tensor, zeros: Tensor, ones: Tensor) -> Tensor:
    """
    Polynomial cutoff function that goes from f(x) = 1 to f(x) = 0 in the interval
    from x = 0 to x = 1 with sufficiently many smooth derivatives [1].
    For x >= 1, f(x) = 0.
    For x <= 0, f(x) = 1.

    Params:
    -----

    x: Only 0<=x<=1 should be used as input.

    References:
    -----
    [1] Texturing & Modeling: A Procedural Approach; Morgan Kaufmann: 2003.
    """
    return _polynomial_window(x_.clamp(0, 1), 3, 3)


@scale
def polynomial_p5_transition(x: Tensor, zeros: Tensor, ones: Tensor) -> Tensor:
    """p=5 envelope in factored form to avoid cancellation near the cutoff."""
    return _polynomial_window(x.clamp(0, 1), 5, 3)


def bump_transition(x: Tensor, cutoff: float, cuton: float = 0) -> Tensor:
    r"""Smooth transition from one to zero (Nat. Commun. 12, 7273, 2021).

    With :math:`t=(x-r_\mathrm{on})/(r_\mathrm{off}-r_\mathrm{on})`
    the interior value is :math:`\exp[-t^2/(1-t^2)]`. Return one below
    the interval and zero at or above the cutoff.
    """
    # Never differentiate exp at a pole. The lower endpoint maps to the
    # constant argument 0, where the kernel has its exact value 1.
    u = _coordinate(x, cutoff, cuton)
    positive = torch.where(u > 0, u, 0.)
    inside = positive < 1
    x2 = torch.where(inside, positive, 0.).square()
    return torch.where(inside, torch.exp(-x2 / (1 - x2)), 0.)


def _smooth_transition(x_: Tensor, ones: Tensor) -> Tensor:
    return torch.exp(-1 / torch.where(x_ > 0, x_, ones))


@scale
def smooth_transition(x_: Tensor, zeros: Tensor, ones: Tensor) -> Tensor:
    fp = _smooth_transition(x_, ones)
    fm = _smooth_transition(1 - x_, ones)
    return fm / (fp + fm)


def cosine_transition(x: Tensor, cutoff: float, cuton: float = 0) -> Tensor:
    r"""Cosine transition on the interval from cuton to cutoff.

    Use :math:`(1+\cos(\pi t))/2` for :math:`0<t<1` with
    :math:`t=(x-r_\mathrm{on})/(r_\mathrm{off}-r_\mathrm{on})`.
    Return one below the interval and zero above it.
    """
    t = _coordinate(x, cutoff, cuton)
    # A single interval check also fixes the derivatives at the endpoints.
    value = 0.5 * (torch.cos(torch.pi * t) + 1.0)
    return torch.where(t > 0, torch.where(t < 1, value, 0.), 1.)


def cosine_multiply_first(x: Tensor, cutoff: float, cuton: float = 0) -> Tensor:
    r"""Evaluate the same cosine with :math:`\pi(r-r_0)` formed before division.

    Keep the endpoint branches of :func:`cosine_transition`. The order
    matters for matching trained models at a fixed working precision.
    """
    delta = x - cuton
    width = cutoff - cuton
    inside = (delta > 0) & (delta < width)
    angle = torch.where(inside, delta, 0.) * torch.pi / width
    return torch.where(delta < width, 0.5 * (torch.cos(angle) + 1.0), 0.)


def exponential_switch(
    distance: Tensor, cutoff: float, cuton: float = 0.0, decay: float = 20.0
) -> Tensor:
    """DPA3 exponential neighbor gate.

    .. math::

        s(r) = \\exp\\!\\big(-\\exp(C (r - r_{cs}) / r_{cs})\\big)
        \\quad (r < r_c), \\qquad s(r) = 0 \\quad (r \\ge r_c).

    ``cuton`` is the smoothing distance :math:`r_{cs}` and must lie in
    ``(0, cutoff)``. ``decay`` is :math:`C` (20 in the paper and in
    DeePMD-kit). At the origin the gate is just under 1. It is not the
    polynomial :func:`polynomial_transition`.
    """
    if not 0.0 < float(cuton) < float(cutoff):
        raise ValueError(
            f"exponential switch needs 0 < cuton < cutoff, got cuton={cuton}, cutoff={cutoff}"
        )
    if float(decay) <= 0.0:
        raise ValueError(f"exponential switch decay must be positive, got {decay}")
    width = distance.new_tensor(float(cuton))
    # exp(-exp(8)) and its first two derivatives already round to zero
    # even in FP64. Avoid 0 * inf in backward on the tail, which can
    # start inside the cutoff for a small positive smoothing distance.
    exponent = float(decay) * (distance - width) / width
    gate = torch.exp(-torch.exp(exponent.clamp_max(8.0)))
    return torch.where(distance < float(cutoff), gate, torch.zeros_like(distance))


def xplor_transition(distance: Tensor, cutoff: float, cuton: float = 0.0) -> Tensor:
    """CHARMM / XPLOR switching function on absolute distance.

    Returns 1 for ``r <= cuton``, 0 for ``r >= cutoff``, and the standard
    cubic polynomial in ``r^2`` in between. ``cuton`` must satisfy
    ``0 <= cuton < cutoff``. ``cuton=0`` is a valid full-range switch. This
    window is not a linearly rescaled ``[0, 1]`` polynomial, so it does not
    use :func:`scale`.
    """
    if not 0.0 <= float(cuton) < float(cutoff):
        raise ValueError(f"cuton ({cuton}) must satisfy 0 <= cuton < cutoff ({cutoff})")
    radius_sq = distance * distance
    on_sq = float(cuton) ** 2
    cut_sq = float(cutoff) ** 2
    window = (
        (cut_sq - radius_sq) ** 2
        * (cut_sq + 2.0 * radius_sq - 3.0 * on_sq)
        / (cut_sq - on_sq) ** 3
    )
    return torch.where(
        distance <= cuton,
        torch.ones_like(distance),
        torch.where(distance >= cutoff, torch.zeros_like(distance), window),
    )


@scale
def facto_polynomial_cutoff(x_: Tensor, zeros: Tensor, ones: Tensor) -> Tensor:
    """C³ polynomial window used by FACTO (Liu et al., arXiv:2611.03276).

    On the scaled coordinate ``x = r / R``::

        f(x) = 1 - 84 x^6 + 216 x^7 - 189 x^8 + 56 x^9

    ``f(0) = 1``, ``f(1) = 0``, and ``f', f'', f'''`` vanish at ``x = 1``.
    The first five derivatives also vanish at ``x = 0``. On ``(0, 1)`` the
    derivative is ``504 x^5 (x - 1)^3``, so ``f`` decreases from 1 to 0.
    Distinct from :class:`C3CutoffEnvelope` (DeePMD / DPA4) and from
    :class:`PolynomialEnvelope`.
    """
    return _polynomial_window(x_.clamp(0, 1), 6, 4)


def power_window(distance: Tensor, cutoff: float, power: int) -> Tensor:
    return (1 - distance / cutoff).clamp_min(0).pow(power)


def windowed_sine(distance: Tensor, cutoff: float, modes: Tensor) -> Tensor:
    """One bank of sine modes per distance, with a sixth-power window."""
    x = distance[..., None] / cutoff
    return (x * torch.pi * modes).sin() * (1 - x).clamp_min(0).pow(6)


def powered_cosine_window(distance: Tensor, cutoff: float, order: int) -> Tensor:
    """``0.5 * (1 + cos(pi (r/rc)^p))`` on ``[0, rc)``, else 0.

    GRACE uses ``p = 16`` for the foundation radial basis and ``p = 5`` for
    the Finnis–Sinclair student. The derivative vanishes at ``r = rc`` because
    ``sin(pi) = 0``, so a hard mask at the cutoff does not kink the force.
    Distinct from :func:`cosine_transition`, which is linear in ``r/rc``.
    """
    if order < 1:
        raise ValueError(f"cutoff order must be >= 1, got {order}")
    ratio = (distance / cutoff).clamp(min=0)
    powered = ratio if order == 1 else ratio.pow(int(order))
    window = 0.5 * (1.0 + torch.cos(math.pi * powered))
    return torch.where(distance < cutoff, window, torch.zeros_like(distance))


def facto_pair_window(distance: Tensor, cutoff: float, r_short: float) -> Tensor:
    """FACTO radial gate ``χ = f(r; Rc) * (1 - f(r; Rs))``.

    ``f(·; Rc)`` is 1 at the origin and 0 at the interaction cutoff.
    ``1 - f(·; Rs)`` suppresses learned pair terms inside the short-range
    radius, where the ZBL repulsion carries the wall.
    """
    if r_short <= 0.0 or r_short >= cutoff:
        raise ValueError(
            f"short-range radius must lie in (0, cutoff), got Rs={r_short}, Rc={cutoff}"
        )
    outer = facto_polynomial_cutoff(distance, cutoff)
    # Form 1-f directly so the short-range suppression survives near r=0.
    x = (distance / r_short).clamp(0, 1)
    inner_complement = _polynomial_window(x, 6, 4, complement=True)
    return outer * inner_complement


def squared_cosine_window(distance: Tensor, cutoff: float, cuton: float = 0.0) -> Tensor:
    """Squared cosine applied once to every angular degree and transmitted orbital."""
    return cosine_transition(distance, cutoff, cuton).square()


CUTOFF_REGISTER = {
    "polynomial": polynomial_transition,
    "polynomial_p5": polynomial_p5_transition,
    # SO3LR / So3krates-torch alias for the PhysNet polynomial envelope.
    "phys": polynomial_transition,
    "bump": bump_transition,
    "smooth": smooth_transition,
    "cosine": cosine_transition,
    "cosine_multiply_first": cosine_multiply_first,
    "squared_cosine": squared_cosine_window,
    "xplor": xplor_transition,
    "exponential": exponential_switch,
    "facto": facto_polynomial_cutoff,
}
CUTOFF_KEY_TYPE = Literal[
    "polynomial", "phys", "bump", "smooth", "cosine", "xplor", "exponential",
    "nequip", "facto", "polynomial_p5", "squared_cosine", "cosine_multiply_first",
]


class Envelope(torch.nn.Module):
    """Radial window ``f(d)`` as a module, shape-preserving.

    ``kind`` is a :data:`CUTOFF_REGISTER` transition evaluated on
    ``[cuton, cutoff]`` (``"cosine"``, ``"polynomial"``, ``"bump"``, ...), or
    ``"polynomial_p"`` for :func:`polynomial_envelope` with ``exponent``.
    """

    def __init__(self, kind: str = "cosine", cutoff: float = 5.0, cuton: float = 0.0,
                 exponent: int = 5) -> None:
        super().__init__()
        aliases = {"smoothstep": "polynomial", "poly9": "facto"}
        kind = aliases.get(kind, kind)
        if kind not in ("c3", "polynomial_p") and kind not in CUTOFF_REGISTER:
            choices = sorted(set(CUTOFF_REGISTER) | set(aliases) | {"c3", "polynomial_p"})
            raise KeyError(f"unknown envelope {kind!r}; choose from {choices}")
        if kind in ("c3", "polynomial_p") and cuton != 0.0:
            raise ValueError(f"{kind} is defined on [0, cutoff] and requires cuton=0")
        self.c3 = C3CutoffEnvelope(cutoff, exponent) if kind == "c3" else None
        self.kind = kind
        self.cutoff = float(cutoff)
        self.cuton = float(cuton)
        self.exponent = int(exponent)

    def signature(self):
        fn = CUTOFF_REGISTER.get(self.kind)
        return (fn, self.cutoff, self.cuton) if fn is not None and type(self) is Envelope else None

    def on_graph(self, ctx):
        if "_shared_window" in ctx.inputs:
            from ..nn.guards import can_inline
            if can_inline(self):
                values = ctx.shared_window(self.signature())
                if values is not None:
                    return values
        return self(ctx.dist)

    def forward(self, distance: Tensor) -> Tensor:
        if self.c3 is not None:
            return self.c3(distance)
        if self.kind == "polynomial_p":
            return polynomial_envelope(distance, self.cutoff, self.exponent)
        return CUTOFF_REGISTER[self.kind](distance, cutoff=self.cutoff, cuton=self.cuton)

    def extra_repr(self) -> str:
        return f"kind={self.kind}, cutoff={self.cutoff}, cuton={self.cuton}"


def polynomial_envelope(distance: Tensor, cutoff, exponent: int) -> Tensor:
    """``1 + a x^p + b x^{p+1} + c x^{p+2}`` on ``x = r / cutoff < 1``, else 0.

    Shared by :class:`PolynomialEnvelope`, the NequIP Bessel flavor, and
    :func:`nequip_envelope`. This is not the PhysNet
    :func:`polynomial_transition` and not the FACTO degree-9 window.
    ``cutoff`` may be a scalar or a per-distance tensor (Geodite's ZBL
    envelope uses the sum of covalent radii on each edge).
    """
    if int(exponent) <= 0:
        raise ValueError(f"exponent must be positive, got {exponent}")
    # Materialize scalar radii on the device. Preserve the tensor division
    # (including its rounding) and gradients on learned per-edge cutoffs.
    if isinstance(cutoff, (int, float)):
        cutoff_t = distance.new_full((), cutoff)
    else:
        cutoff_t = torch.as_tensor(cutoff, dtype=distance.dtype, device=distance.device)
    return _polynomial_window((distance / cutoff_t).clamp(max=1), int(exponent), 3)


class PolynomialEnvelope(torch.nn.Module):
    """Polynomial envelope that goes smoothly to zero at ``cutoff``.

    Distinct from PhysNet-style :func:`polynomial_transition` (this form is
    ``1 + a x^p + b x^{p+1} + c x^{p+2}`` on ``x = r / cutoff``, without the
    DimeNet ``1/x``).

    Reference:
        https://github.com/facebookresearch/fairchem (eSEN radial envelope)
        EquiformerV3 (Liao et al., 2026)
    """

    def __init__(self, cutoff: float = 6.0, exponent: int = 5) -> None:
        super().__init__()
        if int(exponent) <= 0:
            raise ValueError(f"exponent must be positive, got {exponent}")
        self.cutoff = float(cutoff)
        self.exponent = int(exponent)

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        return polynomial_envelope(distance, self.cutoff, self.exponent).view(-1, 1)

    def extra_repr(self) -> str:
        return f"cutoff={self.cutoff}, exponent={self.exponent}"


def nequip_envelope(distance: Tensor, cutoff: float, cuton: float = 0.0) -> Tensor:
    """NequIP / Nequix polynomial cutoff with exponent ``p = 6``.

    On ``x = r / cutoff`` this is ``PolynomialEnvelope(..., exponent=6)``:
    ``1 + a x^6 + b x^7 + c x^8`` for ``r < cutoff`` and 0 otherwise.
    ``cuton`` is ignored. This is not the PhysNet ``polynomial`` transition.
    """
    del cuton
    return polynomial_envelope(distance, float(cutoff), 6).reshape(distance.shape)


CUTOFF_REGISTER["nequip"] = nequip_envelope


class DimeNetEnvelope(torch.nn.Module):
    """DimeNet polynomial envelope divided by scaled distance (``u(x)/x``).

    Official ``gasteigerjo/dimenet`` / PyG ``Envelope``: ``envelope_exponent=5``
    sets ``p = exponent + 1 = 6`` (paper Eq. 8). On scaled ``x = d / cutoff``::

        u(x)/x = 1/x + a x^{p-1} + b x^p + c x^{p+1}    (x < 1)
        u(x)/x = 0                                       (x >= 1)

    with ``a = -(p+1)(p+2)/2``, ``b = p(p+2)``, ``c = -p(p+1)/2``.
    The ``1/x`` is absorbed into spherical Bessel ``j_0 ~ sin(x)/x`` when this
    envelope multiplies ``sin(n π x)``.
    """

    def __init__(self, exponent: int = 5) -> None:
        super().__init__()
        if exponent <= 0:
            raise ValueError("`exponent` must be positive")
        self.exponent = int(exponent)
        self.p = p = self.exponent + 1
        self.a = -(p + 1) * (p + 2) / 2
        self.b = p * (p + 2)
        self.c = -p * (p + 1) / 2

    def forward(self, x: Tensor) -> Tensor:
        # Keep the published order near zero. Dividing a rounded window
        # there changes the cancellation with the radial sine derivative.
        # Factor the triple zero at the cutoff with the shared series.
        u = x.clamp(min=1e-12, max=1.)
        a = u.pow(self.p - 1)
        b = a * u
        inner = 1. / u + self.a * a + self.b * b + self.c * (b * u)
        outer = (1. - u).pow(3) * _window_series(u, self.p, 3) / u
        return torch.where(u < .5, inner, outer)

    def extra_repr(self) -> str:
        return f"exponent={self.exponent}, p={int(self.p)}"


def c3_cutoff_envelope(x: Tensor) -> Tensor:
    """Stable p=4 C3 envelope on nonnegative scaled distances (TUCIP, see mp/NOTICE)."""
    return _polynomial_window(x.clamp(max=1), 4, 4)


class C3CutoffEnvelope(torch.nn.Module):
    """C³-continuous polynomial cutoff envelope ``E_p(x)``.

    For scaled distance ``x = r / rcut`` and ``u = 1 - x``::

        E_p(x) = u^4 * sum_{k=0}^{p-1} C(k+3, 3) x^k   (x < 1)
        E_p(x) = 0                                        (x >= 1)

    Default ``p=5`` gives ``E_5(x) = u^4 (1 + 4x + 10x^2 + 20x^3 + 35x^4)``.
    """

    def __init__(self, rcut: float, exponent: int = 5) -> None:
        super().__init__()
        if rcut <= 0.0:
            raise ValueError("`rcut` must be positive")
        if exponent <= 0:
            raise ValueError("`exponent` must be positive")
        self.rcut = float(rcut)
        self.p = int(exponent)
        coeffs = tuple(float(math.comb(k + 3, 3)) for k in range(self.p))
        self.register_buffer(
            "series_coefficients",
            torch.tensor(coeffs, dtype=torch.float64),
            persistent=False,
        )

    def forward(self, dst: Tensor) -> Tensor:
        u = ((self.rcut - dst) / self.rcut).clamp(min=0.0, max=1.0)
        x = 1.0 - u
        coeffs = self.series_coefficients.to(dtype=x.dtype, device=x.device)
        series = coeffs[-1]
        for coefficient in coeffs[:-1].unbind()[::-1]:
            series = coefficient + x * series
        return (u**4) * series

    def extra_repr(self) -> str:
        return f"rcut={self.rcut}, exponent={self.p}"
