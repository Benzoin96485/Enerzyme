"""Degree-resolved alias norms for ideal sphere and longitude quadratures."""

from math import comb

from flint import arb

from enerzyme.models.mp.recipe.spherical_silu import _latitudes, _reference
from .jets import hypot


def _legendre(coeff):
    """Multiply a Legendre expansion by the identity polynomial."""
    out = [arb(0)]*(len(coeff)+1)
    for ell, c in enumerate(coeff):
        out[ell+1] += c*(ell+1)/(2*ell+1)
        if ell:
            out[ell-1] += c*ell/(2*ell+1)
    return out


def _spectrum(n, m, limit):
    """Squared harmonic moments. Fix the first longitude by cyclic symmetry."""
    moments = [arb(0)]*(limit+1)
    rows = list(_latitudes(n, m))
    for x, y, z, w in rows[::m]:
        for a, b, c, v in rows:
            t, prev, f = x*a+y*b+z*c, arb(1), x*a+y*b+z*c
            for ell in range(1, limit+1):
                moments[ell] += m*w*v*f
                prev, f = f, ((2*ell+1)*t*f-ell*prev)/(ell+1)
    # Constant mode subtracted by the integral. Other low moments
    # vanish by design. Clamp outward before taking square roots.
    return [arb(0) if ell < min(n, m) else x.abs_upper() for ell, x in enumerate(moments)]


def _sphere(grid, normalization, degree):
    moments = _spectrum(*grid["resolution"], 2*degree+2)
    if normalization == "component":
        scales = [1/arb(3).sqrt()]*3
        dual = [3, 9, 15]
    else:
        scales = [(arb(i)/(4*arb.pi())).sqrt() for i in (1, 3, 5)]
        dual = [4*arb.pi()]*3

    def alias(o, a, b, c):
        a, b, c = a+(o == 0), b+(o == 1), c+(o == 2)
        coeff = [arb(1)]
        for _ in range(b):
            coeff = _legendre(coeff)
        for _ in range(c):
            # P_2(x) = (3 x^2 - 1)/2.
            twice = _legendre(_legendre(coeff))
            coeff = [(3*x-y)/2 for x, y in zip(twice, coeff+[0, 0], strict=True)]
        gram = sum(x*y for x, y in zip(coeff, moments))
        amp = scales[0]**a * scales[1]**b * scales[2]**c
        return dual[o]*amp*gram.abs_upper().sqrt()

    return alias


def _circle(grid, normalization):
    # Group order-one components of degrees one and two together.
    m = grid["resolution"][1]
    rows = []
    for i, (s, p) in enumerate(_reference(grid, normalization, True)):
        if i % m == 0:
            rows.append([(hypot(t[:3]), hypot(t[3:7]), hypot(t[7:])) for t in (s, p)])

    def alias(o, a, b, c):
        # Squared norm of the part carried by nonzero multiples of m.
        # Expand cos(t)^b cos(2t)^c after including the output leg.
        u, v = b+(o == 1), c+(o == 2)
        count = 0
        for j in range(u+1):
            for k in range(v+1):
                h = (u-2*j)+2*(v-2*k)
                if h and h % m == 0:
                    count += comb(u, j)*comb(v, k)
        if not count:
            return arb(0)
        mass = sum(p[o]*s[0]**a*s[1]**b*s[2]**c for s, p in rows)
        return m*mass*(arb(count)/2**(u+v)).sqrt()

    return alias


class Alias:
    """Polynomial defect, differentiating with a frozen invariant center."""

    def __init__(self, grid, normalization, local, degree=6):
        self.local = local
        self.degree = degree
        self.constant = 1/arb(3).sqrt() if normalization == "component" else 1/(4*arb.pi()).sqrt()
        alias = _circle(grid, normalization) if local else _sphere(grid, normalization, degree)
        cache = {}
        self.terms = []
        for n in range(2, degree+1):
            for tangent in (-1, 0, 1, 2):
                power = n-int(tangent != -1)
                for b in range(power+1):
                    c = power-b
                    for out in range(3):
                        key = out, int(tangent == 0), b+(tangent == 1), c+(tangent == 2)
                        if key not in cache:
                            cache[key] = alias(*key)
                        # The two orientations are compared via the same
                        # invariant integral. Keep distinct tangent blocks.
                        gain = 2*comb(power, b)*cache[key]
                        if tangent != -1:
                            gain *= n
                        if not gain == 0:
                            self.terms.append((n, tangent, out, b, c, gain.upper()))

    def bound(self, scalar, u, v, error=arb(0)):
        # The local center can be different on every latitude. Use a
        # uniform SiLU derivative bound there. On the sphere compute
        # Taylor coefficients from the logistic differential equation.
        if self.local:
            coeff = [arb.pi()**(2-n)/4 for n in range(self.degree+1)]
        else:
            z = self.constant*scalar
            s = [1/(1+(-z).exp())]
            coeff = [s[0]*z]
            for n in range(1, self.degree+1):
                s.append((s[-1]-sum(s[j]*s[-1-j] for j in range(n)))/n)
                # The invariant center can also move inside the input ball.
                # Use the next global Taylor coefficient to bound its drift.
                drift = (n+1)*arb.pi()**(1-n)*self.constant*error/4
                coeff.append(abs(s[-2]+z*s[-1]) + drift)
        value, jac = [arb(0)]*3, [arb(0)]*9
        for n, tangent, out, b, c, gain in self.terms:
            term = coeff[n]*gain*u**b*v**c
            if tangent == -1:
                value[out] += term
            else:
                jac[3*tangent+out] += term
        return hypot(value), hypot(jac)
