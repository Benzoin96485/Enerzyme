"""Transfer an actual synthesis -> SiLU -> analysis path through a moving frame."""

from flint import arb
import numpy as np

from enerzyme.models.mp.recipe.spherical_silu import _derivatives, _quadratic_alias, _tables, _terms
from .alias import Alias
from .jets import (Jet, balls, channel_remainder, dual_product, groups, hypot, matrix,
                   maximum, norm, spectral, tangent_sum)


def _apply(w, a):
    # Use one Arb multiplication for the value and all Cartesian tangents.
    length, rows, channels = a.shape
    out = w * matrix(a.transpose(1, 0, 2).reshape(rows, -1))
    return np.array(out.entries(), dtype=object).reshape(-1, length, channels).transpose(1, 0, 2)


def _interpolation_tail(point, degree):
    """Uniform errors for the moving divided difference and slope of SiLU.

    At any fixed invariant centre c, interpolate f'(c+t) and
    (f(c+t)-f(c))/t independently at d Chebyshev roots. For |t| <= M
    the monic nodal polynomial is bounded by M**d / 2**(d-1).
    The divided difference is the integral of f'(c+s*t) over 0 <= s <= 1.
    Its d-th derivative gains an integral of s**d, cancelling d+1 in
    the slope bound. These comparators only bound the ideal grid defect.
    """
    # |f^(d+1)|/(d+1)! <= pi**(1-d)/4 at every real argument.
    quotient = point*(point/(2*arb.pi()))**(degree-1)/4
    return quotient, (degree+1)*quotient


class GridSiLU:
    """The reference retains the stored table. Defects compare two group actions."""

    def __init__(self, sampling, projection, options):
        n, m = options["resolution"]
        self.local = options["local"]
        self.normalization = options["normalization"]
        if (n < 6 or n % 2 or m < 5 or self.normalization not in ("component", "integral")
                or sampling.shape != (n*m, 9) or projection.shape != (9, n*m)):
            raise ValueError("Expected a full, degree-two equiangular transform pair.")
        grid = dict(family="equiangular", resolution=[n, m])
        self.site = dict(grid=grid, frame="local" if self.local else "sphere",
                         exact_through=(m if self.local else min(n, m)) - 1)
        self.scales = _tables(sampling, projection, grid, self.normalization, self.local)
        self.alias = _quadratic_alias(self.site, self.normalization)
        self.poly = (Alias(grid, self.normalization, self.local)
                     if self.site["exact_through"] < 14 and n*m <= 256 else None)
        self.s, self.p = (matrix(balls(t.detach().numpy())) for t in (sampling, projection))
        # The exact linear part is an intertwiner. Remove an equivariant
        # diagonal from the stored Gram map before bounding its residual.
        gram = np.array((self.p*self.s).tolist(), dtype=object)
        self.identity_error = norm(gram - np.eye(9, dtype=int))
        blocks = ([[0], [1], [2], [3, 5], [4, 6], [7, 8]] if self.local
                  else [[0], [1, 2, 3], [4, 5, 6, 7, 8]])
        for block in blocks:
            gram[block, block] -= gram[block, block].sum()/len(block)
        self.linear = norm(gram)
        self._products = None

    def _envelope(self, x, error):
        """Sup and weighted L2 of the moving part at any pose in the input ball."""
        _, a, _, _, _ = self.scales
        one, two = (x[[3, 5]], x[[4, 6, 7, 8]]) if self.local else (x[1:4], x[4:])
        u, v = norm(one), norm(two)
        if self.normalization == "component":
            # Sum of squares of the degree-l rows is 1/3 in this convention.
            point = (u+v)/arb(3).sqrt() + (arb(2)/3).sqrt()*error
            rms = hypot([u/3, v/arb(15).sqrt()]) + a*error
        else:
            point = (arb(3).sqrt()*u + arb(5).sqrt()*v + arb(8).sqrt()*error) * a
            rms = (hypot([u, v]) + error)*a
        return point, rms, v+error

    def _defects(self, x, error=arb(0)):
        radius = norm(x) + error
        v, j = _terms(self.site, self.normalization, self.scales, radius, "channel", [None])
        # Expand about the invariant field, constant on the sphere or
        # constant per latitude in the local frame. The linearized map
        # uses the same frozen center for an arbitrary input tangent.
        point, rms, degree_two = self._envelope(x, error)
        degree = (self.site["exact_through"] - 2) // 2
        if self.alias is not None:
            degree = max(2, degree)
        _, a, p, _, _ = self.scales
        degree = min(degree, 32) if point < 2*arb.pi() else 1
        quotient, slope = _interpolation_tail(point, degree)
        value = 2*p*quotient*rms
        jac = 2*p*slope*a
        if degree == 2 and self.alias is not None:
            # Only the three degree-two legs can alias. The slopes of
            # the two secants are bounded by sup|f''|/2 and sup|f''|.
            value += self.alias*degree_two**2/4
            jac += self.alias*degree_two/2
        # A constant fit of the quotient or slope needs no quadratic
        # alias charge. Either can be sharper on a wide interval.
        value = value.min(p*point*rms/2)
        jac = jac.min(p*point*a)
        if self.poly is not None:
            one, two = (x[3:7], x[7:]) if self.local else (x[1:4], x[4:])
            av, aj = self.poly.bound(x[0], norm(one)+error, norm(two)+error, error)
            d = self.poly.degree
            tail = p*point*(point/arb.pi())**(d-1)/2
            value = value.min(av + tail*rms)
            jac = jac.min(aj + (d+1)*tail*a)
        # SiLU(t)-t/2 has slope at most |t|/2 and curvature at most 1/2.
        s, a, p, ds, dp = self.scales
        table = self.linear + (dp*(s+ds) + p*ds)*(s+ds)*radius
        return ((v[2].min(table*radius) + (v[0]+v[1]).min(value)).upper(),
                (j[2].min(table + p*ds*a*radius) + (j[0]+j[1]).min(jac)).upper())

    def _gain(self, x, gain, first):
        # Separate the derivative at the scalar mode times the identity.
        # Only its variation and the stored Gram error pay the full gain.
        s, b, p, ds, dp = self.scales
        scalar = 1/arb(3).sqrt() if self.normalization == "component" else b
        nonscalar = (s*s - scalar*scalar).sqrt()
        limits, slopes, variations = [], [], []
        for col in x.v.T:
            z = scalar*col[0]
            q = 1/(1+(-z).exp())
            slopes.append(q + z*q*(1-q))
            slope = abs(slopes[-1])
            deviation = nonscalar*norm(col[1:]) + ds*norm(col) + (s+ds)*x.r
            limits.append(slope*(1+p*ds+dp*(s+ds)) + gain*deviation/2)
            variations.append(slope*self.identity_error + gain*deviation/2)
        return maximum(limits).min(first*gain), np.array(slopes, dtype=object), maximum(variations)

    def _linear(self, u, sig, *, bands):
        """Differentiate the stored table with respect to a common input.

        The column maps are independent 9 by 9 blocks. The same
        displacement acts on every Cartesian slice of each block.
        """
        if self._products is None:
            sample = np.array(self.s.tolist(), dtype=object)
            project = np.array(self.p.tolist(), dtype=object)
            self._products = matrix((project[:, None, :]*sample.T[None, :, :]).reshape(81, -1))
        ds = sig*(1-sig)
        first = sig + u[0]*ds
        # A large table may have many more points than coefficients.
        # Skip stacking the coordinate slices when this would make a
        # second full grid of more than one million Arb entries.
        if u.size <= 1_000_000:
            second = ds*(2+u[0]*(1-2*sig))
            data = np.concatenate([first[None], u[1:]*second])
        else:
            data = first[None]
        maps = _apply(self._products, data).reshape(len(data), 9, 9, -1)

        def gain(rows):
            return maximum(spectral(matrix(j.reshape(-1, 9))) for j in np.moveaxis(rows, -1, 0))

        lip = gain(maps[0])
        tangent = gain(maps[1:]) if len(maps) > 1 else None
        if not bands:
            return lip, tangent, None
        idx = np.arange(9)
        diag = maps[0, idx, idx, :]
        means = np.array([diag[k*k:(k+1)**2].sum(axis=0)/(2*k+1) for k in range(3)], dtype=object)
        maps[0, idx, idx, :] -= np.repeat(means, [1, 3, 5], axis=0)
        return lip, tangent, (means, gain(maps[0]))

    def __call__(self, x, twist=None, *, fixed_pose=False, trace=False):
        if self.local != (twist is not None):
            raise ValueError("A relative frame speed is required exactly for local inputs.")
        u = _apply(self.s, x.a)
        s = np.array([1/(1 + (-v).exp()) for v in u[0].flat], dtype=object).reshape(u[0].shape)
        linear = None
        if trace and not fixed_pose and x.r > 0 and max(u[0].size, u.shape[1]*81) <= 1_000_000:
            linear = self._linear(u, s, bands=x.bands is not None and not self.local)
        u[1:] *= s + u[0]*s*(1-s)
        u[0] *= s
        a = _apply(self.p, u)
        radii = [norm(col) for col in x.v.T]
        defects = [] if fixed_pose else [self._defects(col) for col in x.v.T]
        dr = hypot(v for v, _ in defects)
        dg = hypot(j*norm(x.j[..., k]) for k, (_, j) in enumerate(defects))
        # Exact projection uses weighted L2. For its table error only a
        # max-row bound on the synthesized input is needed.
        s, b, p, ds, dp = self.scales
        radius = maximum(radii) + x.r
        first, second, third = _derivatives([None], (s+ds)*radius, False)
        gain = p*(b+ds) + dp*(s+ds)
        lip, slopes, drift = self._gain(x, gain, first)
        curve = second*gain*(s+ds)
        if self.local and not fixed_pose:
            # Subtract the Haar average before differentiating the pulled-back
            # action. Its commutator vanishes. The generator has norm two
            # on both the output and the input of this degree-two map.
            perturbed = [self._defects(col, x.r) for col in x.v.T]
            angular = hypot(2*(v + (r+x.r)*j) for r, (v, j) in zip(radii, perturbed, strict=True))
            dg += twist*angular
        speed = groups(x.j, len(radii))
        out = Jet(a, dr + lip*x.r, dg + lip*x.g + curve*x.r*speed, lip*x.gap)
        if not trace or fixed_pose:
            return out
        if not self.local:
            perturbed = [self._defects(col, x.r) for col in x.v.T]
            if x.bands is not None:
                # The channel diagonal at the constant mode commutes
                # with every rotation. The remainder covers the full
                # rotated Jacobian minus that diagonal, plus the change
                # of pose at the reference input and its tangent.
                error_r = dr + drift*x.r
                error_g = dg + drift*x.g + curve*x.r*speed
                x.bands.diagonal(slopes, error_r, error_g).attach(out)

        cubic = third*gain*(s+ds)**2
        if linear is not None:
            # F_Q(x+e)-F(x) splits into a grid defect at x+e and the
            # Taylor expansion of F. The grid term includes all changes
            # of the local frame at the perturbed input.
            first, moving, band = linear
            alias_r = hypot(v.min(d+j*x.r) for (v, j), (d, _) in zip(perturbed, defects, strict=True))
            alias_j = maximum(j for _, j in perturbed)
            alias_r = alias_r.min(dr+alias_j*x.r)
            alias_g = hypot(j*norm(x.j[..., k]) for k, (_, j) in enumerate(perturbed)) + alias_j*x.g
            if self.local:
                alias_g += twist*angular
            drift = curve*speed
            if moving is not None:
                drift = drift.min(moving + cubic*speed*x.r/2)
            extra_r = alias_r + curve*x.r**2/2
            extra_g = alias_g + curve*x.r*x.g + drift*x.r
            out.r = out.r.min(first*x.r+extra_r).upper()
            out.g = out.g.min(first*x.g+extra_g).upper()
            if band is not None:
                means, off = band
                # Each degree shares a diagonal channel map. The
                # off-diagonal tail can mix magnetic components.
                x.bands.diagonal(means, off*x.r+extra_r, off*x.g+extra_g).attach(out)

        def pullback(z):
            # Rematerialize the sampled field. Keeping all grid-point
            # derivatives live on every edge would scale with grid area.
            t = _apply(self.s, x.a)
            sig = np.array([1/(1+(-v).exp()) for v in t[0].flat], dtype=object).reshape(t[0].shape)
            dsig = sig*(1-sig)
            t[1:] *= dsig*(2+t[0]*(1-2*sig))
            t[0] = sig + t[0]*dsig
            w = _apply(self.p.transpose(), z)
            return (_apply(self.s.transpose(), dual_product(w, t)),)

        def injection(z, shared):
            # Charge the entire moving-grid defect at the perturbed input.
            # The input Jacobian perturbations share one Frobenius budget.
            rv = gv = arb(0)
            slopes = []
            terms = []
            for i, (v, j) in enumerate(perturbed):
                v = v.min(defects[i][0] + j*x.r)
                weight = norm(z[0, :, i])
                rv += weight*v
                terms.append((v, z[1:, :, i]))
                terms.append((weight*j, x.j[..., i]))
                if self.local:
                    gv += 2*twist*weight*(v + (radii[i]+x.r)*j)
                slopes.append(weight*j)
            return rv, gv + tangent_sum(terms) + hypot(slopes)*x.g

        # Taylor expand the unrotated stored grid on the input ball.
        local = channel_remainder(curve*x.r**2/2, curve*x.r*x.g + cubic*speed*x.r**2/2, len(radii))
        kind = "local_silu" if self.local else "world_silu"
        return out.connect((x,), pullback, local, kind, injection)
