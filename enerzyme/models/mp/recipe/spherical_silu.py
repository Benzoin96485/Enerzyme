"""Uniform rotation defects of stored degree-two spherical SiLU subgraphs.

Optional interval backend. All operations on the stored entries are in
real arithmetic. The input ball is a premise, never estimated from samples.
"""

from math import inf, isfinite, isqrt, nextafter

from flint import arb, arb_mat, ctx

from .spherical_moments import comparison


def _up(x):
    """Enclose the positive endpoint even on conversion to binary64."""
    top = x.abs_upper()
    y = float(top)
    if arb(y) < top:
        y = nextafter(y, inf)
    if not isfinite(y):
        raise ValueError("No finite binary64 upper bound for this sphere radius.")
    return y


def _latitudes(n, m):
    for i in range(n):
        beta = arb(2 * i + 1) / (2 * n)
        s, y = beta.sin_pi(), beta.cos_pi()
        w = 2 * s * sum((k * beta).sin_pi() / k for k in range(1, n, 2)) / (n * m)
        for j in range(m):
            alpha = arb(2 * j) / m
            yield s * alpha.sin_pi(), y, s * alpha.cos_pi(), w


def _lebedev():
    # Use the stored file only for the ordering of the 26 ideal directions.
    # The orbits have one, two or three nonzero coordinates of equal modulus.
    from ..equivariant.s2.lebedev import load_lebedev_rule

    points, _ = load_lebedev_rule(7)
    signs = [tuple(int(v > .25) - int(v < -.25) for v in row) for row in points]
    if len(set(signs)) != 26 or (0, 0, 0) in signs:
        raise ValueError("Unrecognized 26-point Lebedev ordering.")
    weights = [None, arb(1) / 21, arb(4) / 105, arb(9) / 280]
    for row in signs:
        k = sum(map(abs, row))
        x, y, z = (v / arb(k).sqrt() for v in row)
        yield x, y, z, weights[k]


def _measured_rule(grid):
    return grid["family"] == "lebedev" and grid["points"] != 26


def _reference(grid, normalization, local):
    """Analytic rows and dual columns, including any signed weights."""
    if grid["family"] == "lebedev":
        points = comparison(grid["points"]).nodes if _measured_rule(grid) else _lebedev()
        factors = [arb(1)]*3 if normalization == "norm" else [arb(i).sqrt() for i in (1, 3, 5)]
        dual = (3, 9, 15)
    else:
        points = _latitudes(*grid["resolution"])
        if normalization == "component":
            factors = [arb(1)] * 3
            dual = (3, 9, 15)
        else:
            factors = [(3 * arb(i) / (4 * arb.pi())).sqrt() for i in (1, 3, 5)]
            dual = [4 * arb.pi()] * 3
    order = [0, 2, 6, 3, 7, 1, 5, 8, 4] if local else range(9)
    u = 1 / arb(3).sqrt()
    for x, y, z, weight in points:
        if not _measured_rule(grid) and not weight > 0:
            raise ValueError("Expected positive degree-two quadrature weights.")
        base = (u, x*u, y*u, z*u, x*z, x*y, (3*y*y - 1)*u/2, y*z, (z*z - x*x)/2)
        row = [base[i] * factors[isqrt(i)] for i in order]
        col = [r * weight * dual[isqrt(i)] for r, i in zip(row, order, strict=True)]
        yield row, col


def _dual_norm(normalization):
    # Supremum of the degree-scaled row, before quadrature weights.
    return arb(105 if normalization == "norm" else 459).sqrt()


def _tables(sampling, projection, grid, normalization, local):
    # s: maximum row norm. a and p: synthesis and analysis norms for
    # weighted L2, from the diagonal ideal Gram matrix (exact through 4).
    if grid["family"] == "lebedev" and normalization != "norm":
        s, a, p = arb(3).sqrt(), 1 / arb(3).sqrt(), 5 * arb(3).sqrt()
    elif normalization in ("component", "norm"):
        s, a, p = arb(1), 1 / arb(3).sqrt(), arb(15).sqrt()
    else:
        p = (4 * arb.pi()).sqrt()
        s, a = 3 / p, 1 / p
    if _measured_rule(grid):
        # Use the probability measure |w|/tau for discrete L2. Compared
        # with the ideal Gram form, the squared response of a unit vector
        # has degree at most four. Replacing w by |w| costs twice the
        # negative mass. The analysis operator carries an extra tau.
        rule = comparison(grid["points"])
        h, tau = _dual_norm(normalization), rule.mass
        err = rule.residuals[4] + 2*rule.negative
        a = s.min(((a*a + err*s*s)/tau).sqrt())
        p = (tau*h).min((tau*(p*p + err*h*h)).sqrt())

    def distance(exact, stored):
        return sum((v - arb(w)).abs_upper() ** 2 for v, w in zip(exact, stored, strict=True)).sqrt().upper()

    ds = dp = arb(0)
    reference = _reference(grid, normalization, local)
    for (row, col), sr, pc in zip(reference, sampling.tolist(), projection.T.tolist(), strict=True):
        ds = max(ds, distance(row, sr))
        dp += distance(col, pc)
    return s, a, p, ds, dp


def _linear_gain(weight):
    # ||W||_2^8 <= ||(W^T W)^4||_inf. Form the smaller Gram matrix.
    w = arb_mat(weight.detach().tolist())
    if w.nrows() > w.ncols():
        w = w.transpose()
    gram = w * w.transpose()
    square = gram * gram
    fourth = square * square
    rows = fourth.tolist()
    norm = max(sum(v.abs_upper() for v in row).upper() for row in rows)
    return norm.sqrt().sqrt().sqrt().upper()


def _tail(b, d):
    """Degree max(1,2d) comparators for SiLU and its first derivative."""
    # The even part is a sum of 2z^2/(a^2+z^2), a=(2j+1)pi. Bound
    # Taylor remainders and Chebyshev tails independently. Regroup equal
    # Chebyshev modes before truncating the derivative (see the guide).
    q = (b / ((arb.pi()**2 + b*b).sqrt() + arb.pi()))**2
    power = (b / arb.pi())**(2*d)
    r0 = b*b*power/4
    r1 = (2*d + 2)*b*power/4
    if q < 1:
        t = 1 - q
        r0 = r0.min(b*b*q**d/(8*t))
        r1 = r1.min(b*q**d/2 * ((d+1)/t + q/t**2))
    # The linear comparator z/2 is valid at every supported resolution.
    return r0.min(b/2), r1.min(arb(7)/8)


def _quadratic_alias(site, normalization):
    """Bound the ideal bilinear defect. None means no degree-two comparison."""
    if site["exact_through"] >= 6:
        return arb(0)
    if site["frame"] == "sphere" and site["grid"]["family"] == "equiangular":
        n, m = site["grid"]["resolution"]
        if n == 6 and m >= 7:
            # Only the three degree-two legs can reach degree six. The
            # y^6 moment misses by 1/1120. The norm of its coefficient
            # tensor follows from the addition theorem (see the guide).
            scale = arb(1) if normalization == "component" else (15 / (4*arb.pi())).sqrt()
            return 2*15*scale*(arb(231)/128).sqrt()/1120
    return None


def _single_channel(site, normalization, r, b, a, p):
    d = (site["exact_through"] - 2) // 4
    v, j = _tail(b, d)
    degree = max(1, 2*d)
    value = (arb(0), 2*p*v, degree)
    jacobian = (arb(0), 2*p*a*j, degree)
    alias = _quadratic_alias(site, normalization)
    if alias is not None and b > 0:
        # For each norm independently compare against z/2+c*z^2.
        # Both secant slopes decrease with |z|. Center their ranges.
        t = (b/2).tanh()
        low = t/(2*b)
        slope = low + (1-t*t)/4
        other = (alias*r*r*(arb(1)/4 + low)/2, p*a*r*b*(arb(1)/4 - low), 2)
        if sum(other[:2]).upper() < value[1].upper():
            value = other
        other = (alias*r*(arb(1)/2 + slope)/2, p*a*b*(arb(1)/2 - slope), 2)
        if sum(other[:2]).upper() < jacobian[1].upper():
            jacobian = other
    return value, jacobian


def _derivatives(chain, b, gated):
    """Upper bounds on the first three pointwise derivatives on ||z|| <= b."""
    if gated:
        # x * SiLU(y), with disjoint halves. The first derivative is a
        # single row per independent channel pair.
        lip = (arb(11)/8).min((1 + b)/2)
        return b*lip, lip + b/2, arb(3)/2 + 9*b/8
    first, second, third = arb(1), arb(0), arb(0)
    for gain in chain:
        if gain is None:  # SiLU
            lip = (arb(11)/8).min((1 + b)/2)
            third = lip*third + 3*first*second/2 + 9*first**3/8
            second = lip*second + first**2/2
            first *= lip
            b *= lip.min(arb(1))
        else:
            b, first, second, third = (v * gain for v in (b, first, second, third))
    return first, second, third


def _pointwise(values, key, weights):
    """Read the actual dependencies, including the two arms of a split gate."""
    root, = values[key]["inputs"]

    def op(k):
        return values[k]["operation"]

    if op(root) == "mul":
        x, y = values[root]["inputs"]
        if op(x) == "silu":
            x, y = y, x
        if op(y) == "silu":
            z, = values[y]["inputs"]
            a, b = values[x], values[z]
            if (x != z and op(x) == op(z) == "split" and a["location"] == b["location"]
                    and a["inputs"] == b["inputs"] and op(a["inputs"][0]) == "s2_grid"):
                return "channel_pair", []
        raise ValueError("Expected a SiLU gate on disjoint halves of one sampled input.")
    chain = []
    while op(root) in ("silu", "linear_no_bias"):
        if op(root) == "silu":
            chain.append(None)
        else:
            weight = weights.get(root.rsplit(".", 1)[-1])
            if weight is None:
                raise ValueError(f"Missing bias-free channel map for {root}.")
            chain.append(weight)
        root, = values[root]["inputs"]
    if None not in chain:
        raise ValueError("No supported SiLU path.")
    inputs = values[root]["inputs"] if op(root) == "concat" else [root]
    if (not all(op(k) == "s2_grid" for k in inputs)
            or len({values[k]["inputs"][0] for k in inputs}) != len(inputs)):
        raise ValueError("Expected sampling of distinct coefficient inputs before the pointwise chain.")
    return ("channel" if len(chain) == 1 else "joint"), chain[::-1]


def _terms(site, normalization, scales, r, scope, chain):
    """Keep Arb endpoints and reuse checked table errors across input channels."""
    s, a, p, ds, dp = scales
    b = s*r
    limit = site["exact_through"]
    gated = scope == "channel_pair"
    if scope == "channel":
        (alias_v, rem_v, dv), (alias_j, rem_j, dj) = _single_channel(site, normalization, r, b, a, p)
    else:
        # Taylor polynomials of the *whole* channel map at the origin.
        # Keep the linear comparator as a fallback on large input balls.
        first, second, third = _derivatives(chain, b, gated)
        dv = dj = 2 if limit >= 6 else 1
        v, j = second*b/2, second*b
        if dv == 2:
            v, j = v.min(third*b*b/6), j.min(third*b*b/2)
            if gated:
                # x*(SiLU(y)-y/2) has norm <= ||(x,y)||^3/8.
                v = v.min(b*b/8).min(b/4)
                j = j.min(b*b/2)
        alias_v = alias_j = arb(0)
        rem_v, rem_j = 2*p*a*r*v.min(first), 2*p*a*j.min(first)
        if gated and limit >= 8:
            # Multiplication by the other half adds one polynomial
            # degree. For each channel pair the two derivative errors
            # form one row, with coefficients delta(y) and x*delta'(y).
            d = (limit - 4) // 4
            v, j = _tail(b, d)
            gate_v = 2*p*a*r*v
            gate_j = 2*p*a*(v*v + b*b*j*j).sqrt()
            if gate_v.upper() < rem_v.upper():
                rem_v, dv = gate_v, 2*d + 1
            if gate_j.upper() < rem_j.upper():
                rem_j, dj = gate_j, 2*d + 1
    # Perturb the outer table, activation argument and inner table. All
    # interpolated arguments fit inside the enlarged ball.
    lip, h, _ = _derivatives(chain, (s + ds)*r, gated)
    gain = lip.min(arb(1)) if scope == "channel" else lip
    table_v = 2*r*(dp*gain*(s + ds) + p*lip*ds)
    table_j = 2*(dp*lip*(s + ds) + p*ds*(lip + a*h*r))
    return (alias_v, rem_v, table_v, dv), (alias_j, rem_j, table_j, dj)


def _bands(rule, norms, maximum):
    """Charge each harmonic band against the best lower-degree remainder.

    The constant moment rescales an equivariant integral and cancels.
    For degrees above 2k, subtract any projected polynomial of degree
    at most 2k. Parseval bounds this part of the true integrand by its
    approximation error. Split the prefix wherever this saves most.
    """
    tails = [maximum.upper()]
    errors, sizes = [arb(0)], [arb(0)]
    for end in range(1, rule.degree//2 + 1):
        square = arb(0)
        best = None
        for start in range(end-1, -1, -1):
            square += rule.squares[2*start+1] + rule.squares[2*start+2]
            size = square.sqrt().upper()
            cost = (errors[start] + size*tails[start]).upper()
            if best is None or cost < best:
                best = cost
        errors.append(best)
        sizes.append(size)
        tails.append(min(tails[-1], norms.get(end, maximum).upper()))
    return errors, sizes


def _measured_alias(rule, candidates, normalization, scales, r, scope, chain):
    """Compare one polynomial at a time with its equivariant integral."""
    s, a, p = scales[:3]
    lip = _derivatives(chain, s*r, scope == "channel_pair")[0]
    h = _dual_norm(normalization)
    # Continuous synthesis in probability L2 for both normalizations.
    # A uniform single-channel error already bounds a probability norm.
    continuous = 1/arb(3).sqrt()
    for i, terms in enumerate(zip(*candidates, strict=True)):
        factor = continuous/a
        if not i and scope == "channel":
            factor = factor.max(arb(1))
        norms = {}
        for _, rem, _, d in terms:
            if 2*d+2 > rule.degree:
                raise ValueError("Insufficient angular moments for this comparator.")
            error = (rem*factor/(2*p)).upper()
            norms[d+1] = min(norms.get(d+1, error), error)
        errors, sizes = _bands(rule, norms, lip*continuous*(1 if i else r))
        choices = []
        for alias, rem, table, d in terms:
            # Add the polynomial's own error once over the entire prefix.
            # Other bands already refer to the true map or its tangent.
            cost = 2*h*(errors[d+1] + sizes[d+1]*rem*factor/(2*p))
            choices.append((alias+cost, rem, table, d))
        yield min(choices, key=lambda t: sum(t[:3]).upper())


def _bound(site, sampling, projection, normalization, radius, scope, chain):
    local = site["frame"] == "local"
    scales = _tables(sampling, projection, site["grid"], normalization, local)
    ds, dp = scales[-2:]
    r = arb(radius)
    rule = comparison(site["grid"]["points"]) if _measured_rule(site["grid"]) else None
    if rule:
        # A higher polynomial degree can cost more aliasing than it saves
        # in the nonlinear remainder. Optimize the two inequalities separately.
        candidates = [_terms(dict(site, exact_through=d), normalization, scales, r, scope, chain)
                      for d in range(4, rule.degree+1, 2)]
        v, j = _measured_alias(rule, candidates, normalization, scales, r, scope, chain)
    else:
        v, j = _terms(site, normalization, scales, r, scope, chain)
    alias_v, rem_v, table_v, dv = v
    alias_j, rem_j, table_j, dj = j
    value, jac = alias_v + rem_v + table_v, alias_j + rem_j + table_j
    result = dict(status="bounded", group=site["group"], scope=scope, radius=radius,
                  sampling_dtype=str(sampling.dtype), projection_dtype=str(projection.dtype),
                  linear_gains=[_up(g) for g in chain if g is not None],
                  value_degree=dv, jacobian_degree=dj, sampling_error=_up(ds), projection_error=_up(dp),
                  alias_value=_up(alias_v), alias_jacobian=_up(alias_j),
                  remainder_value=_up(rem_v), remainder_jacobian=_up(rem_j),
                  table_value=_up(table_v), table_jacobian=_up(table_j),
                  value_bound=_up(value), jacobian_bound=_up(jac))
    if rule:
        result["moments"] = dict(reference=rule.reference, degree=rule.degree, residual=_up(rule.residuals[-1]),
                                 value_residual=_up(rule.residuals[2*dv+2]),
                                 jacobian_residual=_up(rule.residuals[2*dj+2]),
                                 total_variation=_up(rule.mass), negative_mass=_up(rule.negative))
    if local:
        # Integrate the Jacobian comparator from zero: ||F-G|| <= R jac/2.
        # Both generators have norm M=2. This is per radian of gauge change.
        result["twist_bound"] = _up(2*r*jac)
    return result


def _witness(site, normalization, sampling, projection, radius, scope, chain):
    """Test a single admissible input. The upstream graph need not produce it."""
    local = site["frame"] == "local"
    pairs = ((3, 5), (4, 6), (7, 8)) if local else ((1, 3), (5, 7), (4, 8))
    # A y-axis rotation and its second harmonic in the real tesseral basis.
    action = arb_mat(9, 9)
    for i in range(9):
        action[i, i] = arb(1)
    for (i, j), c, s in zip(pairs, (15, 15, -7), (20, 20, 24), strict=True):
        action[i, i] = action[j, j] = arb(c)/25
        action[i, j], action[j, i] = arb(s)/25, -arb(s)/25
    # Squared norm 20/64 per active column, with at most two columns.
    seed = [1, 2, 0, 1, 2, -1, 1, -2, 2]
    size = min(radius, 1.)
    x = arb_mat([[arb(i)*arb(size)/8] for i in seed])
    maps = [None if w is None else arb_mat(w.detach().tolist()).transpose() for w in chain]

    def apply(a):
        if scope == "channel_pair":
            # Same first column in each half. All other columns are zero.
            return arb_mat(a.nrows(), 1, [t*t/(1+(-t).exp()) for t in a.entries()])
        sparse = True
        for w in maps:
            if w is None:
                a = arb_mat(a.nrows(), a.ncols(), [t/(1+(-t).exp()) for t in a.entries()])
            elif sparse:
                a = a * arb_mat([[w[0, j] for j in range(w.ncols())]])
                sparse = False
            else:
                a = a*w
        return a

    def lower(s, p):
        diff = p*apply(s*(action*x)) - action*(p*apply(s*x))
        lo = sum(t.abs_lower()**2 for t in diff.entries()).sqrt().lower()
        value = float(lo)
        return nextafter(value, 0.) if arb(value) > lo else value

    stored = lower(arb_mat(sampling.detach().tolist()), arb_mat(projection.detach().tolist()))
    rows, cols = zip(*_reference(site["grid"], normalization, local), strict=True)
    reference = lower(arb_mat(list(rows)), arb_mat(list(cols)).transpose())
    label = "reference_lower" if _measured_rule(site["grid"]) else "ideal_lower"
    return dict(status="local_counterexample" if stored > 0 else "inconclusive",
                input_numerators=seed, input_scale=size, input_divisor=8, cos_sin=[3, 4, 5],
                columns="first_per_half" if scope == "channel_pair" else "first",
                stored_lower=stored, **{label: reference})


def silu_bound(site, values, key, sphere, tables, weights, radius):
    """Bound a checked site. Reject unsupported paths without changing categorical checks."""
    grid = site["grid"]
    if sphere.lmax != 2 or site["projection_band"] != 2:
        raise ValueError("SiLU bounds require degree two and all orders on the sampled sphere.")
    normalization = values[key]["literal"].get("normalization")
    if grid["family"] == "lebedev":
        if site["frame"] != "sphere" or normalization not in (None, "component", "norm"):
            raise ValueError("Expected a world Lebedev rule with component or norm harmonics.")
    elif grid["family"] != "equiangular" or normalization not in ("component", "integral"):
        raise ValueError("Unsupported spherical table normalization.")
    if tables is None:
        raise ValueError("Missing checked synthesis and projection matrices.")
    with ctx.workprec(max(128, ctx.prec)):
        scope, chain = _pointwise(values, key, weights)
        gains = [None if w is None else _linear_gain(w) for w in chain]
        result = _bound(site, *tables, normalization, radius, scope, gains)
        if radius > 0:
            result["witness"] = _witness(site, normalization, *tables, radius, scope, chain)
        return result
