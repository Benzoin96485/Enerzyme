"""Local Wigner defects relative to a proper, exactly aligned frame.

Constants are the actual floating point tables, interpreted as dyadics.
Assume a smooth signed chart, fixed rolls, and the built-in input guards.
All derivative bounds use a unit change of the input vector. See the
symmetry guide for the comparison rotation and the storage error proof.
"""

from fractions import Fraction
from itertools import product
from math import inf, isfinite, isqrt, nextafter

import torch

from .spherical_bounds import _SCALE, _generators, _integers


def _up(x):
    try:
        value = float(x)
    except OverflowError as error:
        raise ValueError("Wigner bound exceeds binary64 range.") from error
    if value < x:
        value = nextafter(value, inf)
    if not isfinite(value):
        raise ValueError("Wigner bound exceeds binary64 range.")
    return value


def _root(x):
    """Upper endpoint of a square root with 96 fractional bits."""
    k = isqrt(x.numerator * _SCALE**2 // x.denominator)
    return Fraction(k + (k*k*x.denominator < x.numerator * _SCALE**2), _SCALE)


def _constant(x, shape):
    if (not isinstance(x, torch.Tensor) or x.shape != shape or x.is_meta or x.requires_grad
            or x.dtype not in (torch.float32, torch.float64) or not torch.isfinite(x).all()):
        raise ValueError(f"Expected a finite, fixed FP32 or FP64 table of shape {shape}.")
    return x.detach().cpu()


def _cg_error(table, ell):
    """Distance of sqrt(n) C to an isometric highest-spin intertwiner."""
    n = 2 * ell + 1
    shape = (3, n - 2, n)
    rows, denominator = _integers(_constant(table, shape).reshape(-1, n))
    data = [x for row in rows for x in row]
    norm2 = Fraction(sum(x*x for x in data), denominator**2)
    # The diagonal SO(3) action on all three legs identifies duals
    # using the orthogonal metric. The first nonzero Casimir is 2.
    offsets = (1, (ell-1)**2, ell**2)
    strides = (n*(n-2), n, 1)
    squares = 0
    for axis in _generators(ell, None):
        for k, indices in enumerate(product(*map(range, shape))):
            center = error = 0
            for i, offset, stride in zip(indices, offsets, strides, strict=True):
                for j, factor, uncertainty in axis[i + offset]:
                    item = data[k + (j - i - offset)*stride]
                    center += factor * item
                    error += uncertainty * abs(item)
            squares += (abs(center) + error)**2
    residual = _root(Fraction(n*squares, 2*(_SCALE*denominator)**2))
    # Haar projection is a scalar times an isometry. The change of
    # scale costs at most residual / sqrt(n) + abs(norm2 - 1).
    error = 2*residual + abs(norm2 - 1)
    if error >= 1:
        raise ValueError(f"Cannot isolate a nonzero degree-{ell} CG intertwiner.")
    return error


def _jd_error(table, ell):
    """Frobenius enclosure of the chart involution through degree two."""
    n = 2 * ell + 1
    entries = _constant(table, (n, n)).tolist()
    target = [[0] * n for _ in range(n)]
    if ell == 1:
        target = [[0, -1, 0], [-1, 0, 0], [0, 0, 1]]
    elif ell == 2:
        target[0][3] = target[3][0] = -1
        target[1][1] = 1
        target[2][2], target[4][4] = Fraction(-1, 2), Fraction(1, 2)
        target[2][4] = target[4][2] = -_root(Fraction(3, 4))
    else:
        raise ValueError("The JD comparison covers degrees one and two only.")
    squares = 0
    for i, j in product(range(n), repeat=2):
        radius = Fraction(1, _SCALE) if ell == 2 and {i, j} == {2, 4} else 0
        squares += (abs(Fraction(entries[i][j]) - target[i][j]) + radius)**2
    return _root(squares)


def _geometry(d, polar, jd):
    """Value gap, directional gap and the two speed bounds (times d)."""
    if polar:
        if d <= Fraction(1e-12):
            raise ValueError("Polar length must exceed the unit-direction clamp.")
        # x = normalize(u cross helper), z = x cross u.
        return 0, 0, 4, 4
    eps2 = Fraction(1, 10**14)
    delta = eps2 / d**2
    if 30*delta > 1:
        raise ValueError("Length too small to isolate the smooth alignment correction.")
    # M = (1-eta)U + eta I, U the exactly normalized quaternion.
    gap, tangent = 20*eps2, 2200*eps2
    speed = 79
    if jd:
        # Euler extraction on the selected (possibly swapped) chart is a
        # smooth retraction B. ||DB|| <= 24, ||D²B|| <= 600 on [M,U].
        gap, tangent = 24*gap, 24*tangent + 600*78*gap
        speed *= 24
    # A minimal additional roll-free correction sends Uu to the target.
    return gap + 30*delta, tangent + 14000*delta, speed, 78 + 11000*delta


def wigner_frame_bound(min_length, lmax, *, polar=False, coefficients=None, jd=None):
    """Compare each degree to the action of a common exactly aligned frame.

    Supply a mapping of stored unit-Frobenius three-j tensors indexed
    from 2 to lmax, or the JD tables for the quaternion Euler path.
    Coefficients default to the generated FP64 CG tables. Restricting
    rows and taking the unscaled adjoint are contractions. The result
    precedes inverse gains, radial weights and channel mixing.
    """
    if type(min_length) not in (int, float) or not 0 < min_length < inf:
        raise ValueError("Expected a positive finite minimum frame input length.")
    if type(lmax) is not int or not 0 <= lmax <= 6:
        raise ValueError("Expected a frame degree in 0..6.")
    if type(polar) is not bool or (jd is not None and (polar or coefficients is not None or not 1 <= lmax <= 2)):
        raise ValueError("JD requires a quaternion chart, no CG override and degree one or two.")
    if coefficients is None and jd is None:
        from ..equivariant.cg import wigner_3j

        coefficients = {ell: wigner_3j(1, ell-1, ell, dtype=torch.float64, device="cpu") for ell in range(2, lmax + 1)}
    d = Fraction(min_length)
    gap, tangent, speed, ideal_speed = _geometry(d, polar, jd is not None)
    blocks = []
    residual = Fraction(0)
    for ell in range(lmax + 1):
        local = Fraction(0)
        if jd is not None and ell:
            local = _jd_error(jd[ell], ell)
            residual = (1 + local)**3 - 1
        elif ell >= 2:
            local = _cg_error(coefficients[ell], ell)
            residual = (1 + residual)*(1 + local)**2 - 1
        # Differentiate the telescoping comparison of two tensor powers.
        geometric = ell*gap
        derivative = ell*(tangent + (ell-1)*gap*max(speed, ideal_speed))
        # In the JD product all three angular velocities together cost
        # at most 12 times the incoming frame speed.
        table_derivative = ell*residual*(12*79 if jd is not None else speed)
        blocks.append(dict(degree=ell, coefficient_error=_up(local),
                           geometry=_up(geometric), storage=_up(residual),
                           geometry_jacobian=_up(derivative/d), storage_jacobian=_up(table_derivative/d),
                           value_bound=_up(geometric + residual),
                           jacobian_bound=_up((derivative + table_derivative)/d),
                           ideal_speed=_up(ell*ideal_speed/d)))
    return dict(scope="aligned_wigner", chart="polar" if polar else "quaternion",
                lift="jd" if jd is not None else "cg", min_length=min_length, degrees=blocks,
                value_bound=max(b["value_bound"] for b in blocks),
                jacobian_bound=max(b["jacobian_bound"] for b in blocks))


def _with_inverse(bound, gains):
    """Compare a diagonal inverse gain to the midpoint scalar per degree."""
    scaled = []
    for row, gain in zip(bound["degrees"], gains, strict=True):
        a, b = min(gain), max(gain)
        radius = (b-a)/2
        peak = max(abs(a), abs(b))
        scaled.append(dict(degree=row["degree"], gain_min=float(a), gain_max=float(b), spread=_up(radius),
                           value_bound=_up(peak*Fraction(row["value_bound"]) + radius),
                           jacobian_bound=_up(peak*Fraction(row["jacobian_bound"]) +
                                              radius*Fraction(row["ideal_speed"]))))
    bound["inverse"] = dict(degrees=scaled, value_bound=max(r["value_bound"] for r in scaled),
                            jacobian_bound=max(r["jacobian_bound"] for r in scaled))


def _recursive_tables(layer, degree, order):
    """Inspect the actual CG buffers, projected rows and inverse gains."""
    from ..equivariant.rotation.wigner_cg import WignerD

    if (type(layer) is not WignerD or layer.wigner_type != "recursive"
            or (layer.lmax, layer.mmax) != (degree, order)):
        raise ValueError("Expected the recursive CG frame.")
    indices = [ell*(ell+1)+k for m in range(order+1) for k in ((m, -m) if m else (0,)) for ell in range(m, degree+1)]
    size = (degree+1)**2
    to_m = _constant(layer.wigner_index_to_m_array, (len(indices), size))
    if not torch.equal(to_m, torch.eye(size, dtype=to_m.dtype, device="cpu")[indices]):
        raise ValueError("Noncanonical recursive signed orders.")
    inverse = _constant(layer.wigner_inv_rescale, (1, size, len(indices)))[0]
    gains = []
    for ell in range(degree+1):
        columns = [i for i, j in enumerate(indices) if isqrt(j) == ell]
        matrix = inverse[ell**2:(ell+1)**2, columns]
        if not (matrix == matrix[0, :1]).all():
            raise ValueError("Expected a single inverse gain within each recursive degree.")
        gains.append([Fraction(float(matrix[0, 0]))])
    return {ell: getattr(layer, f"CG_{ell}") for ell in range(2, degree+1)}, gains


def _quaternion_tables(core, degree, dtype):
    """The named and inline variants store the post-inverse gain separately."""
    from ..equivariant.rotation.wigner_jd import _Jd
    from ..equivariant.rotation.wigner_quaternion import WignerDCalculator

    layer = getattr(core.embed, "rotation", None)
    if type(layer) is WignerDCalculator:
        gains = [layer.inv_rescale_full]
    else:
        layer = core.embed.wigner_calc
        gains = [block.module.so2_conv.inverse_gain for block in core.blocks]
    if type(layer) is not WignerDCalculator or layer.lmax != degree or layer.eps != 1e-7 or not gains:
        raise ValueError("Expected the built-in quaternion calculation and gains.")
    scale = [_constant(x, ((degree+1)**2,)) for x in gains]
    if any(not torch.equal(scale[0], x) for x in scale[1:]):
        raise ValueError("Different quaternion inverse gains require per-block analysis.")
    gains = [[Fraction(x) for x in scale[0][ell*ell:(ell+1)**2].tolist()] for ell in range(degree+1)]
    return layer, {ell: _Jd[ell].to(dtype=dtype) for ell in range(1, degree+1)}, gains


def model_frame_bounds(core, report, min_length):
    """Attach one local certificate to each family of shared frame sites."""
    from ..equivariant.cg import wigner_3j

    cases = {}
    for key, node in report.get("values", {}).items():
        if node["operation"] == "axial_linear":
            case = ("axial", int(node["port"]["irrep"][0]), None)
        elif "frame_backend" in node:
            sphere = report["graph"]["sphere"]
            case = (node["frame_backend"], sphere["lmax"], sphere["mmax"])
        else:
            continue
        cases.setdefault(case, []).append(key)
    if not cases:
        return []
    dtype = next((p.dtype for p in core.parameters() if p.is_floating_point()), None)
    results = []
    for (backend, degree, order), sites in cases.items():
        item = dict(backend=backend, sites=sites, degree=degree, order=order, input_dtype=str(dtype))
        results.append(item)
        try:
            if dtype not in (torch.float32, torch.float64):
                raise ValueError("Only FP32 and FP64 frame inputs are covered.")
            if backend in ("polar", "axial"):
                tables = {ell: wigner_3j(1, ell-1, ell, dtype=dtype, device="cpu") for ell in range(2, degree+1)}
                bound = wigner_frame_bound(min_length, degree, polar=backend == "polar", coefficients=tables)
                gains = [[Fraction(1)]]*(degree+1)
            elif backend == "recursive":
                layer = getattr(core.embed, "rotation", None) or getattr(core.embed, "wigner", None)
                tables, gains = _recursive_tables(layer, degree, order)
                bound = wigner_frame_bound(min_length, degree, coefficients=tables,
                                           polar=layer.rotation_type == "polar")
            elif backend == "quaternion":
                if degree not in (1, 2):
                    raise ValueError("Quaternion JD comparison requires degree one or two.")
                layer, tables, gains = _quaternion_tables(core, degree, dtype)
                bound = wigner_frame_bound(min_length, degree, jd=tables)
            else:
                raise ValueError("Only the polar, recursive and quaternion charts are covered.")
            _with_inverse(bound, gains)
            item.update(status="bounded", **bound)
            if backend == "quaternion" and degree == 2:
                # A separate conditional result, never a claim about dispatch.
                cg = wigner_frame_bound(min_length, degree, coefficients={2: layer._quadrupole_cg.float()})
                _with_inverse(cg, gains)
                item["compiled_fp32_training_cg"] = cg
        except (ValueError, TypeError, AttributeError, IndexError, KeyError) as error:
            item.clear()
            item.update(backend=backend, sites=sites, status="unsupported", reason=str(error))
    return results
