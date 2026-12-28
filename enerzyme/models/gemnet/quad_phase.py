"""Unsigned GemNet dihedral Fourier factors and their coordinate derivative."""
import torch

from ..mp.nn.guards import recompute_vjp
from ..mp.ops.triton_support import LAUNCH_ERRORS, requires_tensor_path, resolve_neg, toolchain_unavailable
from ..mp.quadruplets import angle_between

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def _torch_phase(left, right, c, d, order):
    valid = (c[:, :, None] >= 0) & (d[:, None, :] >= 0) & (c[:, :, None] != d[:, None, :])
    phi = angle_between(left[:, :, None], right[:, None, :])
    modes = [torch.sin(m * phi) for m in range(order - 1, 0, -1)]
    modes += [torch.ones_like(phi)] + [torch.cos(m * phi) for m in range(1, order)]
    return torch.stack(modes, dim=2) * valid.unsqueeze(2)


if triton is not None:
    @triton.jit(do_not_specialize=["L", "R"])
    def _phase_kernel(LEFT, RIGHT, C, D, PHASE, GRAD, DL, DR,
                      L, R, ORDER: tl.constexpr,
                      BL: tl.constexpr, BR: tl.constexpr, BACKWARD: tl.constexpr):
        # Each program handles disjoint pairs of neighbors at one central bond.
        bond = tl.program_id(0).to(tl.int64)
        i = tl.program_id(1) * BL + tl.arange(0, BL)
        j = tl.program_id(2) * BR + tl.arange(0, BR)
        ix, jx = bond * L + i, bond * R + j
        a = tl.load(C + ix, i < L, -1)
        b = tl.load(D + jx, j < R, -1)
        active = (a[:, None] >= 0) & (b[None, :] >= 0) & (a[:, None] != b[None, :])
        lx = tl.load(LEFT + ix * 3, i < L, 0.)[:, None]
        ly = tl.load(LEFT + ix * 3 + 1, i < L, 0.)[:, None]
        lz = tl.load(LEFT + ix * 3 + 2, i < L, 0.)[:, None]
        rx = tl.load(RIGHT + jx * 3, j < R, 0.)[None, :]
        ry = tl.load(RIGHT + jx * 3 + 1, j < R, 0.)[None, :]
        rz = tl.load(RIGHT + jx * 3 + 2, j < R, 0.)[None, :]
        # Match ATen's CUDA cross product even when nearly parallel vectors
        # make fused and separately rounded products straddle the norm floor.
        nx = tl.fma(ly, rz, -(lz * ry))
        ny = tl.fma(lz, rx, -(lx * rz))
        nz = tl.fma(lx, ry, -(ly * rx))
        norm = tl.sqrt(nx * nx + ny * ny + nz * nz)
        # The force at a zero projection is proportional to 1/eps. Avoid
        # rounding this constant to float32 on a double-precision trajectory.
        eps = tl.full((1, 1), 1e-9, norm.dtype)
        sine = tl.maximum(norm, eps)
        cosine = lx * rx + ly * ry + lz * rz
        denom = sine * sine + cosine * cosine
        magnitude = tl.sqrt(denom)
        # sin/cos of atan2(sine, cosine) seed every Fourier mode. Reuse the
        # same recurrence for the value and its angular derivative.
        s1, c1 = sine / magnitude, cosine / magnitude
        sm, cm = s1, c1
        zero_mode = (ix[:, None] * (2 * ORDER - 1) + ORDER - 1) * R + j[None, :]
        in_bounds = (i[:, None] < L) & (j[None, :] < R)
        if not BACKWARD:
            tl.store(PHASE + zero_mode, active, in_bounds)
        else:
            dphi = tl.full((BL, BR), 0., cosine.dtype)
        for mode in tl.static_range(1, ORDER):
            if BACKWARD:
                gs = tl.load(GRAD + zero_mode - mode * R, active, 0.)
                gc = tl.load(GRAD + zero_mode + mode * R, active, 0.)
                dphi += mode * (gs * cm - gc * sm)
            else:
                tl.store(PHASE + zero_mode - mode * R, tl.where(active, sm, 0.), in_bounds)
                tl.store(PHASE + zero_mode + mode * R, tl.where(active, cm, 0.), in_bounds)
            sm, cm = sm * c1 + cm * s1, cm * c1 - sm * s1
        if BACKWARD:
            # d atan2(max(||n||, eps), dot), including the subgradient
            # of maximum at equality and the zero gradient of norm at zero.
            gdot = -dphi * sine / denom
            gnorm = dphi * cosine / denom
            gn = tl.where(norm >= eps, gnorm / tl.maximum(norm, eps), 0.)
            gn = tl.where(norm == eps, 0.5 * gn, gn)
            gx, gy, gz = nx * gn, ny * gn, nz * gn
            tl.atomic_add(DL + ix * 3, tl.sum(gdot * rx + ry * gz - rz * gy, 1), i < L, sem="relaxed")
            tl.atomic_add(DL + ix * 3 + 1, tl.sum(gdot * ry + rz * gx - rx * gz, 1), i < L, sem="relaxed")
            tl.atomic_add(DL + ix * 3 + 2, tl.sum(gdot * rz + rx * gy - ry * gx, 1), i < L, sem="relaxed")
            tl.atomic_add(DR + jx * 3, tl.sum(gdot * lx + gy * lz - gz * ly, 0), j < R, sem="relaxed")
            tl.atomic_add(DR + jx * 3 + 1, tl.sum(gdot * ly + gz * lx - gx * lz, 0), j < R, sem="relaxed")
            tl.atomic_add(DR + jx * 3 + 2, tl.sum(gdot * lz + gx * ly - gy * lx, 0), j < R, sem="relaxed")


def _launch(left, right, c, d, order, phase, grad, dl, dr, backward):
    bonds, l, _ = left.shape
    r = right.size(1)
    grid = (bonds, triton.cdiv(l, 8), triton.cdiv(r, 32))
    with torch.cuda.device(left.device):
        _phase_kernel[grid](left, right, c, d, phase, grad, dl, dr, l, r, order, 8, 32, backward,
                            enable_fp_fusion=False)


_unavailable = set()


class _DihedralPhase(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, c, d, order):
        ctx.save_for_backward(left, right, c, d)
        ctx.order = order
        result = left.new_empty(left.size(0), left.size(1), 2 * order - 1, right.size(1))
        _launch(left, right, c, d, order, result, result, left, right, False)
        return result

    @staticmethod
    def backward(ctx, grad):
        left, right, c, d = ctx.saved_tensors
        higher = torch.is_grad_enabled()
        if (not higher and not requires_tensor_path(left, right, c, d, grad)
                and (left.device, left.dtype) not in _unavailable):
            try:
                left, right, c, d, grad = resolve_neg(left, right, c, d, grad, contiguous=True)
                dl = torch.zeros_like(left)
                dr = torch.zeros_like(right)
                _launch(left, right, c, d, ctx.order, grad, grad, dl, dr, True)
                return dl, dr, None, None, None
            except LAUNCH_ERRORS as exc:
                if not toolchain_unavailable(exc):
                    raise
                _unavailable.add((left.device, left.dtype))

        def phase(x, y):
            return (_torch_phase(x, y, c, d, ctx.order),)

        dl, dr = recompute_vjp(phase, (left, right), (grad,))
        return dl, dr, None, None, None


def dihedral_phase(left, right, c, d, order):
    if (triton is not None and left.is_cuda and left.dtype in (torch.float32, torch.float64)
            and 1 < order <= 8 and not torch.are_deterministic_algorithms_enabled()
            and (left.device, left.dtype) not in _unavailable and not requires_tensor_path(left, right, c, d)):
        try:
            # Keep materialization in the autograd graph for force training.
            return _DihedralPhase.apply(*resolve_neg(left, right, c, d, contiguous=True), order)
        except LAUNCH_ERRORS as exc:
            if not toolchain_unavailable(exc):
                raise
            _unavailable.add((left.device, left.dtype))
    return _torch_phase(left, right, c, d, order)
