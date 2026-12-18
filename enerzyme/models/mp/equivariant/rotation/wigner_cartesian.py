"""Low-degree real Wigner matrices as Cartesian polynomials on SO(3)."""

import torch
from torch import nn
from torch.nn import functional as F

from ..cg import wigner_3j


def _coupling(degree):
    # Precontract both CG factors once. The remaining edge-dependent part
    # is the outer product of vec(R) with vec(D^{degree-1}(R)).
    cg = wigner_3j(1, degree - 1, degree, dtype=torch.float64, device="cpu")
    kernel = torch.einsum("abm,cdn->acbdmn", cg, cg) * (2 * degree + 1)
    return kernel.reshape(9 * (2 * degree - 1) ** 2, (2 * degree + 1) ** 2)


def _orthogonal_frame(frame):
    """Recover JD's rotation without Euler factorization, including clamped displacements.

    Use the same chart change as JD. The normalized y column and the first
    row of the inverse YX rotation determine a basis in the transverse plane.
    Normalizing the two projected entries gives cos(gamma), sin(gamma).
    """
    swap = frame[:, 1:2, 1:2].abs() > 0.95

    def chart(matrix):
        x, y, z = matrix.unbind(1)
        return torch.where(swap, torch.stack((y, x, -z), dim=1), matrix)

    rotated = chart(frame)
    x, y, z = F.normalize(rotated[:, :, 1], dim=-1).clamp(-1, 1).unbind(-1)
    # Match the JD azimuth rounding before the transverse projection. Tiny
    # displacements can yield anisotropic frames with near-zero projections,
    # for which independently rounded direction cosines change the result.
    azimuth = torch.atan2(x, z)
    ca, sa = azimuth.cos(), azimuth.sin()
    sb = (1. - y.square()).clamp_min(torch.finfo(frame.dtype).tiny).sqrt()
    axis = torch.stack((sa * sb, y, ca * sb), dim=-1)
    a = torch.stack((ca, torch.zeros_like(x), -sa), dim=-1)
    b = torch.linalg.cross(a, axis)
    pair = ca[:, None] * rotated[:, 0, ::2] - sa[:, None] * rotated[:, 2, ::2]
    # atan2(±0, -0) has cosine -1. Keep the signed-zero convention when
    # the transverse projection vanishes.
    u, v = pair.split(1, dim=-1)
    length = torch.hypot(u, v)
    scale = torch.where(length == 0, 1., length)
    c = torch.where(length == 0, torch.copysign(torch.ones_like(u), u), u) / scale
    s = v / scale
    return chart(torch.stack((c * a - s * b, axis, s * a + c * b), dim=-1))


class CartesianWigner(nn.Module):
    """Project an orthogonal frame through degree three in the real e3nn basis.

    Only tangent derivatives on SO(3) agree with JD for a raw polynomial.
    Use `from_edge_frame` for generated edge frames and keep external frames
    on their existing backend.
    """

    def __init__(self, lmax):
        super().__init__()
        if not 1 <= lmax <= 3:
            raise ValueError("CartesianWigner requires 1 <= lmax <= 3")
        self.lmax = lmax
        for degree in range(2, lmax + 1):
            self.register_buffer(f"kernel_{degree}", _coupling(degree), persistent=False)

    def forward(self, rotation):
        edges = rotation.shape[0]
        blocks = [rotation.new_ones(edges, 1, 1), rotation]
        flat = rotation.flatten(1).unsqueeze(2)
        for degree in range(2, self.lmax + 1):
            features = flat * blocks[-1].flatten(1).unsqueeze(1)
            kernel = getattr(self, f"kernel_{degree}").to(rotation)
            block = features.flatten(1) @ kernel
            width = 2 * degree + 1
            blocks.append(block.reshape(edges, width, width))
        size = (self.lmax + 1) ** 2
        rows = [F.pad(block, (degree ** 2, size - (degree + 1) ** 2))
                for degree, block in enumerate(blocks)]
        return torch.cat(rows, dim=1)

    def from_edge_frame(self, frame):
        return self(_orthogonal_frame(frame))
