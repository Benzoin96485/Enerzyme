"""Channel probes, Gram features and diagonal calibration of moment descriptors."""

import torch
from torch import Tensor, nn


# A geometric column this small on the calibration set has no magnitude to
# match to the embedding. Leave its scale at 1 instead of dividing by it.
CALIBRATION_RMS_FLOOR = 1.0e-12


def _orthonormal_columns(width: int, rank: int) -> Tensor:
    gaussian = torch.randn(width, rank, dtype=torch.float64)
    orthogonal, triangular = torch.linalg.qr(gaussian, mode="reduced")
    sign = torch.where(
        torch.diagonal(triangular) < 0,
        torch.tensor(-1.0, dtype=orthogonal.dtype),
        torch.tensor(1.0, dtype=orthogonal.dtype),
    )
    return (orthogonal * sign.unsqueeze(0)).to(dtype=torch.get_default_dtype())


def orthonormal_probe(width: int, rank: int) -> nn.Module:
    """Project the channel axis, keeping full-rank probes as the identity."""
    if rank == width:
        return nn.Identity()
    layer = nn.Linear(width, rank, bias=False)
    with torch.no_grad():
        layer.weight.copy_(_orthonormal_columns(width, rank).transpose(0, 1))
    return layer


def channel_gram(block: Tensor, index: Tensor, scale: Tensor) -> Tensor:
    """Isometrically pack the upper triangle of a per-node channel Gram."""
    gram = torch.matmul(block.transpose(-1, -2), block)
    return gram.flatten(1).index_select(1, index) * scale


class DescriptorCalibration(nn.Module):
    """A fixed diagonal transform for [invariants, two masses, embedding]."""

    def __init__(self, width, channels):
        super().__init__()
        self.channels = channels
        self.dim_feature_out = width
        self.register_buffer("calib_mean", torch.zeros(width))
        self.register_buffer("calib_scale", torch.ones(width))

    def forward(self, raw):
        return (raw - self.calib_mean.to(dtype=raw.dtype)) / self.calib_scale.to(dtype=raw.dtype)

    def reset_output_calibration(self) -> None:
        """Restore the identity preconditioner."""
        self.calib_mean.zero_()
        self.calib_scale.fill_(1.0)

    @torch.no_grad()
    def fit_output_calibration(self, raw: Tensor) -> None:
        """Fix the diagonal preconditioner from uncalibrated descriptor rows.

        Geometric columns with RMS above :data:`CALIBRATION_RMS_FLOOR` are
        scaled to the root-mean-square of the center embedding and keep a zero
        stored mean. A column at or below that floor stays at scale 1, so a
        feature that is zero on this sample is neither rejected nor amplified.
        The two neighborhood masses are standardized. The center embedding
        itself is left unchanged. Pass the uncalibrated features from
        the native descriptor or the corresponding recipe.
        """
        if raw.ndim != 2 or raw.shape[-1] != self.dim_feature_out:
            raise ValueError(
                f"raw descriptor must have shape (N, {self.dim_feature_out}), "
                f"got {tuple(raw.shape)}"
            )
        if raw.shape[0] < 2:
            raise ValueError("output calibration needs at least two atoms")
        values = raw.detach().to(dtype=torch.float64)
        if not torch.isfinite(values).all():
            raise ValueError("output calibration received a non-finite descriptor")
        channels = self.channels
        geometry = values[:, :-channels]
        tail = values[:, -channels:]
        target = torch.sqrt(torch.mean(tail * tail))
        if not torch.isfinite(target) or float(target) <= 0.0:
            raise ValueError(f"center embedding RMS is degenerate ({float(target)})")
        rms = torch.sqrt(torch.mean(geometry * geometry, dim=0))
        if not torch.isfinite(rms).all():
            raise ValueError("geometric descriptor columns must have a finite RMS")
        mean = values.new_zeros(self.dim_feature_out)
        scale = values.new_ones(self.dim_feature_out)
        alive = rms > CALIBRATION_RMS_FLOOR
        scale[:-channels] = torch.where(alive, rms / target, torch.ones_like(rms))
        mass = geometry[:, -2:]
        mass_mean = mass.mean(dim=0)
        mass_std = torch.sqrt(torch.mean((mass - mass_mean) ** 2, dim=0))
        if bool((mass_std <= 1.0e-12).any()):
            raise ValueError(
                "neighborhood masses are constant on this calibration sample"
            )
        mean[-channels - 2 : -channels] = mass_mean
        scale[-channels - 2 : -channels] = mass_std / target
        self.calib_mean.copy_(mean.to(dtype=self.calib_mean.dtype, device=self.calib_mean.device))
        self.calib_scale.copy_(scale.to(dtype=self.calib_scale.dtype, device=self.calib_scale.device))
