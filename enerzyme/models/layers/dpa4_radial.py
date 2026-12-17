"""DPA4 edge expansions shared by environment seeding and SO(2) interactions."""

from __future__ import annotations

import math

from ..mp.basis.envelope import C3CutoffEnvelope
from ..mp.basis.radial import BesselC3RadialBasis
from ..mp.nn.radial_mlp import radial_mlp
from ..mp.ops.geometry import smooth_norm
from ._base_layer import BaseFFLayer
from .rbf import BaseRBF


class DPA4RadialLayer(BaseRBF):
    """C³-windowed basis and a second, lower-order C³ attention envelope.

    DPA4 uses the smoothed length of the displacement in the model's dtype.
    Publish that same length for quaternion normalization in the edge frame.
    """

    def _init_radial_module(self, apply_cutoff_fn):
        BaseFFLayer.__init__(
            self,
            input_fields={"vij_sr", "atom_embedding"},
            output_fields={"rbf", "edge_envelope_weight", "edge_frame_vector", "smooth_edge_length"},
        )

    def __init__(
        self,
        cutoff_sr: float = 6.0,
        n_radial: int | None = None,
        basis_type: str | None = None,
        envelope_exponent: int | None = None,
    ):
        super().__init__(n_radial, float(cutoff_sr), apply_cutoff_fn=False)
        if not 0 < self.cutoff_sr < math.inf:
            raise ValueError("DPA4Radial requires a positive cutoff_sr")
        self._options = (n_radial, basis_type, envelope_exponent)
        self.bind()

    def bind(self, n_radial=None, basis_type=None, envelope_exponent=None):
        """Accept old stacks specifying the radial family or width on Core."""
        options = (n_radial, basis_type, envelope_exponent)
        for explicit, core, key in zip(self._options, options, ("n_radial", "basis_type", "envelope_exponent")):
            if explicit is not None and core is not None and explicit != core:
                raise ValueError(f"DPA4Radial {key} must match Core {key}")
        width, family, exponent = (
            a if a is not None else b if b is not None else default
            for a, b, default in zip(self._options, options, (16, "bessel", 5))
        )
        if type(width) is not int or width < 1 or type(exponent) is not int or exponent < 1:
            raise ValueError("DPA4Radial requires positive integer n_radial and envelope_exponent")
        if getattr(self, "_bound", None) == (width, family, exponent):
            return
        self.num_rbf = width
        self.radial_basis = BesselC3RadialBasis(
            rcut=self.cutoff_sr, n_radial=width, basis_type=family, exponent=exponent + 2,
        )
        self.envelope = C3CutoffEnvelope(rcut=self.cutoff_sr, exponent=exponent)
        self._bound = (width, family, exponent)

    def get_output(self, vij_sr, atom_embedding=None):
        if vij_sr.ndim != 2 or vij_sr.shape[-1] != 3:
            raise ValueError("DPA4Radial requires vij_sr with shape [edges, 3]")
        dtype = self.radial_basis.freqs.dtype if atom_embedding is None else atom_embedding.dtype
        # Share this cast with the angular path so FP64 gradients from both
        # branches are summed before restoration to FP32 input coordinates.
        vector = vij_sr.to(dtype=dtype)
        length = smooth_norm(vector)
        return {
            "edge_frame_vector": vector,
            "smooth_edge_length": length,
            "edge_envelope_weight": self.envelope(length),
            "rbf": self.radial_basis(length),
        }


class DPA4ProjectionLayer(BaseFFLayer):
    """Shared degree/channel gates for the initial embedding and every focus."""

    def __init__(self, num_rbf: int | None = None, lmax: int | None = None, channels: int | None = None):
        super().__init__(input_fields={"rbf"}, output_fields={"edge_radial_features"})
        if num_rbf is not None and lmax is not None and channels is not None:
            self.bind(num_rbf, lmax, channels)

    def bind(self, n_radial, lmax, channels):
        if n_radial < 1 or lmax < 0 or channels < 1:
            raise ValueError("DPA4Projection requires positive widths and nonnegative lmax")
        if hasattr(self, "radial_feat_mlp"):
            if (self.num_rbf, self.lmax, self.channels) != (n_radial, lmax, channels):
                raise ValueError("DPA4Projection dimensions must match Core")
            return
        # Bind after sphere_proj to keep initialization order in seeded models.
        self.num_rbf = n_radial
        self.lmax = lmax
        self.channels = channels
        self.radial_feat_mlp = radial_mlp(n_radial, (lmax + 1) * channels, hidden=[64])

    def boundary_radial_projection(self):
        from ..mp.nn.guards import can_inline
        from ..mp.nn.radial_projection import linear_prefix
        from ..mp.nn.radial_mlp import RadialMLP

        net = getattr(self, "radial_feat_mlp", None)
        if (type(self) is DPA4ProjectionLayer and "get_edge_radial_features" not in vars(self)
                and type(net) is RadialMLP and can_inline(net) and net.offset is None):
            return linear_prefix(net.net)

    def get_output(self, rbf, _projected=None):
        if _projected is None:
            return {"edge_radial_features": self.get_edge_radial_features(rbf)}
        from ..mp.nn.radial_projection import projected_tail

        gates = projected_tail(self.radial_feat_mlp.net, _projected)
        return {"edge_radial_features": gates.reshape(-1, self.lmax + 1, self.channels)}

    def get_edge_radial_features(self, rbf):
        if not hasattr(self, "radial_feat_mlp"):
            raise ValueError("DPA4Projection requires num_rbf, lmax, channels or a DPA4 preset")
        if rbf.ndim != 2 or rbf.shape[1] != self.num_rbf:
            raise ValueError(f"DPA4 rbf must have shape [edges, {self.num_rbf}]")
        rbf = rbf.to(dtype=self.radial_feat_mlp.net[0].weight.dtype)
        return self.radial_feat_mlp(rbf).reshape(-1, self.lmax + 1, self.channels)
