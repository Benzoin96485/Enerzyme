"""Expand nuclear separations once at each distinct PENNe cutoff."""

import math

import torch

from ..penne.radial import fourier, tile_size
from .rbf import BaseRBF


class PENNeRadialLayer(BaseRBF):
    """One Fourier expansion per cutoff, in order of first use.

    The native preset's historical num_rbf counts modes *per cutoff*.
    A standalone pipeline specifies modes_per_cutoff and layer_cutoffs,
    and the layer exposes their combined output width as num_rbf.
    """

    def __init__(self, cutoff_sr, layer_cutoffs=None, modes_per_cutoff=None):
        super().__init__(None, float(cutoff_sr), apply_cutoff_fn=False)
        if not 0 < self.cutoff_sr < math.inf:
            raise ValueError("PENNeRadial needs a positive cutoff_sr")
        self.cutoffs = None if layer_cutoffs is None else tuple(dict.fromkeys(layer_cutoffs))
        self.modes_per_cutoff = modes_per_cutoff
        self.chunk_size = None
        if self.cutoffs is not None and modes_per_cutoff is not None:
            self._configure()

    def _configure(self):
        if not self.cutoffs or any(not 0 < radius <= self.cutoff_sr for radius in self.cutoffs):
            raise ValueError("PENNeRadial layer_cutoffs must be positive and within cutoff_sr")
        if type(self.modes_per_cutoff) is not int or self.modes_per_cutoff < 1:
            raise ValueError("PENNeRadial needs a positive integer modes_per_cutoff")
        self.num_rbf = self.modes_per_cutoff * len(self.cutoffs)
        modes = torch.arange(1, self.modes_per_cutoff + 1, dtype=torch.get_default_dtype())
        self.register_buffer("modes", modes, persistent=False)

    def bind_core(self, cutoffs, modes_per_cutoff, chunk_size):
        if self.cutoffs not in (None, cutoffs) or self.modes_per_cutoff not in (None, modes_per_cutoff):
            raise ValueError("PENNeRadial cutoff order and modes_per_cutoff must match the PENNe Core")
        self.cutoffs, self.modes_per_cutoff = cutoffs, modes_per_cutoff
        self.chunk_size = chunk_size
        if self.num_rbf is None:
            self._configure()

    def get_rbf(self, Dij_sr):
        if self.num_rbf is None:
            raise ValueError("PENNeRadial requires layer_cutoffs and modes_per_cutoff or a PENNe preset")
        distance = Dij_sr.reshape(-1).to(dtype=self.modes.dtype)
        count = distance.numel()
        # Only the native Core can consume this zero-width marker. A large
        # graph expands inside each checkpointed message tile instead.
        if self.chunk_size is not None and tile_size(count, self.chunk_size) < count:
            return distance.new_empty((count, 0))
        basis = [fourier(distance, cutoff, self.modes) for cutoff in self.cutoffs]
        return basis[0] if len(basis) == 1 else torch.cat(basis, dim=1)
