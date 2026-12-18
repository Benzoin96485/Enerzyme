"""Validated dimensions shared by a named TUCIP and the cloud graph IR."""

import inspect
import math
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class CloudOptions:
    hidden_dim: int = 196
    num_vec_channels: int = 72
    num_quad_channels: int = 32
    k_bond_splats: int = 1
    num_layers: int = 6
    d_edge: int = 64
    d_bond_vec: int = 16
    num_fourier_shells: int = 8
    num_radial: int = 32
    num_torsion: int = 16
    num_heads: int = 4
    d_edge_vec: int = 24
    d_edge_quad: int = 16
    d_ffn: int = 201
    r_max: float = 5.5
    r0: float = 0.06
    r0_intra: float = 0.25
    s_min: float = 0.2
    max_shift: float = 0.5
    overlap_features: bool = True
    anisotropic: bool = True
    long_range: bool = True
    exclude_intra_atom_lr: bool = True
    readout_linear_mix: float = 0.15
    covalent_core: bool = True
    core_alpha_sr: float = 0.78
    core_scale: float = 0.6
    num_lr_channels: int = 16
    energy_mean: float = 0.0
    energy_std: float = 1.0
    per_element_ref: dict | None = None
    direct_forces: bool = False
    max_z: int = 100
    dropout: float = 0.0
    use_edge_8shell: bool = True
    use_4body_triple: bool = True

    def __post_init__(self):
        for field in fields(self):
            name = field.name
            value = getattr(self, name)
            if field.type is int:
                valid = type(value) is int and value >= (
                    0 if name == "k_bond_splats" else 1
                )
            elif field.type is float:
                valid = type(value) in (float, int) and math.isfinite(value)
            elif field.type is bool:
                valid = type(value) is bool
            else:
                valid = value is None or (
                    isinstance(value, dict)
                    and all(
                        str(z).isdecimal()
                        and 0 <= int(z) < self.max_z
                        and type(e) in (int, float)
                        and math.isfinite(e)
                        for z, e in value.items()
                    )
                )
            if not valid:
                raise ValueError(f"invalid cloud option {name}={value!r}")
        if self.num_radial < 4 or self.num_radial % 2:
            raise ValueError("num_radial must be even and at least 4")
        if (
            min(
                self.r0,
                self.r0_intra,
                self.s_min,
                self.r_max,
                self.energy_std,
                self.core_alpha_sr,
            )
            <= 0
            or min(self.max_shift, self.core_scale) < 0
        ):
            raise ValueError("invalid cloud distance, shift or energy scale")
        if not 0 <= self.dropout < 1 or not 0 <= self.readout_linear_mix <= 1:
            raise ValueError("invalid dropout or readout_linear_mix")
        dims = self.hidden_dim, self.d_edge_vec, self.d_edge_quad, self.d_bond_vec
        if self.hidden_dim < 2 or any(d % self.num_heads for d in dims):
            raise ValueError(
                "hidden and edge basis widths must divide evenly into num_heads"
            )
        if (
            not self.d_bond_vec
            <= self.d_edge_quad
            <= self.d_edge_vec
            <= 2 * self.d_edge_quad
        ):
            raise ValueError(
                "require d_bond_vec <= d_edge_quad <= d_edge_vec <= 2*d_edge_quad"
            )

    def for_component(self, component):
        return {
            key: getattr(self, key) for key in inspect.signature(component).parameters
        }
