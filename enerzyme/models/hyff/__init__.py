"""HyFF graph networks from Wang (2026), sections 2.3 and 2.4."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    hidden: int
    tensor: int
    edge: int
    mlp: int
    radial: int
    cutoffs: tuple
    switches: tuple
    family: str = "cartesian"


VARIANTS = {
    "presto": Variant(32, 16, 8, 64, 64, (3.5, 4.5), (1.0,) * 2),
    "vivace": Variant(64, 32, 8, 64, 64, (3.5, 3.5, 4.5), (1.0,) * 3),
    "moderato": Variant(128, 64, 16, 128, 128, (3.5, 3.5, 6.0, 8.0), (1.0,) * 4),
    "andante": Variant(256, 128, 32, 256, 256, (3.5, 3.5, 4.5, 6.0, 8.0), (1.0,) * 5, "efm"),
    "largo": Variant(672, 336, 84, 672, 672, (3.5, 3.5, 4.5, 6.0, 8.0), (1.0,) * 5, "efm"),
    "mol-flash": Variant(32, 8, 8, 64, 128, (2.6, 3.0, 3.2, 5.0), (0.6, 0.7, 0.8, 1.0), "flash"),
    "mat-flash": Variant(32, 8, 8, 64, 128, (3.5, 4.0, 4.5, 6.0), (0.8, 0.9, 1.0, 1.0), "flash"),
    "mol-pro": Variant(384, 160, 32, 1024, 128, (6.0,) * 6, (1.0,) * 6, "pro"),
    "mat-pro": Variant(384, 160, 32, 1024, 128, (6.0,) * 6, (1.0,) * 6, "pro"),
}


def build_params(preset="presto"):
    """Return independent pipeline parameters, including the outer neighbor radius."""
    spec = VARIANTS[preset]
    params = dict(
        preset=preset,
        dim_embedding=spec.hidden,
        cutoff_sr=max(spec.cutoffs),
        max_Za=94 if preset.startswith("mat-") else 118 if preset.startswith("mol-") else 83,
        Hartree_in_E=1.0,
        Bohr_in_R=0.5291772108,
    )
    if spec.family in ("flash", "pro"):
        params.update(
            chemical_width=48 if spec.family == "flash" else 64, include_totals=spec.family == "pro"
        )
    if spec.family == "pro":
        params["readout_hidden"] = spec.hidden // 2
    return params


DEFAULT_BUILD_PARAMS = build_params()
DEFAULT_LAYER_PARAMS = [
    {"name": "RangeSeparation"},
    {"name": "AtomicStateEmbedding"},
    {"name": "HyFFRadial"},
    {"name": "Core"},
    {"name": "NormalizedEnergyReadout"},
    {"name": "EnergyReduce"},
    {"name": "Force"},
]
