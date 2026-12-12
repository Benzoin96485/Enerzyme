"""ViSNet-PIMA defaults. Local widths follow the AIMD-Chig configuration."""

from .defaults import DEFAULT_BUILD_PARAMS as VISNET_BUILD_PARAMS, PUBLISHED_MD17_CORE_PARAMS

DEFAULT_BUILD_PARAMS = {
    **VISNET_BUILD_PARAMS,
    "dim_embedding": 128,
    "cutoff_lr": 15.0,
}

DEFAULT_LAYER_PARAMS = [
    {"name": "RangeSeparation"},
    {"name": "ExpNormalSmearing", "params": {"trainable": False}},
    {"name": "RandomAtomEmbedding"},
    {
        "name": "Core",
        "params": {
            **PUBLISHED_MD17_CORE_PARAMS,
            "num_layers": 6,
            "lmax": 1,
            "vecnorm_type": "max_min",
            "ind_num_layers": 3,
            "pima_charge_charge": False,
            "pima_backend": "auto",
        },
    },
    {"name": "EquivariantScalar"},
    {"name": "EnergyReduce"},
    {"name": "Force"},
]
