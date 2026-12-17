"""PENNe defaults from Dick et al., arXiv:2612.04288, Table S1."""

DEFAULT_BUILD_PARAMS = {
    "dim_embedding": 64,
    "max_Za": 99,
    "num_rbf": 16,
    "vector_channels": 8,
    "num_sites": 4,
    "cutoff_sr": 6.0,
    "Hartree_in_E": 627.509474,
    "Bohr_in_R": 0.5291772108,
}

DEFAULT_LAYER_PARAMS = [
    {"name": "RangeSeparation"},
    {"name": "RandomAtomEmbedding"},
    {"name": "VirtualSiteEmbedding"},
    {"name": "PENNeRadial"},
    {"name": "Core", "params": {"layer_cutoffs": [6., 6., 6., 4.], "message_hidden": [256, 128]}},
    {"name": "VirtualSiteReadout", "params": {"readout_hidden": [256, 128]}},
    {"name": "DrudeEnergy", "params": {"polarization": True, "scf_depth": 8, "scf_tol": 1.e-4}},
    {"name": "SoftenedDispersionEnergy"},
    {"name": "EnergyReduce"},
    {"name": "Force"},
]
