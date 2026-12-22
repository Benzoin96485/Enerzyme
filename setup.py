from setuptools import setup, find_packages

setup(
    name='enerzyme',
    version='0.6.0',
    install_requires=['numpy<2.4.0', 'h5py', 'tqdm', 'ase', 'joblib', 'addict', 
                      'pandas', 'scipy', 'torch', 'scikit-learn', 'transformers',
                      'torch-ema', 'pyyaml', 'torch-geometric', 'rdkit', 'e3nn',
                      'lightning', "torch-scatter", "flask", "waitress",
                      ],
    extras_require={
        # Arb enclosures for offline rotation and floating-point analysis.
        "certification": ["python-flint>=0.9.0"],
        "uma": ["omegaconf>=2.3", "torch>=2.6"],
        # ODE integration for architecture uma_flow_qs / Generator predict
        "flow": ["torchdiffeq"],
        # Optional Q/S prior backends for Datahub transforms (runtime-checked in deps.py)
        "xtb": ["tblite>=0.5"],
        "pyscf_nao": ["pyscf"],
        # Optional fast (C-optimized) backend for Datahub neighbor_list='cutoff';
        # falls back to ase.neighborlist.primitive_neighbor_list when absent.
        "pbc": ["matscipy"],
    },
    entry_points={'console_scripts': ['enerzyme=enerzyme.cli:main']},
    packages=find_packages(include=["enerzyme", "enerzyme.*"]),
    package_data={"enerzyme": [
        "data/periodic-table.csv", 
        "config/recipes/*.yaml",
        "config/pretrained_md/*.yaml",
        "config/*.yaml",
        "config/*.extxyz",
        "config/recipes/recipe.schema.json",
        "models/layers/dispersion/grimme_d3_tables/*.npy", 
        "models/layers/dispersion/grimme_d4_tables/*.pth",
        "models/mp/equivariant/data/Jd.pt",
        "models/mp/equivariant/data/cgmatrix.npz",
        "models/mp/equivariant/data/lebedev_grids.npz",
        "models/mp/equivariant/data/README.md",
        "models/mp/NOTICE",
        "models/hyff/LICENSE",
        "models/hyff/NOTICE",
        "models/tace/cartnn/README.md",
        "models/tucip/LICENSE",
        "models/mp/nonlocal_/NOTICE",
        "qm/xtb_population/xtbml.toml",
    ]},
    author='Benzoin96485',
    author_email='luowl7@mit.edu',
    description='Next generation machine learning force field on enzymatic catalysis',
    url='https://github.com/Benzoin96485/Enerzyme',
    zip_safe=True,
)
