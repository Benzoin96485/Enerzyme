Installation
============

Use the source revision that matches the documentation you are reading.
For development documentation, check out ``devel`` after cloning.

Clone the repository
--------------------

.. code-block:: bash

    git clone https://github.com/Benzoin96485/Enerzyme.git
    cd Enerzyme

Create a conda environment
--------------------------

We recommend creating a conda environment from :code:`requirements.yaml`:

.. code-block:: bash

    conda env create -f requirements.yaml
    conda activate enerzyme

The file installs core dependencies. For a pinned release for reproducibility of paper results, install from the :code:`requirements.yaml` in the corresponding subdirectory of :code:`example/` (for example :code:`example/NNP4MTase/requirements.yaml`). The environment may have a different name from :code:`enerzyme`.

Install torch-scatter
---------------------

:code:`torch-scatter` must match your PyTorch, CUDA, Python, and platform. Go to https://data.pyg.org/whl/ and pick the wheel that matches your stack. For example, with PyTorch 2.5.1, CUDA 12.4, Python 3.12, and Linux x86_64:

.. code-block:: bash

    pip install https://data.pyg.org/whl/torch-2.5.0%2Bcu124/torch_scatter-2.1.2%2Bpt25cu124-cp312-cp312-linux_x86_64.whl

If the wheel for your stack is not found, you can build it from source.

Install Enerzyme
----------------

From the repository root:

.. code-block:: bash

    pip install -e .

Optional dependencies
---------------------

The :doc:`offline checks <../user_guide/models/recipe_certification>`
work with the base installation for source analysis, sampling, risk,
response diagnostics and precision selection. For the optional Arb
interpreter used by ``rigorous``, ``roundoff`` and ``vjp``, run the following
from the repository root.

.. code-block:: bash

    python -m pip install -e '.[certification]'

Some workflows need extra packages or external programs that are **not** installed by default:

- **XPaiNN models** — :ref:`XequiNet 0.3.6 and its dependencies <xpainn-install>`
- **PLUMED enhanced sampling** — :code:`py-plumed` and a PLUMED-enabled build
- **QM annotation with TeraChem** — TeraChem (licensed)
- **Bond assignment** — QuantumPDB https://github.com/hjkgrp/quantumPDB (optional but recommended)
- **Enerzymette launchers** — install from the Enerzymette repository https://github.com/Benzoin96485/Enerzymette with :code:`pip install -e .`
- **fairchem** — install from the fairchem repository https://github.com/Benzoin96485/fairchem
- **UMA flow matching** (:code:`architecture: uma_flow_qs`) — :code:`pip install -e ".[flow]"` (installs :code:`torchdiffeq`) and fairchem

Verify the installation
-----------------------

.. code-block:: bash

    python -c "import enerzyme"
    enerzyme -h
    enerzyme predict -h
    enerzyme simulate -h

If all commands print help text without import errors, the core install is ready.

.. _xpainn-install:

Optional XPaiNN components
--------------------------

The named XPaiNN preset imports specific classes from
`XequiNet 0.3.6 <https://github.com/X1X1010/XequiNet/tree/23b902debc1d21b3443056d387df6b0674b26383>`_.
Later releases changed the interface. In an environment with Enerzyme
installed, use the following commands to make that revision and its basis
files available for the current shell. Keep this separate from any
environment that needs a newer XequiNet.

.. code-block:: bash

   python -m pip install pyscf pydantic pytorch-warmup
   git clone https://github.com/X1X1010/XequiNet.git xequinet-legacy
   git -C xequinet-legacy checkout --detach 23b902debc1d21b3443056d387df6b0674b26383
   export PYTHONPATH="$PWD/xequinet-legacy${PYTHONPATH:+:$PYTHONPATH}"
   python -c "from xequinet.nn.model import XPaiNN"
   enerzyme audit presets xpainn

The historical model can break rotation and inversion symmetry in the
force. See the :ref:`XPaiNN normalization choices <xpainn-shift>` before
using a checkpoint.
