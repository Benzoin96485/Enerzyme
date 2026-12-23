Installation
============

Use the source revision that matches the documentation you are reading.
For development documentation, check out ``devel`` after cloning.

Clone the repository
--------------------

.. code-block:: bash

    git clone https://github.com/Benzoin96485/Enerzyme.git
    cd Enerzyme

Try a first check on Linux CPU
-------------------------------

The following commands use CPython 3.13, 64-bit x86 Linux with glibc
2.28 or newer, and a virtual environment outside the checkout. Use the
next section for a GPU or a different Python version. Install the matching
PyTorch and torch-scatter wheels first to avoid building an extension
from source. Both download links include a checksum.

.. code-block:: bash

    python3.13 -m venv ../enerzyme-cpu
    source ../enerzyme-cpu/bin/activate
    python -m pip install \
      'https://download.pytorch.org/whl/cpu/torch-2.8.0%2Bcpu-cp313-cp313-manylinux_2_28_x86_64.whl#sha256=8f81dedb4c6076ec325acc3b47525f9c550e5284a18eae1d9061c543f7b6e7de' \
      'https://data.pyg.org/whl/torch-2.8.0%2Bcpu/torch_scatter-2.1.2%2Bpt28cpu-cp313-cp313-linux_x86_64.whl#sha256=ccc6faaf5ee8ce1e0941569522b9f6f126ff696c4d7ed0f13ad6d31ca6497b63'
    python -m pip install -e '.[certification]'
    python -m pip check
    enerzyme certify schnet --gradient-consistency

Look for ``certified`` next to ``E``, ``Fa`` and
``gradient_consistency``. You can now go straight to
:doc:`the water walkthrough <../user_guide/models/recipe_certification>`.
No dataset, pretrained weights or GPU are required.

Use a different platform or CUDA
--------------------------------

Create an environment for your Python version, or activate an existing
one with a compatible PyTorch installation. For example, to start a new
conda environment with Python 3.12, run

.. code-block:: bash

    conda create -n enerzyme python=3.12 pip
    conda activate enerzyme

Install a PyTorch build for your hardware. Check the version, the CUDA
build and your Python version before selecting a
`torch-scatter wheel <https://data.pyg.org/whl/>`_.

.. code-block:: bash

    python -c "import sys, torch; print(sys.version, torch.__version__, torch.version.cuda)"

Only for PyTorch 2.5.1, CUDA 12.4, Python 3.12 and Linux x86_64, use

.. code-block:: bash

    python -m pip install https://data.pyg.org/whl/torch-2.5.0%2Bcu124/torch_scatter-2.1.2%2Bpt25cu124-cp312-cp312-linux_x86_64.whl

If no compatible wheel exists you can build torch-scatter from source.
Install Enerzyme and its other dependencies from the repository root.

.. code-block:: bash

    python -m pip install -e .
    python -m pip check

The root ``requirements.yaml`` also installs the checkout. Starting with
that file can cause pip to try building torch-scatter before you have
selected the matching wheel. To reproduce a paper, check the environment
in its own example directory, such as ``example/NNP4MTase/requirements.yaml``.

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
    enerzyme certify -h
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
