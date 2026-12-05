Run MD with public MACE-POLAR-1-S or SO3LR-Tauri weights
========================================================

Choose a model, convert its public checkpoint once, then run a three-step
molecular dynamics example with Enerzyme. Each example uses the native
Enerzyme calculator for a single nonperiodic molecule. Energies are in eV,
forces in eV/Å and atomic charges in units of the elementary charge.

Prepare a working directory
---------------------------

Start in the Enerzyme source checkout that contains
``scripts/convert_public_md_weights.py``, with that checkout installed in your
Enerzyme environment (see :doc:`installation`). The commands below assume
Linux with Bash, Git, curl and Python 3.12 for the checkpoint readers.
They create an isolated reader for each publisher. Your active Enerzyme
environment runs the MD.

.. code-block:: bash

    export ENERZYME_SRC="$PWD"
    mkdir -p pretrained-run/weights
    cd pretrained-run
    cp "$ENERZYME_SRC"/example/pretrained_md/{mace,tauri}.yaml .

Individual downloads are available for
:download:`mace.yaml <../../example/pretrained_md/mace.yaml>` and
:download:`tauri.yaml <../../example/pretrained_md/tauri.yaml>`.
If you already have Enerzyme's converted checkpoint, place it at the
``checkpoint`` path in the matching YAML and go straight to the MD step.

Convert the model you want to use
---------------------------------

**MACE-POLAR-1-S.** Download the small model from the
`MACE-POLAR-1 release <https://github.com/ACEsuit/mace-foundations/releases/tag/mace_polar_1>`_.
The reader uses CPU PyTorch and MACE's polar dependencies.

.. code-block:: bash

    curl --fail --location --output weights/MACE-POLAR-1-S.model \
      https://github.com/ACEsuit/mace-foundations/releases/download/mace_polar_1/MACE-POLAR-1-S.model
    python3.12 -m venv .mace-reader
    .mace-reader/bin/python -m pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cpu
    .mace-reader/bin/python -m pip install \
      'mace-torch[polar] @ git+https://github.com/ACEsuit/mace.git@1f44a4b3e81c316ae9f03a646f21c66766d1ef01'
    .mace-reader/bin/python "$ENERZYME_SRC/scripts/convert_public_md_weights.py" \
      mace-polar-1-s weights/MACE-POLAR-1-S.model weights/mace-1s.pt

**SO3LR-Tauri-M-2606.** The
`pinned SO3LR package <https://github.com/general-molecular-simulations/so3lr/tree/fde6adb21e596b213fa5cd6f0a67216d4ccb164b/so3lr/models/so3lr-tauri-m-2606>`_
ships the parameters and model configuration together. The exact model
name selects the June 2026 medium release and its theory head 5.

.. code-block:: bash

    python3.12 -m venv .tauri-reader
    GIT_LFS_SKIP_SMUDGE=1 .tauri-reader/bin/python -m pip install \
      'so3lr @ git+https://github.com/general-molecular-simulations/so3lr.git@fde6adb21e596b213fa5cd6f0a67216d4ccb164b'
    JAX_PLATFORMS=cpu .tauri-reader/bin/python "$ENERZYME_SRC/scripts/convert_public_md_weights.py" \
      so3lr-tauri-m-2606 so3lr-tauri-m-2606 weights/tauri.npz

Each converter checks the publisher's checkpoint SHA-256 before decoding.
The file to keep for subsequent Enerzyme runs is ``weights/mace-1s.pt`` or
``weights/tauri.npz``. These files can be copied to another compute node.

Run three MD steps
------------------

Use your Enerzyme Python to generate a neutral, singlet water molecule.
The example YAMLs already specify its charge and multiplicity. Run the
command for the checkpoint you converted, from the directory containing
``molecule.xyz`` and ``weights/``.

.. code-block:: bash

    python -c "from ase.build import molecule; from ase.io import write; write('molecule.xyz', molecule('H2O'))"

**MACE-POLAR-1-S**

.. code-block:: bash

    mkdir -p out-mace
    enerzyme simulate -c mace.yaml -o out-mace

**SO3LR-Tauri-M-2606**

.. code-block:: bash

    mkdir -p out-tauri
    enerzyme simulate -c tauri.yaml -o out-tauri

The YAML supplies the checkpoint and the complete force field.
Each run writes ``md.traj.xyz`` in its output directory. A fresh output
directory will contain four trajectory frames (the initial coordinates plus
three 0.1 fs steps). For your own molecule, set ``System.structure_file``
to an ASE-readable structure containing nuclei, and set ``System.charge``
and ``System.multiplicity`` to its electronic state. For example, the
prepared 2FP2 cluster used charge −3 and multiplicity 1. For MD use an
appropriate relaxed starting geometry and set ``n_step`` for the intended run.

Choose the accelerated path on H200
-----------------------------------

Run on the allocated GPU node with CUDA-enabled PyTorch and Triton in the
Enerzyme environment. The CLI uses the CPU if PyTorch cannot see a GPU,
so check the device in that environment before starting MD.

.. code-block:: bash

    python -c "import torch, triton; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"

* **MACE** uses ``Simulation.dtype: float64`` and
  ``Simulation.pretrained.grouped_interaction: true``. Grouped inference
  applies on Hopper to eligible graphs with 100,000 to 2²⁵ − 1 directed edges
  and at most eight element types. The example sets ``neighbor_list_skin: 0.4``
  (Å) to reuse candidate neighbors across steps. Omit ``atoms_per_block``
  to use the tuned default of 512 receivers on the grouped path.
* **Tauri** uses ``Simulation.pretrained.precision: mixed``. Its example
  enables element-pair tables and reciprocal attention and sets
  ``attention_mode: auto``. Tables apply on eligible graphs with at least
  256 atoms and up to 16 element types. Reciprocal attention also needs
  190,000 to 2²⁴ − 1 directed short-range edges and enough free memory
  to retain the intermediate activations. Its ``lr_cutoff: 100.0`` is the
  physical long-range cutoff in Å.

The water example checks that the weights load and MD runs. Its small graph
uses the ordinary short-range path. For larger inputs the calculator makes
the choice at force evaluation time. The controls for these public weights
belong under ``Simulation.pretrained``, with MACE precision set by
``Simulation.dtype``. The separate ``Simulation.md_edge_limit`` option applies
to calculators loaded from a training directory. See :ref:`public-md-preset-options`
for the fallback behavior and options for comparing paths.

Use ASE directly and check which path ran
-----------------------------------------

In the Enerzyme environment, the following example prints energy, forces
and charges. Set ``preset`` to the model you converted. Use your large
structure and its charge and multiplicity to check H200 dispatch.

.. code-block:: python

    from ase.io import read
    from enerzyme.tasks.pretrained import pretrained_calculator

    atoms = read("molecule.xyz")
    atoms.info.update(charge=0, multiplicity=1)
    preset = "mace"  # or "tauri"
    if preset == "mace":
        atoms.calc = pretrained_calculator(
            "mace-polar-1-s", "weights/mace-1s.pt", device="cuda",
            default_dtype="float64", neighbor_list_skin=0.4,
        )
    else:
        atoms.calc = pretrained_calculator(
            "so3lr-tauri-m-2606", "weights/tauri.npz", device="cuda",
            precision="mixed", lr_cutoff=100.0,
        )
    print(atoms.get_potential_energy(), atoms.get_forces(), atoms.get_charges())

To verify the specialized short-range path, profile one fresh force evaluation
after the call above. PyTorch records the operator names on the host even
when they launch GPU kernels. Calling the calculator directly ensures ASE
performs a new evaluation at these coordinates.

.. code-block:: python

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU]) as trace:
        atoms.calc.calculate(atoms)
    operators = {event.key for event in trace.key_averages()}
    marker = {"mace": "SpeciesMoments", "tauri": "PairScores"}[preset]
    print(marker, marker in operators)

``True`` identifies MACE grouped aggregation or Tauri reciprocal attention,
respectively. ``False`` is expected for the water example. On a larger graph,
check the device, precision, graph size and, for Tauri, available GPU memory.
Other optimizations, such as neighbor-list reuse, can still be active.
