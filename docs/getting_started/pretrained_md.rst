Run MD with public MACE-POLAR-1, SO3LR-Tauri or UMA weights
===========================================================

These ASE examples use a single nonperiodic molecule. Energies are in eV
and forces in eV/Å. MACE-POLAR and SO3LR-Tauri also report atomic charges.
For UMA, go to :ref:`native-uma-omol` to load the public checkpoint directly.
For MACE-POLAR and SO3LR-Tauri, convert the checkpoint once as described below.

Prepare a working directory
---------------------------

Start in your Enerzyme environment (see :doc:`installation`).
The commands below assume
Linux with Bash, Git, curl and Python 3.12 for the checkpoint readers.
They create an isolated reader for each publisher. Your active Enerzyme
environment runs the MD.

.. code-block:: bash

    mkdir -p pretrained-run/weights
    cd pretrained-run
    enerzyme examples pretrained_md/mace.yaml --output mace.yaml
    enerzyme examples pretrained_md/tauri.yaml --output tauri.yaml

Individual downloads are available for
:download:`mace.yaml <../../enerzyme/config/pretrained_md/mace.yaml>` and
:download:`tauri.yaml <../../enerzyme/config/pretrained_md/tauri.yaml>`.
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
    enerzyme pretrained --reader .mace-reader/bin/python convert \
      mace-polar-1-s weights/MACE-POLAR-1-S.model weights/mace-1s.pt

**SO3LR-Tauri-M-2606.** The
`pinned SO3LR package <https://github.com/general-molecular-simulations/so3lr/tree/fde6adb21e596b213fa5cd6f0a67216d4ccb164b/so3lr/models/so3lr-tauri-m-2606>`_
ships the parameters and model configuration together. The exact model
name selects the June 2026 medium release and its theory head 5.

.. code-block:: bash

    python3.12 -m venv .tauri-reader
    GIT_LFS_SKIP_SMUDGE=1 .tauri-reader/bin/python -m pip install \
      'so3lr @ git+https://github.com/general-molecular-simulations/so3lr.git@fde6adb21e596b213fa5cd6f0a67216d4ccb164b'
    JAX_PLATFORMS=cpu enerzyme pretrained --reader .tauri-reader/bin/python convert \
      so3lr-tauri-m-2606 so3lr-tauri-m-2606 weights/tauri.npz

Each converter checks the publisher's checkpoint SHA-256 before decoding.
The Tauri reader also checks the matching model configuration.
The file to keep for subsequent Enerzyme runs is ``weights/mace-1s.pt`` or
``weights/tauri.npz``. These files can be copied to another compute node.

Choose a different model size
-----------------------------

Both families support S, M and L. Use the same release name in the converter,
the ASE calculator and ``Simulation.pretrained.name``. Give each converted
checkpoint a separate filename.

.. list-table::
   :header-rows: 1

   * - Size
     - MACE-POLAR-1
     - SO3LR-Tauri (June 2026)
   * - Small
     - ``mace-polar-1-s``
     - ``so3lr-tauri-s-2606``
   * - Medium
     - ``mace-polar-1-m``
     - ``so3lr-tauri-m-2606``
   * - Large
     - ``mace-polar-1-l``
     - ``so3lr-tauri-l-2606``

With the readers created above, these commands convert the large checkpoint
of each family. Set ``size=s`` or ``size=m`` to select another size.

.. code-block:: bash

    size=l
    mace_name="mace-polar-1-${size}"
    release_file="MACE-POLAR-1-${size^^}.model"
    curl -fL -o "weights/$release_file" \
      "https://github.com/ACEsuit/mace-foundations/releases/download/mace_polar_1/$release_file"
    enerzyme pretrained --reader .mace-reader/bin/python convert \
      "$mace_name" "weights/$release_file" "weights/$mace_name.pt"
    tauri_name="so3lr-tauri-${size}-2606"
    JAX_PLATFORMS=cpu enerzyme pretrained --reader .tauri-reader/bin/python convert \
      "$tauri_name" "$tauri_name" "weights/$tauri_name.npz"

For these large models, replace the ``pretrained`` mapping inside ``Simulation``
in the example YAMLs with the corresponding mapping below. Keep the other
settings, including MACE's ``dtype: float64``.

.. code-block:: yaml

    # mace.yaml, inside Simulation
    pretrained:
      name: mace-polar-1-l
      checkpoint: weights/mace-polar-1-l.pt
      neighbor_list_skin: 0.4

.. code-block:: yaml

    # tauri.yaml, inside Simulation
    pretrained:
      name: so3lr-tauri-l-2606
      checkpoint: weights/so3lr-tauri-l-2606.npz
      precision: mixed
      lr_cutoff: 100.0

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
To check a converted checkpoint against the publisher on the same inputs,
follow :ref:`compare-public-calculators`.

Choose the accelerated path on H200
-----------------------------------

Run on the allocated GPU node with CUDA-enabled PyTorch and Triton in the
Enerzyme environment. The CLI uses the CPU if PyTorch cannot see a GPU,
so check the device in that environment before starting MD.

.. code-block:: bash

    python -c "import torch, triton; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"

* **MACE-S** uses ``Simulation.dtype: float64`` and
  ``Simulation.pretrained.grouped_interaction: true``. Grouped inference
  applies on Hopper to eligible graphs with 100,000 to 2²⁵ − 1 directed edges
  and at most eight element types. The example sets ``neighbor_list_skin: 0.4``
  (Å) to reuse candidate neighbors across steps. Omit ``atoms_per_block``
  to use the tuned default of 512 receivers on the grouped path.
* **Tauri-S, Tauri-M and Tauri-L** use ``Simulation.pretrained.precision: mixed``. The example
  enables element-pair tables and reciprocal attention and sets
  ``attention_mode: auto``. Tables apply on eligible graphs with at least
  256 atoms and up to 16 element types. Reciprocal attention also needs
  fewer than 2²³ atoms, 190,000 to 2²⁴ − 1 directed short-range edges and enough free memory
  to retain the intermediate activations. Its ``lr_cutoff: 100.0`` is the
  physical long-range cutoff in Å.

* **MACE-M and MACE-L** use tiled tensor products and the publisher's
  displaced Gaussian sites for spin-resolved monopoles and dipoles.
  The finite offsets select fixed laboratory axes. To use analytic fields,
  set ``electrostatics_backend: analytic`` under ``Simulation.pretrained``.
  This changes energies and forces. Validate the change on relevant systems.
  See :ref:`polar-rotation-control` for a measured example. The scalar grouped kernel
  applies only to S. ``atoms_per_block`` controls
  the number of receiver atoms evaluated together.
* **Tauri-L** uses eight attention heads and a 5 Å short-range cutoff.
  Each angular degree has two independent scores. Tauri-S and Tauri-M
  use four heads with one score per degree. All three use the same
  long-range GPU pair kernel in mixed precision.

The water example checks that the weights load and MD runs. Its small graph
uses the ordinary short-range path. For larger inputs the calculator makes
the choice at force evaluation time. The controls for these public weights
belong under ``Simulation.pretrained``, with MACE precision set by
``Simulation.dtype``. The separate ``Simulation.md_edge_limit`` option applies
to calculators loaded from a training directory. See :ref:`public-md-preset-options`
for the fallback behavior and options for comparing paths.

.. _pretrained-rotation-check:

Check rotations before a long simulation
-----------------------------------------

Start with a single molecule and the converted checkpoint. You can use
the water example here or substitute a frame representative of your system.
For MACE-POLAR-1-S, run

.. code-block:: bash

    enerzyme examples water.extxyz --output sample.extxyz
    enerzyme pretrained rotations sample.extxyz --model mace-polar-1-s \
      --checkpoint weights/mace-1s.pt --output small.json

This evaluates the original pose and eight rotations on the CPU in
double precision. Use ``--frame 2`` for the third structure in a file,
or set ``--rotations``, ``--seed``, ``--device`` and ``--precision``
explicitly. Use a nonperiodic molecule without constraints, applied
fields or fixed directions. The default charge is zero and the default
spin multiplicity is one. Set ``charge`` and ``multiplicity`` in the
input file for other systems.

To check a conversion, run the publisher's model in its reader environment
first. Reuse that record with the converted weights. Here is an example
for SO3LR-Tauri-M-2606 with three rotations.

.. code-block:: bash

    JAX_PLATFORMS=cpu enerzyme pretrained --reader .tauri-reader/bin/python \
      rotations sample.extxyz --backend upstream --model so3lr-tauri-m-2606 \
      --checkpoint so3lr-tauri-m-2606 --rotations 3 --output published.json
    enerzyme pretrained rotations sample.extxyz --model so3lr-tauri-m-2606 \
      --checkpoint weights/tauri.npz --rotations 3 --reference published.json \
      --output converted.json
    enerzyme pretrained rotations sample.extxyz --model so3lr-tauri-m-2606 \
      --checkpoint weights/tauri.npz --rotations 3 --reference converted.json \
      --precision mixed --output mixed.json

Read the JSON report as two separate measurements.

* ``max_energy_eV`` and ``max_force_eV_per_A`` compare each rotated pose
  to the input. Pose zero is the input. The force value is the largest
  Frobenius norm after rotating the forces back, across all atoms together.
  ``worst_rotation`` indexes that pose in ``matrices``.
* Under ``same_pose`` the two maxima compare the current run with
  ``--reference`` on identical poses. A small rotation error alone says
  little about whether changing precision or the field preserves the
  original predictions. Check both numbers against your own tolerances.

Each run needs a new output path. A comparison requires the same model
name, atomic numbers, positions, charge, multiplicity, rotation count,
seed and matrices. Tauri also requires the same ``--cutoff``. A different
:ref:`long-range cutoff <tauri-cutoff>` changes forces even on small
molecules. Each record stores all aligned forces and energies,
so its size grows with the number of atoms and poses. The upstream Tauri
reader uses the JAX platform selected in its environment. Use
``JAX_PLATFORMS=cpu`` as above for a CPU comparison.

For a custom ASE calculator, call
``enerzyme.diagnostics.measure_ase_rotations(calculator, atoms)``.
These observations cover only the tested poses. For a trainable Enerzyme
stack, see :doc:`../user_guide/models/recipe_certification` for statistical
and mathematical guarantees and their conditions.

.. _polar-rotation-control:

Compare the two MACE-POLAR fields
----------------------------------

The tensor export includes angular coupling tables and Cartesian site
offsets. The loader takes these values from the release. Rebuilding the
same formulas with a different PyTorch default dtype can change forces
even when you subsequently request FP64. Use the same converted archive
on both devices. This fix requires no new conversion.

The published M and L models encode directions in :math:`(y,z,x)` order.
The analytic option applies that same permutation before evaluating the
Cartesian field. Just switching the pair kernel inside a model would mix
two different bases. Use the calculator option.

For one distorted water dimer we kept the identity and eight rotations
fixed. The table gives the largest
:math:`\|F(XR)R^\mathsf{T}-F(X)\|_\mathrm{F}` over the eight rotations,
in eV/Å. The last column compares the two field choices at the same
pose. These are FP64 CPU measurements, with no claim about unseen
rotations or accuracy against reference chemistry.

.. list-table::
   :header-rows: 1

   * - Release
     - Publisher
     - Enerzyme default
     - Analytic
     - Largest force change
   * - S
     - 5.47e-8
     - 5.47e-8
     - Scalar field only
     - —
   * - M
     - 1.37e-3
     - 1.37e-3
     - 6.12e-8
     - 8.54e-4
   * - L
     - 1.25e-3
     - 1.25e-3
     - 4.83e-8
     - 7.41e-4

A charged system tests a different regime. We used the 16-atom
anion in ``test/fixtures/pretrained_doublet.json`` with charge −1 and
multiplicity 2. Five rotations (seed 419) gave the following maxima
with the same units and norm.

.. list-table::
   :header-rows: 1

   * - Release
     - Publisher
     - Enerzyme default
     - Analytic
     - Largest force change
   * - S
     - 8.30e-8
     - 8.30e-8
     - Scalar field only
     - —
   * - M
     - 2.04e-2
     - 2.04e-2
     - 7.70e-8
     - 1.82e-2
   * - L
     - 2.69e-2
     - 2.69e-2
     - 1.12e-7
     - 1.65e-2

For M and L the port reproduces an orientation dependence already
present in the release. The analytic field reduces the discrepancy
under rotation and changes the forces at a fixed orientation.
:ref:`Short trajectories <polar-md-pair>` distinguish the two effects.

From a source checkout, run the first command in the publisher
environment with the original file. Run the others in the Enerzyme
environment with its converted tensor file. The control checks the
release digest before using the publisher's reader. We used
`MACE 667eee4 <https://github.com/ACEsuit/mace/tree/667eee4e58d23a38ff5a75122109ec2025809649>`_,
graph-longrange 0.4.0 and PyTorch 2.7.1 on the publisher side.

.. code-block:: bash

    python -m scripts.audits.mace_polar upstream m weights/MACE-POLAR-1-M.model --output published.json
    python -m scripts.audits.mace_polar enerzyme m weights/mace-1m.pt --output default.json
    python -m scripts.audits.mace_polar enerzyme m weights/mace-1m.pt --electrostatics-backend analytic --output analytic.json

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

For MACE-S or any of the three Tauri models, profile one fresh force evaluation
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

.. _native-uma-omol:

UMA-s-1.2.1 for molecular dynamics
----------------------------------

Enerzyme loads the public UMA-s-1.2.1 checkpoint directly. The molecular
preset uses the OMol head, gives energies in eV and conservative forces in
eV/Å, and accepts one nonperiodic molecule per ASE calculation. The native
eSEN blocks, charge/spin conditioning, expert mixing and force evaluation
run inside Enerzyme. The optional ``uma`` extra installs OmegaConf and PyTorch
2.6 or later. In a separate Enerzyme environment, install it with
``python -m pip install -e ".[uma]"`` from the repository root.

Obtain access to the `official UMA release <https://huggingface.co/facebook/UMA>`_
and download ``checkpoints/uma-s-1p2p1.pt`` with your authorized account.
Place it at ``weights/uma-s-1p2p1.pt``. The tested file has SHA-256
``b2673b85037b075674c25f55c34ffe1ff1e15db924be977b10a184765df0d5ce``.
The checkpoint stays on the host while Enerzyme mixes the 64 experts for
the current composition and electronic state. Only the active network runs
on the accelerator.

Run ``enerzyme examples pretrained_md/uma.yaml --output uma.yaml`` or
download :download:`uma.yaml <../../enerzyme/config/pretrained_md/uma.yaml>`.
Set ``System.structure_file`` to an XYZ or extended XYZ
that contains physical nuclei. Set ``System.charge`` to the integer net
charge and ``System.multiplicity`` to the spin multiplicity (2S+1).
For the 27,178-atom 2FP2 benchmark these values are −3 and 1.
Create the output directory with ``mkdir -p out-uma`` and run
``enerzyme simulate -c uma.yaml -o out-uma``.

The same calculator is available through the ASE Python API.

.. code-block:: python

    from ase.io import read
    from enerzyme.tasks.pretrained import pretrained_calculator

    atoms = read("molecule.xyz")
    atoms.info.update(charge=0, multiplicity=1)  # set these for your molecule
    atoms.calc = pretrained_calculator(
        "uma-s-1p2p1", "weights/uma-s-1p2p1.pt", device="cuda",
        precision="mixed", tile_edges=131072, neighbor_list_skin=0.4,
    )
    print(atoms.get_potential_energy(), atoms.get_forces().shape)

On CUDA, ``precision="mixed"`` packs the two real components of each SO(2)
order into half-precision matrix products. Node accumulation and the
charge constraint use FP32. ``precision="float32"`` selects the native
FP32 eSEN path used for the numerical reference checks. CPU uses FP32.
The ``tile_edges`` budget controls peak memory during force evaluation.
Reduce it when memory is limited. The default 0.4 Å skin lets successive
MD steps reuse candidate neighbors while updating all distances and
applying the 6 Å cutoff to the current positions. The molecular preset supports
up to 300 neighbors per atom inside this cutoff.

On Hopper GPUs with Triton, up to eight elements and enough available GPU memory,
mixed precision also caches the local edge messages needed for forces and evaluates
the radial filters using cubic Hermite interpolation at 257 knots over 6 Å.
Set ``radial_tables: false`` to recompute the filters and messages in tiles.

Single-H200 measurements on 2FP2
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Biochem-SG sphere around chorismate mutase 2FP2 comprises 27,178
physical nuclei after removing TIP4P virtual sites. Both calculators
used the OMol head, the same relaxed coordinates and initial velocities,
a single NVIDIA H200, and ASE Velocity Verlet at 0.1 fs. Timings include
neighbor-list work, coordinate gradients, force transfer and integration.
Peak allocated memory is measured by PyTorch. The reported wall times
exclude initialization, warm-up and trajectory I/O.

.. list-table::
   :header-rows: 1

   * - Physical nuclei
     - Calculator
     - Mean s/step
     - Peak GiB
   * - 27,178
     - Enerzyme mixed
     - 0.4894
     - 49.70
   * - 27,178
     - fairchem Nitro
     - Out of memory at first force
     - 135.75 allocated at failure
   * - 10,619
     - Enerzyme mixed
     - 0.1945
     - 20.81
   * - 10,619
     - fairchem Nitro
     - 0.2069
     - 103.19

The full-system native time averages 20 steps after three warm-up steps.
The smaller system was built by adding whole residues and waters in order
of distance from the cluster center. It has charge −3 and multiplicity 2.
Adding the next water (10,622 nuclei) exhausted Nitro memory during CUDA
graph capture. Two same-card runs in opposite order, each with four warm-up
and 40 timed steps per calculator, gave Enerzyme 6.4% higher throughput
on the 10,619-atom structure.

On identical full-system coordinates at the start and end of the native
run, the force-component RMS differences from the official FP32 calculator
were 0.000579 and 0.000602 eV/Å. The corresponding absolute total-energy
differences divided by atom count were 0.00595 and 0.00504 meV/atom.
The starting-frame FP32 native force RMS difference was 0.00000528 eV/Å.

To repeat the timing from the repository root, set charge and multiplicity
in the extended XYZ header. Run each backend in its own Python process.
Use an environment with fairchem and its Nitro dependencies for the
official comparison. The reference used
`fairchem revision ecd9463 <https://github.com/facebookresearch/fairchem/commit/ecd9463688a547f5be4bf6e252cf106127502a49>`_.

.. code-block:: bash

    python scripts/benchmarks/dynamics/benchmark_uma_md.py subset.extxyz weights/uma-s-1p2p1.pt \
        --backend native --warmup 4 --steps 40 --output native.json
    python scripts/benchmarks/dynamics/benchmark_uma_md.py subset.extxyz weights/uma-s-1p2p1.pt \
        --backend nitro --warmup 4 --steps 40 --output nitro.json
