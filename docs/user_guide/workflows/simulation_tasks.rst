Simulation Tasks
================

:code:`enerzyme simulate` dispatches ASE workflows from :code:`Simulation.task` in :code:`enerzyme/tasks/simulator.py`.

Command
-------

.. code-block:: bash

    enerzyme simulate -c sim.yaml -o sim_out/ -m model_dir/ -mc config.yaml \
        [-cp calculator_patch.py] [-pp plumed_patch.py]

Task matrix
-----------

- :code:`sp` — (inline config) → :code:`sp.xyz`
- :code:`opt` — :code:`opt.yaml` → :code:`traj-opt.xyz`, :code:`optim.xyz`
- :code:`scan` — :code:`scan.yaml` → :code:`scan_optim.xyz`, :code:`traj-*`
- :code:`md` — :code:`nvt_md.yaml` → :code:`md.traj.xyz`
- :code:`neb` — :code:`neb.yaml` → :code:`neb.xyz`, :code:`ci-neb.xyz`
- :code:`plumed` — :code:`plumed.yaml` → :code:`plumed.traj.xyz`
- :code:`plumed_scan` — (plugin) → :code:`scan_optim.xyz`

Shared Simulation keys
----------------------

- :code:`environment: ase`
- :code:`dtype` — :code:`float64` recommended for optimization
- :code:`cuda`
- :code:`neighbor_list` — match training. For nonperiodic molecules, ``full``
  can use a radius graph when the model consumes only short-range edges and
  supported Coulomb, Grimme D3 or Grimme D4 terms. These heads evaluate
  their pair contributions in blocks, retaining their configured cutoffs. ``full_pairs`` requests the explicit molecular pair list.
- :code:`neighbor_list_skin` — optional Verlet skin in coordinate units for that
  radius graph or an explicit periodic/nonperiodic ``cutoff`` graph. Changes to
  the cell or periodic axes rebuild the periodic candidates. A positive skin
  reuses candidate pairs until an atom moves at least half the skin. The
  default of zero rebuilds a radius graph each frame when one is in use.
- :code:`fused_kernels` — enables supported inference operators in the ASE
  calculator (default ``true``). This includes measured CPU contractions
  when a compatible profile is installed. Set it to ``false`` to disable
  the MD kernels. For the ordinary control also omit ``fuse_layers``
  and explicit layer-specific optimizations.
- :code:`idx_start_from` — 1 (1-based) or 0 (0-based) for constraints and scans
- :code:`Hartree_in_E` — optional override for one Hartree in the energy unit
  after inverse transforms (1 for Hartree, about 27.211386 for eV).
- :code:`Bohr_in_R` — optional override for one Bohr in model coordinates
  (about 0.52917721 for Å, 1 for Bohr). Supply :code:`neighbor_list_cutoff`
  and :code:`neighbor_list_skin` in those model coordinates.
- :code:`fs_in_t` — numerical value of one femtosecond in the configured time unit.

E2Former-V3 Flash reads one binary ``hoh_o_mask`` per atom from ASE arrays
or from ``features.hoh_o_mask`` in server requests. Mark only the oxygen of
each intact water molecule. Hydrogen routing follows the atomic number.
Standard needs no mask. To prepare extended XYZ from a reference frame
and a list of zero-based covalent bond pairs, use

.. code-block:: python

   from ase.io import write
   from enerzyme.data.water import water_oxygen_mask

   mask = water_oxygen_mask(atoms, bonds)
   atoms.set_array("hoh_o_mask", mask.astype("int32"))
   write("initial.extxyz", atoms)

Without a bond list, ``water_oxygen_mask(atoms)`` estimates connectivity
using ASE van der Waals radii and the periodic cell. Inspect the assignment
once and keep it fixed throughout MD. Recomputing it at every step can
introduce energy jumps. Use a cutoff list covering at least 5 Å for Flash
or 6 Å for Standard with the default presets.

When calling ``ASECalculator`` directly, set ``atoms.info["spin"]`` or
``atoms.info["multiplicity"]`` to the positive integer multiplicity
:math:`M`. If both are present, their values must agree. The default
is 1. A triplet therefore uses ``atoms.info["multiplicity"] = 3`` and
the internal graph has ``S=2``. Earlier versions used ``S=-1`` when
``spin`` was absent. Recheck spin-sensitive results obtained with
that default. The simulation configuration supplies the multiplicity
and charge of the starting structures.

With one internal calculator, a force request also caches the energy
for the same pose. Changing the charge or multiplicity invalidates
the cached prediction even when no atom moved. For a measured policy,
see :ref:`calibrate-ase`.

For ViSNet-LSRM or E2Former-LSR trained with ``fragment_mode: precomputed``,
supply one integer fragment label per atom in the ASE array ``cluster_ids``
(for example, ``atoms.new_array("cluster_ids", labels)``). Fragment membership
then follows these labels. Both models recompute fragment centers from the
current coordinates at each force evaluation. The default ``kmeans`` mode
fits a partition to each frame.

Constraints
-----------

.. code-block:: yaml

    constraint:
        fix_atom:
            indices: [80, 81, 82]
        Hookean_allpairs:
            indices: [10, 11, 12]
            k: 10.0

Optimizers
----------

:code:`opt`, :code:`scan`, :code:`plumed_scan`: :code:`BFGS`, :code:`LBFGS`, :code:`FIRE`, :code:`MDMin`, :code:`GPMin`, line-search variants.

NEB optimizers: :code:`odesolver`, :code:`static` (ASE NEBOptimizer).

Integrators
-----------

:code:`md` / :code:`plumed`: currently :code:`Langevin` with :code:`time_step`, :code:`temperature_in_K`, :code:`friction`, :code:`n_step`.

NEB inputs
----------

:code:`System.structure_file` as multi-frame XYZ:

- 2 frames — reactant + product (interpolate with IDPP)
- 3 frames — reactant + TS guess + product
- :code:`num_images` frames — use path as-is

Options: :code:`relax_endpoints`, :code:`climb`, :code:`spring_constants`, :code:`interpolation.method: idpp`.

Calculator integration
----------------------

The trained model is wrapped as :code:`ASECalculator` (:code:`enerzyme/tasks/calculator.py`). Hybrid and UDD setups use :code:`external_calculator` and :code:`uncertainty_calculator` — see :doc:`/user_guide/workflows/enhanced_sampling_plumed`.

For periodic simulations, store the cell and its three periodicity flags in the
input structure (for example, extended XYZ). Under :code:`Simulation`, set
:code:`neighbor_list: cutoff` and :code:`neighbor_list_cutoff` to the search
radius used for training. The calculator rebuilds the periodic images from the
current positions and cell at each evaluation.

For a trained MACE-POLAR or SO3LR model, set :code:`Simulation.md_edge_limit`
to a positive integer (for example, 65536) to bound the number of short-range
edges per inference tile. Each receiver keeps all its neighbors, even when
a single neighborhood exceeds the budget. SO3LR also streams the two
long-range terms on the original sparse edge list. The default value of zero
uses the ordinary execution path. Tiling applies to frozen eager inference on
graphs larger than the limit. The Python ASE calculator accepts the same
keyword. Call :code:`model.eval().requires_grad_(False)` for a model supplied
directly. The simulation loader freezes the weights when this option is set.

For the legacy displaced Gaussian PolarField, scalar node representations
support a single site per nucleus during CUDA molecular inference. Vector
models retain their dipoles. Set :code:`scalar_md: false` in the PolarField
layer parameters to use the full projection on scalar models as well.

Public UMA-s-1.2.1 molecular weights
---------------------------------------

Use the native OMol preset for a single nonperiodic molecule. It provides
ASE energies and forces. Set the molecular charge and spin multiplicity in
the system configuration. :ref:`native-uma-omol` covers the public checkpoint,
H200 mixed precision, the FP32 reference, and the edge memory budget.

.. _public-md-preset-options:

Public MACE-POLAR-1 and SO3LR-Tauri weights
-----------------------------------------------

For download instructions and complete example files, see
:doc:`/getting_started/pretrained_md`.

The native presets support a single nonperiodic system. They report ASE
energies in eV, forces in eV/Å and atomic charges in elementary charge units.
Supply the molecular charge and spin multiplicity. The presets cover S, M and L for both MACE-POLAR-1 and the June 2026 Tauri release.

Convert each checkpoint once, using the publisher's Python environment
to decode its serialization format. The converter verifies the release file's
SHA-256 and writes ordinary tensors. Pass the two Python executables
created in :doc:`/getting_started/pretrained_md` to the installed CLI.

.. code-block:: bash

    enerzyme pretrained --reader .mace-reader/bin/python convert \
      mace-polar-1-s MACE-POLAR-1-S.model mace-1s.pt
    enerzyme pretrained --reader .tauri-reader/bin/python convert \
      so3lr-tauri-m-2606 so3lr-tauri-m-2606 tauri.npz

For SO3LR the source can also be the complete release directory or the
``params.pkl`` file inside that directory. Simulation uses the Enerzyme
environment. The native MACE interaction, symmetric product, spin updates,
Gaussian electrostatics,
So3krates attention and Tauri energy heads run in PyTorch.

Set the following keys in an existing simulation YAML to select MACE::

    Simulation:
      cuda: true
      dtype: float64
      pretrained:
        name: mace-polar-1-s
        checkpoint: mace-1s.pt
        grouped_interaction: true

On Hopper GPUs, frozen MACE-POLAR-1-S FP64 inference can group short-range
messages by receiver and sender species before the 512-channel projection.
The grouped path evaluates the checkpoint's scalar product as a cubic
polynomial and differentiates it analytically. It is enabled by default for
graphs with at least 100,000 directed edges and up to eight species. Set
:code:`grouped_interaction: false` to use the original tensor product.
The default receiver block sizes are 512 for grouped evaluation and 64 for
direct evaluation. An explicit :code:`atoms_per_block` sets both sizes.
The calculator retries direct evaluation if the grouped path runs out of
CUDA memory. For repeated MD steps, :code:`neighbor_list_skin: 0.4`
can reuse a padded neighbor list. Each step still applies the original
6 Å short-range cutoff. The default skin for MACE is zero.

For Tauri use these keys::

    Simulation:
      cuda: true
      pretrained:
        name: so3lr-tauri-m-2606
        checkpoint: tauri.npz
        precision: mixed
        lr_cutoff: 100.0
        neighbor_list_skin: 0.4
        attention_mode: auto
        attention_tables: true
        paired_attention: true

These are the Tauri inference defaults. The skin is in Å. Candidate neighbors
are rebuilt once an atom moves half the skin and filtered at the physical
cutoff on every call. Set the skin to zero to search at each step.
:code:`attention_mode: auto` retains activations when CUDA memory permits
and retries by recomputing them on allocation failure. Choose :code:`store`
for retained activations or :code:`recompute` for the lower-memory path.
CUDA inference with frozen FP32 or mixed-precision Tauri-S, M or L weights uses cubic Hermite
tables for at least 256 atoms and at most 16 species. The first layer stores
attention by element pair. The remaining layers tabulate their radial networks
and evaluate their environment-dependent angular filters from the current
coordinates at each step. The radial GPU kernel differentiates the same
interpolant used for energy. A new
atom ordering, molecular charge, spin or checkpoint invalidates the table.
Set :code:`attention_tables: false` to evaluate the radial networks directly.
With tables and retained activations, :code:`paired_attention` shares the
later layers' radial and angular filters between the two directions of each
neighbor pair with 190,000 to :math:`2^{24}-1` directed edges and fewer
than :math:`2^{23}` atoms. Distances
and repulsion are evaluated once per pair. Reversing a spherical harmonic
uses its degree parity. Queries, keys and messages keep their direction. GPU kernels sum messages and their first derivatives by atom.
Set :code:`paired_attention: false` to use the directed tabulated path.

The tables approximate a smooth radial function :math:`f` on 1,024 intervals
with spacing :math:`h`. At radius :math:`r=r_i+th` the value and slope are

.. math::

   H(t) &= (2t^3-3t^2+1)f_i + (t^3-2t^2+t)h f'_i\\
        &\quad+(-2t^3+3t^2)f_{i+1}+(t^3-t^2)h f'_{i+1},\\
   \frac{dH}{dr}&=\frac{1}{h}\frac{dH}{dt}.

The knots and slopes use the checkpoint's stored Bernstein coefficients.
Sharing a pair uses :math:`Y_{\ell m}(-\hat r)=(-1)^\ell Y_{\ell m}(\hat r)`.
For each :math:`\ell=1,\dots,4`, Tauri-L keeps two independent scores and
Tauri-S and M keep one. Sharing leaves those scores separate.
For a numerical control, compare the same coordinates with both options
off, then with tables alone and finally with both options on.

On a V100 with a 23,558-atom nonperiodic DHFR water box, the medians over
24 moving frames with Tauri-L were 1,243, 676 and 182 ms respectively
on PyTorch 2.13, and 1,197, 644 and 189 ms on 2.5. The latter two stages
measure different changes. The first adds interpolation and the second
also changes the activation storage decision. These are warm calculator
calls in mixed precision with a **12 Å long-range cutoff** and a 0.4 Å skin.
Keep the cutoff fixed when comparing results. The short run does not
establish long-term energy conservation or performance at 100 Å.

The Tauri long-range cutoff is in Å. Mixed precision forms displacements from
double-precision coordinates. GPU inference tiles the long-range pair sum
and its first derivatives. MACE tiles its local interaction by receiving atom
and recomputes edge tensors during the force calculation. Its 1-S scalar node
representations produce monopoles and couple only to scalar potential
channels, so the native preset uses one Gaussian site per nucleus.

MACE-M/L use directional tensor products and four Gaussian sites per nucleus
by default. For an isotropic field set :code:`electrostatics_backend: analytic`
under :code:`Simulation.pretrained`. This changes checkpoint predictions and
uses the direct pair kernel. See :ref:`polar-rotation-control`.

The same presets can be attached to ASE directly::

    from enerzyme.tasks.pretrained import pretrained_calculator

    atoms.info.update(charge=-3, multiplicity=1)
    atoms.calc = pretrained_calculator("mace-polar-1-s", "mace-1s.pt")
    forces = atoms.get_forces()

To repeat the reference comparison, set the environment variable for each
converted checkpoint you have and run the tests. For example, for both
large models::

    export ENERZYME_MACE_POLAR_1L="$PWD/weights/mace-polar-1-l.pt"
    export ENERZYME_SO3LR_TAURI_L="$PWD/weights/so3lr-tauri-l-2606.npz"

    pytest test/compatibility/test_public_md_weights.py

Use the same variable names ending in S or M for the small or medium releases.
The fixture contains a synthetic 16-atom molecular doublet with energy,
Cartesian forces and atomic charges from each model's official calculator.

.. _compare-public-calculators:

Compare two calculators
-----------------------

The following CPU check reuses the first frame of the bundled water
example and the MACE files from :doc:`/getting_started/pretrained_md`.
The two readers each evaluate the original geometry and a deterministic
perturbation. Run in a new directory containing the weights and reader.

.. code-block:: bash

   enerzyme examples water.extxyz --output sample.extxyz
   args=(--model mace-polar-1-s --precision float64 --device cpu --steps 0 sample.extxyz)
   enerzyme pretrained --reader .mace-reader/bin/python record \
     --backend upstream --checkpoint weights/MACE-POLAR-1-S.model \
     --output publisher "${args[@]}"
   enerzyme pretrained record --backend enerzyme --checkpoint weights/mace-1s.pt \
     --output native "${args[@]}"
   enerzyme pretrained compare publisher native --energy-mev 1e-5 \
     --force-max 1e-7 --force-rms 1e-7 --position-max 1e-8 --output gaps.json

For Tauri-M reuse the same ``sample.extxyz`` and supply the reader and
weights from the Tauri tutorial. The release reader enables JAX double
precision for both ``float64`` and ``mixed``, since both use double
precision coordinates. The Enerzyme calculator runs without JAX.
Use ``upstream`` for the CPU comparison. The publisher's
``upstream-flash`` backend requires a supported GPU.

.. code-block:: bash

   name=so3lr-tauri-m-2606
   args=(--model "$name" --precision float64 --device cpu --cutoff 100 --steps 0 sample.extxyz)
   JAX_PLATFORMS=cpu enerzyme pretrained --reader .tauri-reader/bin/python record \
     --backend upstream --checkpoint "$name" --output tauri-publisher "${args[@]}"
   enerzyme pretrained record --backend enerzyme --checkpoint weights/tauri.npz \
     --output tauri-native "${args[@]}"
   enerzyme pretrained compare tauri-publisher tauri-native --energy-mev 1e-5 \
     --force-max 1e-7 --force-rms 1e-7 --position-max 1e-8 --output tauri-gaps.json

In one CPU comparison across S, M and L, a water dimer and a 16-atom
charged doublet, the largest Cartesian force difference was
:math:`4.15\,10^{-12}` eV/Å or less in FP64. In mixed precision it
reached :math:`5.89\,10^{-5}` eV/Å. The comparison included the two
fixed poses and three independent steps of 0.1 fs per case. Choose
limits for the intended precision and molecule.

To compare short trajectories, supply an ASE file with initial momenta
and set ``--steps 3 --dt 0.1`` in both calls. Each calculator integrates
independently with Velocity Verlet. The comparison requires matching
species, masses, electronic state and fixed poses, plus the same long-range
cutoff for Tauri. A missing charge defaults to zero and missing multiplicity
to one. Set these explicitly in the input for charged or open-shell molecules.
Trajectories also
require identical initial momenta and time steps. ``fixed`` and
``trajectory`` in the JSON separate the two experiments. Limits apply
to the largest energy change in meV per atom, maximum and RMS Cartesian
force differences in eV/Å, and maximum Cartesian position difference
in Å. The command returns 1 if a limit is exceeded. The illustrative
budgets here are for small double precision controls. Each case lists
the two backends, precisions and field choices. When upgrading from the
older comparison script, record both sides again to capture this metadata.

.. _tauri-cutoff:

Match the Tauri potential before comparing kernels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``--cutoff`` on both sides. Enerzyme defaults to 100 Å. The
`Flash calculator <https://github.com/general-molecular-simulations/so3lr/blob/fde6adb21e596b213fa5cd6f0a67216d4ccb164b/so3lr/flash/calculator.py>`_
at this revision defaults to 12 Å when called directly. The two
calculations can use exactly the same pairs and produce different
forces. For :math:`r < r_c` the electrostatic kernel is

.. math::

   v(r) &= \operatorname{erf}(r/\sigma)/r,\qquad \sigma=4\,\mathrm{Å},\\
   \phi(r) &= v(r)-v(r_c)
     -[1-S(r;0.45r_c,r_c)]\,v'(r_c)(r-r_c).

The switch :math:`S` falls smoothly from one to zero over the indicated
interval. For :math:`r\ge r_c` the kernel is zero. The slope correction
changes forces inside the cutoff. Even the constant shift can affect
forces through the learned charges :math:`q_i(X)q_j(X)`. Dispersion
has a separate switch over the last 2 Å.

On the 16-atom anion below, every separation was at most 8.10 Å.
We varied only :math:`r_c` in Enerzyme FP64 and measured the change in
energy and in every Cartesian force component.

.. list-table::
   :header-rows: 1

   * - Tauri 2606
     - Energy at 100 Å minus energy at 12 Å (eV)
     - Maximum absolute component difference (eV/Å)
   * - S
     - -0.09496
     - 0.26767
   * - M
     - -0.06508
     - 0.33493
   * - L
     - -0.03499
     - 0.32421

**Check against the Flash equations.** We also ran the
`publisher engine <https://github.com/general-molecular-simulations/so3lr/blob/fde6adb21e596b213fa5cd6f0a67216d4ccb164b/so3lr/flash/engine.py>`_
on CPU with the three checked releases in float64 mode. This was an
adapted numerical control. We interpreted Pallas with JAX 0.6.2,
translated its memory operations and executed only active writes
when compacting neighbors. The older interpreter could overwrite an
active lane with a masked one. We checked the first neighbor list
against direct distances. This comparison excludes periodic systems
and provides no evidence about the compiled GPU kernels or their speed.

* At 12 Å the two molecules below gave ten matched geometries per
  release and molecule, including eight frames from the Enerzyme
  trajectory. Five more rotations of the anion per release brought
  the total to 75. Maximum absolute differences were
  :math:`9.87\times10^{-11}` eV and :math:`3.68\times10^{-8}` eV/Å
  per force component, rounded up. At 100 Å the initial anion alone
  agreed within :math:`1.91\times10^{-8}` eV/Å across releases.
* With both paths integrating independently at 12 Å, eight steps of
  0.25 fs gave at most :math:`5.75\times10^{-11}` Å difference in any
  coordinate. This checks a short trajectory only.
* Within Enerzyme on CPU, compare ``mixed`` and ``float32`` separately
  to ``float64``. For two fixed poses and those eight independent steps
  we used 0.1 meV/atom, maximum and RMS force component limits of
  :math:`10^{-4}` and :math:`10^{-5}` eV/Å, and a position limit of
  :math:`10^{-5}` Å. Mixed precision passed all six cases. FP32 passed
  five. On M the two fixed anion poses reached a maximum of
  :math:`1.0234\times10^{-4}` and RMS of :math:`1.5363\times10^{-5}`
  eV/Å, although the trajectory alone passed.

.. _polar-md-pair:

Check a converted field on a charged molecule
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On converted MACE-POLAR M and L, use
``--electrostatics-backend analytic`` with the Enerzyme backend to
measure the effect of changing the electrostatic field. This can
move predictions relative to the release. The default keeps the
published displaced-charge evaluation.

We used the original MD17 aspirin frame 0 and the charge −1, spin
doublet fixture in ``test/fixtures/pretrained_doublet.json``. In each
case draw velocities from the 300 K Maxwell distribution
(NumPy ``default_rng(8295)``, restarted for each system), subtract the
center-of-mass velocity and save one extended XYZ file. Keep the same
momenta for both implementations. The ``record`` command checks the
input and one Gaussian displacement (seed 77, 0.003 Å standard deviation
per coordinate), restores the input geometry, then integrates eight
velocity Verlet steps with ``--dt 0.25 --steps 8``.

All six default S, M and L comparisons passed on CPU in FP64. The
largest Cartesian force differences were :math:`1.98\times 10^{-12}`
eV/Å for the two fixed geometries per molecule and
:math:`4.09\times 10^{-12}` eV/Å across the trajectories. With the
analytic field all four M and L comparisons failed the same release
limits. Individual fixed-geometry force components changed by up to
:math:`6.11\times 10^{-3}` eV/Å. The :ref:`rotation control
<polar-rotation-control>` improved at the same time. Test force quality
against independent labels before selecting a different field. These
short traces establish neither label accuracy nor long-time stability.

.. _polar-shared-coefficients:

Time the same field on CPU
~~~~~~~~~~~~~~~~~~~~~~~~~~

A second test holds the displaced-charge evaluation fixed. Load the
published **MACE-POLAR-1-S, M and L** checkpoints and check the converted
state before timing. Selecting FP64 for execution is insufficient if the
constructor first rounded an offset or a Wigner tensor to FP32. Changing
the default dtype during loading exposed exactly this problem. Restoring
the stored values reduced the largest difference in Cartesian force
components from :math:`3.14\times10^{-8}` to
:math:`1.62\times10^{-12}` eV/Å on the rotated water dimer, the charged
doublet and the two MD molecules below. This check compares implementations
at **each** pose. Forces rotated back to the starting pose may still differ
within the released model.

Keep the checkpoint's coupling tables together with the fitted
weights. For an output :math:`d`, a cubic term takes the form

.. math::

   f_d(x)=\sum_{pijk} w_p U_{dijkp} x_i x_j x_k .

Changing the sign convention of path :math:`p` must also change the
sign of :math:`w_p`. In a check of the first product of the L release,
regenerating the FP32 tables with e3nn 0.5.6 changed the signs of 6 of
51 vector paths and 7 of 65 degree-two paths relative to the stored
tables. A state can therefore have the right shapes and still give
different forces. During construction Enerzyme skips unrequested final
outputs while preserving the intermediate angular momenta, the order
of the paths and the stored tables on load.

The same :ref:`symmetric contraction <eq-ir-symmetric>` used in a custom
recipe can form each lower-order coefficient once and apply the scalar
attribute at the point of use. To isolate its contribution we also ran
the converted potential with the original contractions. The first two
ratios divide each comparator's time by the optimized time. A value
above one favors the optimized path.

.. list-table::
   :header-rows: 1

   * - Model
     - Molecule
     - Original contractions
     - Publisher
     - Peak MiB, publisher / optimized
   * - S
     - Aspirin (21)
     - 1.300
     - 1.031
     - 1081 / 1086
   * - M
     - Aspirin
     - 1.547
     - 0.989
     - 1615 / 1361
   * - L
     - Aspirin
     - 1.778
     - 1.081
     - 2673 / 1778
   * - S
     - Buckyball catcher (148)
     - 1.186
     - 1.045
     - 2496 / 1644
   * - M
     - Buckyball catcher
     - 1.572
     - 1.074
     - 4366 / 2019
   * - L
     - Buckyball catcher
     - 1.700
     - 1.111
     - 9678 / 3015

Use ASE ``calculate`` directly with energy and forces, real-space
electrostatics, no stress, FP64, one thread and a fresh process per
model, path and molecule. After a probe call, time two passes over
frames 0–2 of MD17 aspirin or MD22 buckyball catcher. Each ratio is the
geometric mean of the two median-time ratios from opposite launch
orders. Memory is the larger process high-water mark including imports,
loading and an identical conversion step for every path. Timings exclude
setup. This short test used a Xeon Platinum 8260, PyTorch
2.13.0, e3nn 0.4.4 and MACE revision ``1f44a4b3``. M on aspirin lost
to the publisher in both orders. Retest close results at the intended
thread count and batch size.

Measure an ASE calculator on the target device
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the same timing entry point for a converted model and a publisher's
ASE calculator. It requires a CPU or CUDA ``device`` on the calculator.
This example uses a converted L checkpoint and a file of neutral singlet
geometries. Run the two calculators in separate processes when comparing
peak device allocations.

.. code-block:: python

   from ase.io import read
   from enerzyme.diagnostics import benchmark_ase
   from enerzyme.tasks.pretrained import pretrained_calculator

   frames = read("poses.extxyz", index=":")
   for atoms in frames:
       atoms.info.update(charge=0, multiplicity=1)
   calc = pretrained_calculator(
       "mace-polar-1-l", "weights/mace-polar-1-l.pt",
       device="cuda", default_dtype="float64", grouped_interaction=False,
   )
   result = benchmark_ase(calc, frames, rounds=7)
   print(result["median_ms_per_frame"], result["peak_allocated_GiB"])

Each timed round calls ``calculate`` on every frame. It includes the
neighbor construction and result transfer. The first frame and the
checks for finite energies and forces are outside these rounds. A missing
calculator setting is reported as ``None``. Check energy, forces and any
charge observables against the publisher on the same frames before
interpreting the times. Finite values alone can hide a conversion error.

For repeated evaluations, try the :ref:`frozen symmetric product
<recipe-symmetric-cubic>` on the same converted FP64 calculator.

.. code-block:: python

   from enerzyme.models.mp.recipe import prepare_frozen_products

   tables = prepare_frozen_products(calc.model)
   print(sum(tables.values()) / 2**20, "MiB in product tables")
   prepared = benchmark_ase(calc, frames, rounds=7)

Changing atom counts or neighbor lists does not require rebuilding
these tables. Compare the paired frames with the unprepared run and
include the one-time preparation cost in short trajectories.

We ran each calculator in a fresh process on a V100, then repeated the
three runs in reverse order. The publisher used MACE 0.3.18. All arms
used PyTorch 2.13.0, ASE 3.27.0, e3nn 0.4.4, FP64 and real-space
electrostatics. For each system, warm up on the three consecutive
geometries and take the median over seven rounds. The ratios divide
the reference time by the time with shared lower-order coefficients,
then take the geometric mean over the two process orders. These runs
used the ordinary converted calculator without the optional frozen tables.

.. list-table:: Energy and force time ratios for the public MACE-POLAR-1 releases
   :header-rows: 1

   * - System
     - Atoms
     - Publisher / shared (S / M / L)
     - Sharing disabled / shared (S / M / L)
     - L peak MiB, publisher / shared
   * - Aspirin
     - 21
     - 1.521 / 1.046 / 0.935
     - 1.003 / 1.068 / 1.062
     - 1,633 / 748
   * - Ala
     - 42
     - 1.469 / 1.078 / 1.089
     - 0.993 / 1.135 / 1.351
     - 2,691 / 1,078
   * - Buckyball catcher
     - 148
     - 1.118 / 1.086 / 1.162
     - 1.048 / 1.401 / 1.637
     - 8,122 / 1,502
   * - Double-walled nanotube
     - 370
     - 1.340 / 1.200 / 1.195
     - 1.116 / 1.472 / 1.672
     - 20,673 / 2,342
   * - HcgC
     - 545
     - 1.615 / 1.315 / OOM
     - 1.125 / 1.507 / 1.698
     - OOM / 2,216

The L model was slower on aspirin in both orders. At 545 atoms the
publisher ran out of memory twice for L, so only the within-port
comparison has a ratio. Peaks include all live PyTorch allocations
in the calculator process. On the matched frames, including two small
rotation controls, the maximum absolute differences were below
:math:`2.28\times10^{-13}` eV/atom, :math:`2.48\times10^{-11}` eV/Å
per force component and :math:`2.13\times10^{-13}` elementary charges.
These timings cover a single GPU family. Measure on the target device
and include setup when comparing short trajectories.

Combine frozen products with receiver sums
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On the same frozen calculator, also try summing the contributions of
adjacent edges that have the same receiver. Keep the context active
during the whole measurement.

.. code-block:: python

   from enerzyme.models.mp.nn.md_kernels import channel_product_kernels

   with channel_product_kernels("segmented") as counts:
       combined = benchmark_ase(calc, frames, rounds=7)
   print(counts["executed"], "of", counts["attempts"], "products ran")
   print(combined["median_ms_per_frame"])

Compare four paths on the same frames. Measure ordinary execution and
receiver sums alone before calling ``prepare_frozen_products``. Then time
the prepared model with and without receiver sums. For peak memory and
startup use a fresh process per path.

Can a short trajectory recover setup?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Measure every call in a new process. Multiplying a warm median by the
number of frames can miss a later compilation when an edge count crosses
a size boundary. In the 148-atom catcher the first such events occurred
at frames 5 and 12 (zero based). In the nanotube one occurred at frame 1.

Each entry below uses 24 consecutive geometries, the public weights
evaluated in FP64 on V100 and two opposite launch orders. Each process
serves one system, one model size and one implementation with separate
CUDA, Triton, Inductor and extension caches. Both calculate energies, forces and
charges and include ASE neighbor construction and transfers. The
combined path uses 64-receiver tiles, segmented sums and prepared
frozen products. Each ratio divides publisher time by combined time
and takes the lower of the two orders. The first ratio column compares
medians of calls 2–24. The total includes measured calculator loading,
preparation and all 24 calls. Both exclude imports, weight conversion
and the integrator. Peak allocated memory includes resident tensors.

.. list-table:: Public MACE-POLAR-1 on three molecular systems
   :header-rows: 1

   * - System
     - Calls 2–24, S / M / L
     - Total, S / M / L
     - L peak MiB, publisher / combined
   * - Aspirin
     - 1.485 / 1.152 / 1.106
     - 0.563 / 0.601 / 0.601
     - 1,633 / 375
   * - Buckyball catcher
     - 1.047 / 1.198 / 1.806
     - 0.552 / 0.540 / 0.726
     - 8,147 / 654
   * - Double-walled nanotube
     - 1.442 / 1.632 / 2.599
     - 0.661 / 0.730 / 1.188
     - 20,726 / 1,050

Only L on the nanotube recovered setup within these 24 calls in both
orders. Across 36 processes and 864 observations the largest component
differences between implementations were below
:math:`3.47\times10^{-13}` eV/atom, :math:`9.87\times10^{-12}` eV/Å
and :math:`1.40\times10^{-13}` elementary charges.

In the segmented kernel, edge and atom counts only bound loops and
index checks. Reusing code across those sizes reduced total time on
catcher and tube by factors of 1.13–1.43 relative to the earlier
combined implementation in two separate runs. The change had no
clear effect on aspirin. It did not consistently improve warm timing.
A separate warm ablation with three geometries per system gave
publisher / combined ratios up to 2.544 (geometric mean across orders).
Adding frozen products to segmented sums alone beat repeat variation
in four of nine cases in both orders. For L the tables retained
35.55 MiB but preparation used up to 84.52 additional MiB. A table
size limit only bounds stored tables.

One construction can reuse repeated e3nn programs while giving each
layer independent parameters, buffers and initialization draws. In two
separate runs, median calculator load times for S, M and L went from
2.18, 4.07 and 6.08 seconds to 1.41, 2.55 and 3.91 seconds. These
measurements used e3nn 0.4.4. Other code generation settings can disable
reuse. Check the actual startup cost on each installation.
