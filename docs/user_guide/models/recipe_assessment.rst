Evaluate a new potential
========================

Use ``enerzyme assess`` to decide which questions a **fixed design** has
answered. It accepts a named model, a Modelhub file or a standalone recipe.
Python also accepts the definition as a dictionary or a built model. The
command runs the model you supply. It never fits weights, edits your model
or chooses an architecture.

Start with the definition
-------------------------

.. code-block:: bash

   enerzyme assess schnet --block-backend recipe
   enerzyme assess my_model.yaml --json --output design.json

The first command needs no data. The second writes a new JSON file.
When no checkpoint is given, the loader uses seed 105. A pass at this
stage says nothing about test error, speed or stability over an MD run.

The report checks the output symmetry, permutation behavior, the force
path through the energy, static recipe rewrites where applicable and
local continuity at graph changes. An individual proof has a scope and
assumptions. For example, real arithmetic, ideal coefficients and a graph
that transforms with the input are stronger conditions than an actual
FP32 deployment provides. Use ``--symmetry 'SE(3)'`` when the task allows
a distinction between mirror images. The default ``E(3)`` includes inversion.

When an output needs review, read ``contracts.E.issues`` or
``contracts.Fa.issues`` when present. Each distinct failed premise gives
an ``operation``, affected ``actions``, a representative ``trace`` and
the number of live ``occurrences``. A componentwise L1 norm of a
Cartesian vector, for example, can preserve inversion while breaking
rotation. Follow the path to the head before modifying any input shared
with other operations. Force and compiler checks expose their own
``issues`` when a local cause is known. Unsupported code can leave a
check open without supplying a path.

For a recipe with a compiled layer plan, a transfer of these contracts
requires checking the actual lowered operations, layer descriptors and
runtime guards. See ``contracts.rewrites.layer_transfers`` for the
verified regions. A change to a descriptor invalidates the transfer.
Dynamic dispatch and mixed precision need separate evidence. See
:doc:`../operations/receiver_execution` for the memory schedules.

For a named Core that still runs its native implementation,
``native_layers`` checks just the static layer plan. It uses the
registered adapter as a trusted description of which fields each
projection consumes, checks the paths and shared weights on the live
model, and installs no new blocks on that model. It provides no proof
of an arbitrary native Python implementation. Changing a projection,
its activation, the schedule or a hook can invalidate the evidence.
Reassess the deployed model after an edit.

How much checking is enough?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Spend the next measurement on a decision the current evidence cannot
settle. A smaller certified upper bound can leave both predicted forces
and a model selection decision unchanged.

.. list-table::
   :header-rows: 1
   :widths: 30 42 28

   * - Observation
     - Next measurement
     - What would change the decision?
   * - A bias, count or normalizer survives deletion of an edge.
     - Inspect its path and probe the actual cutoff on a held-out trajectory.
     - A persistent work residual above the application limit.
   * - A force path is conditional.
     - Inspect ``sample.gradient_probe``. Check a second geometry near
       the reported operation before changing a derivative.
     - A missing contribution of relevant size.
   * - The same pose changes on another device.
     - Compare the repeat, edge reversal and cutoff diagnostics.
       Check identical stored weights and coefficients first.
     - A device gap larger than repeat noise and the chosen limit.
   * - A transformation error persists on both devices.
     - Try FP64 with the same coefficients, then rebuild only recognized tables.
       Recheck label errors after each change.
     - A useful reduction in error at an acceptable cost.
   * - The same design wins on one graph.
     - Measure training, frozen inference and memory over representative
       graph sizes, with identical controls for the baseline.
     - A gain that survives setup costs and the target workload mix.

Use :doc:`recipe_certification` for a specific remaining question. For
example, a measured violation already disproves a proposed limit on
that input. A slow all-orientation enclosure may be useful if the
samples meet the limit and a guarantee is required for a supported
fixed graph. Its cost and assumptions make it a poor first test of
a new architecture.

A specific design decision
--------------------------

Consider two scalar messages with the same parameters. Let :math:`b(r)` be a
radial basis, :math:`W` a learned matrix, :math:`c` a bias, and :math:`x_j`
the sender's features. A window :math:`w` at the graph radius :math:`r_c`
satisfies :math:`w(r_c)=w'(r_c)=0`.

.. math::

   m_{ij}^{(1)} = (W b(r_{ij})+c)\odot x_j,\qquad
   m_{ij}^{(2)} = w(r_{ij})\,m_{ij}^{(1)}.

Both respect rotations and permutations. With the first message a nonzero
bias can survive when the edge disappears, even if :math:`b(r_c)=0`.
With the second message both its value and first derivative go to zero
for bounded smooth inputs. The following example constructs one block
and changes only that choice. It runs in an installed copy of Enerzyme.

.. code-block:: python

   from enerzyme import assess

   design = {
       "schema": 1, "channels": 8, "num_rbf": 4, "cutoff": 5.0,
       "edge_convention": "receiver_i", "vectors": False,
       "blocks": {"exchange": {"ops": [
           ["filter", "linear", "rbf", "C"],
           ["neighbor", "sender", "x"],
           ["message", "mul", "filter", "neighbor"],
           ["total", "sum_receiver", "message"],
           ["next_x", "add", "x", "total"],
       ], "returns": ["next_x"]}},
       "schedule": ["exchange", "exchange"],
   }
   first = assess(design)
   print(first["contracts"]["E"]["status"])        # certified
   print(first["continuity"]["issues"][0]["witness"]["reason"])  # affine_bias

   ops = design["blocks"]["exchange"]["ops"]
   ops[2][2] = "weight"
   ops.insert(1, ["weight", "mul", "filter", "window"])
   second = assess(design)
   print(second["continuity"]["status"])           # guarded

Each issue gives the first operator path and a count. A proposed edit
needs a new accuracy check. For attention, follow the normalization
denominator too. Tapering the values alone can leave a changing set of
keys in the denominator. With an external neighbor cap, add
``--max-neighbors K`` to the static check to flag possible replacements
inside the cutoff. See :doc:`recipe_continuity_sources`.

What happened after training
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The source checkout includes two fixed versions of that block in
:file:`example/compiler/exchange_unwindowed.yaml` and
:file:`example/compiler/exchange_windowed.yaml`. Both use 32 channels,
24 radial features, the same block twice and 4,929 trainable parameters.
With separate initializations the window and the weights could both
change. For this comparison each pair started with identical parameter
tensors and used the same minibatches.

Both designs passed the E(3), permutation and force wiring checks. On
MD17 aspirin the unwindowed model exceeded a preselected
:math:`10^{-5}` kcal/mol contact work limit in all three training runs.
The windowed model passed that limit in all three. Both had 80 isolated
crossings out of 80 at 5 Å on the same consecutive held-out frames.

.. list-table:: Medians across seeds 2026, 2027 and 2028
   :header-rows: 1

   * - Measurement
     - Without window
     - With window
   * - Held-out energy MAE (kcal/mol per atom)
     - 0.155
     - 0.0845
   * - Held-out force MAE (kcal/mol/Å)
     - 6.32
     - 5.13
   * - Largest contact work residual (kcal/mol)
     - 2.50
     - 2.41e-13
   * - Largest force change at the finer probe (kcal/mol/Å)
     - 8.82
     - 5.19e-5
   * - Frozen energy and force step (ms)
     - 2.03
     - 2.49
   * - Force loss and backward pass (ms)
     - 4.19
     - 5.18

Here the window improved both errors at a cost of about 23% per frozen
step. It did not reduce every numerical residual. For example, the
median maximum force difference under symmetry controls went from
9.33e-4 to 9.56e-4 kcal/mol/Å. These are results on one molecule.
A tighter application budget for force error would change the verdict.

Each model trained for 3,000 AdamW updates on 950 structures. Validation
used 50 others and selected checkpoints by force MAE. The first 256
frames were reserved for label errors and contacts. The timing used
20 repetitions on each of frames 0, 64, 128 and 192 on a V100 in FP32,
before the cutoff kernel changes, with no CUDA Graph replay. See the
`experiment and commands <https://github.com/Benzoin96485/Enerzyme/blob/devel/scripts/uno_real_contacts.md>`_
for the exact split, units and reproduction steps.

Measure what matters to the application
---------------------------------------

Set limits in the units of the reference data **before** comparing
models. The values below illustrate the syntax. Pick the tolerances,
coordinates, splits, time step and compute budget for your task.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt \
       --dataset heldout.npz --frames 0 5 9 --dtype float64 \
       --limit force_mae=0.05 --limit symmetry_Fa=1e-6 \
       --trajectory unwrapped.npz --cutoff 5 \
       --limit contact_work=1e-5 --output evidence.json --json --require-pass

Keep the full holdout for accuracy. On a large dataset, specify a smaller
set of controls in advance. For example, if the holdout has 256 frames,

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt \
       --dataset heldout.npz --all-frames --control-frames 0 64 128 192 \
       --reference-device cpu --device cuda --repeats 10

All 256 frames still contribute to label errors. Only the four listed
frames contribute to transformations, device differences, graph changes
under those transformations and timing. They use their original dataset
indices. Python calls the option ``control_indices``. By default the
controls cover every selected frame. They are independent of trajectory
crossings. Use the same subset for both designs. A smaller set of controls
can miss a bad pose, even when accuracy is unchanged.

For example, two runs per setting in reversed order on the fitted EquFlashV2 example
below gave the following wall times, including loading and checks.
The 16 controls used indices ``0, 16, ..., 240``. Both arms read the
same labels on 256 aspirin frames and used the same FP64 weights.

.. list-table::
   :header-rows: 1

   * - Controls
     - CPU, one thread
     - V100
     - Force MAE
     - Largest force symmetry error
   * - 256
     - 37.1–39.6 s
     - 46.8–48.1 s
     - 2.56552
     - :math:`1.87\times10^{-6}`
   * - 16
     - 7.22–7.30 s
     - 8.71–8.72 s
     - 2.56552
     - :math:`1.70\times10^{-6}`

Both error columns are in kcal/(mol Å). With a limit between these two
maxima the reduced check would miss a violation. These times include
diagnostics and synchronization on single molecules. Use ``median_ms``
to compare the potential execution time.

* **Inputs.** A dataset is graph JSON, JSON Lines, XYZ, extended XYZ or
  NPZ with ``R[frames,atoms,3]`` and ``z[atoms]``.
  Optional labels are total energy ``E`` and forces ``Fa`` in graph JSON,
  ``energy`` and ``forces`` in extended XYZ, or ``E`` and ``F`` in NPZ.
  The first frame is selected by default. Use ``--all-frames`` explicitly.
  Explicit edges use ``idx_i`` and ``idx_j`` and optional Cartesian
  sender image offsets. See :doc:`recipe_certification`. The default
  isolated graph contains every directed non-self pair.
* **Build a sparse graph.** For coordinates without edges add
  ``--graph-radius 5.1`` to construct an uncapped list at 5.1 length
  units. The radius must cover the initial short-range cutoff. For a
  recipe using the full input list (``edge_set: lr``), the chosen radius
  also declares the external boundary to the continuity checker.
  ``--cutoff`` selects which boundary to probe on a trajectory. It does
  not set the input radius.

  A periodic NPZ uses a fixed ``cell[3,3]`` or one lattice per frame
  (``cell[frames,3,3]``), with lattice vectors as rows. The default is
  periodicity in all three directions. For slab or
  wire inputs specify ``pbc[3]``. Extended XYZ can supply cell and flags
  per frame. Build each list once on CPU in FP64 and keep those rows
  for the device and symmetry comparisons. These test the evaluation
  on a common graph. For graph changes see the separate trajectory
  experiment, which supports isolated or fully periodic systems.

  .. code-block:: bash

     enerzyme assess enerzyme/config/recipe_mattersim_v1_1m.yaml \
         --dataset snapshots.npz --graph-radius 5.1 --frames 0 50 100 \
         --device cuda --reference-device cpu --json

* **Units.** The loader takes EMA weights when present unless you choose
  ``--weights stored``. For predictions :math:`(E,F)` the reported
  comparisons use :math:`\hat E=sE+t` and :math:`\hat F=sF`.
  Set ``--energy-scale`` and ``--energy-shift`` to numbers or explicitly
  select ``--energy-scale std --energy-shift mean`` for checkpoints with
  those scalar training statistics. Defaults are 1 and 0. Use identical
  length units throughout. For a built model the caller owns the weights
  and normalization. A seeded initialization skips label errors.
* **Error.** For :math:`B` frames with :math:`N_b` atoms each,
  ``energy_mae_per_atom`` is
  :math:`B^{-1}\sum_b|\hat E_b-E_b^\star|/N_b` and ``force_mae`` is
  :math:`\sum_{b,i,k}|\hat F_{bik}-F^\star_{bik}|/(3\sum_b N_b)`.
  For each label, ``sample.label_witnesses`` records the frame and signed
  residual with the largest absolute value (per atom for total energy,
  per component for forces, with zero-based atom index and Cartesian
  axis). Report different training seeds and holdout splits separately.
* **Symmetry.** One reproducible rotation per control frame, translation,
  atom and edge reordering and, for E(3), inversion
  measure sensitivity. ``symmetry_E`` is the largest absolute energy
  change. ``symmetry_Fa`` is the largest Frobenius norm of the force
  difference after undoing the transformation. The worst frame and
  action are in ``sample.symmetry_witnesses``. Inspect
  ``sample.control_maxima`` for individual controls. In particular
  ``repeat_E`` and ``repeat_Fa`` measure repeated execution at exactly
  the same pose. They expose reduction noise separately from the
  transformed inputs. Each force maximum includes the atom count and
  original force norm (``reference_norm``, largest ensemble member).
  Neither rescales your limit. Check ``sample.nonzero_force_controls``.
  If every tested pose gives zero force, ``zero_force_controls`` asks for
  review. Try an off-equilibrium input and check the output head.
* **Devices.** Add ``--device cuda --reference-device cpu`` to evaluate
  the original pose on both targets. The copy uses the same weights,
  coefficient tensors, graph and input precision. For the identity pose
  on each control frame, ``device_E`` is the maximum absolute energy difference
  and ``device_Fa`` the maximum Frobenius norm of the force difference
  across devices. Both use your requested units. Inspect
  ``sample.device_witnesses`` for the worst frames. Only the target named
  by ``--device`` contributes to the timing.
* **Missing force terms.** If the force contract is conditional,
  ``sample.gradient_probe`` inspects the first control graph in a CPU
  FP64 source copy. For a detached value :math:`q(R)` it evaluates the
  omitted term :math:`-s(\partial q/\partial R)^T(\partial E/\partial q)`.
  Several sites are processed in reverse order, including their effect on
  earlier sites. ``omitted_Fa`` is the Frobenius norm of their sum in
  the requested force units. Unsupported paths report a reason. A single
  branch leaves the contract open. For interpolation also inspect the
  number of singular rows held fixed (``held_poles``).

  For example, on the first original MD17 aspirin frame, seed 105 in
  :file:`enerzyme/config/recipes/sparse_attention.yaml`, changing only the
  denominator constant from :math:`10^{-12}` to :math:`10^{-2}` changed
  this norm from :math:`3.08\times 10^{-12}` to :math:`0.0304` in model
  units. The same static warning calls for different levels of attention
  in the two cases. For a slope check use :doc:`recipe_numerics`.
* **Discrete graph changes.** For an unmodified initial Distance and
  RangeSeparation pair with a strict cutoff, ``cutoff_flips`` is the
  largest number of directed rows that changed membership in one
  comparison on one frame. The monitor compares input conversion to
  the supplied FP64 coordinates on CPU. It also compares the rotation,
  translation, inversion when requested and the optional reference
  device to the original target pose. For two distance arrays it counts
  :math:`\sum_e |\mathbf{1}_{d_e<r_c}-\mathbf{1}_{d'_e<r_c}|`.
  ``sample.neighborhood`` reports totals by comparison and one witness.
  It sees only supplied candidates. It cannot recover an edge dropped
  before the model, or certify inner caps and subgraphs. An empty list
  or unsupported geometry leaves this measurement unavailable.

  For example, a pair separated by :math:`5-10^{-8}` Å is inside a 5 Å
  radius in FP64. Converting the coordinates 0 and :math:`5-10^{-8}` to
  FP32 puts the pair exactly at 5 Å, changing both directed rows. A
  taper can still make the energy and force effects negligible. Set
  ``--limit cutoff_flips=0`` only when preserving membership itself
  matters. Inspect symmetry errors and probe physical crossings separately.
* **Topology.** Use a separate trajectory NPZ with unwrapped ``R``,
  ``z`` and optionally a fixed lattice or one ``cell`` per frame.
  The tool finds crossings along straight segments between frames,
  including exits followed by reentry. The actual path between saved
  frames can differ. The built-in evaluator rebuilds an uncapped graph
  on a private FP64 copy. For a radius shared by several paths, an
  observation belongs to the full model. A custom graph needs the
  ``evaluate`` callback of ``calibrate_continuity``.
* **Cost.** Add ``--device cuda --repeats 20 --mode frozen`` to time
  energy and forces with frozen weights. By default the observations
  use that same frozen model. ``eval`` retains parameter gradients.
  ``train`` keeps observations in evaluation mode and times a separate
  training copy including backpropagation through
  :math:`\operatorname{mean}(E^2)+\operatorname{mean}(F^2)` with no
  optimizer step. ``median_ms`` is the median of per-graph medians
  after warmup. ``incremental_peak_mib`` is the largest incremental
  CUDA allocation above the warm state. CPU memory stays unmeasured.
  Graph construction, loading, checking and compilation are outside
  the timed steps. Time one size range at a time.

For a crossing at :math:`R_*`, let :math:`R_\pm=R_*\pm\epsilon D`
with frame displacement :math:`D`. The two contact metrics below take maxima
over the finest isolated probes. They estimate changes across a finite
interval.

.. math::

   J = \left|\hat E_+-\hat E_-+
        \epsilon\,\langle \hat F_++\hat F_-,D\rangle\right|,
   \qquad \Delta_F=\max_{i,k}|\hat F_{+,ik}-\hat F_{-,ik}|.

``contact_work`` reports :math:`J` and ``contact_dF`` reports
:math:`\Delta_F`. Compare the two probe sizes in ``contacts.summary``.
A shrinking force difference is expected even for a smooth changing
force. On a large trajectory, ``--max-probes 0`` counts all crossings
without evaluating the potential. A positive budget probes the first
K in time order. Partial coverage prevents a pass and a cumulative
energy attribution. Missing events carry no evidence of smoothness.

Check a changing crystal cell
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An image of an atom can cross a radius even when all atomic forces
stay zero. For example, a single atom with an interaction energy
:math:`\max(5-|H_1|,0)` per reciprocal pair of first images has
continuous energy at 5 Å. Its stress changes by :math:`1/(8\cdot 10)`
if the other two orthogonal lattice lengths are 8 and 10 Å.

.. code-block:: bash

   enerzyme assess my_crystal.yaml --checkpoint trained.pt \
       --trajectory strained.npz --cutoff 5 --stress \
       --limit contact_work=1e-5 --limit contact_dstress=1e-5

Provide unwrapped Cartesian ``R``, stable atom order and the same lattice
basis convention in every frame. Use ``cell[frames,3,3]`` to vary the
lattice. This requests stress automatically for the contact measurements.
Add ``--stress`` to check the stress contract, to probe a fixed cell or
to include stress in dataset measurements. The two uses of a frame are
independent. Dataset errors use the recorded geometry. Contacts use
interpolated geometries on each side of a crossing.

Write :math:`H` for the row lattice and :math:`V=|\det H|`. Positions
and lattice rows interpolate linearly with slopes :math:`D` and
:math:`B`. For the full right-strain stress :math:`\sigma` below,
the derivative at fixed Cartesian positions and the work residual are

.. math::

   G &= H^{-\mathsf T}(V\sigma+R^\mathsf T F),\\
   J &= \left|E_+-E_-+\epsilon\langle F_++F_-,D\rangle
         -\epsilon\langle G_++G_-,B\rangle\right|.

Removing the atomic virial from :math:`V\sigma` prevents counting
atomic work twice. ``contact_dstress`` measures
:math:`\max_{ij}|\sigma_{+,ij}-\sigma_{-,ij}|`, separately from atomic
forces. Inspect ``contacts.worst_dstress`` for the frame, pair, image
and both probe sizes. Use stress in energy per volume, positive in
tension. A custom ``evaluate(positions, cells)`` must return energy,
atomic forces and the full stress. A changing cell exchanges work.
The fixed-cell energy balance does not apply.

Multiple contacts can have exactly the same crossing time. In strain
mode the tool checks the entire group once when the changed pairs match
that group exactly and no other switch lies inside the probe. A group
that straddles the probe budget remains unresolved. The three contact
metrics include these combined observations. An excess can fail a limit,
but cancellation prevents a small group result from clearing any
individual contact. ``contacts.coincident_groups`` counts the measured
groups and ``contacts.isolated`` still counts single contacts only.
A group witness records its size and up to eight members. The full
membership is available in ``calibrate_continuity``.

Separate the input list from the Core cutoff
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A radial gate on a message protects that message only. The original
pairs can also feed electrostatics or dispersion after the Core.
For example, abruptly ending a charge interaction at input radius
:math:`R` can remove :math:`k q_i q_j/R` of energy even if every neural
message and its first derivative vanish there.

For an isolated molecule, the contact evaluator keeps all pairs when
a readout consumes the original list. Check ``continuity.input_pair_consumers``
and ``contacts.input_pairs``. A sparse graph supplied without a coverage
contract leaves ``input_pair_coverage`` open for these layers. For a
finite input list use ``--graph-radius`` and select each boundary
separately with ``--cutoff``. A short list produces a
``truncated_pair_term`` warning. A term with unknown behavior at the
list boundary stays open. The check covers truncation by the given list.
An internal field cutoff may need its own probe.

For a reproducible example, move O along :math:`(r,0.1,0.12)` with
C at the origin and H at :math:`(1.09,0,0)`. Use successive values
:math:`r=4.87, 5.13, 5.82, 6.17, 6.9, 7.1` in Å. With seed 105 and
``enerzyme/config/recipe_schnet.yaml`` including electrostatics and D3,
the maximum fine work residual at 5 Å was :math:`9.1\times10^{-16}`
with all pairs. Truncation at 5 Å raised it to 0.0333. Moving the input
cutoff to 7 Å restored the small residual at 5 Å but produced 0.0236 at
7 Å. The values are in model energy units, with untrained weights.

For periodic inputs the built-in probe needs a finite list radius for
these terms. For a model reading the cell or PBC flags directly, use
``--stress`` or a callback that supplies those fields. Image offsets
alone cannot represent a volume-dependent tail correction.

Compare training gradients across devices
------------------------------------------

A small energy error can hide a large error in the gradient of a force
loss. Request a second device in ``train`` mode. For example, use a
standalone recipe with several angular paths.

.. code-block:: bash

   enerzyme assess enerzyme/config/recipes/weighted_paths.yaml \
       --device cuda --reference-device cpu --mode train \
       --dataset heldout.npz --frames 0 5 9 --repeats 10 \
       --limit device_dL=1e-4 --json

Use the tolerance appropriate for the objective and parameterization.
Each control graph gives a step with the original trainable parameters
and no optimizer update. The two targets receive the same weights,
input graph and tables. With ``--stress`` the indicator :math:`s` below
is one, otherwise it is zero. The probe uses model units, before label
conversion.

.. math::

   L = \operatorname{mean}(E^2)+\operatorname{mean}(F^2)
       +s\|\sigma\|_F^2,\qquad
   g_k=\partial_{\theta_k} L,\qquad
   d(g,h)=\max_k \frac{|g_k-h_k|}{1+|h_k|}.

Forces :math:`F=-\partial_R E` enter this derivative through
:math:`-\partial_\theta\partial_R E`. The ``device_dL`` metric is the
largest :math:`d` over the controls, with :math:`h` on the reference
device. ``repeat_dL`` takes the first result as :math:`h` and repeats
on the target device. Inspect ``sample.training_gradients`` for the
original frame, tensor name, flat index, both entries and
:math:`\|g-h\|_2/\|h\|_2` on that frame. Budget checks cover the
requested probe. A supervised loss or a different scaling can give
different gradients.

The check runs outside the timed steps. On each graph it compares a
single reference step with ``max(2, repeats)`` target steps and records
the worst case, including its zero-based repetition. Repetitions are
executions of one input. They do not increase the number of independent
validation graphs. The default checks two steps without timing.
Different active parameters, stochastic execution, changed buffers or a
zero reference gradient leave the training comparison open. Matching
random seeds on two devices does not establish identical dropout masks.
The symmetry and label observations still use evaluation mode.

For example, on the untrained ``weighted_paths.yaml`` above (seed 105)
we held MD17 aspirin frames 0, 51, 100, 250 and 300 fixed. With a V100
in FP32, 9 of 75 repetitions exceeded :math:`d=10^{-4}` against the
first step of each frame (16 steps per frame, 15 comparisons).
With the :doc:`channel contraction <recipe_irreps>` enabled, 19 of 75
did. Deterministic PyTorch with ``CUBLAS_WORKSPACE_CONFIG=:4096:8``
gave identical repeats in a shorter control (4 steps per frame). Yet
8 of those 20 steps still exceeded that limit against the CPU. Casting
the stored tensors to FP64 reduced the largest device and repeat
discrepancies to :math:`2.3\times10^{-12}` and :math:`2.6\times10^{-12}`.
The counts describe this run. Use them to decide which control to run
next, never as failure probabilities on new geometries.

Isolate the cost of acceleration
----------------------------------

Use ``--mode md`` to run the frozen potential with MD kernels enabled.
Every selected frame contributes to label errors as before. On each
control frame the evaluator also runs the same weights, graph, device
and precision with MD kernels disabled. A kernel may fall back when the
device, data type or operation is unsupported.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt --device cuda \
       --dataset heldout.npz --frames 0 5 9 --mode md --repeats 10 \
       --limit kernel_Fa=1e-4 --limit median_ms=5 --json

``kernel_E`` and ``kernel_Fa`` measure the largest same-device changes in
total energy and the Frobenius norm of the force difference. With ``--stress``, ``kernel_stress`` adds
the largest Frobenius norm of the stress difference. Inspect the original
frame numbers in ``sample.kernel_witnesses``. Compare these changes to the
repeat noise. ``--reference-device`` measures a separate hardware change.

With timing enabled, the output records both times for each graph.
The median of their ratios (disabled time divided by enabled time) is
``sample.timing.median_speedup``. A value below one means that enabling
the kernels slowed down the median case. The latency and memory budgets
apply to the enabled execution. No CUDA Graph capture or neighbor-list
construction is included. For end-to-end MD see
:doc:`../operations/receiver_execution`.

Include periodic stress
-----------------------

A force check can miss an error in the derivative with respect to the
cell. For a fully periodic structure use the same graph, cell and image
vectors for the energy, force and stress checks.

.. code-block:: bash

   enerzyme assess my_crystal.yaml --checkpoint trained.pt \
       --dataset crystal.npz --all-frames --graph-radius 5 --stress \
       --device cuda --reference-device cpu --repeats 10 \
       --limit stress_mae=1e-4 --limit device_stress=1e-5

Use one cell per structure. NPZ accepts a fixed ``cell[3,3]`` or
``cell[frames,3,3]``. JSON and extended XYZ supply a cell per frame. Choose the list
radius to cover the potential. Explicit graphs need both endpoints
and a Cartesian ``offsets[edges,3]`` array, including zero rows.
For label errors, supply ``stress[frames,3,3]`` in NPZ, one ``stress``
matrix per JSON frame, or an ASE stress in extended XYZ. Use positive
tension and energy per volume, for example eV/Å³. ``--energy-scale``
multiplies stress by the energy factor, with length units held fixed.
A constant energy shift has no derivative.

For Cartesian positions :math:`R`, cell :math:`C` and Cartesian image
vectors :math:`D` stored as rows, apply the same right deformation
:math:`I+\epsilon` to all three arrays at fixed edge indices. Then

.. math::

   \sigma = \frac{1}{|\det C|}\frac{\partial E}{\partial\epsilon}
     = \frac{-R^\mathsf{T} F + C^\mathsf{T}\partial_C E
               + D^\mathsf{T}\partial_D E}{|\det C|}.

The partial derivatives treat the three arrays as independent, even
if the image vectors were first computed from the cell. This counts
the image derivative once. ``stress_mae`` averages absolute component
errors over all nine entries and all selected frames. Symmetry,
repeat and device comparisons use the largest Frobenius difference
on the control frames. Under an orthogonal transformation :math:`Q`
the expected tensor is :math:`Q\sigma Q^\mathsf{T}`. No symmetry of
the stress matrix is imposed.

Use ``assess(model, stress=True, ...)`` in Python. For evaluation alone
call ``energy_forces_stress(model, batch)`` from ``enerzyme.models.mp.stress``
with gradients enabled. A standard terminal force layer can share the
energy reverse pass across all three derivatives. Hooks or a custom
force layer keep the original call. Set ``model.train()`` to propagate
a loss through the derivatives. For a custom force predictor the formula
assumes that its forces equal :math:`-\partial_R E`. Check this condition
before interpreting stress. The separate ``certify`` command accepts stress
only in its static contract. Neither the local derivative nor the contract
establishes continuity across a change of neighbors.

Use the result in a workflow
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 14 42 44

   * - Status
     - Meaning
     - Next decision
   * - ``fail``
     - A measured quantity exceeds a supplied limit.
     - Inspect ``exceeded``, the original values and the witness. Missing
       evidence remains visible.
   * - ``review``
     - A required measurement is missing, coverage is incomplete or a
       source rule remains open.
     - Inspect ``missing`` and ``review``. Distinguish unsupported operators
       from an observed defect.
   * - ``pass``
     - The requested limits and source checks passed within scope.
     - Check which limits, targets, samples and assumptions were recorded
       before making a claim.

With ``--require-pass``, a review or failure exits with code 1. An invalid
request exits with code 2. Each JSON report contains the model digest,
limits, parameter count and, when measured, input and label digests,
hardware and numeric settings. Compare reports from matched experiments.

For example, keep the inputs and limits fixed while comparing two
complete definitions. These two commands run without a checkpoint.
The result includes changes in the source contracts and the number
of trainable parameters. The models have different initial weights.

.. code-block:: bash

   enerzyme assess schnet --block-backend recipe --output baseline.json
   enerzyme assess painn --block-backend recipe --baseline baseline.json \
     --output evidence.json --json

With labels or timing, ``comparison.candidate_minus_baseline`` also
contains signed differences in each measured metric. A negative value
means a smaller error, lower latency or lower peak allocation. Read the
individual verdicts first. The comparison has no aggregate score.

.. code-block:: python

   import json
   from pathlib import Path
   from enerzyme.diagnostics import compare_assessments

   baseline = json.loads(Path("baseline.json").read_text())
   candidate = json.loads(Path("evidence.json").read_text())
   changes = compare_assessments(baseline, candidate)
   print(changes["candidate_minus_baseline"])

The helper rejects changes of limits, input radius, neighbor cap, graphs,
labels, control frames, weight freezing, timing mode, target, reference target or
precision. Use one comparison per target. Match training effort, reference units and data provenance
independently. A speedup on a V100 needs a fresh
measurement on another GPU. An out-of-memory result is a capacity limit.

On 256 held-out aspirin frames the same EquFlashV2 checkpoint gave
the following maximum force differences (kcal/mol/Å). The controls use
the Frobenius norm over the 21 atoms. Each row compares a CPU and a
V100 at the same precision and evaluates the symmetry controls on the
V100. The third repeats the experiment with regenerated coefficients.

.. list-table::
   :header-rows: 1

   * - Execution
     - CPU vs V100 at fixed pose
     - Worst symmetry control
   * - FP32
     - 6.46e-4
     - 1.08e-3
   * - Cast to FP64
     - 1.13e-12
     - 1.87e-6
   * - FP64 with six Wigner tables rebuilt
     - 1.02e-12
     - 2.54e-12

The cast made the two devices agree much more closely. The residual
rotation error required a separate coefficient check. The force MAE
remained 2.566 kcal/mol/Å to the displayed precision in all three cases.

Why did a force control fail?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run this only when a discrepancy is worth investigating. Use an FP32
candidate with a dataset. Keep the original budget.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt --dtype float32 \
       --dataset heldout.npz --all-frames --compare-fp64 --limit symmetry_Fa=1e-5

``sample.fp64_control`` selects the frame, action and member with the
largest observed transformation error. For that pair let :math:`d_p(X)`
be the transformed forces pulled back to the original frame, minus the
original forces, at precision :math:`p`. Here :math:`X` contains both
poses, including image offsets. Let :math:`Q` round both inputs to FP32.
Two FP64 evaluations of the pair on the target device give

.. math::

   d_{32}(X) = \underbrace{d_{64}(X)}_{\text{promoted}}
       + \underbrace{d_{64}(QX) - d_{64}(X)}_{\text{input rounding}}
       + \underbrace{d_{32}(X) - d_{64}(QX)}_{\text{execution}}.

The report stores norms in your force units. The vectors can cancel.
Promotion preserves stored weights and coefficients. Input rounding can
change a neighbor list. Execution includes dispatch, reduction noise
and changes in internal cutoffs. These diagnostics never change a verdict.

For example, in three 21-atom aspirin frames with untrained weights
(seed 105), ``chiral_moment.yaml`` gave a force difference of 0.0434
under inversion. It persisted in FP64, as expected for a signed volume.
Choose the symmetry group from the physics of the task. A similar
translation error (0.0425) in ``frame_response.yaml`` fell below
:math:`4\times10^{-16}` on promotion. Its cause was normalization of
a roundoff residual in a complete neighborhood. After checking the
:doc:`neighbor set <recipe_graphs>` the worst FP32 difference over
all controls was :math:`2.6\times10^{-7}`. Neither observation measures
prediction accuracy.

When a rotation limit fails, replay the same frames with the same
checkpoint in FP64. A cast retains rounding already stored in fixed
coefficients. To test its contribution, call ``rebuild_precision_tables``
on a copy and remeasure both symmetry and label errors. The
:doc:`public variant checks <recipe_public_variants>` include such a
control. For a deeper investigation use :doc:`recipe_trace` or
:doc:`recipe_rotation_selection`. A single bound for one graph cannot
establish test accuracy or stable dynamics for another trajectory.
