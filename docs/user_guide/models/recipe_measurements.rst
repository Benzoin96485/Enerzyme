Measure accuracy, continuity and stress
========================================

Use :ref:`the assessment verdict <assessment-verdict>` to decide which
measurement needs attention. For a single geometry see
`Input fields and metric definitions`_. For a trajectory see
`Probe a changing neighbor list`_ or `Include periodic stress`_.

Choose the data and limits
---------------------------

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

For example, two runs per setting in reversed order on the
:doc:`fitted EquFlashV2 model <recipe_public_variants>` gave the following
wall times, including loading and checks.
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

.. _assessment-inputs:

Input fields and metric definitions
-----------------------------------

* **Inputs.** A dataset is graph JSON, JSON Lines, XYZ, extended XYZ or
  NPZ with ``R[frames,atoms,3]`` and ``z[atoms]``.
  Each NPZ frame describes one system. An optional ``N`` must equal
  its atom count and ``batch_seg`` must assign all atoms to system
  zero. Split a packed batch before assessment. Otherwise a pair from
  different systems could be mistaken for a contact.
  In NPZ, give molecular charge ``Q`` and spin ``S`` as scalars or
  one value per frame, optionally with a trailing singleton dimension.
  Supply ``Q_init_a``, ``S_init_a``, ``cluster_ids`` and ``hoh_o_mask``
  as ``[atoms]`` or ``[frames,atoms]``. The graph fingerprint includes
  these inputs. Set them explicitly when comparing electronic states.
  Optional labels are total energy ``E`` and forces ``Fa`` in graph JSON,
  ``energy`` and ``forces`` in extended XYZ, or ``E`` and ``F`` in NPZ.
  Extended XYZ headers use ``charge`` and ``multiplicity``. For example,
  write ``charge=1 multiplicity=2`` for a singly charged doublet.
  Reserve ``Q`` and ``S`` for NPZ and graph JSON.
  When converting extended XYZ to NPZ, store the total charge in ``Q``
  and use ``S = multiplicity - 1``. For example, a triplet has ``S = 2``.
  Remove the extended XYZ fields ``charge``, ``spin`` and ``multiplicity``
  from the NPZ. Keep only one copy of each array. A labeled NPZ uses
  ``F`` even if your graph JSON used ``Fa``. Unrelated metadata can stay.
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

  For an uncapped short-range model with an atomic readout, a supplied
  molecular list can omit entire interactions yet pass a translation
  test. The check expects each directed pair strictly inside the first
  cutoff once. It counts interior neighbors before rebuilding a sparse
  reference list. Missing or repeated rows leave ``input_pair_coverage``
  open. A sparse input also needs a known range. For example, two
  range selection layers can prevent the checker from identifying a
  single relevant cutoff. Supply all directed pairs to remove this
  ambiguity. The measured errors still describe the graph you supplied.
  External neighbor caps and directed edge readouts have separate
  contracts. To check the full neighborhood,
  omit ``idx_i``, ``idx_j`` and ``offsets`` and use ``--graph-radius``.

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
  For three or more atoms the shuffle must differ from the original
  and reverse orders. When a seeded draw repeats either order, a
  cyclic shift supplies a distinct probe. ``sample.cyclic_shuffles``
  counts substitutions and ``shuffle_shift`` on the worst shuffle
  records the shift when applicable. Repeat older assessments if the
  probe sets differ. These checks sample permutations. They do not
  establish invariance for all permutations.
  A singleton admits no atom permutation and a pair has no third
  order beyond identity and reversal. Reversing an edge list can
  also leave every endpoint and image offset unchanged at input
  precision. ``sample.skipped_permutations`` counts those cases.
  Limits for a named permutation use only frames that exercise it.
  If none do, the requested measurement is missing. Use a larger
  molecule or a graph with distinguishable rows to check it.
  If every tested pose gives zero force, ``zero_force_controls`` asks for
  review. Try an off-equilibrium input and check the output head.
* **Devices.** Add ``--device cuda --reference-device cpu`` to evaluate
  the original pose on both targets. The copy uses the same weights,
  coefficient tensors, graph and input precision. For the identity pose
  on each control frame, ``device_E`` is the maximum absolute energy difference
  and ``device_Fa`` the maximum Frobenius norm of the force difference
  across devices. Both use your requested units. The comparison uses both
  original-pose calls on the target against one prediction on the reference.
  A difference can include target repeat noise. Inspect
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
  With mixed precision, ``distance_dtype`` records any change from the
  input dtype before the predicate. Forming distances in FP64 does not
  guarantee an FP64 comparison.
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
  Contact and swap probes use neighboring rows in file order.
  ``--frames`` and ``--control-frames`` select dataset rows only.
  For a held-out trajectory, export a contiguous interval with its
  original ``index`` IDs. Check the order and time spacing at the
  source. The IDs help detect overlap with fitting, but cannot
  establish timing. Baselines must use the same ordered trajectory
  file. The comparison checks its full checksum and frame count.
  The tool finds crossings along straight segments between frames,
  including a brief entry and exit between two outside frames.
  At a strict cutoff a pair exactly on the boundary is outside.
  Distances 4.99, 5.00 and 5.01 Å at a 5 Å cutoff therefore give
  one exit on the first segment. Reversing the frames gives one entry
  on the second. A tangent from outside causes no change.
  The actual path between saved frames can differ.
  Charge, spin, initial atomic values, group labels
  and water roles must stay fixed during interpolation. The built-in
  radius evaluator rebuilds an uncapped graph on a private FP64 copy.
  For an external cap use :ref:`neighbor-swap-probes` separately.
  For a radius shared by several paths, an
  observation belongs to the full model. A custom graph needs the
  ``evaluate`` callback of ``calibrate_continuity``.
* **Cost.** Add ``--device cuda --repeats 20 --mode frozen`` to time
  energy and forces with frozen weights. By default the observations
  use that same frozen model. ``eval`` retains parameter gradients.
  ``train`` keeps observations in evaluation mode and times a separate
  training copy including backpropagation through the selected
  objective without an optimizer step. ``median_ms`` is the median of
  per-graph medians after warmup. With ``--train-batch-size N`` it
  measures one collated batch of N selected controls per step. Keep
  the batch size fixed when comparing two reports. See
  :doc:`recipe_devices` for label weighting. ``incremental_peak_mib`` is the largest incremental
  CUDA allocation above the warm state. CPU memory stays unmeasured.
  Graph construction, loading, checking and compilation are outside
  the timed steps. Time one size range at a time.

Does shifting the origin change the force?
------------------------------------------

Pick a displacement that is realistic for the simulation box. Adding
a common vector to every position should leave an isolated potential's
forces unchanged. Even when the atomic displacements are preserved,
a learned intermediate position can round differently after the shift.

.. code-block:: bash

   enerzyme assess model.yaml --checkpoint model.pt --dataset poses.xyz \
     --dtype float32 --translation 40 40 40 --compare-fp64 \
     --limit translation_Fa=1e-5 --json

``--translation`` replaces the default ``0.25 -0.5 0.75`` in coordinate
units. The Python argument is ``translation=(40, 40, 40)``. The control
moves every atom and leaves cell vectors and image offsets fixed. For
a single atom moved across a periodic face use the separate
``reimage_Fa`` control. Compare runs with the same shift.
A shift lost entirely at the input precision needs a larger test.

At the worst translated force, read
``sample.control_maxima.translation.Fa.relative_input_max``. With the
two actual coordinate tensors :math:`x,x'`, it records

.. math::

   \max_{i,k}|(x'_{ik}-x'_{0k})-(x_{ik}-x_{0k})|

in FP64. Only the diagnostic uses atom zero as the origin. A nonzero
value means the model saw a different geometry. If translation also
gives the largest force gap over all symmetry checks, inspect
``sample.fp64_control`` to separate input rounding from the
calculation itself.

On a four-atom TUCIP control with fixed, untrained weights, translating
by 40 Å on each axis raised the force difference from
:math:`3.53\times10^{-6}` for the default shift to
:math:`9.94\times10^{-5}` in model units. Relative inputs were
unchanged. The compact path dropped two directed rows just outside
its guard. Restoring them at the same pose gave identical forces. The force difference persisted when
the candidate rows were held fixed across poses. A changed row count
alone cannot identify the cause.

.. _reconstruct-assessment:

Check a number in a saved report
---------------------------------

The report's ``schema`` describes the measurements. It is independent
of the recipe schema. In report version 2, the observations used to
rebuild the summary include

* ``sample.label_absolute_sums``. Divide ``E`` by the number of frames
  (each residual was already normalized by atom count), ``Fa`` by three
  times the total atom count and ``stress`` by nine times the frame count.
* ``sample.pose_gaps``. Each pair compares two target calls on the
  worst frame with the same reference call. Use the larger difference.
  The frame index is in ``device_witnesses`` or ``kernel_witnesses``.
* ``sample.neighborhood.witness.count``. This is the maximum number
  of changed directed edges on one comparison. A null witness means
  zero. The totals in ``directed_flips`` cover multiple comparisons.

A version 1 report stores only the final values for these reductions.
Rerun that assessment if you need to check how they were calculated.

.. _fixed-embedding-inputs:

When the model takes an extra scalar
------------------------------------

The bundled ``train.yaml`` uses ``Qa_xTB`` in ``FF01`` and ``FF02``.
The first model embeds it with a dense layer, the second with a residual
MLP. Use the **model's field name** for the input column. For example,
an NPZ with two structures of three atoms each needs ``R[2,3,3]``,
``z[3]`` and ``Qa_xTB[2,3]``. If the two rows are identical you may
store ``Qa_xTB[3]`` once. Include any required charge and spin fields.

.. code-block:: bash

   enerzyme assess train.yaml --ff FF02 --dataset charged.npz --all-frames

In extended XYZ put atom scalars in the per-atom properties. For a
``GraphScalarBroadcastEmbedding`` supply one scalar per structure as
a comment-line attribute or a one-dimensional NPZ array. The report
lists the declared fields under ``embedding_inputs``. Assessment and
calibration include them in the graph fingerprints. A permutation
moves each atom's value along with the atom. Avoid names such as
``E_xtb_a`` that would also enter an energy sum. Use separate frames
for a dataset. A trajectory would need an interpolation rule for each
extra field.

For fixed molecular graphs, ``benchmark``, ``precision`` and ``certify``
(with ``sampled``, ``risk`` or ``trace``) read the same scalar fields
from graph JSON, JSON Lines, extended XYZ and MD17 NPZ. The checks keep
them fixed for each frame, including during FP64 controls and rotation
tests. Files may contain energy and force labels. These commands do
not use them for fitting or scoring. For example, the following two
commands probe the same geometry from a labeled file.

.. code-block:: console

   enerzyme assess model.yaml --checkpoint model.pt --dataset heldout.npz --frames 7
   enerzyme certify model.yaml --checkpoint model.pt --dataset heldout.npz --frames 7 --method sampled

The second command tests rotations. Use ``assess`` to measure label
error. For direct Python graph arguments to ``certify`` or ``benchmark``,
pass only inputs. Use explicit edges with offsets for periodic graphs
in fixed-graph checks. A cell alone cannot specify the chosen images.

**What does the force mean?** For an external input :math:`s`,
the reported force is the first term in

.. math::

   -\frac{d E(R,s(R))}{d R_i}
     = -\left.\frac{\partial E}{\partial R_i}\right|_s
       -\sum_j \frac{\partial E}{\partial s_j}\,
                \frac{\partial s_j}{\partial R_i}.

Even a rotation-invariant quantity can depend on geometry. For example,
:math:`s_j=\|R_j-\bar R\|^2` changes during a stretch. The same issue
applies to cell derivatives. If the physical model recomputes :math:`s`,
include that calculation in the differentiable model or test the full
energy change with :math:`s` recomputed at both displacements. This
is why ``fixed_embedding_inputs`` keeps the verdict at ``review``
even when the source checks pass.

.. _fusion-warmup:

Which graph did the policy select?
------------------------------------

For a timed model with a fusion policy, inspect
``sample.timing.graphs[i].fusion_warmup``. The benchmark observes the last
ordinary warmup on that same graph or batch, with the same gradient
settings. It adds no forward pass and turns off tracing before timing.

* ``considered`` counts alternatives that reached the policy after
  filtering. It can be zero on an unseen workload.
* ``selected`` lists the chosen rules, with ``operations`` and ``graph_id``
  where available. For a selection between measured edge counts,
  ``source_edges`` gives the endpoints. A joint angular comparison
  also records ``source_triplets``. An empty list means that the
  policy made no selection during this warmup.
* ``declined`` counts alternatives by reason. On a fallback, check
  ``outside measured edge range`` before widening the set of calibration
  examples. A ``target mismatch`` calls for calibration in the current
  environment. A workspace rejection calls for checking the requested
  memory limit. Some alternatives can be declined even on a hit.
* A reported ``backend declined`` retracts the selection. Use a separate
  profiler run to confirm kernel execution. Dedicated MD kernels
  can also run independently of the policy. The field is absent
  when no policy was observed.

In MD mode these counts refer to the enabled measurement. The
corresponding disabled arm is recorded under
``sample.timing.graphs[i].disabled.fusion_warmup``.

Check independence across molecules
-------------------------------------

A global normalization or a shared attention denominator can make a
prediction depend on the other molecules in the batch. This can happen
even when a model respects all the single-molecule symmetries.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt \
       --dataset molecules.jsonl --frames 0 4 7 --check-batch \
       --limit batch_E=1e-5 --limit batch_Fa=1e-4 --limit batch_cross_Fa=0

Use two or more molecular control frames with the same optional fields.
Include different sizes and species. The example tests adjacent controls
(0, 4) and (4, 7) in both orders through Enerzyme's ordinary dictionary
collator. Inputs include the original edges, image offsets, molecular
charge, spin and local fragment indices when present. Only one previous
frame is retained. Python calls the switch ``check_batch=True``. Any
of the three limits also enables the check. Use a separate run for stress.

For a molecule :math:`i` alone and packed with :math:`j`, the three
metrics are maxima over pairs, orders, slots and ensemble members of

.. math::

   |E_i^{(i,j)}-E_i|,\qquad
   \|F_i^{(i,j)}-F_i\|_F,\qquad
   \|\partial E_i^{(i,j)}/\partial R_j\|_F.

The last derivative is taken **before summing molecular energies**.
Terms with opposite signs can cancel in the total force. A nonzero
cross derivative reveals a coordinate dependence at this pose. Zero
alone cannot rule out dependence on species or a discrete graph
change. A disconnected energy path leaves this check open. A violation
in one order still fails its limit if the other order is unavailable.
Partial batch results cannot be compared. Inspect ``sample.batch_check``
for the worst frame, partner and slot.
Accuracy and timings still refer to individual graphs.

Changing batch size can also change the floating-point reduction order.
For example, on a V100 a randomly initialized DimeNet with a force norm
near :math:`4\times10^4` gave a force gap of 0.171 on a three- and
five-atom pair under deterministic FP32 execution. With the first
molecule fixed, moving one atom in the second molecule changed the first
force by zero. The cross derivative was zero. Casting the same tensors
to FP64 reduced the batch-size gap to :math:`1.14\times10^{-10}`.
Keep the absolute budget. Check a fixed shape, repeated inputs and higher
precision before assigning the cause to a cross-molecule interaction.

We ran this two-structure control on the :doc:`111 fixed definitions
<recipe_continuity_sources>` with seed 105. Within each software stack,
the CPU and V100 runs used identical graph and evaluation tensor digests
at each precision. The maximum cross derivative was zero in all 888
checks. The table gives the largest absolute force change and the
number meeting both energy and force limits in each run.

.. list-table::
   :header-rows: 1

   * - PyTorch
     - Execution
     - Maximum force change
     - Within both limits
   * - 2.5.1
     - CPU FP32
     - 0.355
     - 109/111
   * - 2.13.0
     - CPU FP32
     - 0.354
     - 109/111
   * - 2.5.1
     - V100 FP32
     - 0.668
     - 108/111
   * - 2.13.0
     - V100 FP32
     - 0.181
     - 109/111
   * - 2.5.1
     - CPU FP64
     - :math:`1.89\times10^{-11}`
     - 111/111
   * - 2.13.0
     - CPU FP64
     - :math:`1.50\times10^{-11}`
     - 111/111
   * - 2.5.1
     - V100 FP64
     - :math:`3.76\times10^{-10}`
     - 111/111
   * - 2.13.0
     - V100 FP64
     - :math:`8.16\times10^{-9}`
     - 111/111

At absolute energy and force limits of :math:`10^{-4}` in FP32,
DimeNet exceeded both and DimeNet++ exceeded the force limit in all
four environments. GRACE-FS exceeded the force limit on V100 with
PyTorch 2.5.1 (:math:`1.53\times10^{-4}`). The same FP32 evaluation
tensors gave :math:`2.89\times10^{-6}` with PyTorch 2.13.0 on V100.
All FP64 measurements met :math:`10^{-8}`.

Match the evaluation mode as well as the weights. On the failing
GRACE-FS pair we obtained :math:`1.53\times10^{-4}` in ``frozen`` mode
and :math:`7.55\times10^{-5}` with ``--mode eval``. The second run
keeps the parameters trainable. Changing the partner's coordinates
and element left the three-atom output unchanged at fixed shape.
For that packed input one density changed from 0.0001314990 to
0.0001315027 relative to its separate evaluation. A square-root
readout has slope :math:`1/(2\sqrt{\rho})` at a positive density
:math:`\rho` above the floor. Substituting the separate density at
this one site while retaining the packed derivative reduced the
force discrepancy to :math:`1.55\times10^{-6}`. This localizes a
sensitivity in this untrained example. Changing the mode can mask
the failure. Flattening the inputs to the frozen linear projections
also brought the 2.5.1 gap down to :math:`7.55\times10^{-5}`. Applying
the same change on 2.13.0 increased it from :math:`2.89\times10^{-6}`
to :math:`7.69\times10^{-5}`. Keep the deployment mode fixed and test
each target environment with its own reference and repeated calls.

A zero cross derivative checks local dependence at these two inputs. It does not ensure that
the model meets a numerical budget when batch size changes. Repeat
the test with a trained checkpoint, realistic fragment IDs and the
intended collator.

.. _assessment-contacts:

Probe a changing neighbor list
------------------------------

For a crossing at :math:`R_*`, let :math:`R_\pm=R_*\pm\epsilon D`
with frame displacement :math:`D`. The two metrics below estimate
changes across a finite interval. Both use isolated events.

.. math::

   J = \left|\hat E_+-\hat E_-+
        \epsilon\,\langle \hat F_++\hat F_-,D\rangle\right|,
   \qquad \Delta_F=\max_{i,k}|\hat F_{+,ik}-\hat F_{-,ik}|.

``contact_work`` reports :math:`J` and ``contact_dF`` reports
:math:`\Delta_F`. ``contacts.summary`` keeps the original samples at
:math:`\epsilon=10^{-3},10^{-6}`, in fractions of a frame displacement.
``contacts.resolution`` compares observations of the **same event**
before taking maxima. The built-in evaluator observes actual windows
and available branch masks in a private FP64 copy of the model.

A disappearing switch, an unisolated coarse bracket or a work signal
more than eight times the fine signal and roundoff triggers a third
probe at :math:`10^{-4}`. A large coarse residual alone can come from
a smooth but steep curve. A larger measurement replaces the fine one
only with an observed discrete selection at the two larger spacings
that is inactive at the finest spacing. The two larger measurements
must agree within 2%, have the same sign for work, and the intermediate
magnitude must exceed eight times the fine one.

To test whether the selection explains the residual, the evaluator
repeats the two larger brackets. It requires reproducible measurements
and identical decision bits on each side across those brackets. It then
keeps the fine coordinates fixed and restores only the bits that switched
between sides in the candidate floating-point ``where`` calls. The replayed
metric and its change from the original fine metric must each agree with
the intermediate measurement within 2%, including the sign for work.
The confirmed magnitude uses the smaller of the intermediate magnitude
and the replay effect. See the event's ``resolution.replay`` for the
joint intervention. It cannot identify a unique responsible call.

For example, when :math:`s\ge0`, returning :math:`y+xs^2` for
:math:`s>0` and :math:`y` otherwise can expose a switch even though the
direct expression has identical energy and first derivative. A switch
with negligible replay effect leaves the fine measurement in place.
Incompatible mask layouts and callbacks without observed masks also
leave the larger signal unconfirmed. These tests supply numerical
evidence only.

A lost switch or an ambiguous plateau requires review. A confirmed
violation can still fail its budget. ``contact_unresolved`` separately
counts distance brackets lost at input precision. A resolved distance
can still give a window rounded to zero. The two counts can overlap.
For a long trajectory, ``--max-probes 0`` counts all crossings without
evaluating the potential. A positive budget probes the first K in
time order. Partial coverage or unresolved switches preclude a pass
and cumulative energy attribution.

.. _neighbor-swap-probes:

What happens when two neighbors exchange rank?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A radial window can vanish at :math:`r_c` and still assign large
weights to both neighbors competing for the last slot. For example,
keep one incoming edge at a carbon atom. Move a hydrogen past an
oxygen in distance while both remain well inside 5 Å.

.. code-block:: bash

   python - <<'PY'
   import numpy as np
   frames = [[[0., 0., 0.], [-d, 0., 0.], [2., 0., 0.]] for d in (1.95, 2.05)]
   np.savez("replacement.npz", R=frames, z=[6, 1, 8])
   PY
   enerzyme assess example/compiler/exchange_windowed.yaml --init-seed 5 \
       --trajectory replacement.npz --cutoff 5 --max-neighbors 1 \
       --limit swap_Fa=1e-4 --json

Use a trajectory alone for this test. ``--max-neighbors K`` without a
trajectory flags a possible discontinuity. It does not truncate the
graphs used for ordinary label errors. With a trajectory and the
model's explicit short-range cutoff, the command tests one particular
policy, the nearest :math:`K` senders **per receiver** inside that radius.

Let :math:`v_a(t),v_b(t)` be displacements to the outgoing and incoming
senders. Interpolate positions and row lattice vectors linearly over
one frame interval. Keep the image shifts of both senders. A strict
reversal brackets a unique root in :math:`(0,1)` of the quadratic

.. math::

   h(t)=\lVert v_a(t)\rVert^2-\lVert v_b(t)\rVert^2.

At that root the evaluator holds the pose and all other input edges
fixed. It runs a private FP64 model on two directed lists, one with
:math:`a` and one with :math:`b`. The fields ``swap_E`` and ``swap_Fa``
are maxima over accepted events of

.. math::

   |E_b-E_a|,\qquad \max_{i,k}|F^b_{ik}-F^a_{ik}|.

For periodic stress, ``swap_stress`` takes the analogous component
maximum. Use ``--stress`` for a fixed cell. A separate cell per frame
enables this measurement automatically. Check ``swaps.worst`` for the
step, fraction, receiver, sender indices and image shifts. Compare
matched runs using ``--baseline``. The comparison checks the trajectory,
cap, radius, target and a digest of the measured replacements.

* Only substitutions visible between consecutive saved frames can
  nominate an event. A switch and immediate return can go undetected.
  The test measures sensitivity to a graph decision at equal distance.
  It cannot predict how a particular production neighbor list breaks ties.
* Inspect ``swaps.exclusions``. Multiple replacements, ambiguous ranks,
  coincident radial boundaries and simultaneous ties are not isolated
  interventions. ``--max-probes`` counts candidates in frame-pair and
  receiver order, including exclusions. Zero counts candidates only.
  Truncation or no accepted probes leaves ``swap_coverage`` missing.
  A small observed change never clears the static cap warning.
* Use a direct short-range split. A separate long-range input, an
  additional cap, mandatory reverse pairs or a different selection
  rule needs its own graph builder and intervention.

On the 256 consecutive MD17 aspirin frames used in
:doc:`recipe_assessment`, a hypothetical cap of 12 yielded 55 isolated
replacements from 56 candidates. Across three fitted seeds, the median
maximum force change fell from 18.80 to 10.03 kcal/(mol Å) with the
window. At a cap of eight it **increased** from 27.03 to 31.91. The
same window passed the 5 Å radial work budget on all three fits.
Choose the coverage and limits for each mechanism separately.

.. _contact-input-resolution:

Can the input format resolve the crossing?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The work and force probes above use an isolated FP64 copy. Before using
their *brackets* in an FP32 regression test, check whether both calls
still take opposite branches. The values :math:`\epsilon=10^{-3}` and
:math:`10^{-6}` multiply a frame displacement. They are dimensionless,
so a smaller time step can make the test harder to resolve.

For the standard distance layer followed by a strict short-range split,
``contacts.input_resolution`` repeats that distance comparison on the
model device. It checks the participating pairs at the requested cutoff,
including both directions and the interpolated Cartesian image offsets.
For a leaving pair :math:`(i,j)`, the required pattern is

.. math::

   d_{ij}^- < r_c,\quad d_{ij}^+ \ge r_c,\qquad
   d_{ji}^- < r_c,\quad d_{ji}^+ \ge r_c.

An entering pair reverses the two sides. Read each row of ``summary`` as
follows.

* ``tested`` counts participating pairs at isolated probes of this size.
  Members of a coincident group contribute separately to this count.
* ``rounded`` counts matches after casting positions and offsets to the
  input dtype and evaluating their distances in FP64.
* ``resolved`` counts matches after the distance layer and any cast
  before the cutoff comparison. If the predicate uses a narrower
  ``distance_dtype`` than the graph input, inspect both arithmetic
  steps. For example, computing :math:`5\pm2\times10^{-8}` Å in
  FP64 and then converting distances to FP32 still rounds both to
  5 Å. The strict comparison excludes both. Each count uses the
  same geometric reference.
* ``first_unresolved`` gives the step, interpolation fraction, atom pair,
  image and distances. Rows are before and after the crossing. Columns
  are forward and reverse. Nonfinite distances are reported as null.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt --device cpu \
       --dtype float32 --trajectory validation.npz --cutoff 5 \
       --limit contact_work=1e-5 --limit contact_unresolved=0 --require-pass

Use the second limit if the fine brackets themselves need to work at
the requested precision. It counts ``tested - resolved`` at the finest
probe and requires complete individual coverage. An unavailable check
(e.g. a different graph builder or a custom callback) cannot meet the
limit. If a bracket collapses, try a wider isolated bracket and inspect
the force variation over that interval. A collapsed bracket says nothing
by itself about a discontinuity. This check covers the input predicate
on the crossing pairs only. It cannot establish what an external
neighbor builder supplies, which other edges survive after rounding,
or how the complete potential behaves in FP32.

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

Check which layer wrote the radial features
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the :doc:`first network <recipe_tutorial>`, move the gate to the
embedding and remove the bias from the radial projection. The edge
message becomes :math:`(W b_{ij})\odot x_j`. A cosine window on the
first basis has no effect if a later layer replaces :math:`b_{ij}`.

Run :download:`verify_radial.py <../../../example/compiler/verify_radial.py>`
next to ``first_network.yaml`` to compare three replacements. It moves
one atom from 4.5 to 5.5 across a cutoff of 5, leaving the other two
fixed. Each pair of Modelhub configurations has identical tensors.
Only the second adds a ``RadialWindow`` after the final basis. For
:math:`t=r/r_c<1` the window is

.. math::

   h(t)=1-28t^6+48t^7-21t^8,\qquad b_{ij}=h(t)\,\phi_{ij}.

It is zero beyond the cutoff, with :math:`h(1)=h'(1)=h''(1)=0`.
The following FP64 CPU results use initialization seed 147.

.. list-table::
   :header-rows: 1

   * - Last basis
     - :math:`J` before
     - :math:`\Delta_F` before
     - :math:`\Delta_F` after
   * - ``PairGaussianRBF``
     - 0.131
     - 0.00824
     - :math:`1.89\times10^{-13}`
   * - ``SpeciesGaussianRBF``
     - 0.244
     - 0.129
     - :math:`1.93\times10^{-13}`
   * - ``BesselRBF`` (PaiNN)
     - :math:`1.87\times10^{-8}`
     - 0.135
     - :math:`2.16\times10^{-19}`

The Bessel example has a small energy residual and a large force jump.
After windowing, all three meet :math:`J\le10^{-8}` and
:math:`\Delta_F\le10^{-6}` at this crossing. Repeat the check for other
elements and for every path that reads the neighbor list.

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
list boundary stays open. Check ``continuity.pair_energies`` as well.
It lists the physical contributions reaching ``EnergyReduce``, including
the ones that passed. It follows renamed fields and ignores overwritten
or inactive contributions. For example, a repulsion layer with support
6 Å can be truncated by a 5 Å short-range list even when the Core and
the radial projection are smooth at 5 Å.

Inspect the physical term at its own radius
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Write :math:`s=R-r`. If the one-sided Taylor series begins at
:math:`s^p`, extending that branch by zero has continuous derivatives
through order :math:`p-1`. This condition assumes bounded, smooth
coefficients on a fixed graph. In particular, a hard change of
normalization branch needs separate evidence.

* The polynomial ZBL window has a triple zero. The LAMMPS metal
  variant uses its configured radius. For Orb and the learnable
  screen the radius is :math:`R_i+R_j` in model units. If the range
  covers only some element pairs, ``pair_species_support`` stays open.
  Verify the largest radius sum among species in the deployment.
  For a SpookyNet screen the supplied ``cutoff_values_sr`` take
  precedence over a fallback window.
* The weighted Coulomb kernel with no reaction field is :math:`1/r`.
  A hard cutoff removes a nonzero term. With finite positive solvent
  dielectric :math:`\varepsilon` the kernel is

  .. math::

     k(r)=\frac1r + \frac{\varepsilon-1}{2\varepsilon+1}
                   \frac{r^2}{R^3}
                 -\frac{3\varepsilon}{(2\varepsilon+1)R} .

  It satisfies :math:`k(R)=0` but
  :math:`k'(R)=-3/[(2\varepsilon+1)R^2]`. The energy condition can
  pass while the force condition fails. A molecular all-to-all term
  constructs its own pairs and ignores periodic images. Use an explicit
  evaluator to probe that convention on a periodic trajectory.
* For a force-shifted pair potential the remainder
  :math:`v(r)-v(R)-(r-R)v'(R)` has a double zero. This applies to
  the ordinary shifted electrostatic term and the damped D3 and D4
  pair potentials. For PhysNet the shielded argument
  :math:`\sqrt{r^2+1}` can still leave a nonzero contribution if
  the cutoff falls inside the shielding blend. A nonpositive
  ``ElectrostaticEnergy.cutoff_lr`` selects the untruncated interaction.
  TSQDO requires a valid smooth switch with a positive width.
* The Ewald real-space kernel :math:`\operatorname{erfc}(\alpha r)/r`
  has a nonzero tail at any finite radius. Measure the energy, force and
  stress changes against your tolerance. This test does not cover
  reciprocal modes entering or leaving a spherical wave-vector cutoff
  as the cell changes.

Check every active directed pair in an explicit periodic graph. Include
self images with nonzero lattice shifts. A graph missing whole image
shells can still rotate perfectly. Use the largest required radius across
the short list and all readers of the original list. A radial embedding
or a shorter Core cutoff cannot establish the coverage of a longer
multipole term.

For supplied rows, include ``cell``, ``pbc`` and the Cartesian sender
``offsets`` even when measuring only energy and forces. The check counts
each active image separately, tolerating FP64 roundoff from rewrapping
a skew cell. Skin rows outside the relevant support are ignored.
When ``input_pair_coverage`` is missing, inspect ``sample.short_pair_issue``.
A cell is needed to check nonzero image shifts. Without a cell, a list
of zero offsets has the semantics of an isolated molecule. To rebuild
the graph, pass the coordinates and cell with ``--graph-radius``.

An ``ordered_sparse`` long-range term expects one direction
per pair. Giving it the built-in bidirectional list counts its contribution
twice, so ``pair_counting`` requests review. Check that the Core can
use the same list before changing the input.

Follow the fields through any per-species scale and shift. A fixed
:math:`a_Z E_i+b_Z` transformation cannot introduce a discontinuity
in position, but it can transmit one in the original term. When a
training-only energy or embedding would change the inputs discovered
by a lazy reduction, an eval warmup can hide it from the benchmark.
The report records the affected fields under ``training_gradients``
and withholds training comparisons and timings for that case.

An all-to-all **molecular** interaction uses raw atomic positions.
The pair distance can change if a single atom moves by a lattice
vector, even when the periodic neighbor displacements stay identical.
The report names the live outputs in ``molecular_pair_outputs``.
Periodic input triggers ``molecular_pairs_in_cell`` review even with
no finite cutoff on the molecular term. The built-in periodic contact
probe needs an image-aware interaction. To test a separate evaluator
supply a callback to ``calibrate_continuity``.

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

.. _assessment-stress:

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
matrix per JSON frame, or an ASE stress in extended XYZ. Extended XYZ
lists matrix entries in column-major order. For example, the first three
numbers inside ``stress="..."`` specify :math:`\sigma_{xx}`,
:math:`\sigma_{yx}` and :math:`\sigma_{zx}`. The reader preserves all
nine entries before conversion to ASE's symmetric six-component form
can discard the lower triangle. A symmetric label written through ASE
remains symmetric. Use positive tension and energy per volume, for example eV/Å³. ``--energy-scale``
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

Move one atom to another periodic image
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Rigid motion of the whole cell can leave a faulty image derivative
undetected. To check a periodic potential, change the representative of
one atom :math:`a` by a nonzero lattice vector :math:`d=mC`, with
:math:`m\in\mathbb{Z}^3`. Keep the edge order fixed and set

.. math::

   R'_k = R_k + \mathbf{1}_{k=a}d,\qquad
   D'_{ij} = D_{ij} + (\mathbf{1}_{i=a}-\mathbf{1}_{j=a})d.

Then :math:`R'_j-R'_i+D'_{ij}=R_j-R_i+D_{ij}`, including for self
images. This identity holds under the same deformation applied to
both representations. The total energy, Cartesian forces and stress
of a periodic potential should agree. An error in stress alone is a
reason to inspect the image term in the strain derivative above.
For example, detaching the offset tensor in a small regression test
preserved energy and forces but changed stress by
:math:`1.11\times10^{-3}` in model units.

Run the following from the source tree with the
:download:`first network <../../../example/compiler/first_network.yaml>`.
The third atom is across the second face of a triclinic cell.

.. code-block:: python

   import torch
   from enerzyme import assess

   sample = dict(
       Za=[8, 1, 1],
       Ra=[[1., .25, 1.], [1.75, .875, 1.125], [1.5, 12.75, .875]],
       cell=[[12., 0., 0.], [1.25, 13., 0.], [.5, -.75, 14.]],
       pbc=True,
   )
   report = assess(
       "example/compiler/first_network.yaml", dataset=sample,
       graph_radius=5., stress=True, dtype=torch.float64, init_seed=105,
       limits={"reimage_E": 1e-10, "reimage_Fa": 1e-10, "reimage_stress": 1e-10},
   )
   print(report["sample"]["control_maxima"]["reimage"]["stress"])

Any of these limits requests one extra evaluation per eligible control
frame. On the command line, combine ``--stress`` with, for example,
``--limit reimage_stress=1e-6``. Use error budgets in the units of
your calculation. ``reimage_E`` uses absolute total energy change,
``reimage_Fa`` the norm over all force components and
``reimage_stress`` the Frobenius norm over all nine stress components.
The limits are independent of ``symmetry_*`` and ``cutoff_flips``.

Read ``sample.reimage_frames`` for coverage. A single atom has no
relative image to change. The probe prefers an edge between distinct
atoms with a nonzero offset and tries to make it a direct edge. Ties
are resolved by the two indices and the Cartesian offset, independently
of the order supplied to the model. Even with zero incident rows, a
reciprocal-space interaction can respond.
The witness records the atom, Cartesian shift, number of incident rows
and, for a recognized direct cutoff, the number of changed directed
memberships at the measured precision. If that count is nonzero, repeat
in FP64 and inspect the near-cutoff pairs before diagnosing the stress
calculation. This checks one representative change. It does not verify
that the original image list was complete or that forces are continuous
when an interaction appears or disappears.

For a scale check, we used Si, MgO and LiF at frames 0, 50 and 100
of the same periodic trajectories. We tested the published M3GNet MP
and MatterSim 1M and 5M weights with both the named and recipe blocks
on a single CPU thread and one V100 under PyTorch 2.5.1 and 2.13.0.
Each row covers the same 108 comparisons. Values are maxima of the
total energy change and the two difference norms in model units.

.. list-table:: One periodic image change per model and frame
   :header-rows: 1

   * - Device
     - Precision
     - Energy (eV)
     - Forces (eV/Å)
     - Stress (eV/Å³)
   * - CPU
     - FP32
     - 7.63e-6
     - 6.35e-6
     - 7.90e-8
   * - V100
     - FP32
     - 7.63e-6
     - 5.67e-6
     - 7.98e-8
   * - CPU
     - FP64
     - 7.11e-15
     - 1.37e-14
     - 1.45e-16
   * - V100
     - FP64
     - 1.42e-14
     - 1.24e-14
     - 1.49e-16

The direct cutoff masks stayed unchanged. These changes compare two
representatives within each implementation. Use the unshifted frames
with independent reference labels to check the weight transfer.
