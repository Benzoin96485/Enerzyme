Check numerical references and rotation errors
==============================================

.. _original-pose-budget:

Does a stable prediction agree with FP64?
-----------------------------------------

Run the original input twice at the target precision. Two identical
answers can still be inaccurate. With ``--compare-fp64``, the assessment
also runs the stored model twice at FP64 on **each selected control
frame**, using the device of the FP32 or mixed candidate. It promotes positions,
cell and image offsets *after* rounding to the candidate input dtype.
The supplied graph stays fixed. Internal distance tests may still
select different edges. The comparison includes that effect.

For a mixed policy, ``sample.input_dtype`` gives the graph input
precision and ``sample.dtype`` gives the primary model precision.
Both ``fp32_fp64_inputs`` and ``fp32_fp64_geometry`` preserve FP64
coordinates and image offsets. The latter casts the first geometry
layer's outputs to FP32. When Distance feeds RangeSeparation directly,
the strict cutoff therefore sees FP32 distances. The promoted control
keeps those distances in FP64.
For a selection already running in FP64, omit ``--compare-fp64``
and the associated limits.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt --dtype float32 \
       --dataset heldout.npz --frames 0 5 9 --compare-fp64 \
       --limit fp64_Fa=0.0001 --limit fp64_repeat_Fa=1e-8 --json

For an observable :math:`Y` at frame :math:`i`, let :math:`L_{ij}`
be the two original target predictions and :math:`H_{ij}` the two
promoted results, in reporting units, with :math:`j=0,1`. The direct
gap and control drift are

.. math::

   d_Y=\max_{i,j}\|L_{ij}-H_{i0}\|,\qquad
   r_Y=\max_i\|H_{i1}-H_{i0}\|.

Use absolute total energy error, the Euclidean norm of all Cartesian
force errors, or the Frobenius norm of the stress error. For ensembles
take the largest member norm. A force tolerance on this norm depends
on system size. At a fixed component RMS error :math:`u`, the norm
is :math:`\sqrt{3N}\,u` for :math:`N` atoms.

* Read ``sample.fp64_predictions`` for both gaps, including the
  frame and zero-based repetition. ``shape`` and the flattened ``index``
  locate the largest absolute component on that call. ``difference``
  gives its signed change from the first FP64 result. A single
  force member has shape ``[1, N, 3]``.
* Limits ``fp64_E``, ``fp64_Fa`` or ``fp64_stress`` request those
  metrics and enable the comparison. The corresponding control
  limits are ``fp64_repeat_E``, ``fp64_repeat_Fa`` and
  ``fp64_repeat_stress``. Use ``--stress`` for a periodic cell.
  If control drift exceeds the requested direct limit or a tighter
  repeat limit, the direct check for that field excludes that frame.
  Other frames with stable references can still disprove the limit.
  An explicit repeat violation still fails its own limit.
* Check ``repeat_Fa`` for target noise. The separate ``fp64_dL``
  check uses a scaled component error on the gradient of a loss.
  It can pass while individual predictions fail. Promoting stored
  coefficients cannot measure their original rounding error.

For a concrete example take the 21-atom MD17 aspirin molecule. We used
18 fitted checkpoints, three seeds each for the two exchange recipes,
the two attention denominators, the two-hop recipe and the weighted
paths. Each fit saw 32 held-out inputs, eight each from offsets
0, 64, 128 and 192 in its evaluation split. We checked the gradients
on these four batches with :math:`w_E=0.2,w_F=1`. We matched the hashes of the
parameters, trainable sets, ordered graphs and labels across four
runs and checked the normalizations. The table counts checkpoints
above :math:`10^{-4}` out of 18. The last two columns use a force
norm in kcal/(mol Å) and a scaled parameter component respectively.

.. list-table:: Budget violations at the original poses
   :header-rows: 1

   * - Target
     - PyTorch
     - Repeat force
     - Force vs FP64
     - Gradient vs FP64
   * - Xeon, one thread
     - 2.13.0
     - 0
     - 18
     - 3
   * - Xeon, one thread
     - 2.5.1
     - 0
     - 18
     - 3
   * - V100
     - 2.13.0
     - 11
     - 18
     - 5
   * - V100
     - 2.5.1
     - 7
     - 18
     - 5

Across the 72 runs, the worst original-pose force norm per fit
ranged from :math:`3.75\times10^{-4}` to :math:`6.05\times10^{-4}`.
Dividing these same gaps by :math:`\sqrt{63}` gives component RMS
errors below :math:`7.62\times10^{-5}`. A limit on RMS error would
therefore answer a different question for every fit. Prespecify
the norm with the budget. The FP64 force repeat drift stayed below
:math:`4.7\times10^{-13}`. The force MAEs against labels were 4.25
to 8.00 kcal/(mol Å).

The same two exchange fits exceeded the gradient limit on all
four targets. The other failures differed between CPU and GPU.
No hardware ranking follows from a single round of repeats.

**Transfer to new frames.** A second experiment used one fixed
12,931-parameter cluster correlation program and six CPU checkpoints
(three seeds, each fitted with ordinary and grouped contractions).
With the same FP32 coordinates and normalized FP32 labels, we compared
32 batches of eight aspirin molecules per checkpoint. The two FP32
implementations agreed at :math:`10^{-4}` on every gradient. Against
the ordinary FP64 implementation, 23 of the 192 ordinary and 25 of the
192 grouped gradients exceeded that budget. In all 25 grouped cases the
loss signal was larger than the model response at the worst component.
Changing only the backward kernel would leave the main discrepancy in place.

We then chose local precision plans using 64 training frames and gave
48 validation frames veto power. Two previously unused windows of the
original MD17 trajectory (frames 1536–1791 and 3072–3327) gave 384
checkpoint–batch comparisons. The plans reduced failures from 54 to 22.
With 256 calibration frames, four of six checkpoints had eligible plans.
On just those four the counts were 39 and 3 out of 256. Halving the
calibration tolerance with 64 frames left plans for two checkpoints.
Their zero failures in 128 comparisons used exactly the same plans as
the larger calibration sample. Always report rejected checkpoints and
the baseline on the accepted subset. These correlated frames from one
molecule cannot establish a failure probability for a new potential.

**Repeating a calculation and repeating a fit.** With the six CPU
checkpoints above and six fitted on V100, 4 of 384 repeated CUDA FP32
gradients differed beyond :math:`10^{-4}` at fixed weights. Energy,
forces and scalar loss stayed within budget. Comparisons of ordinary
FP32 on CPU and CUDA exceeded the gradient limit in 24 batches.
Compare the locations of the failing components before assigning a cause.

Repeating all 3,000 fitting steps from the same initialization and
minibatches gave different selected weights for all three V100 seeds.
The median absolute change in force MAE was 0.171 kcal/(mol Å).
Single-thread CPU repeats and a separate V100 run with deterministic
algorithms each reproduced the selected weights for all three seeds.
In that deterministic run, grouping the density contractions in a test
build lowered the held-out force MAE for two seeds and raised it for
one. Exact repeatability alone says little about predictive quality.

Repeat the reference on the **same input** before interpreting a
paired discrepancy. For example, a two-thread CPU run of Equiformer V3
had identical energy but eight distinct forces in eight evaluations.
Multiple edges contributing to one atom reached its coordinate
gradient in different orders. Selecting coordinate rows with
``index_select`` in eager CPU execution made all eight calls agree
for both the native and recipe implementations. Captured graphs and
other devices use separate implementations. Repeat controls are
still necessary when the thread count or runtime changes.

.. _runtime-edge-order:

Separate a change of software from a change of graph order
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To test a software update, first save the full input tensors, including
the **ordered** sender and receiver arrays. Compare the two software
stacks on that input. Then rebuild the neighbor list on the new target.
For this second comparison, check whether the directed edge multisets
agree, including image shifts for a periodic input. A change of order
alone can affect a floating-point sum.

For example, we transferred the same weights for two GRACE recipes and
two Allegro configurations. Five fresh aspirin frames, two modes and
four models gave 40 paired observations. On the same Xeon CPU with one
thread, PyTorch 2.13 and 2.5.1 gave zero measured output and gradient
differences on the same ordered tensors for ordinary execution and for
the separately calibrated ``packed_cg`` contraction. On the older
stack we also used ASE in place of matscipy. All 40 raw input hashes
changed. The directed edges agreed after sorting. On that stack the
largest scaled gradient difference due to the changed order was
:math:`3.61\times10^{-6}` for ordinary execution and
:math:`3.97\times10^{-6}` for the packed contraction.

A policy fitted on the newer software selected no trial on the older
one. Recalibrating on the older stack recovered a median speedup of
1.66× over ordinary execution on the original graphs and 1.64× with
rebuilt graphs. This example checks a software change on one CPU.
Repeat both comparisons when the device changes.

Why did a force control fail?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run this only when a discrepancy is worth investigating. Use an FP32 or mixed
candidate with a dataset. Keep the original budget.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt --dtype float32 \
       --dataset heldout.npz --all-frames --compare-fp64 --limit symmetry_Fa=1e-5

``sample.fp64_control`` selects the frame, action and member with the
largest observed transformation error. For that pair let :math:`d_p(X)`
be the transformed forces pulled back to the original frame, minus the
original forces, at precision :math:`p`. Here :math:`X` contains both
poses, including image offsets. Let :math:`Q` convert both inputs to the
target input precision. For a policy with FP64 inputs, :math:`Q` is the
identity. A later cast inside the model contributes to execution error.
Two FP64 evaluations of the pair on the target device give

.. math::

   d_{\mathrm{target}}(X) = \underbrace{d_{64}(X)}_{\text{promoted}}
       + \underbrace{d_{64}(QX) - d_{64}(X)}_{\text{input rounding}}
       + \underbrace{d_{\mathrm{target}}(X) - d_{64}(QX)}_{\text{execution}}.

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

A persistent error after promotion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When a rotation limit fails, replay the same frames with the same
checkpoint in FP64. A cast retains rounding already stored in fixed
coefficients. To test its contribution, call ``rebuild_precision_tables``
on a copy and remeasure both symmetry and label errors. The
:doc:`public variant checks <recipe_public_variants>` include such a
control. For a deeper investigation use :doc:`recipe_trace` or
:doc:`recipe_rotation_selection`. A single bound for one graph cannot
establish test accuracy or stable dynamics for another trajectory.

.. _verified-control:

Verify one measured rotation
------------------------------

A large inversion error can hide a smaller rotation error under
``symmetry_Fa``. Use ``--limit rotation_Fa=...`` and
``--limit inversion_Fa=...`` to check separate budgets in one run.
The same syntax works for ``E``, ``Fa`` and enabled ``stress`` under
``translation``, ``reverse_atoms``, ``shuffle_atoms`` and
``reverse_edges``. If the action was omitted, its limit stays open.
For example, inversion is outside the requested actions for SE(3).

Start with the :download:`shared spherical block
<../../../example/compiler/rotation_bounds.yaml>`. It applies the same
learned weights twice. The following script uses the recorded frame
and the two rotation matrices directly. The last call needs the optional
:doc:`interval backend <recipe_certification>`.

.. code-block:: python

   from enerzyme import assess, certify
   from enerzyme.certification import load_model
   import torch

   model = load_model("rotation_bounds.yaml", init_seed=105, dtype=torch.float64)
   graphs = [dict(Za=[8, 1, 1, 6], Ra=[
       [.1, .1, .2], [.2, 1., .4], [.3, .55, 1.12], [1.42, .6, .75]])]
   row = assess(model, dataset=graphs, all_frames=True, limits={"rotation_Fa": 1e-12})
   pair = row["sample"]["control_maxima"]["rotation"]["Fa"]
   proof = certify(model, graphs[pair["frame"]], method="rigorous",
                   observables="Fa", tolerance={"Fa": 1e-12}, bits=192,
                   witness=pair["poses"], witness_only=True)
   print(proof.status, proof.checks.get("Fa"))

The interval interpreter recomputes the two poses in real arithmetic
with the stored constants and executed force rule. It never trusts
the observed error. The lower endpoint was :math:`3.37\times10^{-9}`
in model units, enough to disprove the example limit. A nonzero lower
endpoint can distinguish a source discrepancy from device roundoff.
This says nothing about errors relative to labels or the probability
of observing the pair. If the lower endpoint is too small, omit
``witness_only`` to also bound the whole orbit.

Use the original uninstrumented model and the same graph, including
ordered image offsets when applicable. The interpreter covers only
supported smooth source programs and proper rotations of energy and
forces. Convert a physical difference limit back to model units by
dividing by the scale. For the CLI, write ``pair["poses"]`` as JSON
and use ``--method rigorous --witness pair.json --witness-only`` with
the corresponding ``--frames`` index.

We repeated this check on the :doc:`fitted ethanol models
<recipe_checkpoint_audit>`. Screen all 50 validation graphs in FP64.
For each stored model keep its largest ``rotation_Fa`` example. Reuse
that exact pair on the rebuilt model, even if the worst frame changes.
The force limit is :math:`10^{-5}` kcal/(mol Å). The two timings are
CPU seconds for 256-bit interval evaluation of a **single** graph,
excluding screening (10–13 s) and model loading.

.. list-table::
   :header-rows: 1

   * - Source
     - Frame
     - Pair lower bound
     - Orbit upper bound
     - Pair, s
     - Pair and orbit, s
   * - V2 as stored
     - 15
     - 0.585
     - 1.24e11
     - 91
     - 244
   * - V2 order 11
     - 15
     - 0.00366
     - 5.12e3
     - 123
     - 369
   * - V3 as stored
     - 2
     - 1.29e−5
     - 0.00203
     - 154
     - 623
   * - V3 same-size FP64 tables
     - 2
     - 1.68e−14
     - 1.49e−10
     - 153
     - 602

All four pair bounds agree with the lower bounds in the full runs.
The first three exceed the limit. The loose V2 upper bounds alone could
not justify rejecting a design. After the V3 rebuild the pair-only test
is ``undetermined``. The upper bound then establishes compliance for
proper rotations on frame 2. Check inversion separately if required.
Its measured discrepancy still exceeded 3 kcal/(mol Å) on every model
in this study.
