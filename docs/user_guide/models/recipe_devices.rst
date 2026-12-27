Compare execution on different devices
=======================================

Keep the model and :ref:`input graphs <assessment-inputs>` fixed.
For a failed force budget, :ref:`compare with FP64 <original-pose-budget>`.
For a training discrepancy, :ref:`trace the batch <trace-failed-batch>`.
Return to the :ref:`assessment verdict <assessment-verdict>` before
comparing designs.

Compare training gradients across devices
------------------------------------------

A small energy error can hide a large error in the gradient of a force
loss. First use ``--mode train`` on a single target, even without a
timer. The probe checks for non-finite outputs, loss and gradients.
It repeats the backward pass. Add ``--reference-device`` to measure the discrepancy
on a second device. For example, use a standalone recipe with several
angular paths.

.. code-block:: bash

   enerzyme assess enerzyme/config/recipes/weighted_paths.yaml \
       --device cuda --reference-device cpu --mode train \
       --dataset heldout.npz --frames 0 5 9 --repeats 10 \
       --limit device_dL=1e-4 --json

Read ``sample.same_device`` when a reference device is specified.
If it is true, both evaluations used the same device. Zero error
in a local copy check cannot establish transfer to a different
processor. For example, omitting ``--device`` in a CPU run and
specifying ``--reference-device cpu`` only exercises the local
copy. Two distinct cards of the same model can share a hardware
description. Older reports may leave that distinction unknown.

Use the tolerance appropriate for the objective and parameterization.
By default each control gives a step with the original trainable parameters
and no optimizer update. The two targets receive the same weights,
input graph and tables. With ``--stress`` the indicator :math:`s` below
is one, otherwise it is zero. The probe uses model units, before label
conversion. This is the default when ``--loss`` is absent.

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
original frame or batch, tensor name, flat index, both entries and
:math:`\|g-h\|_2/\|h\|_2` on that step. Budget checks cover the
requested probe.

To separate arithmetic order from a device change, add two controls.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt --dataset heldout.npz \
       --frames 0 5 9 --mode train --device cuda --reference-device cpu \
       --repeats 3 --limit repeat_dL=1e-4 --limit reverse_edges_dL=1e-4 \
       --limit device_dL=1e-4 --limit device_repeat_dL=1e-4 --json

* ``reverse_edges_dL`` reverses the edge **rows** on the target. Both
  endpoints and the periodic displacement travel together. It compares
  the same loss and trainable subset with the first original-order
  step. Unchanged input lists provide no evidence. A large difference
  also seen in ``repeat_dL`` needs more repeats before attributing it
  to order.
* ``device_repeat_dL`` repeats the reference backward. If it drifts
  beyond its own limit or a tighter ``device_dL`` budget, the report
  flags ``unstable_reference_gradient`` and excludes that step
  from the ``device_dL`` verdict. Inspect the raw comparison in the
  sample even then.

These extra backwards run only for explicitly requested limits. Under
each metric, ``samples`` describes the step with the largest discrepancy
across batches. With three repetitions, the two repeat controls have
two comparisons each and the order control has three. For a specified
limit, ``outside`` counts violating components and
``sign_changes_outside`` counts sign changes among them. The worst
index can move between repetitions. Neither a small fraction of
violations nor a small relative norm implies a componentwise pass.

For labelled data, use the weights of the intended training objective.
Here the energy loss has weight 0.05 and the force loss has weight 1.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt --dataset heldout.npz \
       --frames 0 5 9 --mode train --device cuda --reference-device cpu \
       --energy-scale std --energy-shift mean --loss E=0.05 --loss Fa=1 \
       --limit device_dL=1e-4 --repeats 4

Pass numbers for the scale and shift if the checkpoint does not contain
those statistics. The Python equivalent is ``loss_weights={"E": .05,
"Fa": 1.}``. For a label conversion with scale :math:`a>0` and energy
shift :math:`b`, the loss on a single graph is

.. math::

   L_*=\sum_{k\in K} w_k\operatorname{mean}[(y_k-t_k)^2],\quad
   t_E=(E^*-b)/a,\quad t_F=F^*/a,\quad t_\sigma=\sigma^*/a.

Here :math:`y` denotes model outputs and :math:`K` contains exactly the
fields supplied with ``--loss``. Use ``--stress --loss stress=1`` to
include the nine strain components. Each selected field needs labels.
The targets are converted on CPU in FP64 before the cast to model
input precision. The same loss runs in gradient controls and timings.
The default step contains one structure. To test a molecular minibatch
directly, select a multiple of its size among the control frames.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt --dataset heldout.npz \
       --frames 160 161 162 163 164 165 166 167 192 193 194 195 196 197 198 199 \
       --mode train --train-batch-size 8 --device cpu --dtype float32 \
       --energy-scale std --energy-shift mean --loss E=0.2 --loss Fa=1 \
       --limit fp64_dL=1e-4 --repeats 3

The two steps above use frames 160–167 and 192–199, respectively.
The training collator packs consecutive selected controls in dataset
order. For :math:`B` molecules of sizes :math:`N_b` the objective is

.. math::

   L_*=\frac{w_E}{B}\sum_{b=1}^B (E_b-t_{E,b})^2+
       \frac{w_F}{3\sum_b N_b}\sum_{b=1}^B\sum_{i=1}^{N_b}
          \|F_{bi}-t_{F,bi}\|_2^2 .

The force term weights atoms equally even when molecules differ in
size. The Python keyword is ``train_batch_size``. Gradient witnesses
and timings include the exact list of ``frames`` for each batch.
Labels and symmetry checks still use individual graphs. In particular,
use ``--check-batch`` separately or alongside this option to detect a
dependence on the other molecule in a pair. Stress steps require a
single cell. No optimizer update is performed.

On each control graph or batch the probe performs ``max(2, repeats)`` target
steps and, if requested, one reference step outside the timer. It
records the worst case, including its zero-based repetition. Repetitions are
executions of one input. They do not increase the number of independent
validation graphs. The default checks two steps without timing.
Different active parameters, stochastic execution, changed buffers or a
zero reference gradient leave the training comparison open. Matching
random seeds on two devices does not establish identical dropout masks.
The symmetry and label observations still use evaluation mode.

To compare training precision on a **single device**, use
``--mode train --compare-fp64`` on an FP32 model. For example,

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt --dataset heldout.npz \
       --frames 0 5 9 --mode train --dtype float32 --compare-fp64 \
       --energy-scale std --energy-shift mean --loss E=0.2 --loss Fa=1 \
       --limit fp64_dL=1e-4 --json

This also works with a reference device. ``fp64_dL`` compares each
target step with the first FP64 step on the target device, using the
same stored coefficients and coordinates **after** FP32 conversion.
Normalization starts from the original labels in both cases. The
high-precision path can still make different decisions at an internal
cutoff. ``fp64_repeat_dL`` compares the next two FP64 steps to the first.
If that difference exceeds :math:`10^{-8}` or a tighter limit on
either gradient metric, the report preserves the observed gaps in
``sample.training_gradients``, flags ``unstable_fp64_gradient`` and
excludes that step from the ``fp64_dL`` verdict. A failure on another
step with a stable reference still counts. An explicit limit on either metric enables the
comparison in training mode.

When a supervised step exceeds an explicit ``fp64_dL`` budget, look at
``sample.training_gradients.fp64_dL.split``. It answers a practical question.
Would a more accurate backward pass fix this parameter component, given
the loss derivatives that training actually supplied?

Let :math:`y` collect the predicted fields used by the loss :math:`L`.
For precision :math:`p` write :math:`a_p=\partial L_p/\partial y_p` and
let :math:`g_p(a)` be the selected component of the model backward pass
with incoming derivatives :math:`a`. For ordinary differentiation this is
one entry of :math:`J_p^\top a`, with :math:`J_p=\partial y_p/\partial\theta`.
At the worst observed component, set :math:`D=1+|g_{64}(a_{64})|`.
One extra FP64 backward pass outside the timer gives the middle value
:math:`g_{64}(a_p)`. The signed discrepancy separates exactly as

.. math::

   \frac{g_p(a_p)-g_{64}(a_{64})}{D}
   =
   \underbrace{\frac{g_{64}(a_p)-g_{64}(a_{64})}{D}}_{\text{loss signal}}
   +
   \underbrace{\frac{g_p(a_p)-g_{64}(a_p)}{D}}_{\text{model response}}.

* If ``loss_signal`` dominates, check prediction precision, label conversion
  and the loss calculation first. For example, rounding a small energy
  residual changes the incoming derivative even when the backward pass is exact.
* If ``model_response`` dominates, compare the two models with the same
  incoming derivatives. Inspect saved forward values, internal topology and
  derivative kernels. This term includes all three effects.

For a supervised loss with several outputs, inspect
``split.loss_signal_by_output``. The replay replaces incoming derivatives
in the order ``E``, ``Fa``, ``stress``, skipping unused fields. Two
energy losses on the same prediction contribute to a single ``E`` entry.
Let :math:`a^{(0)}=a_{64}` and let :math:`a^{(k)}` use the first
:math:`k` fields from :math:`a_p`. The signed contribution of field
:math:`k` to the loss signal is

.. math::

   s_k = \frac{g_{64}(a^{(k)})-g_{64}(a^{(k-1)})}{D}.

These contributions sum to the loss signal. They can have opposite signs.
For ordinary linear pullbacks they are independent contributions up to
roundoff. If a gradient hook clips the incoming values, interpret them
in the stated order. Each intermediate combination uses a fresh FP64
step outside the timer. If only a partial replay fails,
``by_output_unavailable`` explains why the joint split stands alone.

For example, in a released TorchMD-ET aspirin potential the energy mean
is :math:`-406737.53125` kcal/mol. Adjacent FP32 values here are
:math:`0.03125` kcal/mol apart. The difference between two quantized
energies hides small residuals. Compare

.. math::

   (\hat E + m) - E_{\rm label}
   \quad\text{and}\quad
   \hat E - (E_{\rm label}-m)

using the same stored labels. Factoring out the constant :math:`m`
before forming the residual leaves the exact loss and force unchanged.
On two CPU stacks the worst component was driven by the energy derivative
on every one of 14 absolute-energy batches per stack. After centering,
force errors dominated the remaining failures. The release control in
:file:`scripts/benchmarks/architectures/vector.md` keeps the original
convention for comparison.

The terms can cancel. Their sum in absolute value is the measured error.
A replay requires identical gradient repeats and identical supervised
predictions within each precision. If the replay fails the report keeps
the measurement and records ``split_unavailable``. The decomposition
cannot change a verdict. A loss against zero has no label conversion
and does not request this diagnostic.

In one check of the two trained aspirin recipes, we took frames
0, 32, …, 224, **one molecule per step**. On a V100 at a limit of
:math:`10^{-4}`, one of three EquFlashV2 checkpoints and none of three
``weighted_paths`` checkpoints passed all eight labelled comparisons.
At seed 2026, the worst EquFlashV2 gap was :math:`9.11\times10^{-5}`
with the labels above and :math:`4.46\times10^{-4}` against zero.
A model can meet its limit in a larger batch and miss it on single
examples. Match the intended batch and loss with
:doc:`../operations/performance` before choosing a precision policy.

Squaring an FP32 residual of :math:`10^{20}` overflows even though the
derivative :math:`2\cdot10^{20}` is finite. The check uses the actual
loss passed to backward. Its value must be finite, but its difference
between two *finite* runs is not an additional error budget. Warm-up
and measured steps check it outside the timer.

If a target training control produces a non-finite output, loss or gradient,
``sample.training_gradients.failure`` identifies the kind, tensor,
flat index, value and zero-based repetition. The parent record gives
the frame. This makes the assessment fail even without an error limit.
There is no timing credit for a partial run. A failure confined to
the reference leaves the comparison open. A finite control checks
only the sampled geometry and objective. Include a sparse or isolated
environment, a dense one and a geometry near each relevant graph
change if those inputs can occur.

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

Check the objective before choosing a faster step
---------------------------------------------------

Use the same ``--loss`` and normalization arguments with
:doc:`enerzyme calibrate <../operations/performance>`. On MD17 aspirin
we tested a trained EquFlashV2 and the five-path example
``weighted_paths.yaml`` trained with three seeds. All used
:math:`0.2\,\mathrm{MSE}_E+\mathrm{MSE}_F` in normalized units. The
two calibration inputs had the lowest and highest post-cutoff edge
counts in validation frames 1206 to 1255. For batches of eight we
grouped the lowest eight and highest eight, respectively. Four held-out
batches started at frames 0, 64, 128 and 192. Each trial compared
12 FP32 steps per route, including all parameter gradients, with the
componentwise limit :math:`10^{-4}(1+|x_\mathrm{ref}|)`.

On a V100, all 16 labelled batches of eight passed. For EquFlashV2 the
median backward-inclusive time went from 58.74 to 41.04 ms. For the
three five-path runs the corresponding medians ranged from 18.80 to
18.90 and 11.74 to 11.77 ms. These figures exclude optimizer updates.
The selected schedule used channel products. With zero targets on the
same checkpoints, only one of four runs both selected a candidate and
passed all its holdouts.

On single structures, the labelled EquFlashV2 run passed all four
checks (55.70 to 38.84 ms). The zero-target comparison exceeded the
limit on frame 192, including repeats of the original path. One of the
three labelled five-path runs also exceeded the repeat limit at batch
size one. The tests separate schedule errors from repeat noise. A
changed objective or batch size calls for a fresh measurement.

On Xeon Gold 6248 and Platinum 8260 CPUs, one and four threads, all
32 single-structure labelled checks (EquFlashV2 and one five-path
checkpoint) passed with the ordinary path. Those profiles provide no
CPU speedup for these small molecules.

When two FP32 paths agree with each other
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A small difference between two schedules leaves open how far they are
from the intended computation. Test the ordinary and candidate paths
against the **same** FP64 control. Promote the same stored weights and
rounded coordinates first. Rebuilding constants or rereading unrounded
coordinates answers a different question.

Consider the independent ``example/compiler/indexed_channels.yaml``
network (3,537 parameters, seed 241). On two LiF trajectories we
repeated each eight-atom cell twice along each axis, used a 5 Å cutoff
and held out the last 65 frames of each series after 34 screening
frames and two veto frames. Each of the two PyTorch environments ran
130 comparisons on four Xeon threads. The ordered input digests differ
between environments. Treat each comparison as a within-run control.

For energy :math:`E`, forces :math:`F`, full stress :math:`\sigma` and
:math:`N=64` atoms, test the zero-target loss

.. math::

   \mathcal{L}_\lambda=\lambda E^2+
       \frac{\lVert F\rVert_F^2}{3N}+\lVert\sigma\rVert_F^2.

With :math:`\lambda=1` and a component limit of :math:`10^{-4}`,
the ordinary FP32 path exceeded the gradient limit against FP64 in 88
of 260 runs. The indexed path exceeded it in 96. Both failed in 87,
only the indexed path failed in nine, and only the ordinary path failed
in one. Comparing just the two FP32 paths flagged ten runs. The indexed
path was closer to FP64 in six of those ten at the worst direct
disagreement. When both paths ran in FP64, the maximum scaled gradient
difference for the indexed path was :math:`2.40\times10^{-13}` or less.

Replaying those same choices with :math:`\lambda=N^{-2}` passed every
check. With explicit zero labels, use
``--loss E_per_atom=1 --loss Fa=1 --loss stress=9``. At exactly 64 atoms
one can also use ``--loss E=0.000244140625`` for the energy term.
The two expressions weight variable sizes differently, as shown in
:ref:`recipe-energy-objective`. The stress weight reverses the mean
over nine entries. Keep the failure on the original objective in the
report even when a different loss passes.

An example with fitted coefficients uses the
:doc:`public Allegro weights <recipe_public_variants>`. On the L model,
eight Si atoms, PyTorch 2.13 and four CPU threads, frames 49 and 51
passed the direct FP32 test. The ordinary path's scaled gradient errors
against FP64 were :math:`7.60\times10^{-5}` and
:math:`7.83\times10^{-5}`. The indexed path reached
:math:`1.024\times10^{-4}` and :math:`1.016\times10^{-4}`.
Choosing ``--reference float64`` exposed these failures on the veto
frames and prevented that choice from reaching the test frames.

We also tested **ordinary** FP32 execution on a V100 with the public
Allegro OAM S weights, 64 LiF atoms and the zero-target loss
:math:`E^2 + \lVert F\rVert^2_F/(3N)`. We held neighbor order fixed
and repeated four poses 16 times each. The :math:`10^{-4}` component
limit failed against a same-precision repeat in 61/64 checks on
PyTorch 2.13 and 56/64 on 2.5.1. Deterministic execution removed those
repeat failures. Both deterministic and ordinary runs still missed
the FP64 gradient budget on every call. The checks passed with
:math:`(E/N)^2` in place of :math:`E^2`. These are two different
training objectives. Use the one that will drive the optimizer.

Which reduction changed the result?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To separate a code change from variability, repeat **each** implementation
against itself as well as the other implementation. On Allegro OAM L
(Si, 8 and 64 atoms) and S (LiF, 64 atoms), we changed only the reuse
of compiled kernels across edge counts. For each setting we compared
18 old repeats, 18 old/new pairs and 18 new repeats across two V100
software stacks. They share observations. The total-energy objective
above gave these gradient failures at the same :math:`10^{-4}` limit.

.. list-table::
   :header-rows: 1

   * - Reduction order fixed in
     - Old repeat
     - Old/new
     - New repeat
   * - Neither part
     - 12
     - 14
     - 13
   * - Only the polynomial's indexed pullback
     - 13
     - 13
     - 12
   * - Only the other indexed sums in PyTorch
     - 2
     - 3
     - 4
   * - Both
     - 0
     - 0
     - 0

All 216 energy and force checks passed. The last row gave zero
measured gradient differences. These are local controls on a fixed
step. Validate the chosen precision against FP64 separately and
recalibrate before using a different deterministic setting.

Does normalization help with nonzero labels?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On MD17 aspirin, we took three fitted checkpoints of each of two
standalone programs and eight batches of eight structures outside their
training and validation splits. Each structure had 21 atoms. With the
same weights and rounded coordinates, we ran each precision three times
without fusion or optimizer updates. We compared parameter gradients to
the first FP64 evaluation. Both objectives use the same force loss and
energy weight 0.2 in :ref:`model units <recipe-energy-objective>`.

.. list-table:: Batches above the :math:`10^{-4}` component limit out of 48
   :header-rows: 1

   * - Processor and PyTorch
     - Total energy
     - Energy per atom
     - Both objectives
     - FP32 repeat
   * - Xeon 8260, 2.5.1
     - 5
     - 5
     - 4
     - 0
   * - Xeon 8260, 2.13
     - 5
     - 5
     - 4
     - 0
   * - V100, 2.5.1
     - 3
     - 2
     - 2
     - 1
   * - V100, 2.13
     - 3
     - 3
     - 2
     - 1

The energy and force predictions passed in all 192 cases. All FP64
repeats met :math:`10^{-8}`. The same two-hop checkpoint and batch
exceeded the FP32 repeat limit on both V100 stacks. On CPU the counts
look identical under the two objectives, yet one failure disappeared and
a different batch failed. Inspect the frame IDs before drawing conclusions.

For an arithmetic control, we divided the total-energy weight by
:math:`21^2`. This is mathematically equivalent to the per-atom objective
on this molecule. The largest scaled difference from the per-atom
parameter gradient was :math:`2.50\times10^{-6}` in FP32 and
:math:`4.88\times10^{-15}` in FP64, with identical budget decisions.
This control would change the objective on a mixed-size batch.

Separate a small-window derivative from a training failure
-------------------------------------------------------------

In weighted segment softmax an active edge contributes mass
:math:`w\exp(s-m)` with logit :math:`s` and segment shift :math:`m`.
For one small mass :math:`w` and a competing mass :math:`a>0` at equal
logits, the edge probability and its curvature are

.. math::

   p(w)=\frac{w}{a+w},\qquad
   p''(w)=\frac{-2a}{(a+w)^3}.

Computing the mass as :math:`\exp(s+\log w-m)` can subtract two terms
of order :math:`1/w` in the second derivative even at fixed :math:`m`.
The shared operator now evaluates

.. math::

   c=\operatorname{stopgrad}(w),\qquad
   \exp(s+\log c-m)\,\frac{w}{c}\quad (w>0).

The forward exponent stays shifted and the dependence on :math:`w`
at fixed :math:`m` is linear on the tape. The maximum still uses the
original live log weight if its derivative is requested. Masked edges
stay inactive. This does not regularize a denominator that loses all
its mass.

For a stress test, take 120 receivers with 16 edges and four heads
each. Set one weight per receiver to :math:`10^{-8}`, the others to
at least 0.1 and the null mass to one. In one random contraction of
the Hessian against directions in logits and weights, the largest
scaled FP32 error in the weight components against a direct FP64
calculation fell from 8.55 to :math:`1.0\times10^{-6}` on CPU and
from 15.96 to :math:`2.2\times10^{-6}` on V100. With :math:`w=r^2`
and differentiation through :math:`r`, all four errors at that point
were already below :math:`2\times10^{-6}`.

Check the actual loss separately. On the six MD17 attention
checkpoints in :doc:`recipe_assessment` we used eight batches of
eight frames per checkpoint, each repeated eight times, with
:math:`(w_E,w_F)=(0.2,1)`. Both implementations met the
:math:`10^{-4}` output and gradient limits on 384/384 V100 executions
and 368/384 CPU executions. The CPU exceptions came from the same two
batches of the tapered 2027 model. Median V100 training time per batch
for the tapered model rose from 11.39 to 11.59 ms. The analytic test
finds a real loss of curvature. It does not explain these two training
discrepancies.

The ``assess`` command above can replay the two CPU exceptions. Both
involved entries of the first query projection. With the same rounded
inputs, promoting the radial layers alone left a maximum of
:math:`1.72\times 10^{-4}` over the eight batches of that model.
Promoting the first attention block alone brought it to
:math:`3.79\times 10^{-5}`. The control frames used for precision
selection had accepted ordinary FP32. Reserve fresh batches for
evaluation even after a policy passes its holdouts.

On a V100, running the same 64 frames of this model through ``assess``
with three repeats gave :math:`1.84\times10^{-4}` for ``fp64_dL`` on
individual frames (worst at 165) and :math:`5.83\times10^{-5}` on
batches of eight (worst at 160–167). The gradient of an average can
hide an individual discrepancy. Small batches can also exercise
different reduction schedules.

Reproducing a CPU result
~~~~~~~~~~~~~~~~~~~~~~~~~

Record the math library settings **before starting Python**. On one
Xeon Platinum 8260, PyTorch 2.13 reported AVX512 both with its default
settings and with ``MKL_CBWR=COMPATIBLE``. We measured the same twelve
:doc:`fitted exchange and attention models <recipe_assessment>` on MD17
aspirin. Labels covered 256 structures. For the gradient check we used
four batches of eight starting at 0, 64, 128 and 192, with
:math:`w_E=0.2, w_F=1`, one thread and five repeats. The three results
below crossed the :math:`10^{-4}` limit for ``fp64_dL``.

.. list-table:: Maximum scaled gradient discrepancy
   :header-rows: 1

   * - Fit
     - Default
     - Compatible
   * - Final window, seed 2027
     - 6.72e-5
     - 2.09e-4
   * - Final window, seed 2028
     - 1.70e-4
     - 9.19e-5
   * - Tapered denominator, seed 2027
     - 1.40e-4
     - 7.24e-5

The largest change in force MAE was only
:math:`1.33\times10^{-6}` kcal/(mol Å). A separate default process
reproduced all twelve maximum gradient discrepancies. Limiting PyTorch
or oneDNN to AVX2 in separate runs, or using four threads, did not change
which models exceeded the gradient limit. These changes exercise software
settings on one CPU. Repeat the experiment on the actual deployment host.

The target includes PyTorch's CPU capability, thread count and explicit
BLAS and oneDNN dispatch overrides. A change prevents reusing timing
records or comparing two reports as measurements on the same target.
Keep the process environment fixed for the lifetime of the libraries.

.. _precision-new-batches:

Test on fresh batches after calibration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A holdout that vetoes a precision plan has helped choose what to run.
Reserve other batches for estimating its error. In this example the
starting model, weights and collated coordinates were FP32. The
reference used their stored values in FP64. For each batch we checked
three steps against that reference using

.. math::

   \max_{t,i}\frac{|q_{t,i}-q^{64}_i|}{1+|q^{64}_i|}\leq 10^{-4} ,

where :math:`t` indexes repeats and :math:`i` ranges over the model
outputs and active parameter gradients. The FP64 repeats differed by
at most :math:`1.26\times10^{-11}` on this scale.

We reused 15 fitted MD17 aspirin checkpoints across targets. They cover
ordinary and accelerated fits of the two-hop example, the five-path coupling and two
attention denominators, three seeds each. All used
:math:`0.2\,\mathrm{MSE}_E+\mathrm{MSE}_F` in model units.
In the original MD17 file, take the first 1,536 entries of
``np.random.default_rng(71891).permutation(np.arange(1024, 4096))``.
This excludes training, validation and the earlier test. Use consecutive
batches of eight in that order, 32 for precision selection, 32 to veto
and 128 for final evaluation. These structures come from one trajectory.

.. list-table:: Batches exceeding the limit at fixed weights
   :header-rows: 1

   * - Target and PyTorch
     - FP32
     - Two intervals
     - One interval
     - Automatic selection
   * - Xeon 8260, 2.13
     - 142 / 1,920
     - 4 / 1,920
     - 0 / 1,920
     - 13 / 1,408
   * - V100, 2.13
     - 155 / 1,920
     - 3 / 1,920
     - 0 / 1,920
     - 1 / 1,408
   * - V100, 2.5.1
     - 152 / 1,920
     - 3 / 1,920
     - 0 / 1,920
     - 11 / 1,408

Both fixed promotions cover the radial prefix and all interactions.
With two intervals the prefix rounds back to FP32 before the first
interaction. A single interval retains the wide values on that branch.
Automatic selection started from FP32 with a budget of 20 variants.
Four plans on each target failed a veto batch and remain unresolved.
Only the 11 accepted plans contribute to the last column.

In these small models one interval **cost more** than evaluating
everything in FP64 before fusion. Median paired time ratios were 1.02,
1.08 and 1.07 in table order. On the V100 with PyTorch 2.13, median
incremental peaks were 18.8 MiB for FP32, 37.6 MiB for one interval and
37.5 MiB for FP64. These are single steps without optimizer updates.
Always time the full FP64 option if it fits.

.. _trace-failed-batch:

Trace a failed batch
~~~~~~~~~~~~~~~~~~~~~~

A gradient witness locates the **observed error**. The operation that
amplified it may be downstream. Here is a way to test that distinction.

Use the :ref:`accelerated two-hop fit <assessment-training-repeats>`
with seed 2027. Form ``new-batches.npz`` from the original MD17 file
by indexing ``R``, ``E`` and ``F`` with the 1,536 indices above and
keeping ``z`` unchanged. Run the following once per target with
different output paths. The calibration endpoints are the batches
with the fewest and most edges among the first 32.

.. code-block:: bash

   enerzyme calibrate --recipe example/compiler/two_hop_channels.yaml \
       --checkpoint work/fast.pt --dataset new-batches.npz --device cuda \
       --mode train --train-batch-size 8 --frame 0 --edge-frame 240 \
       --calibration-frames $(seq 8 8 232) 248 --holdout $(seq 256 8 504) \
       --test-frames $(seq 512 8 1528) --loss E=.2 --loss Fa=1 \
       --energy-scale std --energy-shift mean --auto-precision --algebra \
       --expected-calls 3000 --repeats 5 --replay --out policy.json

In three runs of PyTorch 2.13, all 32 veto batches passed each time.
These are single calibration outcomes. Repeating a fit or calibration
can change them.

.. list-table::
   :header-rows: 1

   * - Target
     - Selected FP64 interval
     - Active / 128
     - Failed / 128
   * - Xeon 8260
     - Interaction
     - 110
     - 12
   * - V100
     - Radial through interaction
     - 110
     - 0
   * - V100 with ``--deterministic`` and ``CUBLAS_WORKSPACE_CONFIG=:4096:8``
     - Radial
     - 0
     - 11

In both failed runs, inspect ``independent_test.trials["776"]``. The
ordinary step already failed against FP64. In
``failures.plain_vs_float64.errors.gradients_details.worst``, the largest
scaled error was in entry 6 of the first radial MLP bias. The loss
includes forces, so a second derivative downstream matters. For either
vector branch of this recipe the norm is

.. math::

   r(v) = \sqrt{v^\top v+10^{-8}},\qquad
   \nabla r = v/r,\qquad
   \nabla^2 r = I/r - vv^\top/r^3 .

Compare the ordinary and FP64 vectors immediately before each norm.
Find the atom, channel and branch with the largest Euclidean difference
in :math:`v/r`. Both runs identified the axial vector at original MD17
index 3772, atom 1, channel 7 (zero based). Its discrepancy in :math:`v`
was below :math:`2.7\times10^{-7}`. The spectral norm of the Hessian
there was about 2,731.

To probe this one value in an instrumented copy, use
``v64.detach().to(v) + (v - v.detach())`` for that three-vector. This
evaluates the norm at the rounded reference value while keeping the
derivatives of the original prefix. Recompute the same loss backward.
The maximum scaled gradient error fell from 9.68e-3 to 2.98e-4 on CPU
and from 1.66e-2 to 3.24e-5 on deterministic CUDA. Replacing all axial
vectors brought 10/12 and 11/11 failed batches within budget. Replacing
only polar vectors did so for 1/12 and 0/11.

This intervention requires the reference and changes the computation.
Use it to decide which intermediates to inspect. The failed reports
remain failed. To evaluate a revised precision plan, reserve other
geometries.

What a small control can miss
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For one five-atom test with initialized DimeNet weights, seed 105,
the CPU FP32 parameter gradient of the zero-target loss had a relative
L2 discrepancy of :math:`7.07\times10^{-4}`. In one path tensor with
entries up to :math:`2.59\times10^9`, entry 11360 was about
:math:`-1159` instead of :math:`-3.62`. Identical FP32 repeats on CPU
did not reveal this error. On a V100 the FP64 repeat itself
varied by :math:`3.96\times10^{-7}` on the scaled test, so that
comparison remained open. Initialization and the synthetic target both
matter. Inspect the actual loss at several training checkpoints.

In the earlier training control over 108 YAML definitions, six training controls on
each device were inconclusive due to a zero gradient, randomness or
state changes. At a :math:`10^{-4}` gradient budget five definitions
exceeded the limit on CPU and three on V100. The other gradient
comparisons met that limit, apart from the unstable FP64 case above.
Source, symmetry and contact checks each have their own conditions.

Compare MD settings
-------------------

Use ``--mode md`` to run the frozen potential with MD kernels enabled.
Every selected frame contributes to label errors as before. On each
control frame the evaluator also runs the same weights, graph, device
and precision with MD kernels disabled. A kernel may fall back when the
device, data type or operation is unsupported.
The report records ``sample.kernel_dispatch`` as ``untraced``. Both settings
can execute the same fallback. A zero prediction gap can therefore occur
even when no specialized kernel ran.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt --device cuda \
       --dataset heldout.npz --frames 0 5 9 --mode md --repeats 10 \
       --limit kernel_Fa=1e-4 --limit median_ms=5 --json

For a calculator with a cutoff neighbor list, also pass
``--graph-radius`` with the actual list radius. In MD mode, a radius
graph carries the same cell and periodic flags as the ASE cutoff
calculator. An isolated molecule gets a zero box with all three flags
off. This also applies to the disabled control and the independent
precision and device checks. Only ``--stress`` requests the homogeneous
strain derivative. Compare graph digests after rerunning older MD
reports that omitted the box.

For a wire or a slab, request ``--limit reimage_Fa=1e-5`` to test a
change of periodic representative at fixed edge displacements. Only
periodic lattice directions may move the atom. A frame with no periodic
direction cannot supply this evidence. Look for ``reimage_frames`` and
the chosen lattice shift in ``sample.control_maxima.reimage``. Choose
the limit in the force units of your model.

``kernel_E`` and ``kernel_Fa`` measure the largest same-device changes in
total energy and the Frobenius norm of the force difference. With ``--stress``, ``kernel_stress`` adds
the largest Frobenius norm of the stress difference. Inspect the original
frame numbers in ``sample.kernel_witnesses``. The two enabled predictions at
the original pose are each compared with the same disabled prediction.
Compare these changes to the repeat noise. ``--reference-device`` measures a separate hardware change.

With timing enabled, the output records both times for each graph.
The median of their ratios (disabled time divided by enabled time) is
``sample.timing.median_speedup``. Above one, the enabled setting was faster
in the median comparison. Below one, it was slower. The ratio includes
timing noise. Use a separate dispatch trace before attributing a change
to a particular kernel. The latency and memory budgets apply to the
enabled execution. No CUDA Graph capture or neighbor-list
construction is included. For end-to-end MD see
:doc:`../operations/receiver_execution`.

Diagnose a difference between compiler versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If changing the software stack changes the answer on the **same**
device, first load the same weights and buffers, keep the graph fixed
and compare the ordinary path. Then check individual fused operations
with an input, a cotangent and a perturbation to the cotangent or one
of the inputs. A forward check alone can miss a wrong second derivative.

For example, a smooth attention score uses

.. math::

   f(x)=\alpha x+(1-\alpha)x\sigma(x),\qquad
   f''(x)=(1-\alpha)\sigma(x)(1-\sigma(x))
              \left[2+x(1-2\sigma(x))\right].

An FP64 tensor does not guarantee FP64 coefficients. With
:math:`\alpha=0.2`, Triton 3.1 emitted the FP32 value
``0.20000000298023224`` in a binary64 instruction. An FP64
reference using the same rounded number would miss this error. The
kernel now constructs the slope and its complement separately in
the working dtype. Likewise, rounding a squared cutoff from
``10.0489`` to ``10.04889965057373`` can flip a strict comparison.
Include values on both sides of the boundary when testing a physical
term. Inspecting code generated for SM70, SM80 and SM90 caught these
differences. Only the V100 runs establish execution on hardware.

With the public EquiformerV3 MPTrj weights, change only the smooth
activation constants and repeat both implementation orders on the same
rotated Si, LiF and MgO graphs. On PyTorch 2.5.1 with Triton 3.1 the
largest scaled FP64 component discrepancy between the upstream and
recipe paths fell from :math:`1.31\times10^{-9}` to
:math:`2.12\times10^{-15}`. PyTorch 2.13 already gave errors near
:math:`2\times10^{-15}`. Both FP32 stacks stayed near
:math:`1.4\times10^{-6}`. The upstream nonfinite derivatives on
axis-aligned probes persisted. A tighter arithmetic match on smooth
inputs gives no evidence of continuity at a singular pose.

A second control uses an equivalent tensor view. For example,
``z.conj().imag`` can carry a negative sign outside the underlying storage.
A kernel reading a raw pointer must first resolve that sign. The same
applies to a restored activation or cotangent. When testing custom
saved-tensor hooks, check the whole derivative path. Ordinary indexing
outside a fused kernel can also depend on how integer tensors are
restored. Use dense, sign-resolved indices for a reference run.

Separate a structure sum from its atomic terms
----------------------------------------------

For a single structure use :math:`E=\sum_i E_i` as a control.
Recompute that sum from the same atomic energies. Compare the result
with the reported total and then with a wider calculation of the whole
model. This separates addition error from the atomic prediction error.
Enerzyme uses a dense sum when there is one known structure. All
explicit segment indices must be zero. Unspecified partitions, multiple
structures and empty rows keep their own reduction semantics. The same
rule applies to raw charge and dipole totals. The reduction keeps the
requested accumulation dtype.

We checked three initializations of a small Allegro on a 23,558-atom
periodic protein in water, repeating each three times. For each run we
kept all FP32 atomic values fixed while changing how we added them.
The table reports median absolute total energy differences from an
independent, same-weight FP64 calculation of the publisher model, in
model units.

.. list-table::
   :header-rows: 1

   * - Target
     - Scatter into one slot
     - Dense sum
   * - CPU, one thread
     - 0.001690
     - 0.000141
   * - V100
     - 0.006313
     - 0.000209

These are numerical controls on random weights. Rounding the same
atomic outputs in a different order can offset an earlier error.
For the isolated 2,489-atom protein on the V100 the median error
increased from :math:`3.66\times10^{-5}` to
:math:`7.02\times10^{-5}`, even though the largest error decreased.
Check the loss and gradients as well as the total.

Check the actual compiled callable
-----------------------------------

When wrapping the model in ``torch.compile`` yourself, compare its
forces and force-loss gradients with the unwrapped model. Keep one
geometry with nonzero forces. Check a graph break inside a coordinate
pullback even if the forward values match. ``assess`` does not apply an
extra ``torch.compile`` around the model.

For example, on CPU in FP64, a one-block Equiformer with
``backend="aot_eager"`` on PyTorch 2.5.1 reproduced the energy exactly
but gave zero forces after a graph break around species encoding. The
reference force norm was 0.62145. The largest absolute parameter
gradient difference was 1.418 for the sum of squared energies, forces,
atomic charges and molecular dipoles. Replacing just the one-hot operation
by a fixed-width scatter restored the forces exactly and reduced the
gradient difference to :math:`4.44\times10^{-15}`. On 2.13.0 both
encodings passed this particular check. The shared indicator operation
uses the fixed width for embedding, charge and frame inputs. A regression
test also requires a complete graph for an isolated pullback.

Three checks catch changes that a single energy comparison misses.

* **Start away from equilibrium.** In an FP64 CPU test with nine atoms,
  PyTorch 2.5.1 AOT eager initially returned the correct energies but
  zero forces for MatterSim, HyFF and MACE. Their maximum absolute
  reference force components were 0.01716, 0.01617 and 0.02569. Prepare
  discrete membership before differentiating distances. If custom code
  still breaks a coordinate trace, Enerzyme keeps the 2.5 pullback with
  its eager energy. Compare the first nonzero call and a later call.
* **Check which parameters receive gradients.** A batch can contain
  only self pairs after filtering. An unused neighbor weight should
  retain a ``None`` gradient. A zero tensor lets AdamW decay it.
  Use ordinary compilation when a batch may lose its final neighbor.
  Compare one optimizer step as well as the force loss.
* **Repeat with the same seed and inspect the next draw.** A last bond
  update can have no consumer but still advance the random stream before
  a node update. Enerzyme orders its native dropout masks in compiled
  force training. Inside checkpointed regions PyTorch manages random
  state during recomputation. Check dead draws and any custom dropout
  separately there.

Component budgets and aggregate errors answer different questions. For
one initialized DimeNet on the same 2.5.1 CPU stack the FP32 force loss
had matching forward outputs and a relative parameter gradient error of
:math:`3.67\times10^{-7}`. Still, 1,156 of 2,100,070 components exceeded
:math:`|\Delta g_i|/(1+|g_i|) \le 5\times10^{-4}`. Using the native
SiLU pullback in the diagnostic removed those exceedances. The bilinear
path now keeps the eager derivative schedule on that stack. The FP64
comparison still matters because the two FP32 schedules can share
large errors.

Distinguish device and coefficient errors
-------------------------------------------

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

Replay a precision policy on new frames
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use a separate set of inputs to see how well a
:doc:`saved inference policy <recipe_rotation_selection>` transfers.
This example uses untrained weights. Frame 0 screens the candidates,
frame 1 joins the rotation validation, and only frame 2 enters the
assessment.

.. code-block:: bash

   enerzyme examples water.extxyz --output water.extxyz
   enerzyme precision schnet --init-seed 105 --dtype float32 \
       --dataset water.extxyz --frames 0 --holdout-frames 1 --try-fp64-inputs \
       --tolerance E=0.001 --tolerance Fa=0.001 --output selection.json
   enerzyme assess schnet --init-seed 105 --dtype float32 \
       --dataset water.extxyz --frames 2 --precision-policy selection.json \
       --limit rotation_Fa=0.001 --require-pass --json

Use the same model, checkpoint, source dtype, device and runtime
settings in both commands. Replay verifies the saved selection and
uses evaluation mode without freezing the model. The JSON field
``precision_policy`` identifies the selection by name and digest.
For each of ``calibration`` and ``holdout``,
``sample.policy_graph_matches`` counts evaluation frames with identical
model input tensors. Version 3 adds ``sample.policy_reordered_graph_matches``
for additional frames that match after permuting directed edges together
with their image offsets. Recent selections additionally expose
``sample.policy_input_graph_matches`` for graphs that become equal only
after casting floating inputs to the selected input dtype and identifying
both signs of zero. For instance, writing FP64 coordinates to an FP32
file and reading them back may change the source bytes while leaving an
FP32 model's inputs unchanged. Mixed policies with FP64 inputs keep
those inputs wide for this check.

The first applicable match counts once per frame and split. These
checks preserve duplicate edges and every other input tensor including
charges and any cell supplied to the model. Labels and row IDs do not
enter the checks. They do not try to recognize reordered atoms,
rigid transforms or graphs with different skin edges.

Any match adds ``precision_policy_overlap`` to the review
reasons. Both splits informed the choice, so use fresh frames to
assess transfer. Zero matches alone cannot establish independence.
Version 4 requires fingerprints for the original inputs, reordered
edges and inputs at the chosen precision. Older reports remain useful
for inspection. Rerun selection before deployment.

Only the current checks and limits determine the new verdict.
``rotation_Fa`` here checks a fixed rotation. To estimate exceedance
probability on the new inputs, use ``enerzyme certify --method risk``.

In Python, pass the saved report or its path as ``precision_policy``
to ``assess``. This option measures one graph at a time on the selected
target. Use separate runs for training, frozen or MD execution, batch
checks, stress, trajectories and device comparisons. Preserve the
parameter gradient flags used during selection. A change to even one
parameter's ``requires_grad`` flag invalidates the policy. Freezing can
change which matrix multiplication runs even during evaluation. On a
three-atom FP32 GRACE-FS control, freezing the same weights changed the
force vector by :math:`3.13\times10^{-7}` in L2 norm. A policy selected
with a :math:`10^{-8}` force change budget would miss that difference.
Revalidate in the exact mode used in production.

Keep the same fusion measurements, vetoes and receiver schedule, too.
Changing the receiver tile from four edges to 1,024 on a six-atom
FP32 example changed the force by :math:`1.30\times10^{-7}` in
``first_network.yaml`` and :math:`2.36\times10^{-8}` in ``scalar.yaml``.
The weights were identical. A different order of addition is enough
to invalidate a tight numerical budget. Select precision after
choosing the execution plan.

Use the same attention backend switches during selection and replay.
Both CPU and CUDA can change the implementation of scaled dot product
attention when a backend is disabled. An older performance profile
does not record these switches. Remeasure if you overrode them.
The report checks the environment when applying the policy. Reapply
after a change, including a change made inside a context manager.

On a five-atom FP32 example in eval mode, ScalarNet used one
Flash call by default on CPU and one efficient attention call on
V100. Switching to the math implementation changed force components
by up to :math:`9.8\times10^{-8}` on both PyTorch 2.5.1 and 2.13.0.
Same-setting repeats agreed in this test. Even when a backend switch
has no effect on one shape, replay it on the deployment shapes.

Both ``compile_rotation_precision`` and ``apply_rotation_precision``
keep input fingerprints on the returned Python module. Passing that
module directly to ``assess`` reports ``precision_policy.source`` as
``attached`` and checks every retained selection. This is provenance
only. An explicit ``precision_policy`` request verifies the saved
configuration, defaults to ``eval`` and reports ``replay``.

If you select again on a returned model, save each report. Replay them
in order with ``apply_rotation_precision``, even when an earlier policy
chose ``original``. A bare ``state_dict`` carries no policy history.
Older chained selections without ``design.prior_policies`` cannot detect
a missing step. Repeat those selections before assessing transfer.
Standalone reports need no such field.

.. _original-pose-budget:

Does a stable prediction agree with FP64?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
