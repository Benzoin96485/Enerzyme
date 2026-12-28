Compare execution on different devices
=======================================

Keep the model and :ref:`input graphs <assessment-inputs>` fixed.
For a failed force budget, :ref:`compare with FP64 <original-pose-budget>`.
For a training discrepancy, :ref:`trace the batch <trace-failed-batch>`.
Return to the :ref:`assessment verdict <assessment-verdict>` before
comparing designs.

When the same device changes an answer
--------------------------------------

If a large discrepancy follows one card, isolate the device before
changing the model or the tolerance. Record its physical UUID and the
software versions. The index ``cuda:0`` can refer to different devices
across allocations.

1. Keep the same inputs, layouts and allocation sizes. Copy a known
   finite tensor between ordinary device buffers and compare each copy
   with the original on the host. Retain the buffers until they have
   all been checked. Repeat a simple elementwise calculation with
   exactly representable results.
2. Run the same program on another card. If a plain copy differs,
   set aside **all** results collected on the affected allocation,
   including apparent passes, and rerun them elsewhere. A discrepancy
   in a copy cannot be explained by the order of a floating-point sum.
3. If both controls pass, compare the model's repetitions, then change
   one variable at a time. Start with edge ordering and arithmetic
   precision before drawing conclusions about a fused operation.

One V100 in our tests returned incorrect FP32 copies in two software
environments. A smaller control passed on the same device. The larger
control and the model checks were rerun on a different allocation.
This diagnostic cannot identify the faulty component or certify a card.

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

For a reproducibility check, enable ``--deterministic`` before
evaluating the model. In Python, changing the policy between the
forward and a pullback affects only subsequent operations. Indexed
couplings, sparse attention and rotations recheck the policy before
an atomic reduction. A frozen Cartesian message may have to recompute
its tensor expression to honor the change, increasing temporary
memory. Previously summed values retain their original rounding.
Even exact repeats on one device do not imply agreement after
permuting neighbors or changing device. See
:ref:`sparse-execution-decisions` for the execution trade-offs.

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
  to order. See the :ref:`worked example <repeat-and-reorder>`.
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
cannot change a verdict. The default unlabelled loss skips this
diagnostic. Explicit zero labels with ``--loss`` count as supervision.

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

.. _repeat-and-reorder:

Does exact repetition settle an order discrepancy?
--------------------------------------------------

Consider an FP32 ET recipe without a calibration policy. Use seed 241,
a 5 Å neighbor radius and zero labels for total energy and force.
For a single graph the loss is

.. math::

   L = E^2 + \frac{1}{3N}\sum_{i,k} F_{ik}^2.

We measured three frames of the 545-atom HcgC trajectory on a V100
with PyTorch 2.5.1 and 2.13.0. Each row covers six cases. Each case
compares the first gradient to five repeats and six reversed steps.
A case exceeds the limit when any component has :math:`d>10^{-4}`.

.. list-table::
   :header-rows: 1

   * - Input order
     - Deterministic algorithms
     - Repeat over limit
     - Reversal over limit
   * - Neighbor library
     - Off
     - 6/6
     - 6/6
   * - Neighbor library
     - On
     - 0/6
     - 2/6
   * - Same sorted rows on both stacks
     - On
     - 0/6
     - 5/6

Both libraries found the same directed edges in different orders.
Sorting fixed the starting order across stacks, but reversal still
changes the order of summation. See
:ref:`how to compare ordered inputs <runtime-edge-order>`.

We reran these 18 ET cases with an FP64 control for each edge order.
With deterministic algorithms enabled, FP32 repeats agreed exactly
within each order. Reversal exceeded the limit in 9 of 12
cases, up from 7 in the table. **All 18 cases** exceeded the limit
against FP64 in both orders. In FP64 the largest gradient discrepancy
under reversal was below :math:`8\times10^{-13}`.

At the worst original-order component in each of the 12 repeatable
cases, the absolute ``loss_signal`` was below :math:`1.3\times10^{-7}`.
The absolute ``model_response`` exceeded :math:`5.7\times10^{-4}`.
Investigate how the model propagates the same incoming derivatives.
This split alone cannot identify a faulty kernel.

Check more than the first two steps. In a separate deterministic
ViSNet check on one frame, gradients on sorted edges first changed
at step six on PyTorch 2.5.1 and step five on 2.13.0. Both changes
were below the repeat limit. This check had no FP64 comparison.

For ET, replacing :math:`E^2` with :math:`N^2(E/N)^2` still failed
the reversal limit in all six ordinary library-order cases.
Replacing it with :math:`(E/N)^2` cleared both FP32 limits but
changed the relative weight of the force term. Keep the failure
on the requested loss. Compare against FP64 on the **same** graph
and loss before blaming a specific optimization. These zero-label
controls say nothing about the error of a trained potential.

Where to investigate next
-------------------------

.. toctree::
   :maxdepth: 1

   recipe_training_precision
   recipe_runtime_precision
   recipe_numerical_controls
