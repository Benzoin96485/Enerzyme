Diagnose a training discrepancy
===============================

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
checkpoints in :doc:`recipe_paired` we used eight batches of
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
:doc:`fitted exchange and attention models <recipe_paired>` on MD17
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
