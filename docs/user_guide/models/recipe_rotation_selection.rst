Choose inference precision with a rotation budget
=================================================

Start with :doc:`recipe_certification` to make ``water.extxyz``. Decide
how much a rigid rotation may change energy and forces, and how far the
new execution may move predictions away from the original. Pick these
budgets before looking at validation poses. The examples below use
0.001 in each observable's own units for illustration.

Select and recheck a policy
----------------------------

.. code-block:: bash

   enerzyme precision schnet --init-seed 105 --dataset water.extxyz \
     --frames 0 1 --holdout-frames 2 --min-latency-gain 0.05 --repeats 7 \
     --tolerance E=0.001 --tolerance Fa=0.001 --output policy.json

   enerzyme certify schnet --init-seed 105 --dataset water.extxyz \
     --precision-policy policy.json --method risk --seed 9027 \
     --all-frames --joint-frames --require-statistical-pass \
     --tolerance E=0.001 --tolerance Fa=0.001 \
     --change-tolerance E=0.001 --change-tolerance Fa=0.001

   enerzyme benchmark schnet --init-seed 105 --dataset water.extxyz \
     --precision-policy policy.json --profile 3

The first command writes the policy, the second repeats the risk test
with fresh poses, and the last profiles one frame. Keep ``--device``,
``--dtype``, the model source and checkpoint choices the same across
commands. Replace the example graphs and untrained weights before using
the result in production. A policy can legitimately choose ``original``.
For a trained model, :doc:`../../getting_started/prediction` walks through
selecting a policy with ``--test-mode`` and applying it directly with
``enerzyme predict --precision-policy``.

The selector works in evaluation mode on the supplied model. It can try
FP32, FP64, local FP64 regions identified by the compiler, and FP64 with
reconstructed numerical tables where supported. The local plans can
include energy reductions and internal Core operations. ``--max-local``
limits their count. Use ``--no-downcast`` to exclude FP32 candidates on
an FP64 source. Rebuilding a table can change a trained potential even
when its symmetry improves. The separate drift test guards against that.

Read ``policy.json``
~~~~~~~~~~~~~~~~~~~~~

1. Inspect ``design`` for the input fingerprints, budgets, validation
   order and seeds. The CLI reserves ``--holdout-frames`` for validation.
   The pilot evaluates the other selected frames with the same
   ``--screen-pairs`` rotation pairs for every candidate (default two).
   A failure removes the policy from this search. Pilot samples
   contribute no evidence to the final probability limit.
2. Compare ``candidates`` using ``median_ms``, ``mad_ms`` (median absolute
   deviation) and ``samples_ms``. Each repeat measures mean time per
   preconstructed graph after screening. With ``--min-latency-gain 0.05``
   the source comes before alternatives that save less than 5% in
   measured median time. If it fails validation the search can still
   choose a slower policy. Timing noise, workload changes and data
   preparation can change the order. Benchmark again on your application.
3. Look for ``identity_drift`` and ``validation``. Each policy under
   consideration must first meet the drift budget on all supplied
   geometries at their original orientations. It must also pass a fresh
   test on the specified frame population, including the holdouts.
   Search stops at the first
   passing policy. An early rejection has no fixed-sample upper limit.
4. A ``statistical_pass`` report can be replayed. An ``unresolved`` report
   records the reason, exits with code 1 and cannot be applied. A
   too-small ``--pairs`` count can make success impossible even for zero
   failures. Omit it to use the automatic count.

Use trusted policy files. Replay compares the source weights, buffers,
options, program, numerical library versions and target, checks the recorded selection and verifies
the reconstructed model. The digest detects accidental edits. It cannot
authenticate a report, inspect arbitrary Python implementations or
guarantee transfer to new configurations. Re-run selection after changes
to the code, target or workload. Use :doc:`named_models` for layer
calibration with ``enerzyme calibrate --auto-precision``, including
training gradients. The rotation selector here covers inference only.

Use a fixed, deterministic model in evaluation mode. Changes to the
default Python, NumPy or PyTorch random streams during the trial cause
an error. Custom generators, mutable state and nondeterministic device
kernels still need independent review. Select a fresh 32-bit seed before
each independent experiment. The recorded validation seed belongs to
that experiment and should be excluded from later pilot searches.

What the statistical pass means
-------------------------------

Let :math:`k` index the fixed graphs, :math:`a` the candidate,
:math:`b` the original and :math:`j` an observable. For each independent
Haar pair :math:`R,S\in SO(3)` evaluate predictions in the original frame.
Write :math:`Y_{a,k,j}(R)` for the energy or pulled-back forces. For
:math:`E` use the absolute value and for :math:`F` use the Frobenius norm.
The two discrepancies are

.. math::

   d_{k,j}(R,S) &= \|Y_{a,k,j}(R)-Y_{a,k,j}(S)\|,\\
   c_{k,j}(R) &= \|Y_{a,k,j}(R)-Y_{b,k,j}(R)\|.

The reference is evaluated at the **first** pose. Define one failure
per pair. By default it is shared across all selected graphs and metrics,

.. math::

   I(R,S)=\mathbf{1}\{\exists\, k,j:\;
      d_{k,j}(R,S)>\tau_j \;\lor\; c_{k,j}(R)>\eta_j\}.

``--tolerance`` supplies :math:`\tau_j`. In ``precision``, the default
drift limit is :math:`\eta_j=\tau_j`. Supply ``--change-tolerance``
for every selected quantity to replace it. In ``certify --method risk``
only the requested events enter the test. Give drift limits and either
``--reference-dtype`` or ``--precision-policy`` to test drift there.

For :math:`f` failures in :math:`n` independent pairs, set
:math:`\alpha=1-\text{confidence}` and let :math:`m` be the number of
policies surviving the pilot. Use :math:`m=1` for a standalone risk
test. The one-sided Clopper–Pearson upper limit with a Bonferroni
correction is

.. math::

   p_+ =
   \begin{cases}
     1 & f=n,\\
     \mathrm{Beta}^{-1}(1-\alpha/m;\, f+1,n-f) & f<n .
   \end{cases}

Here :math:`\mathrm{Beta}^{-1}` is the beta quantile function. Acceptance
requires :math:`p_+\le p_{\rm budget}`. For zero failures
:math:`p_+=1-(\alpha/m)^{1/n}`, giving the minimum sample count

.. math::

   n_{\min}=\left\lceil
      \frac{\log(\alpha/m)}{\log(1-p_{\rm budget})}
   \right\rceil .

At 95% confidence and a 5% budget this gives 59 pairs for one policy
and 94 for six survivors. Sharing the same validation pairs across
policies is compatible with the correction. Independence is required
across pairs. The test assumes a fixed execution and fixed graphs.
It supplies no probability model for new molecules, time steps or
rounding. If you tune thresholds after inspecting a result, validate
again with independent poses and account for repeated decisions.

Spend fewer evaluations on a large dataset
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``--frame-sampling uniform`` when the question concerns a uniformly
drawn frame from the supplied list. This changes the probability being
estimated. The default ``all`` is appropriate when **any** supplied
frame failing a rotation pair matters. Use the same design in independent
validation. For example, on the water file from the walkthrough,

.. code-block:: bash

   enerzyme precision schnet --init-seed 105 --dataset water.extxyz \
     --frames 0 --holdout-frames 1 2 --frame-sampling uniform \
     --tolerance Fa=0.001 --seed 214 --output mean-policy.json

   enerzyme certify schnet --init-seed 105 --dataset water.extxyz \
     --precision-policy mean-policy.json --method risk --seed 1063 \
     --all-frames --joint-frames --frame-sampling uniform \
     --tolerance Fa=0.001 --change-tolerance Fa=0.001

Write :math:`I_k` for the event above restricted to one frame.
For each rotation pair draw an independent index :math:`K` uniformly
with replacement from the :math:`M` selected entries. The tested risk is

.. math::

   p_{\rm mean}=\Pr[I_K=1]=\frac1M\sum_{k=1}^M\Pr[I_k=1],
   \qquad p_{\rm all}=\Pr[\max_k I_k=1].

The same binomial limit applies to the chosen event. For example,
if one frame in 100 always fails and the rest never do, the mean
risk is 1% while the all-frame risk is 100%. Duplicating a frame
changes its weight. No individual-frame guarantee follows from
the reported mean limit.

For :math:`n` pairs this changes the number of frame and pair
combinations in validation from :math:`Mn` to :math:`n`. With a drift
comparison each combination uses two candidate predictions and one
reference prediction. Screening, timing and the veto on predictions at
the original orientations are unchanged. In particular the veto still
checks **every** selected entry, including holdouts that happened to
receive no random pair. Inspect ``validation.frame_pairs`` and
``validation.pairs_per_frame`` in the policy. Entries follow the
calibration list then the holdout list. In Python use
``frame_sampling="uniform"`` with ``compile_rotation_precision``,
``certify(..., method="risk")`` on a graph list or
``certify_frames(..., method="risk", joint=True)``.

Use the compiler from Python
----------------------------

.. code-block:: python

   import json
   from enerzyme import apply_rotation_precision, compile_rotation_precision
   from enerzyme.certification import load_model
   from enerzyme.diagnostics import benchmark

   model = load_model("schnet", init_seed=105)
   graph = {"Za": [1, 1], "Ra": [[0., 0., 0.], [0.74, 0., 0.]]}
   selected, policy = compile_rotation_precision(
       model, graph, tolerance={"E": 1e-3, "Fa": 1e-3},
       min_latency_gain=0.05, repeats=7,
   )
   if policy["status"] == "statistical_pass":
       restored = apply_rotation_precision(model, json.loads(json.dumps(policy)))
       print(policy["selected"], benchmark(restored, graph, repeats=5))
   else:
       print(policy["reason"])

The original stays unchanged. An unresolved search returns a copy
with its original settings. When calling the model directly, prepare
its graph on the selected device with the selected input dtype.
For detailed marginal statistics, see :doc:`recipe_precision_report`.
