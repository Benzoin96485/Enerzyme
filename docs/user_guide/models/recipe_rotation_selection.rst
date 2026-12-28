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

If you used an early development build, regenerate any policy marked
``enerzyme.rotation_precision.v1`` and start a new file for sampled or
risk checks. The old distance calculation could round a difference
just above the limit down to equality. You can keep your model
checkpoint. Version 2 of the **policy** records the distance rule in
``design.distance_rule``. Version 3 retains the ordered ``design.graph_sha256``
list and adds ``design.edge_multiset_sha256`` for detecting graph reuse
across neighbor-list builders. New reports also store
``design.input_multiset_sha256`` at the selected model's input precision.
These additional fingerprints are for overlap checks only. Timing, model execution and cache keys keep the original
edge order.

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

Check for conflicting budgets before a search
----------------------------------------------

If the reference itself changes noticeably under rotation, a new
execution may have to change its predictions to reduce the rotation
error. Try this optional check first. It runs only the original model.
Use the same frame population, weights, device, and sampling rule as
the intended search. Keep a separate data split for any final evaluation.

.. code-block:: bash

   enerzyme precision schnet --init-seed 105 --dataset water.extxyz \
     --check-budgets --all-frames --pairs 64 --seed 23177 \
     --tolerance E=0.001 --tolerance Fa=0.001 \
     --change-tolerance E=0.001 --change-tolerance Fa=0.001 \
     --output budgets.json

This writes a diagnostic. It cannot be applied as a precision policy.
Try it when you need to distinguish a budget conflict from a missing
candidate. If you only need a policy, you can go straight to selection.
Screening can discard poor candidates in a single pair and finish
sooner than a separate check of the reference.
By default a pair tests all selected frames. Use ``--frame-sampling uniform``
to test one randomly selected frame per pair and diagnose **mean** risk.
The Python entry point is ``enerzyme.check_rotation_budgets(model, graphs,
tolerance={"Fa": 0.001}, change_tolerance={"Fa": 0.001})``.

* ``statistical_conflict`` (exit 1) means the lower confidence limit
  on joint failure probability exceeds ``--max-probability``. This
  constraint applies to any fixed replacement, including policies the
  compiler has never tried. Inspect the reference, the units and both
  budgets before spending time on a larger search.
* ``undetermined`` (exit 0) leaves the question open. Try selection
  with fresh poses. The validation step still needs an **upper** limit
  on the chosen candidate's risk. Never treat this exit code as a pass.

The check compares exact distances between the stored, aligned outputs
of the numerical model. This includes the effects of rounding during the
model run and the coordinate alignment. Use a fixed, repeatable execution, with independent
poses and thresholds specified before sampling. Changing thresholds or
comparing multiple designs requires fresh trials or an appropriate
multiple-comparison plan. The default check uses 64 pairs and a different
seed from selection. It does not test candidate timing, identity-pose
drift, or arithmetic error. See :doc:`recipe_certification` for a
worst-case test on a rigorous reference enclosure.

Stop a reference check early
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you suspect a large conflict, decide **before sampling** how often
to check. The following command looks after 4 and 8 pairs, and finishes
after at most 32. A single call reuses the draws and evaluates each
pose once. Use new seeds if you change the plan.

.. code-block:: bash

   enerzyme precision schnet --init-seed 105 --dataset water.extxyz \
     --check-budgets --all-frames --pairs 32 --check-at 4 --check-at 8 \
     --seed 83177 --tolerance Fa=0.001 --change-tolerance Fa=0.001 \
     --output staged-budgets.json

In Python, pass ``pairs=32, check_at=(4, 8)`` to
``check_rotation_budgets``. Give strictly increasing positive counts
below ``pairs``. The report lists the completed checks in ``looks``.
``pairs`` is the actual number of trials. ``planned_pairs`` is the cap.
Only a lower limit **above** the allowed failure probability stops
the check early. A small observed count never approves a policy.

For :math:`m` planned checks, including the final one, each one-sided
limit uses :math:`\alpha=(1-\mathrm{confidence})/m`. The union bound
protects the decision even though the samples overlap. For example,
with three checks at 95% simultaneous confidence, four separations in
the first four pairs give :math:`L=(0.05/3)^{1/4}` and a failure
probability lower limit of about 20%. This exceeds the default 5%.
This correction can make the final limit weaker than a single
fixed-sample check. Omit ``--check-at`` if you prefer that check.
Do not inspect a series of independent command outputs at the full
confidence level and stop at the first conflict.

What happens exactly at a limit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Equality passes. The vector :math:`(1,2^{-30},0)` has squared norm
:math:`1+2^{-60}`, so it exceeds a limit of 1 even though an ordinary
FP64 norm can return 1. The source check compares squared distances
directly. Sampling, screening, identity checks and validation compute
the distance on the stored aligned rows and round it **up** to the
nearest representable binary64 upper endpoint. Comparing that endpoint
with a binary64 budget gives the same decision as the exact comparison.
The comparison needs host support for binary64 subnormals. It does
not certify the arithmetic inside the model or estimate the error in
the alignment. See :ref:`developer-distance-rule` for the implementation.

How a lower limit follows from the reference alone
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For each observable use a rotation limit :math:`r` and change limit
:math:`c`. A source pair is **separated** if any reference gap is
greater than :math:`r+2c`. Apply the same test to every requested
member and graph within a trial. Let :math:`q` be the probability of
this union event. The triangle inequality requires a separated pair
to violate at least one of three candidate limits, namely rotation
or drift at either of its two poses.

The selector tests rotation and drift at the **first** pose only.
Let :math:`p` be its joint failure probability, and :math:`b\le p`
the drift failure probability at one pose. For a fixed graph selection
:math:`X` the two poses are independent. Thus the extra probability of
drift only at the second pose is at most
:math:`\mathbb E[b_X(1-b_X)]\le b(1-b)`. This also covers the
all-frame trial with shared poses, using the union over frames.
Maximizing over :math:`0\le b\le p` gives

.. math::

   q\le p+b(1-b)\le
   \begin{cases}
   2p-p^2 & p\le 1/2,\\
   p+1/4 & p>1/2.
   \end{cases}

Take the one-sided Clopper–Pearson lower limit :math:`L` on :math:`q`
from the count ``separated_pairs``. The reported ``probability_lower``
is obtained by inversion,

.. math::

   p\ge
   \begin{cases}
   1-\sqrt{1-L} & L\le 3/4,\\
   L-1/4 & L>3/4.
   \end{cases}

For example, with a single predeclared check, 64 separated pairs in
64 independent trials give :math:`L=0.05^{1/64}` at 95% confidence.
The resulting lower limit on :math:`p` is about 70.4%. The confidence
statement concerns this sampling population. It gives no lower bound
on the failure probability of a different collection of geometries.

Keep more digits in the coordinates
------------------------------------

If two atoms are close to each other but far from the origin, converting
both positions to FP32 before subtracting them can lose the displacement.
For example, the FP32 spacing at :math:`2^{10}` is :math:`2^{-13}`.
Write :math:`r_p` for rounding to format :math:`p`. For an edge from
:math:`i` to :math:`j` with image displacement :math:`s`, compare

.. math::

   \begin{aligned}
   d_p &= r_p\big(r_p(r_p(x_j)+r_p(s))-r_p(x_i)\big),\\
   t_p &= \operatorname{sum}_p\big(r_p(d_{p,k}^2)\big)_{k=1}^3,\\
   D_p &= r_p\big(\sqrt{r_p(t_p + r_p(3\cdot10^{-30}))}\big).
   \end{aligned}

Here :math:`\operatorname{sum}_p` denotes the working-precision reduction.
Rounding :math:`d_{64},D_{64}` once at the
output can preserve information that :math:`d_{32},D_{32}` lost.
Other paths, such as a layer that reads positions directly, can still
lose digits. Check your own coordinate ranges.

.. code-block:: bash

   enerzyme precision schnet --init-seed 105 --dtype float32 \
     --dataset water.extxyz --frames 0 1 --holdout-frames 2 \
     --try-fp64-inputs --tolerance Fa=0.001 --change-tolerance Fa=0.001 \
     --fp64-mode trace --fp64-tolerance reverse_Fa=0.001 \
     --seed 391 --output input-policy.json

With ``--try-fp64-inputs`` (Python ``try_fp64_inputs=True``), the
compiler also screens two variants when FP32 execution is allowed.

* ``fp32_fp64_inputs`` keeps the floating graph inputs in FP64 and
  uses FP32 weights. Type promotion depends on the operations. Some
  projections require matching types and reject this variant.
* ``fp32_fp64_geometry`` computes the first geometry layer in FP64,
  including its learned parameters if present. The following layers
  receive the floating graph fields in FP32. Integer indices stay
  unchanged. This works with ordinary pair geometry and nested features
  such as moving cloud centers. Selection checks the field contracts,
  avoids shared weights across this boundary and requires a final force
  layer. The force differentiates the energy with respect to the original
  FP64 positions, including paths through later casts.

Read ``selected_model.input_dtype`` when present. Otherwise use
``selected_model.dtype``. For a geometry boundary, ``geometry_dtype``
and ``graph_after_geometry`` describe the two stages. The measured
energy and force dtypes may differ. ``enerzyme certify``,
``enerzyme benchmark`` and ``enerzyme predict`` apply the input setting
with ``--precision-policy``. When calling a mixed model yourself, supply
a graph dictionary with all floating fields in FP64, outside autocast.
Keep the original coordinate precision when reading data. Casting back
cannot recover lost digits. Use statistical risk and trace replay with
both policies. For a CPU policy, use ``--method roundoff`` to check
the arithmetic at one pose or ``--method vjp`` to freeze the forward
calculation. See :ref:`geometry-cast-roundoff`. Both methods require
supported operations and reject implicit narrowing.

For a mixed policy chosen with ``trace`` or ``eager_trace``, the
identity and validation reports both record
``fp64_control.cast_rule = preserve_fp64_operands``. See
:doc:`recipe_trace` for an example involving a constant table.
Re-run selection if an earlier policy lacks this field. Start a
new output file for earlier mixed-input trace journals. Replaying
the policy or resuming a journal checks the convention automatically.

Include forward and backward error in the search
-------------------------------------------------

A rotationally consistent result can still differ from a calculation
at higher precision. Give that difference its own budget. The
following example limits both the total and the two parts described in
:doc:`recipe_trace`. It rechecks the chosen policy with a new seed.

.. code-block:: bash

   enerzyme precision schnet --init-seed 105 --dataset water.extxyz \
     --frames 0 1 --holdout-frames 2 --seed 429 --deterministic \
     --tolerance Fa=0.001 --change-tolerance Fa=0.001 \
     --fp64-mode trace --fp64-tolerance Fa=0.0001 \
     --fp64-tolerance forward_Fa=0.0001 --fp64-tolerance reverse_Fa=0.0001 \
     --output split-policy.json

   enerzyme certify schnet --init-seed 105 --dataset water.extxyz \
     --all-frames --joint-frames --method risk --seed 9057 --deterministic \
     --precision-policy split-policy.json --require-statistical-pass \
     --tolerance Fa=0.001 --change-tolerance Fa=0.001 \
     --fp64-mode trace --fp64-tolerance Fa=0.0001 \
     --fp64-tolerance forward_Fa=0.0001 --fp64-tolerance reverse_Fa=0.0001

The first pose of each pair supplies the FP64 comparisons. The limits
also apply to the original orientation on every supplied graph.
``forward_Fa`` or ``reverse_Fa`` enables the split automatically.
In Python, pass ``fp64_mode="trace"`` and a dictionary such as
``fp64_tolerance={"Fa": 1e-4, "forward_Fa": 1e-4, "reverse_Fa": 1e-4}``.
With ``eager_trace``, use ``dispatch_E`` and ``dispatch_Fa`` to set
limits on changing the kernels for the replay. Only a requested
metric contributes a failure. A check against a promoted execution
still has no worst-case guarantee against real arithmetic.

Keep ``--deterministic`` consistent during policy selection,
verification and use. On CUDA, follow the device example in
:doc:`recipe_trace`. Execution settings are part of the replay check.
For example, the CUDA target records the installed Triton version and
whether a calculator explicitly enabled or disabled MD kernels. A
change in these settings requires a fresh selection. When you see
``target`` in a mismatch message, compare ``source.target`` in the
report with the settings of the current process.

If you also use a captured CUDA graph for energy and force calls,
create it **after** setting the execution mode. Capture a new graph
when changing deterministic or MD kernel settings. The graph retains
the kernels chosen at capture time and rejects such a change on replay.

Some fast kernels add contributions to the same gradient in an
unspecified order. With ``--deterministic``, sparse query/key and value
attention, fixed-graph Cartesian messages and packed UMA skip the
affected kernels. This can change timing, memory use and the last
digits of the result. Evaluate repeated calls with the same inputs and
device before relying on a custom kernel. A reproducible run alone
cannot establish a worst-case rounding error bound.

Try a finer spherical grid
---------------------------

Grid resolution is independent of floating precision. For example,
SiLU on a finite spherical grid can show orientation error even in
FP64. Ask the compiler to try explicit minimum integration orders
with the same learned tensors.

.. code-block:: bash

   enerzyme precision equiformer_v2 --init-seed 105 --dataset water.extxyz \
     --dtype float64 --no-downcast --frames 0 --holdout-frames 1 2 \
     --tolerance Fa=1e-7 --change-tolerance Fa=0.001 --seed 343 \
     --quadrature-order 11 --quadrature-order 17 --output grid-policy.json

Inspect ``candidates[].policy.tables.quadrature`` for the changes.
For an equiangular grid and order :math:`p`, increase each dimension
to at least :math:`2(\lfloor p/2\rfloor+1)`. For a Lebedev grid
select the smallest packaged order at least as large as both the
current order and :math:`p`. The transformation checks the typed
``s2_grid`` and ``s2_project`` pairs and preserves shared owners.
The report records unsupported requests and duplicate resolutions.
The requested order gives no exactness guarantee for a nonpolynomial
activation. Separate prediction limits still apply.

In Python use ``quadrature_orders=[11, 17]``. To inspect a candidate
before running the search, use

.. code-block:: python

   from enerzyme import rebuild_precision_tables
   from enerzyme.certification import load_model

   original = load_model("equiformer_v2", init_seed=105)
   candidate, record = rebuild_precision_tables(
       original, quadrature_order=17, preserve_fp64=True,
   )
   print(record["quadrature"])
   print(record["preserve_fp64"])

This returns a new FP64 model. ``preserve_fp64=True`` keeps double
inputs in supported RMS normalization and envelope softmax
reductions that would otherwise run in FP32. The selector tries
these changes separately when applicable. To keep the original grid,
omit ``--quadrature-order``. For a direct comparison on your own data
see :doc:`recipe_precision_report`.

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

For a drift or FP64 comparison alone, the second rotation is still
drawn to preserve the same sequence of first poses, but the model
runs only on the first pose. Pair counts describe trials. Requesting
a rotation tolerance adds the second model evaluation.

Replaying a policy reconstructs the selected computation and checks its
identity. It skips installations of other local precision plans.
A closed FP64 projection between SchNet scalar features preserves their
symmetry contract. The numerical check still measures the effects of
rounding the result back to the feature dtype.

When you supply ``--fp64-tolerance``, let :math:`g_{k,t}(R)` denote
the gap for a requested metric :math:`t` on graph :math:`k` in
:doc:`recipe_trace`. Its budget is :math:`\xi_t`. The combined test
still counts at most one failure per pair,

.. math::

   I_{\rm joint}(R,S)=\max\left(I(R,S),
   \mathbf{1}\{\exists\,k,t:\;g_{k,t}(R)>\xi_t\}\right).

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

Choose the count before sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The automatic count is the cheapest one that can succeed. It can
reject a good candidate. For example, consider a **single** standalone
test with a 5% budget and 95% confidence. If the true failure rate is
1%, passing the 59-pair test requires zero failures, with probability
:math:`0.99^{59}\approx 0.553`. At 256 pairs the test permits up to six
failures and its probability of passing is about 0.985. For a proposed
pair count :math:`n`, let :math:`k` be the largest count meeting the
upper-limit criterion. The pass probability for a hypothesized rate
:math:`p` is

.. math::

   \Pr(\text{pass}\mid p)=
   \sum_{j=0}^{k}\binom{n}{j}p^j(1-p)^{n-j}.

Use ``--pairs 256`` at the outset if the larger validation cost is
acceptable. In a search the multiplicity correction can reduce
:math:`k` and the pilot can remove a candidate before validation.
An inconclusive result does not establish a high failure rate.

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

For trace comparisons with more than four input layouts, the
statistical test processes up to 128 pairs together. It groups
evaluations by layout and reuses a checked trace. This can help
when the atom and edge counts vary. The same seed determines the
frame draws, the rotation pairs and their original indices. A
failure on multiple frames still counts once per pair. Early
rejection checks the first pair and then complete groups of pairs.
It can do extra work before rejecting a candidate. Each sampled
pose must still pass the replay checks.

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
