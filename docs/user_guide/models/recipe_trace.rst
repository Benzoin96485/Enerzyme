Find where a force loses precision
==================================

A model can pass the symmetry checks in :doc:`recipe_certification`
and still be sensitive to floating-point arithmetic. Start with a
single pose. This check costs a few evaluations and uses the installed
PyTorch backend. Save the more expensive interval calculations for
frames where a decision depends on the size of the error.

Estimate the gap on a trajectory
---------------------------------

Use a new directory. The water file contains three small examples.
Replace the preset and initialization with your own Modelhub YAML and
``--checkpoint`` for a trained model.

.. code-block:: bash

   enerzyme examples water.extxyz --output water.extxyz
   enerzyme certify schnet --init-seed 105 --dtype float32 \
     --dataset water.extxyz --method trace --split-vjp --deterministic

The status is ``estimated``. The ``Fa`` line reports a Frobenius norm
over the atomic force components and the largest absolute component.
The last two estimates separate the effect of using saved forward
values from the arithmetic in the reverse pass. A vector-Jacobian
product (VJP) seeded by one at the total energy gives the coordinate
gradient used to evaluate the forces.

To run through the file and save the evidence, use

.. code-block:: bash

   enerzyme certify schnet --init-seed 105 --dtype float32 \
     --dataset water.extxyz --method trace --all-frames --reuse-trace \
     --split-vjp --deterministic --output trace.jsonl
   enerzyme audit reports trace.jsonl

Compare ``Fa.estimated``, ``Fa.forward.estimated`` and
``Fa.reverse.estimated``. Their maxima can occur on different frames.
Read the contributions on the frame with the largest total gap in
Python. These functions stream the saved records without a model.

.. code-block:: python

   from enerzyme.certification import read_reports, summarize_reports

   peak = summarize_reports("trace.jsonl")["maxima"]["Fa.estimated"]
   row = next(r for r in read_reports("trace.jsonl") if r.metadata["frame"] == peak["frame"])
   print("Largest total gap on frame", row.metadata["frame"])
   print("Total", row.checks["Fa"]["frobenius"])
   for part in ("forward", "reverse"):
       print(part, row.evidence["saved_forward"][part]["frobenius"])

The graph records PyTorch tensor operations (ATen). With
``--reuse-trace`` the iterator keeps at most four layouts. It checks
the replay against the original computation on each frame and records
``captured``, ``reused`` or ``recaptured`` under ``evidence.reuse.action``.
Tensor inputs, including coordinates and neighbor arrays, come from
the current frame. Unsupported operations or a mismatch after
recapture stop the check. Discrete labels held fixed for a comparison
are identified in ``evidence.fixed_choices`` when present. Changing
those labels is a separate source of error.

Trace reuse distinguishes tensor strides, shapes and types. For example,
two equal coordinate arrays can be contiguous and transposed. A layout
branch may give the same FP32 result for both while losing different
terms to cancellation. Checking the rounded outputs alone would miss
this difference. Random rotations capture the identity through the
same matrix multiplication used for each sampled pose, since that
operation can also change the layout.

Each check needs a complete energy and force prediction. A single
graph with :math:`N` atoms and :math:`H` ensemble members uses
``E[1, H]`` and ``Fa[N, 3, H]``. Without a member axis use one
scalar energy and ``Fa[N, 3]``. A missing or empty force cannot
establish a zero error. These checks establish the output dimensions.
They cannot establish that the returned force equals the negative
energy gradient.

For a model that assigns fragments online, the fit runs again on every
pose. The FP64 control uses that pose's integer labels. Check
``labels_sha256`` under ``fixed_choices`` to see if the labels changed
between frames. Identical labels do not guarantee identical centroids.
The trace cannot freeze a floating-point centroid as a discrete choice.

Fixed-execution checks compare the Python, NumPy and PyTorch random
states. Run them separately from other work that uses these generators
in the same process. If the check reports random draws, verify that
dropout is off and the assignment uses an explicit seed. The built-in
fragment layer preserves Python's random state across its first import
of the clustering library. Actual draws by the model or the fit are
still visible to the check.

For interruption recovery add ``--resume`` to the same command. To
inspect a few frames in Python without writing a report, use

.. code-block:: python

   import torch
   from enerzyme import certify_frames

   for result in certify_frames(
       "schnet", "water.extxyz", init_seed=105, dtype=torch.float32,
       method="trace", split_vjp=True, reuse_trace=True, indices=[0, 2],
   ):
       print(result.metadata["frame"], result.checks["Fa"]["frobenius"])

When the first replay disagrees
--------------------------------

Check the field and the maximum absolute difference in the error.
Compare several ordinary evaluations of the **same** pose, including
the first call in a new process. Keep the model in evaluation mode and
enable gradients for forces. A one-time change can come from a JIT
execution plan. A persistent change can also indicate different
branches, fused operations or nondeterministic reductions.

One example arose in the EquFlash geometry check. This standalone
control in a source checkout uses only torch and e3nn. Run each
command in its own process.

.. code-block:: bash

   python scripts/audits/check_harmonic_vjp.py
   python scripts/audits/check_harmonic_vjp.py --dtype float64
   python scripts/audits/check_harmonic_vjp.py --disable-jit-optimizations

For six fixed vectors :math:`x_i` and fixed incoming gradients
:math:`v_i`, it compares :math:`Y_{\leq 3}(x_i/\|x_i\|)` and
:math:`\nabla_{x_i}\langle v_i,Y_{\leq 3}(x_i/\|x_i\|)\rangle`.
On one CPU thread with deterministic algorithms, PyTorch 2.13.0 and
e3nn 0.5.6 or 0.5.9, all forward values agreed. At seed zero the largest
first-to-second gradient change was :math:`1.91\times10^{-6}` in FP32
and :math:`8.88\times10^{-16}` in FP64. It vanished in the FP32
control with JIT optimizations off. The second and fourth evaluations
agreed throughout. Other inputs can agree from the start.

The check requires matching values and formats even for a small gap.
If the target is steady-state execution, warm up the same model and
force path explicitly before calling ``certify`` in Python. Record that
choice. The result then covers the checked execution after warm-up.
It does not establish a bound on the first call.

Read the three numbers
-----------------------

Let :math:`F_p` denote the force evaluated on the recorded low-precision
path. Widen its inputs **after** their conversion to the candidate
format. The following two replays use these same stored numbers.

* :math:`F_h` promotes the forward and reverse operations to FP64.
* :math:`F_s` runs the reverse operations in FP64 using the saved
  low-precision forward operands. The energy stays fixed at the
  low-precision result.

The default trace comparison obeys the vector identity

.. math::

   F_p-F_h=(F_p-F_s)+(F_s-F_h).

The report takes norms **after** subtraction. The reverse estimate
is :math:`\|F_p-F_s\|_F` and the forward estimate is
:math:`\|F_s-F_h\|_F`. They can point in opposite directions.
For instance, contributions of :math:`0.01` and :math:`-0.009` to
the same component leave a total change of just :math:`0.001`.
Inspect all three numbers before deciding where to increase precision.
For ensembles each reported gap takes the worst member separately.

FP64 replay can share errors with the candidate. For example, it
preserves the information lost when a spherical table was originally
rounded. It also starts with the candidate's rounded coordinates.
To measure changes to predictions when you reload a model at a
different precision, use ``--reference-dtype`` in a sampled or risk
test. That comparison includes input conversion.

Which value of a table enters the replay?
------------------------------------------

A constant may arrive as FP64 and immediately be cast to FP32.
With uniform FP32 storage, the converted table is the fixed operand
when every use starts with that cast. The report lists these sites in
``evidence.graph.stored_casts``. To study the effect of replacing a
table, compare the new model against the original predictions.

The two :doc:`mixed input policies <recipe_rotation_selection>` have
explicit FP64 regions. Their promoted replay starts with the stored
FP64 operand and removes the narrowing. The CPU real reference uses
the same convention. For example, let :math:`E(x)=x c`, with a stored
constant :math:`c=1+2^{-25}` cast to FP32 before multiplication.
At :math:`x=1` the executed energy is one. The mixed-input replay
estimates an energy gap of :math:`2^{-25}`. Its reverse-only replay
keeps the saved coefficient equal to one, so the force difference
also comes entirely from the forward pass.

Look for ``cast_rule = preserve_fp64_operands`` in mixed-input trace
evidence. A zero difference from a promoted evaluation still allows
roundoff shared by both evaluations. Use :doc:`recipe_numerics` to
check a critical pose against real arithmetic on CPU.

Check a GPU execution
----------------------

Run on the target device. The following example requests deterministic
PyTorch algorithms and a reproducible CUDA workspace for this command.

.. code-block:: bash

   CUBLAS_WORKSPACE_CONFIG=:4096:8 enerzyme certify schnet \
     --init-seed 105 --dataset water.extxyz --device cuda --dtype float32 \
     --method trace --fp64-mode eager_trace --split-vjp --deterministic

A fused kernel can hide an operation needed for replay. In
``eager_trace`` the candidate keeps its normal dispatch. The comparison
uses eager operations, requests math attention and disables optional
molecular dynamics kernels. Calling the candidate force :math:`F_c`,
the total now includes another term,

.. math::

   F_c-F_h=(F_c-F_p)+(F_p-F_s)+(F_s-F_h).

Read ``evidence.dispatch.Fa`` for :math:`\|F_c-F_p\|_F`. The two
split terms describe the comparison path. A large dispatch gap calls
for checking the kernel and its settings before attributing the
difference to FP32. The command reports observed discrepancies.
A deterministic run alone gives no error bound for the kernel.

Test orientations and precision policies
------------------------------------------

.. code-block:: bash

   enerzyme certify schnet --init-seed 105 --dataset water.extxyz \
     --method sampled --pairs 8 --compare-fp64 --fp64-mode trace --split-vjp

Compare ``rotation_Fa``, ``fp64_Fa``, ``fp64_forward_Fa`` and
``fp64_reverse_Fa``. Rotation tests compare two poses. The FP64
comparison uses the first pose of each pair, on identical rounded
inputs. In ``sampled``, ``risk`` and ``precision`` the default
``--fp64-mode model`` promotes a model copy. Choose ``trace`` to
lift the recorded operations or ``eager_trace`` to include a separate
dispatch check. A trace comparison requires execution outside autocast.
See :doc:`recipe_rotation_selection` to include the measured terms
in an automatic precision decision.

Check a difficult pose with intervals
---------------------------------------

These two CPU commands need the
:doc:`certification extra <../../getting_started/installation>`.
Select a frame with ``--frames``. The first command isolates the
backward pass with the saved forward operands fixed. The second
includes a real-arithmetic reference for the full recorded program.

.. code-block:: bash

   enerzyme certify schnet --init-seed 105 --dtype float32 \
     --dataset water.extxyz --frames 0 --method vjp --bits 192 \
     --elementary-units 4 --adjoint-block-size 64 --output backward.jsonl

   enerzyme certify schnet --init-seed 105 --dtype float32 \
     --dataset water.extxyz --frames 0 --method roundoff --bits 192 \
     --compare-fp64 --fp64-mode trace --split-vjp --output arithmetic.jsonl

Read ``checks.reverse_Fa.observed`` in the VJP report. Its interval
compares the executed backward pass to real arithmetic at the recorded
operands. The optional ``conditional`` entry assumes the arithmetic
model in :doc:`recipe_numerics`. Four elementary units are an
illustrative assumption. The 64-channel blocks preserve directions
in the adjoints. The VJP result alone leaves the forward error open.

For the full calculation inspect ``checks.Fa.observed`` and
``evidence.fp64_control.vs_real.Fa``. The latter checks how closely
FP64 replay approached the real trace on **this pose**. If the real
reference is unresolved, inspect its radius and the reason before
increasing ``--max-reference-bits``. A wide conditional upper bound
can coexist with a small measured error. Only the measured interval
can establish that the execution actually missed a tolerance here.

How to interpret a real report
--------------------------------

For example, one CPU run of these commands (PyTorch 2.13, seed 105,
the first water frame) gave the following force norms. Values can
change with software, hardware or thread settings.

.. list-table::
   :header-rows: 1
   :widths: 52 22 26

   * - Comparison
     - FP64 estimate
     - Observed gap against the real replay, rounded for display
   * - Full calculation
     - 4.69484e-6
     - 4.69484e-6
   * - Forward operands
     - 4.63370e-6
     - 4.63370e-6
   * - Reverse arithmetic
     - 1.97447e-7
     - 1.97447e-7

On this frame the FP64 force itself was within :math:`3.09\times10^{-15}`
of the real trace. The conditional backward bound with 64-channel
blocks was about :math:`0.0104`. For a budget of :math:`10^{-5}`,
the observed backward error met the budget, while the conditional
bound left it open. The larger forward term makes the forward path
a useful place to start profiling.

.. _saved-error-budget:

Try a different error budget
-----------------------------

Use the reports saved above. This step reads the recorded evidence once.
It needs neither a model nor a rerun of the interval analysis.

.. code-block:: bash

   enerzyme audit reports trace.jsonl --error-budget Fa=1e-5
   enerzyme audit reports backward.jsonl --error-budget reverse_Fa=1e-5
   enerzyme audit reports arithmetic.jsonl --frame 0 \
     --error-budget Fa=1e-6 --error-budget reverse_Fa=1e-6

On the example frame the second command reports ``observed within``
and ``conditional_on_saved_forward undetermined``. The third command
has a tighter budget. The observed total exceeds it and the reverse
part remains within it. The elementary-function budget was omitted for
that run, so the conditional comparison is unavailable.

* For ``estimated`` the comparison describes only the measured FP64
  proxy. An eager trace can also report ``dispatch_E`` and
  ``dispatch_Fa``. Its forward and reverse estimates use eager kernels.
* For an observed enclosure :math:`[L,U]` and budget :math:`b`,
  ``within`` means :math:`U\le b` and ``exceeded`` means
  :math:`L>b`. Otherwise the comparison is ``undetermined``.
* A conditional bound above the limit leaves the question open.
  ``conditional`` covers both passes under the arithmetic model.
  ``conditional_on_saved_forward`` fixes the recorded forward values.
  For ``Fa`` the latter includes the observed forward contribution
  and bounds the reverse arithmetic. The comparison uses the tightest
  available bound with that scope. It excludes extra assumptions on
  the observed intermediate adjoint magnitudes.
* If the full arithmetic check succeeds but the optional split fails
  on a frame, its total still counts. The unavailable parts appear as
  ``unavailable``. Requesting a split budget on a file recorded without
  the split raises an error.

In Python use the same limits on a report in memory or a file.

.. code-block:: python

   from enerzyme.certification import read_reports, summarize_reports

   limits = {"Fa": 1.e-6, "forward_Fa": 1.e-6, "reverse_Fa": 1.e-6}
   row = next(read_reports("arithmetic.jsonl"))
   print(row.compare_errors(limits))
   summary = summarize_reports("arithmetic.jsonl", error_budget=limits)
   print(summary["error_budget"]["Fa"])

These limits apply to Frobenius errors in model units. For a rotation
budget use :doc:`recipe_rotation_selection`. No budget query changes
the recorded status or extrapolates to unsaved structures.

How loose is a conditional bound?
----------------------------------

Run ``enerzyme audit reports backward.jsonl``. Look for the largest
ratio between a conditional upper bound and the observed upper endpoint
for the same error on the same frame. In the example above the reverse
ratio is about :math:`0.0104/(1.97\times10^{-7})\simeq5.3\times10^4`.
The bound allows many rounding patterns beyond the one measured.

For each scope the summary records the value and frame attaining

.. math::

   \max_{i\in I}\frac{B_i}{U_i}, \qquad
   L_i\le\|\Delta_i\|_{\rm F}\le U_i.

Here :math:`B_i` is the conditional bound and :math:`I` includes
only resolved references with :math:`L_i>0` and a finite quotient.
``maxima`` counts every available bound, even when the ratio is
undefined. The ratio is descriptive. A large ratio alone says
nothing about whether the error exceeds your tolerance.

.. code-block:: python

   from enerzyme.certification import summarize_reports

   reverse = summarize_reports("backward.jsonl")
   print(reverse.get("bound_ratios", {}).get("reverse_Fa.conditional"))

In a ``vjp`` report the reverse bound always fixes the saved forward
operands. For a ``roundoff`` report with a split, compare
``Fa.conditional`` for the complete calculation to
``Fa.conditional_on_saved_forward`` for the same total with the
forward execution fixed. ``Fa.reverse.conditional_on_saved_forward``
uses only the reverse term in both numerator and denominator.
