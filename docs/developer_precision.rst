Numerical validation and local precision
========================================

.. _numerical-diagnosis:

Diagnosing numerical differences
--------------------------------

Use ``enerzyme diagnose`` to investigate a rejected rule without
writing a profile. Use ``--graph-id`` to select a complete recipe
candidate, including any combination of rewrites. Use ``--operation``
to isolate a rule at the largest number of sites in the search. A tie between different plans,
a missing candidate or a fallback raises an error. The rest of the model
uses the same calibration baseline on both sides. For example, run

.. code-block:: bash

   enerzyme diagnose --mesh-side 3 --dtype float32 \
       --operation drude_mesh_field --fp64-anchor --out mesh.json
   CUBLAS_WORKSPACE_CONFIG=:4096:8 enerzyme diagnose \
       --only equflash --device cuda --dtype float64 --deterministic \
       --atoms 64 --seed 1016 --operation reduce_product --max-variants 7 \
       --workspace-mib 11500 --loss forces --out force.json

The first command runs periodic PENNe on CPU. The second runs a large
synthetic training example that can require several GiB of device memory.
For an existing checkpoint, use the Python interface on a representative
batch, with autograd enabled and the model in its intended mode.

.. code-block:: python

   from enerzyme.diagnostics.numerics import diagnose

   report = diagnose(model, batch, "project_uvu", repeats=4, fp64_anchor=True)
   pair = report["comparison"]
   print(pair.get("gradients", pair["errors"]))
   print(report["float64_controls"]["verified"])
   print(report["against_fp64"]["reference"]["errors"])

Reproduce the calibration input
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep the same frame, model, weights and execution mode. For a supervised
force loss, repeat the training weights and units from calibration.
For example, with a trained attention recipe and its normalization
statistics stored in a checkpoint, compare the operation listed in
``workload.operations`` at the same site.

.. code-block:: bash

   enerzyme calibrate --config model.yaml --checkpoint trained.pt \
       --dataset heldout.npz --frame 0 --train-batch-size 8 \
       --mode train --dtype float32 --algebra --max-variants 16 \
       --loss E=0.2 --loss Fa=1 --energy-scale std --energy-shift mean \
       --out fit.json
   enerzyme diagnose --config model.yaml --checkpoint trained.pt \
       --dataset heldout.npz --frame 0 --train-batch-size 8 \
       --dtype float32 --operation parallel_linear --max-variants 16 \
       --loss E=0.2 --loss Fa=1 --energy-scale std --energy-shift mean \
       --fp64-anchor --out probe.json

Use the same ``--ff`` for a Modelhub entry. For a named model set
``--block-backend`` on both commands. Use ``--loss frozen`` in the
diagnostic to match calibration with ``--mode frozen``. With a static
``fuse_layers: true`` configuration, ``keep_recipe`` records whether
both controls retain the installed recipe blocks. ``keep_projections``
tracks whether these blocks can also reuse the static radial groups.
Both settings apply to the promoted control, subject to its own dtype
and byte limits. A previously deployed mapping is ignored.
``--conditioning`` separately measures the unfused directional response.

For one periodic cell, pass the same ``--graph-radius`` and ``--stress``.
The diagnostic accepts ``--loss stress=0.3``. Use ``--loss stress`` for
the original zero-target stress probe. With no weights the loss stays
a zero-target probe even when the dataset contains labels. In Python,
``diagnose(..., loss={"E": 0.2, "Fa": 1.}, keep_recipe=True)`` expects
labels in model units. Labels never supply a missing prediction.
External atom or graph scalars are held fixed under coordinate changes.

Recheck a combination
~~~~~~~~~~~~~~~~~~~~~

A composition can change the order of sums and the input of a nonlinear
operation. A bound on each separate change need not hold for their
composition. In ``fit.json`` choose the record you want to investigate.
For example, list every tried combination in a single-model profile.

.. code-block:: python

   import json
   from pathlib import Path

   fit = json.loads(Path("fit.json").read_text())
   for row in fit["records"] + fit["skipped"]:
       key = row["workload"]
       if len(key.get("operations", [])) > 1:
           print(key["graph_id"], key["operations"], key["sites"])

Replace ``--operation parallel_linear`` in the diagnostic above with
``--graph-id`` and one complete printed ID. The command uses the live
candidate list. It refuses missing or ambiguous IDs and partial
fallbacks. For Python, pass ``graph_id=key["graph_id"]`` to
``diagnose(model, batch, ...)`` in place of the operation name.

* Match the search budget, workspace, ``--search-strategy`` and
  ``--tolerance`` when reproducing a calibration. The diagnostic searches
  with algebra enabled. A schedule that requires two edge endpoints
  to be built can be absent from this single-batch search.
* Compare the full ``workload``, ``keep_recipe`` and ``keep_projections``
  (absent means false).
  The ID names the alternative. It does not identify the weights,
  device, input batch or control graph. With static fusion on, replacing
  the installed block with a single-operation candidate can also remove
  a previous rewrite.
* For ``--dataset`` compare ``batch_sha256``, including the ordered
  edges, auxiliary fields and requested labels after conversion to
  model units. For a second edge endpoint use
  ``edge_controls.batch_sha256``. Two batches of identical shape can
  have different targets. Also match checkpoint tensors, target and loss
  settings. Use new frames separately to test transfer.

On six fitted MD17 aspirin attention models we compared four individual
operations at two static settings on two batches of eight structures
each. The 576 comparisons passed the :math:`10^{-4}` budget against
the calibrated control and FP64. In the 384 CPU and deterministic
V100 cases the error summaries matched exactly across commands. In
the other 192 V100 cases even the ordinary path varied on repetition.
Exchanging static controls in 288 pairs left 192 main error summaries
unchanged. Checking the control and workload caught all exchanges.

Read a diagnostic
~~~~~~~~~~~~~~~~~

Read the results in this order.

#. **Check the control.** Compare the original graph with itself and the
   candidate with itself. Each run resets the Torch RNG on a private model
   copy. ``first_to_warm`` and ``warm_repeat`` compare the first and second
   warmup pairs, respectively, with the first measured pair.
   Check ``reference_repeats``, ``candidate_repeats`` and ``paired_repeats``
   for later variation. Stateful layers, stochastic forwards and different
   reduction schedules can complicate these comparisons.
#. **Locate the difference.** ``comparison`` describes the first warm pair.
   A missing gradient, a nonfinite entry or a layout change invalidates it.
   For a reference entry :math:`x` and a candidate :math:`y`, the check is
   :math:`|y-x|/(1+|x|)` at every entry, with limits of ``1e-4`` for FP32 and
   ``1e-8`` for FP64. Each section reports the failing count, strict sign
   reversals among those failures, the worst tensor and flat index, and
   the relative L2 difference over the concatenated section. A small L2
   difference alone cannot certify small components. It is undefined for
   a zero reference norm.
#. **Check precision separately.** ``--fp64-anchor`` promotes the same
   inputs, weights, stored tables and evaluation lookups. Inspect
   ``float64_controls`` first. Each consecutive pair of the three FP64
   runs must agree within ``1e-8``. An unstable control disqualifies both
   ``against_fp64`` comparisons, even if their measured errors relative to
   the final run meet the budget. Older reports leave reference stability
   unknown. This control still uses the model's cutoffs,
   regularization and discretization. It cannot validate these modeling
   choices or recover information already lost when storing the inputs.
   In Python, ``diagnose(..., fp64_anchor=True)`` also accepts explicit
   mixed input policies. The model's FP64 coordinates remain unchanged
   when its FP32 layers are promoted. Check ``input_policy`` and specify
   the same ``tolerance`` used in calibration. By default both use
   ``1e-8`` for FP64 coordinates, even with FP32 weights.
#. **Separate loss terms.** For training use ``--loss energy``, ``forces``
   or, on the mesh, ``stress``. The joint loss adds mean squared energy,
   mean squared force and, where enabled, squared Frobenius stress.
   Training comparisons require a finite loss and at least one parameter
   gradient. A joint backward can reach just an energy bias. Check
   ``--loss forces`` separately before drawing conclusions about force
   training. A zero gradient may still need a different input.
   Frozen inference still computes forces. Compare several geometries
   with the same edge count, then exercise changed neighbor lists.

The initialized examples in
:file:`test/fixtures/validation/numerical_diagnosis.json` show why these
controls matter.

* On one 64-atom EquFlash geometry, recomputing each of eight reduced
  products with identical operands gave a maximum local relative L2
  difference of ``1.65e-16`` or less in FP64. Peak input magnitudes grew
  from 4 to nearly 5,000. The final gradient differed by ``1.06e-11`` in
  relative L2, yet 9,908 entries exceeded the pointwise limit. Scaling
  the convolutions by the square root of the mean degree suppressed this
  amplification. Changing ``conv_denominator`` changes the model and
  requires separate model validation.
* In periodic PENNe on CPU, the FP32 energy-only comparison failed for 85
  gradient entries. The separate force and stress checks passed. Both
  FP32 paths differed more from the promoted graph than from each other.
  In TUCIP, deterministic FP32 sharing of the outer product passed against
  the original, yet both paths failed the FP64 control.
* At the same precision, the five-site Equiformer ``project_uvu``
  candidate passed every check on two eight-atom inputs. Both paths
  also passed against their FP64 control. This evidence is specific to
  the sampled weights and geometries.
* An approximation can be more accurate than the direct expression.
  In the earlier TUCIP kernel, the small-distance series
  kept the FP32 radial second derivative within ``1e-7`` of a longer
  double-precision series for unit scale. Just beyond the series branch,
  the direct expression lost about ``1e-3`` in that derivative. None of
  the 792 cloud pairs evaluated in the three 12-atom controls fell in
  the tested interval, so this local hazard cannot explain those runs.
* Even exact algebraic identities can lose precision. With real input
  1, imaginary input 0 and weights 1 and :math:`2^{24}`, the three-product
  SO(2) algorithm rounds the sum of the weights to :math:`2^{24}` in FP32.
  Subtracting the imaginary weight loses the entire real component.
  Test imbalanced channels and the actual weight distribution before
  selecting a contraction.
* Check analytic invariants independently. Expanded polynomial windows
  can turn negative just inside the cutoff. Use a factored polynomial
  and its derivatives as a control. The DPA3 exponential switch guards
  the inner exponent where the outer gate and its first two derivatives
  already round to zero, avoiding nonfinite derivatives on the tail.

.. _conditioning-probe:

Measuring sensitivity without a rewrite
---------------------------------------

Use ``--conditioning`` in place of ``--operation``. This mode uses the
named model's ordinary backend, disables optional layer plans and
runs both sides in double precision. For example, run

.. code-block:: bash

   CUBLAS_WORKSPACE_CONFIG=:4096:8 enerzyme diagnose \
       --only equflash --atoms 64 --seed 1016 --dtype float32 \
       --device cuda --deterministic --conditioning --direction-seed 0 \
       --out response.json

The probe rounds the input coordinates to FP32 once, moves each component
to an adjacent FP32 number in a seeded random direction, then promotes
both coordinate sets to FP64. Parameters and other inputs stay fixed.
Both probes use the same stored tables and evaluation lookups.
Conditioning needs FP64 measurements. A layer that downcasts the
observed outputs or block states can round away the perturbation.
The probe stops on those narrow observations. It cannot detect every
cast inside an unobserved operation.
Training mode checks the objective before reporting physical responses.
Use ``--loss frozen`` to probe a model without parameter gradients.
Block hooks compare sender and receiver indices where available and
reject a changed observed neighbor list. ``blocks`` tracks scalar and
equivariant node states in execution order. The response for a quantity
:math:`f` is

.. math::

   A_f = \frac{\lVert f(R+\delta R)-f(R)\rVert_2 / \lVert f(R)\rVert_2}
              {\lVert\delta R\rVert_2 / \lVert R\rVert_2}.

A zero reference norm gives an undefined relative change. Check
``repeat_gradients`` and ``repeat_outputs`` on the identical input before
interpreting the perturbation. This finite difference measures a single
direction. It depends on the coordinate origin, weights, batch and loss.
It does not estimate a worst-case bound. Keep the probe separate from timing.

In three directions on the initialized 64-atom EquFlash example above,
the joint gradient amplification ranged from 159,942 to 183,713.
With ``--core-params '{"conv_denominator":5.531161722459396}'`` the
same three probes ranged from 0.57 to 1.08. This ablation changes the
model. The default denominator and checkpoint convention are unchanged.
See :file:`test/fixtures/validation/stability_controls.json` for the
per-block results and comparisons with Equiformer, TUCIP and SchNet.

Validating stable primitives
----------------------------

For the polynomial windows, evaluate the factored form that vanishes
at the closer endpoint. If :math:`x=r/r_c`, the outer form is
:math:`(1-x)^q \sum_{i=0}^{p-1}\binom{q+i-1}{i}x^i`.
Near the origin exchange :math:`p,q` and :math:`x,1-x` and take the
complement. The covalent ZBL CUDA path uses the corresponding factored
first and second derivatives. Check both signs, the values outside
support and mixed derivatives with respect to distances and radii.

For the Gaussian Coulomb potential shared by TUCIP and SO3LR, use
:math:`u=(ar)^2` and expand :math:`\mathrm{erf}(\sqrt{u})/\sqrt{u}`
through degree 7 in FP32 and degree 12 in FP64 for :math:`u\leq 1/4`.
Feed safe arguments to *both* branches before selecting a value. Check
the analytic limit at coincidence and the derivative used in the
force shift. ``VecLayerNorm`` evaluates FP16 and BF16 inputs in FP32
before casting back, retaining its existing normalization floor.
The independent boundary tests are in :file:`test/operators/test_stable_numerics.py`.

A charge correction has a subtraction in its backward as well as in
its forward pass. Rounding before summing the shared bias gradient
can undo a more accurate mean. The optional ``include_readout`` path
uses the layer stack at construction to keep this reduction in FP64.
Its nonpersistent dtype buffer follows ``model.to(...)``. In the
two trained SchNet fixtures the extended path reduced charge bias
gradient errors on CPU and V100. Interaction parameters on FF07
still exceeded the pointwise limit with this change alone. See the local accumulation examples
in :doc:`/user_guide/operations/performance`.

.. _local-precision-search:

Inferring local precision before fusion
---------------------------------------

Start with the trained module in its intended mode. Use an FP32 batch and
provide one or more separate validation batches. Run offline with autograd
enabled and autocast disabled, before wrapping the model in a compiler or
creating an optimizer. A static inspection does not need a batch.

.. code-block:: python

   from enerzyme.models.mp.fusion import explain_layers
   from enerzyme.models.mp.precision import compile_precision

   choices = explain_layers(model)
   for key in ("precision_regions", "core_precision_regions"):
       for region in choices[key]:
           print(region["operations"], region["params"])

   prepared, evidence = compile_precision(
       model, batch,
       calibration_batches=[second_training_batch],
       holdouts=[validation_batch],
       loss_reduction="sum",
       tolerance=1e-4,
       max_variants=16,
       exhaustive=True,
   )
   for row in evidence["candidates"]:
       print(row["regions"], row["verified"], row.get("accuracy"))
   if evidence["verified"]:
       model = prepared

The first group, also returned by ``precision_regions(model)`` in
``mp.precision``, ends at reductions with known rounding boundaries. ``EdgeEnergyReduce`` can widen its sum and normalization.
For ``EnergyReduce`` and ``ChargeConservation`` the compiler walks
the specific versions of ``Ea`` or ``Qa`` consumed by the reduction.
It can keep an arbitrary number of preceding ``AtomicAffine`` operations
in FP64 while an unrelated layer uses other fields. It stops at an
additional reader, field alias, conditional producer, shared producer,
hook or opaque access to the input dictionary. A compatible final dense
readout can also retain its bias through centering. This path leaves the
matrix product in FP32 and rounds the other channels after the affine.

For ``DrudeEnergy``, ``accumulation_precision: float64`` widens both
the diffuse and soft pair terms before they are combined. Virtual sites
can nearly cancel the host charge. Widening only the final sum skips
the loss in those individual kernels. For host sites :math:`a,b` the
local reduction per interacting pair is

.. math::

   P_{ij}=\sum_{a,b}q_{ia}q_{jb}
          K(\|R_i-R_j+v_{ia}-v_{jb}\|^2,w_{ia},w_{jb}).

The tensor path widens the inputs, the kernel evaluation and the
accumulation onto atoms, then restores the input dtype. The optional
CUDA pair kernel already uses FP64 internally. The SCF field, mesh,
convergence criterion and coordinate precision stay unchanged.
For periodic pairs the supplied image vector is widened after graph
construction. Check predictive drift as well as symmetry.

The compiler evaluates the original settings first. Each expansion adds
one reduction or one private producer. The queue visits combinations in
order of the number of added operations, breaking ties by layer indices.
``max_variants`` counts alternatives beyond the baseline. The first
passing configuration wins. ``exhaustive=True`` continues collecting
evidence within the same budget. A wider candidate may fail after a
narrower one passes. The ordering minimizes scope and makes no assumption
about which GPU runs an FP64 operation fastest.

Following a gradient error into the Core
----------------------------------------

If the first group fails, the remaining budget covers the second group,
``core_precision_regions``. Set ``search_core=False`` to disable this phase.
Read ``evidence["core_search"]`` to find the following information.

* ``anchor`` indexes the candidate whose postprocessing is retained.
  When the worst original gradient belongs to the head, prefer a
  measured correction covering that parameter over an unrelated
  reduction that happens to bring its error below the limit.
* ``residual_parameter`` identifies the worst remaining gradient above
  the bound. The compiler locates each execution of its block on the
  schedule. A parameter can have several uses.
* ``boundaries`` records the largest scaled discrepancy in each observed
  state and, in training, in its loss derivative. Register the gradient
  probes after computing forces and stress so they see the training
  backward pass. Reject a trace that disagrees with unobserved execution.
  In evaluation only the forward states guide selection.

Try the failing block, its immediate producers and intervals covering
them before distant operations. Prefer short spans and standalone
projections, then larger loss-derivative discrepancies. These signals
rank trials. Every trial must still pass the end-to-end checks below.
The search has a finite budget and does not prove global minimality or
select the fastest passing configuration.

Inside one span, use differentiable FP64 views of the current weights
and cast declared floating inputs at entry. Round the state on exit
and round side outputs tapped by a head. Preserve checkpoint keys,
integer indices and the optimizer's FP32 parameters. The index in
``steps.i`` is the zero-based execution position. A tied block can run
at different precisions on different steps. A private linear projection
can also form its own closed span. Disable cross-layer reuse of projections
and windows that would hand an already rounded value to a wider step.

For example, the following TUCIP Core parameters keep precision through
the subtraction of neighboring cloud centers and the initial radial
basis. A second span widens the embedding. The public output of the
preprocessor is rounded between the two spans. The centers used for
discrete neighbor selection keep their original precision.

.. code-block:: yaml

   precision_spans:
     - [pre_sequence.0.centers, pre_sequence.0.displacement, pre_sequence.0.radial]
     - [embed]

To expose a new stateless stage, declare ``precision_fields`` as a tuple
of the floating ``GraphContext`` fields it reads, possibly empty.
Embedding data fields come from ``input_fields``. A message can declare
``precision_projections`` for private linear submodules. A preprocessor
can implement ``precision_paths()`` and ``bind_precision_path(path)`` to
own its rounding boundaries. Implementations must preserve the public
layout and discrete topology. Avoid mutable state and hidden tensor
inputs. Hooked stages, scripted modules and batch normalization prevent
a span from crossing that stage. The builder checks a requested list
against the supported paths, including order and contiguity.

Calibration and independent validation
--------------------------------------

The reference promotes the same weights and floating inputs to FP64 in
an unfused copy. Check first and repeated calls under the same torch RNG.
Reference repetitions must agree within the tighter of the requested
tolerance and ``1e-8``. For every candidate compare each element to the
reference using ``abs(candidate - reference) / (1 + abs(reference))``.
Validate energy, forces, atomic energies, charges, dipole and the available
physical terms. Training adds every participating parameter gradient of
the squared energies and forces with ``mean`` (default) or ``sum``
reduction. ``stress=True`` also checks a single periodic system's stress
and adds its squared Frobenius norm to the loss. Preserve the public
tensor layouts, gradient participation and dtypes. Compare repeat calls
at candidate precision as well. An unstable reference, failed search or
failed holdout leaves the original precision settings in place.
The primary batch and optional ``calibration_batches`` all participate
in selection. The first failing baseline input guides the search.
For multiple inputs, ``calibration_focus`` identifies that batch (zero
is the primary input). Each candidate records the checks it ran under
``calibration``. Stop on a failing input to avoid redundant probes.
Only after selection do holdouts check the winner. They can veto it
and never select a replacement.

The return value is a clean copy without a fusion plan. Build the optimizer
on that copy, or merge the selected layer arguments into the original
configuration and reload the same checkpoint. A precision change changes
the program signature. Calibrate fusions again on the accepted baseline.
``enerzyme calibrate --auto-precision`` performs these two phases
in order with initialized parameters and the mean training loss. The
second phase still checks both its baseline and the FP64 reference.
An unverified precision result produces no fusion records for that model.
The decision is specific to the inputs, loss, weights and device tested.

Reproducing the trained checkpoint comparison
---------------------------------------------

.. code-block:: bash

   PYTHONPATH=. PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
     python scripts/benchmarks/compiler/bench_precision.py test/fixtures/main_legacy/schnet_default.pt.gz \
       --device cuda --repeats 16 --out precision.json

Repeat with ``--device cpu`` and ``schnet_ff07.pt.gz``. The benchmark
uses a 2,000-atom synthetic geometry with 83,828 directed edges and a
held-out batch of 32 molecules with 20 atoms each. It evaluates all
12 combinations, including the original, under the sum objective.
The entries below are the largest scaled gradient errors on the large
geometry for the default checkpoint.

.. list-table::
   :header-rows: 1

   * - Scope
     - CPU
     - V100
   * - Original
     - 4.73e-4
     - 1.48e-3
   * - Charge centering
     - 5.44e-3
     - 1.71e-3
   * - Affine through centering
     - 6.51e-4
     - 4.14e-4
   * - Bias through centering
     - 7.19e-5
     - 6.64e-5
   * - Bias through centering plus energy sum
     - 1.26e-4
     - 7.64e-5

Both devices selected the bias-through-centering region at ``1e-4``.
Holdout gradient errors were 9.60e-6 and 1.56e-5 respectively.
Rebuilding from ordinary layer arguments reproduced the selected
outputs and gradients exactly. The median selected/original time ratios
over 16 alternating pairs were 0.989 on CPU and 1.018 on V100.
The FF07 checkpoint had no passing combination of these postprocessing
regions on either device. See :file:`test/fixtures/validation/auto_precision.json`
for the original comparison and initialized-model controls.

Measuring Core precision on SchNet and TUCIP
--------------------------------------------

The trained SchNet FF07 fixture uses the same systems and sum objective
as above. The TUCIP preset uses initialized weights (seed 241), eight
atoms, mean reduction, calibration seed 25 and validation seed 44.
Repeat with ``--device cpu`` and with ``--block-backend recipe``.
Run the audit on the native model to measure transfer after selection.

.. code-block:: bash

   export PYTHONPATH=. PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
   python scripts/benchmarks/compiler/bench_precision.py test/fixtures/main_legacy/schnet_ff07.pt.gz \
       --block-backend native --first --device cuda --out ff07.json
   python scripts/benchmarks/compiler/bench_precision.py --preset tucip --block-backend native \
       --first --device cuda --audit --out clouds.json

Both implementations chose the same regions and rebuilt exactly from
the reported layer parameters. The table gives the largest scaled
gradient error and the median ratio of selected to original training
time over 12 alternating pairs on the native path.

.. list-table::
   :header-rows: 1

   * - Workload
     - Original
     - Selected
     - Holdout
     - Time ratio
   * - FF07 CPU
     - 3.91e-3
     - 6.30e-5
     - 1.60e-5
     - 1.004
   * - FF07 V100
     - 3.84e-4
     - 1.81e-5
     - 9.65e-6
     - 1.089
   * - TUCIP CPU
     - 1.56e-3
     - 6.19e-5
     - 1.87e-5
     - 1.005
   * - TUCIP V100
     - 1.58e-3
     - 8.42e-5
     - 2.04e-5
     - 1.001

Both SchNet runs retained the bias through charge centering. The CPU
added only ``steps.0.message.pre``. The V100 needed ``embed`` through
``steps.0``. TUCIP initially exceeded the bound in thousands of gradient
elements despite small output errors. The V100 selected the first
geometry span shown above. The CPU also selected the embedding.

On 16 additional TUCIP geometries (8 and 16 atoms, seeds 1 through 8),
the selected plan passed all 16 on CPU and 15 on V100. One V100
gradient error reached 1.35e-4. To include that difficult input in
a separate search and test the resulting plan on new molecules, run

.. code-block:: bash

   python scripts/benchmarks/compiler/bench_precision.py --preset tucip --block-backend native \
       --first --device cuda --calibration-seeds 2 --max-variants 32 \
       --audit --audit-start 101 --out clouds-multiple.json

The CPU kept the same spans. The V100 kept the center and displacement
calculations wide, rounded at the geometry boundary, then widened the
embedding through the third interaction. Each device passed the two
calibration inputs and the holdout. In an independent single-step audit on seeds
101 through 108, each passed 15 of 16 geometries. The remaining case
exceeded the bound for the gradient of ``blocks.2.cov_mlp.2.weight``
on the 16-atom input with seed 103. Its largest scaled gradient error was 5.53e-4 on CPU and 1.43e-4
on V100. The original V100 path passed that case. Increasing precision
over a larger subgraph can change cancellation elsewhere. Include
representative sizes in the holdouts before deploying a plan. The audit
reports transfer after selection and cannot change the winner.
See :file:`test/fixtures/validation/core_precision.json` for the measurements.
