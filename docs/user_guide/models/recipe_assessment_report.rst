Read an assessment report
=========================

A report records the model that ran, the checks you requested and the
inputs behind its verdict. To create one, see :doc:`recipe_assessment`.
When a run fails, :ref:`locate the observation <assessment-failure>`.
If the difference between two runs is surprising, first check
:ref:`whether the runs are comparable <assessment-compatible>`.

Check the selected model
------------------------

A nondefault ``--ff`` requires a Modelhub document. The reader accepts
YAML merge defaults and numeric keys in Modelhub data settings. In Modelhub
YAML write floats such as ``1.0e-8`` with a decimal point and a signed
exponent. The trainer reads ``1e-8`` as text. Standalone recipes use string
keys. Python also accepts a built model or a dictionary
such as the result of ``YamlHandler.read_yaml()``. Pass the file itself
to detect duplicate keys before a dictionary discards them.

Compare ``model.definition_sha256`` for the selected potential and
``model.tensors_sha256`` for its tensors. The expanded definition groups
execution choices such as ``optimize`` or ``fuse_layers``. Keep the
reporting units fixed when comparing two schedules for the same
checkpoint or the same untrained initialization. For example, changing
the energy scale from 1 to 0.1 also divides a force discrepancy by
ten and can turn a failed tolerance into a pass. A paired comparison
rejects this change. Independent fits can have different normalizations
if both predictions are converted to the units of the labels.
The full file hash also covers unrelated training settings.
Within a pair the execution plans may differ. Across seeds keep each
side's program, module options and dispatch policy fixed. The paired
helper checks ``program_sha256``, ``options_sha256`` and, for replay
or receiver plans, ``dispatch_sha256``. Reassess older reports when
comparing different configurations. Without data,
``comparison.candidate_minus_baseline`` is empty. Use
``comparison.total_parameter_change`` for the change in model size,
counting tied parameters once. Older reports can lack this field.
``comparison.parameter_change`` counts only trainable parameters.

.. _assessment-trace:

Trace a source check
--------------------

The default ``E(3)`` includes inversion. Use ``--symmetry 'SE(3)'`` when
the task allows a distinction between mirror images. In
``contracts.E.issues`` or ``contracts.Fa.issues``, follow the ``trace`` from
a failed ``operation`` to the affected head. Check ``actions`` and
``occurrences`` before editing a shared input. Unsupported code can
leave a check open without a trace.

For example, run this from a checkout and inspect the two local rules.

.. code-block:: bash

   enerzyme assess enerzyme/config/recipe_dpa4.yaml --symmetry 'E(3)' --output dpa4.json

The six ``focus_so2_linear`` occurrences share a reflection problem.
The summary points to ``blocks.first.ops[6]`` and lists it before the
unresolved rotation check for ``s2_project``. A local counterexample
invalidates that step of a symmetry argument. It need not give a
nonzero discrepancy in the final energy for a particular checkpoint.
Test the affected output on a reflected structure. For an unfamiliar
operation, supply or check its transformation law first. Switching to
``SE(3)`` removes the reflection requirement but leaves the rotation
question open.

The short report shows one site for the strongest finding per action.
For the full set, follow ``issues`` in the JSON. The static checks in
``certify`` use the same grouped paths as ``assess``.

For a compiled recipe, ``contracts.rewrites.layer_transfers`` identifies
the verified regions. For a native Core, ``native_layers`` covers only
the static layer plan and relies on the registered adapter. Reassess
after changing projections, the schedule or hooks. Real arithmetic,
ideal tables and static checks leave deployment precision and dynamic
dispatch to be tested. Check ``local_energy_tiles`` separately for
:ref:`receiver-based training <local-energy-tiles>`.

.. _assessment-failure:

Locate a failed measurement
---------------------------

For a failed label check, the terminal lists the largest signed residual,
its frame and the relevant atom and direction or stress component.
The limit still applies to the aggregate error. For a transformation,
look up the action and field in ``sample.control_maxima``. The worst
rotation can occur on a different frame from the worst inversion.

For an ensemble, ``sample.fp64_predictions.fp64_Fa`` identifies the
member with the largest force error norm and the signed difference at
its largest component. For example, nine errors of :math:`0.6` in one
member give :math:`\sqrt{9(0.6)^2}=1.8`. A second member with only one
error of :math:`1` has the larger individual component. A limit of
:math:`1.5` fails on the first member. The flattened index spans all
members in member, atom and Cartesian order.

If a target produces a NaN or infinity on a selected graph, inspect
``sample.prediction_failure``. It identifies the first failing frame,
graph digest, action, field, tensor shape, flat index, number of bad
components and the value as text. Force indices use member, atom and
Cartesian component order on the evaluated pose, before undoing a
rotation or permutation. A batch failure also records the partner and
slot. For a cross derivative the index belongs to the partner's
coordinates. Replay the same weights, settings and frame, including the
recorded seed for a randomized action.

A failure stops model evaluations. Remaining inputs and labels are still
validated and hashed. Earlier violations count, but a truncated run
supplies neither mean label errors nor timings and cannot be compared to
a baseline.

With ``--baseline``, the CLI saves the failing report even if the first
nonfinite value appears only during training. Look for
``sample.training_gradients.failure`` when the predictions are finite.
If incomplete gradient, batch or reference controls block a comparison
against a compatible baseline, the CLI also saves the candidate's
observations. In these cases look for ``comparison_skipped`` instead of
``comparison``. With ``--require-pass`` a review or failure exits with 1.
A malformed graph or an incompatible comparison request exits with 2.

.. _assessment-compatible:

Check that the runs are comparable
----------------------------------

The comparison rechecks the saved verdict against its limits, recorded
measurements and source checks. It cannot authenticate a file or recover
deleted measurements. Rerun the assessment after changing inputs or
limits.

An inconclusive training step cannot erase a verified gradient
violation on another step. Similarly, incompatible optional fields
on one batch pair leave later pairs eligible for testing. In both
cases, inspect the worst measured difference and the reason for
incomplete coverage. The report can contain both a failure and
missing evidence. A disconnected loss leaves training time
unavailable. For a paired comparison, use controls that both
models can evaluate fully.

If a reference drifts, ``sample.partial_references`` records the worst
comparison with a stable reference for each affected metric, or
``null`` if none qualified. The raw maxima remain in
``sample.fp64_predictions`` or ``sample.training_gradients``. A verified
violation on another frame or training batch still fails the limit.
Otherwise the direct metric is withheld for review. Paired comparisons
reject partial references because the two models may have different
sets of stable controls.

The helper rejects changes of limits, input radius, neighbor cap, graphs,
labels, control frames, weight freezing, timing mode, target, reference
target, precision or supervised objective and normalization. Compare
on one target at a time. Device and MD comparisons now check both
original-pose calls on the target. When comparing to older reports that
used just one call, any nonzero repeat difference in the older report
requires reassessment. Match training effort, units and data provenance
independently. A speedup on a V100 needs a fresh measurement on another
GPU. An out-of-memory result is a capacity limit.

Two designs can share an input graph and use different internal
cutoffs. A moving-cloud model can also lack the strict cutoff test
used by ``first_network.yaml``. In either case you can compare
force errors and timing on the same inputs.
``comparison.unpaired_cutoff_flips`` gives each measured radius and
count separately. A ``null`` entry means the monitor is unavailable.
The comparison omits the difference in counts. To compare an explicit
``--limit cutoff_flips=0`` budget, use a common measured cutoff.
If an older report lacks the monitor record on just one side,
reassess that design before comparing.

If two graph digests differ, compare ``sample.graph_multisets_sha256``.
A match there means the normalized graph tensors agree after sorting
the directed edges together with their periodic offsets. Parallel edges,
multiplicity and frame IDs still count. For example, ASE and matscipy
produced the same neighbors in different orders on all six frames of
an aspirin and HcgC control at 5 Å. The sum in FP32 can change when
those rows move. Reuse one saved list of ``idx_i``, ``idx_j`` and
``offsets`` in both runs. Keep ``sample.graphs_sha256`` as the pairing
criterion even if a reordering appears harmless on your example.

For contact measurements, both designs must isolate every crossing on
the same trajectory at the same cutoff and final probe width. A single
crossing can affect a pair in one model and several angular terms in
another. Their ``contacts.graph`` labels can therefore differ even when
the probes match.

For ``--repeats N``, ``sample.timing.graphs`` lists one row per control
frame or training batch, in dataset order. Each row stores ``samples_ms``
after three warmups. The reported ``median_ms`` is the median of the
per-row medians. The comparison rechecks the samples and rejects duplicate
batches, unmatched frames and stale medians. Earlier files without raw
timings can still be compared at the level of their saved medians.
In MD mode, ``disabled`` holds the second measurement on the same frame.
``median_speedup`` is the median of the paired disabled/enabled ratios.
Check the spread before interpreting a small difference. Repeated calls
on the same graph cannot establish performance on unseen inputs.

.. _assess-calibrated-recipe:

Check a calibrated plan on new frames
-------------------------------------

Start with ``basis.json`` from :ref:`basis-recipe-calibration`.
Use the same initialized weights as the calibration example and choose
eight other frames. For a fitted model, supply the same ``--checkpoint``
to calibration and both assessments. For a standalone network replace
``schnet --block-backend recipe`` with the path to the recipe.

.. code-block:: bash

   assess_sample() {
       enerzyme assess schnet --block-backend recipe \
           --dataset aspirin.npz --graph-radius 5 --init-seed 241 \
           --frames 12 14 16 17 18 19 20 21 \
           --mode train --loss E_per_atom=1 --loss Fa=1 \
           --device cpu --dtype float32 --compare-fp64 --repeats 7 "$@"
   }
   assess_sample --output base.json
   assess_sample --fusion-profile basis.json --baseline base.json \
       --output deployed.json

Read the source contracts in ``base.json`` first. A measured plan
can leave contracts under review in ``deployed.json``. Source checks
do not prove a different execution schedule. Inspect the repeat and
FP64 differences for energies, forces and training gradients on both
runs. Recheck any limits before using timing to choose a plan.

A profile can still select a compatible workload after loading new
weights or changing a scalar option. Check ``fusion_policy.same_tensors``
and ``fusion_policy.same_source``. Changing a cutoff can preserve
every parameter shape and value while changing the forces. A source
mismatch adds ``fusion_source_mismatch`` to review. Without both
identities, the report withholds the payback estimate for that profile.

When the timed model has a fusion policy, compare the selection on
each graph as well as the elapsed time. The summary counts the final
warmups on which the policy chose a measured alternative. An empty
selection on a new size can explain a missing speedup. The summary
counts each reason once per fallback warmup. Several candidates can
fail for different reasons on one frame, so the counts can overlap.
If none reached the policy, check the program and the eligibility of
the operations before collecting more timings. See :ref:`fusion-warmup`
for per-graph counts and the distinction between a choice and a launch.

For example, we replayed 16 SchNet and ET profiles on 12 later aspirin
frames per profile. On a new node of the same Xeon model with the same
software stack, all 40 exact selections and 24 interpolations matched.
The other 128 frames each had a candidate outside the fitted edge range
and another with an unmeasured workload. Changing the CPU model, the
software stack or both produced 576 fallbacks in 576 tests. This checks
which timing records the runtime accepts. Measure speed again on the
new target.

``comparison.timing`` gives each matched batch one vote, including
fallbacks. Let :math:`B` and :math:`A` be the arithmetic means of
the per-batch medians in milliseconds before and after installing the
profile. For calibration time :math:`C` in seconds and :math:`N`
expected calls, ``calibration_payback`` reports

.. math::

   S_N = \frac{B}{A+1000 C/N}, \qquad
   N_{\rm win} = \left\lfloor \frac{1000 C}{B-A} \right\rfloor + 1
   \quad (B>A).

This estimate assumes that the measured mix of shapes and fallbacks
recurs. It excludes model loading and graph construction. A value
:math:`S_N < 1` means setup still costs more than the savings.
Check ``faster_steps`` and ``selected_warmups`` separately. For
example, if six out of eight graphs fall outside the measured range,
a large speedup on two selected graphs can still take many calls to
repay. Repeat in reverse order to gauge timing noise.

If the first call changes the ranking, inspect ``startup_alternative``
on the selected graph in ``sample.timing.graphs[].fusion_warmup.selected``.
Both plans cleared the eligibility checks. The other graph would have
won on warm savings alone. To evaluate that choice, measure the plans
after warming both and repeat with their setup order reversed.
See :doc:`../operations/performance` for the calculation.

**How often must the policy select an alternative?** With complete
warmup records and both kinds of call, ``comparison.timing.selection_mix``
groups the paired differences :math:`B_i-A_i` by the final warmup
choice. Let :math:`h` and :math:`m` be the mean savings in milliseconds
on selected and fallback calls respectively. A fallback can still
execute installed blocks. Its cost need not match the baseline.

If only the fraction :math:`p` of selected calls changes, the profile
saves time when

.. math::

   p h + (1-p)m > 1000 C/N.

The report includes ``equal_cost_fraction`` when
:math:`p_*=(1000 C/N-m)/(h-m)` is unique and in :math:`[0,1]`.
For :math:`h>m`, selection must be more frequent than :math:`p_*`.
For :math:`h<m`, the inequality reverses. With no crossing, compare
both means to ``setup_ms_per_call``. Remeasure if the shapes or
relative frequencies **within** a group change.

In a one-thread SchNet training probe on MD17 aspirin (Xeon Platinum
8260, PyTorch 2.5.1, FP32, 3,000 calls), the policy selected on 3 of
12 fresh frames. The selected and fallback groups saved 32.66 and
0.70 ms per call, against 7.51 ms of setup. That gives a crossing
near 21.3%. Timing the same frames with the policy first moved the
crossing to 26.3%. The observed 25% lies between those estimates.
Count the result as unresolved. With a separately calibrated range
covering 5 of the 12 frames, the two estimates of :math:`S_N` were
1.102 and 1.107. Neither pair predicts the performance of a new device.

The report gives a reason when it cannot estimate payback, including
a changed model, missing setup time, no selection or no mean saving.
If the baseline already installs the same policy, the comparison still
shows measured times and selection counts. Use this pair to gauge noise.
It cannot tell you how long installation takes to pay for itself.
A profile can match the model and the ordered inputs but cover a
different backward pass. For instance, a loss on energy alone tests
:math:`\partial E/\partial\theta`. A force loss also needs
:math:`-\partial^2 E/(\partial\theta\,\partial R)`.
Check ``fusion_policy.request_changes`` for changes in mode, stress,
batch size and the effective training loss. A constant energy shift
drops out of a force-only target. A changed request puts the profile
under review. Fresh timings remain available, but payback requires
calibration for the new request.

Use a single-model profile with an independent test. Calibration records
graph fingerprints in ``frame_checks.frames`` for the inspected inputs,
including discarded endpoints, holdouts and test frames. Assessment
checks for repeated graphs, reordered edges and matches after input
rounding. Inspect the ``fusion_calibration``, ``fusion_holdout`` and
``fusion_test`` counts in ``sample.policy_graph_matches`` and its
reordered and rounded counterparts. A hit puts ``fusion_policy_overlap``
under review. Older profiles may have ``fusion_inputs_unverified``.
Neither case supports an independent timing claim. Disjoint fingerprints
cannot rule out temporal correlations, shared trajectories or training
set overlap. The paired example flags trajectory checks separately.

For a checkpoint trained on normalized energies
:math:`(E-\mu)/s`, use ``--energy-scale std --energy-shift mean``
when the stored statistics describe that transformation. With raw
predictions :math:`(\hat E,\hat F)`, the report compares
:math:`s\hat E+\mu` and :math:`s\hat F` to the labels. The text summary
shows the conversion and points out unused nontrivial statistics.
A model can also include the conversion in its readout. Check the fit
before applying a second conversion. Changing the scale of the same
predictor cannot count as an improvement in symmetry error.
