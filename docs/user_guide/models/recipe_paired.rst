Compare designs across training seeds
=====================================

Use one controlled change to find out which property improves and
what it costs. Begin with the attention example for a comparison that
you can run before training. If you have checkpoints for both designs,
go to :ref:`assessment-pairs`. To check whether a change to the
execution plan altered the fit, see :ref:`assessment-training-repeats`.

Compare paired changes in an attention denominator
---------------------------------------------------

The two designs below share the numerator. Let :math:`s_j` be an edge
logit in one head and :math:`w_j` the cutoff window. Both heads have a
null mass of one. Compare

.. math::

   a_j = \frac{w_j^2\exp(s_j)}{1+\sum_k\exp(s_k)}, \qquad
   b_j = \frac{w_j^2\exp(s_j)}{1+\sum_k w_k\exp(s_k)}.

As edge :math:`k` disappears, its own value contribution vanishes in
both designs. In :math:`a_j`, removing :math:`k` can still change a
surviving edge :math:`j`. Another window on the output cannot fix that
denominator. With two zero logits, :math:`w_j=1` and :math:`w_k\to0`,
:math:`a_j` jumps from :math:`1/3` to :math:`1/2`, while :math:`b_j`
approaches :math:`1/2`. The null mass also protects joint exits.

Start from the supplied sparse attention block. Keep its projections
and schedule. The following check needs no training data.

.. code-block:: python

   from copy import deepcopy
   from importlib.resources import files
   import yaml
   from enerzyme import assess

   source = files("enerzyme").joinpath("config/recipes/sparse_attention.yaml")
   template = yaml.safe_load(source.read_text())

   def attention_case(taper):
       spec = deepcopy(template)
       ops = spec["blocks"]["attention"]["ops"]
       assert [line[0] for line in ops[8:10]] == ["normalized", "weights"]
       ops[8:10] = [
           ["unit", "ones_like", "window"],
           ["normalized", "attention", "logits", "window" if taper else "unit",
            {"normalization": "softmax", "null_mass": 1., "eps": 0.}],
           ["mask", "mul", "window", "unit" if taper else "window"],
           ["weights", "mul", "mask", "normalized"],
       ]
       return spec

   a = assess(attention_case(False), init_seed=2026)
   b = assess(attention_case(True), init_seed=2026)
   assert a["model"]["tensors_sha256"] == b["model"]["tensors_sha256"]
   issue, = a["continuity"]["issues"]
   print(issue["witness"]["role"], issue["action"])  # denominator protect_normalization
   print(b["continuity"]["status"])                  # guarded

We used the :ref:`exchange experiment <assessment-exchange>` protocol
on MD17 aspirin. Each 29,189-parameter model received 3,000 AdamW updates
on 950 training structures. We used 50 for validation and reserved the
first 256 frames for evaluation. The paired seeds were 2026, 2027 and
2028. All 80 isolated crossings at
5 Å were measured for each checkpoint. Each row below is the change
:math:`b-a` **within one training seed** for the errors. The last two
columns are absolute maxima of the work residual in kcal/mol.

.. list-table::
   :header-rows: 1

   * - Seed
     - Energy MAE per atom (kcal/mol)
     - Force MAE (kcal/mol/Å)
     - Work for :math:`a`
     - Work for :math:`b`
   * - 2026
     - +0.1541
     - −0.1723
     - 1.530
     - 2.49e−13
   * - 2027
     - +0.0215
     - +0.1320
     - 2.702
     - 2.67e−13
   * - 2028
     - −0.0665
     - −0.1349
     - 3.567
     - 2.49e−13

The work budget resolves the continuity question in all three pairs.
The accuracy result is mixed. Subtracting the two separate median
energy errors would suggest an improvement of 0.0377 kcal/mol per
atom. The median of the paired changes is **+0.0215**. Keep the run
identifiers and report individual differences before summarizing them.

.. _assessment-pairs:

Compare several training seeds
------------------------------

Use the full JSON reports written by ``enerzyme assess --output``.
Run the command below from the repository root. With an installed
copy of Enerzyme you can also download
:download:`paired.py <../../../example/compiler/paired.py>` and replace
``python -m example.compiler.paired`` with ``python paired.py``.
Here ``A`` is the directory containing the attention reports, one per
design and seed.

.. code-block:: bash

   python -m example.compiler.paired force_mae energy_mae_per_atom contact_work \
       --pair 2026 "$A/all-2026.json" "$A/tapered-2026.json" \
       --pair 2027 "$A/all-2027.json" "$A/tapered-2027.json" \
       --pair 2028 "$A/all-2028.json" "$A/tapered-2028.json"

Pairing rechecks each saved verdict against the observations before
subtracting metrics. A stale summary can turn a bookkeeping error into
a spurious improvement. Regenerate a mismatched report with the same
inputs and limits. Use reports from a trusted run. The comparison
cannot tell whether the underlying observations are genuine.

``pairs`` keeps both verdicts, tensor digests and candidate minus
baseline changes. ``summary`` counts lower, tied and higher values
for **each** quantity. A measured limit violation stays in the
comparison. Incompatible targets, missing evidence, invalid training
checks, repeated weights or a design change on either side withhold
the summary and produce exit code 1. The check includes module layout,
schedule and non-tensor options such as cutoffs and operator choices.
Regenerate older reports that identify neither the configuration nor
the in-memory program and its options. These fingerprints catch common
mix-ups and do not compare arbitrary Python source or closures.
For a Modelhub file the comparison checks the selected force field's
architecture, layers and build parameters, including nested settings
after expanding YAML aliases. Thus a path and the training loader's
copy of the same anchored PaiNN definition agree. Regenerate reports
created before alias expansion if these differ. Changing only the trainer
seed leaves this definition unchanged. ``model.config_sha256`` still
identifies the full document. As in training, ``external_FFs`` takes
precedence over ``internal_FFs`` for the same ID. Check the selected
schedule before interpreting a symmetry verdict.

For ``architecture: recipe``, put the program inside
``build_params.recipe`` or the Core layer's ``params.recipe``.
For example, the ``schedule`` key belongs alongside ``blocks`` inside
that program. A misplaced schedule used to change the configuration
fingerprint while leaving the active layers unchanged. Omitting the
whole program intentionally selects the built-in hybrid. Use the
same nesting for the ``recipe_v1`` and ``recipe_v2`` aliases.

For a named architecture, ``block_backend: recipe`` chooses the
registered implementation of its own Core. To test an edited program,
also change ``architecture`` to ``recipe`` and supply the program as
above. Passing an inline program to a named Core now stops training and
assessment with a configuration error. This prevents an unchanged model
from receiving credit for an edit it never loaded.

Comparisons with an older report lacking ``model.definition_sha256``
still require the same document within a design.

For automated comparisons, add ``--require-provenance``. By default the
script can summarize matching measurements while listing unknowns in
``pairs[ID].unverified``. With this option any such entry withholds
the aggregate and returns code 1. Inspect ``incomplete`` and the pair
deltas to locate the missing evidence. Code 0 still allows a measured
budget failure. Check both verdicts before choosing a design.

For example, two earlier MD17 exports had coordinates and labels but
no source frame IDs. Rebuilding the exports with the original IDs
left the inputs and labels identical and let the script check for
training and validation overlap. Never invent IDs from local row
numbers. Request only the metrics whose evidence you want to check.

.. code-block:: bash

   python -m example.compiler.paired force_mae --require-provenance \
       --pair 2026 "$A/all-2026.json" "$A/tapered-2026.json" \
       --pair 2027 "$A/all-2027.json" "$A/tapered-2027.json" \
       --pair 2028 "$A/all-2028.json" "$A/tapered-2028.json"

If the labels have source IDs but a separate trajectory lacks them,
this command can succeed while adding ``contact_work`` to the metric
list reports ``trajectory_ids``.

* The pair label is yours. Matching uses the recorded checkpoint
  ``seed`` when present. The script rejects a different seed within a
  pair or a repeated seed within a design. It compares the training and
  validation ID sets recorded in ``train`` and ``valid``, allowing the
  order to differ. Two fits can select different best steps.
  Integer tensors and lists of integer IDs are accepted. Repeated
  training IDs can arise from resampling. When an ID appears in
  **both** splits, ``model.fit.train_valid_overlap`` counts it once.
  The assessment requests review and the script withholds the summary.
* ``tensors_within_pairs`` reports whether all evaluation tensors
  match. Check ``pairs[ID].same_parameters`` and ``same_buffers``
  separately. For example, changing only a running variance is a valid
  intervention. Giving it a new seed label does not create another fit.
  The script withholds the summary if a nonempty parameter set is
  reused across IDs, or if pairs mix shared tensors, buffer changes
  and refits. Older reports can lack separate digests. Check for
  ``parameter_identity`` in ``unverified``. Even distinct parameter
  values do not establish independent fitting.
  Use ``median_ms`` on unlabeled inputs for timing. Label-error
  measurements require the corresponding targets.
* Preserve the source ``index`` array when exporting an NPZ subset.
  Its integer IDs must refer to the same corpus as the checkpoint.
  ``sample.fit_id_matches`` counts selected frames sharing training or
  validation IDs. ``contacts.fit_id_matches`` and ``swaps.fit_id_matches``
  count matches across the entire trajectory, even when the dataset
  and trajectory use the same file. A match on labeled data or on the
  trajectory triggers review. The measurements remain available.
* The paired summary checks overlap for the sources of the requested
  metrics. For example, training frames in the trajectory block a
  ``contact_work`` summary even if the force labels are held out.
  A ``force_mae`` summary alone uses the label selection. To compare
  only ``contact_*`` or ``swap_*`` metrics, supply fitted checkpoints
  and the same trajectory file. No label dataset is needed.
  Missing ID evidence appears in ``unverified`` as ``held_out_ids``
  for dataset metrics or ``trajectory_ids`` for trajectory metrics.
* For a :doc:`precision policy <recipe_devices>`, the validation inputs
  helped select the policy. They are no longer an independent test.
  The script withholds a summary for a matching graph in either
  policy split, including additional matches after edge reordering
  or rounding to the policy input precision when available. Missing
  graph digests are marked unverified.
* Keep the same set of trainable parameters when evaluating the same
  program. Two partial freezes can leave the same number of parameters
  but test different gradients. ``eval`` and ``train`` also compare a digest of
  the parameter names. Use the same unit conversions for a fixed
  predictor, including when loading a different checkpoint wrapper,
  switching a preset between ``native`` and ``recipe`` or enabling
  ``--test-mode``. For example, if both sides load the same normalized
  weights, pass ``--energy-scale std`` on both commands. A change of
  scale alone can make the force error appear smaller.
* Check ``unused_normalization`` on a checkpoint with stored statistics.
  A direct ``--baseline`` comparison carries these warnings for both
  sides. Its deltas are arithmetic differences in the requested units.
  If only one side converts predictions and both checkpoints carry
  the relevant statistic, an unconfirmed default blocks aggregation
  for affected metrics. For example, a missing total-energy offset
  affects ``energy_mae_per_atom`` but leaves ``force_mae`` unchanged.
  Across independent fits, the paired summary checks conversions
  for the requested metrics. A timing-only comparison can use different
  scales. A force comparison needs the scale, and an energy comparison
  also needs the offset. The training objective must still match.
  Use each fit's own conversion. If the readout already returns physical
  units, confirm this explicitly with ``--energy-scale 1 --energy-shift 0``.
  Older reports cannot distinguish these arguments from omitted ones.
  For each design, every relevant scale or offset must be constant
  across seeds or match the corresponding statistic in every fit.
  The reports store resolved values. For example, when a fit has
  ``std=1``, its ``units`` entry can show ``std`` even if you supplied
  ``--energy-scale 1``. That fit is compatible with either rule.
* Check the input files, initialization protocol, training effort and
  units independently. The report does not establish that an ID
  denotes the same geometry in two different corpora.

For example, swapping the 2026 and 2027 candidate files in the command
above changes the apparent median energy difference from +0.0215 to
−0.0377. With the recorded seeds this command now exits with code 1
and withholds the summary. In a separate test of the windowed exchange
fit, the force MAE on 256 withheld frames was 4.872 kcal/mol/Å.
Including 950 training and 50 validation frames brought the reported
value below an illustrative limit of 4.84, to 4.814. The report keeps
the measurement and flags ``checkpoint_frame_overlap``.

Three seeds show the observed spread and cannot establish a population
effect.

Swapping :math:`a` for :math:`b` with the three :math:`a` checkpoints
held fixed also reduced the maximum work residual below
:math:`4.5\times10^{-13}`. It raised the force MAE from 5.51–6.47 to
19.35–38.98 kcal/mol/Å. This FP64 intervention isolates the boundary
mechanism. An architecture edit warrants retraining and fresh label
checks before deployment.

.. _assessment-training-repeats:

Can a faster training run change the comparison?
-------------------------------------------------

A compounding effect along an optimizer trajectory can outgrow the error
of any one force evaluation. Before attributing a difference to a new
architecture, keep the program fixed and change just its execution.
First repeat an ordinary fit. Then verify each schedule on the **same
weights**, including after training.

We did this for the :ref:`two-hop example <short-channel-products>` on
MD17 aspirin using the split above, three seeds and 3,000 AdamW updates
of eight molecules. Each seed gave identical initial parameter and
minibatch digests across the five runs. We selected checkpoints by
validation force error every 200 steps and evaluated all 256 test frames
with ordinary FP32. The V100 wall times below include model setup, any
recording, validation and saving improved checkpoints. The speedup is
the median of the three paired ratios. Errors and allocation are also
medians. Energy error is per atom in kcal/mol, force error in kcal/mol/Å.

.. list-table::
   :header-rows: 1

   * - Training path
     - Seconds
     - Speedup
     - Peak MiB
     - Energy MAE
     - Force MAE
   * - Ordinary
     - 46.56
     - 1.00×
     - 88.0
     - 0.129
     - 6.628
   * - Ordinary repeat
     - 46.86
     - 1.03×
     - 88.0
     - 0.144
     - 6.700
   * - Direct products
     - 36.66
     - 1.28×
     - 88.0
     - 0.147
     - 6.688
   * - Graph replay
     - 16.17
     - 2.89×
     - 104.5
     - 0.136
     - 6.663
   * - Both
     - 11.96
     - 3.91×
     - 104.5
     - 0.118
     - 6.727

Relative to ordinary training, the changes in force MAE were
:math:`(+0.164,+0.099,-0.041)` with both optimizations and
:math:`(-0.065,+0.072,-0.014)` for the ordinary repeat. Three seeds
leave uncertainty about convergence. Keep the same execution policy
across designs or repeat the comparison with both policies.

To isolate arithmetic, we took all 15 selected checkpoints, each on the
first eight batches of eight test frames, with the normalized FP32 labels
used by the training loop. We checked loss, energy, forces and every
active parameter gradient. Each accelerated path passed 120/120
comparisons with ordinary FP32 at the scaled :math:`10^{-4}` limit.
Widening the same rounded inputs, labels and stored coefficients gave
a stricter control. Against this FP64 calculation, ordinary FP32 passed
116/120, direct products 116/120, replay 115/120 and both 116/120.
Some failures occurred on different batches. Agreement with an
implementation alone gives insufficient evidence of gradient accuracy.

Reproduce a paired fit from the repository root. Supply the
``aspirin.npz`` split above. For a fresh download use
``python -m scripts.audits.contacts.contact_md work``, then set
``data=work/aspirin.npz``. Use separate output paths per seed.

.. code-block:: bash

   data=work/aspirin.npz
   model=example/compiler/two_hop_channels.yaml
   python -m scripts.audits.contacts.train_aspirin_contacts "$data" work/plain.pt \
       --recipe "$model" --seed 2026
   python -m scripts.audits.contacts.train_aspirin_contacts "$data" work/fast.pt \
       --recipe "$model" --seed 2026 --channel-schedule direct --replay
   for run in plain fast; do
       enerzyme assess "$model" --checkpoint "work/$run.pt" --device cuda --dtype float32 \
           --dataset "$data" --frames $(seq 0 255) --control-frames $(seq 0 63) \
           --energy-scale std --energy-shift mean --loss E=0.2 --loss Fa=1 \
           --mode train --train-batch-size 8 --limit fp64_dL=1e-4 --output "work/$run.json"
   done

Here ``assess`` evaluates the selected weights on an ordinary step.
It normalizes the original labels independently in each precision.
The two training flags affect fitting only. See
:doc:`../operations/receiver_execution` for the replay contract and
:doc:`../operations/performance` for testing a precision interval.

Check that the fitted weights still match the training record
-------------------------------------------------------------

A model returned by ``enerzyme.certification.load_model`` carries a
digest of the parameter and buffer values. Replacing its state dict,
fine-tuning in place or casting it to a different dtype can invalidate
that record. In that case ``model.weights_changed`` is true. You can
still inspect measured errors in explicit units. The previous fit,
training split and normalization no longer support a held-out claim,
and ``paired.py`` withholds that comparison. Load the intended checkpoint
with its dtype and device at the start to bind the right metadata.
A matching digest alone cannot establish which frames a third party
used for training.

Separate model drift from arithmetic drift
--------------------------------------------

A fixed seed can still yield different tensors. Compare reports before
attributing a difference to the GPU or compiler.

.. code-block:: python

   for field in ("program_sha256", "parameters_sha256", "buffers_sha256"):
       print(field, a["model"][field] == b["model"][field])

On compatible runs, ``comparison.same_tensors`` reports the last two
matches. Older reports may only have ``model.tensors_sha256``, which
combines the parameters and effective evaluation buffers. Each digest
includes names, shapes, dtypes and values. It does not identify the
order of arithmetic or establish that two programs use the same equations.
Keep training masks, graphs, targets and units fixed too.

In a CPU rerun of 111 definitions with seed 105, 110 FP32 and 108 FP64
models had matching evaluation tensors on both software stacks. In all
four mismatches the trainable values matched. Two FP64 GRACE variants
differed in coupling coefficients near machine precision. Both Geodite
runs differed in an ASE table. At indices 97 through 100 the entries
were 0.2 Å with ASE 3.24.0 and 2.0 Å with ASE 3.27.0. Treat these as
placeholders for missing radii. The two ordinary test structures did
not use these indices. Replacing one index by 97 in a synthetic input
exposed an order-one scaled discrepancy. Loading the same full state
restored matching digests and reduced that discrepancy below
:math:`6\times10^{-13}` across the measured outputs and loss gradients.
The chemical validity of the table requires independent evidence.

When testing a buffer change, keep the units fixed. A different
normalization alone can appear to improve the fit. The comparison
requires identical conversions for the same program, options and
nonempty set of parameter values, even when a buffer changed.
This rule also covers switching between a named preset and its
expanded Modelhub entry, such as ``painn`` and ``FF15`` in
``enerzyme/config/train.yaml``, even across block backends. If an older
report lacks evidence that distinguishes a preset from a custom
definition, repeat the document assessment before changing the units.
A fixed scale and shift inside ``EnergyReduce`` change the program.
When checking that conversion, supply physical labels and apply the
scale and shift externally only on the original side.
Compare different fits using the conversions from their own training.
