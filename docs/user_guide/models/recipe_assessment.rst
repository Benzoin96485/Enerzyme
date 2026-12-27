Evaluate a new potential
========================

Use ``enerzyme assess`` to decide which questions a **fixed design** has
answered. It accepts a named model, a Modelhub file or a standalone recipe.
Python also accepts the definition as a dictionary or a built model. The
command runs the model you supply. It never fits weights, edits your model
or chooses an architecture.

Pass a training configuration directly, for example
``enerzyme assess train.yaml --ff FF02 --output source.json``.
The Python entry point also accepts the object returned by
``YamlHandler.read_yaml()``. A Modelhub file with an inline recipe
may use YAML merge defaults and numeric keys in data settings.
The file reader rejects explicit duplicate keys before selecting any
model. Pass the file itself for this check. A dictionary may already
have lost a repeated key. A nondefault ``--ff`` requires a Modelhub
document. Standalone recipes use string keys.

To check that two runs selected the same network, compare
``model.definition_sha256`` and ``model.tensors_sha256``. The full file
fingerprint can differ when unrelated training settings change.

To compare two designs, keep their training and evaluation protocols
fixed. Give a research program the JSON from ``assess``, including
unresolved checks and costs. Keep labels and speed as separate
outcomes. The example below shows why both matter.

Start with the definition
-------------------------

Start in an empty directory with an installed copy of Enerzyme.
Copy a small vector network you can edit and compare it with SchNet.

.. code-block:: bash

   enerzyme examples recipes/vector.yaml --output my_model.yaml
   enerzyme assess schnet --block-backend recipe --output baseline.json
   enerzyme assess my_model.yaml --baseline baseline.json --output design.json

The first two reports cover source checks only. Without data,
``comparison.candidate_minus_baseline`` is empty. Read
``comparison.total_parameter_change`` for the difference in model size
in parameters. The older ``comparison.parameter_change`` field counts
only parameters marked trainable on input. Freezing part of a model
can change that count while keeping every weight. Each tied parameter
is counted once. Reports saved before the total was recorded omit
the size comparison.

Both models use seed 105 and have different untrained weights. For a
first test of the candidate on three water geometries, run

.. code-block:: bash

   enerzyme examples water.extxyz --output poses.extxyz
   enerzyme assess my_model.yaml --dataset poses.extxyz --all-frames --output observed.json

Inspect ``symmetry_Fa`` for the largest change in forces under the
tested transformations. A pass here says nothing about accuracy, speed
or MD stability. See `Use the result in a workflow`_ for the verdicts.
Run ``enerzyme assess --help`` for the budget names. A requested
measurement that is missing prevents a pass.

Read the ``Exceeded`` lines first. A limit on the discrepancy from
FP64 energy can point to a different frame than the worst force
residual. The report keeps both. For an ensemble, replay the member
selected by the failed check. Two norms that print identically can
lie on opposite sides of a strict bound. See
:doc:`recipe_devices` for comparisons with a drifting reference.

The report checks the output symmetry, permutation behavior, the force
path through the energy, static recipe rewrites where applicable and
local continuity at graph changes. An individual proof has a scope and
assumptions. For example, real arithmetic, ideal coefficients and a graph
that transforms with the input are stronger conditions than an actual
FP32 deployment provides. Use ``--symmetry 'SE(3)'`` when the task allows
a distinction between mirror images. The default ``E(3)`` includes inversion.

When an output needs review, read ``contracts.E.issues`` or
``contracts.Fa.issues`` when present. Each distinct failed premise gives
an ``operation``, affected ``actions``, a representative ``trace`` and
the number of live ``occurrences``. A componentwise L1 norm of a
Cartesian vector, for example, can preserve inversion while breaking
rotation. Follow the path to the head before modifying any input shared
with other operations. Force and compiler checks expose their own
``issues`` when a local cause is known. Unsupported code can leave a
check open without supplying a path.

For a recipe with a compiled layer plan, a transfer of these contracts
requires checking the actual lowered operations, layer descriptors and
runtime guards. See ``contracts.rewrites.layer_transfers`` for the
verified regions. A change to a descriptor invalidates the transfer.
Dynamic dispatch and mixed precision need separate evidence. See
:doc:`../operations/receiver_execution` for the memory schedules.

For a named Core that still runs its native implementation,
``native_layers`` checks just the static layer plan. It uses the
registered adapter as a trusted description of which fields each
projection consumes, checks the paths and shared weights on the live
model, and installs no new blocks on that model. It provides no proof
of an arbitrary native Python implementation. Changing a projection,
its activation, the schedule or a hook can invalidate the evidence.
Reassess the deployed model after an edit.

How much checking is enough?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Spend the next measurement on a decision the current evidence cannot
settle. A smaller certified upper bound can leave both predicted forces
and a model selection decision unchanged.

.. list-table::
   :header-rows: 1
   :widths: 30 42 28

   * - Observation
     - Next measurement
     - What would change the decision?
   * - A bias, count or normalizer survives deletion of an edge.
     - Inspect its path and probe the actual cutoff on a held-out trajectory.
     - A persistent work residual above the application limit.
   * - A force path is conditional.
     - Inspect ``sample.gradient_probe``. Check a second geometry near
       the reported operation before changing a derivative.
     - A missing contribution of relevant size.
   * - Forces repeat precisely but are sensitive to precision.
     - Compare the original predictions with :ref:`a repeated FP64 control <original-pose-budget>`.
     - A prediction gap above the intended limit with a stable control.
   * - The same pose changes on another device.
     - Compare the repeat, edge reversal and cutoff diagnostics.
       Check identical stored weights and coefficients first.
     - A device gap larger than repeat noise and the chosen limit.
   * - A transformation error persists on both devices.
     - Try FP64 with the same coefficients, then rebuild only recognized tables.
       Recheck label errors after each change.
     - A useful reduction in error at an acceptable cost.
   * - The same design wins on one graph.
     - Measure training, frozen inference and memory over representative
       graph sizes, with identical controls for the baseline.
     - A gain that survives setup costs and the target workload mix.

Use :doc:`recipe_certification` for a specific remaining question. For
example, a measured violation already disproves a proposed limit on
that input. A slow all-orientation enclosure may be useful if the
samples meet the limit and a guarantee is required for a supported
fixed graph. Its cost and assumptions make it a poor first test of
a new architecture.

For a memory-limited training run, check ``local_energy_tiles`` in
the JSON report. It answers a separate question about execution.
If the typed dependencies and live pipeline permit it,
:ref:`recompute atomic energies by receiver <local-energy-tiles>`.
A second gather of a neighbor's pooled state can prevent that plan
even when every symmetry and accuracy check passes.

A specific design decision
--------------------------

Consider two scalar messages with the same parameters. Let :math:`b(r)` be a
radial basis, :math:`W` a learned matrix, :math:`c` a bias, and :math:`x_j`
the sender's features. A window :math:`w` at the graph radius :math:`r_c`
satisfies :math:`w(r_c)=w'(r_c)=0`.

.. math::

   m_{ij}^{(1)} = (W b(r_{ij})+c)\odot x_j,\qquad
   m_{ij}^{(2)} = w(r_{ij})\,m_{ij}^{(1)}.

Both respect rotations and permutations. With the first message a nonzero
bias can survive when the edge disappears, even if :math:`b(r_c)=0`.
With the second message both its value and first derivative go to zero
for bounded smooth inputs. The following example constructs one block
and changes only that choice. It runs in an installed copy of Enerzyme.

.. code-block:: python

   from enerzyme import assess
   from enerzyme.diagnostics import compare_assessments

   design = {
       "schema": 1, "channels": 8, "num_rbf": 4, "cutoff": 5.0,
       "edge_convention": "receiver_i", "vectors": False,
       "blocks": {"exchange": {"ops": [
           ["filter", "linear", "rbf", "C"],
           ["neighbor", "sender", "x"],
           ["message", "mul", "filter", "neighbor"],
           ["total", "sum_receiver", "message"],
           ["next_x", "add", "x", "total"],
       ], "returns": ["next_x"]}},
       "schedule": ["exchange", "exchange"],
   }
   first = assess(design)
   print(first["contracts"]["E"]["status"])        # certified
   print(first["continuity"]["issues"][0]["witness"]["reason"])  # affine_bias

   ops = design["blocks"]["exchange"]["ops"]
   ops[2][2] = "weight"
   ops.insert(1, ["weight", "mul", "filter", "window"])
   second = assess(design)
   print(second["continuity"]["status"])           # guarded

   changes = compare_assessments(first, second)
   print(changes["baseline"], changes["candidate"])     # review pass
   print(changes["changed_checks"]["continuity"])       # ['risk', 'guarded']
   print(changes["parameter_change"])                   # 0

Each issue gives the first operator path and a count. A proposed edit
needs a new accuracy check. For attention, follow the normalization
denominator too. Tapering the values alone can leave a changing set of
keys in the denominator. With an external neighbor cap, add
``--max-neighbors K`` to the static check to flag possible replacements
inside the cutoff. With a trajectory, :ref:`measure the effect of
swapping one neighbor <neighbor-swap-probes>`. If ``--max-probes`` leaves
replacements unexamined, the measured jumps remain useful counterexamples.
Run without the cap on probes before comparing reports. For architecture-specific
assumptions see :doc:`recipe_continuity_sources`.

What happened after training
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The source checkout includes two fixed versions of that block in
:file:`example/compiler/exchange_unwindowed.yaml` and
:file:`example/compiler/exchange_windowed.yaml`. Both use 32 channels,
24 radial features, the same block twice and 4,929 trainable parameters.
With separate initializations the window and the weights could both
change. For this comparison each pair started with identical parameter
tensors and used the same minibatches.

Both designs passed the E(3), permutation and force wiring checks. On
MD17 aspirin the unwindowed model exceeded a preselected
:math:`10^{-5}` kcal/mol contact work limit in all three training runs.
The windowed model passed that limit in all three. Both had 80 isolated
crossings out of 80 at 5 Å on the same consecutive held-out frames.

.. list-table:: Medians across seeds 2026, 2027 and 2028
   :header-rows: 1

   * - Measurement
     - Without window
     - With window
   * - Held-out energy MAE (kcal/mol per atom)
     - 0.155
     - 0.0845
   * - Held-out force MAE (kcal/mol/Å)
     - 6.32
     - 5.13
   * - Largest contact work residual (kcal/mol)
     - 2.50
     - 2.41e-13
   * - Largest force change at the finer probe (kcal/mol/Å)
     - 8.82
     - 5.19e-5
   * - Frozen energy and force step (ms)
     - 2.03
     - 2.49
   * - Force loss and backward pass (ms)
     - 4.19
     - 5.18

Here the window improved both errors at a cost of about 23% per frozen
step. It did not reduce every numerical residual. For example, the
median maximum force difference under symmetry controls went from
9.33e-4 to 9.56e-4 kcal/mol/Å. These are results on one molecule.
A tighter application budget for force error would change the verdict.

Each model trained for 3,000 AdamW updates on 950 structures. Validation
used 50 others and selected checkpoints by force MAE. The first 256
frames were reserved for label errors and contacts. The timing used
20 repetitions on each of frames 0, 64, 128 and 192 on a V100 in FP32,
before the cutoff kernel changes, with no CUDA Graph replay. See the
`experiment and commands <https://github.com/Benzoin96485/Enerzyme/blob/devel/scripts/uno_real_contacts.md>`_
for the exact split, units and reproduction steps.

Can the fitted model see the same two sides in FP32?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On the same 256 frames, all 80 isolated crossings at 5 Å were resolved
in FP64. With FP32 inputs on CPU the wider brackets still resolved
80/80. At :math:`\epsilon=10^{-6}` the rounded inputs resolved 13/80
when measured in FP64. The model's FP32 distance comparison resolved
only 4/80. This was identical for the three windowed checkpoints.
See :ref:`contact-input-resolution` before using these probes in a
deployment test.

To distinguish a lost edge from coordinate noise, we also kept the
inside geometry fixed and removed both directed copies of that edge.
For each event we used the narrowest isolated bracket from
:math:`10^{-6},10^{-5},10^{-4},10^{-3}` for which the two masks agreed
with the FP64 reference on both sides. On CPU the median over seeds of
the largest FP32 force component change was 8.82 kcal/mol/Å without
the window and :math:`2.28\times10^{-5}` kcal/mol/Å with it. This
intervention measures sensitivity to omitting a pair at a finite
distance. It cannot establish the limiting jump.

Compare paired changes in an attention denominator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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

We fitted both 29,189-parameter designs with the same split, optimizer,
update count and seed pairing as above. All 80 isolated crossings at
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

From the repository root, use the full JSON reports written by
``enerzyme assess --output``. For example, if ``A`` contains one
report per design and seed, compare the attention runs with

.. code-block:: bash

   python -m example.compiler.paired force_mae energy_mae_per_atom contact_work \
       --pair 2026 "$A/all-2026.json" "$A/tapered-2026.json" \
       --pair 2027 "$A/all-2027.json" "$A/tapered-2027.json" \
       --pair 2028 "$A/all-2028.json" "$A/tapered-2028.json"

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
and YAML aliases. Changing only the trainer seed leaves this definition
unchanged. ``model.config_sha256`` still identifies the full document.
Comparisons with an older report lacking ``model.definition_sha256``
still require the same document within a design.

Code 0 means the available records agree. Inspect the verdicts and
``pairs[ID].unverified`` separately.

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
  predictor, including when loading a different checkpoint wrapper.
* Check ``unused_normalization`` on a checkpoint with stored statistics.
  A direct ``--baseline`` comparison carries these warnings for both
  sides. Its deltas are arithmetic differences in the requested units.
  If only one side converts predictions and both checkpoints carry
  the relevant statistic, an unconfirmed default blocks aggregation
  for affected metrics. For example, a missing total-energy offset
  affects ``energy_mae_per_atom`` but leaves ``force_mae`` unchanged.
  Use each fit's own conversion. If the readout already returns physical
  units, confirm this explicitly with ``--energy-scale 1 --energy-shift 0``.
  Older reports cannot distinguish these arguments from omitted ones.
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
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
Compare different fits using the conversions from their own training.

.. _recipe-energy-objective:

Test a force loss before a training run
-----------------------------------------

Choose the loss explicitly when testing gradients against labels. With
``--mode train``, the default probe uses **zero targets even on labeled
data**. A fitted model can show zero label error and still have large
gradients in that probe. Use ``--loss E=0.2 --loss Fa=1`` for a weighted
energy and force loss, or ``--loss Fa=1`` for forces alone. The same
objective applies to the gradient checks and timing.

If training uses energy per atom, supply the **same total energies** as
labels and use ``--loss E_per_atom=0.2 --loss Fa=1``. For a batch of
:math:`B` structures with atom counts :math:`N_b`, energy shift
:math:`\mu` and scale :math:`s`, the energy contribution is

.. math::

    r_b = \hat E_b - (E_b^{\rm label}-\mu)/s,
    \qquad L_{E/N} = \frac{w}{B}\sum_{b=1}^{B}
                     \left(\frac{r_b}{N_b}\right)^2 .

Here :math:`\hat E_b` is the predicted total in model units. With
``--loss E=0.2`` the term is :math:`w \sum_b r_b^2/B`. For equal
total residuals in a two-atom and a five-atom structure, the first
structure contributes :math:`25/4` times as much as the second with
``E_per_atom``. A single constant weight on ``E`` cannot reproduce
that ratio. Supplying both terms adds them. The force mean still uses
every Cartesian component in the batch. The label error is reported
in physical units. It sums :math:`s\hat E_b + \mu - E_b^{\rm label}`
with compensated summation before dividing by :math:`N_b`. Gradient
checks reject a positive weight if the mean backward would round
its per-entry factor to zero at the requested precision.

Keep the same loss when comparing candidates. A switch to
``E_per_atom`` changes the training objective even if a failing gradient
check now passes.

Read ``sample.training_objective`` in the JSON. It is ``zero_target``
by default or ``supervised`` with ``--loss``. In older training reports,
the presence of ``sample.training_loss`` identifies a supervised objective.

With a weighted sum of squared errors, a nonzero total gradient can
come entirely from the energy bias. For each term :math:`k` in a
mixed objective, ``sample.loss_signals`` looks for a checked training
batch and a trainable parameter :math:`\theta_j` with

.. math::

   0 < \left| \frac{\partial L_k}{\partial\theta_j} \right| < \infty,
   \qquad
   L_k = \frac{w_k}{n_k}\sum_{a=1}^{n_k}
             (\hat y_{ka}-y_{ka})^2 .

Here :math:`n_k` counts scalar entries after converting the labels to
model units. Without ``--loss`` the probe uses the benchmark objective
:math:`\operatorname{mean} E^2 + \operatorname{mean} F^2` and adds
:math:`\sum_{ij}\sigma_{ij}^2` when checking stress. This extra check
runs outside the timer and stops for each term at the first finite,
nonzero gradient. For example, freezing all but the energy bias in
:ref:`the angular network <recipe-angle-example>` leaves nonzero forces
but produces ``Fa_loss_signal`` in ``missing``. A perfect fit on the
checked inputs can also give zeros. Training comparisons with
``--baseline`` require an active signal for each probed term before
reporting timing or gradient differences. Try other inputs before
ruling out the design.

The repeated and cross-device ``dL`` comparisons refer to the **combined**
loss. To compare the full force-loss derivative separately, run again
with just ``--loss Fa=1`` on labeled data. An unavailable FP64 or
device reference leaves its comparison open. The target repeat and
the reversed-edge check still run. A measured violation keeps the
verdict at ``fail`` even if a reference gradient was zero. A single-term comparison
requires its own nonzero gradient.

Even an untrained model can answer a concrete question. Does
differentiating a force loss produce finite parameter gradients when
a neighborhood empties? Try the following check on your own recipe.
It uses one water molecule and a distant carbon atom. All four atoms
keep their original positions in both runs.

.. code-block:: python

   from importlib.resources import files
   import yaml
   from enerzyme import assess

   path = files("enerzyme").joinpath("config/recipes/moment_normalization.yaml")
   recipe = yaml.safe_load(path.read_text())
   probe = dict(Za=[8, 1, 1, 6], Ra=[
       [0., 0., 0.], [.7, .6, 0.], [-.8, .3, .1], [9., 1., 2.]])
   options = dict(dataset=probe, mode="train", init_seed=43)
   smooth = assess(recipe, **options)
   print(smooth["invalid"])  # []
   for op in recipe["blocks"]["moments"]["ops"]:
       if op[1] in ("irreps_norm", "irreps_shifted_layer_norm"):
           op[-1] = {}
   sharp = assess(recipe, **options)
   print(sharp["invalid"])  # ['training_gradients']
   print(sharp["sample"]["training_gradients"]["failure"])

An isolated atom can have a zero vector moment. At the origin,
:math:`\|x\|` lacks a unique derivative. A finite force in the forward
step can still give a NaN in :math:`\partial_\theta\partial_R E`.
The supplied example uses a radius :math:`\rho=10^{-5}` in the feature
units of each operation. For a vector :math:`x`, define

.. math::

   \ell_\rho(x) = \sqrt{x^\mathsf{T}x+\rho^2}, \qquad
   \nabla^2\ell_\rho(x) =
   \frac{I}{\ell_\rho(x)}-\frac{xx^\mathsf{T}}{\ell_\rho(x)^3} .

The largest curvature at the origin is :math:`1/\rho`. For normalization
the example adds :math:`\rho^2` to the mean squared length of the
centered copies. Each change affects the mathematical model. Inspect
the feature scale and validate label errors before adopting either one.
Here both changes together restore finite gradients. The updated
batch statistics still prevent a fixed repeat comparison, so this
example remains open for review. See :doc:`recipe_devices` for a
supervised probe and a second target.

.. _scalar-cusp-check:

Check for sign changes on a fixed graph
---------------------------------------

A neighbor list can stay fixed while a derivative changes abruptly.
The scalar copies in an unsmoothed ``irreps_norm`` have the form

.. math::

   h(s) = |s+\delta| + b,\qquad
   \frac{\partial h}{\partial s} = \operatorname{sign}(s+\delta)
       \quad(s\ne-\delta).

A post-norm ``offset`` :math:`b` leaves the corner in place.
A ``component_shift`` :math:`\delta` moves it. Two nearby inputs can
have almost equal lengths and opposite derivatives. If the downstream
energy derivative is :math:`a=\partial E/\partial h`, this path
contributes :math:`-a\operatorname{sign}(s+\delta)\nabla_R s` to the
force. Its jump can vanish if the downstream sensitivity vanishes or
other paths cancel it.

Use the ``sharp`` example above to find where to measure.

.. code-block:: python

   for site in sharp.get("branch_risks", {}).get("scalar_cusps", []):
       print(site["location"], site["source"], site["input_slices"], site["threshold"])
   # blocks.moments.ops[12] 0.moments.local [[0, 8]] -0.0

The slices index the last dimension of the packed **input** with the
end excluded. Look for changes of sign in
:math:`s-\mathrm{threshold}` at the same atom and channel across
calls. The check follows live paths from coordinates to energy, so
two calls to the same block can differ. It includes degree-zero copies
of either parity. It omits smoothed lengths. ``axial_cusps`` lists
unsmoothed absolute projections in frame operations. Neither list is
exhaustive. These sites guide a probe. They do not by themselves fail
the differentiable-branch check or the neighbor insertion test.

A control used the optional xPaiNN recipe on the 23,558-atom periodic
OpenMM DHFR box with seed-43 initialized parameters. Each of three
blocks had 128 scalar copies with :math:`\delta=10^{-12}` and
:math:`b=-10^{-6}`. For each route and frame we fixed the first
force as :math:`F_0`. We counted a later evaluation when any component
satisfied :math:`|F_i-F_{0,i}|/(1+|F_{0,i}|)>10^{-4}`.

.. list-table::
   :header-rows: 1

   * - FP32 route on V100
     - Frame
     - Later calls
     - Sign changed
     - Force exceeded limit
     - Maximum absolute force difference
   * - XequiNet, saved tensors on host
     - 0
     - 15
     - 11
     - 11
     - 5.97e-4
   * - Recipe, 65,536-edge tiles
     - 0
     - 19
     - 16
     - 16
     - 5.97e-4
   * - Same recipe
     - 2
     - 11
     - 0
     - 0
     - 6.80e-8
   * - Same recipe
     - 4
     - 11
     - 9
     - 9
     - 3.28e-4

On frame 0 both implementations identified the same two sites in the
last block, at (atom, channel) (17692, 85) and (2503, 49), indexed
from zero. In the recipe we differentiated each retained energy again
without changing the forward values. The resulting forces changed by
at most :math:`4.5\times 10^{-8}`. Then, only for diagnosis, we restored
the first derivative sign at the changed scalar entries in that same
backward pass. Maximum discrepancies against the first forces fell below
:math:`7\times 10^{-8}` on all three frames. We keep the original
failures. Modifying a derivative would change the force law.

What changes under deterministic execution?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On the same three frames we compared five ordinary and three
deterministic FP32 calls per frame with the first FP64 call at the
same rounded positions. We used the 65,536-edge schedule in both
precisions. The FP64 force repeat differences were below
:math:`6\times10^{-14}`. The following counts use the **component**
test above. The :ref:`original-pose budget <original-pose-budget>`
in ``assess`` instead covers the full norm.

.. list-table::
   :header-rows: 1

   * - Model
     - Execution
     - FP32 calls outside force limit against own FP64
     - Largest absolute change against own FP64
   * - Publisher convention
     - Ordinary
     - 7 / 15
     - 6.49e-4
   * - Publisher convention
     - Deterministic
     - 6 / 9
     - 6.49e-4
   * - ``norm_smoothing=1e-6``
     - Ordinary
     - 0 / 15
     - 7.45e-5
   * - ``norm_smoothing=1e-6``
     - Deterministic
     - 0 / 9
     - 6.58e-5

Deterministic calls repeated exactly within each frame, including
the failed ones. Energy and force-loss gradient components met the
same numerical budget against each model's own FP64 calculation.
With unchanged learned tensors the two **FP64 models** differed by up
to :math:`1.03\times10^{-3}` in force and exceeded the component
budget on every frame. The existing smoothing option changes both the
update and normalization. Treat it as a design choice and validate
against labels. This study used initialized parameters and gives no
evidence of predictive accuracy.

Use the result in a workflow
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 14 42 44

   * - Status
     - Meaning
     - Next decision
   * - ``fail``
     - A measured quantity exceeds a supplied limit, a target prediction
       is non-finite or a training control finds a non-finite loss or gradient.
     - Inspect ``exceeded`` for budget violations and ``invalid`` for
       failed numerical checks. Read the witness and any missing evidence.
   * - ``review``
     - A required measurement is missing, coverage is incomplete or a
       source rule remains open.
     - Inspect ``missing`` and ``review``. Distinguish unsupported operators
       from an observed defect.
   * - ``pass``
     - The requested limits and source checks passed within scope.
     - Check which limits, targets, samples and assumptions were recorded
       before making a claim.

With ``--require-pass``, a review or failure exits with code 1. An invalid
request exits with code 2. Each JSON report contains the model digest,
limits, parameter count and, when measured, input and label digests,
hardware and numeric settings. Compare reports from matched experiments.
The comparison rechecks the saved verdict against its limits, recorded
measurements and source checks. It cannot authenticate a file or recover
deleted measurements. Rerun the assessment after changing any inputs or
limits.

To reproduce a specific violation, first look up the action and field
in ``sample.control_maxima``. A rotation limit can fail on a different
frame from the largest inversion error. The summary lists locations for
the exceeded limits. When two actions tie, ``sample.fp64_control``
replays the same action as the force witness, even if a different frame
had too few atoms for a distinct shuffle.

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
In both cases the report includes ``comparison_skipped`` and no speed
ratio between models. With ``--require-pass`` the exit code is 1.
A malformed graph or an unusable reference returns 2 and leaves the
target undecided.

With labels or timing, ``comparison.candidate_minus_baseline`` also
contains signed differences in each measured metric. A negative value
means a smaller error, lower latency or lower peak allocation. Read the
individual verdicts first. The comparison has no aggregate score.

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

When the timed model has a fusion policy, compare the selection on
each graph as well as the elapsed time. The summary counts the final
warmups on which the policy chose a measured alternative. An empty
selection on a new size can explain a missing speedup. See
:ref:`fusion-warmup` for the distinction between a policy choice
and a kernel launch.

For a deployment decision replace the example recipe with your own
definition. Use its fitted checkpoint, held-out data and explicit limits.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt \
       --dataset heldout.npz --all-frames --device cuda --reference-device cpu \
       --limit force_mae=0.05 --limit device_Fa=1e-4 --json --require-pass

Omit ``--json`` to see the decision in the terminal. When an average
exceeds a limit, the summary prints both values at enough precision
to distinguish them. For a failed label check, it also identifies
the largest signed residual, its frame and, where relevant, the atom
and Cartesian direction or the stress component. This is a useful
example to inspect. The limit still applies to the aggregate error
across the selected frames. The symmetry line can identify a different
frame because it measures the change under a transformation.

For a checkpoint trained on normalized energies
:math:`(E-\mu)/s`, use ``--energy-scale std --energy-shift mean``
when the stored statistics describe that transformation. With raw
predictions :math:`(\hat E,\hat F)`, the report compares
:math:`s\hat E+\mu` and :math:`s\hat F` to the labels. The text summary
shows the conversion and points out unused nontrivial statistics.
A model can also include the conversion in its readout. Check the fit
before applying a second conversion. Changing the scale of the same
predictor cannot count as an improvement in symmetry error.

Choose limits in the units of your application. The next two pages cover
the measurements and what to do when one fails.

.. toctree::
   :maxdepth: 1

   recipe_measurements
   recipe_devices
