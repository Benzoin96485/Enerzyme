Evaluate a new potential
========================

Run ``enerzyme assess`` on the definition you edited. Start with the
source. Once you have trained the model, test it on held-out data.
The command checks one fixed model and never fits weights.

Start with the definition
-------------------------

**Standalone recipe.** If you already have ``my_model.yaml``, run the
second command. To try the example in an empty directory, run both.

.. code-block:: bash

   enerzyme examples recipes/vector.yaml --output my_model.yaml
   enerzyme assess my_model.yaml --output source.json

**Named Core with your own layers.** Pass your training file and the
force field ID you edited. In the bundled example, ``FF15`` selects
PaiNN. Inspection works even when the entry is inactive. With your
own file, skip the first command and use your ID.

.. code-block:: bash

   enerzyme examples train.yaml --output train.yaml
   enerzyme assess train.yaml --ff FF15 --output named.json

You can also pass a preset name such as ``schnet`` to check its defaults.
Read the first line for the model, weight source and parameter count.
Without ``--checkpoint`` the CLI uses untrained weights (seed 105), even
if your training file sets ``pretrain_path``. Source checks cover
symmetry, permutation, the force path through the energy, applicable
compiler rewrites and local continuity at graph changes.

.. _assessment-verdict:

Use the result in a workflow
-----------------------------

* **pass** covers only the checks and limits you requested. In the vector
  example, ``source checks only`` means no model outputs were measured.
* **review** leaves a question open. Inspect ``review`` and ``missing``.
  For example, ``FF02`` reads a scalar per atom, ``Qa_xTB``. Its force
  check holds that input fixed. See :ref:`fixed-embedding-inputs`
  to decide whether the reported derivative is the one you need.
* **fail** means a limit was exceeded or a prediction, training loss
  or gradient was nonfinite. Start with the ``Exceeded`` lines or the
  JSON fields ``exceeded`` and ``invalid``. A failure can coexist with
  missing evidence.

Use ``--output`` with a new filename to save the full report. ``--json``
prints it to the terminal. For automated checks add ``--require-pass``.
Then a pass exits with code 0, a review or failure with 1 and an invalid
request with 2. See :ref:`assessment-failure` for the frame and
component behind a violation.

**No checkpoint yet?** Try the standalone vector recipe on three water
geometries. The largest force change under the tested transformations,
``symmetry_Fa``, measures sensitivity. Accuracy needs labels.

.. code-block:: bash

   enerzyme examples water.extxyz --output poses.extxyz
   enerzyme assess my_model.yaml --dataset poses.extxyz --all-frames \
       --output observed.json

Test a checkpoint against labels
--------------------------------

Choose limits in the units of your data before comparing models. Replace
the files below with your definition, fitted checkpoint and held-out
frames. For the PaiNN example, substitute ``train.yaml --ff FF15`` for
``my_model.yaml``. The force limit is illustrative.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt \
       --dataset heldout.npz --all-frames --limit force_mae=0.05 \
       --require-pass --output test.json

``force_mae`` averages absolute force component errors over all selected
atoms. In NPZ files use ``R`` for coordinates, ``z`` for atomic numbers
and ``F`` for forces. Without ``--all-frames`` or ``--frames``, only frame 0
contributes. Check the :ref:`input fields and units <assessment-inputs>`
and any ``unused_normalization`` warning before interpreting the result.

To compare a second design, repeat the command with its own definition,
checkpoint and output filename. Add ``--baseline test.json``. Keep the
same data, limits and measurement settings. Read both verdicts before
``comparison.candidate_minus_baseline``. A negative ``force_mae`` difference
means lower error. Compare latency separately. For multiple training
seeds, :ref:`compare matched pairs <assessment-pairs>`.

How much checking is enough?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run ``enerzyme assess --help`` for the available limits. Choose the next
measurement according to what could change your decision.

* **A new interaction.** Follow `A specific design decision`_ from a
  single YAML edit to measured errors at a neighbor cutoff.
* **Two designs trained from scratch.** :doc:`Match runs by seed
  <recipe_paired>` and compare the change within each pair.
* **An unreliable force loss.** :ref:`Check the training objective
  <recipe-energy-objective>` and the gradients of each term.
* **A deployment change.** Test :ref:`neighbor changes <assessment-contacts>`,
  :ref:`periodic stress <assessment-stress>` or
  :doc:`precision and timing on the target device <recipe_devices>`.
* **A compiler change.** :ref:`Replay a calibrated plan
  <assess-calibrated-recipe>` with the same loss on new frames.
* **An unresolved check.** :ref:`Trace a source check <assessment-trace>`
  to its assumptions.
  Use :doc:`recipe_certification` for a specific remaining question.
  One measured violation already disproves a limit on that input.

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

Each issue gives the first operator path and a count. If
``continuity.proposed_edits`` is nonempty, inspect ``continuity.edit_effect``.
The suggested changes alter the function, require retraining and have
not been applied. To check a port, leave trained settings intact and
probe the same crossing in the publisher's code. For a new design, fit
and test the changed model separately. For attention, follow the normalization
denominator too. Tapering the values alone can leave a changing set of
keys in the denominator. With an external neighbor cap, add
``--max-neighbors K`` to the static check to flag possible replacements
inside the cutoff. With a trajectory, :ref:`measure the effect of
swapping one neighbor <neighbor-swap-probes>`. If ``--max-probes`` leaves
replacements unexamined, the measured jumps remain useful counterexamples.
Run without the cap on probes before comparing reports. For architecture-specific
assumptions see :doc:`recipe_continuity_sources`.

Read the decision in three parts. A ``certified`` source result states
a property on a fixed branch. The separate ``continuity`` check compares
values and derivatives across switches. A ``risk`` or ``unknown`` there,
or an unresolved source cusp in ``branch_risks``, requires review even
if symmetry tests pass. The :ref:`contact probes <assessment-contacts>`
then test particular weights and frames. An unresolved numerical switch
adds ``contact_resolution`` to ``review``. A confirmed measurement above
a user limit gives ``fail`` even when there is also a review item.
``--require-pass`` rejects both outcomes.

.. _assessment-exchange:

What happened after training
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Download the two fixed versions of the block,
:download:`exchange_unwindowed.yaml <../../../example/compiler/exchange_unwindowed.yaml>`
and :download:`exchange_windowed.yaml <../../../example/compiler/exchange_windowed.yaml>`.
Both use 32 channels, 24 radial features, the same block twice and
4,929 trainable parameters. Run these commands in the download directory
to compare their source checks at the same initialization.

.. code-block:: bash

   enerzyme assess exchange_unwindowed.yaml --init-seed 2026 --output before.json
   enerzyme assess exchange_windowed.yaml --init-seed 2026 --baseline before.json --output after.json

The first design needs review because of the bias. The second passes
the source checks. Neither report measures accuracy. For the training
experiment each pair started with identical parameter tensors and used
the same minibatches.

Both designs passed the E(3), permutation and force wiring checks. On
MD17 aspirin the unwindowed model exceeded a preselected
:math:`10^{-5}` kcal/mol contact work limit in all three training runs.
The windowed model stayed below that limit in all three. Both had
80 isolated crossings out of 80 at 5 Å on the same consecutive held-out
frames. The measurements below are the original experiment. Replaying
the saved controls with mask observation now gives ``review`` because
48 fine brackets do not switch the evaluated window.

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
:download:`experiment and commands <../../../scripts/uno_real_contacts.md>`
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

For a change that affects the weights on **surviving** neighbors,
:doc:`compare two attention denominators <recipe_paired>`.

.. toctree::
   :maxdepth: 1

   recipe_paired
   recipe_training_probe
   recipe_measurements
   recipe_devices
   recipe_assessment_report
