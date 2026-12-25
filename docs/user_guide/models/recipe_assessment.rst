Evaluate a new potential
========================

Use ``enerzyme assess`` to decide which questions a **fixed design** has
answered. It accepts a named model, a Modelhub file or a standalone recipe.
Python also accepts the definition as a dictionary or a built model. The
command runs the model you supply. It never fits weights, edits your model
or chooses an architecture.

To compare two designs, keep their training and evaluation protocols
fixed. Give a research program the JSON from ``assess``, including
unresolved checks and costs. Keep labels and speed as separate
outcomes. The example below shows why both matter.

Start with the definition
-------------------------

.. code-block:: bash

   enerzyme assess schnet --block-backend recipe
   enerzyme assess my_model.yaml --json --output design.json

The first command needs no data. The second writes a new JSON file.
When no checkpoint is given, the loader uses seed 105. A pass at this
stage says nothing about test error, speed or stability over an MD run.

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

Each issue gives the first operator path and a count. A proposed edit
needs a new accuracy check. For attention, follow the normalization
denominator too. Tapering the values alone can leave a changing set of
keys in the denominator. With an external neighbor cap, add
``--max-neighbors K`` to the static check to flag possible replacements
inside the cutoff. See :doc:`recipe_continuity_sources`.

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

Use the result in a workflow
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 14 42 44

   * - Status
     - Meaning
     - Next decision
   * - ``fail``
     - A measured quantity exceeds a supplied limit.
     - Inspect ``exceeded``, the original values and the witness. Missing
       evidence remains visible.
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

For example, keep the inputs and limits fixed while comparing two
complete definitions. These two commands run without a checkpoint.
The result includes changes in the source contracts and the number
of trainable parameters. The models have different initial weights.

.. code-block:: bash

   enerzyme assess schnet --block-backend recipe --output baseline.json
   enerzyme assess painn --block-backend recipe --baseline baseline.json \
     --output evidence.json --json

With labels or timing, ``comparison.candidate_minus_baseline`` also
contains signed differences in each measured metric. A negative value
means a smaller error, lower latency or lower peak allocation. Read the
individual verdicts first. The comparison has no aggregate score.

.. code-block:: python

   import json
   from pathlib import Path
   from enerzyme.diagnostics import compare_assessments

   baseline = json.loads(Path("baseline.json").read_text())
   candidate = json.loads(Path("evidence.json").read_text())
   changes = compare_assessments(baseline, candidate)
   print(changes["candidate_minus_baseline"])

The helper rejects changes of limits, input radius, neighbor cap, graphs,
labels, control frames, weight freezing, timing mode, target, reference
target, precision or supervised objective and normalization. Compare
on one target at a time. Match training effort, units and data provenance
independently. A speedup on a V100 needs a fresh measurement on another
GPU. An out-of-memory result is a capacity limit.

Use held-out data and explicit limits for a deployment decision.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt \
       --dataset heldout.npz --all-frames --device cuda --reference-device cpu \
       --limit force_mae=0.05 --limit device_Fa=1e-4 --json --require-pass

Choose limits in the units of your application. The next two pages cover
the measurements and what to do when one fails.

.. toctree::
   :maxdepth: 1

   recipe_measurements
   recipe_devices
