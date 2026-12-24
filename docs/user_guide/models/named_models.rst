Using the compiler with a named model
=====================================

**Keep your architecture name, layer list and Core parameters.** If you already
train a PaiNN, SchNet or another built-in model, you can use the compiler
without writing any message-passing instructions. An unchanged configuration
keeps its native implementation and any optimizations already in that path.
The two additional optimizations below are opt-in.

You can also :doc:`check energy and force symmetry <recipe_certification>`,
:doc:`estimate FP32 error <recipe_trace>`
and :doc:`select inference precision <recipe_rotation_selection>` with
the preset name or your existing training YAML and checkpoint.

Choose what to enable
---------------------

Add either or both keys to the **existing** ``build_params`` of the relevant
entry under ``Modelhub.internal_FFs``. Leave the data, loss, units, cutoffs
and layer parameters in place.

.. code-block:: yaml

   block_backend: recipe
   fuse_layers: true

.. list-table::
   :header-rows: 1
   :widths: 29 37 34

   * - Setting
     - What changes
     - When to use it
   * - ``block_backend: native`` (default)
     - Run the named Core as usual.
     - Establish a baseline or use an unsupported custom option.
   * - ``block_backend: recipe``
     - Generate checked interaction graphs that read the named model's own parameters.
     - Try Core rewrites while keeping a named checkpoint and optimizer order.
   * - ``fuse_layers: false`` (default)
     - Leave the optional layer plan off.
     - Isolate the effect of a Core change.
   * - ``fuse_layers: true``
     - Match compatible layers and apply runtime guards in eager execution.
     - Try window reuse, grouped radial projections or compatible physical pair energies with either backend.
   * - ``fuse_layers: {profile: local.json, expected_calls: 1000}``
     - Use previously measured choices, including eligible alternative Core graphs.
     - Replay measurements for the specific model, workload and device.

Neither switch launches a timing search or calls ``torch.compile``.
An explicit outer ``torch.compile(model)`` is a separate experiment. It can
trace generated blocks and bypasses the eager layer plan. See
:doc:`layer_stack` for the force and training paths.

Run an ordinary training configuration
---------------------------------------

This :download:`complete CPU example <../../../example/L3-COMT-aselmdb-smoke/config/train_otf_batch_painn.yaml>`
uses a 32-channel PaiNN with two interactions. The Bessel basis and atom
embedding precede the Core. The readout, energy reduction and force
derivative follow it. The entire model definition is ordinary Modelhub YAML.

.. literalinclude:: ../../../example/L3-COMT-aselmdb-smoke/config/train_otf_batch_painn.yaml
   :language: yaml
   :start-at: Modelhub:
   :end-before: Trainer:
   :emphasize-lines: 15,16

From a source checkout with Enerzyme installed, run one CPU epoch on the
included tiny fixture. Use a fresh output directory for each comparison.

.. code-block:: bash

   (cd example/L3-COMT-aselmdb-smoke && \
     enerzyme train -c config/train_otf_batch_painn.yaml -o run-painn)

The run writes ``config.yaml`` in ``run-painn/``. Look in
``run-painn/FF01-painn/`` for ``model_best.pth``, ``model_last.pth``
and the bound program in ``recipe_plan.json``. The latter describes the
model built during training. It contains no timing measurements.

**Using defaults.** A named model with no ``layers`` uses its preset stack.
If you previously omitted ``build_params``, you can supply only the execution
switches above. The preset still provides dimensions, units and cutoffs.
If you specify model hyperparameters, supply the complete shared settings
as before. An explicit ``layers`` list replaces the entire stack. To change
a single interaction count, edit the existing ``Core.params`` in that list.
A setting in ``Core.params.block_backend`` wins over the shared setting.
Keep ``fuse_layers`` in ``build_params``.
For a source-level check of energy and force symmetry in a built PaiNN
or SchNet stack, see :ref:`model-symmetry`.

**Using a checkpoint.** Keep the same architecture spelling, suffix, widths,
weight sharing, layer order and readouts. Switching the execution backend
retains the named parameter tree. All 65 built-in named defaults have a
binding. Custom choices can have narrower support and fail at construction.
In that case set the effective backend back to ``native`` and try layer
fusion independently. An independent ``architecture: recipe`` model can
own different parameters. See :ref:`recipe-checkpoints` before changing
the model definition.

For an existing run, make a copy of the saved ``config.yaml`` and edit
only the execution settings there. Use ``-mc`` to point prediction at that
copy. The ``-c`` option handles data and metric overrides. In the example
directory the following commands use the same checkpoint and fixture.
Edit the two switches in ``compare.yaml`` before the prediction command.

.. code-block:: bash

   cd example/L3-COMT-aselmdb-smoke
   cp run-painn/config.yaml compare.yaml
   # Set block_backend to native and fuse_layers to false in compare.yaml.
   enerzyme predict -m run-painn -mc compare.yaml -s -o compare-predictions
   cd ../..

Inspect the configuration before training
-----------------------------------------

The inspector builds one force field without starting training or loading
the run's ``pretrain_path``. It defaults to ``FF01`` and can inspect an
inactive entry. Use ``--ff`` for the exact ID in your file. Like Modelhub,
it also reads named presets listed under ``external_FFs``. A file containing
only ``build_params`` and ``layers`` is a fragment. Place it under a force
field ID alongside the corresponding ``architecture`` first.
These commands run from the repository root.

.. code-block:: bash

   cfg=example/L3-COMT-aselmdb-smoke/config/train_otf_batch_painn.yaml
   python -m enerzyme.models.mp.recipe "$cfg" --ff FF01
   python -m enerzyme.models.mp.recipe "$cfg" --ff FF01 --variants --algebra --max-variants 8

The first report should show ``block_backend`` set to ``recipe``,
``schedule`` equal to ``[0, 1]`` and ``layer_fusion`` set to ``static``.
These are two distinct interactions. Both ``rewrites`` and the projection
groups are empty in this example. PaiNN already forms its radial filters
in one embedding operation.

The second command asks which *other* graphs could be measured. It finds
one alternative covering ``step0.dv`` and ``step1.dv`` with
``addcmul_transport_sum``. No change is installed by this command.
``truncated: true`` would mean the search hit its limit.

To see opportunities **without changing the Core**, inspect a native model
with several radial projections.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/train.yaml --ff FF01

Under ``layer_candidates``, read ``projections`` for linear maps that can
share a radial input, ``window_consumers`` for shared cutoffs and
``pair_spans`` for compatible physical energy layers. This PhysNet entry has five
radial maps, one per interaction. Their weights stay independent when
grouped. ``skipped`` explains structural conflicts. Hooks, dtype, small
edge counts and memory limits can still prevent a match from executing.

Measure before committing to a setting
--------------------------------------

Compare complete steps on the same data, checkpoint, device, precision and
training mode. Start with both switches off, then try each independently
and together. Compare energies, forces and force-loss gradients. Time the
first call separately from steady state and include memory use.

For one fixed molecule, :doc:`recipe_precision_report` shows how to
compare a built model with a reference. It reports measured energy and
force discrepancies, confidence limits for random orientations and an
optional CPU arithmetic check. The sampling interface works directly
with an evaluation model, including a named Core with its layer stack.

For a quick check of the **configured layers and Core arguments**, run
the calibration script from the checkout. It initializes fresh weights
and uses a synthetic 12-atom batch. The flags specify the measurement
conditions independently of the Trainer section. Calibration replaces
any previous layer policy for its trials, so it can regenerate a missing
profile. For models that require dataset-specific inputs such as the
``Qa_xTB`` feature in ``train.yaml``, use the Python interface below with
a real batch containing those fields.

.. code-block:: bash

   enerzyme calibrate --config "$cfg" --ff FF01 \
     --mode train --dtype float64 --atoms 12 --repeats 5 \
     --algebra --max-variants 8 --expected-calls 1000 --replay \
     --holdout-seeds 33 26 --out local.json

Check ``replay.painn.choices``, especially ``selected`` and ``reason``.
A result of ``reference`` means that the policy kept the reference for
this workload. A faster isolated replay can occur through timing noise.
The two entries under ``holdout_seeds.painn`` use new molecules with
the same atom count and the original measurements. Check ``verified``
before comparing ``plain_ms`` and ``auto_ms``. Both the calibration replay
and the holdouts compare energies and forces. In training they also
check the participating parameters and the gradients of the final timed
step. Inspect ``errors.gradients_elementwise`` for the worst scaled
gradient error. CUDA runs include both peak allocations in MiB.
Holdout checks leave the profile decisions unchanged. A change in
neighbor count can cause a fallback.

The tiny example demonstrates the workflow. For a deployment decision
use ``calibrate_layers(model, batch)`` with the trained model and
representative batches as shown in :doc:`../operations/performance`.

To replay a measured profile, **replace** the boolean in the same
``build_params``. For bound graph alternatives, keep ``block_backend: recipe``.

.. code-block:: yaml

   fuse_layers:
     profile: local.json
     expected_calls: 1000
     workspace_bytes: 33554432

The file must be readable at build time. Relative paths use the process
working directory, including when reopening a saved configuration.
A valid profile with no eligible measurement falls back to the reference
for that decision. ``fuse_layers: {}`` supplies no evidence and does not
autotune. Recheck after a change in device, shape, precision or training
mode. You can remove the profile and return to ``false`` at any time.

See :doc:`modelhub_reference` for configuration fields,
:ref:`recipe-bound-search` for named graph search and
:doc:`recipe_tutorial` to design new interactions.
