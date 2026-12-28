Performance Tuning
==================

Choose the right check
------------------------

* To time one model, start with ``enerzyme benchmark``. Add
  ``--profile 5`` to find expensive operations or, on CUDA with
  Kineto support, use ``--breakdown layers`` to group GPU activity.
  See :doc:`../models/named_models`.
* To include input preparation and result collection, measure
  :ref:`the full ASE calculator <time-ase>` on saved geometries.
* To compare arithmetic during **inference**, use
  :doc:`../models/recipe_trace`. To select precision or grid
  resolution with a rotation budget and limits on prediction
  changes, follow :doc:`../models/recipe_rotation_selection`.
* To check local precision and fusion plans against **training
  gradients**, use ``enerzyme calibrate --mode train``.
  Use ``enerzyme diagnose`` for an individual numerical discrepancy.

Try the last two commands on a small file in a new directory.
The example uses initialized SchNet parameters. No training or
change to a checkpoint takes place.

.. code-block:: bash

   enerzyme examples water.extxyz --output water.extxyz
   enerzyme calibrate --only schnet --mode train --dtype float32 \
     --dataset water.extxyz --frame 0 --auto-precision \
     --calibration-frames 1 --holdout 2 --replay --out profile.json
   enerzyme diagnose --only schnet --dtype float32 --conditioning \
     --dataset water.extxyz --frame 2 --out response.json

Frame zero supplies the timing workload. Frame one is an additional
input for the precision search. Frame two can veto the result. In
``profile.json`` check ``precision.schnet.status`` and
``holdout.schnet.2.verified`` before using the profile. A result
of ``baseline`` means the starting precision met the requested checks.
The profiling run can also find no faster fusion for this workload.

In ``response.json`` inspect ``repeat_gradients`` first. A nonzero
change between identical calls complicates interpretation. Each
coordinate then moves to one adjacent FP32 value, with direction
drawn using ``--direction-seed``. The model runs in double precision.
For a nonzero output or parameter gradient :math:`y`, the reported
``amplification`` is

.. math::

   A_y=\frac{\|y(x+\delta x)-y(x)\|_2/\|y(x)\|_2}
              {\|\delta x\|_2/\|x\|_2}.

This probes one direction, geometry and loss. It can reveal sensitive
inputs even when repeating the same calculation gives identical
answers. It gives no uniform bound on arithmetic errors.

For a trained potential replace ``--only schnet`` on both commands
with ``--config model.yaml --ff FF01 --checkpoint model.pt``. Select
``--weights stored`` when comparing stored training weights instead
of the inference weights. Choose separate calibration and holdout
indices on your own file and match the target device.

Compare two implementations of one operation
---------------------------------------------

For a custom layer, check the same inputs and derivatives before
interpreting the timing. Here the two implementations sum four
edge messages into two nodes.

.. code-block:: python

   import torch
   from enerzyme.diagnostics import benchmark_pair
   from enerzyme.models.mp.ops.scatter import scatter_sum

   edges = torch.tensor([0, 1, 0, 1])
   x = torch.randn(4, 16, requires_grad=True)

   def step(reduce):
       y = reduce(x)
       grad, = torch.autograd.grad(y.square().sum(), x)
       return y, grad

   def reference(x):
       return x.new_zeros(2, 16).index_add(0, edges, x)

   report = benchmark_pair(lambda: step(reference),
                           lambda: step(lambda t: scatter_sum(t, edges, 2)),
                           x, cycles=5)
   print(report)

Pass two functions that take no arguments. Keep the inputs fixed
and return the floating tensors to compare. The third argument
selects the device for timing. Two warmup comparisons use
``torch.testing.assert_close``. Set ``atol`` and ``rtol`` together
to override its defaults. ``max_abs_delta`` covers both warmups.
Each timing cycle runs the reference, the candidate twice, then the
reference again. ``speedup`` divides the reference median by the
candidate median. On CUDA the check synchronizes the chosen device
and resets its peak memory counters. ``incremental_peak_bytes``
lists peak additional allocations for the reference and candidate
in that order. Use realistic sizes and check full model timing
before choosing an implementation.

Data loading
------------

:code:`preload: true`
    Reuse HDF5 cache across runs with identical preprocessing hash.

:code:`compressed: true`
    Share static fields across frames of the same stoichiometry.

:code:`max_memory`
    Increase HDF5 cache (GB) for random-access heavy workloads.

:code:`num_workers`
    Increase loader parallelism while monitoring CPU and memory use.

:code:`data_in_memory`
    Load full training set into RAM — fast but memory-intensive.

Training
--------

:code:`batch_size`
    Largest value that fits GPU memory.

:code:`dtype: float32`
    Use :code:`float32` for the default training path and :code:`float64` for numerical experiments.

:code:`neighbor_list: full` (precomputed)
    Precompute lists if they fit in memory, or construct them on demand.

:code:`lightning: true`
    Select the Lightning trainer. Native multi-GPU training uses PyTorch DDP.
    See :doc:`../workflows/distributed_training` for launch and batch-size settings.

Local precision
~~~~~~~~~~~~~~~

**Choose a region from data**

Keep the named Core and ordinary layer list. For an FP32 model with
trained weights, run this offline before constructing the optimizer or
installing a fusion profile. Use the same mode, device and loss reduction
as your workload. Supply independent geometries for validation.

.. code-block:: python

   from enerzyme.models.mp.precision import compile_precision

   prepared, evidence = compile_precision(
       model, batch, holdouts=[other_batch], loss_reduction="mean"
   )
   print(evidence["status"], evidence["selected"])
   if evidence["verified"]:
       model = prepared

The returned model is an unfused copy with new parameter objects.
``baseline`` means the original settings passed. ``promoted`` lists
the first verified extension in search order.
``unresolved`` leaves the precision unchanged. Inspect ``reason`` and
``candidates`` before using the model. A failed validation batch vetoes
the selection. Changing the checkpoint, geometry distribution or training
objective calls for another check.

If several batches should influence the choice, pass them as
``calibration_batches=[second_batch, third_batch]``. The search can try
another region when one of these fails. Keep ``holdouts`` separate.
The compiler tries reductions first, then supported parts of the
embedding and interaction stack. Set ``search_core=False`` to limit
selection to the readout and reductions. The ordinary build and training
paths perform no precision search unless requested.

To preview a preset on initialized weights, run

.. code-block:: bash

   enerzyme calibrate --only schnet --mode train \
       --auto-precision --atoms 8 --calibration-seeds 2 --holdout-seeds 44 \
       --out profile.json

The command records the decision in ``precision.schnet``. For a promoted
model, copy each selected ``params`` mapping into the corresponding layer
before using the fusion profile. A ``post_sequence.i`` path counts layers
after the Core, starting at zero. An empty path with ``layer="Core"``
means merge ``precision_spans`` into your existing Core parameters. Keep
its other parameters and the order of the layers. Loading the profile
alone leaves precision unchanged.
See :ref:`the search and checkpoint example <local-precision-search>`
for the checked quantities and limits.

**Replay a Core selection**

Each inner list in ``precision_spans`` is one interval. For example,
a trained SchNet checkpoint needed the following Core parameter on
one CPU, along with the charge readout setting below.

.. code-block:: yaml

   precision_spans:
     - [steps.0.message.pre]

The same weights on a V100 needed ``[[embed, steps.0]]`` instead.
This keeps the cutoff envelope and first interaction together in FP64.
The second interaction still runs in FP32. The parameters and the
optimizer keep their original precision. These choices depend on
the model and the workload. Check ``evidence["selected"]`` on your target
before using a measured example. Use FP32 without autocast for replay.

**Keep graph construction separate from a precision decision**

A standalone recipe with self-contained blocks can widen a contiguous
run of interactions. ``steps.0`` means the first scheduled call, even if
the same weights appear at later steps. The widened calls share a
private cache for floating geometry and radial projections. Only declared
discrete inputs such as atom types enter from the ordinary cache.
The compiler skips blocks that require a separate frame or triplet
list, stochastic execution or mutable statistics.

For a supported distance, range and radial basis prefix, one can also
widen the geometry **after** the usual neighbor selection. For example,
a model using the default layer list can set the following execution
option alongside its other ``build_params``. A ``Core`` layer's explicit
``params.precision_spans`` takes precedence. In a standalone recipe file
keep these execution options outside the operator definitions. Use
``compile_precision`` on the resulting model or place the program under
``build_params.recipe`` in a Modelhub entry.

.. code-block:: yaml

   precision_spans:
     - [pre_sequence.0.distance, pre_sequence.1.cutoff, pre_sequence.2.rbf]
     - [steps.0]

Write :math:`p` for model precision and :math:`s_{ij}` for the periodic
translation. For each edge already selected in precision :math:`p`,
the first interval computes

.. math::

   v^*_{ij} &= \mathrm{fp64}(R_j)-\mathrm{fp64}(R_i)
                +\mathrm{fp64}(s_{ij}), \qquad r^*_{ij}=\|v^*_{ij}\|_2, \\
   h_{ij} &= \mathrm{round}_p\left(v^*_{ij},r^*_{ij},w(r^*_{ij}),b(r^*_{ij})\right).

Here :math:`b` is the configured radial basis, including its own envelope
when applicable. The optional second interval consumes the rounded
fields and returns its state in model precision. This cannot restore
digits lost in the input or recover a pair rejected at the cutoff.
Use :ref:`the graph order check <runtime-edge-order>` to investigate a changed edge set.
Receiver tiling and cross-layer projection sharing cannot cross these
boundaries.

A single interval can instead carry the original FP64 displacement,
distance, window and basis from the producer to the first interactions.

.. code-block:: yaml

   precision_spans:
     - [pre_sequence.0.distance, pre_sequence.1.cutoff, pre_sequence.2.rbf, steps.0]

This omits a rounding operation on the private branch. If
:math:`g^*=(v^*,r^*,w^*,b^*)` and :math:`\Phi` denotes the selected
interactions, the two arrangements compute

.. math::

   x_{\rm separate}&=\mathrm{round}_p\left(
      \Phi_{64}(x,\mathrm{fp64}(\mathrm{round}_p(g^*)))\right),\\
   x_{\rm joined}&=\mathrm{round}_p\left(\Phi_{64}(x,g^*)\right).

The public outputs of the geometry layers, other readers and later
interactions still receive :math:`\mathrm{round}_p(g^*)`. Both copies
use the same selected pairs, including periodic translations. Only
independent atom embeddings may intervene. A changed pair list or
remapped radial field invalidates this connection. The example uses
one continuous list. Separate lists retain the earlier rounding.

**Measure accuracy and cost again on unseen inputs**

In a controlled MD17 aspirin check, we forced several policies on
three trained checkpoints per recipe, with the same normalized labels
and mean square weights ``E=0.2`` and ``Fa=1``. The table counts repeated
training steps whose energy, forces and all participating weight
gradients met the componentwise FP64 comparison. There were eight
new batches of eight frames per checkpoint. Repeats of the same batch
are useful for detecting variation and do not add independent samples.

.. list-table::
   :header-rows: 1

   * - Model and target
     - Limit
     - FP32
     - All interactions wide
     - Radial prefix and all interactions wide
     - Full FP64
   * - ``weighted_paths``, CPU
     - 1e-4
     - 96/96
     - 92/96
     - 96/96
     - 96/96
   * - ``weighted_paths``, V100
     - 1e-4
     - 171/192
     - 192/192
     - 192/192
     - 192/192
   * - EquFlashV2, CPU
     - 1e-5
     - 0/96
     - 4/96
     - 96/96
     - 96/96
   * - EquFlashV2, V100
     - 1e-5
     - 0/192
     - 0/192
     - 184/192
     - 192/192

At the tighter limit, the widest local plan passed only 116/192
``weighted_paths`` steps on V100. Its median time across seed medians
was 32.3 ms, compared with 30.4 ms in FP32 and 28.8 ms in full FP64.
The automatic check also has finite coverage. On EquFlashV2 seed 2026,
the radial and interaction plan passed two calibration batches and
two veto batches on V100 at ``1e-5``. It passed 56 of 64 new steps,
with a maximum scaled error of ``1.48e-5``. Check the selected plan on a
separate test split and compare a full FP64 step before deploying it.

**Set a reduction explicitly**

In an existing layer list, set ``accumulation_precision`` on a reduction
to sum in double precision. Keep the other layers in their original
order. For example, a model with a charge readout can use

.. code-block:: yaml

   - name: ChargeConservation
     params:
       accumulation_precision: float64

When the gradient of a charge bias is sensitive to cancellation,
the correction can also retain precision through the readout. For
example, in the default SchNet layer stack keep ``AtomicAffine`` in
place and replace the charge entry with

.. code-block:: yaml

   - name: ChargeConservation
     params:
       accumulation_precision: float64
       include_readout: true

This option requires a direct final readout ending in a biased
``DenseLayer`` without an activation, immediately followed by an
``AtomicAffine`` covering the output fields. Further private affine
adjustments of ``Qa`` may precede ``ChargeConservation``. An unrelated
layer can intervene if it declares its reads and leaves the charge
untouched. Unsupported stacks raise a configuration error. The matrix multiplication stays in model precision. Bias
addition and the atomic affine transform run in FP64. The affine
layer restores the other fields and the charge layer restores the
public charge dtype after centering. Checkpoint keys stay the same.
Improving a particular bias gradient does not guarantee that all
gradients meet tolerance.

For a model that adds atomic energies and physical terms, edit its
existing energy reduction entry.

.. code-block:: yaml

   - name: EnergyReduce
     params:
       accumulation_precision: float64

When a preceding affine adjustment loses significant digits, add
``include_affines: 1`` alongside ``accumulation_precision: float64``
on ``EnergyReduce`` or ``ChargeConservation``. The count selects
consecutive private producers of the matching field, ``Ea`` or ``Qa``.
Use ``include_readout`` separately as it already covers its affine step.
``EdgeEnergyReduce`` accepts ``accumulation_precision: float64`` for
the edge-to-atom sum and normalization.

All three reductions default to ``native``. ``ChargeConservation`` accumulates
each structure's raw charge, forms the correction and adds it to each
atom in FP64. ``EnergyReduce`` adds the per-atom terms and reduces by
structure before rounding. Public outputs retain their usual dtypes.
The total energy can therefore differ slightly from a fresh FP32 sum
of the returned atomic energies. Rounding the corrected atomic charges
can also leave a small residual. A wider sum cannot recover digits lost
upstream. Measure time and precision on representative systems, including
forces and parameter gradients. Recalibrate after changing these settings.

Single-device Muon
~~~~~~~~~~~~~~~~~~

For models with Muon parameter groups, enable batched updates in the training YAML:

.. code-block:: yaml

   Trainer:
     Optimizer:
       name: Muon
       batched: true

The optimizer groups equal-shaped hidden matrices on the same device and uses
foreach updates for the auxiliary Adam parameters. It reads and writes the same
optimizer state as the single-device Muon implementation. Batched bfloat16
matrix products may round differently. The default is ``batched: false``.
If a process group is initialized when Enerzyme builds the optimizer, the trainer
uses distributed Muon.

Profiling the full layer stack
------------------------------

A preset can spend most of its time in a physical energy term after message
passing. Measure both frozen force inference and a force loss with trainable
parameters. Run the following commands from the repository root.

.. code-block:: bash

   enerzyme audit layers --inventory --out inventory.json
   enerzyme audit layers --plans --only physnet schnet so3lr --out plans.json
   python -m scripts.benchmarks.compiler.profile_layers --only schnet physnet so3lr --out small.json
   python -m scripts.benchmarks.compiler.profile_layers --hcg-frame 0 --out large.json

The inventory reads the preset registry on CPU. The plan inspector builds
the selected models on CPU and reports candidate rewrites. The two timing
commands need CUDA and Kineto. ``pre``, ``core`` and ``post`` count CUDA work from the corresponding
part of the forward pass, including its derivatives. The percentages sum
device activities. Use ``median_ms`` from the separate uninstrumented run
for elapsed time. The two inputs have 16 and 545 atoms. Both start with
all directed pairs and let each model apply its usual cutoffs.

On a V100, moving trainable D3 gradient accumulation from edges to atoms
before reducing by element brought a SchNet force-loss step from 156.6 to
31.1 ms and a PhysNet step from 190.2 to 64.5 ms on the first 545-atom
frame. The same change has no effect on a frozen D3 table. For TensorNet2
and SpookyNet, the main benefit of the new contractions on this frame
was reduced peak allocation. See ``test/fixtures/validation/physical_layers.json``
for paired measurements with the other optimizations held fixed.

Reusing work across layers
~~~~~~~~~~~~~~~~~~~~~~~~~~~

To inspect an existing Modelhub file and calibrate its configured layers,
see :doc:`../models/named_models`. Use ``--config train.yaml --ff FF01``
in the calibration script to preserve the selected model's custom settings.
The ``--only`` option starts from preset defaults. Supply a real batch to
the Python interface below if the model requires extra input fields.

Add ``fuse_layers: true`` to the existing ``build_params`` for an opt-in
execution plan. To inspect a customized model after building it, use
the same interface in Python.

.. code-block:: python

   from enerzyme.models.mp.fusion import compile_layers, explain_layers

   print(explain_layers(model))
   compile_layers(model)
   # Run the usual training or inference loop.
   compile_layers(model, enabled=False)

The plan keeps the original checkpoint keys and parameters. It can reuse
the short-range cutoff in an embedding, group compatible linear projections
of one RBF tensor and jointly evaluate adjacent SO3LR Coulomb and TS-QDO
energies. Eligible maps include the radial projections of PhysNet and
NewtonNet, the first affine map in a SchNet filter, the degree and attention
filters of Equiformer and the corresponding recipe operations.
The two physical energy layers can also enclose independent dipole,
atomic affine or ZBL calculations.
Field dependencies and hooks can prevent this transformation.
Each block keeps its own
weights. The group is skipped if the combined output exceeds 8 MiB on CPU
or 32 MiB on CUDA. Small models can slow down. Check the complete training
step on your own data.

The SO3LR pair rule needs at least 4,096 directed edges. On CPU it removes
edges outside both cutoffs when over a quarter can be discarded. On CUDA
it compiles the energies, coordinate derivatives and derivatives of a force
loss on demand. An outer ``torch.compile`` call uses the original layer stack.
Model hooks, autocast or a requested MD tile budget can prevent specific
rewrites. A plan lists candidates before those checks.

On a 545-atom HcgC frame, the FP32 V100 median for energy and forces fell
from 27.94 to 23.16 ms. A training step with both losses fell from 90.03 to
75.19 ms and its incremental peak from 1,008 to 838 MiB. The first planned
inference took 14.1 seconds and the subsequent first training step took
31.4 seconds with the available compiler cache. Short runs can be slower
overall. See ``test/fixtures/validation/layer_fusion.json`` for the cutoff-only
control, three geometries and the CPU comparison.

.. code-block:: bash

   python -m scripts.benchmarks.compiler.bench_layer_fusion --out so3lr_cuda.json
   python -m scripts.benchmarks.compiler.bench_layer_fusion --device cpu --repeats 6 --out so3lr_cpu.json

Calibrating on the target device
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a long run, measure the candidates on a representative batch with
the actual model, device, precision and training mode. Enable autograd
even for frozen weights so that Enerzyme can differentiate the energy
with respect to positions. Calibration runs independent trials offline.
The forward pass only consults the resulting records.

.. code-block:: python

   from enerzyme.models.mp.calibration import calibrate_layers
   from enerzyme.models.mp.fusion import compile_layers
   from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions

   evidence = calibrate_layers(model, batch, repeats=8)
   policy = FusionPolicy(evidence, expected_calls=10000)
   compile_layers(model, policy=policy)
   with trace_fusions() as choices:
       out = model({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
   for choice in choices:
       print(choice["workload"]["rule"], choice["reason"], choice["break_even_calls"])

The calibration copies the model and inputs, restores the PyTorch random
state and leaves the caller's gradients intact. It can compile kernels and
resets CUDA peak memory counters. Evaluation times energy and forces.
By default training runs backward on the sum of mean squared energies
and mean squared forces, with no optimizer step. Candidate outputs, selected atomic
terms, Drude offsets and participating parameter gradients are checked.
The default bounds are ``1e-4`` in FP32 and ``1e-8`` in FP64. The default
reference is the original precision. Recipe search, supervised losses,
stress and FP64 checks bound the error of **each component** by
:math:`\epsilon(1+|x_\mathrm{ref}|)`. The basic layer check uses
the largest magnitude in the reference tensor for this scale.
To investigate cancellation, ``reference="float64"`` checks against the
unfused model with its weights and inputs promoted to double precision.
This option checks every entry of both paths against that reference
and still requires agreement with the original path.

Use the loss you intend to optimize
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A zero target can change which gradients are sensitive to roundoff.
For labelled molecular frames use the same :doc:`model units and weights
<../models/recipe_devices>` in assessment and calibration. For example,
to test a checkpoint with scalar ``mean`` and ``std`` on MD17 arrays
(``R``, ``z``, ``E`` and ``F``) use

.. code-block:: bash

   enerzyme calibrate --recipe my_model.yaml --checkpoint trained.pt \
       --mode train --device cuda --dataset split.npz --frame 0 \
       --loss E=0.2 --loss Fa=1 --energy-shift mean --energy-scale std \
       --algebra --edge-frame 6 --holdout 1 2 3 4 5 --replay \
       --repeats 12 --expected-calls 10000 --out local.json

Pick two calibration frames bracketing the relevant edge counts. Keep
holdouts separate. By default each step uses one structure. The two endpoints and
any ``--calibration-frames`` also participate in ``--auto-precision``
if enabled. The same weighted mean square loss applies to precision
selection, timing, gradient validation and holdout checks. The report
records ``training_loss``. A forward pass cannot inspect a subsequent
loss or optimizer step. Repeat calibration when you change the objective.

A record also depends on which parameters require gradients. For
example, timing a model with only a trainable energy bias cannot qualify
the force gradients of its embedding. Changing the mask on a compiled
model makes that record ineligible. An ordinary optimizer update that
preserves the mask keeps it eligible. This does not certify the new
weight values. Recheck representative checkpoints.

**Recalibrate whole-model profiles without input precision or a
structure count**, even for frozen models. The same FP32 block can
receive features computed from FP32 or FP64 coordinates. The workload records the input dtype and any explicit
cast after geometry. For trainable models it also needs the full
``parameter_grad`` mask. An incomplete older record cannot authorize a
rewrite. Ordinary named configurations and checkpoint tensors stay
unchanged. Binding local precision spans rebuilds the layer plan and
checks the new program identity before selecting any rewrite.

For a packed input pass ``N`` as a vector of atom counts, one entry per
structure. A scalar total and ``batch_seg`` alone do not give a batch size
without reading tensor values. In that case the policy reports
``incomplete calibration key``. For a single structure with no segment
array, omitting ``N`` is fine. Labels ``E``, ``E_per_atom``, ``Fa`` and
``stress`` are withheld even when using zero targets. A pipeline without
a force prediction must not pass calibration by echoing input labels.

This matters even with identical coordinates and edges. With
``indexed_channels.yaml`` and seed 1542, take the two groups from
``random_molecules(1542, [6, 3])`` and shift the second along the first
axis by 12 Å. A single CPU thread on both PyTorch stacks gave a largest
scaled gradient error of :math:`1.79\times10^{-7}` for ``packed_cg`` when
the readout pooled one energy. Pooling two energies gave
:math:`2.75\times10^{-7}` under the same mean squared loss on energies
and forces. The first measurement cannot authorize the second at a
budget of :math:`2\times10^{-7}`. Matching the number of structures
still leaves the actual partition, geometries and labels to validate.

To see why the gradient mask matters, use ``indexed_channels.yaml``, initialization
seed 1542, and a nine-atom graph from ``random_molecules(1542, [9])``.
On a single Xeon 8260 thread, calibrating with just the last energy
bias trainable selected ``indexed_cg`` at tolerance :math:`10^{-7}`.
The output error was :math:`6.83\times10^{-8}` and the bias gradient
agreed. After unfreezing the pre- and post-processing layers, reusing
that record gave :math:`3.98\times10^{-7}` on an output-layer weight.
The current policy declines the old measurement. Refit the policy
after changing which parameters participate in the backward pass.

Match the batch you intend to train on
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a molecular dataset, ``--train-batch-size B`` makes **each index a
batch start**. For example, ``--frame 0 --calibration-frames 8 16
--holdout 24 32`` with size eight uses five disjoint batches.
The first three participate in precision selection. The last two can
veto it. Fusion is timed on the first batch unless a second edge count
is also requested. The profile records the full frame lists under
``frame_batches``. Overlapping or incomplete batches are rejected.
This applies to ``--edge-frame`` as well.

A file can contain two copies of one structure at different row
numbers. Preserve its source frame number in the optional NPZ
``index`` array. For a calibration, holdout and test split with
indices ``[909, 1701, 909]``, the shared source ID invalidates the
test even though all three row numbers differ. The CLI rejects
overlap between splits, including inside a batch. Inspect
``frame_checks.source_ids`` for availability and
``frame_checks.exact_graph_matches`` for repeated inputs in the same
edge order. ``frame_checks.edge_multiset_matches`` also detects rows
reordered together with their image offsets. Each check reports one
example per affected split and ignores labels. Reusing graphs can
test numerical replay but supplies no new geometry. A different
digest alone cannot establish independence.

For training, the requested loss must reach at least one trainable
parameter. For instance, if only an additive energy bias is trainable,
a force-only loss can propagate to the coordinates while supplying
no gradient for the bias. Calibration rejects that trial. A computed
gradient tensor of zeros remains a valid observation.

.. code-block:: bash

   enerzyme calibrate --recipe example/compiler/two_hop_channels.yaml \
       --checkpoint work/fast.pt --dataset work/aspirin.npz --device cuda \
       --mode train --dtype float32 --train-batch-size 8 --frame 1206 \
       --calibration-frames 1214 1222 --holdout 1230 1238 --test-frames 0 8 16 24 \
       --loss E=.2 --loss Fa=1 \
       --energy-scale std --energy-shift mean --auto-precision --algebra \
       --expected-calls 3000 --repeats 5 --replay --out profile.json

This uses the :ref:`paired training example <assessment-training-repeats>`.
The first five batches are from the validation split. The four test
batches use frames 0–31. Reserve the test frames before choosing a
model or its execution settings.

For one model and ``--dataset``, ``--test-frames`` evaluates the final
policy after all calibration and holdout vetoes. Look in
``independent_test.trials`` for every batch, including fallbacks.
``active`` counts batches with a selected optimization. ``active_by_rule``
counts each rule once per active batch. To distinguish two variants
of the same rule, inspect the selected ``choices`` in each trial. For
example, look for ``reciprocal: true`` on a radial projection or
``operations`` on a recipe graph. A pass with ``active: 0`` covers the
fallback alone.

The independent test records its dispatch ``settings``. Changing the
expected number of calls, workspace limit or search options can switch
which kernels run even on identical data. Loading the profile with
different settings warns about the change. Retest with the intended
budget before crediting the new choice. Older profiles can only warn
about fields they recorded.

When changing the workspace limit in Python, reinstall the plan with
``compile_layers(model, policy=policy)`` before the next call. A compiled
recipe can have the previous limit embedded in its operations. A change
on the selector alone would leave two different limits in effect.

Check ``independent_test.baseline`` before quoting a speedup. Installing
a measured policy can change the code that runs even when no rule wins.
For example, an unoptimized recipe might materialize every neighbor feature
before a weighted sum. The installed block can gather only during the sum.

With ``fuse_layers: true`` in the input YAML, ``calibrate`` records
``keep_recipe: true`` for models with recipe search. On a miss the
installed blocks run. When those blocks have eligible grouped radial
projections, ``keep_projections: true`` also retains them. This can
matter even with no selected rules. For example, an ET block stack
can share one radial projection across twelve layers.

The static group must still pass the live hook and precision checks.
Its output must fit the static cap (8 MiB on CPU, 32 MiB on CUDA).
Packed parameters, the current output and earlier cached groups must
also fit the requested workspace. A larger batch can therefore run
the individual projections. The static group earns no measured win.
Check the comparison with the original configuration, especially
when lowering the budget.

In Python use ``calibrate_layers(model, batch, keep_recipe=True)``.
Old profiles retain exactly the controls they recorded. An absent
flag is false. Refit to change the control. Workload keys include both
flags when set.

For example, a 32 MiB workspace budget allowed an extra 541 MiB of peak
allocation during frozen PhysNet inference and 1,382 MiB during training
on a V100 when the previous fallback expanded the weighted sum. With
the blocks retained, all five FP64 HcgC test frames matched the static
peak in both modes on PyTorch 2.5.1 and 2.13. These were initialized
models. An equal peak does not guarantee equal time. The workspace
limit is relative to the calibration control. It cannot bound total
memory.

For rules that need an exact input shape, an unmatched shape now skips
the backend and trainable-parameter checks. Tracing still reports the
full rejection reason. On three new PhysNet frames this saved 0.54–0.83 ms
per step on V100 where the radial plan still had enough calls to qualify.
A fourth setting had already rejected the plan on startup cost. All four
ran close to the configured model. Transferable graph rules continue to
check their own bounds on the actual workload.

The independent test saves the plan at the selected precision **before**
installing any holdout policy. A YAML ``fuse_layers: true`` adds the ordinary
static layer plan here (``static_layer_control``). As in calibration, an
old policy mapping stays disabled (``prior_policy_ignored``). This comparison
does not measure an upgrade from an already deployed profile or the cost
of a change in precision.

When this plan differs from the unselected control, compare
``configured_ms`` and ``configured_peak_mib`` with ``auto_ms`` and
``auto_peak_mib``. The test still records ``plain_ms`` and ``plain_peak_mib``
for the unselected control. When they share one plan, the test uses
``plain`` directly. It alternates two paths or rotates three paths
through all six orders over six repeats. It checks
repeats and the result against both baselines, including training gradients.
Reports without a ``baseline`` field used only the unselected control.

In each independent trial the ordered ``samples`` list gives the
zero-based round, arm and milliseconds before taking medians.
``errors_vs_configured`` records the largest observed differences
between the scheduled steps and the first timed configuration step.
``errors`` still uses the unselected control. The ``choices`` come
from a separate trace after the timed calls. They cannot establish
which kernel ran on every repetition.

``median_speedup`` is the median of the baseline time divided by the scheduled
time over **all** warmed test batches at the selected precision. A
candidate's ``break_even_calls`` covers only its own startup. To budget
for the entire fusion search, check ``independent_test.search_payback``.

Let :math:`A` and :math:`B` be the mean baseline and scheduled times in
milliseconds, giving each batch median equal weight, including fallbacks.
Convert ``fusion_search_seconds`` to milliseconds :math:`C`. Here
``break_even_calls`` is the first count with net savings,
:math:`\lfloor C/(A-B)\rfloor+1`.
For example, a 10 ms search saving 2 ms per call ties after five calls
and first saves time on call six. At :math:`H` expected calls,
``speedup_at_expected_calls`` estimates :math:`A/(B+C/H)`.

This estimate assumes the same mix of batches and the same policy.
It includes search checks and confirmation rounds. It excludes data
loading, subsequent replay and deployment costs. Both paths share the
precision plan, whose search time appears separately under
``precision[model].search_seconds`` with ``--auto-precision``.
Without test results there is no estimate. Failed checks, known test
overlap, fallback alone or no mean saving give a ``reason`` instead.

Use ``independent_test.calibration_payback`` for a second estimate
that charges one offline run to the new policy. Its cost
:math:`C=1000T` uses ``calibration_seconds`` for :math:`T` and includes input loading,
model construction, optional precision selection, fusion measurements,
holdouts and the independent replay. The clock starts after argument
validation and stops after overlap checks, before writing the report.
The projected net seconds saved at horizon :math:`H` are
:math:`(H(A-B)-C)/1000`. For the example above, spending 25 ms in
total makes the first profitable call number 13. At five calls the
net saving is :math:`-0.015` s. A short job can be faster using the
ordinary path. These results do not select a policy. Measure actual
deployment costs such as process startup, graph construction inside
each MD step and host-device transfers separately.

Read the counts together. ``batches`` includes every replay.
``with_choices`` counts batches with a recorded dispatch decision,
``active`` counts those that selected a rewrite and ``faster_batches``
counts lower warm medians, including timing noise on fallbacks.
For example, a dedicated MD kernel can bypass every recipe trial.
An empty trace can pass numerical checks without supplying any timing
evidence for the proposed rewrites. A selected operation is identified
by its rule and, where present, the graph ID. Check both in deployment.

With ``--test-frames``, compare ``execution_tensors_sha256`` across
runs. This fingerprints parameters and effective buffers after device,
dtype and precision selection. Different execution environments or
thread counts can produce different initialized tensors from one seed.
A saved checkpoint's ``tensors_sha256`` describes an earlier stage.
Neither digest identifies a dataset or proves that two programs agree.

A frame number alone cannot establish independence. Inspect
``frame_checks`` for duplicate inputs across fitting, holdout and test
batches. ``exact_graph_matches`` includes edge order.
``edge_multiset_matches`` also catches reordered copies and retains
parallel images. ``input_matches`` repeats the comparison at the
model input dtype. Two distinct FP64 coordinates can become identical
in FP32. A match involving the test split suppresses the payback
estimate. These checks do not establish statistical independence of
successive frames.

To limit a new search, pass ``--search-fraction F`` with
``--expected-calls H``. The optional allowance is :math:`F H` ordinary
calls per model, with :math:`0 < F \leq 1`. In Python use
``calibrate_layers(..., max_search_calls=F * H)``. Without the option
there is no elapsed-time limit. With two edge frames each receives
half the allowance in its own units. Only transferable edge trials need
timings at the second endpoint. Both frames still get reference checks.

The report records the allowance in ``search_budget.calls`` and the
average of two warm reference steps in ``search_budget.plain_ms``.
Before each candidate, the planner charges elapsed search time, reserves
time for pending confirmations based on their first rounds and requires
room for the next reference warmup and timing pairs. A candidate already
started, reference checks and confirmations can exceed the allowance.
Inspect ``fusion_search_seconds`` for the actual cost. Items marked
``search budget`` have no timing and cannot win. At the first refusal,
``search_budget.stop`` records elapsed milliseconds, the reservation
for pending checks and the number of plain steps required by the next
screen. The option leaves any precision search unchanged.

With a search budget, an algebraic recipe can stop its first round
early only on a loss. Omit the budget to collect full timings on
numerically valid candidates, even for slower graphs.
With :math:`r` initial pairs and :math:`q` planned confirmation pairs,
let :math:`L` count losses so far, including ties. An initial majority
is impossible at :math:`2L \ge r`. Even if every remaining pair wins,
the smallest possible multiple-comparison adjusted tail for :math:`M`
planned graphs is

.. math::

   \min\left(1, M\, 2^{-(r+q)}\sum_{i=0}^{L}\binom{r+q}{i}\right).

If either a majority is impossible or this bound exceeds 0.05, the
``timing screen`` entry retains the checked prefix in ``eliminated``.
No partial timing qualifies for replay. A promising graph still needs
both complete rounds. The correction counts the entire planned set,
including graphs skipped for lack of time or memory.

The test never changes any rule. When a batch fails, ``failed`` gives
its starting index. A rejected precision plan gives ``status: not_run``.
In either case the command writes the report, exits with status 1 and
``FusionPolicy`` refuses to load it. If you use these results to make
another choice, evaluate that choice on fresh data.

In ``assess``, list the individual frames instead. Its gradient and timing
checks group the selected controls in dataset order with the same training
collator, keeping the accuracy measurement per graph. Inspect
``precision`` before using the profile. An unresolved selection supplies
no verified plan. Check the chosen settings on new inputs.
See :ref:`the 15-checkpoint experiment <precision-new-batches>` for the
effect of a local FP32 cast and the difference between a fixed policy
and a policy selected from data.

In Python, call ``compile_precision`` and ``calibrate_layers``
with ``loss_weights={"E": .2, "Fa": 1.}`` and include label tensors
in every input batch, already in model units. With ``stress=True``
on a single cell, ``stress`` is also a valid loss field. Only requested
fields contribute. For each field the mean is over all its entries,
including all force components across the batch. Targets stay outside
the network. They transfer to each execution precision before timing.

For a per-atom energy objective use ``loss_weights={"E_per_atom": .2, "Fa": 1.}``
or ``--loss E_per_atom=.2 --loss Fa=1``. Supply one total ``E`` label per
structure. For a packed batch supply an integer ``N`` per structure and
a ``batch_seg`` membership index per atom. Their counts must agree.
When reordering atoms, update the membership and edges together. The
count check alone cannot detect edges between different structures.
The loss divides each residual by its own count before squaring, then
averages over structures. A single structure can omit both fields. See
:ref:`recipe-energy-objective` for the formula and a mixed-size example.
This option names a diagnostic loss term. The network output is still
``E``. It does not add a new output name to the training configuration.
A loss weight that rounds to zero or infinity at the execution precision
is rejected before timing.

Validate the measured costs
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The first evaluation and two subsequent evaluations on the same input
are checked separately from timing. Inspect ``reference_controls`` for the
original and ``candidate_controls`` and ``warm_comparison`` for each trial.
With the double reference, ``float64_controls`` measures its repeatability
and ``native_vs_float64`` checks the original precision. Failed comparisons
include the failing count, worst entry and relative L2 difference where
the tensors are comparable. An unstable or inaccurate trial is excluded
even if its first comparison passes. The periodic calibration command
also accepts ``--reference float64``.

After each timed pair the calibrator checks the outputs and active
gradients against the warmed reference and against each other. Snapshot
transfer and checks are outside the timer. A single failed pair in the
screen excludes the candidate. See ``skipped[].failure`` for its
zero-based pair number, route and errors. A failure during the second
round marks the record unverified and keeps ``confirmation_failure``.
These are repeats of the calibration input. Still validate on new frames.

The key includes execution settings, including deterministic mode, the
selected channel schedule and the e3nn and torch-scatter versions.
For packages that expose ``__version__``, an imported source checkout
takes precedence over the installed distribution. Build the model in
the same environment before checking its profile. A version string does
not identify local edits. Recalibrate if you change the code without
changing the version.

CPU measurements also depend on the instruction set selected by PyTorch,
the thread count and whether oneDNN is enabled. CUDA keys include Triton,
cuDNN controls and environment overrides for TF32 and cuBLAS.
Per-operation precision settings can override the process-wide matrix
multiplication mode. For example, a oneDNN BF16 matrix product can make
the legacy PyTorch precision query ambiguous even with FP32 inputs.
The target records the backend settings in this case. Eager rewrites
requiring full FP32 multiplication decline when that promise is unclear.
Ordinary precision settings keep their existing profile keys. Nothing
in this check changes the caller's arithmetic policy.

Recalibrate profiles missing these fields. Some schedules require
scratch space even when total memory usage falls. For example, the
:doc:`channel product <../models/recipe_irreps>` may replace large edge
arrays with a smaller angular matrix. The memory budget must cover both
the largest local requirement (``backend_workspace_bytes`` when present)
and the measured increase in peak memory.
On CPU, see :ref:`cpu-receiver-contraction` for a case where a live
layout exceeds the static estimate and larger graphs benefit from
more workspace. Time the whole step and check process memory separately.

For a reproducible experiment with initialized weights, run the following
from the checkout. The two holdout frames are timed after selection.

.. code-block:: bash

   enerzyme calibrate --only so3lr penne --device cuda \
       --mode train --hcg-frame 0 --holdout 3 6 --repeats 8 \
       --expected-calls 10000 --out local.json

Use ``--device cpu --only schnet physnet --atoms 64`` for a CPU experiment
without the frame options. Save Python results with ``json.dump`` or pass the
CLI output path in the existing model configuration. The profile is read
at build time. Set the anticipated number of calls for each matching
workload explicitly, as it defaults to one.

.. code-block:: yaml

   build_params:
     fuse_layers:
       profile: local.json
       expected_calls: 10000
       workspace_bytes: 33554432

This mapping replaces the size heuristics of the boolean option for
grouped projections and joint pair energies. It can also dispatch the CUDA
exponential Gaussian basis, isolated Drude pairs and periodic Drude mesh
fields when their individual switches are off. Explicit kernel switches
retain their own behavior.
Reuse of an identical cutoff tensor needs no timing record. Other
candidates require a verified local record, consistent paired savings
and enough calls to recover the measured startup cost. The 32 MiB default
budget applies separately to each rule's workspace estimate and measured
additional CUDA peak. It cannot bound total model memory or calibration
allocations.

Changing devices, precision, shapes, strides, training mode or freezing
all weights can invalidate a record. Check ``trace_fusions()`` on the actual
batch. Unsupported operations can be absent from the trace. Repeat
calibration after changing the model, compiler cache or operating conditions.
The profile omits weight values. Validate representative geometries and
SCF convergence with the weights you intend to use.

An exception for :ref:`changing neighbor lists <recipe-neighbor-replay>`
applies when the compiler proves every edit in a candidate is local to
atom rows. Exact matches have priority. Look for ``measured node saving``
and ``source_edges`` in the trace to distinguish this case. The device,
atom count, precision, strides, training and gradient settings still
have to match.

The proof compares a candidate with the search reference. With
``keep_recipe: true``, the installed blocks can also change edge work.
For example, selecting a node projection can disable a static radial
group. In this case an unmeasured edge count needs two endpoints
even when the selected operations mention only nodes.

For an edge reduction, a new edge count can change launch geometry,
temporary storage and the last bits of an atomic sum. The same evidence
cannot extend to every size. With ``--algebra``, add ``--edge-frame``
to measure a second input for channel products or row-wise operations
on edges. Both inputs must have the same atom count. Use independent
frames to check the choice.

.. code-block:: bash

   enerzyme calibrate --recipe enerzyme/config/recipes/weighted_paths.yaml \
       --device cuda --mode frozen --algebra --hcg-frame 0 --edge-frame 6 \
       --holdout 1 2 3 4 5 --workspace-mib 256 --max-variants 6 \
       --expected-calls 10000 --repeats 12 --out profile.json

The Python equivalent is ``calibrate_layers(net, batch, algebra=True,
edge_batch=other)``. Choose two representative inputs that **bracket**
the expected number of edges after filtering. Reuse between those counts
is available for channel kernels, separately checked dense receiver
schedules and operations local to edge rows. For the last case, the inputs and outputs of
**every changed operation on both sides** must be edge rows. Thus
``project_uvu`` alone can qualify. Adding ``sum_receiver`` to the
edited region would mix domains and prevent reuse. Both endpoints
must pass the numerical, timing, confidence,
startup and memory checks. Use the smaller predicted net saving. Exact
measurements have priority. A change in hardware, execution mode,
precision, channel layout or atom count blocks the transfer. Slot and
triplet domains also block these edge rules. Each invocation checks live kernel
workspace before allocation. A measured range gives no performance
or numerical guarantee at intermediate counts.

The optional ``segmented_channel_products`` candidate sums adjacent
edges with a common destination before writing to the node table.
Measure on the same ordering as deployment. Reordering edges can affect
performance and atomic rounding even without a change in edge count.
See :doc:`the contraction <../models/recipe_irreps>` and the
:doc:`replay comparison <receiver_execution>`.

Check ``source_edges`` in the trace and look for ``between measured
edge counts``. The benchmark includes :doc:`changing neighbor counts
<receiver_execution>` with exact matches, interpolation and declined
training runs. Neither option changes an edge, cutoff or weight.

.. _measured-pair-scores:

Measuring physical pair scores
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``algebra=True`` or ``--algebra``, CPU calibration can try
``dense_pair_scores`` for weighted Coulomb, separable D3 and D4.
The :ref:`same dot product <eq-physical-pair-scores>` can either gather
two rows per edge or evaluate a matrix and read its entries. The latter
can save storage on a dense graph. With one or two groups the trial
forms a rectangular matrix. More groups split the columns by species.
The layer still applies its usual pair mask and distance kernels.

The trial needs at least 4,096 edges. It rules out more than four times
the dot work, checks storage and rejects nonfinite input banks, overflow
risk and large cancellation estimates. The matrix uses FP64 even for
FP32 inputs. A finite, well-conditioned dot does not constrain the
conditioning of its derivative. The planner checks individual components
and asks for another set of timings with the order reversed. Test new
inputs and the intended loss before adopting the profile.

In a CPU comparison on trained SpookyNet weights, a second pose hit the
measured plan in 10 of 16 tube settings and all eight HcgC settings. Among
hits, median ordinary time divided by planned time was 1.020 and 1.051.
Including calibration and installation, only one tube setting and six HcgC
settings paid back within 1,000 steps. No second pose hit the rule on the
smaller Catcher system. Settings span two software stacks, both precisions
and frozen forces or a training loss. HcgC used fewer thread settings and
a later implementation. Time the intended system separately.

With initialized SchNet, PhysNet and TensorNet2 recipe weights, the
same second-pose test selected dense scoring in 18 of 36 frozen CPU
cases. All 18 had faster medians, 17 improved in both orders, and
three covered calibration and installation by call 1,000. The
median projected break-even among those 18 was 2,836 calls. That
transfer test used two CPU threads on both stacks.

During force training, SchNet and PhysNet require derivatives of
the D3 tables and bypassed the schedule. TensorNet2 used the
weighted Coulomb path in 10 of 12 tests. On HcgC, isolating this
change gave a median warm ratio of 1.028. The full policy reached
1.057 with some joint selections, or 1.006 after fitting and
installation at 1,000 calls. Treat the latter as a close result.
These trials preceded the structure-count check. Refit older
policies before deployment.

With the structure count included, we also fitted the released
SpookyNet model on two four-thread Xeons. The same rule won locally
on each target. Replaying those profiles on the six CPU and software
settings selected it in all 24 matching cases. All 120 changes to
CPU, library or instruction-set settings fell back. Refit on the
destination to learn whether the optimization still helps.

.. _polynomial-channels:

Combine a channel product and a receiver sum
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A channel-preserving product has the same channel :math:`u` in all
three representations. Its nonzero coefficients can be stored as
tuples :math:`(a,b,p,c,\gamma)`. Here :math:`a,b,c` address angular
components, :math:`p` identifies a coupling path, and :math:`\gamma`
includes Clebsch–Gordan and normalization factors. For an edge row
:math:`e` the corresponding map is

.. math::

   Z_{ecu}=\sum_{(a,b,p,c,\gamma)}
      \gamma X_{eau}\,Y_{s(e)bu}\,W_{epu}.

:math:`s(e)` may read the same row or gather a node. Shared weights
use :math:`W_{epu}=W_{pu}`, and a path scalar also drops the :math:`u`
index. The four slots enter the scalar pairing :math:`\langle G,Z\rangle`
linearly. Exchanging a slot with the cotangent gives its pullback. For
example,

.. math::

   \bar Y_{ibu} =
     \sum_{e:s(e)=i}\sum_{(a,b,p,c,\gamma)}
       \gamma X_{eau}\,W_{epu}\,G_{ecu}.

Summing over :math:`e` also gives the shared weight derivative.
The same exchange works when differentiating a force loss.
``polynomial_channel_products`` specializes this sparse sum from
the actual coefficient tables. It uses full-precision CUDA FP32,
bounded program sizes and power-of-two channel counts through 256.
Tables and generated programs are reused. Weights and edge inputs
remain live. Deterministic execution replaces the atomic pullback at a
gathered endpoint with a separate reduction.

A second edit applies when a weighted angular lift feeds only a
receiver sum. Write :math:`Y_i` for the padded matrix of harmonic
rows at receiver :math:`i` and :math:`B_i` for the matching gate
rows. The entries of the desired moment are

.. math::

   M_{i,\ell m,u} = \sum_{e:i(e)=i} Y_{e,\ell m} B_{e,\ell u}
                  = (Y_i^\mathsf T B_i)_{\ell m,\,\ell u}.

``receiver_moments_bmm`` keeps just the indicated blocks, or uses
one common gate bank for all degrees. Zero padding does not change
the sum. The implementation checks padding, operand magnitudes,
hooks and workspace at run time. It can share packed harmonic rows
within a call. It may decline on an uneven graph. A refusal at a later
site discards earlier substitutions in that trial.

A per-edge alternative also works when another consumer needs the
weighted features before reduction. For :math:`L` degrees, the
``weighted_lift`` schedule writes the components of
``weighted_channels`` or ``degree_modulate`` directly into their packed
degree blocks. For the latter, first form :math:`B_{eu\ell}=R_{eu\ell}x_{eu}`
from the radial tensor and scalar features. With :math:`G` the incoming
cotangent,

.. math::

   Z_{e\ell um} &= B_{eu\ell}Y_{e\ell m},\\
   \bar Y_{e\ell m} &= \sum_u B_{eu\ell} G_{e\ell um},\\
   \bar B_{eu\ell} &= \sum_m Y_{e\ell m} G_{e\ell um}.

The pullback reads the packed cotangent once. For a force loss with
cotangents :math:`P,Q` of :math:`\bar Y,\bar B`, the derivative with
respect to :math:`G` is the sum of the two lifts :math:`BP+QY`.
When both terms are present, the final unbatched backward pass
forms them in registers and writes their sum once. A request for
further derivatives keeps both operations visible to autograd.
An absent cotangent leaves its disconnected path absent. The other
derivatives reuse the same two reductions.

This candidate uses CUDA FP32, degrees :math:`0,\ldots,L-1` with
:math:`L\le4`, and 16, 32, 64, 128 or 256 channels. Each degree needs
its own scalar gate. The channel reduction can change rounding.
Each edge owns its output and both pullbacks, including the sum
over channels inside one program. This also works with deterministic
algorithms. A subsequent sum into a shared atom needs its own
reproducible reduction. Autocast, unsupported layouts and insufficient
workspace retain the ordinary operations. A declined site rejects
the entire candidate. A single weighted lift can have multiple
consumers. Only the matrix alternative requires a private reduction.

Measure each lift separately **and together with the product**.
A faster product
can leave too little work to justify packing a small neighborhood.
Use ``--algebra`` and inspect ``operations`` and the truncation flag.
Allow extra slots with ``--max-variants 16``. With ``--deterministic``
the per-edge trial remains available and the receiver matrix trial
is excluded. Calibrate again when changing this setting.

Reproducible summation can help diagnose a sensitive gradient.
For example, in a V100 comparison of two published Allegro potentials
and two handwritten programs, 11 of 18 training cases passed all four
independent test frames. With deterministic algorithms, 17 passed.
For the 11 common cases, the median time ratio of deterministic to
ordinary automatic execution was 1.25. Six of the seven ordinary
failures included a same-path repeat outside the limit. Repeating the
reference is therefore an important control. A stable repeat still
needs a precision check against the intended objective.

Calibration records the combined program only after measuring that
program. For the receiver matrix, transferring between two edge counts
also requires the same live maximum receiver degree and a common,
unrestricted edge layout. The two endpoints do not establish an error
bound between them.

Check the incremental gain by removing every timing record that
contains ``weighted_lift``, keeping the original trial count for
multiple comparisons. Reapply the veto frames and test both policies
on fresh inputs. Compare timings only when both pass, the full policy
actually uses the lift and removing that operation leaves the same
other operations in the control. Count unused and failed trials too.

For example, we tried four programs (Allegro OAM S and L,
``indexed_channels`` and ``two_hop_channels``), two periodic crystals
(Si and LiF), frozen energy and forces or backpropagation through
:math:`E^2+\operatorname{mean}(F^2)`, on two V100 software stacks.
We calibrated on edge-count extremes up to frame 30, vetoed on frames
34 and 35, then tested on 40, 44, 48 and 50. The full policy passed
the native-precision check in 25 of 32 groups. Of 128 planned test
frames, 76 used the lift and had a matching control. It was faster
on 74 of those, with median control/policy time ratios of 1.069 on
PyTorch 2.13 and 1.071 on 2.5.1. These are warm step timings. In the
two-hop example the lift never qualified for a second timing round.

Agreement in FP32 leaves a separate question about precision.
On LiF, the ``indexed_channels`` training run on 2.5.1 passed the
native check. Against FP64 on frame 50 the worst scaled gradient
errors were :math:`2.26\,10^{-4}` for the ordinary step and
:math:`1.99\,10^{-4}` for the selected step. Both exceed
:math:`10^{-4}`. Test against the required reference before deploying.

To try a different angular degree in a standalone program, copy
:file:`example/compiler/two_hop_channels.yaml`. Change
``irreps_harmonics, 1`` to ``irreps_harmonics, 2``,
``num_rbf: 32`` to ``num_rbf: 48``, and ``5C`` to ``9C``.
This adds one radial bank for degree two and yields three scalar,
four polar and two axial paths. Save it as :file:`rank_two.yaml`.

.. code-block:: bash

   CUBLAS_WORKSPACE_CONFIG=:4096:8 \
   enerzyme calibrate --recipe rank_two.yaml --dataset hcg-frames.npz \
       --device cuda --dtype float32 --mode train --deterministic \
       --frame 2 --edge-frame 6 --holdout 0 3 --test-frames 1 4 5 \
       --algebra --max-variants 16 --workspace-mib 1024 \
       --expected-calls 500 --repeats 8 --out rank_two.json

For this run, the NPZ contains seven distinct HcgC frames with
``R`` and ``z``. Use your own endpoint frames after examining their
neighbor counts. Check ``independent_test.status`` and
``independent_test.active_by_rule`` before quoting a speedup. A
correct fallback on every frame establishes no acceleration.

.. _basis-recipe-calibration:

Measure a radial projection on CPU
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A trainable linear map of the radial basis can spend much of a force
training step accumulating its weight gradient. Test both implementations on
the machine that will run the model. This example uses an NPZ with at
least 40 frames and keys ``z``, ``R``, ``E`` and ``F``, with a 5 Å graph.
Use a fresh output path.

.. code-block:: bash

   enerzyme calibrate --only schnet --block-backend recipe \
       --dataset aspirin.npz --graph-radius 5 \
       --frame 0 --edge-frame 1 2 3 4 5 6 7 8 9 \
       --holdout 11 13 --test-frames 10 15 22 39 \
       --mode train --loss E_per_atom=1 --loss Fa=1 \
       --device cpu --dtype float32 --algebra --max-variants 4 \
       --workspace-mib 32 --reference native --repeats 6 \
       --expected-calls 3000 --out basis.json

To test a standalone recipe, replace ``--only schnet --block-backend
recipe`` with ``--recipe example/compiler/exchange_windowed.yaml``
from the repository root. Both commands use initialized weights. Repeat
with a checkpoint and the real loss before deciding which plan to use.

#. Read ``independent_test.status`` first. A failed test blocks loading.
   With ``--reference native`` agreement is relative to the original
   precision. Repeat with ``--reference float64`` to check that choice.
#. Inspect selected operations on the test frames. ``cpu_basis_layout``
   changes the memory layout for trainable weights. ``cpu_basis_linear``
   can also run with frozen weights and handles very small radial tails.
   A candidate needs a win on the complete step. The search cap limits
   the number of alternatives. Raising it can expose additional rules.
#. Look at the measured edge counts. Reuse across counts requires an
   eligible graph and two compatible endpoints. A staged program can
   qualify when every stage uses the same edge rows. Padded neighbors
   and separate triplet domains cannot use this shortcut. A change in
   the subnormal test on the basis can also cause a miss.
#. Compare elapsed time against the original configured plan. Include
   the cost of calibration, holdouts and final replay when estimating
   how many calls will repay setup. A pass with no selected operation
   provides no evidence of a faster projection.

Use :ref:`assess-calibrated-recipe` to replay ``basis.json`` on fresh
inputs and recompute the break-even point with fallbacks included.

**Check how well the calibration covers later inputs.** For example,
two scans of ten MD17 aspirin frames gave different outcomes on
initialized SchNet and TorchMD-ET. We differentiated the same FP32
energy-per-atom and force loss against zero targets. The table covers
12 later frames at indices 1000 through 12000 with stride 1000. The
last column divides configured time by replay time over 3000 calls,
including setup in the replay cost.

.. list-table::
   :header-rows: 1

   * - Scan
     - Directed edges before self loops
     - Selections
     - Estimated break-even calls
     - Ratio at 3000 calls
   * - 0 to 9
     - 306–308
     - 3/12
     - 3003–5114
     - 0.958–1.000
   * - 0 to 36, stride 4
     - 304–310
     - 5/12
     - 1712–2268
     - 1.034–1.087

These ranges span one-thread Xeon Gold 6248 and Platinum 8260 with
PyTorch 2.5.1 and 2.13. The estimates assume the later mix repeats.
Calibration width and frame choice changed together. In a separate
replay, ruling out impossible row counts before scanning modules cut
mean selection time on 128 misses from 1066 to 47 microseconds.
Across the 192 hit and miss observations the total step speedup was
only 1.0043×. Use the full step to decide whether a policy is useful.

Keep thread settings and denormal handling fixed. These trials leave
the floating-point environment untouched. See :ref:`basis-recipe-plans`
for the equations and workspace estimates.

When the edge count stays the same
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A measured projection can lose its advantage as a cell contracts.
Consider a Gaussian basis with 15 centers from 0 to 5 Å at intervals
:math:`\Delta=5/14`. For an edge of length :math:`r` the first entry is
:math:`\exp[-r^2/(2\Delta^2)]`. Near 5 Å this is small enough to enter
the FP32 subnormal range. The number of rows tells us nothing about
the values in those rows.

In a CPU training check on a distorted eight-atom LiF cell we kept the
640 directed pairs, their order and the weights fixed. Changing the cell
side from 3.96 to 3.60 Å changed the count of subnormal entries from 192
to zero. With shape alone, the 3.96 Å calibration selected the radial
projection on 14 of 16 transfers to 3.60 and 3.80 Å. Every one of those
14 selections was slower than its control. The check covered native
and recipe SchNet, two Xeon models and two PyTorch versions.

Both paths now check ``basis_subnormal`` before borrowing a CPU
projection measurement. A range change led to zero selections of that
projection on the same 16 transfers. At 3.94 Å the range stayed the
same. Seven of eight transfers selected the projection, with a median
speed ratio of 1.084 on the seven. Neither range guarantees a speedup.
Fit each on its own inputs and include fallback costs. The scan shares
the workspace limit and runs outside the contraction. It leaves the
basis values and the floating-point environment unchanged.

A grouped recipe records a separate range per input when it projects
multiple bases. In MatterSim the Bessel basis can stay in the same
range while the attention basis changes. Both must match. Repeated
reads of a field share one scan, including when comparing the full
and reciprocal projections. The peak scratch for these scans is the
largest single scan.

Refit profiles made before this check. A missing range observation
cannot stand in for a measured absence of subnormals. The program
identity also includes non-tensor distance basis settings so that
changing the radial formula can invalidate a profile even if the
parameter shapes stay fixed.

.. _vector-recipe-calibration:

Measure vector messages on your graph
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Suppose a new recipe combines attention gates with edge vectors. Request
algebraic calibration. The same rules apply to named recipe blocks and
to a network assembled from compatible operations. The example uses
seven HcgC geometries with 545 atoms and a 5 Å graph. Frames 0 and 6
bracket the edge counts of the three final tests on this particular file.

.. code-block:: bash

   enerzyme calibrate --only visnet --block-backend recipe \
       --dataset hcg-frames.npz --graph-radius 5 \
       --frame 0 --edge-frame 6 --holdout 1 2 --test-frames 3 4 5 \
       --device cuda --mode train --dtype float32 --algebra \
       --max-variants 4 --workspace-mib 2048 --repeats 6 \
       --expected-calls 3000 --out vector.json

The example checks the zero-target training step on initialized weights.
For deployment, repeat it with your checkpoint, labels and objective.
Use the default MD kernel settings for this experiment. Explicit MD kernel
settings own their own tile and kernel choices and suppress these trials.
The controls use eager CUDA and an available Triton installation.

* Look for ``cuda_transport_sum`` in the selected operations. It accumulates
  vector messages with 3 or 8 components and up to 256 channels. It uses
  atomics and is excluded by ``--deterministic``.
* ``cuda_rejection_inner`` evaluates the inner product after projecting
  both features away from their shared direction. It accepts 3, 5, 7 or
  8 components and up to 512 channels. Each edge has its own output. This
  trial remains available in deterministic mode.
* On a single radial basis shared between interactions, the fourth
  candidate can add ``radial_projection`` to the vector operations.
  Count every projection that remains live, including its contribution
  during force backpropagation. For transfer to intermediate edge counts
  the projection and the vector sites must share all edge rows. Check
  ``radial_rows`` and both confirmed endpoints in the profile.
* A joint plan must win its own calibration. Check the complete list of
  selected operations on each independent test frame. A successful test
  can mean the graph ran entirely through the ordinary implementation.
  A trial that exceeded the workspace limit during force differentiation
  cannot justify a timing claim for the requested kernel.

**Would the first call change the decision?** Look for
``startup_alternative`` on a selected graph in
``independent_test.trials.<frame>.choices``. With ``enerzyme assess``
the same evidence appears under
``sample.timing.graphs[].fusion_warmup.selected``. The alternative
must already pass all admission checks. An exact match keeps priority
over a transferred measurement.

For a call horizon :math:`N`, let :math:`s_j` be the conservative
saving at measured size :math:`j`, and :math:`c_j` its startup cost.
Compare the two scores in milliseconds per call,

.. math::

   S_{\mathrm{net}}=\min_j (s_j - c_j/N),\qquad
   S_{\mathrm{warm}}=\min_j s_j.

The minima can occur at different sizes. The note appears only if another
eligible graph strictly wins on warm saving and loses on net saving.
For example, on one frozen ViSNet graph at 3,000 calls the selected
projection saved 26.440 ms per warm step. A smaller graph saved 26.584 ms
but its net saving was 26.146 ms after charging its first call.
Swapping the measurement order can move shared setup costs. Check both
orders in fresh processes, then compare both warm plans on new frames.
The note changes neither the installed graph nor the payback estimate.

**Is a larger plan worth its extra workspace?** Check
``independent_test.added_operations`` for either named or custom recipes.
A row compares a selected graph to an eligible graph with one fewer
operation, a strict subset of sites and less planned workspace. Both
graphs must transfer between the same two measured edge counts. This
check excludes node and triplet transfers.

Read ``rounds`` for the median times at each endpoint during fitting
and confirmation. ``wins`` counts strict improvements over the smaller
graph out of four. The test frames in ``trials`` identify where the
larger graph was selected. Their times never enter this comparison.
An empty list means no qualifying comparison was available.

If the larger graph ties or loses any round, measure both on fresh
frames. Even four wins can miss a slowdown inside the interval. The
diagnostic leaves selection, numerical vetoes and payback unchanged.

Both rules can now differentiate a force loss without rebuilding the
whole edge expression. Refit profiles that used the earlier pullbacks.
The local estimates count copies for strided gradients and lazy negative
views. They do not bound total model allocation. The inner product also
requires the padded component by channel tile to fit 16 KiB per tensor for
the mixed derivative. A batched cotangent, unsupported layout or a request
for a third derivative can restore the tensor expression. A late fallback
revokes credit for the entire selected graph. Inspect the final trace
after backward. See :ref:`vector-recipe-plans` for the formulas.

To isolate this change we kept the selected graph fixed and exchanged
only its pullbacks. On one V100 PCIe 32 GB the measured training step
took 1.03–1.93 times as long with the earlier implementation. The median
ratio was 1.10 over 47 comparisons on each of two software stacks
(PyTorch 2.5.1 and 2.13). Both host and CUDA event timings exceeded the
variation between duplicate controls. Only 34 of the 47 comparisons
lowered peak allocation throughout on both stacks. ET's peak was
unchanged. The joint vector update beat each individual change in all
eight paired cases on ViSNet and QuinNet.

These are fixed-graph force-loss steps. They exclude calibration and
neighbor search. The test spans FP32 and FP64 where the problem fits,
with a published ET checkpoint as well as initialized weights.
Offline compilation with Triton 3.1 and 3.7.1 covered SM70, SM80 and
SM90. Some tiles required 254 registers per thread. Verify occupancy
and refit on the actual target before drawing performance conclusions.

Combining edge and node schedules
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:file:`example/compiler/mixed_channels.yaml` separates two decisions.
Run it without a checkpoint to test the implementation. The initialized
weights cannot establish the quality of the potential.

#. An edge reads the sender's local environment :math:`A` and a filter
   :math:`B` with **two** channels per degree. Five paths use
   :math:`5\cdot2C` radial weights. For receiver :math:`i` the
   ``uvu`` product followed by a sum gives

   .. math::

      H_{icu} = \sum_{e:i(e)=i} \sum_{pabv}
          C^p_{abc}\,A_{j(e)au}B_{ebv}W_{epuv}.

   Here :math:`C^p` includes path normalization. A single receiver can
   own many edges. The ``channels_last`` and ``segmented`` alternatives
   differ in how they combine contributions to :math:`H`.

#. Two equivariant projections of :math:`H` supply :math:`X` and
   :math:`Y`. Their ``uuu`` product uses **one** gate per path and
   channel. Scalar, polar and axial outputs admit three, four and two
   paths respectively. This accounts for the ``9C`` projection.
   There is no edge sum in this part.

   .. math::

      Z_{icu} = \sum_{pab} C^p_{abc}\,X_{iau}Y_{ibu}G_{ipu}.

With CUDA FP32 and ``--algebra``, the compiler can combine
``polynomial_channel_products`` on the second set of sites with a
gathered reduction on the first. The combination has its own graph ID,
timing, memory check and numerical controls. If either backend declines,
the Core retries the ordinary graph. A node-only timing can survive a change in edge
count. For the mixed plan the node count and layout must still match.
Either measure that exact count or use ``--edge-frame`` to bracket it
with two confirmed measurements of **the same mixed plan**. Timings of
the two individual schedules cannot establish a saving for the
combination. Deterministic mode excludes the atomic reductions.

.. code-block:: bash

   enerzyme assess example/compiler/mixed_channels.yaml
   enerzyme calibrate --recipe example/compiler/mixed_channels.yaml \
       --dataset periodic.npz --graph-radius 5 --frame 0 --holdout 1 --test-frames 2 3 \
       --mode train --stress --device cuda --dtype float32 --algebra \
       --max-variants 24 --workspace-mib 512 --repeats 6 \
       --expected-calls 3000 --out mixed.json

Supply at least four independent periodic frames with the same atom
ordering, species and cell. Inspect ``choices`` on the test frames.
A fallback is a valid accuracy check and remains part of the latency.

.. _frozen-geometry-replay:

Try three optional kernels during frozen CUDA replay
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For repeated FP32 energy, force and stress steps, benchmark the same
frozen snapshot with and without each change. These trials are opt-in.
They require CUDA with a working Triton toolchain. Keep the same settings
during capture and replay, supply the current graph and cell each time
and serialize calls on one stream. A new topology can miss the captured
graph. Count the cost of those misses on a real trajectory.

.. code-block:: python

   from enerzyme.models.mp.nn.md_kernels import (
       md_inference_kernels, grouped_irrep_linears,
       frozen_irrep_rms, frozen_spherical_harmonics, frozen_irrep_layouts,
   )
   from enerzyme.models.mp.replay import PeriodicStressReplay

   # model is in eval mode. batch contains one fully periodic CUDA graph.
   with md_inference_kernels(), grouped_irrep_linears(), \
           frozen_irrep_rms() as rms, frozen_spherical_harmonics() as sh, \
           frozen_irrep_layouts() as layouts:
       replay = PeriodicStressReplay(model, batch)
       for counter in (rms, sh, layouts):
           print(counter.get("captured", 0), counter.get("captured_vjp", 0))
       E, F, stress = replay(batch["Ra"], batch["idx_i"], batch["idx_j"],
                             batch["offsets"], batch["cell"])

An enabled option with a zero counter gives no evidence of acceleration
for that operation. The two counters record forward calls and vector–Jacobian
products (VJPs) during capture. Each compiled graph can then run many
times. Check ``replay.misses`` separately. The benchmark
``scripts.benchmarks.architectures.bench_periodic`` checks both counters
and rejects unexpected fallback. Time a representative range of sizes,
include setup and peak memory, and check all observables against the
unmodified path and a double-precision control. Repeat on the intended
hardware. In particular, the throughput of FP64 arithmetic matters here.

**Weighted RMS.** The three flat normalizations use the actual balance
weights :math:`b`, affine scales :math:`a` and divisor :math:`d` of each
module. Let :math:`P` subtract the mean of the leading scalar channels
when centered and act as identity elsewhere. With bias :math:`\beta`
on those channels, the forward operation and VJP for an incoming
cotangent :math:`g` are

.. math::

   z &= Px,\qquad s=(\epsilon+d^{-1}\textstyle\sum_j b_j z_j^2)^{-1/2},\\
   y &= s(a\odot z)+\beta,\qquad h=a\odot g,\\
   \bar x &= sP\left(h-(b\odot z)
       \frac{\langle h,z\rangle}{d\epsilon+\sum_j b_jz_j^2}\right).

The uncentered kernel forms the projection in FP64 before scaling.
When :math:`h` points nearly along :math:`b\odot z`, two large terms
can cancel. The centered kernel subtracts the residual scalar mean
once more, using :math:`P^2=P`. It saves two means and the inverse scale
per row. The trials keep the source path below :math:`\epsilon=10^{-5}`
for centered rows or :math:`10^{-12}` otherwise. These are limits of
tested coverage. They do not establish an error bound.

**Real spherical harmonics.** With normalized e3nn coordinates
:math:`(x,y,z)`, put :math:`q=x^2+y^2+z^2` and :math:`C_0+iS_0=1`.
For :math:`m>0` use
:math:`C_m+iS_m=k_m(z+ix)(C_{m-1}+iS_{m-1})`, with
:math:`k_1=\sqrt{3}` and :math:`k_m=\sqrt{(2m+1)/(2m)}` for larger
orders. Start at :math:`R_{mm}=1` and :math:`R_{m+1,m}=\sqrt{2m+3}\,y`.
For :math:`\ell\ge m+2`,

.. math::

   R_{\ell m} &=
   \sqrt{\frac{4\ell^2-1}{\ell^2-m^2}}\, y R_{\ell-1,m}
   -\sqrt{\frac{(2\ell+1)((\ell-1)^2-m^2)}
                  {(2\ell-3)(\ell^2-m^2)}}\, q R_{\ell-2,m}.

In component normalization, entry :math:`\ell(\ell+1)+m` is
:math:`C_mR_{\ell m}`. For :math:`m>0` the negative order is
:math:`S_mR_{\ell m}`. The VJP differentiates the polynomial recurrence,
including :math:`dq=2(x\,dx+y\,dy+z\,dz)`. Direction normalization stays
in PyTorch. The trial covers maximum degrees 2 through 4.

**Projection layouts.** An eligible linear map has one input path per
output block. For magnetic index :math:`m`, input channels :math:`c`
and output channels :math:`j`, write
:math:`y_{nmj}=s\sum_c x_{ncm}W_{cj}`. Group outputs sharing the input
when their path scales are compatible. The packing kernel moves
:math:`(n,c,m)` to rows :math:`(n,m)` and columns :math:`c`. The
unpacking kernel restores output block order. Both preserve the
specified side of the scale multiplication. For the VJP exchange the
two layouts and use :math:`W^{\mathsf T}`. Matrix products still use
PyTorch. This requires partitioned e3nn linear maps, full-precision
matrix products and frozen weights. An FX model without the dual
generated kernels may have no eligible projections.

Within this trial, adjacent maps with equal input and output channel
counts can use one batched matrix multiplication (BMM). Each map
keeps its own weights. Pad only the magnetic rows to a common length.
If block :math:`b` has :math:`d_b = 2\ell_b+1` components and the graph
has :math:`N` sites, its useful rows end at :math:`N d_b`. For
:math:`0\le r<N d_b` the two contractions are

.. math::

   Y_{brj} = \sum_c X_{brc} W_{bcj}, \qquad
   \bar X_{brc} = \sum_j \bar Y_{brj} W_{bcj}.

The inverse permutation reads only those rows. Pack at least three
maps, with :math:`B \max_b d_b \le 2\sum_b d_b` for :math:`B` maps.
A batch uses either a view of consecutive weight matrices or a stack
of column groups already required for multi-output projections.
Other layouts keep separate products. Inspect ``captured_bmm`` and
``captured_bmm_vjp`` in the layout counters. Each count measures batches, which
may contain several maps. A lower launch count can cost more
when padding dominates. Compare on the intended graph and device.

We compared the batched and separate products with all other choices
fixed on Si (8 atoms) and LiF (64 atoms) for compact EquFlashV2, MACE
and NequIP recipes. Each V100 test used both capture orders and
alternated the timing order. Two additional recordings of the same
implementation estimated the noise. On PyTorch 2.5.1 and 2.13.0 all
six 64-atom cases and both small EquFlashV2 cases beat that control
in both capture orders. Their balanced wall-time ratios ranged from
1.006 to 1.022. For the remaining four cases the evidence was mixed.
These small gains measure energy, forces and stress during replay.
They exclude capture and do not measure a training step.

On the published EquFlashV2 OAM weights, both orders also cleared
the same control under each PyTorch version. Batching alone gave
1.050–1.059 on Si and 1.010–1.011 on LiF. Peak allocation during
capture changed by less than 1 MiB. In the separate twelve-graph
comparison with all three options together, compiled GGNN replay
still took less time and less peak memory on every graph.

These trials keep higher derivatives on differentiable PyTorch paths
and leave ordinary training and saved weights unchanged. A successful
replay only checks the requested first derivatives. It cannot validate
a force-loss backward pass.

.. _angle-calibration:

Measuring angular sums
~~~~~~~~~~~~~~~~~~~~~~

For :ref:`the angular update <recipe-angle-example>`, try a different
identity. A direct gather of source messages followed by an
``angular_bilinear`` sum on a common incoming view can use
``angular_bmm``. The packing code verifies each source and target share
a receiver and that every ordered edge pair has at most one coefficient
row. Repeated pairs, unsupported layouts, instrumented operations or
unsafe value ranges can send the call back to the original graph.
Like the channel-product schedules, this choice is available only after
lowering. Inspect ``core.layer_plan.recipe_search.describe()`` on a
compiled model for these schedules. ``explain_rewrites`` lists source
rewrites alone.

For example, for a seven-frame HcgC trajectory stored as ``R`` and ``z``
in an NPZ file, fit two endpoints, check the decision on two other
frames, then report on the remaining three. Repeat with ``--mode train``
to include force-loss gradients.

.. code-block:: bash

   enerzyme calibrate --recipe example/compiler/angle_sum.yaml \
       --dataset hcg-frames.npz --frame 2 --edge-frame 6 \
       --holdout 0 3 --test-frames 1 4 5 --device cuda \
       --dtype float64 --mode frozen --algebra --workspace-mib 1024 \
       --max-variants 1 --expected-calls 500 --repeats 6 --out angles.json

Here the padded matrix sizes depend on atom count :math:`N` and
maximum incoming degree :math:`K`. Transfer is restricted to a common,
unrestricted view covering all input rows, with both sizes fixed. The
live edge and triplet counts must each lie strictly between the same two
ordered calibration endpoints. Look for ``source_edges`` and
``source_triplets`` in the trace. A change in the distribution of degrees
can still affect runtime or rounding. Check the number of active test
frames alongside the errors. An exact match has priority and can be used
without interpolation.

Sharing reciprocal radial rows on CPU
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Several filters reading the same basis can stack their weights and biases
into :math:`W,b`. If each edge has one distinct reverse and the radial
rows are bitwise identical and finite, computing :math:`p_e=W x_e+b`
once per pair is sufficient. The reverse direction can have a different
loss derivative :math:`g_e=\partial L/\partial p_e`. The backward pass
uses every directed row,

.. math::

   \frac{\partial L}{\partial x_e}=W^\top g_e,\qquad
   \frac{\partial L}{\partial W}=\sum_e g_e x_e^\top,\qquad
   \frac{\partial L}{\partial b}=\sum_e g_e.

This also preserves the paths needed for a force-loss backward pass.
The measured CPU variant checks the pairing and value bounds on every
call. Multiple images of one atom pair, unequal rows, overflow risk
and excess workspace can prevent reuse. Look for
``reciprocal_projection`` with ``--algebra`` in a recipe profile or
``reciprocal`` in a native radial-group trial. Measuring the plain
grouped projection separately isolates the benefit of pairing.

Reading the numerical checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For :doc:`recipe programs </user_guide/models/recipe>`, calibration tests
whole graphs. It divides the absolute error of **each entry** by one plus
the absolute reference entry. This catches cancellation in small entries
of a large embedding gradient. Use ``--tolerance`` to set the limit.
``reference_repeat_errors`` measures the original graph against itself.
When this check fails the recipe keeps the reference graph. With
``--reference float64``, candidates must also pass a comparison to
the promoted graph.

To investigate a failed check, see :ref:`Diagnosing numerical differences <numerical-diagnosis>`.
The diagnostic runs one rewrite at a time and can compare both paths
to the same weights and inputs promoted to FP64. It leaves the active
profile unchanged. To measure how a small coordinate change propagates,
see :ref:`the sensitivity probe <conditioning-probe>`.

Use ``--holdout-seeds`` with synthetic inputs or ``--holdout`` with
HcgC to check other geometries. Check ``choices`` to see whether the
candidate ran on each input. A different edge count may exercise only
the reference. On a replay or holdout every timed step uses the same
random draws. Inspect ``failures.reference`` and ``failures.candidate``
for variation within a route. ``failures.vs_plain`` tests each scheduled
step against the first timed reference. These checks include parameter
gradients in training mode and take place outside the timer.
With ``--reference float64`` (also used by ``--auto-precision``), a fresh
FP64 control runs on each replay, holdout and independent test input. The control repeats
must agree at :math:`\min(\epsilon,10^{-8})`. Both timed paths must match
the FP64 control at :math:`\epsilon`, even if they agree exactly with
each other. See ``float64_controls`` for the three comparisons.

If a joint step fails verification, the failing step alone cannot
isolate the cause. Calibration marks the records of the selected rules
for that model ``verified: false`` and lists the checks under
``failed_replays``. It keeps their timings and disables unchecked
runners-up for the same rules. A holdout on which the ordinary path ran
provides no verification for an unselected rule.

For :ref:`weighted angular projections <recipe-uvu-projection>`, the
named architecture and Core parameters can stay in place. Select
``block_backend: recipe`` in the build parameters, calibrate with
``--algebra`` and load the resulting profile with ``fuse_layers``.
For example, to test Equiformer with a 64 MiB workspace budget, run

.. code-block:: bash

   enerzyme calibrate --only equiformer --block-backend recipe \
       --device cuda --dtype float32 --atoms 36 --algebra --max-variants 12 \
       --workspace-mib 64 --expected-calls 500 --repeats 8 --replay \
       --holdout-seeds 245 81 --out local.json

Set ``workspace_bytes: 67108864`` and ``expected_calls: 500`` under
``fuse_layers`` to replay with the same budget and call horizon.
EquFlash can require more workspace. Its eight-site projection at
128 edges exceeded the default 32 MiB estimate. Measure on the actual
target with a budget that leaves room for the full model.

Candidates with a positive estimated saving get a second numerical check
and an independent round of paired timings. The policy uses the smaller
of the two savings, the larger startup charge and the larger additional
CUDA peak. It picks one verified graph for the entire schedule. A graph
may lose its advantage on independent replay, especially for short runs.
See ``test/fixtures/validation/rewrite_search.json`` for CPU and GPU examples
and ``test/fixtures/validation/recipe_contractions.json`` for the sensitivity
of gradient errors to the training loss.

On one V100 with fresh compiler caches, the SO3LR training candidate
took 47.3 seconds on its first call and needed an estimated 3,542 matching
calls to pay for startup. On the two other 545-atom frames the complete
step went from about 90 to 75 ms. The smaller PhysNet trials showed no
consistent savings. See ``test/fixtures/validation/fusion_cost.json`` for
both accepted and rejected measurements. These examples supply no default
timings for other devices.

.. _calibrate-ase:

Calibrate the calculator used for MD
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``--mode md`` to freeze parameter gradients and enable the ASE
inference kernels during calibration, vetoes and independent tests.
Coordinate derivatives remain enabled. ``--mode frozen`` measures a
direct model call in its ordinary execution context. The two contexts
can run different kernels. To calibrate a named potential, supply the
same Modelhub file and checkpoint that the simulator will use.

For an eligible scalar energy with a final force layer, MD requests
one derivative, :math:`F=-\partial E/\partial R`. This releases saved
activations during the backward pass. Direct evaluation can retain
them for a second derivative of the energy. Time both MD kernel settings
with the same readout. The difference in peak memory between these two
readouts can exceed the entire scratch budget of a candidate.

For example, a frozen ET recipe with six blocks, a 32-column radial
basis and the same packed projections used 1,346 MiB of extra allocated
memory on one MD22 nanotube frame on a V100. Consuming the energy
derivative once reduced the peak to 1,009 MiB. A ViSNet recipe on the
same frame dropped from 4,421 to 4,171 MiB. Both changes repeated with
PyTorch 2.5.1 and 2.13. These are matched initialized models on a
prepared graph. They do not imply a training memory saving.

The measured workload records the requested terminal path in
``force_readout``. Ordinary calls omit the key. Recalibrate earlier
MD profiles to cover ``single``. A calculation with stress, a reduced
ensemble or a local center selection has a different request. A hook
can prevent the optimization, and the terminal layer may still find an
extra head or autocast input and retain the graph. Check the application
itself when using those options. Assessment preserves per-member outputs
where available and does not time an ASE ensemble reduction.

.. code-block:: bash

   enerzyme calibrate --config model.yaml --ff FF01 --checkpoint weights.pt \
       --dataset cells.npz --graph-radius 5 --frame 0 --holdout 1 2 \
       --test-frames 8 9 10 --mode md --device cpu --dtype float32 \
       --reference float64 --algebra --repeats 5 --expected-calls 3000 \
       --workspace-mib 512 --out ase.json

Here the first short-range cutoff is at most 5 in model length units.
The NPZ contains ``R[frame,atom,3]`` and ``z[atom]``. Add row lattice
vectors ``cell[3,3]`` or ``cell[frame,3,3]`` for a crystal and optional
``pbc[3]`` flags for partial periodicity. Match the simulation's cutoff
and neighbor construction. A single frame keeps its cell even for
energy and forces. An isolated MD cutoff graph carries the same empty
box as ASE. A model reading lattice or periodicity information cannot
be tested on image offsets alone.

Add the following to the existing ``build_params`` after a passing test.
Keep any precision settings used to obtain the measurements.

.. code-block:: yaml

   fuse_layers:
     profile: ase.json
     expected_calls: 3000
     workspace_bytes: 536870912

Simulation-owned calculators freeze the weights of an MD profile.
For a directly constructed calculator, call
``calc.freeze_inference_weights()`` on a dedicated evaluation model
before computing forces. Keep ``fused_kernels: true``. Run the actual
calculator once with a trace to check what was selected.

.. code-block:: python

   from enerzyme.models.mp.fusion_cost import trace_fusions

   with trace_fusions(include_unmeasured=False) as events:
       calc.calculate(atoms, properties=["forces"])
   for event in events:
       print(event["workload"]["rule"], event["selected"], event["reason"])

This trace keeps the deployment shortlist. The default trace also
enumerates candidates during calibration. A policy decision identifies
a chosen graph. Confirm actual kernel launches with a profiler,
especially when ordinary MD kernels can run independently.

A skin, an edge limit, a new thread count or a different derivative
request can change the work. Check a succession of poses with fresh
lists and include the cost of constructing them. A time measured by
``calibrate`` excludes ASE, integration and neighbor construction.
A simulation can reuse a computed energy when logging after a force
request. Count model evaluations as well as integration steps.

For example, in a deployment check we timed seven standalone and
seven named recipe configurations on aspirin and a periodic Si cell.
Each was calibrated separately on CPU and V100 with PyTorch 2.5.1 and
2.13.0. We matched the initialized tensors, rebuilt the calculator
and ran it on the two test poses used by calibration. Across
112 configurations, the policy selected a measured graph on 46 of
224 poses. All 46 matched the reported graph. This checks deployment
on known inputs. It does not establish transfer to later poses.

We required both poses to pass the numerical checks, reach a time
ratio of at least 1.05, win at least ten of twelve paired rounds, beat the median
absolute deviation of the savings and save time in both run orders.
19 configurations met these descriptive criteria. Only 11, all on
Si, were projected to repay the measured cost of calling the
calibration CLI within 3,000 evaluations. That cost includes fitting,
vetoes and independent testing. The models had random weights. This
screen estimates computational cost and says nothing about accuracy.

A separate short NVE check used public Allegro-OAM weights on a
four-thread Xeon. It covered Si, LiF and MgO with 8 atoms for S and L
and 64 atoms for S, on both stacks. All 18 profiles saved integration
time over two starts of 101 evaluations, including fallback. None
recovered its setup cost in 202 evaluations. Compare force and energy
at the **same** poses before interpreting the trajectories. At 3,636
such checks the policy selected a graph 2,286 times, including 842
between measured edge counts. All 1,350 fallbacks were retained.

Check which loss derivatives are active
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Call ``model.train()`` on the complete potential before calibrating a
force loss. A ``Force`` layer individually left in evaluation mode can
return exactly the same forces and scalar loss while omitting the force
contribution to the parameter update. With

.. math::

   L=w_E\,\mathrm{MSE}(E,E^*)+w_F\,\mathrm{MSE}(F,F^*),\qquad
   F=-\nabla_R E,

the second term needs the mixed derivative
:math:`-\partial_\theta\nabla_R E`. On two small SchNet and ViSNet
controls, detaching this term changed the worst scaled gradient by 0.27
and 0.53 respectively, even though every trainable tensor retained a
gradient.

For the ordinary ``Force`` layer, a training check for forces or stress
now rejects that combination. An explicit energy-only objective remains
available. A change in the force layer's mode invalidates measured
execution choices. Recalibrate old profiles if you previously changed
this layer's mode separately. Custom force code still needs direct
gradient checks.

Periodic field selection and stress
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For periodic PENNe, leave the explicit ``analytic_mesh_field`` switch
off when calibrating. The ``drude_mesh_field`` trial evaluates the
analytical spline field in the polarization solver. Dispatch waits for
the actual mesh and image list. A changed grid, real-space pair count,
SCF configuration or gradient requirement can invalidate the measurement.
If the selected solver fails to converge on new data, the layer restarts
the original solve from its initial state. A failure of that solve still
raises an error.

To include stress in the objective, use one fully periodic system with
one nonsingular cell, Cartesian coordinates and Cartesian edge offsets.
Calibration takes derivatives under a common affine deformation of the
positions, lattice and periodic images. Default training adds the sum of
squared stress entries to the energy and force loss. Cell and offset gradients
are enabled on private copies. During replay, enable those same gradients
on the inputs used to compute stress.

With row coordinates :math:`R`, cell :math:`h` and Cartesian image
offsets :math:`D`, right multiplication by :math:`I+\epsilon` gives

.. math::

   \sigma=\frac{-R^\mathsf{T}F+h^\mathsf{T}\nabla_h E+
   D^\mathsf{T}\nabla_D E}{|\det h|}.

The sign is positive for tension. Use a full-rank, fully periodic cell,
one system per batch. Express stress in energy per volume in the same
units as the model. In the absence of labels the training diagnostic is
:math:`E^2+\|F\|_F^2/(3N)+\|\sigma\|_F^2`. For a worked example
with the :ref:`two-environment recipe <indexed-environments>`, run

.. code-block:: bash

   enerzyme calibrate --recipe example/compiler/indexed_channels.yaml \
       --dataset cells.npz --graph-radius 5 --frame 12 --holdout 16 \
       --test-frames 23 24 --mode train --device cpu --dtype float32 \
       --stress --reference float64 --algebra --repeats 3 \
       --workspace-mib 512 --expected-calls 3000 --out stress.json

Add ``--loss stress=0.3`` and ``stress[frame,3,3]`` labels to test
:math:`0.3\|\sigma-\sigma^*\|_F^2/9` alone. Repeat ``--loss`` for
other supervised terms. The calibration, veto and test all use the same
objective. If both paths agree but fail the FP64 comparison, changing
the schedule alone may leave the error in place. Compare
``plain_vs_float64`` and ``candidate_vs_float64`` under
``float64_controls``. Check which choices ran on each input.

.. code-block:: python

   model.train()
   profile = calibrate_layers(model, batch, stress=True, repeats=8)
   compile_layers(model, policy=FusionPolicy(profile, expected_calls=100))

To reproduce the check on a synthetic 27-atom triclinic cell, run
``enerzyme audit mesh --device cpu --side 3 --out mesh.json``.
This script also replays the profile on displaced coordinates. In
``test/fixtures/validation/periodic_mesh_policy.json``, the FP64 training
trial passed on both hosts. The FP32 training trial exceeded the
pointwise gradient tolerance and retained the reference on both hosts.

Radial bases and displaced charges
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Set ``use_fused_rbf: true`` in ``build_params`` or on a specific
  ``GaussianRBF``, ``ExponentialGaussianRBF`` or ``ExpNormalSmearing`` layer
  to try the fused expansion. Layer parameters take precedence. The CUDA
  path handles FP32 or FP64 and a differentiable cutoff, including learned
  centers and widths in the PhysNet exponential Gaussian basis. Autocast
  and compiled calls retain the PyTorch expression. The default is off.
  On the 384-atom PhysNet benchmark the training peak dropped by about
  104 MiB with little change in elapsed time. See ``radial_projection.json``.
* Add ``fused_pairs: true`` to the existing ``params`` of ``DrudeEnergy`` in
  PENNe for isolated CUDA systems with at least 32 atoms and two or four
  virtual sites per atom. Periodic inputs keep the original implementation.
  Pair and field arithmetic uses FP64 internally with FP32 or FP64 inputs.
  Use the default path for derivatives beyond second order. On the V100
  with 545 atoms, energy and forces fell from 166.6 to 28.5 ms, and the
  combined training step from 449.1 to 68.5 ms. All seven frames converged
  in four SCF iterations under both settings. Check convergence and timing
  with your trained weights, especially on devices with lower FP64 throughput.
  See ``test/fixtures/validation/drude.json`` for the FP64 comparisons.
* For periodic PENNe calculations set ``analytic_mesh_field: true`` on
  ``DrudeEnergy`` to evaluate the mesh field with sixth-order spline
  derivatives. Each SCF solve deposits fixed charges once. Training
  rebuilds the differentiable density for the converged energy and
  reuses its potential for the local spring derivative. The setting is
  independent of ``fused_pairs`` and defaults to false. The periodic
  V100 tests with 27 and 216 atoms showed 2.16–2.70 times the throughput
  for a field evaluation and 1.12–1.13 times for force and stress
  training on the full model. See ``periodic_mesh.json`` for SCF
  convergence, stress and mixed derivative checks and CPU comparisons.
* On the ``PolarField`` layer, ``displaced_precision`` controls the displaced
  Gaussian calculation. ``native`` preserves the network precision. FP64
  shares one differentiable geometry across spin channels and updates.
  With an FP32 network, ``mixed`` shares the FP32 field and evaluates the final
  Coulomb term in FP64. ``float64`` also evaluates the Gaussian field in FP64.
  Public outputs retain the network dtype. The analytic backend uses
  ``native``. The separate tiled MD path already promotes its site calculation.

For a checkpoint trained with the displaced kernel, use these settings
under ``PolarField.params``. Keep the analytic kernel for new MACE-POLAR
training. Increasing precision alone cannot fix an inconsistent dipole basis.

.. code-block:: yaml

   electrostatics_backend: displaced
   displaced_precision: mixed

Over three 545-atom frames, the mixed setting reduced the maximum force
difference from a full FP64 reference from 0.0093 to 0.000047. A force-loss
step took about 215 ms compared with 323 ms for native FP32. These tests use
initialized models with the same weights. Verify the precision choice on
your trained checkpoint and target systems. Full results are in
``test/fixtures/validation/polar_projection.json``.

Simulation
----------

:code:`dtype: float64` vs :code:`float32`
    Optimization and NEB often need :code:`float64`; MD may use :code:`float32` if stable.

:code:`cuda: true`
    GPU inference for ML calculator; external QC still runs on its own resources.

:code:`log_interval`
    Reduce trajectory I/O frequency for long MD.

For repeated molecular ASE evaluations, each frame gets fresh coordinates and
a fresh force graph. Eligible short-range models can use a radius graph with
``neighbor_list: full``. Compatible shielded Coulomb heads compute their
long-range contribution in blocks. Grimme D3 and D4 can also compute their
coordination and dispersion terms independently of the short-range graph.
This preserves long-range contributions and the forces due to changes in
coordination and partial charges. CUDA block sizes depend on the pair workspace
and available device memory. Unbounded dispersion and Coulomb terms still
evaluate a quadratic number of pairs. Other full-pair consumers retain
explicit edges.

For ordinary shallow-ensemble MD, a final force layer followed by a reduction
to the mean can compute the force from the mean energy in one backward pass.
Uncertainty calculations keep member forces. A positive ``neighbor_list_skin``
can amortize neighbor searches across nearby frames, including periodic frames
with ``neighbor_list: cutoff``. The model still sees its physical cutoff.
For small molecules, the calculator can reuse an explicit pair list to avoid
paying for a new radius search at every step. The simulation, server and
``get_calculator`` loaders freeze compatible inference weights while retaining
coordinate gradients. Passing a model directly to ``ASECalculator`` preserves
its parameter gradient settings.

.. _time-ase:

Time a full ASE calculation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use a training output directory with its ``config.yaml`` and weights.
Choose a trajectory that fits in memory. For example, run the following
on a small molecular trajectory.

.. code-block:: bash

   enerzyme benchmark-ase model_dir frames.extxyz --device cpu --rounds 5
   enerzyme benchmark-ase model_dir frames.extxyz --device cuda \
     --dtype float32 --rounds 5 --output md-times.json

The timer covers energy and forces, including ASE input preparation and
result collection. It preserves neighbor and model caches. Each call
invokes the calculator, even on a repeated geometry. These are evaluations
on saved coordinates. The timing excludes the MD integrator.

The command reads all structures and reports the first call separately.
It checks for finite energy and forces on each frame before timing the
rounds. Each round processes the trajectory in file order. Inspect
``mean_ms_per_frame_by_round`` and ``median_ms_per_frame`` in the JSON
report. CUDA synchronizes at round boundaries. ``peak_allocated_GiB``
includes the calculator and other live tensors in the process.

For periodic frames, specify ``--neighbor-list cutoff --cutoff 5.0``,
replacing 5.0 with the radius required by your configuration in
model length units. Use
``--skin`` to test reuse of the neighbor list. For an already loaded
calculator, supply a path or an iterable of ASE structures in Python.

.. code-block:: python

   from enerzyme.diagnostics import benchmark_ase
   from enerzyme.tasks.calculator import get_calculator

   calculator = get_calculator("model_dir", device="cpu")
   print(benchmark_ase(calculator, "frames.extxyz", rounds=5))

For an eligible CUDA recipe, add ``--replay-edges N`` to measure
:doc:`receiver_execution`. Use the full candidate count, including the
neighbor skin. This reports setup time, hits, retries and discrepancies
on the warmup frames. The benchmark uses its own frozen copy.

Paired SpookyNet timings against the unified baseline and the former MD branch,
periodic PaiNN timings and CUDA operator memory measurements are recorded in
:file:`test/fixtures/validation/unified_md_operators.json`.

The default SpookyNet, SchNet and PhysNet presets were also measured on a
nonperiodic 5,999-atom HcgC structure with their D4 or D3 heads enabled.
:file:`test/fixtures/validation/molecular_pdb_md.json` records synchronized
GPU force timings, memory peaks, agreement with the explicit CPU reference
and the ASE input graph for each registered default. A radius graph controls
the input edge count. Architectures that enumerate triplets, quadruplets or
a second internal graph can still exceed device memory.

SchNet can combine sender feature lookup, radial weighting and its cutoff
envelope on large edge tensors. PhysNet can also sum the weighted messages
directly into the receiving atoms. PaiNN combines the two gated vector
messages with their receiver sum. ViSNet, QuinNet and Geodite share a kernel
for the inner product of two projected angular features. These optional CUDA
kernels run during eager ASE energy and force evaluation with FP32 or FP64
inputs. PyTorch handles training, compilation, and unsupported layouts or
toolchains. Set ``use_fused_kernels=False`` on the calculator to use its
PyTorch path.

To compare all six models on identical synthetic molecules and weights across
two checkouts, run:

.. code-block:: bash

   python scripts/benchmarks/dynamics/bench_md_messages.py --reference-tree /path/to/baseline \
     --device cuda --dtype float32 --output md-messages.json

The benchmark times individual energy-and-force evaluations after warmup and
checks the results on each frame. SchNet and PhysNet use short-range energy
models here. The measured configurations, including the larger scalar graphs,
are recorded in :file:`test/fixtures/validation/md_message_passing.json`.

For large CUDA graphs, EquFlash and spherical TACE evaluate radial weights
and tensor products on subsets of edges. ViSNet, FreeCG, TorchMD-ET, eSCN,
EquiformerV2, EquiformerV3 and TECE can compute all messages for a subset
of receiving atoms and recompute their edge activations when taking forces.
Each attention denominator includes the receiver's full neighborhood.
LEFTNet and AlphaNet can recompute their wide local-frame encodings and
directional gates. Dispatch uses graph size and precision. The vector and
local-frame message paths also account for device memory capacity. To compare with
the ordinary calculation on a given GPU, run ``enerzyme benchmark-ase``
on the same checkpoint and trajectory with and without ``--no-fused-kernels``.

The HcgC measurements in :file:`test/fixtures/validation/molecular_md_receiver_tiles.json`
record synchronized energy and full-force evaluations for 545 and 5,999 atoms,
the median of five timed frames after two warmups, and peak allocated GPU memory.
:file:`test/fixtures/validation/molecular_md_latest.csv` lists the latest measured
latencies for the 59 presets in this benchmark and identifies the source of each row.
QuinNet and Geodite now use bounded edge slices on large frozen CUDA graphs.
QuinNet accumulates both sender and receiver sums. Geodite applies density
normalization once across all slices before updating the edges. The two rows
use :file:`test/fixtures/validation/md_angular_tiles.json`. Run
``python -m scripts.benchmarks.dynamics.bench_md_angular_tiles quinnet --atoms 5999 --dtype float64``
to repeat the seven-frame measurement. Substitute ``geodite`` to run the second
model. See :doc:`/developer_fusion` for the shared gated reductions,
:doc:`/user_guide/models/recipe_inference` for graph replay and
:doc:`/user_guide/models/recipe_inspection` for execution plans.

For DPA4, EquiformerV2 and EquiformerV3, ``use_fused_edges: true`` enables
shared spherical message operations in the Core. DPA4 can project both
signs of each nonzero SO(2) order with a single batched product across
focus streams. The same option integrates the radial mixer, attention
weights, envelope, inverse rotation and receiver reduction. On V100 the
force-loss step used 4.4–16.1% less incremental peak memory and ran
1.011–1.025 times as fast as the version with order packing alone.
See ``focus_transport.json`` for the individual variants.
Packing requires contiguous signs and channels, with
enough edges to offset the matrix storage. Measure latency on the target
device. See ``test/fixtures/validation/focus_order.json`` for examples
where packing slows execution. V3 also accepts
``use_fused_grid: true`` and ``use_cartesian: true``. The native checkpoint
keys are unchanged. See :doc:`/user_guide/models/recipe` for dispatch
conditions and the corresponding compiler options. The isolated model
timings in :file:`test/fixtures/validation/edge_fusion.json` use initialized
weights with a prebuilt graph. They exclude ASE overhead, graph generation
and first-time compilation.

The distinct SpookyNet comparison in
:file:`test/fixtures/validation/molecular_md_spookynet_branch_replay.json`
uses one four-member checkpoint to compare the pre-optimization baseline, the
SpookyNet optimization branch, the development branch and the unified implementation
on the same GPU.

Measuring training and prediction
---------------------------------

To compare the shared batch and geometry paths against a baseline checkout,
run the following from the candidate checkout:

.. code-block:: bash

   PYTHONPATH=. python scripts/benchmarks/compiler/bench_shared_pipeline.py \
     --reference-tree /path/to/baseline --device cuda --dtype float32 \
     --output model-pipeline.json

The benchmark uses identical weights and a fixed batch of 16 molecules for
SchNet and PaiNN. It alternates baseline and candidate paths on one device,
checks energies, forces and participating parameter gradients, and reports
wall time for batch prediction and force-loss backward. Prediction includes
host result collection. Training includes collation, transfer, forward and
backward. The optimizer step is measured separately when evaluating Muon.
The CPU and CUDA measurements, hardware details and per-preset comparisons
are recorded in ``test/fixtures/validation/shared_performance.json``.

Neighbor list memory
--------------------

Full neighbor lists scale as :math:`O(N^2)`. For large enzyme clusters:

- Use :code:`compressed` in training data
- Avoid storing redundant frames
- Consider smaller QM fragment training sets via extract/annotate rather than full-cluster every step

When to use server mode
-----------------------

:code:`listen` amortizes model load cost over hundreds of short requests (e.g. ORCA optimization loops). For one-off batch predict, use :code:`enerzyme predict`.


Comparing CUDA hardware
-----------------------

Run the baseline and candidate on the **same physical GPU** for each GPU model you want to evaluate.
The paired benchmark uses the active Python environment, two source checkouts, one frozen weight file
and identical coordinates. The repository includes trained SchNet, PhysNet, MACE and SpookyNet
fixtures in :file:`test/fixtures/main_legacy/`.

From the candidate checkout, run the following in an allocated GPU environment. Set
``CUDA_VISIBLE_DEVICES`` to select the intended card when the allocation exposes several GPUs.

.. code-block:: bash

   python scripts/benchmarks/compiler/bench_cuda_pair.py \
     --baseline /path/to/baseline-checkout --candidate . \
     --main-fixture test/fixtures/main_legacy/schnet_default.pt.gz \
     --systems bulk_256 --modes infer train --precision float32 \
     --execution eager --out results/schnet-periodic-eager.json

Use ``--execution compile`` for ordinary :func:`torch.compile` or ``--precision float64`` for double
precision. For other presets, use ``--snapshot`` with a fixture frozen in the
baseline checkout. Revision ``1aa0f8b`` uses ``PYTHONPATH=. python scripts/snapshot_cores.py``.
In a current checkout, use ``python -m scripts.fixtures.snapshot_cores``.
Keep fixtures from different revisions in separate directories.
Omitting ``--systems`` covers the molecular batch,
256-atom periodic cell and 2000-atom cluster. Use ``--order ab`` for a shorter single comparison.
The default runs baseline, candidate, candidate, baseline in fresh processes. Each process warms up
twice and reports the median latency and peak allocated memory over five repetitions.

The JSON identifies the physical GPU UUID, compute capability, memory, CUDA runtime, PyTorch and
Triton versions, source revisions and fixture hash. Timings require matching energies, forces and
every active training-weight derivative across checkouts and against each checkout's native
reference. The default threshold is 3% for each time and memory comparison. The command returns
a nonzero status if any requested cell fails. Record a separate JSON on each target GPU. A
V100 measurement establishes its result on Volta; Ampere, Ada, Hopper and Blackwell timings
require measurements on the respective devices.

The model code chooses CUDA paths using the tensors' device, dtype and training or compilation
mode. E2Former's optional Triton QK and value kernels use the PyTorch path for FP64 and
:mod:`torch.func` transforms. Check the sparse-kernel numerical tests and a model with periodic
image offsets on the target card:

.. code-block:: bash

   python -m pytest -q test/parity/test_e2former_triton_parity.py test/dynamics/test_cuda_periodic_forces.py

.. _hyff-performance:

HyFF inference
--------------

Cartesian HyFF evaluates the radial basis once per forward pass. Blocks
with the same radius reuse a filtered graph. Setting :code:`prune_edges: false`
keeps the entire candidate list and uses the same smooth switches. Element
experts group atoms once per batch and select one weight matrix per active
element. Pro shares the angular geometry and omits the zero input orders in
the first block.

For repeated evaluations of a single system on CUDA, the standard Cartesian
stack supports optional graph replay. Start with a model in evaluation mode,
a CUDA batch, and a directed candidate list covering **every** pair that can
enter the outer radius during the segment.

.. code-block:: python

   from enerzyme.models.hyff.inference import FixedGraph

   evaluate = FixedGraph(model.eval(), batch, skin=0.4)
   energy, forces = evaluate(new_positions)

The graph caches the species partition, embedding, periodic offsets and
per-layer candidate indices. Each layer retains a 0.4 Å buffer by default.
At a displacement of 0.2 Å or more from the initial coordinates, the evaluator
uses eager execution on the supplied candidate list. It cannot recover missing
outer neighbors. Rebuild the list and evaluator when that list becomes invalid.
Recapture after changing weights, dtype, device, atom order, offsets, charge or
spin. Use the regular model for training, multi-structure batches, Pro and
custom layers.

.. code-block:: bash

   PYTHONPATH=. python scripts/benchmarks/architectures/benchmark_hyff.py --device cuda --atoms 2586

The benchmark uses identical random weights for each comparison and checks
energy and force agreement. It reports median wall time over 20 warmed steps,
including coordinate gradients and CUDA synchronization. The random box has
2,586 H/C/N/O atoms at 0.1 atoms/Å³. Neighbor construction, graph capture
and MD integration are excluded. These measurements use one Tesla V100 PCIe
32 GB, PyTorch 2.13.0+cu126, FP32 and four element experts.

.. list-table:: Milliseconds per energy and force evaluation
   :header-rows: 1

   * - Preset
     - All edges
     - Layer pruning
     - CUDA Graph
   * - Presto
     - 17.90
     - 18.41
     - 15.13
   * - Mol-Flash
     - 36.46
     - 36.64
     - 20.76
   * - Moderato
     - 201.21
     - 110.67
     - 116.37

The best mode depends on the degree distribution and the hardware. These
numbers compare Enerzyme execution modes only. The paper measures complete
MD steps with custom kernels on an H20.

Run :file:`test/models/test_hyff_core.py` for symmetry, periodic offsets, isolated
atoms, mixed derivatives, routing and replay. To compare short-range energies
and forces using the same weights, put :file:`AI4Science/hyff/src` from the
reference checkout on :code:`PYTHONPATH` and run :file:`test/parity/test_hyff_parity.py`.
The optional tests cover Presto, Mol-Flash, a reduced-width Mat-Pro and the
projector-based edge-frame operator. They require no downloaded checkpoints.

PENNe molecular inference
-------------------------

For repeated energy and force evaluations on a single isolated molecule,
capture the default stack once on CUDA. Use the same floating-point dtype
and device for the model and batch. The following assumes a trained model
and an Enerzyme input dictionary.

.. code-block:: python

   from enerzyme.models.penne.inference import MolecularReplay

   replay = MolecularReplay(model.eval(), batch, skin=0.5, scf_steps=4)
   energy, forces = replay(batch["Ra"])

The captured graph owns a snapshot of the weights, species and charges.
It builds buffered neighbor lists and caches the H and heavy-atom indices.
Each call recomputes distances, energy and forces. If any atom moves half
the skin from the reference point, the evaluator uses a fresh neighbor list
and eager evaluation. Recapture around the new coordinates to restore the
fast path. If the captured SCF budget is insufficient, the evaluator retries
with the model's full iteration budget. The returned tensors are detached.

Use :code:`python scripts/benchmarks/architectures/bench_penne.py --device cuda --replay` to compare
dense evaluation of both experts, the default routed stack and replay.
The script checks energy and force agreement before reporting replay time.
Use :code:`--train` without :code:`--replay` for force-loss backpropagation.
Routing can reduce memory while adding latency for small GPU batches.


.. _e2former-v3-performance:

E2Former-V3 sparse attention and CUDA Graphs
-----------------------------------------------

The default ``a2h_kv_union: true`` computes the union of senders reachable
from high-resolution targets once per forward. The default threshold
``a2h_kv_union_max_ratio: 0.9`` keeps a full source bank above 90% coverage.
``use_triton: true`` enables the existing sparse Q/K and value kernels for
eager CUDA FP32 when available. Native COO attention handles FP64, compilation
and highly uneven degrees. Triton can lower peak memory. On small inputs
padding and autotuning can add latency, so the default is false.

For repeated inference on a fixed candidate list, use the default layer stack
in evaluation mode. Build the list with enough skin for all positions
evaluated between rebuilds. The graph reuses the input species, charges,
spins, roles, pair indices and image offsets. Every replay recomputes
distances, harmonics, smooth cutoffs and energy gradients.

.. code-block:: python

   from enerzyme.models.e2former.inference import FixedGraph

   model.eval().requires_grad_(False)
   replay = FixedGraph(model, cuda_batch)
   energy, forces = replay(next_positions)

Recreate ``FixedGraph`` whenever a captured input other than coordinates
changes, including weights and the periodic cell. The caller must rebuild
the candidate list before any omitted pair enters range. Use the ordinary
model for training or dynamically changing neighbour lists.

The following medians in milliseconds measure a single V100 PCIe 32 GB,
PyTorch 2.13.0+cu126, frozen random weights and FP32 energy plus conservative
forces. The synthetic water lattice has three solute atoms. Each measurement
uses three warmups and 15 timed calls, excluding graph capture and list
construction. The full bank and pruned bank use the same V3 weights.
Replay uses the pruned bank and native PyTorch operations.

.. list-table::
   :header-rows: 1

   * - Preset
     - Atoms
     - Reachable
     - Full
     - Pruned
     - Pruned + Triton
     - Replay
   * - Flash
     - 648
     - 69
     - 67.44
     - 66.62
     - 67.90
     - 25.88
   * - Flash
     - 3,993
     - 69
     - 155.39
     - 104.94
     - 102.58
     - 101.90
   * - Standard
     - 375
     - 375
     - 54.64
     - 54.90
     - 54.14
     - 51.89

For the larger Flash sample the full, pruned and pruned Triton paths
peaked at 5,370, 4,479 and 3,888 MiB allocated, respectively. Across the
three cases the largest absolute force component difference from the full
bank was below 4e-6 in model units. These timings depend on the source
coverage and hardware. Reproduce them from the repository root with

.. code-block:: bash

   PYTHONPATH=. python scripts/benchmarks/architectures/bench_e2former_v3.py --device cuda --side 6 --reps 15
   PYTHONPATH=. python scripts/benchmarks/architectures/bench_e2former_v3.py --device cuda --side 11 --reps 15
   PYTHONPATH=. python scripts/benchmarks/architectures/bench_e2former_v3.py --device cuda --side 5 --standard --reps 15
