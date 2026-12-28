Check a potential before deployment
===================================

For a new architecture, start with :doc:`recipe_assessment`. Come here
for a particular obligation or for statistical evidence on one checkpoint.

Run ``enerzyme certify --help`` to see the default source checks.
Use ``enerzyme certify --method risk --help`` to see the controls
for a rotation risk experiment. The help screen shows options for
the selected method.

Use this walkthrough to check a named model, a training configuration or a
recipe. You can start with an installed copy of Enerzyme and an empty
directory. The commands use three toy water geometries and untrained
weights so you can check the workflow before loading your own checkpoint.

Choose how much evidence you need
----------------------------------

* **Check the architecture once.** The static check below follows
  the operator contracts. Record any assumptions that apply to your model.
* **Check how a checkpoint executes.** Measure rotations on representative
  structures. Follow :doc:`recipe_trace` for fast FP32 estimates, including
  a separate check of the reverse pass. Follow
  :doc:`recipe_rotation_selection` to test for conflicting budgets with
  ``enerzyme precision --check-budgets`` and to screen precision policies.
* **Investigate a specific structure.** A supported all-rotation bound
  applies to one graph and its fixed stored weights. A CPU roundoff
  enclosure applies to one recorded pose. These offline analyses are
  optional. Ordinary prediction and MD do not run them per step.

1. Check the model definition
-----------------------------

.. code-block:: bash

   enerzyme certify schnet --block-backend recipe \
     --gradient-consistency --verify-rewrites --require-pass

Read the first three lines. The method is ``static``, the scope is the
source model in real arithmetic with ideal tables, and the weights are
untrained. You should see ``certified`` for ``E`` (total energy), ``Fa``
(atomic forces), the coordinate derivative and the checked rewrites.
These conclusions rely on the registered operator contracts. They say
nothing about accuracy against quantum chemistry labels.

By default this checks proper rotations, :math:`SO(3)`. Add
``--symmetry 'E(3)' --permutation`` to include inversion, translation and
relabeling. To inspect an assumption, compare the following reports.

.. code-block:: bash

   enerzyme certify equiformer_v2
   enerzyme certify equiformer_v2 --assume-spherical-activation --json

A finite spherical grid can change the output under rotation. The second
command asks what follows *if* the relevant activations are exact. Its
``conditional`` result records the sites in
``evidence.spherical_assumptions``. It cannot pass ``--require-pass``.
See :doc:`recipe_symmetry` for the rules.

Inspect ``evidence.obligations`` in the static JSON report for the live
local conditions and their paths to the requested outputs. An entry
with ``property`` equal to ``branch`` or ``domain`` describes an assumption
on the differentiated program. A certified source check can still rely
on it. In particular, gradients on a fixed branch give no guarantee of
matching energy or force when a neighbor leaves. One operation can
contribute several entries. For example, a learned divisor with
``skip_empty`` has a nonzero requirement on the nonempty branch
and a separate switch when the last edge leaves. See
:ref:`resolve-source-contract` for a worked example.

2. Measure the actual execution
-------------------------------

.. code-block:: bash

   enerzyme examples water.extxyz --output water.extxyz
   enerzyme certify schnet --init-seed 105 --dataset water.extxyz \
     --method sampled --pairs 8 --symmetry 'E(3)' --permutation

For a model that returns only energy, use ``--method static --observables E``.
Both ``sampled`` and ``risk`` require the model to return ``E`` and ``Fa``,
even when you select only energy checks with ``--observables E``.

The sampled method reads the first frame by default. It rotates the molecule twice
per trial, predicts on each pose, and rotates the force vectors back
before comparing them. For row vectors, write :math:`X` for the
coordinates, :math:`R,S` for the rotations and :math:`F` for the force.
The two reported discrepancies are

.. math::

   d_E = |E(XR)-E(XS)|,\qquad
   d_F = \| F(XR)R^\top - F(XS)S^\top \|_{\mathrm F}.

``rotation_Fa`` takes the square root of the sum of squared component
differences over **all atoms**. The same formula applies to Cartesian
image offsets under rotation. For an ensemble the report uses the worst
member. All tolerances are absolute in model output units. Larger systems
can need different budgets. See :doc:`../concepts/units_and_fields`.

Use ``max`` and ``p95`` to locate a problem. Eight pairs are enough to
exercise the command. A sample maximum gives no worst-case guarantee.
Fixed controls use the original pose for comparison. A large ``repeat``
gap suggests checking repeatability first. A gap confined to atom or edge
reordering suggests inspecting tie breaking, clustering or accumulation
order. Fixed controls are outside the rotation probability calculation.

3. Test a predeclared budget
----------------------------

Suppose that an energy or force change above 0.001 on **any** of these
three frames counts as a failure. Test a 5% probability budget at 95%
confidence with a fresh random seed.

.. code-block:: bash

   enerzyme certify schnet --init-seed 105 --dataset water.extxyz \
     --method risk --all-frames --joint-frames --seed 812 \
     --tolerance E=0.001 --tolerance Fa=0.001 --require-statistical-pass

With zero failures in 59 independent pairs, the one-sided upper limit is
about 0.04951. The unit of replication is a pair of rotations shared by
the three graphs. This result concerns random orientations of the chosen
graphs. It makes no prediction about the next frame of a trajectory.
For a long list, add ``--frame-sampling uniform`` to the joint test
to draw one frame per pair with replacement. This gives a cheaper
statement about the **average risk over that list**. A rare bad frame
may escape detection. Check ``pairs_per_frame`` to see which frames
the test visited.
:doc:`recipe_rotation_selection` explains the event, sample size and
selection of a faster precision policy.

Use your own model and data
---------------------------

* **Named model.** Replace ``schnet`` with the preset name. Leave out
  ``--block-backend`` to keep the configured implementation. A recipe
  backend keeps the named parameters and exposes its rewrite plan.
* **Trained model.** Supply a trusted Modelhub YAML file as the first
  argument and replace ``--init-seed 105`` with ``--checkpoint PATH``.
  Select the force field with ``--ff FF01``. The loader uses a strict
  tensor state dictionary, preserves stored FP32/FP64 precision and
  uses the exponential moving average when present. ``--weights stored``
  chooses the raw weights. An explicit ``--dtype float64`` casts the
  stack. It cannot restore digits lost in stored tables.
  Match the species table, widths and layer order to the training run.
  The loader checks the upgraded tensor shapes before any transfer-learning
  resize, requires consistent values for shared parameters and checks the
  moving-average shapes before copying them. Non-finite values, including
  overflow on a requested cast, stop the check. If you intend to extend a
  species table, finish that transfer and save the new model first.
  For a comparison across versions follow the
  :doc:`upgrade checklist <../operations/reproducibility>`.
* **Public molecular weights.** For a published MACE-POLAR-1 or
  SO3LR-Tauri model, start with :ref:`pretrained-rotation-check`. It uses
  the ASE calculator and can compare the publisher and Enerzyme at
  the same poses. These measurements cover the sampled poses only.
* **Custom model.** To try a standalone recipe, copy and check it locally.

  .. code-block:: bash

     enerzyme examples recipes/vector.yaml --output model.yaml --with-schema
     enerzyme certify model.yaml --verify-rewrites

  A standalone recipe gets a default shell. For the exact trained
  embedding, readout and physical priors use the full model definition.
* **Prediction branch.** Use ``--test-mode`` to match ``enerzyme predict``.
  This selects test-only layers and skips test-excluded layers. Evaluation
  mode alone controls training behavior such as dropout.
* **Device.** Sampling and risk tests default to CPU. Add ``--device cuda``
  to check a CUDA execution. Choose the device and precision that you
  intend to deploy. Use ``--deterministic`` to require PyTorch deterministic
  algorithms for this command. A missing deterministic implementation
  can stop execution. See :doc:`recipe_trace` for a CUDA example.
  Use ``--seed`` for rotation trials. The independent
  ``--init-seed`` controls untrained weights. Use seeds from 0 through
  :math:`2^{32}-1`. Larger CPU seeds can repeat a rotation stream. A
  second run with the same seed is a replay, so counting both runs
  would overstate the amount of independent evidence.
* **Frames.** Reuse a nonperiodic :ref:`assessment dataset <assessment-inputs>`
  in MD17 NPZ, XYZ, extended XYZ or graph JSON format. Energy and force
  labels in a file stay out of the graph and the rotation check.
  The extended XYZ reader accepts ``charge`` and ``multiplicity``
  (alias ``spin`` for multiplicity)
  and maps positive integer multiplicity to ``S = multiplicity - 1``.
  Both fields must agree if present. Specify
  ``--frames 0 2`` or ``--all-frames`` to change the selection. Inputs
  must already use the model's length convention.

For explicit neighbors, use one JSON graph, a JSON list of graphs or one
graph per JSON Lines record. Each graph holds one structure. This example
specifies both directed edges of a dimer.

.. code-block:: json

   {"Za":[1,1],"Ra":[[0,0,0],[0.74,0,0]],"idx_i":[0,1],"idx_j":[1,0],
    "offsets":[[0,0,0],[0,0,0]],"Q":0,"S":0}

Omitting the edge arrays constructs all directed non-self pairs. Supply
both zero-based index arrays and Cartesian image offsets for periodic
neighbors. The CLI rejects periodic XYZ to avoid silently losing images.
No cell search or unit conversion takes place. Supply ``Q`` and ``S``
directly in graph files. Model-specific per-atom fields include
``Q_init_a``, ``S_init_a``, ``hoh_o_mask`` and ``cluster_ids``.

Save a report and continue later
--------------------------------

.. code-block:: bash

   enerzyme certify schnet --init-seed 105 --dataset water.extxyz \
     --method sampled --pairs 4 --all-frames --output water.jsonl
   enerzyme certify schnet --init-seed 105 --dataset water.extxyz \
     --method sampled --pairs 4 --all-frames --output water.jsonl --resume
   enerzyme audit reports water.jsonl
   enerzyme audit reports water.jsonl --frame 2

The summary shows how many saved records have each status, the first
frame with that status and the largest available value of each metric.
Here ``rotation_Fa.sample_max`` is the largest *observed* force
difference. For a rigorous run inspect ``Fa.upper`` and ``Fa.lower``
separately. A large upper bound alone cannot establish a violation.
``--frame`` takes the original dataset index, even for a sparse selection.
Add ``--json`` to print the summary or individual record as JSON.
For ``trace``, ``roundoff`` and ``vjp`` results you can
:ref:`compare saved errors with new budgets <saved-error-budget>`.

The reader checks record checksums, request identity and increasing
indices for per-frame files. It can summarize an interrupted run up to
its last complete line if the file ends cleanly there. Check the number
of records and the indices against your selection. A summary cannot tell
whether more frames were intended. It preserves each test's scope and
gives no new confidence statement across frames.

Each completed frame is flushed as a JSON record. ``--resume`` checks the
request and completed prefix, then appends only missing rows. Checks
include model tensors, numerical options, device settings, key library
versions and input graphs. Start a new file for ``roundoff`` or ``vjp``
if an older run predates the stored-operand checks. The request now
includes that rule. Keep the same code and dataset order within a
file. A truncated last line is rejected. Keep a copy of
the file and recover only complete records before resuming. A joint risk
test loads the selected graphs together and produces a single record.

Use ``--json`` for machine-readable standard output. New files use
exclusive creation. In automation, choose the exit condition explicitly.
``--require-pass`` requires ``certified`` for static checks or for every
selected rigorous budget. ``--require-statistical-pass`` requires a
``statistical_pass`` from ``risk``. An unmet gate returns 1. Invalid or
unsupported requests return 2. Without a gate, read the result even when
the command succeeds.

Use Python
----------

.. code-block:: python

   from enerzyme import certify, certify_frames
   from enerzyme.certification import load_model

   model = load_model("schnet", init_seed=105)
   print(certify(model, gradient_consistency=True).summary())
   for report in certify_frames(model, "water.extxyz", method="sampled", pairs=8):
       print(report.metadata["frame"], report.checks["rotation_Fa"]["max"])

The Python iterator visits all frames by default. Pass ``indices=[0]``
for just the first. Use ``certify(model, graph, method="sampled")``
for a single dictionary. Numerical checks need an evaluation model
outside ``torch.inference_mode()`` so they can differentiate energy.
The report exposes ``checks``, ``assumptions``, ``evidence``,
``metadata``, ``scope`` and ``status``. Archive ``report.to_json()``
for the detailed evidence.

Investigate a discrepancy
--------------------------

Use :doc:`recipe_preset_checks` to locate common sources of error in a
named model, including order-sensitive neighbors, fixed grids and
coordinate derivatives at a cutoff.

.. toctree::
   :hidden:

   recipe_preset_checks

.. list-table::
   :header-rows: 1
   :widths: 15 36 49

   * - Method
     - Question
     - Interpretation
   * - ``response``
     - Does a stopped derivative affect the force?
     - Estimate omitted responses along a fixed branch. See :doc:`recipe_checkpoint_audit`.
   * - ``trace``
     - Which part of an FP32 calculation changes on promotion?
     - Estimate total, forward and reverse discrepancies on CPU or CUDA. See :doc:`recipe_trace`.
   * - ``vjp``
     - How large is the CPU backward error given this forward pass?
     - Bound the discrepancy against a real replay at the saved operands. See :doc:`recipe_trace`.
   * - ``sensitivity``
     - Which grid paths drive a rotation gap?
     - Estimate signed first-order contributions and measure the residual at sampled poses.
   * - ``rigorous``
     - Can every rotation of this graph meet my budget?
     - Enclose the real source with stored constants and its executed derivative. See :doc:`recipe_nonpolynomial`.
   * - ``roundoff``
     - How much does arithmetic change this pose?
     - Compare one CPU execution to its real trace. Additional bounds carry arithmetic assumptions. See :doc:`recipe_numerics`.

The following commands reuse ``water.extxyz``. The last two require the
optional :doc:`certification dependencies <../../getting_started/installation>`.
Start with one small graph. A rigorous check can take minutes per frame.

.. code-block:: bash

   enerzyme certify penne --init-seed 105 --dataset water.extxyz \
     --method response --slope-step 1e-5
   enerzyme certify equiformer_v2 --init-seed 105 --dataset water.extxyz \
     --method sensitivity --rotations 2
   enerzyme certify equiformer_v3 --init-seed 105 --dataset water.extxyz \
     --method rigorous --bits 256 --observables Fa --tolerance Fa=1e-5 \
     --output rigorous.jsonl
   enerzyme certify schnet --init-seed 105 --dataset water.extxyz \
     --method roundoff --bits 192 --elementary-units 4 \
     --adjoint-block-size 32

The interpreter checks the operations of a supported recipe, including
geometry, embedding, interactions and the energy head. New schedules
can reuse the rules, as in :ref:`verified-control`. Named adapters
cover EquiformerV2, EquiformerV3 and EFA. A named
adapter also relies on the registered mapping to the source. The report
includes its identity-pose numerical control. ``bounded`` gives an
interval without a budget. ``undetermined`` means the interval or rules
leave the question open. Use ``--search-rotations 64`` with ``rigorous``
to try to prove a violation by enclosing a specific pair of poses.
Alternatively, pass ``--witness pair.json`` with two real 3 by 3 arrays.
The first two rows of each must be independent. The interpreter normalizes
the first, takes its normalized cross product with the second, and
completes a right-handed frame. These rows specify an exact rotation
even when the supplied numbers were rounded. The third row only keeps
the conventional matrix shape. The replay computes fresh intervals.
``unsupported`` means a required rule, branch or layout is unavailable.

If a measured rotation already appears to break a budget, add
``--witness-only`` to either of these two requests. The interpreter
encloses the selected poses and skips propagation over all rotations.
A verified violation is decisive on this graph. The other possible
outcomes are ``undetermined`` and ``unsupported``. No upper bound on
the diameter was computed, so ``checks.Fa.upper`` is null. Even a
very small difference cannot earn a pass. Omit ``--witness-only``
to ask the more expensive question. See :ref:`verified-control`
for a complete example starting with the observed rotation.

Try a new rotation budget without another proof run.

.. code-block:: bash

   enerzyme audit reports rigorous.jsonl --rotation-budget Fa=1e-6
   enerzyme audit reports rigorous.jsonl --frame 0 --rotation-budget Fa=1e-6

In Python use ``report.compare_rotations({"Fa": 1.e-6})`` or
``summarize_reports("rigorous.jsonl", rotation_budget={"Fa": 1.e-6})``.
Read the new ``orbit`` result separately from the original status.
For a saved bracket :math:`L\le D\le U` on the rotation diameter,
:math:`U\le b` certifies the budget :math:`b`. Only :math:`L>b`
proves a violation. Without a witness, :math:`L=0`. A missing proof
on an unsupported frame stays unavailable. This operation only applies
to ``rigorous`` reports. A different event in a statistical risk check
requires fresh evidence.

Can a replacement meet both limits?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Suppose you want smaller rotation errors while keeping predictions close
to a trained reference. Use the **reference** model's rigorous report.
Add a worst-case same-pose change budget for each requested field.

.. code-block:: bash

   enerzyme audit reports rigorous.jsonl \
     --rotation-budget Fa=1e-6 --change-budget Fa=1e-5

In Python, use
``report.compare_rotations({"Fa": 1.e-6}, change_budget={"Fa": 1.e-5})``.
For a file, use the same ``change_budget`` with ``summarize_reports``.
The ``orbit`` entry describes the original model. The ``replacement``
entry tests two requirements on **any** proposed replacement.

Write :math:`f(R)` and :math:`g(R)` for the two models' predictions at
pose :math:`R`. Pull forces back to the original coordinates. Let
:math:`D_f,D_g` be their respective diameters over rotations, and
:math:`C=\sup_R\|g(R)-f(R)\|`. Use absolute energy differences or the
Frobenius norm over all force components. Applying the triangle inequality
at the two ends of each pair gives

.. math::

   L\le D_f\le D_g+2C.

If the diameter target is :math:`D_g\le r`, the worst change must be at
least :math:`\max(0,(L-r)/2)` (``change_lower``). If :math:`C\le c`,
the diameter must be at least :math:`\max(0,L-2c)` (``diameter_lower``).
For example, a proved lower endpoint of 0.5 and a diameter target of
0.01 require a change of at least 0.245 at some pose. A uniform change
budget of 0.1 is incompatible.

Only :math:`L>r+2c` gives ``incompatible``. The comparison uses the
exact values of the stored numbers. Displayed lower bounds round down.
``undetermined`` leaves feasibility open, including when the witness is
absent. The example water command above did not search for a witness.
Use ``--search-rotations`` on a new run to obtain one. The test says
nothing about a change at just the input pose or an allowed failure
probability. See :doc:`recipe_checkpoint_audit` for a trained example.

Reading arithmetic comparisons
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The roundoff example assumes a budget of four elementary-function units.
It separates the observed gap, a conditional bound on the complete
calculation and a backward bound given the saved forward values. The
last one tracks directions within groups of up to 32 channels. It
assumes the exact values saved in this run. The optional bound cannot
decide whether those values are sufficiently accurate in a different
run. These methods leave compiled CUDA arithmetic and
continuity through neighbor switches open.

To measure the effect of changing devices, keep the reference on CPU.
On a machine with CUDA, try

.. code-block:: bash

   enerzyme certify schnet --init-seed 105 --dataset water.extxyz \
     --method roundoff --dtype float32 --compare-device cuda --compare-repeats 5

Use ``--compare-device cpu`` for a repeatability check without a GPU.
Read the maximum gap against the real CPU trace first. Compare the gap
against the actual CPU output and the change since the first repeat.
For example, identical repeats can still have a large error against the
real trace. These numbers describe the recorded executions only.

Detailed methods
----------------

Use the first group to locate a cause and the second to study a
particular numerical assumption. A local bound, a rotation sample and a
head-to-head comparison on held-out labels answer different questions.

.. toctree::
   :maxdepth: 1
   :caption: Source and execution diagnostics

   recipe_symmetry
   recipe_preservation
   recipe_trace
   recipe_precision_report
   recipe_rotation_selection
   recipe_checkpoint_audit

.. toctree::
   :maxdepth: 1
   :caption: Numerical assumptions and bounds

   recipe_numerics
   recipe_spherical_bounds
   recipe_wigner_bounds
   recipe_nonpolynomial
