Audit a trained potential
=========================

A small development run answers three different questions. How close are
the predictions to the labels? How much can rotating these same atoms
change a prediction in real arithmetic? What changes when a device
executes the model? Keep the weights, geometry, units and atom order
fixed across the last two comparisons.

For a model you already trained, start with :doc:`recipe_certification`.
This page gives the study design and source-checkout reproduction steps.

Prepare a development checkpoint
--------------------------------

Start in the checkout with the development dependencies and
``python-flint`` installed. Extract ``rmd17.tar.bz2`` from the
`rMD17 dataset <https://archive.materialscloud.org/record/2020.82>`_.
The script verifies the SHA-256 digests of the ethanol archive member
and both split-01 index files. It checks the official test indices for
overlap. All selected structures come from the 1,000 training indices.
A NumPy permutation with seed 105 supplies the first 250 structures for
fitting and the last 50 for validation. The other 700 are unused.

.. code-block:: bash

   python -m scripts.rotation_orbit.ethanol prepare /path/to/rmd17 ethanol.pt > split.json
   python -m scripts.rotation_orbit.ethanol train ethanol.pt model.pt > training.jsonl

The checkpoint contains parameters, buffers, normalization constants
and hashes of the recipe and data pack. Keep the two files together.
This experiment narrows ``recipe_equiformer_v3.yaml`` to 16 channels,
retains two blocks and uses all 72 directed non-self edges of each
ethanol molecule. Coincident atoms and distances of 5 Å or more stop
the run. Initialization uses FP32, followed by CPU FP64 training.
The stored grid coefficients retain their initialization precision.

For :math:`n` training structures of :math:`A=9` atoms, define

.. math::

   \mu=\frac1n\sum_s E_s,\qquad
   \sigma=\sqrt{\frac{1}{3An}\sum_{s,i,k} F_{sik}^2} .

Coordinates are numerical values in Å. Energies use kcal/mol and
forces use kcal/mol/Å. With the length unit fixed to one Å, the
dimensionless targets are :math:`e_s=(E_s-\mu)/\sigma` and
:math:`f_s=F_s/\sigma`. For a batch :math:`B`, use

.. math::

   \widehat f_s=-\mathrm{AD}_{R_s}\widehat e_s,\qquad
   L_F=\frac{\sum_{s\in B}\|\widehat f_s-f_s\|_F^2}{3A|B|},\qquad
   L_E=\frac{\sum_{s\in B}(\widehat e_s-e_s)^2}{|B|},\qquad
   L=L_F+0.05 L_E .

Here AD follows the executed coordinate derivative, including the
detached maximum in attention. Adam runs for 1,000 steps, with batch
size four, gradient norm clipping at ten and cosine decay from 0.002
to 0.0001. The final weights are used without validation selection.
One run gave validation MAEs of 0.629 kcal/mol per molecule and
1.327 kcal/mol/Å per force component. This short fit exercises trained
derivatives. Reserve the official test set for a separate evaluation.

Repeat the fit with EquiformerV2
--------------------------------

Reuse the same prepared structures and normalization. Select the
two-block V2 recipe during both training and analysis. The checkpoint
loader verifies the family and configuration hash.

.. code-block:: bash

   python -m scripts.rotation_orbit.ethanol train ethanol.pt v2.pt --recipe v2
   python -m scripts.rotation_orbit.trained ethanol.pt --recipe v2 --checkpoint v2.pt --validation 0
   python -m scripts.rotation_orbit.trained ethanol.pt --recipe v2 --checkpoint v2.pt --validation 0 --table fp64
   python -m scripts.rotation_orbit.trained ethanol.pt --recipe v2 --checkpoint v2.pt --validation 0 \
     --table fp64 --quadrature-order 11

The last two commands keep the learned parameters fixed. Compare the
stored grid with the same size rebuilt in FP64, then with a finer
grid. The minimum quadrature order here changes the V2 sampling
dimensions from :math:`6\times7` to :math:`12\times12`. Read
``real_bound.Fa`` for the uniform rotation bound and
``identity_change.Fa`` for the measured change from the stored model
on the input orientation. Both are in kcal/mol/Å. A more accurate
integration can change the predictions of a trained network.

.. _v2-sampling-control:

Separate local and global sampling in V2
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the development dependencies and the pinned upstream fixture in
the checkout. The first command tests a single channel through degree
two without data or weights. The second tests the fitted checkpoint.

.. code-block:: bash

   python -m scripts.audits.check_equiformer_v2_grid
   python -m scripts.audits.check_equiformer_v2_grid --ethanol ethanol.pt v2.pt --validation 0 17 31 37

The first check rotates coefficients by a fixed matrix :math:`D`.
For the sampled activation :math:`a` it prints
:math:`\|a(Dx)-Da(x)\|_2`. It repeats the check for
:math:`\nabla_x(\|a(x)\|_2^2/2)`. The input scalar branch stays fixed.
On the default grid the two defects are about 0.00168 and 0.00453
in both implementations. The first number measures equivariance of
features, the second measures the effect on a gradient.

The second check compares the recipe, the native model and two
`upstream transformer blocks <https://github.com/atomicarchitects/equiformer_v2/blob/d5ad4be729b5/nets/equiformer_v2/transformer_block.py#L454>`_
substituted into the native model. All three share weights, embedding,
differentiable edge rotations and the energy-gradient convention.
The publisher's OC20 model has a
`separate force head <https://github.com/atomicarchitects/equiformer_v2/blob/d5ad4be729b5/nets/equiformer_v2/equiformer_v2_oc20.py#L459-L465>`_.
The comparison gives no error estimate for that head or its weights.

Here is one 16-channel fit with validation MAEs of 0.597 kcal/mol per
molecule and 1.346 kcal/mol/Å per force component. To reproduce the
table, pass all 50 validation offsets (0 through 49). Each row uses
the same 64 rotations per structure, with forces rotated back before
comparison. The middle column gives the median over structures of the
largest change from the original orientation. The last column gives
the largest change from the stored recipe **at matching poses**,
including the input orientation. Both use the full nine-atom force
norm in kcal/mol/Å. These are sample statistics.

.. list-table::
   :header-rows: 1

   * - Control
     - Rotation
     - Prediction change
   * - Stored recipe
     - 0.2944
     - 0
   * - Upstream blocks, default grids
     - 0.2944
     - < 1.6e-13
   * - Upstream blocks, local attention grid 12 × 12
     - 0.2936
     - 0.0706
   * - Upstream blocks, global feedforward grid 12 × 12
     - 0.00990
     - 0.3845
   * - Upstream blocks, both grids 12 × 12
     - 0.00590
     - 0.3991
   * - Recipe, rebuild same grids in FP64
     - 0.2945
     - 8.68e-5
   * - Recipe, rebuild both at 24 × 24 in FP64
     - 6.90e-7
     - 0.3914

For these weights, the main effect comes from sampling the global
nonlinearity. A tighter rotation tolerance and a tighter prediction
change tolerance can conflict. Set both before selecting a policy.

Take the fitted model into the installed commands
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The stock YAML uses a wider network than the experiment. Export its
16-channel config and the 50 validation structures to a new directory.
The exporter reloads the actual checkpoint through the public loader
and compares every parameter and evaluation buffer. Keep the original
checkpoint. The exported directory only contains text files.

.. code-block:: bash

   python -m scripts.rotation_orbit.ethanol export ethanol.pt audit-v2 --recipe v2 --checkpoint v2.pt
   enerzyme certify audit-v2/model.yaml --checkpoint v2.pt --dataset audit-v2/validation.jsonl \
     --method sampled --pairs 4 --seed 812

For V3 use ``--recipe v3 --checkpoint model.pt`` and a fresh output
directory. See ``metadata.json`` for the data indices and scale.
The installed commands return **model units**. For this standardized
fit, multiply energy and force **differences** by
:math:`\sigma\simeq26.904` to get kcal/mol and kcal/mol/Å respectively.
Divide physical tolerances by the same number before passing them in.
The energy mean cancels in a difference.

First try keeping rotation errors and prediction changes below
0.001 in each physical unit. A cheap :doc:`budget check <recipe_rotation_selection>`
can detect conflicts using only the trained source model.

.. code-block:: bash

   enerzyme precision audit-v2/model.yaml --checkpoint v2.pt \
     --dataset audit-v2/validation.jsonl --check-budgets --all-frames \
     --frame-sampling uniform --pairs 128 --seed 145708839 --confidence 0.9916666666666667 \
     --tolerance E=3.716913867916932e-5 --tolerance Fa=3.716913867916932e-5 \
     --output v2-budgets.json

The change budgets default to the corresponding rotation limits. On
our fit this command exited with status 1 (``statistical_conflict``).
All 128 pairs were separated. The estimated lower confidence limit on
the joint failure probability of any fixed replacement was 71.3%,
above the default 5% target. The confidence level allocates 5% error
across three budget choices on two devices. This concerns a uniform
draw from these 50 frames. Only the source weights and poses enter the
calculation. Use fresh trials for a new experiment.

For example, try two higher integration orders on frames 0 and 1.
Keep frames 2 through 4 for validation only. Here we deliberately
allow the prediction to move by about 0.19 kcal/mol and 1 kcal/mol/Å
to illustrate the trade-off. Both rotation limits are about 0.001 in
their respective physical units. Choose the limits for your application
before looking at validation results.

.. code-block:: bash

   enerzyme precision audit-v2/model.yaml --checkpoint v2.pt \
     --dataset audit-v2/validation.jsonl --frames 0 1 --holdout-frames 2 3 4 \
     --tolerance E=3.7e-5 --tolerance Fa=3.7e-5 --change-tolerance E=0.007 --change-tolerance Fa=0.037 \
     --quadrature-order 17 --quadrature-order 23 --no-downcast --frame-sampling uniform \
     --output v2-policy.json

An unsuccessful search exits with status 1. Read the reasons in
``v2-policy.json`` and keep the original weights. If a policy passes,
reload it and draw fresh pairs on the larger validation set.

.. code-block:: bash

   enerzyme certify audit-v2/model.yaml --checkpoint v2.pt --dataset audit-v2/validation.jsonl \
     --method risk --all-frames --joint-frames --frame-sampling uniform --seed 812 \
     --precision-policy v2-policy.json --tolerance E=3.7e-5 --tolerance Fa=3.7e-5 \
     --change-tolerance E=0.007 --change-tolerance Fa=0.037 --require-statistical-pass \
     --output v2-repeat.jsonl

This tests mean risk over a uniform draw from the supplied frames.
Some frames can remain unvisited. Omit ``--frame-sampling uniform``
to check every frame for every pair. A new grid can also change
agreement with reference labels. Evaluate that separately before use.

Check one frame against every rotation
---------------------------------------

The trained V2 example also supports a slower, fixed-graph calculation.
Install the certification extra, use the CPU and keep the same validation
file. This command tests a force budget of 0.001 kcal/mol/Å, divided
by the training scale of 26.90404. The Frobenius norm covers all atoms.

.. code-block:: bash

   enerzyme certify audit-v2/model.yaml --checkpoint v2.pt --dataset audit-v2/validation.jsonl \
     --method rigorous --frames 0 --bits 256 --observables Fa --search-rotations 128 \
     --tolerance Fa=3.716913867916932e-5 --output original-bound.jsonl

If the previous search selected a policy, repeat the calculation on
that policy with a fresh output path.

.. code-block:: bash

   enerzyme certify audit-v2/model.yaml --checkpoint v2.pt --dataset audit-v2/validation.jsonl \
     --method rigorous --frames 0 --bits 256 --observables Fa --search-rotations 128 \
     --tolerance Fa=3.716913867916932e-5 --precision-policy v2-policy.json --output policy-bound.jsonl

Multiply ``checks.Fa.lower`` and ``checks.Fa.upper`` by the training
scale to recover kcal/mol/Å. The 128 trials help find a violating pair.
The upper bound follows from interval propagation over all proper rotations
of this one frame. It describes the real function with the stored weights
and tables. See :doc:`recipe_grid_bounds` for its assumptions.

On our fit, the original model gave a verified difference of about
0.562 on frame zero, well above the budget. The policy using an integration
order of 17 (18 by 18 points) passed the sampled check. Its verified
interval, rounded outwards, was :math:`[1.164\,10^{-4}, 32.19]`, so the all-rotation result
was ``undetermined``. Using the interpolation bound reduced the upper
endpoint from 305.77 without changing a single prediction. Changing
the grid itself moved the force by 0.14044 at the input pose. Keep
that change separate from both rotation checks.

How far can a finer grid take this example? With the same learned
parameters, FP64 tables and order 59 (60 by 60 points), all 50 fixed
validation graphs had force upper bounds below 0.001. The largest was
about :math:`6.63\times10^{-5}` kcal/mol/Å. Yet the **smallest**
measured change from the original force at the input pose was 0.0227.
Every frame would fail a change limit of 0.001. Check that first.
Our single-threaded interval runs took about 88 minutes per frame at
this resolution. This is an offline study on one fit. It gives no
bound for a new structure or for floating-point execution.

To explore the same grid on a single frame from the checkout, use
the following command. Start with the cheaper grids above.

.. code-block:: bash

   python -m scripts.rotation_orbit.trained ethanol.pt --recipe v2 --checkpoint v2.pt \
     --table fp64 --quadrature-order 59 --validation 0 --bits 256

The original rigorous report can also rule out a **uniform** change
budget without running a candidate.

.. code-block:: bash

   enerzyme audit reports original-bound.jsonl \
     --rotation-budget Fa=3.716913867916932e-5 --change-budget Fa=3.716913867916932e-5

Multiply ``replacement.maxima.change_lower.value`` under
``rotation_budget.Fa`` by the training scale when reading the JSON
summary (``--json``). On frame zero, reaching the requested rotation
diameter requires a change of at least 0.28 kcal/mol/Å at some pose.
The input pose alone need not realize that change. This conclusion
concerns the stored real model and every proper rotation on that graph.
It is independent of the statistical diagnosis above.

Compare rotations and table construction
----------------------------------------

The following controls use the V3 checkpoint. First check the initial
model and the trained checkpoint on validation offset zero. Then
expand ``--validation`` to any subset of 0 through 49.
The optional maximum-response check repeats the full propagation.

.. code-block:: bash

   python -m scripts.rotation_orbit.trained ethanol.pt --validation 0
   python -m scripts.rotation_orbit.trained ethanol.pt --checkpoint model.pt --validation 0 --max-response
   python -m scripts.rotation_orbit.trained ethanol.pt --checkpoint model.pt --table fp64 --validation 0 1 2
   python -m scripts.rotation_orbit.validation ethanol.pt model.pt
   python -m scripts.rotation_orbit.validation ethanol.pt model.pt --mode response

``stored`` uses the original grid coefficients. ``fp64`` rebuilds the
local and global spherical transforms in FP64. This changes the stored
function slightly. In a lower-precision execution the rebuilt tables
are converted to the chosen working format before the forward pass.

For any two proper rotations :math:`Q_1,Q_2`, write
:math:`E_j=E(Q_jR)` and :math:`G_j=Q_j^\top F(Q_jR)` in column notation.
Given the propagated energy and Jacobian radii :math:`r,g`, each
pass gives a pair of bounds in physical units,

.. math::

   |E_1-E_2|\le 2\sigma r,\qquad
   \|G_1-G_2\|_F\le 2\sigma g .

``output_proof.forward`` propagates radii through all layers.
``output_proof.reverse`` weights the grid errors and the nonlinear
remainders by their effect on the readout. ``real_bound`` takes the
smaller upper bound for each observable. See :ref:`grid-output-bounds`
for the derivation and use ``output_proof.contributions`` to identify
which estimates are loose. All four fields include the scale and both
poses.

The fixed graph includes all 27 coordinate derivatives. The force
comparison uses the selected smooth branch on each side. Differentiability
on a switching surface and device roundoff are outside this statement.
``normalized_stages`` and ``normalized_response`` remain in model units.
See :doc:`recipe_wigner_bounds` and :doc:`recipe_spherical_bounds` for
the geometric assumptions.

The following results cover 50 fixed validation geometries. Each
``observed`` maximum compares the original orientation with 64 sampled
rotations in CPU FP64. The proof columns use 256-bit Arb arithmetic.
The median time on one CPU core was about 509 seconds with stored
tables and 496 seconds with rebuilt tables. These timings include the
forward and reverse estimates. The rotation probes and the optional
maximum-response pass are separate. This is an offline experiment.
The proof concerns the selected geometry. A production run does not
execute the verifier during a simulation.

.. list-table::
   :header-rows: 1

   * - Grid
     - Median energy bound
     - Median force bound
     - Largest observed energy gap
     - Largest observed force gap
   * - Stored
     - 3.96e-5
     - 0.00203
     - 3.22e-6
     - 2.22e-5
   * - Rebuilt
     - 3.77e-12
     - 1.55e-10
     - 1.57e-13
     - 1.52e-12

The forward estimates alone have median force bounds of 9.50 and
7.76e-7. The output-directed calculation gives the tighter bounds
in the table. On the stored grid, an earlier treatment of the
two inputs to a gate as independent gave a median of 0.7372.
An intermediate calculation with shared input radii took about
270 seconds per stored-grid frame and gave 0.0656. Keeping signed
perturbation directions across the gate, grid Jacobian, attention and
normalization reduced this to 0.00327 in about 389 seconds. Sharing
the Cartesian output direction between terms gives the values in
the table. This last step alone tightened the force bound by a factor
of 1.57 to 1.66 on the stored tables and 1.03 to 1.05 on the rebuilt
tables. Relative to the 270-second calculation, the stored-grid
force bound improved by a factor of 31 to 37 on matched frames.
The largest rebuilt force bound was below 1.70e-10 kcal/mol/Å.

At the original orientations, rebuilding the grids changed the predictions
by at most 6.47e-6 kcal/mol and 1.66e-5 kcal/mol/Å in CPU FP64.
The force metric here is the norm over all atoms and components.
On 19 frames the observed force change exceeds a separate preservation
budget of 1e-5 kcal/mol/Å even though the rebuilt model passes that same
tolerance for rotation on all 50 frames.

Check a pair of poses independently
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   python -m scripts.rotation_orbit.orientation v3 --ethanol ethanol.pt model.pt --batch-size 4 > poses.json
   python -m scripts.rotation_orbit.orientation v3 --ethanol ethanol.pt model.pt --replay poses.json --enclose both

At validation offset zero with the stored grids, the largest of the
64 original force differences was :math:`1.604\,10^{-5}` kcal/mol/Å.
Searching over pairs and verifying their difference in interval arithmetic
gives a lower bound of :math:`2.1431\,10^{-5}` on the orbit diameter.
Multiply the reported model units by :math:`\sigma=26.90404\ldots`
for this checkpoint. The stored-grid force bound on that frame is
0.002218 kcal/mol/Å rounded up. Of this, about 0.000770 comes from
normalization, 0.000500 from the gated product and 0.000331 from the
world-grid remainder. Normalization is the largest contribution
on every stored-grid frame. An upper estimate of a remainder term
does not identify the physical source of an observed difference.

At a tolerance of :math:`10^{-5}` kcal/mol/Å the verified pair rules out
the stored tables. Reusing the weights and rebuilding the grids yields
an upper bound of :math:`1.568\,10^{-10}` on this frame. See
:doc:`recipe_precision_report` for commands that check both decisions
using the same pose seeds.

For a different frame, pass the same ``--validation`` offset to the
search and the budget check. Here a shorter search uses 64 initial
rotations and two refinement steps. The threshold in the command is in
model units.

.. code-block:: bash

   python -m scripts.rotation_orbit.orientation v3 --ethanol ethanol.pt model.pt \
       --validation 17 --rotations 64 --steps 2 --batch-size 4 --bits 256 --enclose force > frame17.json
   python -m scripts.rotation_orbit.report v3 --ethanol ethanol.pt model.pt \
       --validation 17 --orbit --pairs 0 --bits 256 --witness frame17.json \
       --force-threshold 3.716913867916932e-7 --format text

Repeating the shorter search and interval verification on each stored
frame gave 50 separate counterexamples at :math:`10^{-5}` kcal/mol/Å.
The verified lower endpoints ranged from :math:`1.522\,10^{-5}` to
:math:`2.730\,10^{-5}` kcal/mol/Å. The two poses can both differ from
the original orientation, unlike the 64 comparisons in the table.

The ``orientation --replay`` command checks the model and validation
offset against the saved record. The ``report --witness`` command can
also evaluate those seeds on a changed reference. Neither the search
nor the local refinement estimates the probability of exceeding the
tolerance at a random rotation.

Screen the same 50 frames at lower cost
----------------------------------------

To see which frames need an expensive arithmetic check, use the
streaming estimator from :doc:`recipe_trace`. Keep the original
orientations and the FP32 model. The following example takes the
inputs from the same development split.

.. code-block:: python

   from pathlib import Path
   from statistics import median
   from enerzyme import certify_frames
   from scripts.rotation_orbit.ethanol import TRAIN, VALIDATION, batch, load

   data, model = load(Path("ethanol.pt"), Path("model.pt"))
   frames = [batch(data, [TRAIN + i])[0] for i in range(VALIDATION)]
   reports = certify_frames(
       model.float().eval(), frames, method="trace", fp64_mode="trace",
       split_vjp=True, reuse_trace=True, output="ethanol-trace.jsonl",
   )
   gaps = [data["scale"] * r.to_dict()["checks"]["Fa"]["frobenius"]
           for r in reports]
   print(median(gaps), max(gaps))  # kcal/mol/Å

On one CPU core the first report took 4.87 seconds and the median of
the remaining 49 was 0.173 seconds. The median force gap was 1.33e-4
kcal/mol/Å. Splitting at the saved forward operands gave medians of
1.25e-4 from changing the operands and 3.18e-5 from backward arithmetic.
These vectors can cancel before taking a norm.

On all 50 frames the three FP64 estimates differed from the corresponding
upper endpoints of the **observed** CPU gaps by less than 2.0e-13 kcal/mol/Å.
That independent check used real replay starting at 192 bits with a
768-bit limit, with a median cost of 28.5 seconds per frame.
Agreement on these poses gives no guarantee for a new input.
It also leaves the all-rotation question above open.

On one V100 with ``fp64_mode="eager_trace"`` the median total gap was
1.35e-4 kcal/mol/Å and the median difference between eager and traced
FP32 execution was 2.69e-5 kcal/mol/Å. This extra difference matters
when interpreting the breakdown. These are measurements of the selected
execution paths. The CPU rounding model below makes no claim about
CUDA reduction trees or elementary functions.

Check the arithmetic and the selected kernels
---------------------------------------------

.. code-block:: bash

   python -m scripts.rotation_orbit.validation ethanol.pt model.pt --mode roundoff --dtype float32 --elementary-units 4
   python -m scripts.rotation_orbit.validation ethanol.pt model.pt --mode roundoff --dtype float64 --elementary-units 4
   python -m scripts.rotation_orbit.backend --device cpu
   python -m scripts.rotation_orbit.compare ethanol.pt model.pt --device cpu
   python -m scripts.rotation_orbit.backend --device cuda
   python -m scripts.rotation_orbit.compare ethanol.pt model.pt --device cuda
   python -m scripts.rotation_orbit.compare ethanol.pt model.pt --device cuda --autocast
   python -m scripts.rotation_orbit.validation ethanol.pt model.pt --device cuda --size 12 --dtype float32 --autocast

For CPU roundoff see :doc:`recipe_numerics`. Each format has its own
reference with the same quantized inputs and operands. Multiply the
normalized error by :math:`\sigma=26.90404\ldots` to recover physical
units. On validation structure 1091 the observed force discrepancies
were 8.31e-5 kcal/mol/Å in FP32 and 2.33e-13 kcal/mol/Å in FP64.
With four elementary units, componentwise propagation in FP32 proves
a positive lower bound for the attention denominators.
It later reports ``unknown`` when the normalization pullback multiplies
a contracted adjoint by the cube of an inverse length. The admitted
range is too wide to exclude FP32 overflow. The FP64 pass completes
with a force bound of about :math:`1.30\,10^{12}` in normalized units.
This is too wide for precision selection. Both observed executions
returned finite values.

What can be bounded in the backward pass?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Start with a single validation structure. The following offline
calculation took about 22 minutes on one CPU thread. The checkpoint
and dataset are the same files as above. For a fast first look, use
the trace comparison in :doc:`recipe_trace`.

.. code-block:: python

   import torch
   from pathlib import Path
   from enerzyme import certify
   from scripts.rotation_orbit.ethanol import TRAIN, batch, load

   torch.set_num_threads(1)
   torch.use_deterministic_algorithms(True)
   dataset, model = load(Path("ethanol.pt"), Path("model.pt"))
   graph = batch(dataset, [TRAIN])[0]
   report = certify(
       model.float().eval(), graph, method="roundoff",
       bits=192, max_reference_bits=768, elementary_units=4,
       split_vjp=True, joint_block_size=32, adjoint_block_size=32,
       compare_fp64=True, fp64_mode="trace",
   )
   evidence = report.evidence
   saved = evidence["saved_forward"]
   print(evidence["observed"]["Fa"]["frobenius"])
   print(saved["reverse"]["frobenius"])
   if "transfer" in saved:
       print(saved["transfer"]["reverse"]["frobenius"])
   print(evidence["propagated"])

The columns below use Frobenius norms in model units. The observed
gap compares one CPU execution with its real replay. The reverse gap
holds the recorded forward operands fixed. The next column bounds
rounding in that reverse pass under the arithmetic assumptions of
:doc:`recipe_rounding_model`. The last column admits perturbations
through both passes. For FP64, replace ``float()`` by ``double()`` and
omit ``compare_fp64`` and ``fp64_mode``.

.. csv-table::
   :header: "Format", "Structure", "Observed gap", "Reverse gap", "Reverse bound", "Both passes"

   FP32,1091,3.09e-6,9.25e-7,2.85e-3,1.29e3
   FP32,42664,5.39e-6,1.18e-6,3.13e-3,1.75e4
   FP32,72410,5.81e-6,1.19e-6,2.77e-3,809
   FP32,2819,7.38e-6,1.72e-6,3.29e-3,2.82e4
   FP64,1091,8.66e-15,2.33e-15,3.84e-12,1.04e-11

The offsets in ``batch`` are 0, 17, 31 and 37 relative to ``TRAIN``.
Values are rounded for display. The first entry in the observed column
is the same 8.31e-5 kcal/mol/Å discrepancy after dividing by :math:`\sigma`.
On the first FP32 structure the
componentwise reverse bound alone was :math:`1.27\,10^8`. Carrying
signed directions makes it much smaller, though it still exceeds the
observed reverse gap by a factor of about 3,080. Adding the measured
forward contribution of 2.85e-6 gives the conditional total reported
under ``saved_forward.transfer.Fa``. That result depends on this
particular forward execution. The much larger last column illustrates
how much is lost when the forward operands can vary independently
within their propagated sets. These numbers do not cover another
orientation, another structure, GPU kernels or gradients of a force
loss with respect to the training weights.

Check compiler dispatch and parameter derivatives
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``compare`` aligns the native, plain recipe and optimized recipe
parameters by name. Training checks separate parameter gradients of
:math:`L_E,L_F,L`. The force-loss gradient contains the mixed derivative

.. math::

   \nabla_\theta L_F=
   \frac{2}{3A|B|}\sum_{s\in B}
   (\partial_\theta\widehat f_s)^\top(\widehat f_s-f_s).

Unused parameters have an explicit mask. The baseline is native CPU
FP64. A second comparison uses the plain recipe on the same device.
The exploratory screen counts entries with
:math:`|y-y_0|/(1+|y_0|)>10^{-4}`. It uses centered energy and forces
in physical units and gradients of the normalized objectives. The
threshold depends on this choice of scales.

``dispatch.events`` counts Python wrapper calls and returns during a
separate diagnostic execution with autograd callbacks on the profiling
thread. An accepted fusion, a declined specialization and a generic
execution have different records. Timing includes synchronization,
five warm repeats and a separately reported first call. The training
timing includes all three gradient queries and excludes optimizer updates.
The 16-channel checkpoint exercised fused radial rotation, grid product,
gate merge and attention score on a V100 in FP32. The specialized
``rotated_sum`` required 64 channels and declined this shape.

``backend`` separately tests that shape using dyadic edge coordinates
:math:`x_i`, four head weights :math:`\theta_h` and
:math:`c=(1,-2,3,-4)`. It uses a scaled permutation matrix as a
linear map. With :math:`a=9c/16`, :math:`p(x)=x^2+x^3/2` and
:math:`b=a^\top\theta` the rational reference is

.. math::

   E=b\sum_i p(x_i),\qquad F_i=-b p'(x_i),\qquad
   \nabla_\theta E=a\sum_i p(x_i),\qquad
   \nabla_\theta\frac{\|F\|^2}{2}=ab\sum_i p'(x_i)^2 .

This checks a mixed derivative even when the first derivative matches
exactly. The scalar polynomial is an arithmetic control, separate from
the molecular force field.

**Check precision on the intended workload.** In the V100 sweep over 50
frames and 16 rotations per frame, the largest stored-grid force gaps
were 2.22e-5 in FP64, 4.81e-4 in FP32 and 0.298 with FP16 autocast.
The corresponding rebuilt-grid gaps were 1.12e-12, 5.03e-4 and 0.278.
These samples include coordinate quantization, arithmetic and reduction
order. The last two formats show why a more accurate table alone may
have little effect. The autocast run uses FP32 weights, without loss
scaling. No device-independent tolerance follows from these measurements.

In the shared degree normalization, a projection can produce FP16
features while the degree weights stay in FP32. Disabling autocast
inside the norm still leaves those input types unchanged. Enerzyme
promotes both operands before squaring and contracting. This also avoids
overflowing a half-precision square such as :math:`512^2`. To isolate
the original mismatch, run this control from the checkout.

.. code-block:: python

   import runpy
   import torch
   from enerzyme.models.mp.equivariant.sph.layer_norm import EquivariantMergeLayerNorm

   source = runpy.run_path("test/fixtures/equiformer_v3_upstream/layer_norm.py")
   x = torch.randn(2, 9, 16).half()
   for layer in (EquivariantMergeLayerNorm, source["EquivariantMergeLayerNorm"]):
       module = layer(2, 16).float()
       print(module(x.float()).dtype)
       try:
           print(module(x).dtype)
       except RuntimeError as error:
           print(error)

The pinned `upstream layer <https://github.com/atomicarchitects/equiformer_v3/blob/a7300c58df683dc99cb48027d5bfd4c887486c48/experimental/models/equiformer_v3/layer_norm.py#L246-L265>`_
reproduced the mixed-input error on CPU and V100. Its
`model caller <https://github.com/atomicarchitects/equiformer_v3/blob/a7300c58df683dc99cb48027d5bfd4c887486c48/experimental/models/equiformer_v3/equiformer_v3.py#L409-L441>`_
initializes the spherical state in the position dtype, which can keep
the residual in FP32. The isolated result only applies when the layer
actually receives half-precision features.

Locate autocast sensitivity
---------------------------

Start with the controls on CUDA. The first command compares three
repeats of selected policies with the two ordinary executions. The
second evaluates every subset of eight regions on the same 12 frames
and 16 rotations. Both use FP32 parameters and FP16 autocast.

.. code-block:: bash

   export CUBLAS_WORKSPACE_CONFIG=:4096:8
   python -m scripts.rotation_orbit.precision ethanol.pt model.pt --frames --coordinate --deterministic --controls 3
   python -m scripts.rotation_orbit.precision ethanol.pt model.pt --frames --coordinate --deterministic
   python -m scripts.rotation_orbit.upstream_wigner ethanol.pt model.pt --device cuda

The three graph calls, dense readout, Wigner construction, order
projection, coordinate derivative and remaining outer scope can be
switched independently. A disabled graph region promotes its incoming
half-precision tensors to FP32. This cannot recover lost bits.
The measurement checks the number of calls at each boundary.

**The force layer runs a backward pass inside forward.** Ambient
autocast can lower the precision of that backward pass even when a
projection ran in FP32. ``ForceLayer`` disables autocast while requesting
the coordinate derivative. This preserves the dtypes recorded in
forward. The ``coordinate`` switch deliberately re-enables the old
behavior for diagnosis. In this experiment, the usual autocast
endpoint has every region except ``coordinate`` enabled.

For a subset :math:`S` the force cost :math:`C(S)` is the mean squared
norm of the rotation differences. For a training derivative it is
the mean squared component change relative to the FP32 training step.
With region set :math:`N`, :math:`n=|N|`, the reported marginal for
region :math:`i` averages over all insertion orders,

.. math::

   \phi_i=\sum_{S\subseteq N\setminus\{i\}}
        \frac{C(S\cup\{i\})-C(S)}{n\binom{n-1}{|S|}} .

These signed contributions sum to :math:`C(N)-C(\varnothing)`.
Interactions can make them negative. A share of the measured cost
is specific to this checkpoint, workload, metric and execution mode.

On one V100 the coordinate derivative alone changed the maximum force
rotation discrepancy from 0.000474 to 0.0993 kcal/mol/Å at unchanged
energies. Wigner construction alone gave 0.250. It accounted for about
56% of the increase in mean squared force discrepancy, compared with
8% for the force-loss parameter gradient. With all other regions in
autocast, protecting just the coordinate derivative changed the force
maximum from 0.2748 to 0.2750. Protecting Wigner construction as well
gave 0.1828. The force-loss parameter gradient error norm in the
same three runs was 0.00911, 0.00789 and 0.00798.

The last command checks :math:`\max_e\|W_e^\top W_e-I\|_F` on 864
identical frames against the pinned
`upstream rotation routine <https://github.com/atomicarchitects/equiformer_v3/blob/a7300c58df683dc99cb48027d5bfd4c887486c48/experimental/models/equiformer_v3/so3.py#L373-L430>`_.
Both unmasked routines went from about :math:`6\,10^{-7}` in FP32 to
roughly :math:`3\,10^{-3}` under FP16 autocast. The upstream unmasked
routine detaches its result. The test compares one forward matrix,
and makes no claim about upstream force or training errors.

Distinguish readout values from their derivatives
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   export CUBLAS_WORKSPACE_CONFIG=:4096:8
   python -m scripts.rotation_orbit.readout ethanol.pt model.pt
   python -m scripts.rotation_orbit.readout ethanol.pt model.pt --device cuda

With summed features :math:`h(R)` and affine energy
:math:`w^\top h(R)+b`, the force is :math:`-J_h^\top w`.
The ``values`` control rounds the features to FP16 and passes the
incoming derivative through unchanged. The ``feature`` control has
identical forward features but the backward cast also rounds the
incoming weight vector. Compare these to rounding just the weights
(``weight``), autocasting only the head (``amp``) and ordinary ``fp32``.

In one deterministic 50-frame batch on both CPU and V100, ``values``
preserved the FP32 forces exactly. The other three interventions gave
identical forces to one another on each device. On V100 the maximum
rotation difference over 16 rotations moved from 0.000488 to 0.000501
kcal/mol/Å. Yet 585 of 1350 force components and 39 of 129121 force-loss
gradient components changed by more than :math:`10^{-4}(1+|x_{\rm FP32}|)`.
The force-loss gradients of ``amp`` and ``weight`` differed only on the
readout weight itself (norm :math:`4.29\,10^{-6}`). Check changes from
the reference execution as well as the rotation differences.

Check stochastic symmetry separately
-------------------------------------

.. code-block:: bash

   python -m scripts.rotation_orbit.masks ethanol.pt

This control uses two separately initialized recipes on the first
validation frame. With permutation :math:`P` of the mask domain and
dropout :math:`D_m(x)=m\odot x/(1-p)`, the samplewise relation is
:math:`D_{Pm}(Px)=P D_m(x)`. The windowed recipe uses node rows.
AlphaNet uses the induced permutation of directed edges. Reusing the
same seed preserves array positions and can change the masks assigned
to individual atoms. The command compares transported masks, same and
different seeds, and evaluation mode. Independent exchangeable masks
give a distributional statement under the corresponding permutation.
