Read a precision report
========================

Start with a force tolerance in the model's output units. Decide separately
how much a rotation may change the result and how much changing the
execution policy may move it away from a reference. Both tests use the
norm over **all atoms and components**. A per-component MAE has a
different scale.

For a command-line walkthrough using bundled data see
:doc:`recipe_certification`. To compare policies under a joint risk
budget, follow :doc:`recipe_rotation_selection`.

Compare a model with a reference
--------------------------------

Use a built potential in evaluation mode. This interface also works
with a named model. Supply one fixed graph with ``Ra``, ``Za`` and
the edge indices required by the model. Optional fields are ``N``,
``batch_seg``, Cartesian image ``offsets`` and scalar ``Q`` and ``S``.
Leave gradients enabled. A trained checkpoint and its resolved layer
configuration must agree. For a small example, create the model
with a fixed seed and let Enerzyme build a graph with all pairs.

.. code-block:: python

   import torch
   from copy import deepcopy
   from enerzyme.certification import load_model, molecular_graph
   from enerzyme.models.mp.recipe import format_precision_report, measure_precision

   data = molecular_graph({"Za": [1, 1], "Ra": [[0., 0., 0.], [0.74, 0., 0.]]})
   reference = load_model("schnet", init_seed=105, dtype=torch.float64).eval()
   candidate = deepcopy(reference).float().eval()
   report = measure_precision(
       candidate, data, reference=reference, pairs=256, seed=2718,
       thresholds={"rotation_Fa": 1.e-4, "change_Fa": 1.e-4},
       confidence=0.95, elementary_units=4,
   )
   print(format_precision_report(report))

Move the candidate to CUDA before the call to exercise a GPU. To test
mixed precision, supply ``autocast_dtype=torch.float16`` with FP32
parameters. The reference runs outside autocast. Omit ``reference``
and the ``change_Fa`` threshold to check rotations alone.

Separate arithmetic from prediction changes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The reference may have different weights, tables or input precision.
To isolate the arithmetic on the candidate's own rounded operands,
repeat the calculation in FP64 as in :doc:`recipe_trace`.

.. code-block:: python

   split = measure_precision(
       candidate, data, pairs=64, seed=1531, fp64_mode="trace",
       thresholds={"fp64_Fa": 1.e-4, "fp64_forward_Fa": 1.e-4,
                   "fp64_reverse_Fa": 1.e-4},
   )
   print(format_precision_report(split))

Each ``fp64_`` entry compares the **first** pose of a random pair
with its control. A forward or reverse threshold requests both parts.
To inspect them without thresholds, pass ``split_vjp=True``.
With ``fp64_mode="eager_trace"``, the ``fp64_dispatch_E`` and
``fp64_dispatch_Fa`` entries also measure a change of kernels.
With ``compare_fp64=True`` alone, the default is a promoted model.
This may leave explicit FP32 reductions in place. The gap against
that model answers a different question from the gap against a
promoted trace.

Read three kinds of results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Worst-case analysis.** ``roundoff`` checks the candidate on the
  original input against the real trace with the same stored inputs.
  A ``conditional`` result relies on the stated CPU arithmetic model.
  The example's budget of four elementary units is a hypothesis.
  ``unknown`` gives a reason, for example a possible interval overflow
  or a GPU execution without a rounding contract. Without
  ``elementary_units`` the status is ``not_requested``. The optional
  ``python-flint`` package is needed only for the interval analysis
  in this Python interface. See :doc:`recipe_numerics`.
* **Statistical limits.** ``probability`` gives upper confidence limits
  on how often a new random pair exceeds an observed maximum or a
  threshold chosen before the run. Read the confidence level and number
  of simultaneous claims. The probability concerns orientations for
  this fixed graph and execution setting.
* **Device measurements.** ``observed`` gives the median, empirical
  95th percentile, maximum, zero-based index of the worst sampled pair
  and, when requested, threshold exceedances. The model and reference
  use the same physical orientations. A large ``change_Fa`` is possible
  even with a small ``rotation_Fa``.

Report failures and unknowns alongside successful checks. A measured
violation can reject a policy for a given absolute budget. A zero
exceedance count still allows violations on other inputs or poses.

Reproduce a report from the checkout
-------------------------------------

The following commands use the optional interval dependencies and
the fixtures in :doc:`recipe_nonpolynomial` and
:doc:`recipe_checkpoint_audit`. Output is JSON Lines by default.
Add ``--format text`` for a summary.

.. code-block:: bash

   python -m scripts.rotation_orbit.report efa --directions 26 --residual 0.01 \
       --orbit --pairs 128 --force-threshold 2e-5 --change-threshold 2e-5 --format text
   python -m scripts.rotation_orbit.report v2 --grid-rotations 64 \
       --grid-resolution 16 17 --pairs 0
   python -m scripts.rotation_orbit.report v3 --ethanol ethanol.pt model.pt \
       --validation 0 --device cuda --pairs 256 --seed 2718 \
       --force-threshold 3.716913867916932e-6 --change-threshold 3.716913867916932e-6 \
       --elementary-units 4 --format text

Here ``--orbit`` requests an independent uniform rotation bound on
the **reference** in real arithmetic using its CPU FP64 constants.
``real_orbit.value`` and ``real_orbit.jacobian`` cover the energy
and force differences on fixed smooth branches. Device rounding
and coordinate casts lie outside this proof. In particular the
pointwise ``roundoff`` entry cannot be added to this bound to claim
a whole-orbit device guarantee.

Decide a force tolerance for the reference
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To check the real program alone, set ``--pairs 0`` and use
``--orbit``. An optional witness file supplies two rotation seeds.
The program reads only ``force_search.poses`` from a single JSON
record and encloses the difference again for the current reference,
including any change of the tables or the geometry.

.. code-block:: bash

   python -m scripts.rotation_orbit.orientation v3 --ethanol ethanol.pt model.pt \
       --batch-size 4 > poses.json
   python -m scripts.rotation_orbit.report v3 --ethanol ethanol.pt model.pt \
       --orbit --pairs 0 --bits 256 --witness poses.json \
       --force-threshold 3.716913867916932e-7 --format text

Repeat the last command with ``--rebuild``. The threshold here is
:math:`10^{-5}` kcal/mol/Å. Let :math:`L` be the lower endpoint at the
replayed pair, or zero without a replay, and let :math:`U` be the upper
bound over all rotations. Read ``real_orbit.force_budget`` as follows.

* ``certified`` means :math:`U\le\tau`. Every covered pair satisfies
  the tolerance. The rebuilt tables pass on validation frame zero.
* ``violated`` means :math:`L>\tau`. One verified pair suffices to
  reject the stored tables on the same frame.
* ``undetermined`` means :math:`L\le\tau<U`. A large upper bound
  alone leaves the question open.

When both analyses are enabled, ``--force-threshold`` also counts
candidate device exceedances, separately. The reference decision says
nothing about device roundoff or the change from replacing the tables.
See :ref:`grid-output-bounds` for attribution of the upper bound.

Compare device policies
~~~~~~~~~~~~~~~~~~~~~~~~

For the development ethanol checkpoint, multiply model units by
the recorded ``scale`` of about 26.90404 to obtain kcal/mol for
energy differences or kcal/mol/Å for forces. The CUDA command above
tests a force threshold of :math:`10^{-4}` kcal/mol/Å. Repeat with
``--dtype float64`` and separately with ``--autocast``.

.. list-table:: V100, one trained ethanol frame, 256 pairs per run, kcal/mol/Å
   :header-rows: 1

   * - Execution
     - Max rotation difference
     - Rotation exceedances
     - Max change from CPU FP64
     - Change exceedances
   * - FP64
     - 1.41e-5 / 1.41e-5
     - 0 / 0
     - 5.73e-13 / 5.68e-13
     - 0 / 0
   * - FP32
     - 4.62e-4 / 4.52e-4
     - 249 / 250
     - 3.09e-4 / 3.09e-4
     - 246 / 242
   * - FP16 autocast
     - 0.323 / 0.324
     - 256 / 256
     - 0.231 / 0.251
     - 256 / 256

The two columns of numbers in each cell show two runs with the same
256 pairs. Deterministic algorithms were disabled. The variation between
runs is a reason to record the execution policy. Do not pool these runs
as 512 independent pairs. Under the sampling assumptions below, each
FP64 run gives a 1.853% upper confidence limit on exceedance
probability for each of the two thresholds at 95% simultaneous
confidence within that report. Changing the number of metrics,
precision, device, batching or geometry requires a fresh assessment.

What the confidence limit means
---------------------------------

Draw independent pairs :math:`(Q_i,Q'_i)` of Haar rotations. Rotate
positions and Cartesian offsets together before casting inputs to the
execution format. With column vectors define
:math:`G(Q)=Q^\top F(QR)`. Each pair contributes one sample per metric,

.. math::

   X_i^{\rm rot} &= \|G(Q_i)-G(Q'_i)\|_F,\\
   X_i^{\rm change} &= \|G(Q_i)-G_{\rm ref}(Q_i)\|_F .

Energy uses absolute differences. For :math:`n` pairs and :math:`k`
exceedances of a fixed threshold, the one-sided Clopper–Pearson
limit :math:`p_U` solves

.. math::

   \sum_{j=0}^k \binom nj p_U^j(1-p_U)^{n-j}=\alpha
   \quad (k<n),\qquad p_U=1\quad(k=n).

At :math:`k=0` this gives :math:`1-\alpha^{1/n}`. The same expression
bounds the probability of exceeding the sample maximum by the
order-statistic argument. If more than :math:`p` of the distribution
lies above the maximum, all samples fell below the corresponding
quantile, an event of probability at most :math:`(1-p)^n`.
The report sets :math:`\alpha=(1-C)/m` for confidence :math:`C` and
:math:`m` claims, counting a maximum per metric and each supplied
threshold. The union bound permits dependence between metrics.

The sampling law assumes independent trials with the same distribution.
Pseudorandom rotations approximate the ideal law. Random rounding or
independence of individual GPU operations is unnecessary. A sweep over
many policies, repeated stopping checks, thresholds chosen from the
observed values or a trajectory with correlated frames needs its own
statistical treatment.

Trace the discrepancy back to the grid
---------------------------------------

For an inline recipe supported by ``compile_rotation_bounds``, use a
CPU FP64 evaluation model and a proper right-acting rotation ``q``.
Pass a stack of rotations to reuse the original evaluation.

.. code-block:: python

   from enerzyme.models.mp.recipe import measure_grid_response

   row = measure_grid_response(model, data, q, resolution=(16, 17))
   print(row["predicted"], row["observed"], row["residual"])
   for path, site in row["sites"].items():
       print(path, site["signed_E"], site["Fa"])

The compiler identifies each closed spherical sampling path.
Use a reference grid rebuilt in FP64, at the original resolution by
default. The experiment mixes the **outputs** of two grid paths,
including their nonlinearities, even if the sample counts differ,

.. math::

   z_i(t_i)=(1-t_i)P_i^* f_i(S_i^*x)+t_i P_i f_i(S_i x).

Stacking the sample rows and concatenating the scaled projection
columns implements this expression on the original graph. Repeated
calls of one block share the same :math:`t_i`. Evaluate the signed
coefficients at all :math:`t_i=0` by reverse differentiation,

.. math::

   a_i=\partial_{t_i}E,\qquad b_i=-\partial_R a_i.

Use the same rotation for every site and pull back the force
coefficients before subtraction. If :math:`\Delta` denotes this
difference, predict :math:`\Delta F^*+\sum_i\Delta b_i`.
``predicted`` takes the norm after summation. ``separate_sum``
sums the norms, ``observed`` uses the live unmodified model, and
``residual`` measures the norm of the vector prediction error.
The linearization holds detached values fixed in AD. The replay
residual includes higher orders, movement of detached values and
floating-point effects. It is a sampled diagnostic.

On the 50 trained validation frames with 16 rotations per frame, the
largest force residual was :math:`3.13\,10^{-12}` kcal/mol/Å using
same-resolution FP64 reference grids. In the initialized V2 example
with a :math:`16\times17` reference grid the median relative force
residual was 0.0903% across 64 rotations. Both numbers are specific
to the tested paths. The independent uniform method for shared
directional phases is described in :doc:`recipe_nonpolynomial`.
