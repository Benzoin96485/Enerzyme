Check the training loss and its derivatives
===========================================

A correct energy prediction can coexist with an unusable force gradient.
Start by checking which predictions and labels enter the objective.
If the graph stays fixed but forces change abruptly, go to
:ref:`scalar-cusp-check`. For a changing graph, measure
:ref:`neighbor changes <assessment-contacts>`.

.. _recipe-energy-objective:

Test a force loss before a training run
-----------------------------------------

Leave ``--test-mode`` off for training. It selects the prediction
branches of ``test_only`` and ``test_exclude`` layers, which can change
the loss. If an older training report has ``model.test_mode`` set to
``true``, rerun the assessment without this flag before comparing.

When passing a live Python module, register shared layers and parameters
directly. A copied hook or weak reference can still update the original
model. A parameter hook that freezes selected element rows can disappear
on copy, so a training check could report a gradient on a frozen row.
Measurements reject module hooks and direct weak references to model
state. Training probes also reject parameter gradient hooks and mixed
train/eval settings. Keep a fixed normalization rule in the layer if
reapplying ``train()`` would otherwise change it. Custom modules must
keep their state in the module tree. An arbitrary Python closure can
still refer to external state.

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
nonzero gradient. It releases saved tensors on the last requested
derivative. Its peak memory can still exceed that of a single
backward on the combined loss. For example, freezing all but the energy bias in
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
