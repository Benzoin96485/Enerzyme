Measure force consistency and floating-point error
===================================================

A rotated force, an energy derivative and a floating-point result answer
different questions. A force can transform as a vector even if its
implementation drops a coordinate derivative. Conversely, an exactly
differentiated energy can depend on orientation. Start with
:doc:`recipe_symmetry` for the source contracts. The two diagnostics below
leave those verdicts unchanged.
For working ``enerzyme certify`` commands and the optional dependencies
see :doc:`recipe_certification`. For an FP32 example with all inputs,
start with :doc:`recipe_trace`. The full conditional arithmetic model
and the difference between a measured and a propagated error are in
:doc:`recipe_rounding_model`.

Replay a missing coordinate derivative
---------------------------------------

Use one isolated molecule in eager CPU FP64 evaluation with gradients
enabled. The model must return one scalar energy and its coordinate force.
For a supported model whose derivative contract is conditional, try

.. code-block:: python

   import torch
   from enerzyme.models.mp.recipe import measure_force_response

   result = measure_force_response(model, data, direction=torch.randn_like(data["Ra"]))
   print(result["force_gap"], result["slope"])
   for site in result["sites"]:
       print(site["kind"], site["force_term"], site["product_envelope"])

The two high-level commands (``assess`` and ``certify --method response``)
use vector–Jacobian products only. Use ``jacobians=False`` for the same
fast path in Python. With the default ``jacobians=True`` the low-level
function also forms the per-site norms for ``product_envelope``. These
require additional coordinate sweeps and are optional for measuring
the actual correction.

The diagnostic checks that the instrumented energy and force equal the
ordinary outputs. It also checks the partial derivative against the
returned force. The force with the measured response restored is
``executed + correction``, in the model's force units. The optional
slope compares both negative force projections along the unit direction
:math:`u` to
:math:`[E(R+hu)-E(R-hu)]/(2h)`. Check the one-sided slopes too.

.. math::

   s_- = \frac{E(R)-E(R-hu)}{h},\qquad
   s_+ = \frac{E(R+hu)-E(R)}{h}.

The centered estimate is their mean. A common shift in both displaced
energies cancels from that mean. It moves the two slopes in opposite
directions. For smooth energies the difference :math:`s_+-s_-` usually
shrinks linearly with :math:`h`. If it grows, compare several steps,
check the precision of the energy subtraction and inspect changes of
frame or neighbor list. A single direction cannot certify all coordinates.

How several stopped derivatives compose
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Order the stopped quantities as :math:`z_i=f_i(R,z_{<i})` and write the
resulting energy as :math:`H(R,z)`. Treat each stop as an independent
variable. Start with :math:`b_i=\partial_{z_i} H` and visit sites in
reverse order. At site :math:`i` apply

.. math::

   \Delta F_i=-(\partial_R f_i)^\mathsf{T}b_i,\qquad
   b_j\gets b_j+(\partial_{z_j}f_i)^\mathsf{T}b_i\quad(j<i).

The second update includes paths through multiple stops. Induction on
the reverse schedule gives the missing force
:math:`\Delta F=\sum_i\Delta F_i` on a smooth branch. Each local
coordinate Jacobian holds previous stops fixed. Its columns are obtained
by differentiating the coordinate pullback with respect to its cotangent.
Cauchy–Schwarz gives

.. math::

   \|\Delta F\|_2\le
   \sum_i\|\partial_R f_i\|_{\mathrm F}\,\|b_i\|_2 .

``product_envelope`` evaluates this expression using measured Jacobians
and measured or bounded cotangents. It can exceed the norm of the summed
correction because directions cancel. These FP64 measurements lack
outward rounding and apply only at the inspected point.

**Attention.** For probabilities :math:`a`, detached maximum :math:`m`,
shifted mass :math:`D` and additive stabilizer :math:`\epsilon>0`, contract
the probability cotangent :math:`g` directly with the omitted derivative

.. math::

   b_m=-\frac{\epsilon}{D+\epsilon}\langle g,a\rangle,\qquad
   |b_m|\le \|g\|_\infty\frac{\epsilon t}{(t+\epsilon)^2},
   \qquad t=\max(\epsilon,L),\quad L\le D.

This avoids subtracting nearly equal forces. In a nonempty unweighted
segment the winner contributes one. For rescaling after exponentiation
use the largest nonnegative window among winning edges as the lower
bound. The derivative of a log window inside the maximum enters
:math:`\partial_R m`. Null alternatives participate in the maximum
and denominator. A denominator clamped at :math:`c` without an additive
stabilizer has :math:`\partial_m a=-a` below the clamp and zero above it.
Inspect ties and clamp contacts separately. The slope control rejects a
change of winner, active support or clamp branch.

.. _spin-projection-response:

**SpinConv.** For a unit local direction :math:`(p,q,r)` the grid coordinates
on a regular chart are

.. math::

   X=\frac{n_{\rm lon}}{2\pi}(\operatorname{atan2}(q,r)+\pi),\qquad
   Y=(n_{\rm lat}-1)\left[0.99\frac{\arcsin p+\pi/2}{\pi}+0.005\right].

With :math:`x=X-\lfloor X\rfloor` and :math:`y=Y-\lfloor Y\rfloor` the
four coefficients are
:math:`((1-x)(1-y),x(1-y),(1-x)y,xy)`. Within a cell,

.. math::

   dx=\frac{n_{\rm lon}}{2\pi}\frac{r\,dq-q\,dr}{q^2+r^2},
   \qquad dy=\frac{0.99(n_{\rm lat}-1)}{\pi\sqrt{1-p^2}}\,dp .

The replay differentiates the moving frame and the regular rows. It
holds both indices and weights fixed for :math:`\sqrt{q^2+r^2}\le10^{-10}`
or :math:`|p|\ge1`, including in the slope check. A changed regular
stencil invalidates the control. Inspect ``held_poles`` and
``grid_contacts``. The polar response and derivatives across cell or
frame changes remain unresolved for this diagnostic.

The default ``angular_smoothing: 0`` holds **all** interpolation weights
fixed during ordinary force evaluation, including regular rows. This
follows the gradient force path in the
`released projection <https://github.com/facebookresearch/fairchem/blob/d9ea77b63c95ed75975a34fcba9d6d71e30bf361/ocpmodels/models/spinconv.py#L713-L803>`__.
Run ``python -m scripts.audits.spin_projection`` to compare one regular
row with a central difference. Use ``--upstream`` in an ocp2.0 environment
to repeat the projection control. It covers a single stencil.

To train with angular derivatives, set ``angular_smoothing: 1.0e-4`` in
the named Core parameters or inside ``spin_grid`` in a recipe. This is a
dimensionless example. A positive width :math:`\epsilon` changes both
energies and forces, even with the same checkpoint. Revalidate both
outputs before use. For unit query and incoming directions
:math:`b,u`, cutoff :math:`r_c`, incoming vectors :math:`v_k` at the
query receiver and cosine weights :math:`w_k`, define

.. math::

   a=\sum_k w_k v_k/r_c,\quad n=b\times a,\quad
   y=u\cdot(b\times n),\quad z=u\cdot n,\quad s=y^2+z^2 .

Use latitude :math:`\operatorname{atan2}(b\cdot u,
\sqrt{\|b\times u\|^2+\epsilon^2})` in place of :math:`\arcsin p`.
Let :math:`B(\phi)` be the bilinear stencil at this latitude and
azimuth :math:`\phi`. The new stencil is

.. math::

   t=\operatorname{clip}\left(\frac{s-\epsilon^2}{3\epsilon^2},0,1\right),
   \quad g=t^3(10-15t+6t^2),\qquad
   (1-g)B(0)+g B(\operatorname{atan2}(y,z)).

For :math:`s\le\epsilon^2` evaluate only the fixed azimuth. This removes
the laboratory axis at a pole or vanishing normal. Both arguments of
the azimuth are invariant under proper rotations. A reflection can
reverse the handedness. Gradients include interpolation within each
open cell and fixed neighbor list. Grid boundaries and ties at a
neighbor cap still need separate checks.

At an inactive azimuth the grid coordinate is set directly to
:math:`n_{\rm lon}/2` before the floor operation. For even grid sizes
it is exactly an integer. Rounding a redundant angle conversion could
otherwise leave its interval on both sides of that integer.
For a live direction on a grid boundary the conditional roundoff check
can still return ``unknown``. At a singularity of the original detached
projection even the real reference can fail. Use ``--method vjp`` to
inspect only reverse arithmetic with the saved forward operands.

**PENNe.** The isolated Drude diagnostic differentiates the finite
Anderson sequence up to its actual stopping iteration. For residual
rows :math:`B`, prediction rows :math:`P` and regularized Gram matrix
:math:`G=BB^\mathsf T+\lambda I` the mixing step uses

.. math::

   \lambda=10^{-6}\max(10^{-24},\max_i(BB^\mathsf T)_{ii}),\qquad
   Gv=\mathbf 1,\qquad z_{\rm next}=P^\mathsf T v/(\mathbf 1^\mathsf T v).

The replay includes :math:`dv=-G^{-1}(dG)v` and the derivatives of the
regularizer and normalization. It checks the final displacement against
the actual solve and rejects a change in iteration count during the
slope control. This measures the coordinate response of the finite
algorithm. An exact implicit solution, singular systems, changes in the
stopping decision and periodic solves need separate arguments.

Reproduce the controls
^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   enerzyme audit response
   enerzyme audit response spinconv penne

This script loads identical state into the native and recipe backends,
activates initially zero matrix weights, and uses an untrained five-atom
fixture. Each JSON line gives the response, three directional checks and
one rotation test. ``executed_rotation`` and ``restored_rotation`` measure
:math:`\|F(QR)-QF(R)\|_{\mathrm F}` for a single :math:`Q`. In the
SpinConv fixture 20 of 80 rows are held. In the PENNe fixture tightening
the residual tolerance from :math:`10^{-4}` to :math:`10^{-11}` changes
the response norm from about :math:`6.0\,10^{-7}` to
:math:`5.5\,10^{-14}`. Recheck the effect for your own weights and
geometry.

Compare a CPU evaluation with a real reference
----------------------------------------------

Install ``enerzyme[certification]``. For an initial test run the installed
audit on a synthetic three-atom graph. The command writes one JSON line
per backend with separate coverage of the real reference, joint
arithmetic bound and backward analysis. Both backends use the same
weights. By default the audit activates dormant matrix weights with
standard deviation 0.02. Pass ``--activation 0`` for the original
initialization. Use :doc:`recipe_certification` for checkpoints and
real data.

.. code-block:: bash

   enerzyme audit roundoff schnet --backend both --elementary-units 4 \
     --adjoint-block-size 32 > schnet.jsonl

For a new recipe, start with the force-loss comparison in
:doc:`recipe_inspection`. Then use the same ``certify`` command
with your own coordinates. Here we select one pose, keep the weights
fixed and ask how much the saved forward values and the subsequent
backward calculation contribute to the force error.

.. code-block:: bash

   printf '%s\n' '{"Za":[8,1,1],"Ra":[[0,0,0],[0.96,0,0],[-0.24,0.93,0]]}' > water.json
   enerzyme certify example/compiler/first_network.yaml --init-seed 105 \
     --dtype float32 --dataset water.json --method roundoff --split-vjp \
     --elementary-units 4 --json

On a single CPU thread with PyTorch 2.13, the force error on these
three atoms had Frobenius norm :math:`1.84\times10^{-8}`. The forward
and backward gaps were :math:`1.45\times10^{-8}` and
:math:`1.28\times10^{-8}`. The two error vectors can partly cancel.
Adding their norms gives an upper bound. The complete conditional
rounding bound, :math:`8.26\times10^{-6}`, is much looser. If that
bound exceeds your budget, inspect the observed gap before rejecting
the new recipe.

For a trained model, replace ``--init-seed 105`` with
``--checkpoint model.pt``. Check the two gaps under
``evidence.saved_forward``. A small backward gap leaves the error in
the saved values open. Try another pose or another dtype before
changing the backward implementation. The script that used preset
labels ``first``, ``schnet`` and ``v3`` has been retired.

For your own model use an eager, deterministic evaluation with gradients
enabled, all floating inputs and tensors in the same CPU FP32 or FP64
format, and no autocast.

.. code-block:: python

   from enerzyme.models.mp.recipe import analyze_roundoff

   report = analyze_roundoff(model.eval(), data, bits=320, split_vjp=True)
   print(report["observed"]["Fa"])
   print(report["saved_forward"]["reverse"])

The interpreter captures the ATen energy and executed coordinate
vector–Jacobian product (VJP). It verifies that replay returns identical
outputs. An unknown instruction in the real reference stops the analysis.
The graph fixes the input, Python branches, neighborhood and charts.
Stored tensors and scalar operands in their working format enter as
exact binary rationals. Arb encloses the corresponding real formulas.
The real VJP retains all source stop gradients.

Two details matter for spherical models. With uniform model storage, the
interpreter records direct CPU casts of fixed floating constants in
``real_reference.stored_casts``.
All uses of such a constant must immediately convert to the working
format. The converted values enter the reference exactly. FP32 traces
can contain explicit FP64 regions, including fixed FP64 operands and
explicitly widened reductions. The conditional replay rounds on return
to FP32. See ``explicit_casts``, ``fp64_tables`` and ``fp64_reductions``.
Fixed ``linspace`` and ``logspace`` grids use the actual CPU knots in both
replays. Both mixed input policies start with FP64 graph inputs. The
geometry policy requires an explicit boundary. The input-only policy
and local FP64 regions in FP32 traces allow a small set of exact
widenings recorded in ``fp64_promotions``.
Other implicit changes of format stop the analysis.
See :ref:`geometry-cast-roundoff` for the formulas and supported cases.

The interpreter represents supported complex intermediates with pairs of
real enclosures. For :math:`a+ib` and :math:`c+id`, products and matrix
products use :math:`(ac-bd)+i(ad+bc)`. A real divisor acts on each component.
The conditional model charges magnitude and principal phase as elementary
functions. The phase check requires a box disjoint from the nonpositive
real axis. Complex writes and unsupported casts stop the replay.

For direct one-dimensional grouped convolution with unit stride and
dilation, each output in a group is
:math:`y_{o,t}=b_o+\sum_{i,s}W_{o,i,s}x_{i,t+s}`. The input pullback
is :math:`\bar x_{i,r}=\sum_{o,s}W_{o,i,s}\bar y_{o,r-s}` with zero
extension of :math:`\bar y`. Group normalization uses the layer
normalization formulas over the channels and spatial positions in each
group. Global average pooling divides a full image sum by the number of
positions and distributes the same fraction of its adjoint to each.
These conditional formulas assume direct kernels. A library that uses
a different algorithm needs a separate rounding analysis. For discrete
binning, ``floor`` must have the same integer result throughout its interval.
An undetermined longitude at a pole can prevent even a real comparison.

An interval for :math:`\operatorname{atan2}(y,x)` may straddle the
:math:`\pm\pi` cut when :math:`x<0` and :math:`0\in Y`. Both passes
can then use :math:`\pi+\arctan(y/x)` modulo :math:`2\pi`
if **every** value consumer is periodic. The check follows singleton
dimensions, stacking, concatenation and multiplication by an unmodified
integer range to sine and cosine. This covers a batch of Euler factors
in one Wigner rotation. A single nonperiodic reader of the packed angles
blocks this rule for that input. For integer :math:`m`, replacing :math:`\theta` by
:math:`\theta+2\pi k` preserves both :math:`\sin(m\theta)` and
:math:`\cos(m\theta)`. An exposed angle or fractional frequency blocks
the substitution. See ``real_reference.periodic_angles`` for eligible
sites. Real balls forget the sign of zero. On the negative axis an
unwrapped angle must cover both :math:`-\pi` and :math:`+\pi` even if
the ordinate is exactly zero. If both input intervals include zero, keep
the full principal range even for a periodic consumer. The sign of the
zero abscissa can change the cosine. This enclosure of the ATen operation
gives no differentiability result at a pole.

In the conditional pass the lifted interval contains :math:`\pi`
and therefore has an absolute upper endpoint at least as large as
any original angle magnitude. If the rounding radius is :math:`e`,
the enlarged interval reaches at least :math:`\pi+e`. Multiplication
by an exact integer preserves this domination of absolute magnitudes.
Charge each rounding radius before using periodicity. The rounded
trigonometric result receives its own error budget.
See :doc:`recipe_checkpoint_audit` for a trained example.

**Read the interval first.** For reference components :math:`I_i` and
observed outputs :math:`y_i` the Euclidean error lies in

.. math::

   \left[
     \sqrt{\sum_i\inf_{t\in I_i}|t-y_i|^2},\
     \sqrt{\sum_i\sup_{t\in I_i}|t-y_i|^2}
   \right].

Read ``frobenius_lower`` and ``frobenius`` together. The maximum component
fields follow the same convention. ``reference_radius`` is the norm of
the reference radii. Increase ``bits`` if this uncertainty dominates
the observed discrepancy. A wider working precision in Arb does not
change the model's arithmetic. The reference retries up to
``--max-reference-bits`` (twice the initial number by default).
``real_reference.attempts`` lists each attempt. The ``resolved`` flag
is a diagnostic. It compares the reference radius to the larger of
1% of the measured lower endpoint and the squared machine epsilon
times :math:`\max(1,\max_i |y_i|)`. It never changes either endpoint.

**Ambiguous derivatives of absolute values.** A nearly zero projection
onto a frame normal can produce :math:`s=\operatorname{sgn}(t)\in[-1,1]`
in the real coordinate VJP. Increasing precision may never decide its
sign. If the reference is unresolved, the interpreter gives each
ambiguous real sign an independent interval and reuses its identity
at every consumer. For a scalar :math:`x` with an uncertain sign in
:math:`|3(x/3)-x|`, the two paths contribute :math:`s-s=0` to the
real derivative. For :math:`|3(x/3)-1|` at :math:`x=1` the uncertainty
can survive. Neither outcome proves differentiability at a general
absolute-value cusp.

Write each real intermediate as :math:`x_i=c_i+z_i` with a dyadic
centre. Each tracked operation supplies a signed linear part and a
componentwise remainder

.. math::

   z_i=\sum_{j<i} A_{ij}z_j+d_i,\qquad |d_i|\le r_i.

For multiplication the linear part is :math:`c_x z_y+c_y z_x`.
Charge the product of the two input radii and the error in centring
:math:`c_xc_y`. For division with nonzero :math:`y,c_y`, the linear
part is :math:`L=(z_x-(c_x/c_y)z_y)/c_y` and the remainder is
:math:`-z_yL/y` before centring. Where a signed dependency is lost,
charge the full interval. Pull back each output component with the
signed maps and intersect its original interval with
:math:`c_\mathrm{out}\pm\sum_i|\lambda_i|^\mathsf T r_i`. The
``sign_cancellation`` entry in ``real_reference.attempts`` records
the initial radius, affected signs and size of the calculation. The
conditional floating-point pass still charges the rounding operations.

**Keep the comparisons separate.** Changing a stored grid or checkpoint
changes the input to this analysis. To study table construction, hold the
weights fixed and compare the two real programs. Use
:doc:`recipe_spherical_bounds` and :doc:`recipe_wigner_bounds` for geometric
defects. Compare separately captured graphs to measure a change of
execution order. ``observed_order_difference`` compares the two measured
outputs. See :doc:`recipe_preservation` for the algebraic prerequisite.

Compare device outputs
^^^^^^^^^^^^^^^^^^^^^^

Set ``compare_device="cuda"`` and ``compare_repeats=5`` in
``certify(..., method="roundoff")`` or see the
:doc:`command example <recipe_certification>`. The model that supplies
the trace must stay on CPU. The comparison uses a separate copy with
the same stored tensors and inputs. The report checks the tensor
fingerprint before and after the repeated calls. The default is one call.
Use ``cpu`` to test the copy and repeatability on the same device.

Let :math:`Y` be the enclosed real CPU trace, :math:`C` the actual CPU
output and :math:`D_i` the tensor returned on the comparison device in
call :math:`i`. Inspect ``evidence.comparison.runs`` for each pair of
endpoints and ``evidence.comparison.maxima`` for their maxima. For each
of energy and forces, these enclose

.. math::

   \underbrace{\max_i\|D_i-Y\|}_{\text{vs_real}},\qquad
   \underbrace{\max_i\|D_i-C\|}_{\text{vs_cpu}},\qquad
   \underbrace{\max_i\|D_i-D_1\|}_{\text{vs_first}} .

The last quantity uses the first call as a baseline. A single call
always gives zero for that comparison. A backend can select different
branches, dispatch different kernels or accumulate in a different order.
The comparison therefore includes any such discrepancies. It cannot
identify their origin or bound a future execution. The conditional
rounding model in :doc:`recipe_rounding_model` and the saved-operand decomposition apply only
to the CPU trace. They never use device outputs to shrink their bounds.



.. toctree::
   :maxdepth: 1
   :hidden:

   recipe_rounding_model
