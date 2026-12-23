Measure force consistency and floating-point error
===================================================

A rotated force, an energy derivative and a floating-point result answer
different questions. A force can transform as a vector even if its
implementation drops a coordinate derivative. Conversely, an exactly
differentiated energy can depend on orientation. Start with
:doc:`recipe_symmetry` for the source contracts. The two diagnostics below
leave those verdicts unchanged.
For working ``enerzyme certify`` commands and the optional dependencies
see :doc:`recipe_certification`.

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

The diagnostic checks that the instrumented energy and force equal the
ordinary outputs. It also checks the partial derivative against the
returned force. The force with the measured response restored is
``executed + correction``, in the model's force units. The optional
slope compares both negative force projections along the unit direction
:math:`u` to
:math:`[E(R+hu)-E(R-hu)]/(2h)`. Vary :math:`h` to check truncation and
cancellation. A small slope residual along one direction cannot certify
all coordinates.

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

From a source checkout, the first command below compares the plain
and optimized schedules in :doc:`recipe_tutorial`. The second includes
a larger SchNet control and the pinned EquiformerV3 example, which can
take several minutes on one CPU core.

.. code-block:: bash

   python -m scripts.audits.audit_recipe_roundoff --dtype float32
   python -m scripts.audits.audit_recipe_roundoff --models first schnet v3 --elementary-units 4 --split-vjp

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

Two details matter for spherical models. The interpreter records direct
CPU casts of fixed floating constants in ``real_reference.stored_casts``.
All uses of such a constant must immediately convert to the working
format. The converted values enter the reference exactly. FP32 traces
can contain explicit FP64 regions, including fixed FP64 operands and
explicitly widened reductions. The conditional replay rounds on return
to FP32. See ``explicit_casts``, ``fp64_tables`` and ``fp64_reductions``.
Implicit promotions across live operands stop the analysis. Fixed
``linspace`` and ``logspace`` grids use the actual CPU knots in both replays.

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
dimensions and multiplication by an unmodified integer range to sine
and cosine. For integer :math:`m`, replacing :math:`\theta` by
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
rounding model below and the saved-operand decomposition apply only
to the CPU trace. They never use device outputs to shrink their bounds.

Conditional rounding model
^^^^^^^^^^^^^^^^^^^^^^^^^^

Pass a positive integer ``elementary_units`` to request an additional
propagation. The CLI value four illustrates a hypothesis about elementary
functions. It has no status as a measured library guarantee.
Let :math:`u=2^{-24}` or :math:`2^{-53}` and let :math:`\eta` be
:math:`u` times the smallest positive normal number. Assume round to
nearest with gradual underflow and no overflow. For a sum of exact terms
with absolute sum :math:`S`, maximum arithmetic path length :math:`d` and
:math:`m` rounded operations, expand the rounding factors along each
path. For :math:`du<1` a sufficient local radius is

.. math::

   \rho(S,d,m)=\frac{duS+m\eta}{1-du} .

Each term accumulates at most :math:`du/(1-du)` relative error, and
each additive underflow contribution is amplified by at most
:math:`1/(1-du)`. Evaluate :math:`S` over input intervals. Add this
radius to the interval image of each operation before visiting its
consumers, including the operations of the VJP. If the scale is
identically zero the model assumes an exact zero result.

* An elementary arithmetic step uses :math:`d=m=1`. A reduction of
  :math:`n` terms permits any binary tree with :math:`d=m=n-1`.
  A scatter sum includes the initial value of its destination.
* For :math:`b+\sum_i w_i x_i` use
  :math:`S=|b|+\sum_i|w_i x_i|`, :math:`d=n+1` and :math:`m=2n`.
  Without bias subtract one from each count. These cover optional
  multiply-add contraction within the dot product. Other pointwise
  products and sums use the stated graph order.
* Division, reciprocal and square root assume a rounded result.
  Exponentials, trigonometric functions, reciprocal square root,
  softplus on its nonlinear branch and sigmoid use
  :math:`d=m=k` for the supplied budget :math:`k` with the absolute
  function value as :math:`S`. Small integer powers use repeated multiplication.
* Softmax uses shifted exponentials, a sum and a reciprocal. With output
  :math:`p` and incoming derivative :math:`g` its reverse expression is
  :math:`p\odot(g-\langle g,p\rangle)`. One-axis layer normalization
  uses centered squares, mean, and reciprocal square root. For normalized
  values :math:`z`, inverse deviation :math:`s` and incoming derivative
  :math:`g` after the affine gain, its input derivative uses
  :math:`s(g-\bar g-z\,\overline{gz})`.

**Cancellation in any reduction tree.** A tighter local radius applies
to sums, dot products and each scatter destination. Let :math:`S` bound
the sum of the absolute terms (including any bias) and :math:`T` bound
the absolute value of the exact total on the input intervals. Take
:math:`T\le S`. If the positive and negative masses are :math:`P,N`,
every subtree sums a subset and its exact magnitude is at most

.. math::

   \max(P,N)=\frac{P+N+|P-N|}{2}\le\frac{S+T}{2}.

The root costs only :math:`T`. With :math:`a` additions,
:math:`p` multiplications, :math:`d=a+\mathbf 1_{p>0}`, put

.. math::

   C=\mathbf 1_{p>0} S
     +\mathbf 1_{a>0}\left(T+(a-1)\frac{S+T}{2}\right),\qquad
   \rho_{\rm tree}=\frac{uC+(a+p)\eta}{1-du}.

For a node with exact subtree total :math:`s` the propagated error is
:math:`(1+\delta)(e_L+e_R)+\delta s+\xi`, where
:math:`|\delta|\le u` and :math:`|\xi|\le\eta`. Sum the local terms
:math:`\delta s+\xi`, allowing amplification by at most
:math:`1/(1-du)` on each path. Multiplication leaves together cost at
most :math:`S` before this amplification. A fused multiply-add removes
one multiplication charge. This argument allows an unbalanced tree,
retains the intermediate overflow check :math:`S+\rho_{\rm tree}` and
applies to the forward and reverse replays. In the four-term check
``(7, -5, -4, 2)`` the relative-error part falls to one third of the
original sum bound and half of the dot-product bound. Run
``python -m pytest test/certification/test_roundoff_reductions.py``
to enumerate the trees, permutations and local rounding signs.

For a nonnegative second moment :math:`v` and positive representable
:math:`\epsilon`, the correctly rounded sum is at least :math:`\epsilon`.
The interpreter tracks squares through reshapes, means and contractions
with nonnegative weights. It evaluates the inverse square root at the
monotone endpoints before forming an interval. This retains the floor
even when the radius of a very wide symmetric ball would swallow it.
The sigmoid likewise uses monotone endpoints with nonpositive exponents.

For a receiver maximum computed by scatter and gathered using the
same indices, the compiler checks that every score participates in the
maximum subtracted from its row. It can then impose
:math:`z_{ih}-\max_{j:r_j=r_i}z_{jh}\le 0` before bounding the exponential.
An initial value in the maximum reduction also preserves this inequality.
The bound retains the elementary-function rounding term. A shorter
scatter index, different gather or mutable score prevents this step.

For the denominator of a grouped softmax, a stronger check requires
matching scatter and gather indices, complete coverage, a fresh zero
accumulator and a maximum that excludes the initial value. Each occupied
group then contains at least one zero shifted score. In real arithmetic

.. math::

   \epsilon+\sum_{i:r_i=j} w_i\exp(z_i-\max_{k:r_k=j}z_k)
     \ge \epsilon+\min_{i:r_i=j}w_i .

Use :math:`w_i=1` in the unwindowed case.
The rounded ``winner_floors`` use a positive window lower bound, the
elementary allowance at zero and reduction errors, including possible
negative tails from the absolute underflow allowance on the other terms.
Let :math:`D\ge F>0` be the gathered denominator with its verified floor.
If the numerator :math:`a` is the exact same trace value accumulated
into this group, the reduction proof supplies
:math:`D\ge(1-\gamma_d)a-b` for :math:`a\ge0`. Here :math:`b` covers
the sum of negative tails and absolute rounding errors. With
:math:`a\ge-\ell` this also bounds the ratio before the division rounds,

.. math::

   |a/D|\le\max\left(\frac{1+b/F}{1-\gamma_d},\frac{\ell}{F}\right).

Another numerator divided by the same denominator can use the floor
alone. Even a scaled copy needs its own numerator bound.

For ``weighted_norms`` the interpreter checks the index permutation
between a feature and its contribution to the second moment. Before
rounding, for channel width :math:`n` and positive degree weights,

.. math::

   m=\epsilon+\sum_\ell w_\ell\,\frac1n\sum_i x_{\ell i}^2
       \ge \epsilon+\frac{\min_\ell w_\ell}{n}x_{\ell i}^2 .

Carry a lower bound :math:`c x_{\ell i}^2-a` through the square,
reduction, division, weighted contraction and addition of epsilon.
At each rounded step with depth :math:`d` and count :math:`b`, apply
:math:`c\gets(1-\gamma_d)c` and
:math:`a\gets(1-\gamma_d)a+b\eta/(1-du)` after the exact step, where
:math:`\gamma_d=du/(1-du)`. When :math:`c>0, a\le0`, use
:math:`|x_{\ell i}|/\sqrt m\le 1/\sqrt c` before charging reciprocal
square root, gain and final product errors.

Keep the row correlation through the reverse pass
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The derivative of reciprocal square root contains the cube of the
saved inverse. Treating that cube and the feature that generated it
as independent permits both to be large simultaneously. Let :math:`X_j`
be the largest absolute feature in row :math:`j`, :math:`s_j` its
rounded inverse deviation, :math:`M` an upper bound on all :math:`|s_j|`
and :math:`X_j|s_j|\le C` the preceding normalization estimate. For
positive :math:`C,M` introduce an auxiliary row variable

.. math::

   a=C/M,\qquad t_j=\max(1,X_j/a),\qquad
   X_j\le a t_j,\qquad |s_j|\le M/t_j .

The interpreter stores inequalities :math:`|v_i|\le c_i t_{j(i)}^p`.
Propagate the exact row indices through views and broadcasts. Products
of matching rows add powers. Sums require one row per result. For a
sum of depth :math:`d` with :math:`1\le t_j\le L`, charge

.. math::

   c_{\rm rounded}\le
     \frac{\sum_i c_i+d\eta L^{\max(0,-p)}}{1-du}.

For a product use the product of coefficients and :math:`d=1`.
The power of :math:`L` covers gradual underflow even on an inverse
power. If the combined power is nonpositive, the coefficient alone
bounds the magnitude. ``correlated_products`` records intersections
before the operation's overflow check. ``row_scale_refinements`` records
tightening after rounding. A different source or row, a write through
an alias, or a cut at externally saved operands precludes this
cancellation. Intermediate overflow checks remain active.

For native layer normalization, ``recomputed_norms`` requires a common
input, shape and both saved statistics from the same forward operation.
Forward and backward can round :math:`x-\mu` separately. If their
results are :math:`c_f,c_b`, then
:math:`|c_b|\le(|c_f|+2\eta)/(1-2u)`. Apply the forward product cap to
the first term and charge the remaining inverse-scaled absolute error
and final multiplication separately.

Softplus at positive :math:`\beta` uses the scaled input :math:`t=\beta x`,
tests :math:`t` against its threshold :math:`T` and divides the forward
value by :math:`\beta`. For :math:`\beta=1`, if a rounded input interval
:math:`[a,b]` crosses it, enclose both one-sided branches. Take the hull
of the rounded :math:`\log(1+\exp x)` on :math:`[a,T]` and the identity
on :math:`[T,b]`. In the executed backward pass use the corresponding
sigmoid and one, then multiply by the incoming derivative.
``softplus_hulls`` counts these cases. The real reference must still
resolve its branch.

The norm pullback may divide by a saved zero norm and immediately
overwrite the entire affected row. The interpreter checks that the
quotient has a single reader and that the mask tests this same unmodified
denominator for equality to zero. It must establish each mask entry.
Only then can it supply a dummy quotient on overwritten rows. The
``real_reference.masked_ratios`` list records the matched sites.

These formulas assume working-format accumulation and reassociation only
within reductions. A fused library routine with a different evaluation
scheme requires independent validation. An unhandled guard, possible
overflow, invalid denominator or observed output outside the predicted
interval yields ``unknown`` in ``propagated``. A successful check remains
conditional on the listed arithmetic assumptions. GPU dispatch, reduced
precision accumulation, flush-to-zero and training derivatives are
outside this CPU diagnostic.

Split the forward and reverse contributions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``split_vjp=True`` the analysis locates the unit seed on the summed
energy and saves the live forward operands. Let :math:`V` include the
negative sign of the force, :math:`s` denote real saved values,
:math:`\widehat s` their measured counterparts and :math:`\widehat V`
the executed reverse implementation. Then

.. math::

   \widehat V(\widehat s)-V(s)
   =\underbrace{V(\widehat s)-V(s)}_{\text{saved forward values}}
   +\underbrace{\widehat V(\widehat s)-V(\widehat s)}_{\text{reverse arithmetic}}.

The two norms can cancel in the vector sum. A simple FP64 example is
:math:`E(x)=((x+2^{54})-2^{54})^2` at :math:`x=1`. Rounding the inner
sum removes the unit increment. The force changes by two entirely
through the saved value. The reverse arithmetic contributes zero.
Read §§frobenius_lower§§ and §§frobenius§§ for both split terms. The
uncertainty of the first term includes the radii of both real VJPs.
The second term has just one real reference. The split uses the
precision reached by the full calculation. If either term remains
unresolved, raise §§--bits§§ or run the reverse calculation separately.

To isolate just the second term, use ``enerzyme certify --method vjp``
or ``certify(model, graph, method="vjp")``. This executes the forward
pass and checks exact replay of its measured outputs. It starts the
real calculation at the unique unit seed using the live saved tensors
as exact operands. This can work even if a forward choice such as an
angular bin cannot be resolved in real arithmetic. The only check is
``reverse_Fa``. With ``--elementary-units`` its conditional bound is the
smaller available endpoint from direct propagation and optional signed
transfer, separately for each norm. The additional result under
``--adjoint-caps`` stays separate. No energy, total force or GPU bound
follows from this calculation.

``conditional_on_saved_forward`` uses the actual saved tensors as
boundary conditions. It cannot certify a future forward evaluation.
Dependency loss can make either bound too loose for a precision
decision. For example, with four elementary units the pinned FP64
EquiformerV3 control has a conditional force bound of about
:math:`1.12\,10^{31}` in model units. The FP32 SchNet control now
encloses 256 threshold crossings and gives about :math:`1.41\,10^{12}`.
For the trained FP32 V3 ethanol example at validation offset zero, the
row and ratio checks get past the earlier reverse product ``mul_78``.
The first unresolved overflow check is now ``mul_110`` in the pinned
CPU trace. It multiplies a reduced adjoint by the cube of a saved
inverse. The force difference in the measured run is about
:math:`3.09\,10^{-6}` in model units. The propagated result remains
``unknown``. A possible interval overflow does not establish an
overflow in an execution.

Track shared errors through the backward pass
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``--elementary-units`` set, add ``--adjoint-transfer``. A
coordinate VJP is linear in its incoming adjoints when the saved values
are fixed. Write the difference between two evaluations at site :math:`i` as

.. math::

   e_i=\sum_{j<i} A_{ij} e_j + d_i,\qquad |d_i|\le r_i.

Here :math:`A_{ij}` uses the midpoint of each coefficient enclosure.
For a scalar coefficient :math:`a\in[m-h,m+h]` and adjoints of magnitude
at most :math:`M` in both runs, include :math:`2hM` in the local budget
along with rounding. Pull a unit vector for one force component back
through these signed maps. At each input accumulate all uses, including
broadcasts, repeated gathers and overlapping scatters, before taking
absolute values. For the resulting duals :math:`\lambda_i` the bound on
that component is :math:`\sum_i|\lambda_i|^\mathsf T r_i`. The report
lists the largest contributions summed across all output components.

To tighten the intermediate magnitude :math:`M`, the transfer also
propagates a Euclidean radius around a common binary centre. An operator
norm bounds the inherited part, with repeated indices counted at their
combined squared gain. Add the joint norm of the local radii including
the cost of recentering. Intersect the result with the coordinate
intervals.

``--adjoint-block-size 32`` enables transfer and stores directional
information in groups of up to 32 adjacent components of the last
axis. Valid sizes range from 1 to 256. Smaller blocks use less memory.
For either evaluation, the deviation :math:`z` from its common centre
obeys :math:`(u^\mathsf T z)^2\le u^\mathsf T Q u` for **every**
direction :math:`u`. Sum all maps from a shared source row :math:`j`
to obtain :math:`A_j`, then form :math:`H_j=A_j Q_j A_j^\mathsf T`.
Let :math:`b_i` bound the fresh component deviations including recentering.
Cauchy–Schwarz gives the following valid output matrix for any positive
:math:`p_j`

.. math::

   Q_\mathrm{out} =
   \left(\sum_i b_i + \sum_j p_j\right)
   \left(\operatorname{diag}(b) + \sum_j H_j / p_j\right).

The implementation uses upper endpoints for
:math:`p_j=\sqrt{\operatorname{tr} H_j}` and omits proved zero images.
This handles correlated terms. Each diagonal supplies a new component
radius :math:`\sqrt{Q_{ii}}`. If the intersected box of radii :math:`c`
has a smaller sum than the first factor, start the next step with
:math:`(\sum_i c_i)\operatorname{diag}(c)`. Inspect
``saved_forward.transfer.ellipsoids`` for the counts.

**Repeated paths.** An addition can combine a residual with the output of
several layers acting on that same residual. The transfer keeps a bounded
history of the signed maps. If :math:`x=Bz+d_x` and
:math:`y=Cz+d_y` contribute :math:`Ax+Dy`, expanding both paths gives

.. math::

   (AB+DC)z+A d_x + D d_y.

Use the sum :math:`AB+DC` in the matrix update. Include
:math:`|A|b_x+|D|b_y` in the fresh box. Expand descendants first so
each local perturbation is charged once with its combined map. The
report counts attempted ``joins`` and those ``selected`` by the first
factor in the equation for :math:`Q_\mathrm{out}`. Unexpanded rows keep
their prior enclosures. No cancellation is required for validity.

**Rounding the enclosure itself.** Carrying interval matrices through
many signed products can amplify small uncertainties in their entries.
Write :math:`Q=M+E` where :math:`M` is the entrywise midpoint and
:math:`|E_{ij}|\le R_{ij}`. Since
:math:`2|u_i u_j|\le u_i^2+u_j^2`, the following upper bound holds
even for asymmetric entry radii

.. math::

   u^\mathsf T Q u \le
   u^\mathsf T \bigl(M+\operatorname{diag}(d)\bigr)u,
   \qquad d_i=\tfrac12\sum_j (R_{ij}+R_{ji}).

The implementation obtains row and column sums by multiplying each
error matrix and its transpose by the unit box. It rounds each corrected
diagonal entry upwards. This new matrix bounds the quadratic form in
every direction. It need not contain the old entries individually.
``recentered`` counts these replacements. This step changes only the
bound computation. The simulated format and rounding charges stay fixed.

``saved_forward.transfer.reverse`` bounds the backward part alone.
``saved_forward.transfer.Fa`` adds the measured forward contribution
by the triangle inequality. The separate ``--adjoint-caps`` experiment
also assumes bounds on intermediate adjoint magnitudes derived from
the observed run and the real saved-operand replay. Its result is
``capped_transfer`` and its extra hypotheses are listed under
``internal_caps``. A tighter bound on a fixed backward pass leaves
any unresolved joint forward/backward check open.


Track directions through both passes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``--joint-block-size`` to apply the directional enclosure and signed
pullback across the whole graph, including the stored values produced
by forward arithmetic. This option can cost substantially more CPU time
and memory. Start with a small case.

.. code-block:: bash

   enerzyme audit roundoff schnet --atoms 3 --elementary-units 4 \
     --joint-block-size 64 > joint.jsonl

Read ``report.evidence.propagated``. A successful run reports the smaller
of the two upper bounds for each metric. ``joint_transfer.interval`` uses
the final component intervals. ``joint_transfer.signed`` pulls the error
terms back to individual energy and force components. These statements
share the arithmetic assumptions above. They have no hypothesis about
the observed forward values. Add ``--adjoint-block-size`` separately to
compare with the saved-operand experiment.

Let :math:`c` be a binary centre, :math:`h` the deviation from it in
either execution, and :math:`|h|\le M`. At each primitive find a linear
map :math:`A` and componentwise residual bound :math:`b` such that

.. math::

   f(c+h)=f(c)+Ah+r,\qquad |r|\le b.

The ellipsoid tracks deviations in either run. With local rounding
budget :math:`\rho` it charges :math:`b+\rho` and the cost of recentering
:math:`f(c)`. Subtract the two expansions for the signed pullback.
The common constant cancels. The local difference then costs at most
:math:`2b+\rho`. If an operand has only a scalar enclosure of radius
:math:`r_i`, include its linear contribution
:math:`|A_{\cdot i}|r_i` in :math:`b`. An output with only a scalar
enclosure uses its full diameter. This also accounts for uncertainty
lost when a primitive has no signed rule.

* For :math:`(X+H)(Y+K)` use :math:`HY+XK` with residual :math:`HK`.
  Its absolute bound is :math:`|H||K|` with the same pointwise or
  matrix product.
* For :math:`(a+h)/(b+k)` the linear part is
  :math:`L=(h-(a/b)k)/b`. The exact residual is :math:`-kL/(b+k)`.
  The rule requires a nonzero centre denominator and a denominator
  interval excluding zero. A separately proved positive floor can
  instead supply a scalar reciprocal enclosure.
* For sigmoid and unit-beta softplus, bound the derivative on the full
  segment connecting the centre to the input interval. A slope
  :math:`[m-r,m+r]` gives the signed coefficient :math:`m` and residual
  :math:`rM`. Where the segment crosses the softplus threshold, charge
  up to :math:`\log(1+\exp(-T))` for deviation from the smooth extension.
  For its backward multiplier charge :math:`1/(1+\exp(T))`.

Regularized lengths and their pullbacks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A vector can occur both in a denominator and in the numerator of its
derivative. The joint pass records matching sites in
``regularized_lengths``. For a positive stored scalar :math:`\epsilon`,
write :math:`L(x)=\sqrt{\sum_{i=1}^m x_i^2+\epsilon}`. Treating
:math:`\sqrt{\epsilon}` as one extra constant coordinate gives
:math:`|\Delta L|\le\|h\|_2` for :math:`\Delta L=L(c+h)-L(c)`.
Squaring both sides of :math:`L(c+h)=L(c)+\Delta L` gives

.. math::

   \Delta L=\frac{c^\top h}{L(c)}
      +\frac{\|h\|_2^2-(\Delta L)^2}{2L(c)}.

The second term lies in :math:`[0,\|h\|_2^2/(2L(c))]`. Its contribution
to the difference between executions costs the width of this interval.
For the same
input, the sum of squares with its offset has path length at most
:math:`m+1`, operation count :math:`2m` and exact value at least
:math:`\epsilon`. Put :math:`\gamma=u/(1-u)`, :math:`e=\eta/(1-u)`
and :math:`a=\rho(\epsilon,m+1,2m)/\epsilon`. Including rounding of
the square root gives the ratio bounds

.. math::

   \ell=\sqrt{1-a}(1-\gamma)-e/\sqrt{\epsilon}
   \le\frac{\widehat L(x)}{L(x)}
   \le \sqrt{1+a}(1+\gamma)+e/\sqrt{\epsilon}=U.

Use this step only if :math:`a<1` and :math:`\ell>0`. Charge
:math:`\max(1-\ell,U-1)(L(c)+\|h\|_2)` for root rounding including
its inputs' arithmetic from the squares onward.

In the backward pass let :math:`r` be the tracked root (exact or
rounded) and :math:`g` the incoming adjoint. A common expanded product
is :math:`g x_i/(2r)`. For :math:`p=x_i/r` we have
:math:`|p|\le1/\ell`. With subscript zero for expansion centres,

.. math::

   \Delta p=\frac{\Delta x_i-p_0\Delta r}{r_0}
              -\frac{\Delta p\,\Delta r}{r_0},\qquad
   |\Delta p|\le\min\left\{|p_0|+1/\ell,
         \frac{|\Delta x_i|+|\Delta r|/\ell}{r_0}\right\}.

Tighten :math:`1/\ell` further with the component interval and a
positive lower bound on :math:`r`. An independent bound on the
direction change uses the augmented unit vector
:math:`v(x)=(x,\sqrt\epsilon)/L(x)`. Its change satisfies

.. math::

   \|v(c+h)-v(c)\|_2^2
      =\frac{\|h\|_2^2-(\Delta L)^2}{L(c+h)L(c)}.

Drop the negative square and lower-bound :math:`L(c+h)` by
:math:`\max(\sqrt\epsilon,L(c)-\|h\|_2)`. To bound :math:`|\Delta p|`,
add :math:`\max(1-\ell,U-1)/\ell` for root rounding and
:math:`|L(c)-r_0|/r_0` for the binary choice of centre.

The nonlinear residual in :math:`gp/2` costs at most
:math:`(|\Delta g|+|g_0||\Delta r|/r_0)|\Delta p|/2`.
For the actual order of multiplying the root by two, dividing the
adjoint and multiplying by :math:`x_i`, put
:math:`q=1-\gamma-e/(2\ell\sqrt{\epsilon})`. If :math:`q>0` charge

.. math::

   \left(\frac{(1+\gamma)^2}{q}-1\right)\frac{|g|}{2\ell}
   +\big((1+\gamma)|x_i|+1\big)e.

The rule needs the same read-only input, matching reduction and
broadcast axes, and unchanged precision. It retains the individual
overflow checks. A different pullback expression may use only the
forward refinement.

To reproduce the local sign checks in a checkout, run
``python -m pytest test/certification/test_roundoff_joint.py``.
The small rational example visits every choice of positive or negative
unit roundoff at eight sites. The length example does the same at
eleven sites. The analytic residual inequalities also cover intermediate
perturbations.
