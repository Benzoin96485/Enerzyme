Bound a finite sum of directional waves
=======================================

The EFA example in :doc:`recipe_nonpolynomial` uses a four-atom
graph with a fixed set of quadrature directions. This page shows
how direction errors enter two different residual paths and arrive
at the scalar readout. Run the examples from a checkout with
``enerzyme[certification]`` installed.

Exercise both nonlocal residual paths
---------------------------------------

In EFA both residual exit matrices start at zero. As a result a
direction-dependent intermediate may have no effect on the energy.
Keep this control, then set both exits to :math:`sI` and repeat with
the same frequencies, weights and coordinates. This is a sensitivity
experiment with synthetic weights.

.. code-block:: bash

   python -m scripts.rotation_orbit.directions
   python -m scripts.rotation_orbit.directions --residual 0.01
   python -m scripts.rotation_orbit.directions --residual 0.01 --directions 26
   python -m scripts.rotation_orbit.directions --residual 0.01 --directions 6

Check ``1.nonlocal0.nl`` against ``1.nonlocal0.delta`` under
``bounds``. Repeat for ``3.nonlocal1``. The residual branch defects
at ``delta`` vanish at initialization. For :math:`s=0.01` on the
four-atom example the 146-direction rule gives :math:`B_F<4.835\,10^{-16}`.
With 26 directions the sampled force discrepancy reaches
:math:`2.52\,10^{-6}` and the upper bound is below :math:`1.083\,10^{-5}`.
Here ``change`` compares to 146 directions at the **same** residual scale.
The 302-direction upper bound is wider than the 146-direction
one. The analysis uses actual moment errors, including stored constants.

Can one nonlocal branch affect the readout?
--------------------------------------------

Use ``--residual-site`` with ``directions`` to activate just one exit,
numbered from zero in order of first use. Keep pose seeds fixed when
comparing interventions. The following example uses one source fixture
and the public verifier. Each call recomputes the endpoints.

.. code-block:: python

   from enerzyme import certify
   from scripts.rotation_orbit.__main__ import build_recipe_model, example
   from scripts.rotation_orbit.directions import EFA, excite, variant

   def active(n, site=None):
       model = build_recipe_model(EFA)
       excite(model, .01, site=site)
       return variant(model, n)

   inputs = example("molecule")
   options = dict(method="rigorous", bits=192, observables="Fa", witness_only=True)
   first = certify(active(26), inputs, search_rotations=2048, **options)
   poses = first.evidence["witness"]["Fa"]["poses"]
   for n in (6, 26, 146):
       for site in (0, 1):
           row = certify(active(n, site), inputs, witness=poses, **options)
           print(n, site, row.evidence["witness"]["Fa"]["interval"])

.. list-table:: Verified force differences for this one pair, rounded to three significant digits
   :header-rows: 1

   * - Directions
     - Both closed
     - Only site 0
     - Only site 1
     - Both active
   * - 6
     - 2.14e-19
     - 3.19e-3
     - 1.19e-2
     - 1.22e-2
   * - 26
     - 2.14e-19
     - 2.07e-6
     - 2.24e-6
     - 3.67e-6
   * - 146
     - 2.14e-19
     - 6.78e-18
     - 2.47e-17
     - 2.73e-17

The closed exits remove the nonlocal contribution. The local spherical
path still uses stored constants. To isolate the effect of changing
directions, let :math:`D_n` be the vector of pulled-back force differences
for the two poses at fixed weights. Then
:math:`\|D_{26}-D_{146}\|\ge L_{26}-U_{146}`. With either exit alone,
the right side exceeds :math:`2.06\,10^{-6}`, even using the uniform
146-direction upper bound. Both paths can therefore transmit a table
change to this output. The two effects need not add linearly. These
interventions do not characterize a trained checkpoint.

From a direction table to a force bound
----------------------------------------

For displacement :math:`d=R_j-R_i`, frequency :math:`\omega` and
stored directions and weights :math:`u_s,w_s`, the two rotary
encodings combine into a complex multiplier

.. math::

   A_\omega(d)=\sum_s w_s e^{i\omega u_s^\top d},\qquad
   \nabla_d A_\omega=i\omega\sum_s w_s u_s e^{i\omega u_s^\top d}.

Each real channel pair sees the matrix
:math:`T(a)=\left(\begin{smallmatrix}\Re a&-\Im a\\\Im a&\Re a\end{smallmatrix}\right)`.
Thus the single-graph attention output for query width :math:`D` is

.. math::

   y_i=\frac{1}{\sqrt D}\sum_j v_j
          \sum_h q_{ih}^{\top}T(A_{\omega_h}(R_j-R_i)) k_{jh} .

The computation retains the imaginary part, even for a table that
appears antipodal. To bound the change over all rotations, compare
each moment to the normalized uniform sphere. Its squared Frobenius
distance has an exact integer computation on dyadic inputs,

.. math::

   \delta_k^2=\sum_{s,t}w_s w_t (u_s^\top u_t)^k
      +{\bf 1}_{2\mid k}\frac{1-2\sum_s w_s\|u_s\|^k}{k+1}.

Let :math:`z=|\omega|\|d\|`, :math:`W=\sum_s|w_s|` and
:math:`\rho=\max_s\|u_s\|`. Uniform moments cancel between poses.
The constant term also cancels for any total mass. Taylor expansion
through :math:`K=26` and the unit modulus of the exponential give

.. math::

   b_A &\le 2\sum_{k=1}^K\delta_k z^k/k!
            +2W(\rho z)^{K+1}/(K+1)!,\\
   b_{\nabla A} &\le 2|\omega|\left(
        \sum_{k=1}^K\delta_k z^{k-1}/(k-1)!
        + W\rho(\rho z)^K/K!\right).

The trivial bounds :math:`2W` and :math:`2W\rho|\omega|` also apply.
Both coordinate endpoints together cost a factor :math:`\sqrt2`
for distinct atoms. A self pair has constant phase. The compiler
propagates the result through queries, keys and values, including
their dependence on earlier layers.

Keep signed channel and path contributions
------------------------------------------

The channel pairs see the same direction set. At order :math:`k`
the interpreter first sums the signed coefficients

.. math::

   c_k=\frac{1}{k!}\sum_h\omega_h^k
   \begin{cases}
      q_h^\top k_h & k\ \mathrm{even},\\
      q_h^\top J k_h & k\ \mathrm{odd},
   \end{cases}
   \qquad J=\begin{pmatrix}0&-1\\1&0\end{pmatrix}.

The Taylor sign :math:`(-1)^{\lfloor k/2\rfloor}` has no effect on
the norm of an individual order. Expand
:math:`t^k=\sum_\ell a_{k\ell}P_\ell(t)`. For :math:`\ell>0` form

.. math::

   M_{k\ell}^2=\sum_{s,t}w_sw_t
   (\|u_s\|\|u_t\|)^k P_\ell(\widehat u_s^\top\widehat u_t).

The addition theorem makes this a squared norm. Since :math:`k-\ell`
is even, the expression is a polynomial in dot products and squared
lengths and can be contracted with integers. This includes the polynomial
limit at a zero direction. Each term costs at most
:math:`2|c_k|\|d\|^k a_{k\ell} M_{k\ell}`. For the displacement
gradient replace :math:`\|d\|^k` by
:math:`\|d\|^{k-1}\sqrt{k^2+\ell(\ell+1)/2}` using
:math:`P'_\ell(1)=\ell(\ell+1)/2`. Differentiate :math:`c_k` as well.
The complex exponential remainder still pays the absolute-mass bound.

The perturbation of one score compares a moving pose with a known
reference. At the reference evaluate the signed polynomial directly,
subtracting its rotation average,

.. math::

   H_k(d)&=\sum_s w_s\left[(u_s^\top d)^k
        -{\bf 1}_{2\mid k}\frac{(\|u_s\|^2\|d\|^2)^{k/2}}{k+1}\right],\\
   P(d)&=\sum_{k=1}^K(-1)^{\lfloor k/2\rfloor}c_k H_k(d).

If :math:`M` bounds the polynomial at any pose and :math:`T` bounds
one exponential tail, use :math:`M+\min(M,|P(d)|)+2T` for the
change. Apply the same rule to the gradient, differentiating both
:math:`c_k` and the two endpoints in :math:`d`. In the final pairwise
linear term the two copies of the reference cancel.

When earlier layers perturb queries and keys, write :math:`p_h` for
the modulus bound on the phase change at frequency :math:`h` and
:math:`p_*=\max_h p_h`. Keep the channel-specific factors in the
terms with a known operand. The extra mixed error is at most

.. math::

   \|p q\|_F r_k+\|p k\|_F r_q+p_* r_q r_k .

Here :math:`p` scales each real channel pair. In the derivative of
the first term charge :math:`\|p q\|_F g_k+
(\|p\nabla q\|_F+\|p' q\|_F)r_k` with :math:`p'_h` bounding the
phase gradient on both endpoints. Exchange the operands for the
second term and apply the product rule with :math:`\max_h p'_h`
to the last. Re-evaluate the fixed-phase scalar remainder by reverse
accumulation before the score is broadcast to value channels.

Each directed score contributes a scalar disturbance :math:`s_i`.
The interpreter retains its signed coefficient :math:`A_i` through
linear layers, products, smooth activations, residual sums and readout.

.. math::

   \Delta x &= \sum_i A_i s_i + e,\\
   \Delta(\partial_R x) &=
      \sum_i \big((\partial_R A_i)s_i+A_i\partial_R s_i\big)+\partial_R e .

All consumers of one score share its identity. Combine their coefficients
before taking norms. The remainder includes full products of perturbations,
activation curvature and the interaction with earlier phase changes.
Above 32 simultaneous sources the interpreter falls back to its scalar
radii. It discards no error terms.

Contract the common rotation at the output
------------------------------------------

Write :math:`Y_\ell` for real unit-norm harmonics, so that
:math:`Y_\ell(u)^\top Y_\ell(v)=P_\ell(u^\top v)`.
All pairs using the same stored directions and weights see the same
matrix :math:`D^\ell(Q)`. At fixed Taylor order :math:`k`, degree
:math:`\ell>0` and table, the first-order output term is

.. math::

   m_{k\ell}^\top D^\ell(Q) B_{k\ell},\qquad
   m_{k\ell}=\sum_s w_s\|u_s\|^k Y_\ell(\widehat u_s),\qquad
   B_{k\ell}=\sum_i b_i Y_\ell(\widehat d_i).

Here :math:`b_i=A_i c_{ik}\|d_i\|^k` includes the signed scalar
output sensitivity, channel contraction and radial power. The common
Legendre coefficient :math:`a_{k\ell}` is applied separately.
Reversing an atom pair contributes :math:`(-1)^k`. The identity
reference cancels between two poses. Orthogonality bounds the two
differences by

.. math::

   2 a_{k\ell} M_{k\ell}
        \left(\|B_{k\ell}\|,\ \|\partial_R B_{k\ell}\|_F\right).

Only the norm of the signed sum is needed. Define
:math:`K_{ij}=P_\ell(\widehat d_i^\top\widehat d_j)` and treat the
two arguments as separate copies when differentiating, even for
:math:`i=j`. With gradients in the common Cartesian coordinate space,

.. math::

   \|B\|^2 &= \sum_{ij} b_i b_j K_{ij},\\
   \|\partial_R B\|_F^2 &= \sum_{ij}\big[
       K_{ij}\langle\nabla b_i,\nabla b_j\rangle
       +b_i\langle\nabla_1 K_{ij},\nabla b_j\rangle
       +b_j\langle\nabla_2 K_{ij},\nabla b_i\rangle
       +b_i b_j\,\mathrm{tr}(\nabla_1\nabla_2 K_{ij})\big].

The implementation uses Legendre recurrences for the kernel and both
derivatives. Sum the bounds over orders, degrees and distinct tables.
Keep the absolute Taylor tails and the derivatives of their multipliers.
Zero displacement falls back to the independent source estimate.

Weight the remaining error by the output
-----------------------------------------

For each node :math:`z` of the recorded graph write its remaining
error as :math:`e_z=\sum_x J_{zx}e_x+h_z`, with the local nonlinear
part bounded by :math:`\|h_z\|\le r_z,\ \|\partial_R h_z\|_F\le g_z`.
For products the local part includes both perturbations multiplied
together. For a smooth pointwise activation with curvature bound
:math:`H` and third derivative bound :math:`T`, input perturbation
radii :math:`r,g` and reference input :math:`x`, use

.. math::

   r_z\le Hr^2/2,\qquad
   g_z\le Hrg+(T/2)r^2\max_c\|\nabla_R x_c\|.

For a wide perturbation, let :math:`W` bound the range of the slope.
Use :math:`(H,W)=(1/2,7/4)` for SiLU and :math:`(1/4,1/4)` for
sigmoid. Integrating the change of slope and differentiating the
residual gives an alternative,

.. math::

   r_z\le Wr,\qquad
   g_z\le \min(W,Hr)g+2Hr\max_c\|\nabla_R x_c\| .

For this linear estimate use the full adjoint norm. The maximum
channel weight alone suffices only for the quadratic estimate.

Start from scalar energy with :math:`\lambda_E=1` and
:math:`\partial_R\lambda_E=0`. Propagate
:math:`\lambda_x=\sum_z J_{zx}^\top\lambda_z` and differentiate this
recurrence in the coordinate directions. Contributions from all
consumers of a shared value meet before taking norms. The single-pose
remainder bounds become

.. math::

   r_{\rm out}&\le\sum_z\|\lambda_z\| r_z,\\
   g_{\rm out}&\le\sum_z
       (\|\lambda_z\|g_z+\|\partial_R\lambda_z\|_F r_z).

An unrecorded input pays its full remaining radius. Double this part
for a pair of rotations. The report preserves the previous whole-output
bound in ``independent``. Use the smaller of ``forward_remainder``
and ``reverse`` per quantity, add ``angular`` and take the minimum
with ``independent``. The final ``value`` and ``jacobian`` already
include this comparison. For large perturbations the forward estimate
can win.

Local coordinate path
---------------------

The local EFA path uses a cosine envelope, a Bernstein basis and
zero-initialized spherical coordinates in degrees one through three.
Each scalar contraction must be :math:`c_\ell\|x_\ell\|^2` with the
same coefficient on every order. The interpreter checks the stored
partition and coefficients. It also charges componentwise rounding of
the tesseral polynomial constants. For a unit-norm ideal degree block
the squared angular gradient norm is :math:`\ell(\ell+1)`. A relative
diagonal coefficient error :math:`\epsilon_\ell` and common scale
:math:`s_\ell` therefore cost at most :math:`2s_\ell\epsilon_\ell` in
value and :math:`2s_\ell\epsilon_\ell\sqrt{2\ell(\ell+1)}/\|d\|`
in the full edge Jacobian.
