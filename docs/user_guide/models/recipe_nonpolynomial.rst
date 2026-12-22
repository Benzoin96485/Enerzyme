Bound a sampled nonlinearity or a directional sum
===================================================

Two sources of rotation error survive exact arithmetic. A finite
spherical transform can alias a nonlinear activation. A finite sum
of plane waves can resolve a displacement differently after rotation.
The following experiments keep the actual tables in the network.
They use ``compile_rotation_bounds``
and the optional Arb interpreter from the checkout. Install
``python-flint`` before running them.

Read a result
-------------

Start with one complete recipe and an interior four-atom graph.

.. code-block:: bash

   python -m scripts.rotation_orbit --recipe enerzyme/config/recipe_equiformer_v2.yaml --case molecule
   python -m scripts.rotation_orbit --recipe enerzyme/config/recipe_efa.yaml --case molecule

In the output, ``bounds.energy.value`` and ``bounds.energy.jacobian``
already include both sides of the comparison. For any two proper
rotations, with positions written as columns, they bound

.. math::

   B_E &\ge |E(Q_1 R)-E(Q_2 R)|,\\
   B_F &\ge \|Q_1^\top F(Q_1 R)-Q_2^\top F(Q_2 R)\|_F .

Each row carries a reference value, all Cartesian derivatives and
separate error radii. The final energy is a sum of scalar readouts.
The force follows the executed derivative on the selected smooth
branches. The comparison concerns the real program with the stored
constants. The driver also checks the reference against CPU PyTorch
in FP64, then records a finite sample of orientations in ``probe``.
A sample near machine precision may be dominated by rounding.

Use a single graph with fixed nonempty neighborhoods, interior edges
and no external overrides. The ``image`` case rotates supplied image
offsets with the positions. The nonlocal term still uses absolute
atom positions. These experiments exclude stress, changes of
neighbor list, switching surfaces, training and device rounding.
See :doc:`recipe_numerics` for the separate arithmetic model.
Use :doc:`recipe_precision_report` to compare with an execution policy.

Can a rare rotation explain a large bound?
-------------------------------------------

Let :math:`D_F` be the supremum of the pairwise force difference
above. One verified pair gives a lower bound :math:`L_F`. A second,
tighter proof for **the same network** gives an upper bound
:math:`U_F`. If :math:`B_F` was the previous bound, then

.. math::

   L_F\le D_F\le U_F,\qquad B_F-D_F\ge B_F-U_F .

The last inequality identifies slack even if the worst pose was
never sampled. The remaining interval still allows more extreme poses.

.. code-block:: bash

   python -m scripts.rotation_orbit.orientation v2 --enclose both
   python -m scripts.rotation_orbit.orientation efa --directions 26 > poses.json
   python -m scripts.rotation_orbit.orientation efa --directions 26 --replay poses.json --enclose force

The search starts at the identity and 2048 seeded proper rotations.
It compares all pairs after pulling forces back and refines energy and
force separately for 14 steps. Each step tries positive and negative
rotations about three axes at both endpoints. It evaluates the selected
endpoints individually. These FP64 values are search diagnostics.

For the proof, the first two rows :math:`a,b` of each selected matrix
specify an exact rotation. Normalize :math:`u=a/\|a\|` and
:math:`w=(u\times b)/\|u\times b\|` and stack :math:`u,w\times u,w`.
The interval interpreter rotates positions and image offsets together
and replays the actual tables at each pose. It checks the frame choice
and evaluates integer Wigner harmonics from sines and cosines with the
stored :math:`J` factors. The interval of each difference belongs to
that pair. Only its lower endpoint bounds the orbit from below.

.. list-table:: Force brackets on the same four atoms, seed 105, model units
   :header-rows: 1

   * - Model
     - Verified lower
     - Uniform upper
     - Previous upper
   * - V2, stored tables
     - 1.7800e-5
     - 1.199e2
     - 6.165e3
   * - EFA, 6 directions
     - 2.0363e-2
     - 2.933e3
     - 7.313e28
   * - EFA, 26 directions
     - 3.6741e-6
     - 1.152e-5
     - 1.058e3
   * - EFA, 146 directions
     - 3.3172e-17
     - 4.835e-16
     - 4.792e-9

The EFA exits are :math:`0.01I`. The six-direction lower bound is over
1,760 times the 26-direction upper bound. Thus even a perfect search
on the finer rule cannot reproduce the coarse rule's largest known
discrepancy on this input. This comparison says nothing about accuracy
against labels or the effect of changing a trained model.

On 26 directions the earlier proof overestimates the worst force
difference by a factor of at least 91 million. Keeping angular
moments and signed channel sums reduces the upper bound to 13.3.
Preserving the identity of each score through the network gives
0.00144. Charging nonlinear remainders by channel gives 0.000151.
Using a common rotation gives 0.000101. Weighting remainders by
the output adjoint then gives 0.00001152. This leaves a factor of
about 3.13 between the verified lower and uniform upper bounds.
On six directions the remainder still dominates. For 146 directions the
selected pair's FP64 force difference was :math:`3.59\,10^{-15}`,
over a hundred times its verified real-arithmetic value. A floating
point sample alone would give a misleading lower bound in that case.

Separate edge and world grids
-----------------------------

The EquiformerV2 recipe uses a Gaussian basis, radial modulation of
signed order pairs, receiver attention and two kinds of spherical
SiLU. Rebuild either transform pair with the same learned tensors.

.. code-block:: bash

   python -m scripts.rotation_orbit.resolution --max-response
   python -m scripts.rotation_orbit.resolution --fp64-tables --world 16
   python -m scripts.rotation_orbit.resolution --fp64-tables --local 16
   python -m scripts.rotation_orbit.resolution --fp64-tables --local 24 --world 24 --max-response

Each size :math:`n` means :math:`n` latitudes and :math:`n+1`
longitudes. The default is :math:`6\times7`. Each run starts with seed
105 and checks 64 rotations. ``change.Fa`` is the force change from
replacing the tables at the original pose. A small rotation defect
alone places no limit on this quantity.

.. list-table:: Four atoms, 64 channels, fixed initialization, model units
   :header-rows: 1

   * - Local / world
     - Tables
     - :math:`B_F`
     - Sample maximum
     - ``change.Fa``
   * - 6 / 6
     - Stored
     - 1.20e2
     - 1.04e-5
     - 0
   * - 6 / 16
     - FP64
     - 2.66e1
     - 1.70e-9
     - 4.86e-6
   * - 16 / 6
     - FP64
     - 8.06e1
     - 1.05e-5
     - 3.67e-4
   * - 24 / 24
     - FP64
     - 8.24e-7
     - 5.95e-15
     - 3.68e-4
   * - 32 / 32
     - FP64
     - 4.03e-8
     - 5.77e-15
     - 3.68e-4

The default upper bound is too wide for a useful tolerance here.
In this example refining the world grid has the largest effect on
the sample maximum. Refining the local grid changes the predicted
force more. The extra ``max_response`` pass also bounds the effect of
differentiating the receiver maximum instead of holding it fixed.

How the SiLU transfer works
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The compiler follows a closed synthesis, SiLU and analysis path with
matching transforms. Let :math:`S,P` denote ideal sampling and
projection and write the sampled field as :math:`Sx=c+h`. In the
world frame :math:`c` is the scalar mode. In the edge frame it contains
all order-zero modes and is constant on each latitude. Both choices
are invariant under the relevant action. Fix this same center for
both poses and for the linearization on an arbitrary tangent.

Write :math:`M\ge\|h\|_\infty`, :math:`H\ge\|h\|_{L^2}` with unit
quadrature mass. In component normalization, for degrees one and two
let :math:`u,v` be the coefficient norms after removing the invariant
modes. The addition theorem and the diagonal Gram matrix give

.. math::

   M=(u+v)/\sqrt{3},\qquad H=\sqrt{u^2/9+v^2/15}.

The moving part of degree two has angular bandwidth two. For
polynomial degree :math:`d` the output projection needs bandwidth
:math:`2d+2`. Use exactness through :math:`n_{\rm lon}-1` for the
circle, or :math:`\min(n_{\rm lat},n_{\rm lon})-1` for the sphere.
On six latitudes and at least seven longitudes the quadratic
comparison additionally pays the degree-two triple-product error
from :doc:`recipe_spherical_bounds`.

For :math:`f(z)=z/(1+e^{-z})` and :math:`k\ge2` the partial fractions
of :math:`f(z)-z/2` have poles at :math:`\pm i a_j`,
:math:`a_j=(2j+1)\pi`. Differentiating the paired terms
:math:`2z^2/(a_j^2+z^2)` gives, for real centers,

.. math::

   \frac{|f^{(k)}(c)|}{k!}
      \le 2\sum_{j\ge0}a_j^{-k}\le\frac{\pi^{2-k}}{4}.

With weighted norms :math:`p=\|P\|` and :math:`a=\|S\|`,
Taylor remainders at two poses therefore contribute at most

.. math::

   C=\frac{pM}{2}(M/\pi)^{d-1},\qquad
   b_0=CH,\qquad b_1=(d+1)Ca

to the value and Jacobian defects. The interpreter takes the smaller
valid comparator for each and adds the errors of the stored tables.
For the moving frame, subtract the Haar average of the channel map.
The average commutes with the action. At radius :math:`R` the
remaining value and derivative have norms bounded by the uniform
defects :math:`\delta_0,\delta_1`. The order generator has norm two,
so the angular derivative costs at most
:math:`2(\delta_0+R\delta_1)` times the relative frame speed.
The interpreter combines channels in quadrature and propagates
incoming perturbations through the live weights and normalizations.

On coarse grids it also expands through degree six and charges only
the unresolved angular modes of each monomial. For the world grid,
include the output leg and, for a derivative, the tangent leg. Write
:math:`b,c` for the numbers of degree-one and degree-two legs.
After factoring out each harmonic block's constant row norm and the
output dual scale, the squared Frobenius norm of the difference between
the ideal grid moment and the sphere integral is

.. math::

   P_1(t)^bP_2(t)^c=\sum_\ell a_\ell P_\ell(t),\qquad
   \sum_{\ell>0}a_\ell\sum_{g,h}w_gw_h P_\ell(u_g^\top u_h).

This follows by taking the inner product of the two tensor products
and applying the addition theorem on each leg. The integral removes
the constant mode. For a longitude orbit, group features by absolute
order and expand :math:`\cos^b(t)\cos^c(2t)`. Only nonzero multiples
of the longitude count survive in the defect. Sum the resulting norm
bounds over latitudes. Neither expansion changes the forward SiLU.
For the linear part :math:`z/2` the table error uses the stored Gram
matrix with a commuting block scalar subtracted. The remaining
nonlinearity has derivative bounded by :math:`|z|/2`.

Exercise both nonlocal residual paths
-------------------------------------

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
:math:`2.52\,10^{-6}` and the upper bound is below :math:`1.152\,10^{-5}`.
Here ``change`` compares to 146 directions at the **same** residual scale.
The 302-direction upper bound is wider than the 146-direction
one. The analysis uses actual moment errors, including stored constants.

From a direction table to a force bound
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The channel pairs see the same direction set. At order :math:`k`
the interpreter first sums the signed coefficients

.. math::

   c_k=\frac{1}{k!}\sum_h\omega_h^k
   \begin{cases}
      q_h^\top k_h & k\ \mathrm{even},\\
      q_h^\top J k_h & k\ \mathrm{odd},
   \end{cases}
   \qquad J=\begin{pmatrix}0&-1\\1&0\end{pmatrix}.

The common Taylor sign has no effect on the norm. Expand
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
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
~~~~~~~~~~~~~~~~~~~~~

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
