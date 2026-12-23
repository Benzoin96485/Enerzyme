Bound a sampled nonlinearity or a directional sum
===================================================

Two sources of rotation error survive exact arithmetic. A finite
spherical transform can alias a nonlinear activation. A finite sum
of plane waves can resolve a displacement differently after rotation.
The following experiments keep the actual tables in the network.
They use ``compile_rotation_bounds`` and the packaged Arb interpreter.
Follow :doc:`recipe_certification` for installation and a first
``enerzyme certify --method rigorous`` run. The experiment drivers
on this page require a source checkout.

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
     - Earlier reverse upper
   * - V2, stored tables
     - 1.7800e-5
     - 0.6374
     - 5.803
   * - EFA, 6 directions
     - 2.0363e-2
     - 20.63
     - 2.933e3
   * - EFA, 26 directions
     - 3.6741e-6
     - 1.083e-5
     - 1.152e-5
   * - EFA, 146 directions
     - 3.3172e-17
     - 4.835e-16
     - 4.835e-16

The EFA exits are :math:`0.01I`. The six-direction lower bound is over
1,870 times the 26-direction upper bound. Thus even a perfect search
on the finer rule cannot reproduce the coarse rule's largest known
discrepancy on this input. This comparison says nothing about accuracy
against labels or the effect of changing a trained model.

On 26 directions the initial independent estimate of 1,058 exceeds
the current upper bound by over 97 million times. Keeping angular
moments and signed channel sums reduces the upper bound to 13.3.
Preserving the identity of each score through the network gives
0.00144. Charging nonlinear remainders by channel gives 0.000151.
Using a common rotation gives 0.000101. Weighting remainders by
the output adjoint then gives 0.00001152. Evaluating the known pose
and retaining individual frequency errors gives 0.00001083. The
unrounded upper and lower bounds differ by a factor of 2.95.
On six directions the nonlinear remainder still accounts for over
99% of the upper bound. For 146 directions the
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
     - 0.6374
     - 1.04e-5
     - 0
   * - 6 / 16
     - FP64
     - 1.167e-2
     - 1.70e-9
     - 4.86e-6
   * - 16 / 6
     - FP64
     - 0.3803
     - 1.05e-5
     - 3.67e-4
   * - 24 / 24
     - FP64
     - 3.018e-11
     - 5.95e-15
     - 3.68e-4
   * - 32 / 32
     - FP64
     - 4.308e-12
     - 5.77e-15
     - 3.68e-4

The default upper bound is too wide for a useful tolerance here.
In this example refining the world grid has the largest effect on
the sample maximum. Refining the local grid changes the predicted
force more. The extra ``max_response`` pass also bounds the effect of
differentiating the receiver maximum instead of holding it fixed.

The default forward force bound is 117.34. Weighting the local errors
by the scalar output and projecting the normalization inputs gives
0.6374. Normalization and activation account for about 0.2914 and
0.2352 respectively. For the rebuilt 24 / 24 grids the corresponding
change is from :math:`8.167\,10^{-7}` to :math:`3.018\,10^{-11}`.
The measured change of prediction is much larger than the rotation
bound. Specify both tolerances before choosing a table.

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

.. _grid-output-bounds:

Differentiate the stored grid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let :math:`S,P` be the actual synthesis and analysis matrices. For
each channel the reference Jacobian and its Cartesian derivative are

.. math::

   J_i &=P\,\operatorname{diag}(\phi'(Sx_i))S,\\
   \partial_k J_i&=P\,\operatorname{diag}
     \big(\phi''(Sx_i)\odot S\partial_k x_i\big)S .

Use :math:`K=\max_i\|J_i\|_2` and
:math:`M=\max_i\|[\partial_k J_i]_k\|_2`, stacking the Cartesian
slices vertically. The same perturbation acts on all slices. For
:math:`F_Q(x+e)-F(x)` first pay the defect :math:`F_Q-F` at the
perturbed input. The remaining terms are bounded by

.. math::

   \|F(x+e)-F(x)\| &\le Kr+Hr^2/2,\\
   \|\partial_R(F(x+e)-F(x))\|_F
      &\le Kg+Hrg+\min(Hv,M+Tvr/2)r .

Here :math:`r,g` bound :math:`e,e'`, :math:`H,T` bound the second
and third derivatives of the stored grid map and
:math:`v=\max_i\|x_i'\|_F`. For a world grid, average the diagonal
entries within each degree. Pass those signed slopes along the
residual paths and charge the spectral norm of the remaining blocks.
The local grid additionally pays for the speed of the frame. Large
tables can omit the explicit derivative stack and use :math:`Hv`.

Bound the effect of grids at the energy output
-----------------------------------------------

For a compiled spherical recipe read ``bounds.energy.forward`` and
``bounds.energy.reverse``. These are independent upper bounds on the
same pairwise discrepancy. The final fields take their minimum for
energy and force separately. ``contributions`` itemizes the reverse
bound. ``input`` includes the full uncertainty of inputs where tracing
stops. The values already include both poses. For a trained V3 run
see ``output_proof`` in :doc:`recipe_checkpoint_audit`.

The key difference from the sampled diagnostic in
:doc:`recipe_precision_report` is the treatment of nonlinear errors.
At every recorded node propagate the entire perturbation

.. math::

   \delta y = \sum_i J_i\,\delta x_i + d_y(Q) + h_y(Q).

Here :math:`J_i` is the derivative on the reference branch,
:math:`d_y` is the defect injected by rotating a grid and :math:`h_y`
contains higher orders and interactions. Pull the scalar readout back
to each node, including its coordinate derivative. The local term
contributes :math:`\lambda_y^\top(d_y+h_y)` and its derivative to
the energy and gradient errors. All consumers contribute to the same
adjoint before norms are taken. A quadratic term bounded by
:math:`\|u_c\|\|v_c\|` on disjoint channels costs at most

.. math::

   \sum_c\|\lambda_c\|\|u_c\|\|v_c\|
      \le \max_c\|\lambda_c\|\,\|u\|_F\|v\|_F .

For the derivative apply the same estimate to each product-rule term.

Two slices of one input
~~~~~~~~~~~~~~~~~~~~~~~~~

For two disjoint slices :math:`x,y` of a tensor with perturbation radii
:math:`r,g`, the squared value norms sum to at most :math:`r^2`.
The squared coordinate derivative norms likewise sum to at most
:math:`g^2`. Hence

.. math::

   \|\delta x\|\|\delta y\| &\le r^2/2,\\
   \|\nabla\delta x\|_F\|\delta y\|+
   \|\delta x\|\|\nabla\delta y\|_F &\le rg .

Use these estimates in the bilinear grid product below. For the linear
term use the operator norm of the two input blocks side by side, adding
the tensor defect on the reference features. Independent inputs retain
separate radii.

For a scalar gate :math:`f_i=\phi(u_i)v_i` with :math:`\phi=\mathrm{SiLU}`,
the Hessian splits into two-channel blocks. Set

.. math::

   H_i=\begin{pmatrix}\phi''(u_i)v_i&\phi'(u_i)\\
                       \phi'(u_i)&0\end{pmatrix},\qquad
   B(a,b)=\frac{a+\sqrt{a^2+4b^2}}{2}.

With :math:`m_i=|v_i|+r` and :math:`p_i=\min(11/8,|\phi'(u_i)|+r/2)`,
the block norm along the segment is at most :math:`h_i=B(m_i/2,p_i)`.
Write :math:`U_i=\|\nabla u_i\|` and :math:`V_i=\|\nabla v_i\|`.
The derivative of the block in the reference tangent is bounded by
:math:`b_i=B(V_i/2+9m_iU_i/8,U_i/2)`, using the global second and
third derivative bounds :math:`1/2` and :math:`9/8`. Contract with
the moving adjoint before taking the maximum,

.. math::

   H=\max_i|\lambda_i|h_i,\qquad
   D=\max_i(\|\nabla\lambda_i\|h_i+|\lambda_i|b_i).

Taylor's formula gives :math:`Hr^2/2` for the contracted remainder
and :math:`Hrg+Dr^2/2` for its coordinate derivative. The first
derivative term charges the change of slope on the perturbed tangent.

Paired projections and signed readout
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When :math:`u_i=p_i^\top x+a_i` and :math:`v_i=q_i^\top x+b_i`,
the same displacement enters both branches. In input coordinates
the Hessian of channel :math:`i` is

.. math::

   K_i=A_i p_i p_i^\top+B_i(p_i q_i^\top+q_i p_i^\top),
   \quad A_i=\phi''(u_i)v_i,\quad B_i=\phi'(u_i).

For a signed output projection :math:`D` form
:math:`L_j=\sum_i D_{ji}K_i`. Then
:math:`\sum_j |e^\top L_j e|^2
\le\|e\|^2 e^\top(\sum_j L_j^\top L_j)e`. The Gram matrix is
computed with pair weights :math:`(D^\top D)_{ik}`, which retains
cancellation between identical channels. With a scalar moving
adjoint one can instead use the spectral norm of the single signed
sum. Differentiate the coefficients and the adjoint before taking
the corresponding tangent bound.

For :math:`\|e\|\le r`, write
:math:`s_i=r\|p_i\|,t_i=r\|q_i\|`. At :math:`x+\tau e`,
:math:`0\le\tau\le1`, the following bound the changes in the two
coefficients and their reference tangents, divided by :math:`\tau`,

.. math::

   c_i&=9s_i|v_i|/8+t_i/2,\qquad d_i=s_i/2,\\
   c_i'&=(2s_i|v_i|+9t_i/8)U_i+9s_iV_i/8,\qquad d_i'=9s_i U_i/8 .

These use :math:`|\phi''''|\le2`. With :math:`s=\sigma(u)`,
:math:`p=s(1-s)`, this follows from
:math:`\phi''''(u)=p[4(1-6p)+u(1-2s)(1-12p)]` and
:math:`|u|p\le1/\mathrm e`. To bound a Hessian change acting on
:math:`e`, use :math:`l_i=c_i\|p_i\|+d_i\|q_i\|`,
:math:`m_i=d_i\|p_i\|` and

.. math::

   (l_i|p_i^\top e|+m_i|q_i^\top e|)^2\le
   (l_i+m_i)(l_i|p_i^\top e|^2+m_i|q_i^\top e|^2).

Denote the reference gain and the gain of its change per unit
:math:`\tau` by :math:`H_0,H_1` and their tangent counterparts by
:math:`T_0,T_1`. Integrating gives the value and tangent remainders

.. math::

   R&\le (H_0+H_1/3)r^2/2,\\
   R'&\le (H_0+H_1/2)rg+(T_0+T_1/3)r^2/2 .

Here the tangent of the signed linear term is accounted for separately.
The derivative with respect to the displacement integrates with weight
one. The reference tangent integrates with weight :math:`1-\tau`.
For gates wider than 128 hidden channels the forward vector estimate
uses the block bound to avoid quadratic storage.

World and edge grid products
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Write :math:`T_Q=T+\Delta T_Q` for the bilinear product after
pulling its inputs and output into the reference frame. Its direct
defect is :math:`\Delta T_Q(x,y)`. The exact remainder is

.. math::

   h = T(\delta x,\delta y) +
       \Delta T_Q(\delta x,y) + \Delta T_Q(x,\delta y)
       + \Delta T_Q(\delta x,\delta y).

All world products using the same stored tables see one tensor
change. Contract the signed coefficient across nodes, channels and
calls first,

.. math::

   C_{ijk}=\sum_{a,c}\lambda_{aic}\,x_{ajc}\,y_{akc},
   \qquad \delta E_{\rm direct}=\langle C,\Delta T_Q\rangle .

For each triple of degree blocks multiply the corresponding bound
on :math:`\|\Delta T_Q\|_F` by :math:`\|C\|_F` and
:math:`\|\partial_R C\|_F`. At an edge, contract the Fourier
coefficients of orders 1 through 6 with the signed adjoint on that
edge. Differentiating mode :math:`m` with respect to its angle costs
an additional factor :math:`m` times the relative frame speed.
The same speed also multiplies the tensor derivative in the three
mixed terms. Edge angles can differ, so contributions of separate
edges use separate angular bounds.

For a SiLU grid write the exact injection as
:math:`(F_Q-F)(x+\delta x)`. Use the value, Jacobian and twist
estimates above over the entire input ball. The reference map pays
the Taylor remainder of :math:`F(x+\delta x)`. On the sphere a change
of the scalar Taylor center by :math:`\Delta c` can change coefficient
:math:`k\ge 2` by at most
:math:`(k+1)\pi^{1-k}|\Delta c|/4`. This term matters when a grid
receives an already perturbed input.

Normalization and receiver attention
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Let :math:`v` be the centered features,
:math:`d=\sqrt{v^\top Wv+\epsilon}`, :math:`u=v/d` and
:math:`\eta=\delta v/d`. The perturbed denominator is
:math:`d\sqrt{1+t}` where
:math:`q=\eta^\top W\eta` and :math:`t=2u^\top W\eta+q`.
After folding the affine gain into the adjoint :math:`w`, the
contracted remainder is exactly

.. math::

   (w^\top\eta)(f-1)+(w^\top u)(f-1+(t-q)/2),
   \qquad f=(1+t)^{-1/2}.

Use the positive lower bound on :math:`s=\sqrt{1+t}` and the identities

.. math::

   f-1=-\frac{t}{s(1+s)},\qquad
   f-1+t/2=\frac{t^2(s+2)}{2s(1+s)^2}.

These keep the second-order cancellation explicit. Differentiate
both coefficients, including the moving adjoint and the derivative
of :math:`1/d` in :math:`\eta`.

The same remainder has a useful geometric form. Augment the weighted
vectors by the coordinate that contains :math:`\epsilon`,

.. math::

   p=(\sqrt W u,\sqrt\epsilon/d),\quad z=(\sqrt W\eta,0),\quad
   L=p^\top z,\quad \mu=(p+z)/s,\quad D=1-p^\top\mu .

Both :math:`p` and :math:`\mu` are unit vectors. The exact remainder
of the unit-vector map is :math:`(f-1)(z-Lp)-Dp`. Thus with
:math:`h=w^\top u` and :math:`w_\perp=w-hWu` the contracted
remainder is :math:`(f-1)w_\perp^\top\eta-hD`. The radial part has
the bounds

.. math::

   D &= \frac{q-(s-1)^2}{2s}\le\min(2,q/(2s)),\\
   \|D'\| &\le \frac{\sqrt q\|z'\|+
      \min(\sqrt q,(|L|+q)/s)\|(p')^\top z\|}{s^2}.

When :math:`q<1`, maximizing the first expression over positive
:math:`s` also gives :math:`D\le q/(1+\sqrt{1-q})`. For the
derivative, the coefficient of :math:`z'` has numerator
:math:`(1+L)z-(L+q)p`, of norm :math:`s\sqrt{q-L^2}`, over
:math:`s^3`. The other term uses :math:`p^\top p'=0`. The value
radius can also use :math:`\|\mu-p\|=\sqrt{2D}`. The tangent
difference is bounded by

.. math::

   \|\mu'-p'\| \le \|z'\|/s+
   \sqrt{(f-1)^2\|p'\|^2+\|(p')^\top z\|^2/s^2}

by splitting :math:`p'` along and perpendicular to :math:`\mu`.
Undo the weighting with the gain of the diagonal affine map times
:math:`W^{-1/2}`.

Let :math:`C` subtract the mean of the scalar channels. Pull back the
two seeds :math:`C^\top Wu/d` and :math:`C^\top w_\perp/d` and
their coordinate derivatives through the preceding operations. The
identity :math:`w=w_\perp+hWu` also bounds the first remainder
without a third traversal. For either seed :math:`a` the target is

.. math::

   a^\top\delta x,\qquad
   (\partial_R a)^\top\delta x+(\partial_R\delta x)^\top a .

Signed paths meet before applying the norm. At a previous normalization,
attention, frame or local grid, stop and pay its full forward radius.
If :math:`|u^\top W\eta|\le A`, projection onto :math:`p` gives
:math:`s\ge1-A`. Keep the better of this lower bound and the existing
denominator floor.

Joining a normalized branch with its residual
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Every branch that consumes the same normalized input sees one
:math:`\beta=d/d_{\rm new}-1`. Keep a linear map :math:`A`, a
vector :math:`h` and error radii for :math:`e,e'` so that

.. math::

   \delta y &= A\delta x+h\beta+e,\\
   (\delta y)' &= A(\delta x)'+h\beta'+e'.

Both coefficients are frozen at the reference. Their motion is
included in the second error radius. For the normalization itself
with gain :math:`G`, take :math:`A=GC/d` and :math:`h=Gu`. The
remaining product is :math:`G\eta\beta`. For a downstream layer with
reference derivative :math:`J`, multiply both coefficients by
:math:`J` and add the layer's local errors. At an addition, sum the
two signed maps and the two vectors before bounding the result.
Adding the original input replaces :math:`A` by :math:`I+A`.
Only paths with the same normalization source can join this way.

For the grid branch :math:`D[\sigma(Bx_0)\odot T(L,R)]`, define
:math:`(L,R)=Ux+a` and :math:`h_g=\sigma(Bx_0)`. The derivative at
the reference is

.. math::

   Jb=D\big[h_g\odot(T((Ub)_L,R)+T(L,(Ub)_R))
      +h_g(1-h_g)\odot(Bb_0)\odot T(L,R)\big].

The subscript zero selects the scalar degree. The tensor change
:math:`\Delta T_Q` is charged separately, including its action on
the two perturbed inputs. Split :math:`J` into a channel map for
each degree and a residual. The channel map is the average of the
diagonal magnetic blocks for that degree. Bound the residual by the
spectral norm of the matrix of block norms. This follows by applying
the triangle inequality to every output block. With at most 24 input
and output channels per component, also carry the full signed
Jacobian across the additions. Its size is at most :math:`216\times216`.

For the force, differentiate the same three terms of :math:`J`.
For the two expansion arms use :math:`(h_g R)'` and
:math:`(h_g L)'`. For the gate use

.. math::

   [h_g(1-h_g)T(L,R)]' = h_g(1-h_g)T(L,R)'
       +(1-2h_g)h_g'T(L,R).

Writing :math:`J_k=\partial_kJ`, the mixed term costs at most
:math:`\|\sum_k J_k^\top J_k\|_2^{1/2}r`. The remaining sigmoid
tangent after removing the linear term is at most
:math:`uv/4+u^2\|z'\|/8` for logit :math:`z` with perturbation
radii :math:`u,v`. This follows by bounding both the second and
third sigmoid derivatives by :math:`1/4`. Also charge the change
of the tensor on the moving expansion arms and the product of
the two displacements. Only the optional mixed-term refinement
uses at most 88 working bits, still with outward rounding. For wide
maps the two arms are kept together per channel. When the number
of hidden channels times the number of Cartesian coordinates
exceeds 4096, the interpreter uses the separate product-rule bounds.

Set :math:`\ell=C^\top Wu/d`, so that
:math:`\beta=-\ell^\top\delta x+\rho`. The inverse-length remainder
above bounds :math:`\rho` and its derivative. The full representation
uses the gain of :math:`A-h\ell^\top`. For the compact representation
the corresponding Gram matrix differs from :math:`A^\top A` by

.. math::

   \ell v^\top+v\ell^\top,\qquad
   v=\|h\|^2\ell/2-A^\top h .

Its increase in largest eigenvalue is at most
:math:`\ell^\top v+\|\ell\|\|v\|`. The remaining value cost is
:math:`\|h\||\rho|` and the tangent cost is at most
:math:`\|h\|(\|\rho'\|+\|\ell'\|\|\delta x\|)`. For a weighted
output norm, left multiply both :math:`A` and :math:`h` by
:math:`\sqrt W` first.

For a large rank-two correction, let :math:`B=A^\top A`,
:math:`M\ge\|B\|` and try a smaller upper bound :math:`s>M`.
With :math:`R=(sI-B)^{-1}`, conjugation by :math:`R^{1/2}` shows
that a sufficient test for
:math:`B+\ell v^\top+v\ell^\top\preceq sI` is

.. math::

   \ell^\top Rv+\sqrt{(\ell^\top R\ell)(v^\top Rv)}\le1 .

The left side can only increase when :math:`R` is increased in
positive semidefinite order. For an increment :math:`H\succeq0`
the increase in the square root is at least
:math:`\sqrt{(\ell^\top H\ell)(v^\top Hv)}\ge|\ell^\top Hv|`.
The interpreter therefore substitutes

.. math::

   R\preceq\sum_{j=0}^{4}\frac{B^j}{s^{j+1}}
   +\frac{B^5}{s^5(s-M)} .

This follows by summing the geometric series on each eigenvalue.
Alternating :math:`A` and :math:`A^\top` on the two vectors supplies
all three sets of moments, without a dense inverse. A short bisection
keeps only improvements that pass the inequality in ball arithmetic.

Heads with a radial gate
^^^^^^^^^^^^^^^^^^^^^^^^

Write one head of width :math:`m` as

.. math::

   A_i &= C[W_i(\rho\odot x)+b_i],\quad
   d_i=\sqrt{\|A_i\|^2/m+\epsilon},\quad z_i=A_i/d_i,\\
   f_i &= w_i^\top\phi(\gamma\odot z_i+\beta).

Here :math:`C` subtracts the head mean, :math:`\rho` is an invariant
radial feature and :math:`\phi(t)=\alpha t+\kappa\,\mathrm{SiLU}(t)`
with the stored blend coefficient :math:`\kappa`. A prime means a
Cartesian derivative. The map from the shared input displacement to
the head displacement is :math:`M_i=CW_i\operatorname{diag}(\rho)`.
For :math:`g_i=\nabla_{A_i} f_i`, stack all rows of
:math:`g_i^\top M_i` before bounding the first variation. For its
derivative stack the signed sum
:math:`(g_i')^\top M_i+g_i^\top M_i'`. This retains the radial
derivative even at a zero of the gate.

For :math:`\|M_i\delta x\|\le r_i` put
:math:`L_i=\max(\sqrt\epsilon,d_i-r_i/\sqrt m)`. Normalization is
:math:`\sqrt m` times the first :math:`m` components of the unit
vector in the direction :math:`(A_i,\sqrt{m\epsilon})`.
At a unit vector :math:`p` the unit-vector map has derivative gains
at most :math:`1,2/\sqrt3,3` through order three. To see the last two,
write a unit direction :math:`e=ap+t` with :math:`t\perp p`,
:math:`b=\|t\|`. The second derivative on :math:`(e,e)` is
:math:`-2at-b^2p`, of squared norm :math:`b^2(4-3b^2)\le4/3`.
The third derivative on :math:`(e,e,\cdot)` acts on the plane of
:math:`p,t` by

.. math::

   B=\begin{pmatrix}2b^2&4ab\\4ab&2a^2-3b^2\end{pmatrix}

and on its complement by :math:`2a^2-b^2`. Both :math:`3I\pm B`
are positive semidefinite, with determinants
:math:`3-3b^2+6b^4` and :math:`(1-b^2)(15-6b^2)`. This includes
:math:`b=0` by continuity. Polarizing the two equal slots extends
the bounds to independent unit directions.

Drop the head index. Put
:math:`h=\kappa\|w\odot\gamma^2\|_\infty/2`,
:math:`t=9\kappa\|w\odot\gamma^3\|_\infty/8` and
:math:`G=\|C\nabla_z f\|+hr/L`. The chain rule bounds the second
and third derivatives of the composite score by

.. math::

   H=\frac{h+2G/\sqrt{3m}}{L^2},\qquad
   T=\frac{t+6h/\sqrt{3m}+3G/m}{L^3}.

For a moving adjoint :math:`\lambda`, let
:math:`c_i=|\lambda_i|H_i`,
:math:`d_i^*=\|\lambda_i'\|H_i+|\lambda_i|T_i\|A_i'\|`.
Define :math:`U(c)^2=\sum_i c_i\|M_i\delta x\|^2` and
:math:`V(c)^2=\sum_i c_i\|(M_i\delta x)'\|^2`. The contracted
Taylor remainder and its derivative satisfy

.. math::

   |R|\le U(c)^2/2,\qquad
   \|R'\|\le U(c)V(c)+U(d^*)^2/2.

Bound :math:`U(c)` by the spectral gain of the stacked
:math:`\sqrt{c_i}M_i` times the input radius. This sum matters when
one displacement excites several heads equally.

Receiver probabilities
^^^^^^^^^^^^^^^^^^^^^^

Let :math:`p` denote the real-edge probabilities with an additional
null entry for the stabilization constant. For fixed shift,
:math:`J(p)=\operatorname{diag}(p)-pp^\top` on the real edges has
norm at most :math:`1/2`. The difference in Jacobians is bounded by
:math:`3\|\delta p\|`. Let :math:`r_z,g_z` be the logit perturbation
radii and :math:`D\ge\|\delta p\|`. Changing the detached maximum moves
only the null logit, with real-edge column norm at most
:math:`\nu=\epsilon/\min_i w_i` for positive windows. Then

.. math::

   \|\delta p-J\delta z\| &\le R_p=3r_z^2/4+\nu r_z,\\
   \|\partial_R(\delta p-J\delta z)\|_F
      &\le 3Dg_z+(3R_p+D^2)\,\|\partial_R(z+\log w)\|_* .

For the first inequality follow a straight line in the real logits.
The null logit follows their maximum. For a unit test vector :math:`a`
extended by zero on the null entry, :math:`a^\top J a` is the variance
of :math:`a` under the full probability distribution. Its derivative
along that line is

.. math::

   \mathbb E[(a-\mathbb E a)^2(\dot z-\mathbb E\dot z)] .

Here :math:`\dot z` includes the null velocity, also bounded by
:math:`r_z`. The absolute derivative is bounded by
:math:`2r_z\operatorname{Var}(a)\le r_z` on each smooth segment.
Integration therefore covers the quadratic term with room to spare,
including at changes of maximizer. The null column costs an additional
:math:`\nu r_z`.

In the second inequality the star denotes the largest Frobenius norm
over heads. Expand :math:`J(p+\delta p)` through its quadratic term,
this time differentiating with the maximum held fixed as in the
executed backward pass. The weighted sum also pays the product of the
probability and message perturbations and its derivative. The separate
``max_response`` pass restores the derivative of the maximum.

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
:math:`2.52\,10^{-6}` and the upper bound is below :math:`1.083\,10^{-5}`.
Here ``change`` compares to 146 directions at the **same** residual scale.
The 302-direction upper bound is wider than the 146-direction
one. The analysis uses actual moment errors, including stored constants.

Can one nonlocal branch affect the readout?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``--residual-site`` with ``directions``, ``orientation`` or ``report`` to
activate just one exit, numbered from zero in order of first use.
Keep the pose seeds fixed for a comparison across interventions.
``orientation --replay`` checks the original experiment settings.
``report --witness`` takes only the seeds and re-evaluates both poses
with the selected settings.

.. code-block:: bash

   python -m scripts.rotation_orbit.orientation efa --directions 26 > poses.json
   for n in 6 26 146; do
       for site in 0 1; do
           python -m scripts.rotation_orbit.report efa --directions "$n" \
               --residual .01 --residual-site "$site" --orbit --pairs 0 \
               --witness poses.json --bits 192 --format text
       done
   done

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
