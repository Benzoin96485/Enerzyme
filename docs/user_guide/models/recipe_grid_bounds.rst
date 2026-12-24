Follow grid errors to the energy and forces
=============================================

This page derives the two-sided bounds in :doc:`recipe_nonpolynomial`.
Compare two rotations of a fixed graph in real arithmetic. Express
both results in the original frame. Write :math:`r` for an upper
bound on the norm of a feature change and :math:`g` for the Frobenius
norm bound on its coordinate derivative. All estimates must hold for
every rotation in the stated domain. The reported output bound
includes the two rotations.

How the SiLU transfer works
-----------------------------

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

To keep the small moving radius even when :math:`c` is large,
compare two functions on :math:`-M\le t\le M` separately,

.. math::

   g(t)=\int_0^1 f'(c+st)\,ds,\qquad j(t)=f'(c+t).

The value is :math:`f(c)+t g(t)`. The integral also defines the
divided difference at zero. Interpolate each of :math:`g,j` at the
:math:`d` Chebyshev roots on this interval. The product of their
nodal factors is :math:`2^{1-d} M^d T_d(t/M)`, whose maximum absolute
value is :math:`2^{1-d} M^d`. For :math:`M=0` both errors vanish.
The Lagrange remainder multiplies this maximum by an upper bound
on the absolute :math:`d`-th derivative divided by :math:`d!`.
For :math:`j` this derivative bound is
:math:`(d+1)\pi^{1-d}/4`. For :math:`g` the extra factor
:math:`\int_0^1s^d\,ds=1/(d+1)` cancels the leading integer.

The value comparator has degree :math:`d`. The derivative comparator
has degree :math:`d-1` and multiplies one tangent field. The two
interpolants can differ because each is used in its own bound.
They use the same invariant center at every pose, so the same
bandwidth condition applies to both. At :math:`d=2` the secant
slopes of :math:`g,j` are bounded by :math:`1/4,1/2` respectively
using :math:`\sup|f''|\le 1/2`. These bound the two coefficients
that can cause a quadratic alias at six latitudes.

For :math:`p=\|P\|` and :math:`a=\|S\|` in the weighted norms,
the remainders at two poses contribute at most

.. math::

   C=\frac{pM}{2}\left(\frac{M}{2\pi}\right)^{d-1},\qquad
   b_0=CH,\qquad b_1=(d+1)Ca

to the value and Jacobian defects. Relative to Taylor expansion at
the same center, the factor :math:`2^{1-d}` applies only to these two
remainder terms. The interpreter also tries degree one, takes the
smaller valid bound for each defect and adds stored-table errors.
The certificate needs only the analytic error formula. It never
fits a polynomial to the network's evaluations.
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

Differentiate the stored grid
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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

.. _grid-output-bounds:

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

One perturbation affects every force component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A term :math:`\lambda^\top u` in the energy contributes
:math:`(\partial_R\lambda)^\top u+(\partial_R u)^\top\lambda` to
the coordinate derivative. The same vector :math:`u` enters every
coordinate. For the first term use the operator norm of the matrix
with one row per coordinate. In the second term a single Frobenius
radius on :math:`\partial_R u` already includes every coordinate.

Several terms can also share the output direction. Given maps
:math:`A_i` and :math:`\|u_i\|\le r_i`, for any positive :math:`p_i`
and any unit Cartesian direction :math:`v`, Cauchy–Schwarz gives

.. math::

   \left|v^\top\sum_i A_i u_i\right|^2
   \le \left(\sum_i p_i\right)
       \sum_i\frac{r_i^2}{p_i}\|A_i^\top v\|^2.

Take the operator norm of the horizontal concatenation of
:math:`r_i A_i/\sqrt{p_i}`, multiplied by
:math:`\sqrt{\sum_i p_i}`. Use upper endpoints of
:math:`p_i=r_i\|A_i\|_F` and skip proved zero terms. For wide
traces the sum of Frobenius bounds remains valid. This estimate
allows arbitrary dependence among the inputs. For example, four
unit disturbances along orthogonal axes give a joint bound of
two even when all four attain their maxima.

Two slices of one input
-------------------------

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
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
-----------------------------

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

For each triple of degree blocks use the corresponding bound on
:math:`\|\Delta T_Q\|_F`. Both input legs share a synthesis
matrix. Thus :math:`(\Delta T_Q)_{ijk}=(\Delta T_Q)_{ikj}`.
Add the coefficients of exchanged blocks before taking a norm,
and use the symmetric part within a diagonal block. For a scalar
value multiply by the Frobenius norm of the resulting coefficient.
For the derivative use the common Cartesian direction above.
Inside the network, stack the contracted channel weights and
coordinate tangents as rows of :math:`Z` with one column per
input coefficient pair. Then
:math:`\|Z(\Delta T_Q)^\top\|_F\le\|Z\|_2\|\Delta T_Q\|_F`.

At an edge, contract the Fourier
coefficients of orders 1 through 6 with the signed adjoint on that
edge. Differentiating mode :math:`m` with respect to its angle costs
an additional factor :math:`m` times the relative frame speed.
The same speed also multiplies the tensor derivative in the three
mixed terms. Edge angles can differ, so contributions of separate
edges use separate angular bounds.

For a product of two slices, collect the two terms quadratic in
the displacement as :math:`T_Q(\delta x,\delta y)`. The rotation
preserves the gain of :math:`T`. For the remaining mixed terms
contract the adjoint with the fixed factor first. Stack the two
arms in :math:`v=(y,x)`. Let :math:`s_{oij}` bound the Frobenius
norm of the defect on output band :math:`o` and input bands
:math:`i,j`. A bound on the joint coefficient of the displacement
is

.. math::

   K^2=\sum_i\left(\sum_{o,j}s_{oij}
       \sqrt{\sum_c\|\lambda_{oc}\otimes v_{jc}\|_F^2}\right)^2 .

Replace each tensor product under the square root by its derivative
to obtain :math:`K_1`. The implementation computes the squared norm
without materializing that derivative,

.. math::

   \|(\lambda\otimes v)'\|_F^2 &=
   \|\lambda'\|_F^2\|v\|^2+\|\lambda\|^2\|v'\|_F^2\\
   &\quad+2\langle(\lambda')^\top\lambda,(v')^\top v\rangle .

The mixed terms cost at most :math:`Kr` and :math:`Kg+K_1r`
before the separate charge for motion of the local angle. The
signed cross term vanishes from the squared norm only when the
two contracted velocities are orthogonal.

For a SiLU grid write the exact injection as
:math:`(F_Q-F)(x+\delta x)`. Use the value, Jacobian and twist
estimates above over the entire input ball. The reference map pays
the Taylor remainder of :math:`F(x+\delta x)`. On the sphere a change
of the scalar Taylor center by :math:`\Delta c` can change coefficient
:math:`k\ge 2` by at most
:math:`(k+1)\pi^{1-k}|\Delta c|/4`. This term matters when a grid
receives an already perturbed input.

In the SiLU injection the adjoint motion multiplies one value
defect per channel. The input motion multiplies the transposed
Jacobian defect applied to the adjoint. These two families of
vectors enter the common Cartesian estimate together. Changes of
the input tangent and of the edge frame have separate charges.

One world rotation for the entire molecule
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The direct contribution from **all** bilinear world products is
a low-degree trigonometric polynomial. Stack the signed energy
coefficient and its Cartesian derivatives into :math:`A_t` for
each distinct stored tensor :math:`T_t`. Orthogonality identifies
the input covectors with vectors. Up to replacing :math:`Q` by its
inverse, the orientation-dependent part is

.. math::

   H(Q)=\sum_t A_t\,D(Q)^{\otimes 3}\operatorname{vec}(T_t),
   \qquad Q=Y(\alpha)X(\beta)Y(\gamma).

Here :math:`D` contains degrees zero through two, with the degree-two
action represented by rotating symmetric traceless matrices. Each
Euler angle has trigonometric degree at most six after the three
actions. The same holds for the force rows because the orientation
is fixed during coordinate differentiation. The reference term
:math:`H(I)` cancels in a comparison of two poses.

Evaluate on 13 equidistant points per angle. In one variable the
interpolant uses

.. math::

   h(t)=\sum_{j=0}^{12}h(2\pi j/13)\,
        \frac{1+2\sum_{k=1}^6\cos\big(k(t-2\pi j/13)\big)}{13}.

This identity follows by summing the 13 roots of unity for each
frequency difference. Apply it on the three axes with interval
arithmetic to obtain an even lattice of :math:`m` points per turn.
The second half of the middle circle repeats entries of the first
half with both outer angles shifted by :math:`\pi`.

Subtract any constant vector :math:`c`, choosing the lattice
midrange for the energy and the mean of the interpolation samples
for the force. For either observable a **half-diameter** bound is

.. math::

   \tfrac12\sup_{Q,P}\|H(Q)-H(P)\|
   \le \sup_Q\|H(Q)-c\|
   \le \sec^3(6\pi/m)\max_{\rm lattice}\|H(Q)-c\|.

To see why the factor is necessary, project a vector peak onto its
unit direction. Normalize the resulting real polynomial of degree
:math:`d` in one angle so that its absolute maximum is one at zero
with positive sign. It is at least :math:`\cos(dt)` for
:math:`0\le t\le\pi/d`. Otherwise shift the cosine peak a little
to the left and raise its amplitude slightly. Keep its value below
one at zero and above the polynomial at the offending interior
point. The difference alternates signs at the :math:`2d` extrema
of the shifted cosine, with three zeros in the interval containing
zero. This exceeds the maximum of :math:`2d` distinct zeros of a
nonzero degree-:math:`d` trigonometric polynomial. Reflecting the
argument covers the other side. The nearest grid point is at most
:math:`\pi/m` away. Apply this estimate one angle at a time.

Only the final two-pose comparison uses this centering. A comparison
with a fixed reference and the intermediate projections keep their
one-pose bounds. The implementation takes the smaller of the
degree-block and Euler estimates and skips the latter if even the
24-point lattice exceeds the memory allowance. This argument applies
to the direct bilinear term. Nonlinear remainders, edge-frame angles
and finite-precision execution need their own treatment.


Continue to :doc:`recipe_normalization_bounds` for the interaction
with a skip connection, normalization and attention.
