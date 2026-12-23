Bound normalization and receiver attention
============================================

Continue the calculation in :doc:`recipe_grid_bounds`. A change of
radial scale and a change perpendicular to a feature vector can
enter the energy very differently. Keep them separate until their
contributions can be contracted with the energy adjoint. A prime
denotes the derivative with respect to Cartesian coordinates.
Use Euclidean norms for features and Frobenius norms for arrays
of derivatives, unless otherwise stated.

A shared denominator
----------------------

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
from these two results. For either seed :math:`a` the target is

.. math::

   a^\top\delta x,\qquad
   (\partial_R a)^\top\delta x+(\partial_R\delta x)^\top a .

Signed paths meet before applying the norm. At a previous normalization,
attention, frame or local grid, stop and pay its full forward radius.
If :math:`|u^\top W\eta|\le A`, projection onto :math:`p` gives
:math:`s\ge1-A`. Keep the better of this lower bound and the existing
denominator floor.

Keep the two perturbations together
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Write :math:`e=w_\perp^\top\eta` and :math:`c=f-1+L`. The
remainder above equals :math:`-Le+ce-hD`. A single displacement
can change both :math:`L` and :math:`e`. To bound the leading
product choose a positive constant :math:`a` to balance their
individual upper bounds and put :math:`v=(e,aL)`. Then

.. math::

   |Le|\le \frac{\|v\|^2}{2a}, \qquad
   \|(Le)'\|\le\frac{\|v\|\,\|v'\|_2}{a}.

The second inequality applies the two-row Jacobian to the swapped
vector :math:`(aL,e)` by transposition. The scale stays fixed
through this differentiation. In addition to the two original
projections evaluate :math:`e+aL` and :math:`e-aL`. Divide the
latter two bounds by :math:`\sqrt{2}` for unit directions. A line
among the four is within :math:`\pi/8` of the maximizing direction.
Thus the largest projected bound times :math:`\sec(\pi/8)` bounds
the norm. This also works for the operator norm of :math:`v'` by
choosing a maximizing left singular vector. The remaining terms
:math:`ce-hD` and their derivatives still pay their full costs.

Joining a normalized branch with its residual
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
~~~~~~~~~~~~~~~~~~~~~~~~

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
~~~~~~~~~~~~~~~~~~~~~~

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
