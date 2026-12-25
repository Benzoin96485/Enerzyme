Bound a spherical SiLU path
============================

A finite grid can integrate a product exactly while SiLU produces
arbitrarily high angular frequencies. To quantify the effect, choose a
radius for the **input coefficients** of a complete path. The checker
uses the model's stored sampling matrix :math:`S`, channel map :math:`f`
and projection :math:`P`. It leaves the model and the categorical
:doc:`symmetry checks <recipe_symmetry>` unchanged.

Run the check
-------------

Install the optional ``python-flint`` package for interval arithmetic.
Start with a named model. The first command prints one line per
supported path. The second records a detailed budget in
``evidence.local_bounds.spherical_quadrature``.

.. code-block:: bash

   enerzyme certify equiformer_v2 --init-seed 105 --spherical-radius 1
   enerzyme certify dpa4 --init-seed 105 --spherical-radius 1 --json --output bounds.json

Replace ``--init-seed 105`` with ``--checkpoint model.pt`` to check your
stored weights. You can also inspect the sites of a built model directly.

.. code-block:: python

   from enerzyme.models.mp.recipe import analyze_symmetry

   report = analyze_symmetry(model, spherical_radius=1.0)
   if "unsupported" in report:
       raise ValueError(report["unsupported"])
   for key, site in report.get("spherical_quadrature", {}).items():
       if "silu_bound" in site:
           print(key, site["silu_bound"])

For a bounded site let :math:`F(X)=P f(SX)`. The group is SO(3) on a
world sphere and SO(2) in a bond frame. For all group actions :math:`U`
on inputs and :math:`V` on outputs and :math:`\|X\|_F\le R` the two
reported bounds satisfy

.. math::

   \|F(UX)-VF(X)\|_F &\le B_0 &&\text{(value_bound)},\\
   \|DF(UX)U-VDF(X)\|_{\rm op} &\le B_1 &&\text{(jacobian_bound)}.

The derivative uses the operator norm between Frobenius spaces.
Read ``scope`` before applying the radius or either bound.

* ``channel`` covers a single input column and the corresponding output.
* ``channel_pair`` covers two columns from disjoint halves of a split
  and their single gated output :math:`x\,\mathrm{SiLU}(y)`.
* ``joint`` covers all columns together, including every input of an
  initial concatenation. Bias-free channel maps use the actual weights.

Each claim is for one node or edge. Prove the radius upstream before
using it for the whole model. For instance, a per-channel radius of one
does not justify a joint radius of one. Repeated independent channel
bounds on values combine by the square root of the sum of squares.
Unsupported maps or layouts leave an explicit reason or no bound.
The supported degree is two with full orders on the sampled sphere.
The calculation excludes runtime casting, kernel rounding and frame
switches. It does not establish an energy or force tolerance by itself.

At a positive ``spherical_radius`` the SiLU report also tries a
``witness``. For :math:`s=\min(R,1)` it places
:math:`s(1,2,0,1,2,-1,1,-2,2)^\top/8` in the first column, or the
first column of each half for a gate. Even the two-column input has
squared norm :math:`40s^2/64\le R^2`. Rotate about the polar axis
with cosine :math:`3/5` and sine :math:`4/5`. The interval evaluation
returns lower bounds on the value discrepancy for stored matrices
(``stored_lower``) and the ideal finite rule (``ideal_lower``) or a
reconstructed comparison rule (``reference_lower``). Only the first
quantity witnesses a failure of the actual stored map. A positive
ideal value witnesses a defect even with exact tables.
Zero is inconclusive. No claim is made that a preceding layer can
produce this particular input.

Read the error budget
---------------------

For the default :math:`6\times7` EquiformerV2 world grid at :math:`R=1`
with FP32 tables, typical upward bounds are 0.0511 on the value and
0.179 on the derivative. The corresponding local bounds are 0.0240
and 0.112. The world value bound includes about 0.00866 from polynomial
aliasing, 0.0424 from the residual and 0.00000982 from the stored tables.
Printing the components makes it possible to decide whether increasing
table precision alone is useful.

* ``alias_*`` bounds the rotation defect of a polynomial comparison map.
  The checker either uses known exact moments or encloses the discrepancy.
* ``remainder_*`` bounds the difference between SiLU and that comparison
  on both sides of the rotation. The network still executes SiLU.
* ``table_*`` accounts for both stored matrices relative to their comparison
  entries. The final bounds sum the three terms before outward conversion
  to binary64.

For a local path the comparison for the derivative can be integrated
from zero to obtain an intertwiner :math:`G` with
:math:`\|DF-DG\|\le B_1/2` and :math:`\|F-G\|\le RB_1/2`.
Both order generators have norm :math:`M=2`. Therefore the derivative
of :math:`V_\theta^{-1}F(U_\theta X)` has norm at most
:math:`MRB_1` per radian (``twist_bound``). A coordinate bound still
needs the frame's angular speed.

Comparison on the ideal grid
----------------------------

Use the ideal positive weights normalized to mass one. Write
:math:`s=\|S_*\|_{2\to\infty}`,
:math:`a=\|S_*\|_{2\to L^2(w)}`,
:math:`p=\|P_*\|_{L^2(w)\to2}` and :math:`b=sR`.
The ideal Gram matrix is diagonal by exactness through degree four.
Reading off its largest column norms and using the addition theorem
for the row norms gives

.. math::

   (s,a,p)=
   \begin{cases}
   (1,1/\sqrt3,\sqrt{15}) & \text{component on latitudes or norm on Lebedev},\\
   (3/\sqrt{4\pi},1/\sqrt{4\pi},\sqrt{4\pi}) & \text{integral},\\
   (\sqrt3,1/\sqrt3,5\sqrt3) & \text{component on Lebedev}.
   \end{cases}

For :math:`\phi(t)=t/(1+e^{-t})` compare against :math:`t/2+c t^2`.
The value and derivative can use different constants. On :math:`[0,b]`
the following even functions decrease from :math:`1/4` and :math:`1/2`
respectively, by concavity of :math:`\tanh` on the positive half-line.

.. math::

   u(t) &= \frac{\phi(t)-t/2}{t^2}=\frac{\tanh(t/2)}{2t},\\
   v(t) &= \frac{\phi'(t)-1/2}{t}=u(t)+\frac{1-\tanh^2(t/2)}4.

Choose :math:`c` as the midpoint of the range of :math:`u` for the
value, and :math:`2c` as the midpoint for :math:`v` for the derivative.
Since :math:`\|S_* X\|_{L^2(w)}\le aR` the respective remainder terms
are bounded by :math:`paRb(1/4-u(b))` and :math:`pab(1/2-v(b))`.

A quadratic comparison requires exactness through six. With six
latitudes and at least seven longitudes the world rule misses just
one moment. Longitude averaging removes nonzero modes. In the remaining
polynomial of :math:`y=\cos\beta`, only :math:`y^6` can alias. The
:math:`\sin(7\beta)/64` term of :math:`\sin\beta\cos^6\beta` samples
as :math:`\sin(5\beta)/64`. Its moment error is
:math:`(1/5-1/7)/64=1/1120`. All three legs must have degree two.
For component normalization the degree-two row inner product is
:math:`P_2(\hat n\cdot\hat n')/3`. Its leading coefficient in the two
latitudes is :math:`(1-\cos\Delta\alpha)^2/2`. Cubing and averaging
over the longitude difference gives the squared norm of the leading
triple tensor, :math:`\binom{12}{6}/512=231/128`. Including the dual
factor 15 and both orientations gives

.. math::

   A=\frac{30}{1120}\sqrt{\frac{231}{128}},\qquad
   B_{0,\rm alias}\le A|c|R^2,\qquad B_{1,\rm alias}\le 2A|c|R.

Integral normalization multiplies :math:`A` by
:math:`\sqrt{15/(4\pi)}`. The local circle integrates this product
exactly at seven longitudes.

Higher degrees and channel mixing
---------------------------------

For a single SiLU the checker also tries an exactly integrated polynomial
of degree :math:`\max(1,2d)`, with :math:`d=\lfloor(t-2)/4\rfloor` for
guaranteed order :math:`t`. The partial fraction expansion of the even
part is :math:`2\sum_{j\ge0} z^2/(a_j^2+z^2)` for
:math:`a_j=(2j+1)\pi`. A finite geometric expansion gives the first
bound in each minimum below. For the second, put
:math:`q_j=b^2/(\sqrt{a_j^2+b^2}+a_j)^2` and :math:`q=q_0`.
The coefficient of :math:`T_{2k}(z/b)` in term :math:`j` is
:math:`-4a_j(-q_j)^k/\sqrt{a_j^2+b^2}` for :math:`k\ge1`.
Use :math:`\sum_j q_j\le b^2/32`. For the derivative regroup
:math:`T'_{2k}=4k\sum_{h=1}^k T_{2h-1}` before truncation and use
:math:`|\sum_{k\ge h} k(-q_j)^k|\le h q_j^h`. This yields

.. math::

   r_0 &= \min\left\{\frac{b^2}{4}(b/\pi)^{2d},
          \frac{b^2 q^d}{8(1-q)}\right\},\\
   r_1 &= \min\left\{\frac{(2d+2)b}{4}(b/\pi)^{2d},
          \frac{b q^d}{2}\left(\frac{d+1}{1-q}+
          \frac{q}{(1-q)^2}\right)\right\}.

The two contributions are :math:`2pr_0` and :math:`2pa r_1`.
The linear comparison :math:`z/2` gives fallback bounds
:math:`r_0\le b/2,\ r_1\le7/8`. The smaller valid bound wins separately
for each quantity.

For a chain of maps, propagate bounds :math:`L,H,K` on its first three
derivatives. A linear map multiplies them and the input radius by
:math:`\|(W^\top W)^4\|_\infty^{1/8}` or the corresponding bound on
the smaller Gram matrix. SiLU has first three derivative bounds
:math:`l=\min(11/8,(1+b)/2),1/2,9/8` on the current ball. With
:math:`g` the logistic function, use :math:`g'\le\min(1/4,e^{-|z|})`,
:math:`g''=g'(1-2g)` and :math:`g'''=g'(1-6g')`. Then

.. math::

   (L,H,K)\gets(lL,\ lH+L^2/2,\ lK+3LH/2+9L^3/8).

For the split product :math:`x\phi(y)` use
:math:`(bl,l+b/2,3/2+9b/8)` by the product rule. Taylor comparison at
zero gives remainder contributions bounded by

.. math::

   2paR\min(L,Hb/2,Kb^2/6),\qquad 2pa\min(L,Hb,Kb^2/2).

Omit the cubic remainder terms when quadratic comparison is unavailable.
For the split gate one can also use
:math:`|x(\phi(y)-y/2)|\le\|(x,y)\|^3/8` and
:math:`\|D[x(\phi(y)-y/2)]\|\le\|(x,y)\|^2/2`.

For a higher-order gate multiply the scalar approximation by :math:`x`.
The value residual is bounded by :math:`|x| r_0`. The two derivative
entries have errors at most :math:`r_0` and :math:`|x| r_1`. The
contributions are therefore

.. math::

   2paRr_0,\qquad 2pa\sqrt{r_0^2+b^2r_1^2}.

For :math:`d\ge1` this comparison has pointwise degree :math:`2d+1`.
Its product with the output harmonic reaches degree :math:`4d+4`.
Value and derivative comparisons can choose their degrees separately.

Signed Lebedev rules and angular bands
--------------------------------------

The 26-point rule uses its analytic weights. For other packaged rules
the checker builds a comparison rule from the points and weights.
For each group it checks that all signed permutations occur once,
averages corresponding axis lengths and weights, and normalizes the
representative. Rounded coordinate labels serve only to propose groups.
If the layout check fails it uses each normalized direction directly.
The ``moments.reference`` field records the choice. Both stored matrices
are always compared entry by entry to the chosen rule, including the
effect of moving points or changing weights. The advertised order only
sets a search limit, with degree four included even on the six axes.

Let :math:`\sigma` denote uniform probability measure on the sphere,
:math:`Q=\sum_i w_i\delta_{n_i}` the comparison rule, and
:math:`Y_{\ell m}` probability-orthonormal harmonics. Define

.. math::

   e_\ell^2 &= \sum_{m=-\ell}^\ell
     |(Q-\sigma)Y_{\ell m}|^2,\qquad
   \eta_t^2=\sum_{\ell=0}^t e_\ell^2,\\
   \tau &= \sum_i |w_i|,\qquad \nu=\sum_i\max(0,-w_i).

Arb encloses these moments using the associated Legendre recurrence
starting from :math:`(x+iy)^m(2m-1)!!`. For complete comparison orbits,
reflections and quarter turns leave only real moments of even degree
with :math:`m` divisible by four. Three cyclic choices for the polar
axis then suffice. No cancellation is assumed for stored matrices.

For the discrete norm use probability weights :math:`|w_i|/\tau`.
Write :math:`a_0,p_0` for the continuous entries in the table above
and :math:`h` for the largest projection column norm before weighting,
:math:`\sqrt{105}` for norm and :math:`\sqrt{459}` for component.
Squared linear responses have degree at most four. Parseval bounds
the quadrature error by :math:`\eta_4` times their continuous norm.
Replacing :math:`w_i` by :math:`|w_i|` costs at most twice the negative
mass times their maximum. Thus with :math:`\delta=\eta_4+2\nu` use

.. math::

   a\le\min\left(s,\sqrt{(a_0^2+s^2\delta)/\tau}\right),\qquad
   p\le\min\left(\tau h,\sqrt{\tau(p_0^2+h^2\delta)}\right).

To bound aliasing, let :math:`G` be the projected integrand for the
true activation or a fixed unit tangent. Let :math:`G_k` be any
comparison integrand supported through degree :math:`2k`, including
the projection factor. Use :math:`\|G-G_k\|_{L^2(\sigma)}\le h r_k`
and :math:`\|G\|_{L^2(\sigma)}\le h M`. Here :math:`M=La_0R` for values
and :math:`M=La_0` for derivatives. Obtain :math:`r_k` by replacing
the discrete synthesis bound :math:`a` by :math:`a_0` in the pointwise
remainder estimate before projection. Uniform scalar remainders already
bound the probability norm.

The degree-zero discrepancy rescales an equivariant integral and
cancels under rotation. On degrees above :math:`2i` every lower-degree
comparison has zero projection. Define

.. math::

   \rho_i &= \min(\{M\}\cup\{r_k:k\le i\}),\qquad
   D_{ij}=\sqrt{\sum_{\ell=2i+1}^{2j} e_\ell^2},\\
   C_0 &= 0,\qquad C_j=\min_{0\le i<j}(C_i+D_{ij}\rho_i).

By Cauchy–Schwarz on each band, :math:`h C_j` bounds the discrepancy
on degrees one through :math:`2j` of the true integrand. Charge the
distance from :math:`G` to :math:`G_j` once across that prefix. Both
orientations together cost at most :math:`2h(C_j+D_{0j}r_j)`.
The checker adds the discrete remainder and table error, then minimizes
the total separately for each quantity. A finer grid can have a larger
bound when coefficient storage or moment errors dominate.

Stored constants
----------------

Bound sampling error by the largest row norm :math:`e_s` of
:math:`S-S_*` and projection error by the sum :math:`e_p` of column
norms of :math:`P-P_*`. The ideal rows, weights and comparison bounds
use outward interval arithmetic. For :math:`L,H` on the enlarged ball
:math:`(s+e_s)R` and :math:`\|f(z)\|\le C\|z\|`, take
:math:`C=L` or :math:`\min(L,1)` for a single SiLU. Expanding
:math:`P\,Df(SX)S` one factor at a time gives

.. math::

   B_{0,\rm table}&\le 2R[e_p C(s+e_s)+pL e_s],\\
   B_{1,\rm table}&\le 2[e_p L(s+e_s)+p e_s(L+aHR)].

The first term in each line changes the projection. The remaining terms
cover the sampling matrix and the argument of the pointwise derivative.
