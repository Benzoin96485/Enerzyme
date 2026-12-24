Bound the Wigner action of a bond frame
=======================================

An edge frame converts world coefficients to local orders. A small
coordinate error in the frame also affects the derivative used for
forces. To inspect both, provide a positive lower bound :math:`d` on
the length of the vector **entering the chart**.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_tece.yaml \
       --model-symmetry --eval --frame-min-length 1 > tece.json

The same analysis reads live tables from a built model.

.. code-block:: python

   from enerzyme.models.mp.recipe import analyze_symmetry

   report = analyze_symmetry(model, frame_min_length=1.0)
   if "unsupported" in report:
       raise ValueError(report["unsupported"])
   for item in report["frame_bounds"]:
       if item["status"] == "bounded":
           print(item["sites"], item["value_bound"], item["jacobian_bound"])
           print(item["inverse"]["degrees"])
       else:
           print(item["sites"], item["reason"])

An empty list means there were no matching frame operations.
Each entry compares the matrix at one site to an ideal frame on the
**same** edge. Let :math:`W_\ell` be the computed block interpreted in
real arithmetic with its stored constants. The comparison uses a single
proper rotation :math:`V` aligned with the signed unit bond for every
degree. For a unit direction :math:`h` in the chart input, the two bounds
cover

.. math::

   \|W_\ell-D^\ell(V)\|_2,\qquad
   \|\partial_h(W_\ell-D^\ell(V))\|_2 .

The norm on matrices is spectral. A direct sum uses the largest block
bound. Selecting complete signed pairs and taking the plain transpose
cannot increase it. The ``inverse`` entry additionally accounts for the
actual gain on the inverse. In ``axial_linear`` the bounds apply to the
two frame occurrences before channel mixing. For input coefficients
:math:`X`, combine a matrix error :math:`b` and derivative error :math:`c`
as :math:`b\|X\|_F` and :math:`c\|X\|_F+b\|\partial_hX\|_F`.
To get a whole-model rotation defect, account for both orientations,
the change of gauge, intervening maps and every upstream derivative.

Scope and precision
-------------------

* Use the built-in chart, its own length guards and a fixed optional
  axial roll. Supply inputs in the reported floating point dtype.
  If the caller first normalizes the bond, apply its chain rule separately.
  The calculation excludes external frames, autocast, kernel rounding,
  independent random rolls and derivatives across chart switches.
* The recursive three-j calculation supports degrees through six.
  The quaternion Euler path supports degrees one and two. DPA4 also
  reports the conditional ``compiled_fp32_training_cg`` path at degree
  two. Inspect actual dispatch before using that result.
* A module converted from FP32 to FP64 can still hold rounded constants.
  For TECE with :math:`d=1` the degree-two value bound is about
  :math:`1.35\,10^{-7}` after this conversion and :math:`1.01\,10^{-12}`
  when constructed in FP64. Polar and ``axial_linear`` generate their CG
  tables at the input dtype. A bound on stored coefficients alone does
  not include the effects of arithmetic precision.

Construct the comparison frame
------------------------------

For TECE, set ``rotation_type: polar`` on the named Core or next to
``sphere_backend: recursive`` inside the recipe to use a least-aligned
axis. The default ``quaternion`` chart smoothly regularizes the edge
length. Changing the chart leaves the recursive coefficient tables and
inverse degree gains in place. The separate ``sphere_backend: polar``
uses an unscaled adjoint. For a truncated expansion these choices can
have different gains.

In the recursive polar variant the checker can prove proper rotations
with ideal tables, above the :math:`10^{-12}` length clamp and on a fixed
smooth branch. The stored-table calculation still bounds coefficient
errors. TECE's rotary phases also require a separate reflection check.
Compare force drift before applying either change to a checkpoint.

For the polar chart, use the exact frame itself. On unclamped unit
directions :math:`u` the helper axis :math:`h_0` with smallest absolute
component satisfies :math:`\|u\times h_0\|\ge\sqrt{2/3}`.
Normalize that cross product to obtain :math:`x`. The rows
:math:`(x,u,x\times u)` form a right-handed basis with speed at most
:math:`4/d` on each branch. See :ref:`recipe-frame-symmetry` for
cancellation of the transverse roll.

For either quaternion chart start with the blend :math:`B` and notation
in :ref:`recipe-frame-symmetry`. Use the signed basis on both sides
when required. Write :math:`p=B/\|B\|`, :math:`U=R(p)` and
:math:`M=(1-\eta)U+\eta I` for the stored program's Cartesian formula
with the regularized quaternion. Use :math:`e=10^{-7}`,
:math:`\delta=e^2/d^2` and require :math:`30\delta\le1`.
Below a dot denotes a unit directional derivative multiplied by :math:`d`.

From :math:`\|B\|\ge1/3` and :math:`\|\dot B\|\le13`,
:math:`\|\dot U\|\le78`. The bounds on :math:`H(B)` and its derivative
give :math:`\|H(p)\|\le30\delta` and
:math:`\|\dot H(p)\|\le(3\cdot117+9\cdot13\cdot10)\delta`. Thus for
target axis :math:`a` and :math:`w=Uu`,

.. math::

   \|w-a\| &\le 30\delta, & \|\dot w\| &\le 2691\delta,\\
   \|M-U\| &\le 20e^2, & \|\dot M-\dot U\| &\le 2200e^2 .

The second line follows from :math:`\eta\le10e^2` and
:math:`|\dot\eta|\le702e^2`. The correction

.. math::

   K=aw^\top-wa^\top,\qquad
   C=I+K+\frac{K^2}{1+a^\top w},\qquad V=CU

has :math:`Cw=a`, :math:`\|C-I\|=\|w-a\|` and
:math:`\|\dot C\|\le4\|\dot w\|` since the denominator is at least
:math:`3/2`. Replacing :math:`U` by :math:`V` adds at most
:math:`30\delta` to the matrix difference and :math:`14000\delta` to
the scaled derivative difference. The ideal speed is bounded by
:math:`(78+11000\delta)/d`.

Lift through recursive Clebsch–Gordan products
----------------------------------------------

For :math:`n=2\ell+1` reshape the actual three-j tensor into
:math:`T:\mathbb R^n\to\mathbb R^3\otimes\mathbb R^{n-2}`,
and put :math:`A=\sqrt n\,T`. The program forms
:math:`A^\top(M\otimes W_{\ell-1})A`. To bound the distance to an
isometric intertwiner, let :math:`G_i` be the **sum** of the three real
rotation generators on the three tensor legs. Orthogonality identifies
the dual leg with its primal. With :math:`P` the Haar projection onto
invariants, the smallest nonzero eigenvalue of the positive Casimir is
two. Consequently

.. math::

   \|(I-P)A\|_F\le \rho =
   \sqrt{\frac n2\sum_i\|G_i T\|_F^2}.

The projected matrix is a scalar times an isometry by irreducibility.
Its normalized version :math:`A_*` satisfies

.. math::

   \|A-A_*\|_2\le
   \rho+\rho/\sqrt n+\left|\|T\|_F-1\right|
   \le t_\ell=2\rho+\left|\|T\|_F^2-1\right|.

The implementation requires :math:`t_\ell<1`, which also excludes
zero projection. The residual uses exact dyadic entries and outward
integer enclosures for all generator square roots.
Replacing each pair of intertwiners in the recursion contributes a
storage error no greater than

.. math::

   q_\ell=\prod_{k=2}^{\ell}(1+t_k)^2-1 .

The scaled storage derivative is at most :math:`\ell q_\ell s`,
where :math:`s\ge\|\dot M\|`. Both the quaternion and polar matrices
have norm at most one. For :math:`b\ge\|M-V\|`,
:math:`c\ge\|\dot M-\dot V\|` and :math:`s_*\ge\|\dot V\|`,
telescoping the tensor power and differentiating each factor adds

.. math::

   \ell b,\qquad \ell c+\ell(\ell-1)b\max(s,s_*)

to the value and scaled derivative bounds. Divide derivative bounds
by :math:`d` to return to the original units.

Lift through Euler angles and JD tables
----------------------------------------

Euler extraction off the rotation group first replaces :math:`M` by a
rotation. Work after the optional orthogonal chart swap. With
:math:`y=(0,1,0)^\top`, :math:`N(t)=t/\|t\|`, define

.. math::

   n&=N(My),\qquad v=N((M_{32},0,-M_{12})^\top),\qquad r=N(M^\top v),\\
   L(M)&=v r^\top+n y^\top+(v\times n)(r\times y)^\top .

These indices start at one. The recovered angles send :math:`y` to
:math:`n` and :math:`r` to :math:`v`, giving this proper rotation.
The chart swaps rows when :math:`|M_{22}|>0.95`. Along the entire
segment from :math:`M` to :math:`U` the input norms of the three
normalizations exceed 0.99, 0.30 and 0.99 respectively. This uses
:math:`\|M-U\|\le20e^2` and the unit columns of :math:`U`.
From :math:`\|DN\|\le1/\|t\|` and
:math:`\|D^2N\|\le3/\|t\|^2` the first and second derivative bounds
for :math:`n,v,r` are respectively :math:`(2,4),(4,34),(6,184)`.
Hence :math:`\|DL\|\le24` and :math:`\|D^2L\|\le600`.
Since :math:`L(U)=U`, use

.. math::

   \|L(M)-U\| &\le 24\|M-U\|,\\
   \|\dot L(M)-\dot U\| &\le
       24\|\dot M-\dot U\|+600\|\dot U\|\|M-U\| .

Apply the same alignment correction and tensor-power comparison to
:math:`L(M)`. The two JD factors and optional chart restoration cost
at most :math:`q_\ell=(1+\|\Delta J_\ell\|_F)^3-1`. The comparison
tables are the signed Cartesian permutation and its action on the
five orthonormal traceless quadrupoles. The angular speeds sum to
at most :math:`(4+2+6)79/d` by the three normalization bounds.
Differentiating a degree-:math:`\ell` phase costs at most
:math:`\ell` times its angular speed. The storage derivative bound is
therefore :math:`12\cdot79\ell q_\ell/d`.

Inverse gains
-------------

Within each degree compare a diagonal gain :math:`G` to the scalar
midpoint of its extreme entries. Write
:math:`h=(g_{\max}-g_{\min})/2`. If the unscaled errors are :math:`b,c`
in original units, the inverse bounds are

.. math::

   \|G\|_2 b+h,\qquad \|G\|_2 c+h\ell s_*/d .

A nonzero ``spread`` exposes the legacy retained-row gain separately
from the frame error. Its categorical rotation violation stays in the
report.
