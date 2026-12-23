Check Cartesian tensors and local frames
========================================

Begin with the reported representation of each operand. When an
operation changes the axes, track the transformation of the local
coordinates and the cancellation on returning to the world frame.
This reference extends :doc:`recipe_symmetry`.

Cartesian tensors and packed representations
---------------------------------------------

The report's ``representations`` table distinguishes three ways of
storing tensors. This matters even when two fields have identical shapes.

* A rank-:math:`r` Cartesian moment transforms by :math:`Q^{\otimes r}`.
  For example, a dyad transforms as :math:`(Qu)(Qv)^\top=Q(uv^\top)Q^\top`.
  Contracting two axes removes two factors of :math:`Q` because
  :math:`\sum_i Q_{ia}Q_{ib}=\delta_{ab}`. Symmetrization and removal
  of traces commute with this action. Inversion contributes
  :math:`(-1)^r`. These rules cover the moments in the CAMP example.
* A TensorNet mixed matrix includes a polar vector in the skew part.
  Its inversion is the transpose described above. A full rank-two
  Cartesian moment is even under inversion.
* A packed field carries a direct sum
  :math:`\bigoplus_k\mathbb R^{n_k}\otimes V_{\ell_k,p_k}` in storage
  order. A linear projection mixes copies of the same type with
  :math:`W_k\otimes I_{2\ell_k+1}`. Scalar edge weights may vary from
  edge to edge in a tensor product. Each path still needs
  :math:`|\ell_1-\ell_2|\le L\le\ell_1+\ell_2` and :math:`p=p_1p_2`.
  Iterating this rule and summing paths with invariant species weights
  covers symmetric products. Scalar activations on an odd scalar must
  obey :math:`f(-x)=-f(x)` if the output keeps odd parity.

The MACE and BOTNet readouts check the number of taps, the ordered
representations and the actual projections to even scalars. Replacing a
``1o`` by a ``1e`` keeps the number of components but changes the
required inversion law. Conversely, an ordinary scalar readout cannot
consume a packed tensor just because its flattened width matches.

In the original Equiformer example, the species embedding projects
one-hot inputs into the even scalar slots. Higher degrees start at zero.
The layer normalization uses a blockwise scale proportional to
:math:`(\varepsilon+\operatorname{mean}_{c,m} x_{cm}^2)^{-1/2}` and
centers and shifts only even scalars. These operations preserve the
declared actions. However, ``irreps_so3_harmonics`` assigns even labels
to every degree. The bond direction :math:`u` is polar, so
:math:`Y_1(-u)=-Y_1(u)` violates the local even label. You can require
``SE(3)`` and ``permutation`` on this example. Requesting ``E(3)``
also checks the failed inversion premise.

.. _recipe-frame-symmetry:

Check SO(2) attention in a bond frame
-------------------------------------

Each directed bond fixes one axis. Rotating the two transverse axes
independently on every edge should leave global predictions unchanged.
Request ``gauge`` to check this freedom in the choice of local frames.
Use it alongside ``SE(3)`` for changes of world coordinates.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe example/compiler/attention_so2.yaml \
       --require-symmetry 'SE(3)' --require-symmetry gauge --require-symmetry permutation
   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_esen.yaml \
       --model-symmetry --require-symmetry 'SE(3)' --require-symmetry gauge --symmetry-output Fa

Inspect ``frames`` for the axis convention and the maximum retained
order. In the first recipe, ``0.exchange.local`` is ``covariant``
under a frame change, ``0.exchange.world`` is ``invariant`` and the
output's ``gauge`` is ``certified``. An unresolved premise gives
``unknown`` and a ``gauge_blocker`` pointing into ``values``. A program
without a frame contract rejects a strict ``gauge`` request.

For a deterministic polar chart you can also run

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipes/polar_quadrature.yaml \
       --require-symmetry 'E(3)' --require-symmetry gauge

The chart uses the unit bond :math:`u` above the length clamp,
a least-aligned Cartesian axis :math:`h` and
:math:`x=(u\times h)/\|u\times h\|`. Its rows
:math:`(x,u,x\times u)` form a proper orthogonal frame.
Every choice at a tie differs by a transverse roll. The selected rows
are :math:`\ell(\ell+1)+m` followed at each positive order by
:math:`\ell(\ell+1)-m`, each in increasing degree. The radial map
shares a factor across both signs, and the real channel projections
act on both signs identically. The unscaled inverse is the adjoint.
These facts give the cancellation below with ideal coefficients.
The built-model check also inspects the actual row indices. Derivative
claims are restricted to smooth branches.

Why a change of axes cancels
----------------------------

Write :math:`F_e\in SO(3)` for the world-to-local frame whose second
row is the signed unit bond direction. For a proper rotation :math:`Q`
and a reindexing of edges, any consistent frames satisfy

.. math::

   F'_{\pi(e)} = H_e F_e Q^\top,\qquad H_e\in SO(2).

Here :math:`H_e` fixes the second axis. Let :math:`D` collect the degree
matrices and :math:`P` retain complete signed-order pairs through
:math:`m_{\max}`. Then :math:`z_e=P D(F_e)x_{s(e)}` transforms by the
retained blocks of :math:`D(H_e)`. In a complex basis each order
:math:`m>0` acquires a phase :math:`e^{im\theta_e}`.
An order-preserving map :math:`A_m+iB_m` commutes with this phase.
The :math:`m=0` rows, including extra scalar gates from ``so2_linear``,
carry the trivial action. A reduction over edges requires lifting the
local values to a common frame first.

For example, let :math:`a_{eh}` be receiver softmax of a scalar dot
product plus a radial bias, optionally weighted by a scalar window.
Reindexing the edges permutes these scores and their normalization
groups together. For a local map :math:`M` as above, one attention
head can return

.. math::

   u_{ih}=\sum_{e:\,r(e)=i}D(F_e)^\top P^\top S\,
                 a_{eh}\, M(z_e)_h .

The optional degree scale :math:`S` commutes with the retained order
action. The two occurrences of :math:`H_e` cancel on each edge, giving
:math:`u'_{\pi(i)h}=D(Q)u_{ih}`. This argument requires the same frame
on both paths and differentiable coordinate dependence for forces,
away from zero-length edges and frame singularities.

Under an improper world transformation the transverse change can
include complex conjugation. In general
:math:`\overline{(A+iB)z}=(A-iB)\bar z\ne(A+iB)\bar z`.
For ``so2_linear``, ``focus_so2_linear`` and ``so2_complex``, choose
:math:`A=0,B=1,z=1`. The two sides are :math:`-i` and :math:`i`.
The checker reports ``violated`` on nonzero orders. Restricting the map
to real weights would remove this obstruction. Additional scalar gates
retain their own premises. A proper rotation or a change of transverse
axes still commutes with the complex map.

Similarly a term of ``rotary_dot`` is
:math:`\operatorname{Re}(\bar q k e^{im\alpha})`. Reflection conjugates
both inputs while the invariant angle stays fixed. At :math:`m=1`,
:math:`q=1,k=i,\alpha=\pi/2` the score changes from :math:`-1` to
:math:`1` before scaling. A tied query and key give
:math:`|q|^2\cos(m\alpha)` and pass the local rule. A local violation
does not predict the size of a discrepancy after the readout.

Check the parity of a coupled path
----------------------------------

The global sphere uses parity :math:`(-1)^\ell` at degree :math:`\ell`.
For a degree-:math:`k` solid harmonic coupled to a degree-one input,
the :math:`1\otimes k\to k` path has parity :math:`(-1)^{k+1}`.
This path is allowed in ``wigner_sum``. Select one neighbor and a
vector perpendicular to the displacement. The coupling is proportional
to the infinitesimal rotation of the harmonic about that vector and is
nonzero. For ``path_mix`` at :math:`k=1` this is a cross product of
two polar vectors, which is axial. A linear map selecting the path gives
the wrong sign in a polar output. Keeping only natural-parity paths
removes this particular obstruction.

In ``spin_convolution`` inversion reverses longitude up to a cyclic
shift on an even grid. Cyclic pooling can still distinguish the two
orientations. Put :math:`(1,2,0,\ldots)` on one latitude and use
the same sequence as one kernel, with all other kernels and biases zero.
The nonzero convolution entries are :math:`(5,2,2)` in one orientation
and :math:`(4,4,1)` in the other. For :math:`s(t)=t/(1+e^{-t})`,

.. math::

   s(5)+2s(2)\simeq8.490 \ne 2s(4)+s(1)\simeq8.587 .

After averaging, a group of :math:`g>1` channels with a single
positive entry :math:`t` normalizes that entry to
:math:`(g-1)t/\sqrt{(g-1)t^2+g^2\epsilon}` at unit gain and zero
bias. This is strictly increasing for positive epsilon. A symmetric
kernel such as :math:`(1,1,0,\ldots)` gives a control. Each witness
concerns the local rule with unrestricted parameters. An eventual energy
can lose sensitivity to the affected component.

Bound the regularized Cartesian frame
--------------------------------------

For the two quaternion constructions the length entering the chart
matters. To bound the Cartesian part before lifting to Wigner matrices,
pass a verified positive lower bound for the norm of the vector
**entering the quaternion routine**. If the caller already normalized
it, include that caller's Jacobian separately.

.. code-block:: python

   from enerzyme.models.mp.recipe.spherical_bounds import quaternion_frame_bound

   print(quaternion_frame_bound(min_length=1.0))

Let :math:`r=\|v\|\ge d>0`, :math:`u=v/r` and :math:`a` be the target
unit axis. Work in the chart basis, including the signed permutation
on both sides for DPA4. The recipe constructors use the guard
:math:`e=10^{-7}` and :math:`\lambda=r/\sqrt{r^2+k e^2}` with
:math:`k=1` or :math:`2`. Thus :math:`1-\lambda\le\delta=
\min(1,e^2/d^2)`. Use a fixed roll, a fixed sign branch and a smooth
piece of the blend with clamp threshold at most :math:`2e`. Arbitrary
external lengths and independent random rolls need a separate argument.
For the Cartesian matrix :math:`Q` the helper bounds

.. math::

   \|Qu-a\| &\le \min(2,30\delta+20e^2), &
   \|Q^\top Q-I\| &\le 40e^2,\\
   \|D_v(Qu-a)\| &\le (4000\delta+1500e^2)/d, &
   \|D_v(Q^\top Q-I)\| &\le 10000e^2/d,\\
   \|D_v Q\| &\le 79/d.

Use Euclidean vector norms and spectral matrix norms. Each derivative
bound is for a unit input direction. These estimates leave the
degree matrices to :doc:`recipe_wigner_bounds`. Chart switches and
arithmetic roundoff remain separate. A numerical bound does not
upgrade the model's categorical checks.

**Derivation.** For a quaternion :math:`q` set
:math:`H(q)=q(0,u)-(0,a)q`. Both unnormalized chart quaternions
:math:`b_i` solve :math:`H(b_i)=0` at unit input by substitution.
Replacing :math:`u` by :math:`\lambda u` inside their affine formulas
perturbs each by at most :math:`\delta` and its derivative by at most
:math:`3\delta/r`. Consequently :math:`\|H(b_i)\|\le2\delta` and
:math:`r\|D H(b_i)\|\le7\delta`.

Let :math:`n_i=\sqrt{\|b_i\|^2+e^2}`. Write the aligned blend as
:math:`B=\sum_i \pm w_i b_i/n_i`. The major chart has
:math:`n_i\ge1` and weight at least one half. For the minor chart put
:math:`x=(1-|\lambda u\cdot a|)/2` and :math:`t` equal to the larger
of :math:`x` and the clamp threshold. Then
:math:`n_i\ge\max(2x,e)` and :math:`t/n_i\le2`.
The minor smooth-step weight is at most
:math:`\exp(2-1/t)\le4t^2`. Its absolute derivative with respect to
:math:`x` is at most :math:`2\exp(2-1/t)/t^2\le\min(8,20t)`.
These bounds give :math:`\sum w_i/n_i\le5`,
:math:`\sum w_i/n_i^2\le17` and :math:`r\|DB\|\le5+8=13`.
Applying the product rule to :math:`H(B)` gives

.. math::

   \|H(B)\|\le10\delta,\qquad
   r\|D H(B)\|\le(7\cdot5+2\cdot17+8+40)\delta=117\delta.

Sign alignment gives :math:`\|B\|\ge1/3`. After either one or two
normalizations, :math:`q=B/N` with :math:`N^2=\alpha\|B\|^2+\beta`,
where :math:`(\alpha,\beta)=(1,e^2)` or :math:`(1+e^2,e^4)`.
A fixed axial roll preserves all these norms. Thus
:math:`r\|DN\|\le26`, :math:`r\|Dq\|\le39`,
:math:`\|H(q)\|\le30\delta` and
:math:`r\|DH(q)\|\le(3\cdot117+9\cdot26\cdot10)\delta`.
For :math:`\eta=1-\|q\|^2` we get
:math:`0\le\eta\le10e^2` and
:math:`r\|D\eta\|\le 2\beta\cdot13/N^3\le702e^2`.
Writing :math:`b` for the vector part of :math:`q` and identifying
pure quaternions with vectors yields the claimed bounds by differentiation
of

.. math::

   Qu-a &= H(q)\bar q+\eta(u-a),\\
   Q^\top Q-I &= -4\eta(\|b\|^2 I-bb^\top).

Run a numerical control
-----------------------

Run :download:`verify_frames.py <../../../example/compiler/verify_frames.py>`
from the repository root.

.. code-block:: bash

   PYTHONPATH=. python example/compiler/verify_frames.py

The example changes each transverse angle independently, including a
coordinate-dependent term. It compares energies, forces, global sphere
features, the parameter gradient of :math:`\sum_b E_b+\mathrm{mean}(F^2)`
and the derivative of that loss with respect to each angle. Supplying
frames here is an experimental intervention outside the ordinary model
input contract.

The default and denser EquiformerV2 variants both apply a nonlinearity on
a :ref:`finite grid <eq-s2>`. Even a tiny residual on this batch leaves
the exact rotation and local grid obligations open. A grid in the world
frame alone introduces no dependence on the transverse axes. The
``gated`` control replaces the grid nonlinearities by multiplication
with invariant scalars. It changes the model and serves as a positive
control for the algebraic rules. All variants load the same weights.
