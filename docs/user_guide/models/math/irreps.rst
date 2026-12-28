Direct sums and angular coupling
================================

Read @4x0e as four even scalars and @2x1o as two polar vectors. Together
they require :math:`4+2(2\cdot1+1)=10` numbers per row. A rotation acts on
components :math:`m`, a learned linear map acts on copies :math:`c`, and parity
specifies the sign under inversion. See :doc:`../recipe_irreps` for YAML.

.. _eq-ir-layout:

Pack, unpack and extend the representation
------------------------------------------

``irreps_pack``, ``irreps_unpack``, ``irreps_embed``, ``irreps_harmonics``, ``irreps_so3_harmonics``

For block :math:`b` with :math:`C_b` copies of dimension :math:`d_b=2\ell_b+1`, let
:math:`o_b=\sum_{k<b} C_kd_k`. Packing and unpacking use the same address.

.. math::

   x_{o_b+c d_b+m+\ell_b}=X^{(b)}_{mc},\qquad
   E(X)_b=\begin{cases}X_a& a\text{ is the matching input block},\\
   0&\text{no match}.\end{cases}

``irreps_embed`` is a copy and zero-fill skip. It drops extra input blocks.
``irreps_harmonics`` concatenates :math:`Y_0\oplus\cdots\oplus Y_L` with parity
:math:`(-1)^\ell`. ``irreps_so3_harmonics`` uses the same values with every
parity tag set to even for rotation-only programs.

.. _eq-ir-linear:

Mix equivalent copies
---------------------

``irreps_linear``, ``irreps_affine``, ``irreps_linear_rs``, ``irreps_conditioned``

For each representation :math:`\lambda=(\ell,p)` independently,

.. math::

   y^\lambda_{md}=\sum_c W^\lambda_{dc}x^\lambda_{mc}
   +\mathbf1_{\lambda=0e}\,b_d,\qquad
   W^\lambda(a)=\sum_z a_z W^{\lambda,z}.

``irreps_linear`` uses the e3nn linear map. ``irreps_affine`` uses the explicit
block maps with optional scalar bias. ``irreps_conditioned`` mixes maps and
biases by the supplied attributes :math:`a`. ``irreps_linear_rs`` is the rescaled
tensor product with a constant scalar one. :math:`W` here includes the
implementation's path and fan-in factors.

.. _eq-cg:

Decide which products exist
---------------------------

``couple``, ``irreps_fc``, ``irreps_fc_rs``

For two input degrees :math:`\ell,k`, an output degree :math:`L` must satisfy
:math:`|\ell-k|\le L\le\ell+k` and its parity must equal the product of
input parities. With the real Clebsch–Gordan table :math:`C`,

.. math::

   T^{LM}_{uv}=\sum_{m,n} C^{LM}_{\ell m,kn}x^{\ell}_{mu}y^k_{nv},
   \qquad z^{L}_{Mw}=\sum_{p,u,v}W^p_{uvw}T^{LM,p}_{uv}.

``couple`` uses one path and matching channel indices :math:`u=v`, with
orthonormal coupling columns. ``irreps_fc`` sums all compatible or explicitly
listed paths :math:`p` using independent output channels :math:`w`. ``irreps_fc_rs``
rescales the paths by output fan-in and supports scalar biases.
For example @1o times @1o admits @0e, @1e and @2e. A path to @1o
would violate inversion parity.

.. _eq-ir-path:

Tie input and output channels
-----------------------------

``irreps_tp``, ``irreps_channelwise``, ``irreps_depthwise``, ``irreps_depthwise_shared``, ``irreps_uuu``, ``irreps_square``

Use the same :math:`T` as above. The letters in a connection mode identify
which of the left, right and output copy indices must agree.

.. math::

   \text{uvu}:\quad z_{Mu}=\sum_{p,v}w^p_{uv}T^{LM,p}_{uv},
   \qquad
   \text{uuu}:\quad z_{Mu}=\sum_p w^p_u T^{LM,p}_{uu}.

``irreps_tp`` uses per-row external ``uvu`` weights in path order.
``irreps_channelwise`` exposes ``uvu`` and ``uuu`` with external coefficients.
``irreps_depthwise`` preserves the left channel on its paths and reads
external weights. ``irreps_depthwise_shared`` learns a shared bank.
``irreps_uuu`` couples equal copies. ``irreps_square`` uses the same input
twice and can omit redundant exchange paths. Each output slot sums
only its assigned paths. Fixed path normalizations are included in :math:`w`.

.. _eq-ir-symmetric:

Raise the body order
--------------------

``irreps_symmetric``

For correlation order :math:`K` and element attributes :math:`a_z`, a symmetric
contraction uses an invariant coupling tensor :math:`U` for each allowed path.

.. math::

   y^L_{Mc}=\sum_{\nu=1}^{K}\sum_{p,z}a_z W^{\nu p}_{zc}
   \sum_{i_1\ldots i_\nu}U^{\nu p,LM}_{i_1\ldots i_\nu}
   \prod_{r=1}^{\nu}x_{i_r c}.

Here :math:`i_r` includes degree and component. Repeating the same input
allows symmetrization under permutation of the factors.

With a **single scalar attribute** :math:`a_s` on site :math:`s`, the
angular coefficient is shared across sites. It does not require
:math:`a_s=1`. Suppress :math:`L,M` and write :math:`I_\nu=(i_1,\ldots,i_\nu)`.
One way to evaluate the same polynomial is

.. math::

   V^\nu_{c I_\nu} &= \sum_p W^{\nu p}_{1c} U^{\nu p}_{I_\nu}, \qquad P^K=0,\\
   P^{\nu-1}_{s c I_{\nu-1}} &=
   \sum_j \left(P^\nu_{s c I_{\nu-1}j}
       + a_s V^\nu_{c I_{\nu-1}j}\right)x_{sjc},
       \qquad \nu=K,\ldots,1.

The result is :math:`P^0_{sc}`. The first contraction can compute
:math:`P^{K-1}` directly. At each lower order, form :math:`V^\nu`
once per forward call, broadcast it over sites and batch the final dot
products over channels and sites. The gradient includes derivatives
through both :math:`x` and :math:`a`. For example, a radial density
:math:`a_s=\sum_t w(r_{st})` contributes
:math:`(\partial y/\partial a_s)\nabla w(r_{st})` to the coordinate
derivative for every included pair.

.. _eq-ir-gates:

Split factors and gate whole copies
-----------------------------------

``irreps_bilinear_split``, ``irreps_gate``, ``irreps_sigmoid_gate``, ``irreps_scale``, ``irreps_head_mul``

``irreps_bilinear_split`` extracts scalar activations :math:`a`, gate values :math:`g`
and two higher-degree copies :math:`A,B` from a packed projection.

.. math::

   [a,g,A,B]\longmapsto (a,g,A,\mathbf1\oplus B),\qquad
   (s,g,X)\longmapsto (\phi(s),\psi(g_c)X_{mc}).

The split follows the declared copy order. ``irreps_gate`` uses configured
activations with an odd scalar nonlinearity for odd scalars. Its norm
mode evaluates :math:`\phi(\|X\|)X/\max(\|X\|,\epsilon)` with a protected norm.
``irreps_sigmoid_gate`` uses sigmoid gates. Activation normalization can
supply a fixed gain. ``irreps_scale`` multiplies by a supplied scalar or one
value per copy. ``irreps_head_mul`` uses :math:`\alpha_{h(c)}X_{mc}` with the
head partition restarted in each block.

.. _eq-ir-norm:

Compare two copies and normalize a direct sum
---------------------------------------------

``irreps_dot``, ``irreps_norm``, ``irreps_layer_norm``, ``irreps_batch_norm``, ``irreps_rms_norm``, ``irreps_shifted_layer_norm``

Dot and length return one scalar per copy. The component shift
:math:`\delta` and output offset :math:`b` default to zero.
The optional ``smoothing`` radius :math:`s` must be positive with a
finite, normal float32 square. Omitting it sets :math:`s=0`.

.. math::

   D_c=\sum_m X_{mc}Y_{mc},\qquad
   r_c(X;s)=\sqrt{\sum_m(X_{mc}+\delta)^2+s^2}+b .

For a smooth invariant length choose :math:`\delta=0` and :math:`s>0`.
With :math:`b=-s` the gate vanishes at zero. For a single copy,

.. math::

   \nabla r(x;s)=\frac{x}{\sqrt{\|x\|^2+s^2}},\qquad
   \|\nabla^2 r(x;s)\|_2\leq s^{-1}.

This curvature can amplify small numerical errors near zero.

For a single copy of dimension :math:`d=2\ell+1`, let
:math:`u=\delta\mathbf 1_d`. A nonzero :math:`u` selects a direction
when :math:`\ell>0` and breaks inversion on odd copies, including
:math:`0o`. The scalar offset :math:`b` cancels. For an orthogonal
action :math:`T` the reverse triangle inequality gives

.. math::

   |r(Tx)-r(x)|\le\|T^\top u-u\|_2\le 2\sqrt d\,|\delta|.

Small value errors alone give little control over forces. For odd
parity, take :math:`T=-I`, :math:`s=0` and :math:`\delta\ne0`. At :math:`x=0`
the value difference vanishes, yet

.. math::

   \left.\nabla_x\big[r(-x)-r(x)\big]\right|_{x=0}
       =-2u/\|u\|_2 .

The norm of this local derivative defect is two for every nonzero
shift. The coordinate derivative of a full energy also depends on
the surrounding layers.

Write :math:`U` for the field after any even-scalar centering. A shared
denominator per normalization group gives

.. math::

   \hat X_{mc}=\gamma_c U_{mc}/\sqrt{\nu+\epsilon}+
   \mathbf1_{\lambda=0e}\beta_c,\qquad
   \nu=\sum_{bmc}w_{bmc}U_{bmc}^2 .

* ``irreps_layer_norm`` computes a mean square per block over copies and
  components in one row. ``irreps_batch_norm`` uses batch statistics per
  copy, with running statistics at evaluation.
* ``irreps_rms_norm`` shares one scale across a row. Degree-balanced
  averaging gives each degree equal weight, then averages its copies
  and components. The explicit ``block`` variant instead uses
  :math:`w_{bmc}=1/(B d_b^2)` for :math:`B` blocks. The channel-balanced variant
  averages each channel over the degrees where it exists.
* ``irreps_shifted_layer_norm`` centers even scalar channels and uses
  :math:`\nu=\langle r_c(U;0)^2\rangle_c`. Here ``smoothing`` applies
  to the joint RMS denominator, so :math:`\epsilon=s^2`. With
  :math:`\delta=b=0` and :math:`s>0` the implementation contracts squared
  lengths directly, preserving derivatives at zero. If smoothing is
  omitted and the entire row has zero norm, the unscaled row passes
  through. An offset inside the RMS can still introduce a cusp in a
  single length. See the :ref:`XPaiNN trimer control <xpainn-shift>`.

.. _eq-ladder:

Build and recur over a tower of degrees
---------------------------------------

``degree_modulate``, ``degree_scalars``, ``degree_mix``, ``sparse_cg``, ``group_sparse_cg``

``degree_modulate`` lifts sender scalars into angular channels. Extract
:math:`X^0_{0c}` with ``degree_scalars``. ``degree_mix`` applies independent channel
maps, optionally followed by per-degree RMS normalization.

.. math::

   X^{\ell}_{mc}=r_{c\ell}h_{jc}Y_{\ell m}(u_{ij}),\qquad
   Z^\ell_{md}=\sum_c W^\ell_{dc}X^\ell_{mc}.

``sparse_cg`` combines compatible tower paths using learned path scalars.

.. math::

   Y^L_{Mc}=\frac1{\sqrt{|P_L|}}\sum_{p\in P_L}\theta_p T_{cc}^{LM,p}.

``group_sparse_cg`` operates within disjoint channel groups, with paths
:math:`(1,1)\to2`, :math:`(1,2)\to1`, :math:`(2,1)\to1` and :math:`(2,2)\to2`.
Use ``roll_channels`` explicitly to route information between groups.
