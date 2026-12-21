Spherical arrays, SO(2) and grid operations
===========================================

A global spherical array stores :math:`(L+1)^2` rows per atom or edge.
Rotating an edge to a local axis lets the convolution handle one absolute
order :math:`|m|` at a time. The two signs form a real pair. See
:doc:`../recipe_design` to build this operation and :doc:`attention` to weight
the result before summing.

.. _eq-sphere-layout:

Create and address coefficients
-------------------------------

``sphere_seed``, ``zonal_seed``, ``degree``, ``split_degrees``, ``replace_scalar``, ``sphere_to_irreps``, ``irreps_to_sphere``

The global row for degree :math:`\ell` and signed order :math:`m` is
:math:`k=\ell^2+\ell+m`. The seed and replacement operations obey

.. math::

   X_{\ell mc}=\delta_{\ell0}\delta_{m0}x_c,\quad
   Z_{\ell mc}=\delta_{m0}z_{\ell c},\quad
   X'_{00c}=s_c,\quad X'_{\ell mc}=X_{\ell mc}\quad(\ell>0).

``sphere_seed`` fills the scalar only. ``zonal_seed`` fills all zero-order
rows in a **local** array. ``degree`` selects the global slice
:math:`[\ell^2,(\ell+1)^2)`, removing the singleton scalar axis.
``split_degrees`` separates the consecutive blocks of the polynomial
representation using their lengths :math:`2\ell+1`.
For constant width :math:`C`, ``sphere_to_irreps`` and ``irreps_to_sphere`` permute
between :math:`X_{kc}` and flat address
:math:`C\ell^2+c(2\ell+1)+m+\ell`. They do not rotate the features.

.. _eq-rotation:

Go to the bond frame and back
-----------------------------

``rotate``, ``rotate_inv``, ``rotate_transpose``, ``axial_linear``

Write :math:`D_e` for the block-diagonal real Wigner matrix of the chosen
edge frame and :math:`P` for row selection and order packing. Let :math:`R_e=P D_e`.

.. math::

   \tilde X_e=R_e X_e,\quad
   Y_e=I_e\tilde X_e,\qquad Y_e^{\rm T}=R_e^\top\tilde X_e.

``rotate_inv`` uses the backend's return map :math:`I_e`, which can include
degree rescaling. ``rotate_transpose`` uses the literal transpose.
For an orthogonal full basis :math:`R_e^\top R_e=I`. With order truncation
the transpose reconstructs only the retained subspace.

With ``sphere_backend: quaternion`` the return map is
:math:`I_e=G R_e^\top`. Write :math:`M=m_{\max}` and

.. math::

   g_\ell=\sqrt{\frac{2\ell+1}{2\min(\ell,M)+1}},\qquad
   G^{\mathrm{degree}}_{\ell m}=g_\ell,\qquad
   G^{\mathrm{retained}}_{\ell m}=
     \begin{cases}g_\ell&|m|\leq M,\\1&|m|>M.\end{cases}

These are diagonal entries in **global** coordinates after lifting.
For a rotation :math:`Q` and a degree block :math:`D^\ell(Q)`,

.. math::

   [G,D^\ell(Q)]_{mn}=(G_{\ell m}-G_{\ell n})D^\ell_{mn}(Q).

The degree-wise map commutes with every rotation. The retained-row
map fails this test for :math:`M<\ell` whenever a rotation mixes
orders with different gains. For example, at :math:`\ell=2,M=1`,
turning an axial quadrupole through a right angle produces components
of order two. Their gain is one while the axial gain is :math:`\sqrt{5/3}`.
Both modes coincide at full order. The unscaled ``rotate_transpose``
has no such gain. For an executable comparison with DeePMD-kit and a
check that the gain actually participates, see :ref:`dpa4-gain-witness`.

``axial_linear`` works within a single degree, sharing the real matrix
between signs and rotating back.

.. math::

   Y_{mc}=\sum_{n,d}(D^\ell_e)_{nm}\,W^{|n|}_{dc}
   (D^\ell_e X)_{nd}.

.. _eq-degrees:

Project or compare whole degrees
--------------------------------

``so3_linear``, ``degree_projection``, ``degree_gate``, ``degree_dot``, ``degree_bilinear``

Sharing a map over :math:`m` makes it commute with rotations. The SO(3) map
and a supplied radial gate give

.. math::

   Y_{\ell md}=\sum_c W^\ell_{dc}X_{\ell mc}+\delta_{\ell0}b_d,\qquad
   Z_{\ell mc}=g_{\ell c}X_{\ell mc}.

``degree_projection`` uses the bias-free version, with optional RMS
normalization and gain before projection. ``degree_gate`` takes its weights
as input. ``degree_dot`` and ``degree_bilinear`` remove :math:`m` by contraction.

.. math::

   D_{\ell c}=\sum_m X_{\ell mc}Y_{\ell mc},\qquad
   B_{\ell c}=\sum_m (A_\ell X_{\ell m}+\delta_{\ell0}b)_c
   (B_\ell X_{\ell m})_c.

Only the first projection in the bilinear expression carries scalar bias.

.. _eq-orders:

Split and mix order blocks
--------------------------

``so2_split``, ``so2_merge``, ``so2_complex``, ``so2_linear``, ``so2_uv``

In the local layout ``so2_split`` groups the :math:`n_m=L+1-m` degrees at
order :math:`m\ge0`. The zero-order block has :math:`n_0 C` entries. A positive
order has two rows of :math:`n_m C` entries. ``so2_merge`` reverses this reshape.
Write those two rows as :math:`z=x+\mathrm i y`. For positive order,

.. math::

   \begin{pmatrix}x'\\y'\end{pmatrix}=
   \begin{pmatrix}A_m&-B_m\\B_m&A_m\end{pmatrix}
   \begin{pmatrix}x\\y\end{pmatrix},\qquad
   z'_0=W_0 z_0+b_0 .

``so2_complex`` combines the projected rows :math:`(Ax,Ay)` and :math:`(Bx,By)`.
``so2_linear`` implements the complete order map, including optional extra
scalar outputs from order zero. ``so2_uv`` can map between the local
layout and a uniform layout of :math:`L+1` rows per sign for every order.
Its weight convention controls the matrix parameterization. Because
multiplication by :math:`e^{\mathrm i m\phi}` commutes with a complex matrix,
the block respects rotations around the bond.

.. _eq-order-gates:

Modulate the pair and build new orders
--------------------------------------

``so2_modulate``, ``so2_gate``, ``so2_product``, ``dynamic_degree_mix``

``so2_modulate`` multiplies both signs by one supplied weight.
``so2_gate`` activates gate inputs, applying a separate scalar activation
on :math:`m=0` unless ``gate_m0`` is set. ``dynamic_degree_mix`` derives a matrix
from the zero-order radial block :math:`r_0` and mixes degrees at fixed order.

.. math::

   z'_{m\ell c}=w_{m\ell c}z_{m\ell c},\qquad
   z''_{m\ell c}=\sum_k K^{m}_{\ell kc}(r_0)z_{mkc}.

The ``degree`` mode shares :math:`K` across channels. A low-rank channel
factorization writes :math:`K_{\ell kc}=\sum_t A_{\ell kt}B_{tc}`.
For ``so2_product`` the phase of a product determines its output order.

.. math::

   z_a w_b\ \mapsto\ a+b,\qquad
   z_a\overline{w_b}\ \mapsto\ a-b,\qquad
   u_m=s_m\sum_{p\to m}\theta_p T_p(z,w).

Use the conjugate arrangement for negative differences and the real
part at order zero. Per-path weights, allowed pairs and output scales
control the sum.

.. _eq-focus:

Gate and normalize independent feature groups
---------------------------------------------

``sphere_gate``, ``sphere_norm``, ``degree_rms``, ``focus_gate``, ``focus_so2_linear``, ``focus_so3_linear``

``sphere_gate`` uses external gates, one per positive degree and channel.
``focus_gate`` produces the gate logits with a learned map of scalar
features per focus :math:`f`.

.. math::

   y_{00c}=\operatorname{SiLU}(x_{00c}),\qquad
   y_{\ell mc}=\sigma(g_{\ell c})x_{\ell mc}\quad(\ell>0).

``focus_so3_linear`` and ``focus_so2_linear`` use the degree and order maps
above with separate weights :math:`W_f^\ell` and :math:`(A_{fm},B_{fm})`.
``sphere_norm`` uses its named grouping of degrees, scalar centering and
RMS or layer normalization. For a degree-balanced group :math:`S`,

.. math::

   \nu_S=\frac1{|S|C}\sum_{\ell\in S}\frac{\sum_{mc}\bar X_{\ell mc}^2}{2\ell+1},
   \qquad Y_{\ell mc}=\gamma_{\ell c}\bar X_{\ell mc}/\sqrt{\nu_S+\epsilon}
   +\delta_{\ell0}b_c.

A single-degree group gives a per-degree scale, a merged group shares
the denominator. ``degree_rms`` centers scalar channels, uses all degrees
per focus and replaces :math:`\nu+\epsilon` by :math:`\max(\nu,\epsilon)`.
Only retained components enter the sum, with the full :math:`2\ell+1` divisor.

.. _eq-sphere-path:

Choose channels and paths in a tensor product
---------------------------------------------

``weighted_channels``, ``channel_product``, ``axial_product``, ``path_mix``

With :math:`[X\otimes Y]_p` denoting one Clebsch–Gordan path as in :doc:`irreps`,
``weighted_channels`` replicates the basis across channels and
``channel_product`` couples like channels.

.. math::

   Z_{\ell mc}=a_{c\ell}Y_{\ell m},\quad
   U_{LMc}=\sum_{p\to L}w_{pc}[X_c\otimes Y_c]_{pM}.

Weights can be shared across degrees in the first operation or across
channels in the second. ``axial_product`` rotates to the position frame,
selects the sparse degree-one coupling coefficients :math:`C_p`, multiplies
by the radius and rotates the paths back. ``path_mix`` learns a map from
concatenated paths for each output degree.

.. math::

   T_p=\|r\|D_{\rm out}^{-1} C_p D_{\rm in}X,\qquad
   Y_{LMd}=\frac{\sum_{p\to L,c}W^L_{dpc}T_{pMc}}{\sqrt{|P_L|}}.

Here the rotations use the direction of :math:`r\ne0`. For a degree-one
position the Cartesian expression is bilinear,
:math:`T_{pMc}(r,X)=\sum_{m,a} C^{LM}_{\ell m,1a} X_{\ell mc} r_a`.
At the origin evaluate :math:`T_p(r+e_y,X)-T_p(e_y,X)` so the position
derivative still equals the Cartesian contraction with the displacement.

.. _eq-wigner:

Recouple a relative solid harmonic
----------------------------------

``wigner_sum``

Let :math:`H_k` be the scaled degree-:math:`k` solid harmonic of a position,
:math:`H_0=1`, and :math:`a_{ijh}` the supplied head coefficients. A degree-:math:`p`
relative harmonic can be expanded into products on the two endpoints.

.. math::

   Y_i=N\sum_{k=0}^p B_k\left(
   \sum_{j\in S_i}a_{ijh} A_k(V_j,H_k(R_j)),H_{p-k}(R_i)\right).

:math:`A_0` passes values unchanged. The other :math:`A_k` are source tensor
products. :math:`B_k` includes the Wigner 6-j recoupling coefficients and
translation signs, and :math:`N` normalizes output paths. This places the
neighbor sum between the two products. It avoids forming one harmonic
product for every pair.

.. _eq-s2:

Evaluate on a sphere, multiply and project
------------------------------------------

``s2_grid``, ``s2_project``, ``lebedev_product``, ``s2_swiglu``

With grid direction :math:`u_g`, write :math:`T_{gk}=Y_k(u_g)` including layout
and normalization factors. :math:`P` is the configured projection, for
example :math:`P_{kg}=w_g T_{gk}` for orthonormal quadrature.

.. math::

   f_{gc}=\sum_k T_{gk}X_{kc},\quad
   X'_{kc}=\sum_g P_{kg}f_{gc},\qquad
   Z=P[(TA)\odot(TB+s)] .

The first two equations define ``s2_grid`` and ``s2_project``.
``lebedev_product`` uses the last one, splitting the two channel halves
and exploiting even and odd parity. Grid resolution and the retained
band limit determine what survives projection.

For a double-precision test of a latitude–longitude grid, request
``table_dtype: float64`` on ``s2_grid``. The port carries the choice to
``s2_project``. For example, insert the following operations after a
global or local spherical field ``v`` with ``lmax: 2``.

.. code-block:: yaml

   - [samples, s2_grid, v, {normalization: component, resolution: [16, 17], table_dtype: float64}]
   - [activated, silu, samples]
   - [result, s2_project, activated]

Let :math:`B` be the even latitude count, :math:`A` the longitude count,
:math:`\beta_j=\pi(j+1/2)/B` and :math:`g=(j,a)`. Require
:math:`B\ge 2(\ell_{\max}+1)` and :math:`A>2m_{\max}`. A global sphere
uses :math:`m_{\max}=\ell_{\max}`. For the retained columns of the
sampling matrix, the double-precision path computes

.. math::

   w_j=\sin\beta_j
        \sum_{k=1,3,\ldots,B-1}\frac{\sin(k\beta_j)}{k},\qquad
   P_{i,(j,a)}=
        \frac{w_j T_{(j,a),i}}
             {\sum_{j',a'} w_{j'}T_{(j',a'),i}^{\,2}} .

The common quadrature constant cancels. The denominator accounts for
the chosen harmonic normalization. When ``rescale_by_mmax`` is enabled
on a local grid, multiply both tables at degrees :math:`\ell>m_{\max}`
by :math:`\sqrt{(2\ell+1)/(2m_{\max}+1)}` after this step.

Omitting ``table_dtype`` keeps the default table construction. Calling
``model.double()`` cannot recover information rounded away when a table
was built or explicitly cast to single precision. With the option set,
both transforms are built in double precision and cast to the activation
dtype for execution. Model parameters keep their usual dtype. Increasing
resolution can reduce aliasing from ``silu``, which creates modes beyond
the input band limit. See :ref:`recipe-frame-symmetry` for a test that
separates finite-grid error from an exact symmetry requirement.

``s2_swiglu`` uses a grid product of two halves and three scalar banks
:math:`a,b,c`. Only the degree-zero row receives the additive term.

.. math::

   Y_k=\sigma(c)\odot P[(TA)\odot(TB)]_k+
   \delta_{k0}\operatorname{SiLU}(a)\odot b .
