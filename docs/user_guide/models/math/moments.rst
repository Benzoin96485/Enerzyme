Densities, moment banks and invariant descriptors
=================================================

A local density adds neighbor contributions first. Products of that sum
include cross terms between distinct neighbors. For example,
:math:`(\sum_j x_j)^2=\sum_j x_j^2+2\sum_{j<k}x_j x_k`.
This is how a descriptor can contain angles without a triplet list.

.. _eq-density:

Build the density before taking products
----------------------------------------

``cartesian_basis``, ``density_product``, ``density_normalize``

For nonnegative multi-index :math:`a=(a_x,a_y,a_z)` of degree :math:`|a|\le L`,
``cartesian_basis`` stores one monomial per index. Combine radial channels
:math:`B`, angular moments :math:`A` and pair channels :math:`p`.

.. math::

   A_a(u)=u_x^{a_x}u_y^{a_y}u_z^{a_z},\qquad
   D_{erac}=B_{er}A_a(u_e)p_{ec},\quad
   \rho_{irac}=\sum_{e\to i} D_{erac}.

``density_product`` returns :math:`D` with :math:`r,a` flattened. Use ``sum_receiver``
for :math:`\rho`. ``density_normalize`` takes a separate scalar density :math:`d`
and divides :math:`x` by :math:`\alpha+\beta d`, with learned coefficients.
Only an exactly zero divisor is replaced by :math:`10^{-9}`.

.. _eq-shell:

Tie the coefficients of one degree
----------------------------------

``shell_filter``, ``shell_mix``, ``shell_gate``, ``shell_scale``, ``shell_decay``

Let :math:`\ell=|a|`. ``shell_filter`` creates a learned bank indexed by degree,
input radial channel, output radial channel and feature channel.
``shell_mix`` contracts the radial index.

.. math::

   Y_{ioac}=\sum_r W_{\ell roc}\rho_{irac},\qquad
   Y^{\rm gate}_{irac}=g_{i\ell c}\rho_{irac}.

``shell_gate`` uses input-dependent factors broadcast over :math:`r`.
``shell_scale`` and ``shell_decay`` multiply by a static learned coefficient
or its windowed, distance-dependent counterpart on edge rows.

.. math::

   D'_{erac}=D_{erac}\,s_{\ell rc},\qquad
   D''_{erac}=D_{erac}\,s_{\ell rc}e^{-d_e/r_0} f_e.

All monomials of one degree use the same map.

.. _eq-invariant-density:

Form rotation-invariant polynomial classes
------------------------------------------

``density_invariants``

A contraction pattern specifies powers :math:`p_{ab}` of pairwise inner
products among :math:`\nu` neighbors. Suppressing radial and channel indices,

.. math::

   I_p=\sum_{j_1,\ldots,j_\nu}\prod_{k=1}^\nu w_{j_k}
   \prod_{a<b}(u_{j_a}^\top u_{j_b})^{p_{ab}},\qquad
   I_{(\ell)}=\sum_{|a|=\ell}\frac{\ell!}{a_x!a_y!a_z!}\rho_a^2 .

The right expression is the two-factor case. Expanding each inner
product gives multinomial coefficients that the symmetrizer collects
by class. The scalar moment passes through as the first feature.

.. _eq-powers:

Keep ordered Cartesian powers
-----------------------------

``cartesian_powers``, ``power_filter``, ``power_mix``, ``power_norm``

Unlike a monomial list, the ordered degree-:math:`\ell` array contains
:math:`3^\ell` entries. :math:`A=(a_1,\ldots,a_\ell)` indexes axes.

.. math::

   P^{(\ell)}_{eA}=w_e\prod_{k=1}^\ell u_{e,a_k},\quad
   Y^{(\ell)}_{iAd}=\sum_c X^{(\ell)}_{iAc}W_{s\ell cd},\qquad
   n_{id}=\sum_{\ell,A}(Y^{(\ell)}_{iAd})^2.

The empty product at degree zero gives :math:`w_e`. ``power_filter`` creates
the bank :math:`W`. ``power_mix`` chooses slot :math:`s` and applies one map per
degree. ``power_norm`` sums squares over the packed component axis
without a square root.

.. _eq-probe:

Mix radial modes and compress moment channels
---------------------------------------------

``mix_modes``, ``normalize_moment``, ``orthonormal_probe``, ``descriptor_calibration``

Each row can carry its own mixing coefficients. Scale a moment by
a supplied mass, then project channels while preserving its degree.

.. math::

   u_c=\sum_k A_{ck}B_k,\qquad
   \hat M_{mc}=M_{mc}/d_c,\qquad
   Y_{ma}=\sum_c \hat M_{mc}P_{ca},\qquad
   z_c=(x_c-\mu_c)/s_c.

``normalize_moment`` does the division directly. Arrange a safe nonzero
mass upstream. ``orthonormal_probe`` initializes :math:`P^\top P=I` for a
learned reduced-width projection and uses the identity at full width.
``descriptor_calibration`` applies the stored mean and scale.

.. _eq-gram:

Measure correlations within and across banks
--------------------------------------------

``channel_gram``, ``cross_gram``

For matching degree blocks, contract only the magnetic components.

.. math::

   G_{cd}=\sum_m X_{mc}Y_{md},\qquad
   g_{cd}=\sqrt{2-\delta_{cd}}\,G_{cd}\quad(c\le d,\ Y=X).

``cross_gram`` flattens the full rectangle. ``channel_gram`` keeps the scaled
upper triangle. Since each off-diagonal entry occurs twice in the full
symmetric matrix, :math:`\|g\|_2^2=\|G\|_F^2`.

.. _eq-bispectrum:

Measure three- and four-factor correlations
-------------------------------------------

``gaunt_bispectrum``, ``vector_tensor_invariants``

Let :math:`G_{mnp}` be the Gaunt table for the selected degrees, built from
the integral of three real harmonics in the descriptor's convention.

.. math::

   B_{abc}=\sum_{mnp}G_{mnp}X_{ma}Y_{nb}Z_{pc},\qquad
   C_{abe}=-v_a^\top Q_e v_b/\sqrt5,\qquad D_{eb}=\|Q_e v_b\|^2 .

``gaunt_bispectrum`` packs independent entries of :math:`B`. For degrees
:math:`(1,1,2)`, ``vector_tensor_invariants`` returns the packed signed cubic
:math:`C` and the quartic :math:`D`. Equivalent permutations in the packed cubic
are represented once with the square root of their multiplicity.

.. _eq-coordinate:

Gate spherical coordinates and extract scalars
----------------------------------------------

``sphc_gate``, ``sphc_invariants``

Repeat each gate over the entire degree segment. To obtain one invariant
per segment, contract that segment with itself to degree zero.

.. math::

   x'_{\ell m}=g_\ell x_{\ell m},\qquad
   I_\ell=\sum_{m,n}C^{00}_{\ell m,\ell n} x_{\ell m}x_{\ell n}.

The real-basis scalar coupling is diagonal. Its sign and normalization
are part of the stored Clebsch–Gordan table.
