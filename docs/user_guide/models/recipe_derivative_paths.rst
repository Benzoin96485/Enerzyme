Follow coordinate derivatives through a model
=============================================

Start from the ``derivatives`` section described in :doc:`recipe_gradient`.
The examples here follow fragment membership, graph cutoffs, angular
products and polar fields. The force contract holds on a fixed smooth
branch. A discrete choice also needs a check of the corresponding
group action and of continuity at a switch.

Trace a coordinate derivative
-----------------------------

Start with the energy operands. For example, the following query separates
the discrete assignment of atoms to fragments from the coordinates that
determine a fragment distance.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import analyze_symmetry

   report = analyze_symmetry(build_model("visnet_lsrm", verbose=0).eval())
   ad = report["derivatives"]
   for key, state in ad["coordinate_activity"].items():
       node = report["values"][key]
       if node["rule"] == "fragment" and node["operation"] in ("membership", "input"):
           print(key, state, node["inputs"])

``tracked`` means that a continuous input path from ``Ra`` exists in
the source graph. Its derivative can still vanish. ``fixed`` covers
external data held constant and quantities computed from those data alone.
``discrete`` marks derived indices and masks held fixed on the current
branch. ``unknown`` flags missing information. Every live operand still
needs its own derivative contract. The labels describe structural dependence
even when a reverse rule drops a term.

**Embedding and readout.** A species table and the totals :math:`Q_b,S_b`
are fixed under coordinate differentiation. With fixed keys and values,
an electronic embedding can still depend on an incoming feature :math:`h_i`.
For queries :math:`q_i=W_q h_i+b_q` and molecular keys :math:`k_b`, the
softplus variant uses

.. math::

   a_i=\operatorname{softplus}(q_i^\mathsf{T}k_b/\sqrt d),\qquad
   t_i=\frac{a_i}{\epsilon+\sum_{j\in b}a_j}\,v_b .

Both occurrences of :math:`a` contribute to the derivative. A molecule's
row is selected by its label, even when atoms from different molecules
are interleaved. In SO3LR the learned Hirshfeld volumes :math:`h` feed the
dispersion term. Its gradient includes
:math:`(D_R h)^\mathsf{T}\partial_h E_{\rm disp}` in addition to the
direct distance response.

**Fragments and neighbor caps.** For a fixed assignment :math:`g(i)`,
let :math:`w_i` be one or the atomic number. In uncentered coordinates

.. math::

   c_g=\frac{\sum_{i:g(i)=g} w_i R_i}{W_g},\qquad
   W_g=\sum_{i:g(i)=g}w_i,\qquad
   \frac{\partial c_g}{\partial R_i}=
      \mathbf{1}_{g(i)=g}\frac{w_i}{W_g}I_3 .

If the input is centered first, subtract the derivative of the molecular
mean. This cancels in :math:`c_g-R_j` when both points belong to the same
molecule. Cached membership and edge indices are safe to reuse on this
branch only if the centers and offsets are recomputed from live positions.
When the closest :math:`K` sources are kept, a strict gap
:math:`r_{(K)}<r_{(K+1)}` suffices for a unique retained subset. At a tie,
reordering can exchange two sources with different features. The checker
requires corresponding selected rows for atom permutation, even under the
exact spherical activation hypothesis.

For a fixed padding mask let :math:`p` be the softmax over logits with
invalid entries replaced by a constant. The reduction uses
:math:`y=\sum_{j\ {\rm valid}}p_j v_j`. For valid :math:`i`,
:math:`\partial y/\partial z_i=p_i(v_i-y)`. Invalid logits and values
have zero response, including on an entirely padded row.

**Screened repulsion.** A directed ZBL contribution with fixed species
and distance :math:`r` has a constant prefactor :math:`C`, a screened
sum :math:`\Phi(r)=\sum_k c_k\exp(-b_k r/a)`, a clamped denominator
:math:`s=\max(r,\delta)` and window :math:`w`. On a smooth branch,

.. math::

   U=C\frac{w\Phi}{s},\qquad
   U'=C\left(\frac{w'\Phi+w\Phi'}{s}-\frac{w\Phi s'}{s^2}\right).

The report records an upstream window, an internal radial window or a
covalent-radius envelope. With a second smooth switch the product rule
applies to both factors. Omitting a silent pair preserves the first
derivative where both its window and window derivative vanish.

**Axial charts and switching surfaces.** In E2Former-V2, rotate a
nonzero centered vector :math:`p` to the central axis, couple its order-zero
component and undo the rotation. Near either pole first apply the proper
rotation :math:`A(x,y,z)=(y,x,-z)`. If :math:`R` aligns :math:`Ap`, the
input action is :math:`D^\ell(R)D^\ell(A)`. Any residual roll cancels
through the order-preserving coupling. This avoids differentiating a
singular Euler angle at a nonzero pole.

At the origin differentiating the norm alone would give zero. For
canonical degree-one Clebsch–Gordan paths, the full product :math:`T(p,h)`
is bilinear in the position and the feature :math:`h`. The implementation
uses the identity

.. math::

   T(p,h)=T(p+e_y,h)-T(e_y,h),\qquad
   \mathrm{d} T(0,h)[u,v]=T(u,h).

The shifted frame stays regular. The second term is the unrotated sparse
order-zero coupling, with the same feature dependence as the first term
at zero. Both terms participate in AD. The checker compares the live path
indices, multiplicities and frozen coefficients with the canonical tables
before using this argument. As elsewhere, this proof treats the standard
tables as ideal mathematical coefficients. It gives no rounding error bound.

Check ``continuity.sites`` before interpreting a finite difference.
For example, ``vector_norm`` in ``max_min`` mode depends on the smallest
and largest channel norms. A change of extremal channel can change the
slope even when every neighbor and fragment stays fixed. Compare successively
smaller steps on the same branch before attributing a discrepancy to AD.

**Shared Wigner matrices.** For edge rotation :math:`R`, the packed
real-basis backend forms
:math:`D_\ell=Z_\ell(\alpha)J_\ell Z_\ell(\beta)J_\ell Z_\ell(\gamma)`.
All requested degrees reuse the three rotations at the largest degree
:math:`L`. For zero-based row and column indices :math:`0\le p,q\le 2\ell`
and :math:`s=L-\ell`,

.. math::

   [Z_L(\theta)]_{p+s,q+s}
   = \delta_{pq}\cos((\ell-p)\theta)
     + \delta_{p+q,2\ell}\sin((\ell-p)\theta)
   = [Z_\ell(\theta)]_{pq}.

Each smaller matrix is a central view. The two diagonals agree at the
center because the sine there is zero. The degree-specific :math:`J_\ell`
and the chart choice stay unchanged. Reverse mode adds cotangents from
all the overlapping views. Check force and mixed derivatives as well as
forward values, since the summation order changes.

For a frame with :math:`|R_{yy}|>0.95` the backend extracts angles from
:math:`AR` and restores :math:`D_\ell(R)=D_\ell(A)D_\ell(AR)` with
:math:`D_\ell(A)=(-1)^\ell J_\ell`. The chart change represents the
**same** rotation. A separate decision in the edge frame builder can
switch the transverse axis. Compare both one-sided slopes in
:doc:`recipe_numerics` around a switching surface. Passing a test of
:math:`D_\ell` alone gives no guarantee for a learned function of that
frame.

Differentiate angular products and polar fields
-----------------------------------------------

**Edge views.** In GemNet, ``topology.views.main`` records the selected
rows. GemNet-Q adds ``topology.views.bridge``. The strict subgraph cutoff
and the multiplicity of each spherical degree must match the radial
provider. For a fixed row map :math:`\sigma`,

.. math::

   b_{e n}=B_n(r_{\sigma(e)}),\qquad
   \mathrm d b_{e n}=B'_n(r_{\sigma(e)})\,\mathrm d r_{\sigma(e)}.

The index is discrete. The distances, angles and dihedrals remain live.
The reverse of a gather adds contributions at repeated indices. A
mirrored GemNet-OC view additionally needs reverse-complete edges and
identical radial values on the two orientations. A cap can discard just
one of them, even without a distance tie.

For ``basis_projection``, let :math:`B_{e\ell n}` denote the radial basis.
The shared case broadcasts :math:`B_{en}` over :math:`\ell`. Given an
angular row :math:`A_{t\ell}`, message :math:`X_{ts}` and destination
:math:`\tau(t)`, ``angular_bilinear`` computes

.. math::

   R_{ei\ell}=\sum_n B_{e\ell n}P_{\ell n i},\qquad
   S_{e\ell s}=\sum_{t:\tau(t)=e} A_{t\ell}X_{ts},\qquad
   Y_{eo}=\sum_{i,\ell,s}W_{sio}R_{ei\ell}S_{e\ell s}.

At fixed parameters the two product rules are
:math:`\mathrm dY=W[(\mathrm dR)S+R\,\mathrm dS]` and
:math:`\mathrm dS=\sum_t[(\mathrm dA_t)X_t+A_t\,\mathrm dX_t]`
on each destination. Packing the neighbor rows must preserve these
sums, including zero rows. ``variance_scale`` multiplies both value and
response by the same frozen scalar. ``channel_outer`` differentiates
:math:`u\otimes v` as :math:`\mathrm du\otimes v+u\otimes\mathrm dv`.

**Spherical Bessel factors.** Upward recurrence can magnify cancellation
when the argument is small compared with the degree. For
:math:`|z|<\max(1,\ell)` and :math:`\ell\leq 8` the implementation
truncates the regular series

.. math::

   j_\ell(z)=\frac{z^\ell}{(2\ell+1)!!}
     \sum_{k\geq0}t_k,\qquad t_0=1,\qquad
   t_k=\frac{-z^2t_{k-1}}{2k(2\ell+2k+1)} .

At higher degrees in the same region it uses downward recurrence for
:math:`F_\ell=(2\ell+1)!!\,j_\ell(z)/z^\ell` with its regular limit at
zero. The recurrence and normalization are

.. math::

   F_{\ell-1}=F_\ell-\frac{z^2 F_{\ell+1}}{(2\ell+1)(2\ell+3)},\qquad
   z^2 F_0^2+(F_0-z^2 F_1/3)^2=1.

The identity follows from :math:`zF_0=\sin z` and
:math:`F_0-z^2F_1/3=\cos z`. It avoids division at a zero of
:math:`j_0`. Both numerical branches receive safe arguments before
selection. This matters for force training because an unused division
by zero can still contaminate a backward pass. The checks at zero
include :math:`j'_1(0)=1/3`, :math:`j''_0(0)=-1/3` and
:math:`j''_2(0)=2/15`. These are checks of the radial factor alone.
Coincident atoms can still make the direction or envelope singular.
The source contract gives no bound on truncation or roundoff.

**Symmetric products.** In one feature channel, let :math:`U_{\nu p}`
be the fixed order-:math:`\nu` coupling on path :math:`p`. With
conditioning vector :math:`a` and trainable weights :math:`W`,

.. math::

   y=\sum_{\nu=1}^{K}\sum_p w_{\nu p}
       U_{\nu p}[x,\ldots,x],\qquad
   w_{\nu p}=\sum_e a_e W_{e\nu p}.

For each term the differential includes
:math:`(\mathrm d w_{\nu p}) U_{\nu p}[x,\ldots,x]` and one copy
with :math:`\mathrm dx` in each of the :math:`\nu` input positions.
An integer species lookup is equivalent for fixed one-hot attributes.
Continuous conditioning needs the weight response too. The built-model
check matches the channel reshape and the stored coupling tables at
every order against the canonical Clebsch–Gordan construction. The
MACE readout sums scalar projections of the ordered feature taps.

**Finite polar updates.** For each graph and spin separately, let
:math:`T_\pm=(Q\pm S)/2`, :math:`q_i` be the proposed monopole and
:math:`f_i` the predicted Fukui weight. The balance step leaves higher
moments unchanged. For :math:`s=\sum_i f_i\ne0` and fixed totals,

.. math::

   w_i=f_i/s,\qquad q'_i=q_i+w_i(T-\sum_j q_j),\qquad
   \mathrm d w_i=(\mathrm d f_i-w_i\sum_j\mathrm d f_j)/s,

   \mathrm d q'_i=\mathrm d q_i-w_i\sum_j\mathrm d q_j+
                (T-\sum_j q_j)\,\mathrm d w_i .

The implementation substitutes a denominator of one at zero. Conservation
and continuity at that switch need separate checks. Small nonzero sums
can amplify errors. With density :math:`p_k` and field :math:`V_k=G(R)p_k`,
every update uses
:math:`\mathrm dV_k=(\mathrm dG)p_k+G\,\mathrm dp_k`. A cached projection
must preserve both terms. ``PolarFieldLayer`` performs a fixed number of
updates, so the chain rule traverses each one without a stationarity
assumption. Coulomb energy uses the final density :math:`p_K`. The
nonlocal head normally consumes :math:`(p_K,V_K)`. With
``published_s_readout`` and :math:`K>0` it consumes
:math:`(p_0+p_K,V_{K-1})`.

Inspect the actual dependencies of one model with

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import analyze_symmetry, require_gradient_consistency

   model = build_model("mace_polar", verbose=0).eval()
   report = analyze_symmetry(model)
   require_gradient_consistency(report)
   ad = report["derivatives"]
   print(ad["force_equivariance"]["rotation"])
   for key, node in report["values"].items():
       if key in ad["coordinate_activity"] and node["operation"].startswith("polar_"):
           print(key, node["inputs"])

The new named preset selects the analytic kernel. The legacy displaced
kernel uses fixed laboratory axes and assumes a different component
order from the trainable Core. Its energy can have a consistent gradient
while the rotation check returns ``unknown``. The analytic kernel supports an isotropic proof with
matching multipoles and equal gains within each magnetic multiplet.
Changing the kernel can change checkpoint predictions.
