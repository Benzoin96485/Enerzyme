Attention, from logits to values
================================

A head is a group of :math:`d` channels. The stages below let you change the
score, the competition between edges or the value update separately.
For a complete example see :doc:`../recipe_design`.

.. _eq-heads:

Learn a score per head
----------------------

``head_split``, ``head_linear``, ``head_dot``, ``head_score``, ``head_mul``

Split interleaved parts :math:`p` within each head :math:`h`, then project, score or
weight the resulting arrays. With zero-based indices and :math:`P` parts,

.. math::

   x^{(p)}_{hc}=x_{(hP+p)d+c},\qquad y_{hb}=\sum_c x_{hc}W_{hcb}.

.. math::

   s_{ijh}=\sum_c q_{ihc}k_{jhc},\qquad
   s'_{ijh}=\sum_c u_{ijhc}w_{hc},\qquad
   m_{ijhac}=\alpha_{ijh}v_{ijhac}.

``head_dot`` takes two fields. ``head_score`` stores a learned vector.
Neither divides by :math:`\sqrt d`. Insert ``scale`` for scaled dot products.
``head_mul`` shares the weight over every spatial component :math:`a`.

.. _eq-probability:

Choose the group that competes
------------------------------

``softmax_receiver``, ``normalize_receiver``, ``graph_softmax``

For rows in :math:`S`, let :math:`m=\max_{k\in S}s_k`. For each channel,

.. math::

   P_e(S)=\frac{\exp(s_e-m)}{\sum_{k\in S}\exp(s_k-m)},\qquad
   A_e(S)=\frac{a_e}{\max(\epsilon,\sum_{k\in S} a_k)}.

``softmax_receiver`` computes :math:`P` over edges ending at the same atom.
Its optional guards clamp the denominator or add epsilon. ``normalize_receiver``
uses :math:`A` for already constructed weights. The standalone ``graph_softmax``
computes :math:`P` over **atoms in one molecule**. This is useful for distributing
a total charge.

.. _eq-envelope:

Place the cutoff relative to normalization
------------------------------------------

``attention``

Write :math:`f_e` for a nonnegative cutoff, :math:`z` for optional null mass (zero
when absent) and :math:`s_e` for the score after optional soft capping
:math:`s\mapsto t\tanh(s/t)`. In exact arithmetic without dropout or denominator
guards, the modes on the same receiver give

.. math::

   \begin{aligned}
    P_e(f,z)&=\frac{f_e\exp s_e}{z+\sum_{k\to i}f_k\exp s_k},\\
    \alpha_e^{\rm softmax}&=P_e(f,z),&
    \alpha_e^{\rm graph\_softmax}&=f_e P_e(f,z),\\
    \alpha_e^{\rm softplus}&=f_e\eta_e\log(1+\exp s_e),&
    \alpha_e^{\rm dpa4}&=P_e(f^2,\operatorname{softplus}(b)+\epsilon).
   \end{aligned}

The optional gate :math:`\eta` defaults to one. The DPA4 envelope and null
bias are evaluated per focus and head in FP32. Zero envelopes remove
edges. The implementation shifts logits before exponentiation. Exponential
dropout, when enabled, acts before the sum.

With a single incoming edge and :math:`z=0`, ordinary cutoff-weighted softmax
gives weight one for any positive cutoff. The extra factor in the second
mode makes the message vanish as the edge leaves the neighborhood.

.. _eq-rotary-score:

Score pairs in a local frame
----------------------------

``rotary_dot``

Combine real and imaginary rows at positive order into complex numbers.
For each head, summing over degree and channels within each order gives

.. math::

   s=\gamma\left(q_0^\top k_0+
   \sum_{m>0}\operatorname{Re}\left[q_m^\dagger k_m e^{\mathrm i m\phi}\right]\right).

The supplied phase rotates keys within each pair. The optional final
scale :math:`\gamma` defaults to one.

.. _eq-bidirectional:

Compare directions or radial distances
--------------------------------------

``slot_invariants``, ``slot_attention``, ``sinc_attention``

For a slot :math:`s`, the angular tensor product with scalar features gives
:math:`T_{s\ell mc}=\sum_d W^\ell_{cd}x_{sd}Y_{\ell m}(u_s)`.
``slot_invariants`` retains the signed scalar block and takes
:math:`\sqrt{\sum_m T_{s\ell mc}^2}` at positive degree.
``slot_attention`` repeats each selected query and key channel over magnetic
indices and multiplies it by the slot's directional expansion :math:`F`.

.. math::

   \tilde q_{scm}=q_{sc}F_{s,\ell(c),m},\qquad
   y_s=\sum_{t\ {\rm valid}}\operatorname{softmax}_t
   \left(\frac{\tilde q_s^\top\tilde k_t}{\sqrt{d_{\rm eff}}}\right)v_t.

Use the corresponding key expansion, with the configured slot ordering
and padding. ``sinc_attention`` instead compares atoms, with optional radial
log bias

.. math::

   s_{ijh}=\frac{q_{ih}^\top k_{jh}}{\sqrt d}+
   \log\left(\operatorname{softplus}\left(\sum_p w_{hp}
   \operatorname{sinc}(\omega_p r_{ij})\right)+10^{-6}\right).

The mask restricts the sum to the same graph. Here the frequency table
includes the convention for the sinc argument.

.. _eq-nonlocal:

Exchange information without a neighbor list
--------------------------------------------

``performer``, ``euclidean_attention``

Let :math:`G` be the molecule of :math:`i`. The random-feature branch of ``performer``
approximates the exponential kernel with positive features :math:`\phi`.

.. math::

   y_i=\frac{\phi(q_i)^\top\sum_{j\in G}\phi(k_j)v_j^\top}
   {\phi(q_i)^\top\sum_{j\in G}\phi(k_j)+\epsilon},\qquad
   \phi_p(x)=\frac{e^{\omega_p^\top u-\|u\|^2/2-M}+\epsilon_\phi}{\sqrt{P}},
   \quad u=d^{-1/4}x.

:math:`M` stabilizes exponentials, per query or shared for keys. The exact
branch uses the masked exponential of :math:`q_i^\top k_j/\sqrt d` directly.

``euclidean_attention`` rotates channel pairs by the angles
:math:`\theta_p u_g^\top R_i` at Lebedev direction :math:`u_g`. Write :math:`U_{ig}` for
that block rotation and :math:`w_g` for the quadrature weight.

.. math::

   y_i=\sum_g w_g\sum_{j\in G}
   \frac{(U_{ig}q_i)^\top (U_{jg}k_j)}{\sqrt d}\,v_j.

This linear contraction has no softmax denominator. Translating the
whole molecule adds the same rotation to both factors, leaving the dot
product unchanged.

The default ``integration: lebedev`` uses finitely many fixed directions.
At nonzero frequency the sum can distinguish two rotations, even in
exact arithmetic. With ``integration: isotropic`` the scalar operator
averages over the entire unit sphere. Write :math:`q_{ip}, k_{ip}` for
the two channels of pair :math:`p`, and :math:`r_{ij}=\|R_i-R_j\|`.
The odd sine term vanishes and the cosine average is radial.

.. math::

   j_0(t)=\frac12\int_{-1}^{1}\cos(tu)\,du
         =\frac{\sin t}{t},\qquad j_0(0)=1,
   \quad
   y_i=\frac1{\sqrt d}\sum_{j\in G} v_j
       \sum_{p=1}^{d/2} (q_{ip}^\top k_{jp})\,j_0(\theta_p r_{ij}).

For :math:`s=(\theta_p r_{ij})^2<1`, evaluate
:math:`\sum_{k=0}^{K-1}(-s)^k/(2k+1)!` with :math:`K=12` in FP64 and
:math:`K=7` otherwise. Its derivative at the origin is :math:`-1/6`
with respect to :math:`s`. Using squared distances keeps self terms
finite in coordinate and force derivatives. The interval evaluator
replays the FP64 coefficients and requires a definite open branch at
:math:`s=1`. The angular average preserves rotations and reflections
in real arithmetic. Finite-precision execution still incurs rounding.
