Vector and Cartesian tensor algebra
===================================

For each row, :math:`a,b` are spatial indices and :math:`c,d` are channels.
A matrix has two spatial indices, even when they occupy one flattened
axis of length nine. A product over spatial indices keeps the channels
independent unless the equation explicitly sums over them.

.. _eq-contraction:

Read an index expression
------------------------

``contract``, ``dot``, ``norm``, ``bilinear``, ``channel_outer``, ``scalar_vector_gram``

In ``contract``, match equal letters within a row, multiply the factors and
sum indices absent from the output. For example, the spatial dot product
and a three-factor contraction are

.. math::

   D_c=\sum_a x_{ac}y_{ac},\qquad z_c=\sum_{a,b}x_{ac}A_{abc}y_{bc}.

``dot`` implements :math:`D`. ``norm`` gives :math:`\sqrt{D(x,x)_c+\epsilon}` or
:math:`\sum_a|x_{ac}|` for ``l1``. The channel outer product of scalar rows,
the learned bilinear map and the truncated scalar-vector Gram matrix are

.. math::

   O_{cd}=x_c y_d,\qquad B_k=\sum_{cd}W_{kcd}O_{cd},\qquad
   G_{cd}=s_c s_d+\sum_a v_{ac}v_{ad}\quad(d<\mathrm{axis}).

``channel_outer`` and ``scalar_vector_gram`` flatten the two channel indices.
The latter avoids computing unused columns.

.. _eq-transport:

Propagate and reject directions
-------------------------------

``transport_sum``, ``vector_rejection``, ``rejection_inner``, ``roll_channels``

The directed part of ``transport_sum`` creates a vector from scalars. The
second term transports a sender vector. For direction :math:`u`,

.. math::

   V'_{iac}=\sum_{j\to i}(u_{ija}A_{ijc}+B_{ijc}V_{jac}),\qquad
   R_u(x)=x-u(u^\top x),\qquad I=R_u(x)^\top R_{-u}(y).

``rejection_inner`` gives :math:`I` per channel. This removes the longitudinal
component exactly for unit :math:`u`. ``roll_channels`` with shift :math:`k` gives
:math:`y_{ac}=x_{a,(c-k)\bmod C}`, preserving spatial indices.

.. _eq-tensor-scale:

Normalize without changing orientation
--------------------------------------

``vector_norm``, ``tensor_rms``, ``coupled_rms``

``vector_norm`` uses lengths :math:`d_c=\max(\|V_c\|,\epsilon)` per field.
In RMS, max-min and identity modes respectively, before learned gain,

.. math::

   \frac{V_c}{\sqrt{\langle d^2\rangle_c}},\qquad
   \frac{V_c}{d_c}\frac{d_c-\min d}{\max d-\min d},\qquad V_c .

A zero span gives zero in max-min mode. ``tensor_rms`` uses one statistic
including the scalar degree, then one gain per degree and channel.

.. math::

   \nu=\frac1C\sum_{c,\ell}\frac{\sum_m X_{\ell mc}^2}{2\ell+1},\qquad
   Y_{\ell mc}=\gamma_{\ell c}X_{\ell mc}/\sqrt{\nu+\epsilon}.

``coupled_rms`` uses :math:`\nu_s=\langle s_c^2\rangle_c` for scalars and
:math:`\nu_s+\langle X_{\ell mc}^2\rangle_m` for each tensor channel.
A vanishing angular field can still borrow a scale from the scalars.

.. _eq-field:

Couple dipoles and constrain the charge
---------------------------------------

``multipole_field``, ``equilibrate_charge``

Let :math:`M_{ibc}` be the source multipoles, with a monopole slot when
charges are present. A dense block matrix or a directed pair list gives

.. math::

   F_{iac}=\sum_{j,b}T_{ijab}M_{jbc}.

For ``equilibrate_charge``, let :math:`W=\sum_{j\in G}w_j` with nonnegative
weights in a molecule :math:`G` of :math:`N` atoms. With
:math:`\epsilon=10^{-6}`, choose the redistribution fractions per channel.

.. math::

   q'_i=q_i+a_i D,\quad D=Q_G-\sum_{j\in G}q_j,\quad
   a_i=\begin{cases}
   1/N &\text{legacy at } W=0,\\
   w_i/(W+\epsilon)&\text{damped, or legacy at } W>0,\\
   (w_i+\epsilon/N)/(W+\epsilon)&\text{uniform prior}.
   \end{cases}

The default ``legacy`` jumps by :math:`D/N` per atom at zero if :math:`D\ne0`.
``damped`` follows the
`TorchMD-Net implementation <https://github.com/torchmd/torchmd-net/blob/a3baa4d865d65893505523d4f954b3ef1845ae7e/torchmdnet/models/tensornet2.py#L80-L111>`_
and leaves the deficit :math:`D\epsilon/(W+\epsilon)` even at zero.
``uniform_prior`` gives :math:`\sum_i a_i=1` in real arithmetic.
Both alternatives are smooth in the underlying predictions :math:`f_i`
when :math:`w_i=f_i^2`. The derivatives can still be large for small
:math:`W`. With :math:`q,Q_G` held fixed,

.. math::

   \partial_{f_k} q'_i=\frac{2f_kD}{W+\epsilon}
                          \left(\delta_{ik}-a_i\right).

Choose the mode before training. Check prediction drift and force errors
before changing it on an existing checkpoint.

.. _eq-matrix:

Separate rotation types in a matrix
-----------------------------------

``matrix_pack``, ``matrix_split``, ``stf_matrix``, ``matrix_product``, ``matrix_square``, ``anticommutator``

Write :math:`[v]_\times w=v\times w`. ``matrix_pack`` combines three fields,
and ``matrix_split`` recovers them by trace, skew and symmetric projections.

.. math::

   M=sI+[v]_\times+Q,\quad s=\operatorname{tr}(M)/3,\quad
   [v]_\times=(M-M^\top)/2,\quad Q=S(M)=(M+M^\top)/2-sI .

``stf_matrix`` computes :math:`S`. Product, square and anticommutator act per channel.

.. math::

   (AB)_{ab}=\sum_d A_{ad}B_{db},\quad A^2=AA,\qquad
   \{A,B\}=AB+BA.

.. _eq-stf:

Work in five traceless coordinates
----------------------------------

``stf_outer``, ``stf_apply``, ``stf_trace_cube``

In a fixed orthonormal symmetric traceless basis :math:`B_p`, set
:math:`Q=\sum_{p=1}^5 q_p B_p`. The three operations return respectively

.. math::

   o_p=x^\top B_p y,\qquad z=Qv,\qquad
   t=\operatorname{tr}(Q^3)=3\det Q .

The last identity follows by summing cubes of the three eigenvalues,
whose sum is zero. This representation uses five independent numbers
where ``stf_matrix`` stores all nine entries.

.. _eq-rank:

Create, couple and project arbitrary ranks
------------------------------------------

``cartesian_zeros``, ``cartesian_dyad``, ``cartesian_contract``, ``cartesian_couple``, ``cartesian_project``

A rank-:math:`p` field stores :math:`3^p` spatial components, initialized to zero
by ``cartesian_zeros``. A geometric dyad is

.. math::

   D^{(p)}_{a_1\ldots a_p}=\prod_{k=1}^p u_{a_k},\qquad D^{(0)}=1 .

Use capital letters for multi-indices. ``cartesian_contract`` consumes the
leading indices of the larger tensor. ``cartesian_couple`` contracts :math:`k`
trailing indices of both operands to obtain output rank :math:`L=p+q-2k`.

.. math::

   Z_{Bc}=\sum_A X_{Ac}Y_{ABc},\qquad
   U_{ABc}=3^{-k/2}\sum_{|K|=k}X_{AKc}Y_{BKc}.

Here the sum runs over all :math:`3^k` values of :math:`K`. ``cartesian_project``
applies the precomputed rank-:math:`L` symmetric traceless projector
:math:`P^{(L)}_{AB}` as :math:`T'_{Ac}=\sum_B P^{(L)}_{AB}T_{Bc}`.

.. _eq-rank-channels:

Mix channels or coupling paths
------------------------------

``cartesian_linear``, ``cartesian_conditioned``, ``cartesian_path_mix``

The spatial multi-index :math:`A` is a spectator. The conditioned version
mixes maps with attributes :math:`a_z`. A single map gives ``cartesian_linear``.

.. math::

   y_{Ad}=\sum_z a_z\left(\frac{1}{\sqrt C}\sum_c W_{zdc}x_{Ac}
   +\mathbf1_{L=0}b_{zd}\right),\qquad
   u_{Ac}=\sum_p w_{pc}t_{Apc}.

The latter ``cartesian_path_mix`` sums paths :math:`p` with a separate weight
for each channel. Paths must have the same output rank.
