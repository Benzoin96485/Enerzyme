Moving sites and Gaussian clouds
================================

Read the equations in execution order alongside the cloud recipe in
:doc:`../recipe_states`. A candidate edge has persistent memory. A supported pair
is a row selected for the present geometry. :math:`S(A)` denotes the symmetric
traceless part of a matrix, :math:`[\,]` channel concatenation and :math:`:` the
Frobenius product. Equations show evaluation with dropout disabled.

.. _eq-site:

Keep offsets inside a known radius
----------------------------------

``site_step``, ``site_vectors``, ``site_neighbors``, ``move_cloud``

For learned update :math:`v`, memory coefficient :math:`\lambda` and maximum radius :math:`a`,

.. math::

   t=v+\lambda o,\qquad o'=a\frac{\tanh\|t\|}{\|t\|}t,\qquad
   \mu'=\mu^0+m o',\quad o=\mu-\mu^0.

The ratio at zero is one. ``site_step`` returns an offset for a general
site bank. In cloud mode it applies the movable mask :math:`m` and reference
center as in ``move_cloud``. With receiver-to-sender bond :math:`b_{ij}`,
``site_vectors`` returns the ray and its length. ``site_neighbors`` also subtracts
each sender offset and evaluates a cutoff :math:`F` on each pair.

.. math::

   d_{ij,a}=o_{ia}-b_{ij},\qquad d_{ij,ab}=d_{ij,a}-o_{jb},\qquad
   f_{ij,ab}=F(\|d_{ij,ab}\|/r_c).

The triangle inequality requires a parent list reaching at least
:math:`r_c+a_i+a_j` to cover all allowed motion.

.. _eq-cloud-pair:

Normalize fields and form directed pairs
----------------------------------------

``cloud_norm``, ``cloud_pairs``

For each of :math:`X=h,V,Q` separately, normalize over its channels and
Cartesian components per site. Then form the **receiver minus sender**
displacement and a softened direction.

.. math::

   \bar X_c=\gamma_c X_c/\sqrt{\langle X^2\rangle+\epsilon_X},\qquad
   d=\mu_i-\mu_j,\quad s=\sqrt{d^\top d+r_0^2},\quad
   r=s-r_0,\quad u=d/s,\quad T=S(uu^\top).

``cloud_pairs`` carries the selected graph, scalar and vector memory along
with :math:`d,d^\top d,s,r,u,T`. In general :math:`u^\top u<1`.

.. _eq-cloud-radius:

Combine short- and long-range radial channels
---------------------------------------------

``cloud_radial``

Let :math:`D(t)=\sqrt{t^2+a^2}-a` with the basis reference radius :math:`a`,
independent of the pair softening above. Set :math:`x=D(\|d\|)/D(r_c)`.
For :math:`0\le x<1`,

.. math::

   F(x)=(1-x)^4(1+4x+10x^2+20x^3),\quad
   B=F(x)\left[\exp(-\beta_k(e^{-\alpha D(\|d\|)}-c_k)^2),
   \frac{\sin(\pi\nu_k x)}{\pi\nu_k x}\right].

The outputs are :math:`B,F(x)`. Use the continuous sinc limit at zero and
zero envelope at and beyond one.

.. _eq-overlap:

Integrate two Gaussian densities
--------------------------------

``gaussian_overlap``

The integral of the product of two normalized Gaussians is a Gaussian
in their displacement with summed covariance :math:`A=\Sigma_i+\Sigma_j`.

.. math::

   p=A^{-1}d,\quad s_i=u^\top\Sigma_i u,\quad G=e^{-d^\top p/2},\qquad
   O=\frac{G}{(2\pi)^{3/2}\sqrt{\det A}}.

The row contains :math:`[O,G,0.1\log\det A,s_i,s_j,0.1\Sigma_i:\Sigma_j]`.
The other outputs are :math:`p,s_i,s_j,\operatorname{tr} A`. The anisotropic
inverse uses cofactors with a determinant floor of :math:`10^{-8}`.

.. _eq-cloud-angular:

Project moments onto pair directions
------------------------------------

``cloud_moments``, ``gaussian_shells``, ``cloud_features``

For projected vector channels :math:`v,w` the angular features include

.. math::

   v^\top u,\quad w^\top u,\quad
   (v^\top w)(u^\top u)-(v^\top u)(w^\top u),\quad
   ((v\times w)^\top u)((v'\times w')^\top u).

The optional last term pairs two pseudoscalars. Apply the same transverse
contraction to :math:`Q_i u,Q_j u`. Other channels use :math:`u^\top Q_i u`,
:math:`u^\top Q_j u`, :math:`Q_i:Q_j`, sender projections onto :math:`Q_i u`, endpoint
and direction dot products with normalized bond memory, and its raw norm.

For each shell, ``cloud_moments`` supplies
:math:`(d_i,d_j,d_{ij},q_i,q_j)=(v_i^\top u,v_j^\top u,v_i^\top v_j,Q_i:T,Q_j:T)`
from separate projections. With :math:`P=s_i+s_j+\tau^2` and
:math:`I=\operatorname{tr}(A)/3+\tau^2`, ``gaussian_shells`` returns

.. math::

   M=\frac{e^{-d^\top d/(2P)}}{I\sqrt P},\qquad
   M\left[1,\frac{d_{ij}}{I}-d_i d_j(s/P)^2,\frac{q_i+q_j}{2}+q_i q_j\right].

``cloud_features`` concatenates overlap, radial, shell and angular rows in
that order, omitting disabled overlap or shell banks.

.. _eq-memory:

Update the two persistent edge fields
-------------------------------------

``scalar_memory``, ``bond_projection``, ``attention_projection``, ``message_projection``, ``vector_memory``, ``restore_edges``

Let :math:`g,v` be projections of normalized memory concatenated with geometry,
and :math:`g_i,g_j,v_i,v_j` the corresponding endpoint maps. With envelope :math:`f`,

.. math::

   w'=w+fL(\operatorname{SiLU}(g+g_i+g_j)\odot(v+v_i+v_j)),\qquad
   x=[N(w'),\mathrm{geometry}].

The bond, attention and message projections are independent maps
:math:`L_b x=(a_1,\ldots,a_4)`, :math:`L_a x=\beta`, :math:`L_m x=(g_m,v_m)`,
including biases where configured. They feed two different updates.

.. math::

   b'=b+L_o\left(f[a_1u,a_2b_i,a_3b_j,a_4(Q_i+Q_j)u]\right),\quad
   M'_e=\begin{cases}(w'_e,b'_e)&e\ {\rm selected},\\ M_e&\text{otherwise}.\end{cases}

Here :math:`b_i,b_j` are endpoint vector projections. ``restore_edges`` writes
the selected rows back so a temporarily inactive pair retains its history.

.. _eq-anchor:

Normalize against an on-site alternative
----------------------------------------

``anchor_attention``, ``cloud_filters``

For one head of width :math:`D` with learned decay parameter :math:`\rho` and on-site
score :math:`a_i`, let :math:`C_t(x)=t\tanh(x/t)`.

.. math::

   n_{ij}=f_{ij}\exp\left(C_8(q_i^\top k_j/\sqrt D+\beta_{ij})
   -r_{ij}\operatorname{softplus}(\rho)\right),\qquad
   \alpha_{ij}=\frac{n_{ij}}{e^{C_4(a_i)}+\sum_k n_{ik}}.

``anchor_attention`` also returns :math:`q_i+k_j` and :math:`v_j`.
``cloud_filters`` repeats the head weights independently within each bank.

.. math::

   G_{ij,c}=\alpha_{ij,h(c)}
   \left[L\left(\operatorname{SiLU}(g_m+q_i+k_j)\odot(v_m+v_j)\right)\right]_c.

.. _eq-cloud-update:

Aggregate and update one site
-----------------------------

``cloud_sum``, ``intra_cloud``, ``cloud_shape``

Split :math:`G` by rank. Apply each gate to its own channel bank, sum incoming
pairs, then project vector and tensor channels.

.. math::

   \begin{aligned}
   \Delta h_i&=\sum_j G^0_{ij},\\
   \Delta V_i&=L_V\sum_j G^1_{ij}\odot[u,p,V_j,Q_j u,b'],\\
   \Delta Q_i&=L_Q\sum_j G^2_{ij}\odot[T,Q_j,S(V_j u^\top),S(b'u^\top)].
   \end{aligned}

After these residuals, project normalized site fields to distinct
:math:`U_a,Q_a`. A gated feedforward map of scalar features, norms and inner
products supplies :math:`(\delta h,g_V,g_Q)`. ``intra_cloud`` adds

.. math::

   \delta V=L_1[g_V U_1,Q_1U_3],\qquad
   \delta Q=L_2[S(g_Q U_4U_5^\top),S(Q_1Q_2)].

Separate vector projections supply the shift and covariance channels.
``cloud_shape`` bounds each field by :math:`\tilde X=X/(1+\sqrt{\|X\|^2+10^{-6}})`
and builds a covariance through a factor.

.. math::

   A=(s_{\min}+\operatorname{softplus}(a))I+
   \sum_c b_c\tilde V_c\tilde V_c^\top+\sum_c g_c\tilde Q_c,\qquad
   \Sigma'=AA^\top.

The scalar network sets :math:`b_c=0.5\operatorname{softplus}(b_c^*)/C_V`
and :math:`g_c=0.12\tanh(g_c^*)/\sqrt{C_Q}`. The isotropic case drops both sums.
