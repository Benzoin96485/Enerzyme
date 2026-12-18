Addressing atoms, edges and neighbor slots
==========================================

Every leading row has an owner. Let :math:`e=(j\to i)`, :math:`r(e)=i`, :math:`s(e)=j`,
:math:`I_i=\{e:r(e)=i\}` and :math:`d_i=|I_i|`. Duplicate edges count separately.
The indices below are the logical indices after ``edge_convention``.
Compare :doc:`../recipe_graphs` for graph declarations.

.. _eq-endpoint:

Gather at an endpoint
---------------------

``sender``, ``receiver``, ``edge_reverse``

.. math::

   (Sx)_e=x_{s(e)},\qquad (Rx)_e=x_{r(e)},\qquad (Pv)_e=v_{\bar e}.

``edge_reverse`` uses a reverse-edge index, including the opposite
periodic image. It permutes rows. Negating a vector would be a separate
operation. An endpoint gather maps :math:`N` rows to :math:`M` rows.

.. _eq-reduce:

Scatter to atoms
----------------

``sum_receiver``, ``sum_sender``, ``sum_other_receiver``, ``mean_receiver``, ``index_add_receiver``

.. math::

   \begin{aligned}
   (R^\top v)_i&=\sum_{e\in I_i}v_e,&
   (S^\top v)_j&=\sum_{s(e)=j}v_e,\\
   \overline v_i&=(R^\top v)_i/\max(1,d_i),&
   v_i^{\rm other}&=\sum_{e\in I_i:\,s(e)\ne i}v_e.
   \end{aligned}

A sum into an empty group is zero. ``sum_other_receiver`` excludes equal
endpoint indices. ``index_add_receiver`` evaluates :math:`x+R^\top v` with a
supplied base or zeros and retains the autograd path on empty input.
In the first lesson, changing the sum to a mean gives :math:`2+2.5/2=3.25`
at atom zero.

.. _eq-incidence:

Compose edges into paths
------------------------

``incoming``, ``outgoing``, ``sum_triplets``

Let triplet :math:`t` have supplying edge :math:`p_t` and target edge :math:`q_t`.
On a directed path :math:`k\to j\to i` these are :math:`k\to j` and :math:`j\to i`.

.. math::

   u_t=v_{p_t},\qquad w_t=v_{q_t},\qquad
   z_e=\sum_{t:q_t=e}h_t.

The center-based triplet option changes the index maps. The gather
and reduction equations stay the same.

.. _eq-explicit-rows:

Use explicit indices and residuals
----------------------------------

``row_gather``, ``row_sum``, ``node_sum``, ``row_residual``, ``edge_residual``

``node_sum`` sets the size of the output of ``row_sum`` to the number of atoms.

.. math::

   y_k=x_{a_k},\qquad z_i=\sum_{k:a_k=i}v_k,\qquad
   x'_i=x_i+\mathbf1_{|A|>0}\,\Delta_i.

``row_sum`` takes a target tensor to determine the output row count.
``row_residual`` checks the supplied index set :math:`A`. ``edge_residual`` checks
the entire edge list. If it is empty, the update branch has no gradient.
This differs from multiplying that branch by a tensor of zeros.

.. _eq-fragment:

Pool and broadcast fragment data
--------------------------------

``fragment_mean``, ``fragment_sender``, ``fragment_receiver``, ``sum_fragment_edges``, ``fragment_residual``

For atom membership :math:`g(i)` let :math:`A_f=\{i:g(i)=f\}`. A fragment edge :math:`p`
goes from fragment :math:`f_p` to atom :math:`i_p`.

.. math::

   \bar x_f=\frac{\sum_{i\in A_f}x_i}{\max(1,|A_f|)},\qquad
   u_p=\bar x_{f_p},\qquad v_p=x_{i_p},\qquad
   h_i=\sum_{p:i_p=i}m_p.

``fragment_residual`` computes :math:`x+\Delta` when the fragment edge list
is nonempty and returns :math:`x` unchanged otherwise.

.. _eq-neighbors:

Use a padded neighbor list
--------------------------

``neighbor_sender``, ``neighbor_receiver``, ``mask_neighbors``, ``sum_neighbors``, ``neighbor_softmax``

Slot :math:`k` of atom :math:`i` holds index :math:`J_{ik}` and mask :math:`p_{ik}\in\{0,1\}`.

.. math::

   u_{ik}=x_{J_{ik}},\quad v_{ik}=x_i,\quad
   \tilde m_{ik}=p_{ik}m_{ik},\quad h_i=\sum_k\tilde m_{ik}.

The receiver is repeated across slots. ``neighbor_softmax`` masks logits
before normalizing and clears padding afterwards.

.. math::

   \alpha_{ik}=p_{ik}\frac{\exp(\tilde z_{ik})}{\sum_l\exp(\tilde z_{il})},
   \qquad \tilde z_{ik}=\begin{cases}z_{ik}&p_{ik}=1\\-B&p_{ik}=0.\end{cases}

:math:`B` is a large finite number. An all-padding row returns zeros.
``mask_neighbors`` also supports the slot mask in bidirectional graphs.

.. _eq-neighbor-value:

Aggregate interleaved value heads
---------------------------------

``neighbor_value_sum``

.. math::

   y_{i,a,dH+h}=\sum_k w_{ik,h}\,v_{J_{ik},a,dH+h}.

Here :math:`h` indexes the :math:`H` heads and :math:`a` a coefficient. The head index
varies fastest. ``head_mul`` instead uses a contiguous group of channels
per head. Mask absent entries before accumulating them.

.. _eq-slots:

Change bidirectional slot layouts
---------------------------------

``slot_split``, ``slot_join``, ``slot_gather``, ``slot_reverse``, ``slot_mean``

A row has one central token followed by neighbor tokens. Split and
join use the same convention.

.. math::

   T_{i0}=x_i,\quad T_{i,k+1}=v_{ik},\qquad
   G_{ik}=x_{J_{ik}},\qquad U_{ik}=v_{\pi_1(i,k),\pi_2(i,k)}.

``slot_gather`` uses the source atom index. ``slot_reverse`` selects the
appropriate source or destination slot permutation :math:`\pi`.
For the supplied validity mask, ``slot_mean`` is

.. math::

   \bar v_i=\sum_k p_{ik}v_{ik}/\max(1,\sum_k p_{ik}).

.. _eq-bank:

Collect different groups of atoms
---------------------------------

``bank_join``

Write :math:`A` and :math:`B` for compatible rows of the high and low banks.

.. math::

   Z_r=\begin{cases}A_r&r<N_A\\ B_{r-N_A}&r\ge N_A.\end{cases}

The high bank comes first irrespective of argument order. This concatenates
rows. Ordinary ``concat`` joins channels on the same rows.

.. _eq-coordination:

Condition on the neighbor count
-------------------------------

``coordination``, ``coordination_scale``

For a count :math:`d` and positive typical coordination :math:`t`, ``coordination``
produces two scalar features. ``coordination_scale`` uses a reference :math:`r`
and a learned exponent per channel.

.. math::

   c(d)=\left(\log(1+d/t),\frac{d}{d+t}\right),\qquad
   s_c(d)=\left(\frac{1+r}{1+d}\right)^{\sigma(\theta_c)}.

Both expressions are finite for an isolated atom.
