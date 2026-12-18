Geometry, radial filters and species
====================================

Construct geometry in the embedding layer when it is fixed throughout
the network. The operators here are useful when distances, learned
sites, species routing or intermediate neighborhoods also vary inside
the Core. See :doc:`layers` for the surrounding layer stack.

.. _eq-distance:

Expand and divide by distance
-----------------------------

``pair_distance``, ``distance_divide``, ``gaussian_grid``, ``exp_normal``

Given two point banks in the same frame, use all pairs, indexing the
second bank fastest. ``distance_divide`` adds the stated offset.

.. math::

   r_{ab}=\|x_a-y_b\|_2,\qquad z_k=X_k/(r_k+\epsilon).

A Gaussian grid uses evenly spaced centers :math:`c_k` and configured width
:math:`\sigma`. ``exp_normal`` instead uses an exponential coordinate and its
own cosine window :math:`f`.

.. math::

   G_k(r)=\exp[-(r-c_k)^2/(2\sigma^2)],\qquad
   B_k(r)=f(r)\exp[-\beta_k(\exp(\alpha(r_{\rm on}-r))-\mu_k)^2].

With zero onset, :math:`f(r)=(1+\cos(\pi r/r_c))/2` below cutoff and zero
outside. The latter basis already decays at the boundary.

.. _eq-window:

Choose the behavior at the cutoff
---------------------------------

``power_window``, ``switch_window``, ``windowed_sine``

Set :math:`x=r/r_c`, :math:`t=\operatorname{clip}((r_c-r)/w,0,1)`.

.. math::

   \begin{aligned}
   P_p(r)&=\max(0,1-x)^p,& B_k(r)&=\sin(\pi k x)P_6(r),\\
   F_2(r)&=t^3(10-15t+6t^2),& F_3(r)&=t^4(35-84t+70t^2-20t^3).
   \end{aligned}

``power_window`` returns :math:`P_p`, ``windowed_sine`` returns the bank :math:`B_k`,
and ``switch_window`` uses :math:`F_2` or :math:`F_3` over only the last width :math:`w`.
The subscript counts the continuous derivatives at both ends of the switch.

.. _eq-element:

Use chemistry to choose maps and experts
----------------------------------------

``species``, ``species_linear``, ``species_select``, ``species_mlp``, ``species_gates``, ``expert_sum``, ``pair_radial_mlp``

A species index :math:`z` can address a learned embedding, select a linear
map or select an entire expert network.

.. math::

   e=E_z,\qquad y=W_z x+b_z,\qquad
   y_{\rm MLP}=L_{z,K}\circ\phi\circ\cdots\circ\phi\circ L_{z,1}(x).

Use the declared index convention, including any padding entry.
``species_select`` chooses :math:`u` when the selected endpoint matches the
specified element and :math:`v` otherwise. ``species_gates`` and ``expert_sum``
instead form a continuous mixture of contiguous expert slices.

.. math::

   p_{ij}=\operatorname{softmax}(L[S e_j,T e_i]),\qquad
   y_{ijc}=\sum_k p_{ij,k}x_{ij,kc}.

The first affine map of ``pair_radial_mlp`` separates an edge term and
two node terms. It can project the nodes before gathering them.

.. math::

   u_{ij}=W_r B_{ij}+b+W_i h_i+W_j h_j,\qquad
   y_{ij}=\operatorname{MLP}(\operatorname{SiLU}(\operatorname{LN}(u_{ij}))).

.. _eq-basis-path:

Combine an angular basis with radial weights
--------------------------------------------

``fourier_basis``, ``basis_projection``, ``order_contract``, ``angular_bilinear``

For an angle in radians, ``fourier_basis`` starts with :math:`\omega_n=n` and
can learn frequencies. ``basis_projection`` preserves the order index :math:`l`.

.. math::

   F(\theta)=\frac1{\sqrt\pi}\left[1/\sqrt2,(\sin\omega_n\theta)_n,
   (\cos\omega_n\theta)_n\right],\qquad
   P_{ekl}=\sum_n B_{eln}W_{lnk}.

For a shared radial bank substitute :math:`B_{en}` for :math:`B_{eln}`.
``order_contract`` returns :math:`\sum_l P_{ekl}A_{el}` per edge and channel.
``angular_bilinear`` first sums over paths :math:`t` targeting edge :math:`e`,
then learns a bilinear map.

.. math::

   U_{els}=\sum_{t:q_t=e}A_{tl}M_{ts},\qquad
   y_{eo}=\sum_{kls}P_{ekl}U_{els}W_{sko}.

The path reduction is inside the equation, so a second ``sum_triplets``
would aggregate the wrong rows.

.. _eq-harmonic:

Represent a direction by angular degree
---------------------------------------

``harmonics``, ``unit_harmonics``, ``polynomial_harmonics``, ``neighbor_harmonics``, ``cartesian_harmonics``

The real harmonics are real combinations of the real and imaginary
parts of associated Legendre functions times phases,

.. math::

   Y_{\ell m}(\theta,\phi)\propto P_\ell^{|m|}(\cos\theta)
   \begin{cases}\cos(m\phi)&m\ge0,\\\sin(|m|\phi)&m<0.\end{cases}

Axis order, phase and normalization belong to the chosen basis.
``harmonics`` selects the component-normalized degree block
(:math:`\sum_m Y_{\ell m}^2=2\ell+1`). ``unit_harmonics`` divides this by
:math:`\sqrt{2\ell+1}`. ``neighbor_harmonics`` evaluates the selected layout on
padded neighbor vectors. Mask absent neighbors before aggregation.

``polynomial_harmonics`` and ``cartesian_harmonics`` evaluate degree blocks
from components of a supplied direction. In a homogeneous basis,

.. math::

   H_{\ell m}(u)=\sum_{a+b+c=\ell}C^{\ell m}_{abc}u_x^a u_y^b u_z^c .

For example, degree two spans :math:`xy,xz,yz,x^2-y^2,2z^2-x^2-y^2`.
Use the corresponding contraction tables for that basis. Packed and
separate degree outputs have different port types.

.. _eq-frame:

Read a vector in a moving frame
-------------------------------

``frame_pair``, ``frame_reduce``

For a frame with columns :math:`e_1,e_2,e_3`, the second axis is axial.
Scalarization removes its reflection sign before channel mixing.

.. math::

   p(v)=(e_1^\top v,|e_2^\top v|,e_3^\top v),\qquad
   h(v)=\frac{L(p(v))+p_1(v)}{s},\qquad y(v)=w^\top p(v).

``frame_pair`` concatenates the two endpoint :math:`h` values in the requested
order. :math:`L` is the learned axis network and :math:`s` is one or the square
root of the hidden width. ``frame_reduce`` uses the last, bias-free map.

.. _eq-phase:

Transform pairs of real channels as complex features
----------------------------------------------------

``rotary``, ``complex_contract``, ``mps_phase``

Pack the real and imaginary halves as :math:`z=x+\mathrm i y`. ``rotary``
multiplies by a phase. ``complex_contract`` learns a complex kernel, then
normalizes each output magnitude with a floor.

.. math::

   z'=z e^{\mathrm i\theta},\quad
   u_k=\sum_{i,l}K_{ikl}s_i z_l,\quad
   \hat u_k=u_k/\max(|u_k|,\epsilon).

``mps_phase`` transforms the projected scalar channels into complex heads
:math:`q` augmented by a constant head. With projected gates :math:`g`, parameter
vector :math:`a`, scaled complex kernel :math:`K` and real maps :math:`D,L`,

.. math::

   c_k=\sum_{h,d}q_{hd}K_{hdk},\quad
   v_l=\sum_k c_k D(1+\operatorname{SiLU}(g_k)a)_l,\qquad
   \theta=\arg\left(L(\operatorname{Re}v)+\mathrm i L(\operatorname{Im}v)\right).

The resulting angles can drive a later ``rotary`` row.

.. _eq-spin:

Pool a circular convolution around each bond
--------------------------------------------

``spin_convolution``

The supplied projection scatters messages to an edge grid :math:`G`.
Flatten channels and latitude into :math:`a`, and keep longitude :math:`t` cyclic.
For output :math:`b`, sum over input channels in the same group.

.. math::

   z_{bt}=b_b+\sum_{a,k}W_{bak}G_{a,(t+k-\lfloor L/2\rfloor)\bmod L},
   \qquad y=\operatorname{GroupNorm}\left(\frac1L\sum_t\operatorname{SiLU}(z_t)\right).

A cyclic shift of the grid shifts the pre-pooling responses and leaves
the mean over the :math:`L` longitudes unchanged.
