Channels, nonlinearities and learned maps
=========================================

Treat the last axis as channels. Each row can be an atom, edge or path.
All the maps here preserve the row index. An invariant gate may multiply
every magnetic component by the same number. Independently applying a
scalar nonlinearity to Cartesian vector components generally breaks rotation
equivariance.

.. _eq-linear:

Project the channel axis
------------------------

``linear``, ``linear_no_bias``, ``zero_linear``, ``zero_linear_no_bias``

With :math:`a` a spatial component, :math:`c` an input channel and :math:`d` an output channel,

.. math::

   y_{ad}=\sum_c W_{dc}x_{ac}+b_d.

``linear_no_bias`` and ``zero_linear_no_bias`` omit :math:`b`. The two ``zero_linear``
variants start with zero weights. They can learn a nonzero residual.
A constant bias is allowed on even scalars and on grid samples where it is
shared across directions. Use a bias-free map for vector channels.

.. _eq-arithmetic:

Combine fields
--------------

``add``, ``sub``, ``mul``, ``learned_sum``

.. math::

   u=x+y,\quad v=x-y,\quad z_{ac}=g_c x_{ac},\qquad
   s=\sum_{p=1}^{P}\theta_p x^{(p)}.

``mul`` broadcasts a width-one scalar gate over channels. ``learned_sum``
learns one coefficient per term, initialized to one, shared over all
rows and channels. Use matching row domains even if two arrays happen
to have equal length.

.. _eq-split:

Join, split and repeat channels
-------------------------------

``concat``, ``split``, ``split_widths``, ``repeat_channels``

Let :math:`o_k=\sum_{j<k}C_j`. Concatenation and splitting are inverse reindexings.

.. math::

   y_{o_k+c}=x^{(k)}_c,\quad 0\le c<C_k,\qquad
   z_{qC+c}=x_c,\quad 0\le q<Q.

``split`` uses equal :math:`C_k`, ``split_widths`` uses the supplied widths.
``repeat_channels`` tiles the whole row :math:`Q` times. For example,
:math:`(a,b)` becomes :math:`(a,b,a,b)`.

.. _eq-constants:

Create and reduce scalar channels
---------------------------------

``ones``, ``ones_like``, ``channel_max``

.. math::

   \mathrm{ones}(x)_{r,0}=1,\qquad \mathrm{ones\_like}(x)_{r,c}=1,\qquad
   m_{r,0}=\max_c x_{r,c}.

``ones`` creates one channel on the requested rows. ``ones_like`` retains
the input shape. ``channel_max`` retains the last dimension with size one.

.. _eq-scale:

Set a feature scale
-------------------

``scale``, ``divide``, ``divide_offset``, ``channel_scale``, ``channel_bias``, ``learned_scale``, ``variance_scale``, ``bounded_scale``, ``tanh_channel_scale``

.. math::

   y_c=s_c x_c,\quad y_c=x_c+b_c,\quad y=x/d,\quad y_c=x_c/(z_c+\epsilon).

For ``scale`` use a literal :math:`s`. ``learned_scale`` trains one scalar and
``channel_scale`` trains a vector of :math:`s_c`. ``variance_scale`` loads a frozen
multiplier, initially one. ``channel_bias`` adds :math:`b_c`. ``divide`` divides by
a literal or configured scalar parameter. ``divide_offset`` adds the
offset to the denominator before dividing.

.. math::

   s_c^{\rm bounded}=l+(u-l)\sigma(t_c),\qquad
   s_c^{\rm tanh}=\tanh(t_c).

The bounded forms multiply by the resulting gain. The second permits
negative gains. Clamping an output is a different operation.

.. _eq-branches:

Roots, clipping and conditional selection
-----------------------------------------

``abs``, ``sqrt``, ``sqrt_offset``, ``rsqrt_offset``, ``clamp``, ``where_lt``

.. math::

   \begin{aligned}
    |x|&=\max(x,-x), & r(x)&=\sqrt{x},\\
    r_\epsilon(x)&=\sqrt{x+\epsilon}, & s_\epsilon(x)&=(x+\epsilon)^{-1/2},\\
    c(x)&=\min(u,\max(l,x)), & w(x,a,b)&=\begin{cases}a&x<t\\b&x\ge t.\end{cases}
   \end{aligned}

``clamp`` can omit one bound. ``where_lt`` tests the first input independently
at each entry. The offset in ``sqrt_offset`` and ``rsqrt_offset`` is **inside**
the root. For force training avoid evaluating an invalid branch before
selection.

.. _eq-sigmoid:

Smooth scalar activations
-------------------------

``sigmoid``, ``silu``, ``softplus``, ``shifted_softplus``, ``mish``, ``gelu``, ``tanh``, ``asinh``

.. math::

   \begin{aligned}
   \sigma(x)&=(1+e^{-x})^{-1},&\mathrm{SiLU}(x)&=x\sigma(x),\\
   p(x)&=\log(1+e^x),& \mathrm{SSP}(x)&=p(x)-\log 2,\\
   \mathrm{Mish}(x)&=x\tanh(p(x)),& \mathrm{GELU}(x)&=x\Phi(x),\\
   \tanh x&=2\sigma(2x)-1,&\operatorname{asinh}x&=\log(x+\sqrt{1+x^2}).
   \end{aligned}

Here :math:`p` is ``softplus`` and SSP is ``shifted_softplus``, which vanishes at
zero. :math:`\Phi` is the standard normal cumulative distribution function.

.. _eq-piecewise:

Linear and smoothed tails
-------------------------

``relu``, ``leaky_relu``, ``smooth_leaky_relu``, ``silut``

.. math::

   \operatorname{ReLU}(x)=\max(0,x),\quad
   L_a(x)=\max(x,ax),\quad S_a(x)=ax+(1-a)x\sigma(x).

The ordinary leaky rectifier uses :math:`L_a`, the smooth one uses :math:`S_a`
with :math:`a=0.2`. For ``silut`` let :math:`f(x)=x\sigma(x)`. At threshold :math:`t`,

.. math::

   f_t(x)=\begin{cases}f(x)&x<t\\
    f(t)+\tanh(f'(t)(x-t))&x\ge t.\end{cases}

The two values and first derivatives match at the join. The second
derivatives generally differ, which matters for a force loss.

.. _eq-activation-gain:

Normalize or learn the activation scale
---------------------------------------

``normalized_silu``, ``normalized_smooth_leaky_relu``, ``scaled_activation``, ``tempered``

For the two normalized functions, :math:`f` is SiLU or the smooth leaky
function above. The normalization is fixed at construction.

.. math::

   \widehat f(x)=f(x)/\sqrt{\mathbb E_{Z\sim\mathcal N(0,1)} f(Z)^2}.

``scaled_activation`` uses a fixed gain of about 1.67918 for SiLU and
1.84671 for sigmoid. ``tempered`` supports fixed or trainable
:math:`\alpha,\beta`, shared or per channel.
For shifted softplus, swish, tanh-like and ReLU-like the maps are

.. math::

   \frac{\alpha}{\beta}[p(\beta x)-\log2],\quad
   \alpha x\sigma(\beta x),\quad
   \frac{\alpha x}{\sqrt{1+(\beta x)^2}},\quad
   \alpha\,\mathrm{SiLU}(\beta x).

The first expression has a removable singularity. With :math:`u=\beta x`
and :math:`|u|<1/16`, the parameterized implementation uses the displayed
terms of

.. math::

   \alpha x\left(\frac12+\frac u8-\frac{u^3}{192}
        +\frac{u^5}{2880}-\frac{17u^7}{645120}+O(u^9)\right).

At :math:`\beta=0` this gives :math:`f=\alpha x/2`,
:math:`\partial_\beta f=\alpha x^2/8` and
:math:`\partial_\beta\partial_x f=\alpha x/4`. A branch returning only
the limiting value would lose the temperature derivative. Masking the
denominator before division also keeps the inactive branch finite.

.. _eq-normalization:

Choose the normalization axes
-----------------------------

``layer_norm``, ``feature_norm``, ``head_norm``

On an axis set :math:`A` define :math:`\mu=\langle x\rangle_A` and
:math:`v=\langle (x-\mu)^2\rangle_A`. With affine parameters if enabled,

.. math::

   \mathrm{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{v+\epsilon}}+\beta,\qquad
   \mathrm{RMS}(x)=\gamma\odot\frac{x}{\sqrt{\langle x^2\rangle_A+\epsilon}}.

``layer_norm`` uses all channels of one row. ``feature_norm`` can instead
normalize each channel over a batch of rows, using running statistics
in evaluation for batch normalization. ``head_norm`` reshapes :math:`C=HD` and
normalizes :math:`D` channels within each head. Its integer form uses LN and
its RMS form omits mean subtraction.

.. _eq-dropout:

Drop individual entries or whole graph updates
----------------------------------------------

``dropout``, ``graph_drop_path``

For drop probability :math:`p<1` during training,

.. math::

   y_r=\frac{B_r}{1-p}x_r,\qquad B_r\sim\mathrm{Bernoulli}(1-p).

``dropout`` samples per entry. ``graph_drop_path`` uses one mask per molecule,
broadcast over its rows and channels. Evaluation uses the identity.
A configured empty-edge bypass can also skip the draw.

.. _eq-networks:

Compose maps, gates and residual updates
----------------------------------------

``radial_mlp``, ``gated_mlp``, ``residual_stack``, ``residual_mlp``

Write :math:`A_k(x)=W_k x+b_k`. A radial MLP applies successive maps to
an edge basis. A gate learns a second function of the same input.

.. math::

   h_0=b_{ij},\quad h_k=\phi_k(A_k h_{k-1}),\qquad
   y=V(x)\odot\sigma(G(x)).

Here :math:`A_k h` means application of the affine map. The final activation
may be the identity. The value and gate branches use separate parameters.
A residual stack repeats :math:`h_{k+1}=h_k+F_k(h_k)` for the requested depth,
where :math:`F_k` applies the configured nonlinear and dense layers. The
residual MLP adds a final output map :math:`A_{\rm out}(\phi(h_K))` with the
chosen activation convention.
