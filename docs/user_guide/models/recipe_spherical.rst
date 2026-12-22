Electronic features, spherical coordinates and grids
====================================================

Use :ref:`electronic embeddings <eq-layer-embedding>` for a global
attribute such as charge. For directional information, choose a
:ref:`spherical state <eq-sphere-layout>` or a :ref:`grid <eq-s2>`.
See :doc:`math/sphere` and :doc:`math/layers` for the formulas.

Electronic embeddings, residuals and direct readouts
----------------------------------------------------

The :download:`electronic.yaml <../../../enerzyme/config/recipes/electronic.yaml>`
example uses charge to condition the sender and spin to gate the receiver.
The same interaction runs twice with shared parameters. The electronic
embeddings are computed once per forward and remain accessible in both
steps, including blocks with a smaller cutoff.

.. literalinclude:: ../../../enerzyme/config/recipes/electronic.yaml
   :language: yaml

For scalar embeddings, ``embedding_inputs`` maps read-only ``*_embedding``
fields to widths. Atom fields must have shape ``[atoms, width]``.
Declare ``atom_embedding: C`` to keep access to the initial embedding
after ``x`` changes. The default Modelhub template adds an
``ElectronicEmbedding`` layer for each declared charge or spin embedding
of width ``C``. For other fields or widths supply an explicit ``layers``
list with the producers before ``Core``. The SpookyNet example uses
``GatherAtomEmbedding`` for its initial sum.

The MACE recipe uses ``add_embeddings: [charge_embedding, spin_embedding]``
to add optional fields to the initial ``x`` when supplied. Their shapes
must match the atom embedding. To require a field and read it separately
inside a block, declare it in ``embedding_inputs``.

For pair features, ``embedding_inputs: {edge_embedding: C}`` expects
``[edges, C]``. The default stack builds ``PairChemicalRadial``, which
requires an even width. This form initializes ``x`` to zeros and uses
``Za`` to count all atoms, including isolated ones. Declare
``atom_embedding: C`` alongside ``edge_embedding`` to use both inputs.

.. code-block:: console

   python -m enerzyme.models.mp.recipe enerzyme/config/recipes/electronic.yaml --modelhub > model.yaml

Use ``[out, residual_stack, x, options]`` for a sequence of pre-activation
residual layers. Each layer has two affine maps with an activation before
each map. ``residual_mlp`` adds a final activation and projection. Both
operations take scalar features and preserve the input width.

* At ``depth: 0`` the stack returns its input. The MLP still applies
  its final activation and projection.
* Choose ``activation`` from ``swish``, ``shifted_softplus``, ``relu_like``,
  ``tanh_like``, ``silu`` or ``null`` (no activation). For the first four,
  ``learnable: true`` trains the activation parameters per channel.
  Use ``activation_params`` for explicit scales and temperatures following
  the ``tempered`` parameter format. Choose just one of these two options.
  ``dropout`` applies before the first affine map of each layer.
* ``init`` selects ``orthogonal`` (default), ``xavier_uniform`` or
  ``semi_orthogonal_glorot``. The second map starts at zero unless
  ``zero_last: false`` selects the same initializer as the first map.
  For the MLP projection, ``output_init`` selects ``zero`` (default),
  ``orthogonal`` or ``xavier_uniform``, and ``bias`` defaults to true.
* ``[skip, channel_scale, x]`` multiplies each channel by a learned
  coefficient initialized to one. ``[g, zero_linear_no_bias, rbf, C]``
  starts with a zero weight matrix and omits the bias.
* ``[d, unit_harmonics, 2]`` gives degree-two e3nn components with unit
  block norm on the sphere. Their order can differ from chemistry
  orbitals. Dot products in a common orthonormal basis agree.
* ``[out, performer, q, k, values, C]`` applies approximate attention
  with ``C`` fixed random features, stored in the checkpoint. Queries
  and keys must have the same scalar width. The output takes the value
  width. Supply ``batch_seg`` for multiple molecules and ``N`` to avoid
  inferring the graph count from the device. The batched implementation
  uses a pair mask shared between blocks.

Choose ``readout`` in place of ``output_mode`` to predict atomic fields
inside the Core. It consumes the scalar node state named by
``output_state`` (default ``x``). The default energy pipeline requires
``Ea`` and omits the external ``SimpleReadout`` in this case.

.. code-block:: yaml

   readout:
     mode: per_block
     fields: [Ea, Qa]
     type: residual_mlp
     depth: 1
     activation: shifted_softplus
     bias: false
     nh_loss: true

The readout can be a ``linear`` map or a ``residual_mlp`` with the
options above. ``final`` projects the final state. ``sum_taps`` sums
the states after each step and applies one projection. In this mode,
``block_keep_prob`` controls stochastic depth during training. Each molecule
keeps the first contribution. After each step a Bernoulli draw determines
whether subsequent contributions can still participate. Evaluation uses
every contribution. The default probability is one. ``per_block``
uses an independent projection at each scheduled step and sums the
predictions, even when the interaction weights are tied. In this mode,
``nh_loss: true`` emits the non-hierarchicality term for ``nh_penalty``.
Use ``ensemble_size`` or the matching ``build_params.shallow_ensemble_size``
for an ensemble. With multiple members the residual readout uses
orthogonal output initialization and accepts ``l2_penalty: true`` in
per-block mode to emit the ensemble output-weight penalty.

Spherical coordinates and molecular attention
----------------------------------------------

With ``schema: 2``, add a flat spherical harmonic coordinate vector to
each atom. This example starts with the sum of windowed neighbor harmonics,
computes one invariant per degree, and learns a gate for each degree.
It can replace the ``recipe`` field of a Modelhub Core.

.. code-block:: yaml

   schema: 2
   edge_convention: receiver_i
   vectors: false
   sphc: {degrees: [1, 2, 3], edge_sign: -1, init: weighted_sum}
   blocks:
     local:
       ops:
         - [inv, sphc_invariants, chi]
         - [features, concat, x, inv]
         - [gates, linear, features, 3]
         - [next_chi, sphc_gate, chi, gates]
         - [scalars, sphc_invariants, next_chi]
         - [next_x, linear, scalars, C]
       returns: {x: next_x, chi: next_chi}
   schedule: [local]

The read-only edge input ``sh`` and the node state ``chi`` have the same
layout. Each listed degree ``l`` contributes ``2*l+1`` adjacent entries,
in declaration order, including repeated degrees. Degrees range from 0 to 4.
``edge_sign`` multiplies the displacement after applying the edge convention.
``init: zeros`` is useful when the first block already aggregates edge
harmonics. The final ``chi`` becomes ``atom_sphere_feature``. Choose either
``sphc`` or the multi-channel ``sphere`` layout below.

* ``sphc_invariants`` contracts each degree with itself to angular momentum
  zero. ``sphc_gate`` multiplies each degree by one scalar on the same
  nodes or edges. Gather, subtract and reduce coordinates directly.
  Use ``split_widths`` and ordinary linear layers on the scalar features.
* ``[q, head_linear, x, 4]`` learns four independent bias-free square maps
  on equal channel groups. ``[a, divide, score, 15.5]`` divides by a nonzero
  constant. ``[z, layer_norm, y, 1.0e-6]`` sets the normalization epsilon.
  The default is ``1.0e-5``. ``[[dx, gates], split_widths, z, [C, 3]]``
  requires exactly ``C + 3`` input channels. ``sub`` requires identical types.

Euclidean attention can be used in a scalar-only network. It aggregates
over the atoms of each molecule independently, including atoms outside the
short-range neighbor list. For example, add these operations to a block
and return ``next_x`` as its new scalar state.

.. code-block:: yaml

   - [q, linear_no_bias, x, 32]
   - [k, linear_no_bias, x, 32]
   - [values, linear_no_bias, x, 16]
   - [y, euclidean_attention, q, k, values,
      {lebedev_num: 146, max_frequency: 9.42477796076938, max_length: 10.0}]
   - [dx, zero_linear, y, C]
   - [next_x, add, x, dx]

Queries and keys need the same even scalar width. The value width
determines the output width. Use a bundled Lebedev grid and a positive
length in the units of ``Ra``. Omitting ``max_frequency`` selects the
recommended frequency when available. The default grid has 146 points,
and the default length is 10. Supply ``batch_seg`` for multiple molecules
and the atom counts ``N`` to avoid inferring the graph count from device
data. ``zero_linear`` initializes both the matrix and bias to zero, so the
initial residual is zero. Select ``linear`` for a nonzero initial projection.

For a small system, add ``integration: isotropic`` to the options of
``euclidean_attention`` to use the :ref:`radial angular average <eq-nonlocal>`.
In a named ``efa`` or ``so3lr_efa`` Core use ``era_integration: isotropic``.
For SpookyNet use ``use_efa: true`` and ``efa_integration: isotropic``.
The frequency parameters are compatible with existing checkpoints.
Keep the integration setting next to the weights. This changes the
predictions and costs quadratic work in the number of atoms in the
batch. Validate energy and force drift before switching. The default
``lebedev`` kernel keeps linear scaling at fixed grid size.

Packed spherical features and attention
----------------------------------------

Select ``schema: 2`` to enable these instructions. Version 1 remains
available with its original vocabulary. Use ``window_exponent: 5`` to
choose a polynomial envelope with exponent five. Alternatively, select
a registered transition with ``window_kind``, such as ``phys`` for SO3LR.
Omitting both gives a cosine. The radial expansion has its own cutoff
settings. Check whether it already applies the chosen window.
Set ``window_input: edge_envelope_weight`` to let a supplied tensor
of shape ``[edges]`` or ``[edges, 1]`` override the window. The computed
envelope remains the default when the input is absent. Equiformer-V3
uses the same weights for its initial embedding and both attention blocks.
For a stack that already provides short-range cutoff values, use
``window_input: cutoff_values_sr`` as in the CACE examples.

The optional ``sphere`` section introduces a global node state ``s``.
Its shape is ``[N, (lmax+1)^2, C]``. The initial degree-zero row contains
``x`` and all higher degrees start at zero. Each block returns both ``s``
and ``x``. The final ``s`` is available as ``atom_sphere_feature``.
Choose ``1 <= lmax <= 4``, ``0 <= mmax <= lmax`` and ``edge_sign`` of
+1 or −1. The sign applies after the choice of ``edge_convention``.
General complex SO(2) maps can mix parity. Programs using ``sphere``
target SO(3) symmetry and make no guarantee under reflection.

The following hybrid uses one score per head and two groups of values.
Each group receives the mean of four independently normalized heads.
Change ``focus`` to four for four groups of two heads each. Keep the
value channel count divisible by the number of groups.

.. literalinclude:: ../../../enerzyme/config/recipes/focus_attention.yaml
   :language: yaml

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Instruction
     - Semantics
   * - ``species, {endpoint: sender, elements: 95, width: C}``
     - Embed source atomic numbers using a trainable table indexed from 0 to 94. Choose ``receiver`` for targets.
   * - ``radial_mlp, e, [C, C, 3C]``
     - Map scalar edges through the given widths. Hidden layers use LayerNorm and SiLU.
   * - ``zonal_seed, e, C``
     - Put one block of C scalars per degree into the local order-zero rows. All other orders start at zero.
   * - ``degree_gate, a, g``
     - Multiply a global spherical edge feature by one scalar per degree and channel. Pack gates in degree order.
   * - ``rotate, a`` and ``rotate_inv, b``
     - Transform global edge coefficients to local order-major storage and back. The inverse includes the truncation scale. Local values must return to the global frame before aggregation.
   * - ``so2_linear, b, {width: C, extra: [8]}``
     - Mix degrees and channels at each retained order. Nonzero orders pair +m and −m with complex weights. Name the local result first, then one scalar result per entry of ``extra``. Omit ``extra`` for a single output.
   * - ``s2_swiglu, b, scalars, [8, 8]``
     - For 2D local and 3D scalar channels, multiply two D-channel signals on the S² grid, gate, and merge a scalar SwiGLU path. Use even latitude count ≥ 2(lmax+1) and longitude count > 3 mmax to avoid aliasing orders in the projected product.
   * - ``so3_linear, a, width`` and ``degree, a, l``
     - Apply a distinct channel map per global degree with a scalar bias at degree zero, or extract a single degree from the global tensor.
   * - ``head_dot, q, k, H``
     - Dot pairs of scalar edge features within each of H equal channel groups.
   * - ``head_norm, a, H``, ``smooth_leaky_relu, a`` and ``head_score, a, H``
     - Apply LayerNorm within each head, activate scalar channels, or take a learned dot product per head. Use ``head_norm, a, {heads: H, norm: rms}`` for RMSNorm.
   * - ``attention, logits, window, options``
     - Compute one weight per head or focus group at each incoming edge. Choose the normalization below.
   * - ``head_mul, weights, values``
     - Broadcast each weight over a contiguous group of value channels and all its magnetic components.

For initialization, ``so3_linear`` and ``so2_linear`` accept
``{width: C, scalar_gain: 0.7071067811865475}``. By default the gain
scales the degree-zero output weights. For a ``so2_linear`` value map,
``m0_gain_rows`` overrides the number of leading order-zero weight rows
to scale. This matches EquiformerV3 when the input and output widths
differ. Extra order-zero outputs and biases retain their original values.
On a regular ``radial_mlp``, use
``{widths: [C, C, 6C], output_gain: 0.7071067811865475}`` to scale the
last weight matrix. Both gains are applied once at construction.
The V3 recipe uses these settings together with ``merge_layer_norm``
and a separate scalar branch.

Use ``{normalization: softmax, eps: 1.0e-12}`` for receiver softmax with
the cutoff inside normalization. A positive ``null_mass`` adds a competing
weight. ``graph_softmax`` rescales exponentials by the cutoff after maximum
subtraction and applies the cutoff again after normalization, as in
EquiformerV3. A positive ``softcap`` in ``graph_softmax`` maps each score
to ``softcap * tanh(score / softcap)`` before normalization.
``dpa4`` uses the squared envelope, learned null biases and
FP32 normalization within each focus group. All three take a positive
``eps``. For independent edge gates use ``{normalization: softplus}``
and apply any additional amplitude with ``mul``.

The compiler can combine receiver queries and sender keys into a sparse
dot product. It also combines head multiplication and receiver sums
when each intermediate has one consumer. The CUDA implementation checks
the temporary edge tensor size before choosing a fused contraction.
For example, the bundled four-head recipe uses ordinary PyTorch at
24,576 FP32 edges and fused contractions at 98,304 edges on the tested
V100. Inspect the per-block ``rewrites`` list for the algebraic changes.
Kernel selection happens at execution time.

Individual SO(2) orders and S² grids
-------------------------------------

In schema 2, ``sphere_channels`` sets the width of state ``s`` independently
of the scalar width ``channels``. If the widths match, the initial degree
zero holds the atom embedding. With unequal widths, ``s`` starts at zero.
Apply a ``linear`` projection and ``sphere_seed`` in the first block to
initialize it from the atoms.

The eSCN recipe uses ``sphere_seed`` to place a learned projection in
degree zero and zero all other coefficients. After gathering one endpoint
and rotating into the bond frame, ``so2_split`` exposes the retained orders.
For ``lmax: 2`` and ``mmax: 2``, the three shapes are ``[E, 3C]``,
``[E, 2, 2C]`` and ``[E, 2, C]``. The middle axis of each nonzero order
holds its positive and negative components. A bias-free linear map shares
its weights across both signs. The following example changes just the
first nonzero order and leaves the other two intact.

.. code-block:: yaml

   - [src, sender, s]
   - [local, rotate, src]
   - [[m0, m1, m2], so2_split, local]
   - [real, linear_no_bias, m1, 2C]
   - [imag, linear_no_bias, m1, 2C]
   - [mixed, so2_complex, real, imag]
   - [merged, so2_merge, m0, mixed, m2]
   - [samples, s2_grid, merged, {normalization: integral, resolution: [6, 7]}]
   - [activated, silu, samples]
   - [filtered, s2_project, activated]
   - [global_edge, rotate_transpose, filtered]
   - [updated, index_add_receiver, global_edge]

``so2_complex`` combines two matching nonzero orders as
``(real[+] - imag[-], real[-] + imag[+])``. Supply one input per order to
``so2_merge``, starting at zero. Each order must have the same channel
width per degree. ``rotate_transpose`` applies the transpose without the
truncation scale used by ``rotate_inv``. They agree at full order.
``index_add_receiver`` retains an autograd connection on an empty edge
list, so a parameter can receive zero gradients where ``sum_receiver``
would leave the gradient absent.

The regular ``s2_grid`` accepts global or local coefficients and uses ``integral`` or
``component`` normalization. ``s2_project`` returns to the original frame
and order layout. The optional resolution gives latitude and longitude
counts. Use an even latitude count of at least ``2(lmax+1)`` and a
longitude count greater than twice the largest retained order. A finite
grid approximates nonlinear maps. Increase the resolution to check
sensitivity to rotations. Each grid sample shares the same channel maps
and pointwise activation. The compiler rejects combining grids with
different frames, normalizations, resolutions or truncation scales.
For a local grid, ``rescale_by_mmax: true`` compensates for the dropped
orders when ``mmax < lmax``. The reverse projection uses the same option.
``sigmoid``, ``gelu`` and ``silu`` operate pointwise. Two matching grids
of equal width can also be multiplied with ``mul``.

For global coefficients, a Lebedev rule also supports a polynomial
product. For example, let ``up`` have twice the desired channel count.

.. code-block:: yaml

   - [samples, s2_grid, up, {quadrature: lebedev, normalization: norm}]
   - [[left, right], split, samples]
   - [product, mul, left, right]
   - [out, s2_project, product]

For :math:`L=\ell_{\max}`, synthesis matrix
:math:`S_{g,\ell m}=Y_{\ell m}(u_g)/\sqrt{L+1}`, probability weights
:math:`w_g` and :math:`P_{\ell m,g}=(L+1)(2\ell+1)w_g S_{g,\ell m}`,
this computes
:math:`P[(Sx)\odot(Sy)]`. With ``norm`` harmonics the ideal rule gives
:math:`PS=I` when it integrates the basis pairs. The default Lebedev
``component`` convention gives :math:`(PS)_\ell=(2\ell+1)I`.
The degree gains commute with rotations but change the outputs.
The product additionally requires exactness through the sum of both
input degrees and the output degree. At :math:`\ell_{\max}=2` this
is six and the 26-point rule integrates through seven. Stored table
errors still apply. See :ref:`dpa4-grid-witness`.
