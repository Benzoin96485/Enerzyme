Direct sums and angular coupling paths
======================================

Start with a :ref:`direct sum <eq-ir-layout>` when different degrees need
different channel counts. First choose the :ref:`allowed degrees <eq-cg>`,
then the :ref:`channel connections <eq-ir-path>`. See :doc:`math/irreps`
and :doc:`math/sphere` for the packed and spherical layouts.

Direct sums and tensor products
-------------------------------

An ordered layout such as ``2Cx0e + Cx1o`` describes two banks of even
scalars and one bank of polar vectors. Within a block the compiler
preserves the layout including parity, even for two arrays of equal total
width. Packed arrays use e3nn's flat channel-major order. You can unpack
them with a gate or keep a direct sum in ``x`` across multiple blocks.

.. code-block:: yaml

   - [sh, irreps_harmonics, 1]
   - [mix, irreps_linear, x, Cx0e]
   - [source, sender, mix]
   - [weights, linear_no_bias, rbf, 2C]
   - [messages, irreps_tp, source, sh, weights, [0e, 1o]]
   - [pooled, sum_receiver, messages]
   - [conv, irreps_linear, pooled, 2Cx0e + Cx1o]
   - [[scalar, polar], irreps_gate, conv, Cx0e + Cx1o]

* ``irreps_harmonics`` reads component-normalized spherical harmonics
  from degree zero through the requested maximum (1 to 5). Blocks on
  the same graph can reuse the cached array.
* ``irreps_pack`` joins two fields on one domain. Chain it to build longer
  layouts. ``irreps_linear`` mixes channels of matching degree and parity.
* ``irreps_tp`` keeps the first input's channel index on each allowed
  tensor-product path. Supply one scalar weight per channel pair on each
  path. Construction rejects unreachable types and incorrect weight counts.
* ``[skip, irreps_fc, atoms, atom_embedding, 3Cx0e + Cx1o + Cx1e]``
  learns a fully connected tensor product. A partially reachable layout
  yields zero in the missing paths, allowing addition to a convolution.
* ``irreps_gate`` declares its output layout, with scalars first. Supply
  one additional even gate channel per nonscalar copy in the sorted input
  layout. The gate applies normalized SiLU to even scalars and gates and
  normalized tanh to odd scalars. Output names follow the declared order.
  Use the object form below to keep a single flat tensor. A packed state
  can supply ``output_state`` in ``feature`` or ``layers`` mode. A downstream
  equivariant readout receives the full layout through ``feature_irreps``.

.. code-block:: yaml

   schema: 2
   channels: 16
   num_rbf: 8
   cutoff: 5.0
   edge_convention: receiver_i
   vectors: false
   state:
     features: {domain: node, irreps: Cx0e + Cx1o}
   output_state: features
   output_mode: feature
   blocks:
     step:
       ops:
         - [source, sender, x]
         - [sh, irreps_harmonics, 1]
         - [weights, linear_no_bias, rbf, 2C]
         - [msg, irreps_tp, source, sh, weights, [0e, 1o]]
         - [pooled, sum_receiver, msg]
         - [mixed, irreps_linear, pooled, 2Cx0e + Cx1o]
         - [activated, irreps_gate, mixed, {out: Cx0e + Cx1o, even: silu, gate: sigmoid}]
       returns: {x: x, features: activated}
   schedule: [step]

For a norm activation use ``{out: Cx0e + Cx1o, mode: norm, even: silu}``.
Its input already has the output layout and needs no additional gate
channels. The gate form accepts ``odd: tanh`` for odd scalars.

The ``irreps_tp`` option ``{out: [0e, 1o], order: input}`` fixes the radial
weight order by input path. Set ``merge: false`` when a later operation
needs separate copies of identical output types. The default orders paths
by output and merges matching types. For ``irreps_rms_norm``, choose
``balance: block`` for Nequix or ``balance: channel`` for EQNorm.
``irreps_linear`` accepts an ``out`` layout and optional ``bias: true``
for the even scalars. Set ``allow_missing: true`` on a skip projection
to fill unreachable types with zeros.

By default the recipe evaluates spherical harmonics on unit edge
directions. Set ``normalize_harmonics: false`` at the top level of a
schema 2 recipe to evaluate them on the full displacement. Each
degree then carries the corresponding power of the edge length.
``harmonics_sign`` still selects the orientation of the displacement.

.. _recipe-weighted-paths:

Choosing individual weighted paths
----------------------------------

Use the short ``irreps_tp`` form above for all allowed paths. To choose
a sparse subset or tie several contributions to one output, specify
``paths``. Each triple gives the zero-based left, right and output
slots. ``out`` declares the output slots in order.

In :download:`weighted_paths.yaml <../../../enerzyme/config/recipes/weighted_paths.yaml>`,
the sender carries eight scalar channels and eight vector channels.
The filter carries two of each. A radial network predicts five
independent blocks of ``8 × 2`` weights for each edge.

.. code-block:: yaml

   - [radial, radial_mlp, rbf, [C, 10C]]
   - [weights, mul, radial, window]
   - [messages, irreps_tp, source, filter, weights, {
       out: [0e, 1o, 2e],
       paths: [[1, 1, 2], [0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]]
     }]

The first path projects two vectors to a quadrupole. The third
projects the same vectors to a scalar and adds it to the second
path's scalar. The two vector products read weight offsets 0 and 32.
Sharing their angular projection leaves both weight blocks trainable.
The last two paths add a vector–scalar and a scalar–vector term.

.. code-block:: bash

   spec=enerzyme/config/recipes/weighted_paths.yaml
   python -m enerzyme.models.mp.recipe "$spec" --contractions
   python -m enerzyme.models.mp.recipe "$spec" --variants --algebra

Each path consumes the product of its two input multiplicities in
scalars. The output keeps the left multiplicity, so all contributions
to one slot must agree on that width. The checker validates the total
weight width, angular momentum and parity, rejects duplicate triples
and requires every output slot to receive a contribution. To keep
adjacent copies of one type separate for later operations, set
``merge: false``. Explicit paths already determine the order and
selection, so omit ``order`` and ``l1l2``.

.. _recipe-full-channels:

Mixing all channels
-------------------

Use ``irreps_fc`` for a full channel product (``uvw``). Its output
width ``w`` can differ from both input widths. The two-input form
learns one shared bank for all rows, as in a species-dependent skip.
With a third input the program supplies the weights. A radial network
can then predict different matrices on each edge.

.. code-block:: yaml

   - [radial, radial_mlp, rbf, [4C, 64]]
   - [weights, mul, radial, window]
   - [message, irreps_fc, source, filter, weights, {
       out: "3x0e + 2x2e",
       paths: [[1, 1, 1], [0, 0, 0], [1, 1, 0]]
     }]
   - [pooled, sum_receiver, message]

In :download:`channel_mixing.yaml <../../../enerzyme/config/recipes/channel_mixing.yaml>`
the source has four copies of each input type, and the filter has
two. Each path consumes ``u × v × w`` numbers. The vector–vector
path to the quadrupole needs 16, then the two paths to the scalar
need 24 each. The starting offsets are 0, 16 and 40. The checker
rejects a bank whose row width differs from 64. All three paths
keep their own coefficients even when two write to one slot.

To use shared parameters, omit ``weights`` from the product and
remove the two unused lines that compute them. To include all
symmetry-allowed paths, replace the options mapping with the output
layout string and adjust the weight count for the new paths.
The implicit form permits unreachable zero slots in a residual
projection. An explicit path list must populate every declared slot.

.. code-block:: bash

   spec=enerzyme/config/recipes/channel_mixing.yaml
   python -m enerzyme.models.mp.recipe "$spec" --contractions
   python -m enerzyme.models.mp.recipe "$spec" --variants --algebra
   enerzyme calibrate --recipe "$spec" --device cpu --atoms 32 \
       --algebra --repeats 8 --expected-calls 500 --replay --holdout-seeds 295 81 \
       --out local.json

Read ``weight_axes`` for the weight dimensions and ``channel_mix``
for the source of the channel map. See
:ref:`Full channel products and neighbor sums <recipe-full-projection>`
for the contraction order and conditions for moving a map past a sum.

Packed states and original edges
--------------------------------

A named state can retain mixed degrees between blocks. For example,
xPaiNN uses 480 components but needs only 224 scalar gates per atom.
The same layout can be supplied by an embedding on edges.

.. code-block:: yaml

   edge_set: lr
   window_input: edge_envelope_weight
   embedding_inputs:
     edge_harmonics: {irreps: &layout "128x0e + 64x1o + 32x2e"}
   state:
     moments: {domain: node, irreps: *layout}

``edge_set: lr`` reads the original indices and distances, including
periodic image offsets. Keep all edge features in this order. The
short-range field ``cutoff_values_sr`` belongs to a different index set.
XequiNet evaluates its cosine on every supplied edge, so truncating the
list can change predictions. Use the :ref:`compatible XequiNet version <xpainn-install>`
for ``XPaiNNEmbedding``.
Its ``edge_irreps`` parameter selects the emitted harmonic layout.

* ``irreps_scale`` accepts one weight per row or one per irrep copy.
* ``irreps_dot`` contracts matching copies from two identical layouts.
  ``irreps_norm`` returns the length of each copy. Its optional
  ``component_shift`` precedes the norm and ``offset`` follows it.
  The XPaiNN example reproduces its small component shift. See the
  :ref:`value bound and derivative counterexample <eq-ir-norm>`.
  For a smooth invariant gate use
  ``[length, irreps_norm, v_map, {smoothing: 1.0e-5, offset: -1.0e-5}]``.
  For a second invariant example see
  :download:`moment_normalization.yaml <../../../enerzyme/config/recipes/moment_normalization.yaml>`.
  It applies a sigmoid to the unshifted lengths and scales each complete
  copy before taking a dot product.
* ``irreps_batch_norm`` applies e3nn batch normalization to packed features.
  ``irreps_shifted_layer_norm`` centers even scalars, normalizes each row by
  the root mean square of its irrep lengths and learns one weight per copy.
  It accepts the same two shifts as ``irreps_norm``. Use ``{}`` for zero shifts.
  Set ``{smoothing: 0.0031622776601683794}`` to add :math:`10^{-5}` to
  the mean square before taking the reciprocal root.
* ``index_add_receiver`` preserves the autograd path on an empty graph.
  An optimizer can treat a zero gradient differently from a missing one.
  In ``[atoms, index_add_receiver, scalar, x]``, accumulation starts from
  ``x`` and leaves it unchanged. Omitting the last input starts from zero.
* Scalar projections also accept ``relu``, ``leaky_relu`` (slope 0.01),
  ``mish`` and ``softplus``.

Neighbor slots and spherical grids
-----------------------------------

A ``biknn`` declaration prepares the two neighbor orderings and their
validity mask before the Core. The node at slot zero is the center.
Use ``mask_neighbors`` with ``slot_valid`` to zero padding.
``slot_reverse`` changes the direction for ``slot_attention``.
``slot_split`` and ``slot_join`` separate or recombine the node and
neighbor channels. The all-pairs distance bias is only needed by
``sinc_attention``. The shipped AllScAIP example follows the default
model's use of laboratory-frame harmonics. Its outputs can change under
rotation when ``edge_lmax`` is positive.

The :download:`invariant slot example <../../../enerzyme/config/recipes/slot_invariants.yaml>`
uses ``slot_invariants`` to couple scalar channels to the angular basis.
It preserves the signed scalar channels and uses norms for higher
degrees. ``slot_mean`` averages only the valid slots. Set
``use_freq_mask: false`` to omit directional frequency modulation.
The two neighbor orderings share the same geometry. CUDA FP32 force
inference with ``slot_invariants`` uses ``force_pointwise_cat=True``
to preserve the coordinate derivative. Ordinary ``torch.compile``
applies this automatically. For full-graph Inductor compilation pass
``options={"force_pointwise_cat": True}``.

Use ``biknn.radial_width`` when the slot expansion width differs from
the outer RBF width. With ``distance_function: silu``, the geometry layer
owns the learned distance projection. Older version 1 checkpoints
omitted its weights. Loading such a checkpoint with version metadata
issues a warning and keeps the new projection's initial values.

For fixed capacity, set both ``biknn.max_atoms`` and
``biknn.max_batch_size``. The limits count atoms and molecules in the
whole batch. This mode supports slot state with a scalar feature head.
``single_system_no_padding`` accepts a single unpadded system.

For a bond-centered grid, declare ``spin_grid`` with ``latitude``,
``longitude`` and ``max_neighbors``. The symmetric cap retains both
directions if either endpoint selects a pair. The resulting ordered
edges are the domain of the bond state, including its radial input.
By default ``spin_frame`` holds the detached weights and indices.
For a differentiable projection on each open branch, use
``spin_grid: {latitude: 16, longitude: 12, max_neighbors: 40, angular_smoothing: 1.0e-4}``.
See :ref:`SpinConv interpolation <spin-projection-response>` for the change in model predictions.
With 32 input channels this
convolution uses four groups.

.. code-block:: yaml

   - [spin, spin_convolution, bond, spin_frame, {width: 256, group_channels: 8}]
   - [gate, species_gates, x, {domain: edge, hidden: C, experts: 8}]
   - [expanded, linear, spin, 2048]
   - [activated, silu, expanded]
   - [mixed, expert_sum, activated, gate]

``species_gates`` learns separate maps of the sender and receiver and
normalizes expert weights with softmax. Use ``domain: node`` to evaluate
both maps at one atom. ``expert_sum`` treats the final dimension as
contiguous expert vectors, so the example returns 256 channels.
These two operations also work without a spherical grid.
The :download:`degree-normalized example <../../../enerzyme/config/recipes/degree_normalized.yaml>`
mixes four radial experts, divides by the square root of each receiver's
degree and clamps the degree to at least one for isolated atoms.

Channelwise products and bilinear gates
----------------------------------------

In the EquFlashV2 example, the first convolution maps an even scalar
embedding and degree-zero through degree-two harmonics to a direct sum.
Each output has ``C`` channels. The radial MLP supplies ``3C`` weights.

.. code-block:: yaml

   - [weights, radial_mlp, rbf, {widths: [32, 32, 3C], style: e3nn}]
   - [message, irreps_channelwise, src, sh, weights, {out: Cx0e + Cx1o + Cx2e, mode: uvu, merge: false}]
   - [pooled, sum_receiver, message]
   - [conv, divide, pooled, 1.0]
   - [mid, irreps_linear, conv, 8Cx0e + Cx1o + Cx2e + Cx1o + Cx2e]
   - [[raw, gates, left, right], irreps_bilinear_split, mid, {out: Cx0e + Cx1o + Cx2e, copy_major: true}]
   - [act, silu, raw]
   - [coeff, silu, gates]
   - [higher, irreps_channelwise, left, right, coeff, {out: Cx0e + Cx1o + Cx2e, mode: uuu, min_dim: true, merge: false}]
   - [joint, irreps_pack, act, higher]

For each allowed path :math:`p=(\ell_1,\ell_2,L)`, the channel-aligned
product ``uuu`` computes, up to the tensor product normalization,

.. math::

   y^{p}_{uM}=w^p_u\sum_{m,n}
       C^{LM}_{\ell_1m,\ell_2n}\,a_{um} b_{un}.

For ``uvu`` replace :math:`w^p_u b_{un}` by
:math:`\sum_v w^p_{uv} b_{vn}`. By default paths sharing an output
are summed. With ``merge: false`` they occupy independent slots in
increasing degree order, so a later linear layer can mix them freely.
The weight order follows these slots for ``uvu`` and the input-pair
order for ``uuu``.

* ``min_dim: true`` keeps paths with :math:`\ell_1\geq\ell_2` in
  ``uuu``. Here seven gates per channel include the two scalar paths
  :math:`1\otimes1\to0` and :math:`2\otimes2\to0`. The remaining
  scalar channel supplies ``raw``.
* ``irreps_bilinear_split`` reads the gate weights first, then the scalar
  activation inputs and two copies of the higher degrees. It returns the
  activation inputs, gate weights and two factors. The right factor starts
  with unit scalars. The activation and the product remain separate.
  The current named model and recipe use complete copies. Loading the
  GGNN release permutes the projection columns to match this order.
  See :doc:`recipe_public_variants` for the weight conversion.
* ``irreps_rms_norm`` centers even scalars and balances the contribution
  of each degree to a shared RMS. ``irreps_embed`` copies terms of equal
  multiplicity and type, drops unused terms and zero-fills new ones.
  ``irreps_unpack`` gives one output per packed term, with the magnetic
  axis before channels for nonzero degrees.

Contract into the receiver
~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a channel-preserving path :math:`p` with a separate radial weight
per edge, first contract the second operand with its coupling table.
Include the path normalization in :math:`C^p`. With :math:`s(e)` and
:math:`t(e)` the two endpoint indices, the same sum can be evaluated as

.. math::

   H^p_{evmM} &= \sum_n b^p_{evn}\, C^p_{mnM},\\
   z^p_{iuM} &= \sum_{e:t(e)=i}\sum_{m,v}
       a^p_{s(e)um}\,w^p_{euv}\,H^p_{evmM}.

A single matrix multiplication can compute all the :math:`H^p`
blocks. The second contraction writes into the final receiver. It
can omit both the repeated sender features and the per-edge output.
For a row-local ``uuu`` gate, use only :math:`v=u`, with no endpoint
reduction. Independent paths stay independent, also when their degrees
coincide. The implementation caches layout indices and reads the current
coupling buffers on every call.

For an upstream gradient :math:`g^p_{iuM}`, the radial derivative is

.. math::

   \bar w^p_{euv}=\sum_{m,M}g^p_{t(e)uM}\,a^p_{s(e)um}\,H^p_{evmM}.

Differentiating this expression and the analogous contractions for
:math:`\bar a` and :math:`\bar H` gives the mixed derivatives needed
when training on forces. The backward pass recomputes :math:`H` to
reduce saved activations. A differentiable PyTorch path handles
higher derivatives.

The recipe compiler recognizes a private tensor product followed by
an endpoint sum. A gather can move into it only when no other use needs
the gathered values. An externally weighted path can also start from
edge features. The same runtime supports native convolutions and gates.
A developer can check dispatch on a specific call.

.. code-block:: python

   from enerzyme.models.mp.nn.md_kernels import channel_product_kernels

   with channel_product_kernels("grouped") as counts:
       out = net(batch)
   print(counts["executed"], counts["attempts"], counts["launches"])

The counters describe forward sites and contraction launches.
``joint`` launches all paths together. ``grouped`` groups paths with
similar widths to reduce padding at the cost of extra launches.
``channels_last`` also changes the order of the input and output
components when the kernel can gather directly from nodes. Within a slot
of multiplicity :math:`U` and degree :math:`\ell`, it uses

.. math::

   a'_{i,m U+u}=a_{i,u(2\ell+1)+m},\qquad 0\le m\le 2\ell .

Adjacent channels now have adjacent addresses inside the contraction.
The permutation and its inverse act once per node. Weights and angular
coefficients keep their original layout. This can pay off with many
neighbors and broad slots. For edge inputs the same request runs the
grouped schedule. Inspect ``counts["reordered"]`` to tell how many
forward sites actually changed layout.

``segmented`` uses the same layout for a gathered product. Let
:math:`b_e` be one path's weighted contribution and :math:`t(e)`
its destination. Within each tile of four consecutive edges, split
the rows into maximal runs :math:`S` of equal destination. The resulting
sets :math:`\mathcal S` partition the edges, so in real arithmetic

.. math::

   \sum_{e:\,t(e)=i} b_e =
   \sum_{S\in\mathcal S:\,t(S)=i} \left(\sum_{e\in S} b_e\right).

The inner sum stays in registers. Only the outer sum needs atomic adds.
A run ends at each change of destination or tile boundary, including the
last partial tile. This needs no sort, stored run lengths or assumption
about edge order. Each edge still receives the same output adjoint
during the reverse pass. The extra comparisons and register pressure
can outweigh the reduction in writes. Check ``counts["segmented"]``
for actual uses of this schedule.

The ordinary route is always a candidate. Use
``calibrate_layers(..., algebra=True)`` on a representative CUDA batch.
In FP64 the segmented candidate applies only to externally weighted
``uvu`` products with both a node gather and a receiver reduction.
It does not change the dtype of inputs, Wigner coefficients or
accumulators. A row product elsewhere in the same graph can keep its
original implementation. The calibration checks that the selected
sites actually ran and tests values and derivatives before crediting
any speedup.

To measure that candidate directly, replace ``"grouped"`` in the
example above with ``"segmented"``. A checkpointed layer can recompute
the product during backpropagation. The counter then includes the
repeated calls. For an eligible FP64 path with :math:`U` channels and
:math:`K=2\ell_{\rm out}+1` output components, the current bounds
are :math:`U\le512` and :math:`K\le16`. When :math:`K>8`, the
channel limit is 64. The compiler also checks input dimensions,
path counts and temporary storage.

FP32 requires full matmul precision. Deterministic algorithms,
autocast, hooks on the product, functional transforms or an
unavailable backend keep the original contraction. Atomics can
change reduction order even with FP64 inputs. Recheck
:doc:`training gradients <recipe_devices>` on held-out data and
repeat calibration after changes of size, device or training mode.
See :doc:`../operations/receiver_execution` for MD and replay.

.. _short-channel-products:

Scalar legs and vector cross products
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Try :download:`two_hop_channels.yaml <../../../example/compiler/two_hop_channels.yaml>`.
It sums gated scalar and vector features into each atom's local
environment. A second edge mixes the two endpoint environments. Its
five radial gates control two scalar paths, two polar paths and one
axial path. The following operation works with no architecture preset.

.. code-block:: yaml

   - [source, sender, environment]
   - [target, receiver, environment]
   - [radial, radial_mlp, rbf, [C, 5C]]
   - [weights, mul, radial, window]
   - [messages, irreps_channelwise, source, target, weights,
      {out: Cx0e + Cx1o + Cx1e, mode: uuu}]

Consider one channel with inputs :math:`(s,\mathbf x)` and
:math:`(t,\mathbf y)`. Absorb the path normalization into the five
weights :math:`w_p`, keeping the real Wigner coefficients explicit.
Numbering the paths by their terms here, the three outputs are

.. math::

   h_{0e} &= w_1 s t + w_2 \mathbf x^\top\mathbf y / \sqrt{3},\\
   \mathbf h_{1o} &= (w_3 s \mathbf y + w_4 t \mathbf x) / \sqrt{3},\\
   \mathbf h_{1e} &= w_5 (\mathbf x \times \mathbf y) / \sqrt{6}.

The compiler uses the ordered paths in the actual product. It preserves
parity, normalization and every independent weight. The scalar rules
also apply at arbitrary degree :math:`\ell` with divisor
:math:`\sqrt{2\ell+1}`. The same rules handle the shared parameters in
``channel_product``. On CPU the compiler can evaluate this form directly
in PyTorch for FP32 and FP64 inputs.

For a short product the CUDA ``direct`` schedule expands the terms
once. For a test tensor :math:`G`, write its pairing with the output as

.. math::

   \Phi(X,Y,W,G) =
   \sum_{e,u,t} c_t X_{e,i_t,u} Y_{j(e),k_t,u}
   W_{b(e),p_t,u} G_{e,o_t,u} .

Here :math:`u` indexes channels and :math:`t` selects a signed product
of components. :math:`j(e)` is either the edge or a private endpoint
read. :math:`b(e)` is the edge for radial weights and one common row for
shared weights. Writing :math:`\partial_G\Phi` gives the output.
Writing :math:`\partial_X\Phi`, :math:`\partial_Y\Phi` or
:math:`\partial_W\Phi` gives a pullback with the same coefficients.
Applying the rule again differentiates a force loss. An endpoint
pullback adds contributions to the owning atom. A shared weight
pullback reduces partial sums over blocks of edges.

To inspect a single compiled step, use
``channel_product_kernels("direct")`` in the example above. Only a
whole product made of these paths qualifies. The current CUDA FP32
kernel allows up to 32 terms and one common power-of-two channel count
through 256. Other products can still use the schedules above. Inspect
the counters and compare with the ordinary step. For the automatic
choice and a held-out example see :ref:`channel-holdout`.

.. _equflashv2-gate-witness:

EquFlashV2 layouts and checkpoints
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For example, with ``copy_major: true``, two copies of
:math:`1o \oplus 2e` have the order :math:`(1o,2e,1o,2e)`.
Splitting this array as :math:`(1o,1o,2e,2e)` can cut through an
irrep and break rotation equivariance. Both EquFlashV2 gates require
complete copies, including when the gate options are omitted.

See :doc:`recipe_public_variants` for the conversion of public GGNN weights.
The following test injects the invalid split on an isolated gate and
uses a single angular degree as a control.

.. code-block:: console

   python -m scripts.audits.check_equflashv2_gate
   python -m scripts.audits.check_equflashv2_gate --ggnn /path/to/GGNN

Use a trusted checkout of
`SamsungDS/GGNN at a25dfa4 <https://github.com/SamsungDS/GGNN/blob/a25dfa4735582ade72b3e3a2dd33074c43d9fe73/GGNN/model/EquFlashV2/nn/nonlinears.py#L217-L266>`_
with its e3nn and cuEquivariance dependencies for the second command.
The script loads the upstream gate directly. The official linear layer
targets a degree-sorted input and the gate splits the multiplicity axis
of each degree. Enerzyme emits two consecutive copies. The two correct
splits recover both input factors exactly. The test records them at the
tensor product and measures each gate's relative equivariance residual
using its own output representation. The product output widths can differ.

With two channels each of ``0e``, ``1o`` and ``2e`` the two layouts
have identical flat widths but different component order. A single
higher degree alone hides this error. This experiment checks the
gate in isolation.

Spherical cluster expansions
-----------------------------

In TACE the radial network supplies one weight per allowed angular
coupling and channel. The first block takes a scalar input and uses four
paths, one per harmonic degree from zero to three. The second takes three
degrees of node features and uses 17 paths. When changing the allowed
degrees, adjust the width of ``radial_weights`` in each block to match.
The checker validates the number of paths in ``irreps_tp``.

Both blocks share an instruction sequence for the expansion. After gating,
``irreps_conditioned`` mixes the projected features directly and also mixes
their ``irreps_square`` products. The two maps have separate parameters.
The shipped TACE example uses the default spherical basis. To export the
Cartesian program, build the named TACE model with ``tensor_basis: cartesian``
and ``block_backend: recipe``, then read ``model.block_recipe["template"]``.
``cartesian_project`` removes traces and symmetrizes a dyad.
``cartesian_couple`` selects an output rank from two Cartesian inputs.
``cartesian_linear`` and ``cartesian_conditioned`` mix channels at fixed
rank. Only scalar outputs allow a bias. ``cartesian_zeros`` initializes
an empty rank channel using the input's domain and width.

Symmetric products and pair environments
----------------------------------------

MACE keeps a direct sum of density coefficients on each atom. The
following instructions contract each channel with itself, mix the
channels and add a residual connection. The skip branch must have the
same output types in the same order.

.. code-block:: yaml

   - [contracted, irreps_symmetric, density, attributes, {out: Cx0e + Cx1o, correlation: 2}]
   - [projected, irreps_linear, contracted, Cx0e + Cx1o]
   - [result, add, projected, skip]

``correlation`` includes orders one through the specified integer, up to
four. The input must contain a scalar and higher degrees with equal
multiplicity. Select output types from that input with the same channel
count. ``attributes`` comes from ``element_types``. A learned scalar array
can take its place. The one-hot optimization below then stays off.

For a continuous attribute, try the
:download:`cluster correlation example <../../../enerzyme/config/recipes/cluster_correlation.yaml>`.
Set ``channels: 32`` and replace only the instruction producing ``square``.
Keep the existing density calculation and the subsequent third factor.

.. code-block:: yaml

   - [square, irreps_symmetric, features, density, {out: Cx0e + Cx1o + Cx2e, correlation: 3}]

Here ``square`` is the name consumed by the next instruction. Its value
now contains a learned polynomial through degree three. Multiplication
by ``features`` raises the highest degree in those features to four.
This edit changes the model and requires a new fit.

The eager implementation can
:ref:`share the lower-order coefficients <eq-ir-symmetric>` when the
attribute has one column and there are at least two lower orders.
It supports FP32 and FP64 on CPU. On CUDA, the path requires FP64 and
more than one angular component per channel. A scalar-only input would
otherwise turn a multiplication into many one-by-one matrix products.
Random masks on weights, hooks on component maps, autocast and edited FX
expressions retain their usual calls. The implementation never caches
fitted coefficients across updates. Check a force loss as well as the
forward result since ``density`` itself varies with the coordinates.
For a comparison with public weights, see the
:ref:`MACE-POLAR measurements <polar-shared-coefficients>`.

Allegro builds local environments from spherical harmonics. Here the
scalar and vector terms of ``sh`` each have multiplicity one.

.. code-block:: yaml

   - [sh, irreps_harmonics, 1]
   - [initial, weighted_channels, sh, tensor_weight, 32]
   - [env0, weighted_channels, sh, w0, 32]
   - [sum0, sum_receiver, env0]
   - [local0, receiver, sum0]
   - [tensor1, channel_product, initial, local0, [0e, 1o]]
   - [[s1, v1], irreps_unpack, tensor1]

With 32 output channels, supply 32 shared weights per edge or 64
weights in channel-major order for two distinct terms. Each
``channel_product`` couples matching channels of its operands with a
learned weight per path and channel. Its output follows the requested
type order. A single ``0e`` output can feed a scalar map directly.
Use ``{out: [0e, 1o], path_channel_coupling: false}`` in place of the
list to share each path weight across its channels.

.. _indexed-environments:

Build a message from both endpoint environments
------------------------------------------------

A bond can see the surroundings of both of its atoms. The following
standalone program needs no named Core. It uses one set of edge features
twice, first to describe the local environment and then to pass a message.

.. literalinclude:: ../../../example/compiler/indexed_channels.yaml
   :language: yaml

Write :math:`e=(i,j)` for a directed edge with receiver :math:`i` and
sender :math:`j`. The embedding supplies atom channels :math:`x` and
radial features :math:`b`. The radial MLP produces three coefficients
per channel, one for each degree :math:`\ell=0,1,2`. With the window
:math:`w` and harmonics :math:`Y`, the first five rows compute

.. math::

   X_{ij,u}^{\ell m}
   =w(r_{ij})\,\mathrm{MLP}(b_{ij})_{u\ell}\,x_{ju}\,
     Y_{\ell m}(\hat r_{ij}), \qquad
   D_{iu}^{\ell m} = \tfrac14\sum_j X_{ij,u}^{\ell m} .

The sum and scaling produce one environment :math:`D_i` per atom.
The fixed quarter here is a design choice. No division by the changing
neighbor count is required. The two ``channel_product`` rows have
independent learned coefficients :math:`\theta^{(q)}_{p,u}` per coupling
path :math:`p` and channel :math:`u`. For each allowed output degree,
write the contraction as

.. math::

   \mathcal C_q(A,B)_{u}^{LM} =
   \sum_{p=(\ell_1,\ell_2,L)}
   \theta^{(q)}_{p,u}\,s_p\sum_{m,n}
   C^{LM}_{\ell_1m,\ell_2n} A_u^{\ell_1m} B_u^{\ell_2n} .

Here :math:`s_p` includes path normalization. The first product
retains ``0e``, ``1o`` and ``2e``. The second returns an even scalar.

.. math::

   U_{ij} = \mathcal C_1(X_{ij},D_j),\qquad
   m_{ij} = \mathcal C_2(U_{ij},D_i)^{00},\qquad
   x'_i=x_i+W\sum_j m_{ij}.

To make a controlled change, remove the sender coupling and feed
``edge`` directly into the remaining product. Remove the unused
``source`` row as well. This preserves the output type and changes
the information transmitted by each edge. It also changes the parameter
set, so compare new fits. To test an implementation change at fixed
weights, leave the source untouched and compare the
:ref:`two contraction orders <shared-endpoint-cg>`.
