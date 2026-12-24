Rotary and routed attention
===========================

This chapter changes how information reaches a value head. Compare a
:ref:`rotary score <eq-rotary-score>`, :ref:`edge-dependent order maps <eq-order-gates>`
and :ref:`recoupled neighbor sums <eq-wigner>`. See :doc:`math/attention`
and :doc:`math/sphere` for the equations.

Rotary attention in the bond frame
----------------------------------

In TECE, ``irreps_to_sphere`` and ``sphere_to_irreps`` connect a flat
direct sum to a spherical array. The direct sum must contain every
degree from zero to ``lmax`` with natural parity and the same number of
channels. For example, ``Cx0e + Cx1o + Cx2e`` has nine components per
channel. A spherical ``output_state: s`` exposes the array as
``atom_sphere_feature`` and its flat representation as ``atom_feature``.
With ``output_mode: layers``, each step is converted to the same flat
layout before the readout. For BOTNet, 16 channels and two interactions
give ``atom_feature`` of shape ``[N, 144, 2]``. The last spherical array
remains available as ``atom_sphere_feature``.

The first BOTNet interaction couples scalars with degrees 0, 1 and 2.
The second couples all three degrees with the same harmonics. Its
eleven allowed paths require ``11C`` radial weights per edge. The
``radial_mlp`` option ``{widths: [64, 64, 64, 11C], style: e3nn}`` uses
bias-free, fan-in normalized weights, SiLU normalized by its second
moment in the hidden layers and a linear output. Add ``activation: tanh``
to the e3nn options to change the hidden activation. Changing the
input irreps or allowed output degrees can change the required path count.

After rotating the endpoints, the recipe projects each one separately
with ``so2_uv``. The ``local`` layout keeps degrees from the absolute
order to ``lmax``. The ``uniform`` layout gives every signed order
``lmax + 1`` rows. The following instructions turn a radial basis into
a bias and a phase for a single attention head.

.. code-block:: yaml

   - [rotary, zero_linear, rbf, 2]
   - [[bias, offset], split, rotary]
   - [phase_unit, tanh, offset]
   - [phase, scale, phase_unit, 3.141592653589793]
   - [score, rotary_dot, query, key, phase, {normalization: uniform}]
   - [tempered, bounded_scale, score, {lower: 0.25, upper: 4.0, initial: 1.0}]
   - [logits, add, tempered, bias]

For multiple heads, set the projection width to twice the head count.
The channel width of the local queries and keys must be divisible by
that count. Each head rotates order :math:`m` of the key through
:math:`m\phi` radians. Order zero is unchanged. The score divides by
the square root of the component count times the channels per head.
Choose ``uniform`` or ``local`` to count components in the corresponding
layout, or ``none`` to omit this division. The bounded multiplier is
learned separately for each head.

On the value path, ``so2_modulate`` applies radial weights by order.
``so2_gate`` and ``so2_product`` act on projected features before
``head_mul``, inverse rotation and receiver summation. On atoms,
``irreps_square`` couples copies of the same feature channel.
``irreps_conditioned`` uses the element indicators supplied by
``element_types`` to mix the first- and second-order features separately.

To divide scalar or packed atom features by a learned function of
a neighborhood statistic, use
``[out, density_normalize, features, density, {alpha: 1, beta: 1}]``.
The second input has one scalar per atom. The denominator is
:math:`\alpha + \beta \rho_i`, with only exact zeros replaced by
:math:`10^{-9}`. In TACE and TECE the edge MLP, square, hyperbolic
tangent and receiver sum are separate instructions. The ``density``
option multiplies the bounded edge values by the cutoff before
summation. The ``no_cutoff_density`` option omits that multiplication.

Use ``irreps_uuu`` for products of two features with matching channel
multiplicities. For example, with a scalar, a polar vector and an even
degree-two feature, extend the correlation by one order as follows.

.. code-block:: yaml

   - [square, irreps_square, features, [0e, 1o, 2e]]
   - [third, irreps_uuu, square, features, {out: [0e, 1o, 2e], width: C}]

Both operations accept a list of output types or a mapping. Set
``width`` to separate the equal-width paths in a packed representation.
Use ``l1l2: "<="`` to keep paths whose first degree is at most the
second. The other comparisons are ``<``, ``>``, ``>=``, ``==`` and ``!=``.
The same filter is available on ``irreps_tp``. Only the square drops
antisymmetric terms that vanish for identical inputs. In an
``irreps_affine`` or ``irreps_conditioned`` projection, use
``allow_missing: true`` to permit output types absent from the input.

Local mixing and routed attention
----------------------------------

The DPA4 pipeline supplies ``edge_radial_features`` before message passing.
The width in ``embedding_inputs`` is the channel count per degree.
``sphere_backend: quaternion`` reuses one bond frame across the blocks.
The training frame samples an axial roll. ``dynamic_degree_mix`` updates
the local coefficients, and ``focus_so2_linear`` and ``focus_gate`` act
within each focus. The envelope appears both in the attention normalization
and in the message weights. The spherical feed-forward step uses
``s2_grid`` with ``quadrature: lebedev``, an explicit gated activation
and ``s2_project``.

The default ``ffn_grid_mode: swiglu`` preserves existing models.
For a new model using a polynomial S² product, put the following
under the DPA4 Core's ``params``.

.. code-block:: yaml

   ffn_so3_grid: true
   lebedev_quadrature: true
   ffn_grid_mode: product

This selects ``norm`` harmonics and replaces
:math:`a\,\mathrm{SiLU}(b)` by :math:`ab`. The exported recipe uses
the ordinary grid, split, product and projection instructions in
:doc:`recipe_spherical`. This changes predictions. The new tables are
reconstructed from the layout and a strict load rejects the historical
table keys. Keep the original mode for old checkpoints. See
:ref:`dpa4-grid-witness` for the comparison with DeePMD-kit.

The DPA4 preset and both supplied examples select ``inverse_rescale: degree``.
For a custom layer list, set this under the named Core's ``params``.
In an inline recipe the same option goes next to ``sphere_backend``.

.. code-block:: yaml

   sphere: {lmax: 2, mmax: 1, edge_sign: -1}
   sphere_backend: quaternion
   inverse_rescale: degree

.. warning::

   For ``mmax < lmax``, historical ``retained`` scaling breaks the rotation
   law after lifting. Only ``degree`` applies the same multiplier to
   every global order within a degree. See :ref:`dpa4-gain-witness`.

   Reproduce an old model with its original resolved layers or set
   ``inverse_rescale: retained`` explicitly. Omission in a custom Core
   or inline recipe preserves the historical behavior. A named checkpoint
   with a recognizable gain from the other convention emits a warning
   and uses the configured mode, even with strict loading. Inline recipes
   reconstruct the gain from configuration. Keep that file with the weights.
   Revalidate energies and forces after changing modes.

For E2Former-V3, ``roles`` divides the atoms into high and low groups.
Hydrogens belong to the low group. With ``water: true``, supply a binary
``hoh_o_mask`` of the same shape as ``Za`` to include water oxygens there.
Use zeros for a system without water. The high group uses ``sphere_channels``
(default C) and the low group uses ``low_width``. The input embedding
keeps width C.

Each block declares a route. ``A2H`` and ``A2L`` update the high or low
group from all atoms. ``H2A`` updates all atoms from the high group and
requires equal widths. ``x`` and ``source_x`` are read-only atom embeddings.
``bank_join`` combines compatible spherical channels, and ``row_gather``
selects the query and source rows. ``RoleReadout`` restores atom order.

Padded neighborhoods and Wigner sums
------------------------------------

The E2Former examples expose the neighborhood, score, value update and
feed-forward network separately. For example, these options select up to
32 short neighbors per atom and up to 64 nearby fragments, excluding
the atom's own group.

.. code-block:: yaml

   neighbors: {max_neighbors: 32}
   fragments:
     mode: kmeans
     center: geometric
     min_nodes: 24
     seed: 0
     cutoff: 15.0
     max_neighbors: 64
     exclude_self: true

Omit ``fragments`` for a short-range model. For fixed groups use
``mode: precomputed`` and supply ``cluster_ids`` per atom. Each structure
can start its labels at zero. The padded fragment graph uses geometric
centers. It supports ``kmeans`` and ``precomputed``. The fragment graph
without a neighbor cap is described in the next section.

Each receiver has a row of slots. ``neighbor_source`` indexes atoms and
``fragment_neighbor_source`` indexes fragments. The corresponding
``*_mask`` is true for occupied slots. Each feature array flattens the
atom and slot axes. The checker prevents using one neighborhood's mask
or indices on the other. Both provide ``*_distance`` and ``*_vector``.
``neighbor_rbf`` comes from the short-range basis layer. The LSR example
applies ``gaussian_grid`` and ``mask_neighbors`` once to the fragment
distances and carries that result in ``links``. Keep the Gaussian endpoint
and fragment cutoff in sync when changing the range.

Directional scores can apply a single SO(3) projection to atoms and
fragments while keeping their row indices separate. In an LSR long block
with ``normalized`` atom features and ``pooled`` fragment features, write

.. code-block:: yaml

   - [[qmap, kmap], so3_linear, normalized, pooled, 8]
   - [dst_map, neighbor_receiver, qmap, fragment_neighbor_source]
   - [src_map, neighbor_sender, kmap, fragment_neighbor_source]
   - [endpoints, concat, dst_map, src_map]
   - [sh, neighbor_harmonics, fragment_neighbor_vector, integral]
   - [directional, degree_dot, endpoints, sh]

The two inputs to the shared projection need matching degrees and channels.
``neighbor_harmonics`` defaults to ``norm`` and also accepts ``integral`` or
``component``. The single harmonic channel broadcasts across the endpoint
channels. ``degree_dot`` sums over orders within each degree and concatenates
the results in increasing degree order. The output has 16 channels per
degree in this example. Apply the radial gate, then use ``head_norm``,
``smooth_leaky_relu`` and ``head_score`` on the flattened slots.

The same slots work with other primary basis layers. For example, start
with ``recipe_m3gnet.yaml``, add ``neighbors: {max_neighbors: 2}`` to
``recipe`` and append these instructions to ``blocks.init.ops``.

.. code-block:: yaml

   - [profile, linear, neighbor_rbf, C]
   - [seed, sum_neighbors, profile, neighbor_mask]

Change the block's returns to ``{x: seed, bond: bonds}``. This gives the
atoms a two-neighbor radial embedding while the bond and triplet updates
still use the original graph. The projection sees all nine columns of
the spherical Bessel expansion, three radial functions for each of
three degrees.

For example, with four heads, 32 query channels per head and a radial
gate per head, the following instructions compute the short-range weights.

.. code-block:: yaml

   - [q, neighbor_receiver, query, neighbor_source]
   - [k, neighbor_sender, key, neighbor_source]
   - [dot, head_dot, q, k, 4]
   - [raw, mul, edge_gate, dot]
   - [scaled, divide, raw, 5.656854249492381]
   - [logits, smooth_leaky_relu, scaled]
   - [alpha, neighbor_softmax, logits, neighbor_mask]

The divisor is the square root of the query width per head.
``neighbor_softmax`` returns zeros at empty slots, including a receiver
with no neighbors. ``head_mul`` applies these weights to a radial profile.
``distance_divide`` divides by distance plus a positive epsilon. The
resulting coefficients must be zero at padded slots.

.. code-block:: yaml

   - [moment, wigner_sum, node_position, node_position, normalized,
      coefficients, neighbor_source, {order: 1, width: C}]

The operands are receiver positions, source positions, source features,
coefficients and source indices. ``order`` ranges from one through
``lmax``, up to four. The number of coefficient channels must divide
the source feature width. For fragment attention, substitute
``fragment_position``, the ``fragment_mean`` of the current spherical
features, coefficients on the fragment slots and ``fragment_neighbor_source``.
Both examples use first order. Changing the order also changes the
distance dependence of the solid harmonics. Review the radial weights
when designing a different interaction.

``sphere_norm`` normalizes a global spherical array. ``degree_bilinear``
contracts each degree independently and concatenates the invariant
channels. With ``lmax: 2`` and output width ``C`` per degree this gives
``3C`` scalar channels for a query or key network. The feed-forward
network uses ``replace_scalar`` to insert a separately activated degree
zero after projection from the S² grid. Extra spherical node states,
such as ``short_saved``, start at zero and can store a residual branch.

An axial value update
---------------------

E2Former-V2 uses the same query and key operations. Its radial profile
has one channel per head. After multiplying the profile by the masked
attention probabilities and dividing by distance, the recipe applies
the following operations.

.. code-block:: yaml

   - [value, so3_linear, normalized, C]
   - [expanded, axial_product, node_position, value]
   - [source_sum, neighbor_value_sum, expanded, coefficients, neighbor_source]
   - [value_sum, neighbor_value_sum, value, coefficients, neighbor_source]
   - [target_paths, axial_product, node_position, value_sum]
   - [difference, sub, target_paths, source_sum]
   - [moment, path_mix, difference, C]

``axial_product`` aligns the spherical array with the centered atom
position, applies the degree-one Clebsch–Gordan coefficients and the
radius, then rotates each output path back. All blocks use the same
atom frames within a forward call. At nonzero positions the roll in
the selected chart is random in training and zero in evaluation. At
the origin a shifted frame with fixed roll gives the linear extension
described in :doc:`recipe_symmetry`. Paths remain separate until
``path_mix`` applies a learned channel map for each output degree.

``neighbor_value_sum`` reads a spherical array or separate axial paths
with channels interleaved as ``[channels_per_head, heads]``. Supply one
weight per head and zero weights for padding slots. The channel width
must be divisible by the head count. The weighted sums above allow the
relative-position update to use products at atoms only.

CPU compilation of Wigner sums
------------------------------

In PyTorch 2.13 the default CPU Inductor force-training graph changed
the predicted energy in both FP32 and FP64 for E2Former and E2Former-LSR.
For recipes combining ``neighbor_softmax`` and ``wigner_sum``, ordinary
``torch.compile`` applies the following CPU training checks.

* With atom neighbors, it disables Inductor's ``pattern_matcher`` during
  lowering. If the backend lacks this option or you explicitly enable
  the pass, training uses native derivatives.
* With padded fragment neighbors, disabling that pass restored the
  energy and force values but some parameter gradients remained
  incorrect. Ordinary compilation selects ``aot_eager`` for the CPU
  training graph in both precisions. The same backend applies to the
  named LSR binding when it has a long-range tower.

Inference and Enerzyme's own rewrites keep their usual settings.
