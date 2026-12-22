Densities, moments and recursive products
=========================================

Start with :ref:`a density <eq-density>` if you need several
correlations of the same neighborhood. Use :ref:`shell mixing <eq-shell>`
to share filters, then :ref:`invariant products <eq-invariant-density>`
to remove orientation. See :doc:`math/moments` for the full derivation.

Cartesian densities and reusable filters
-----------------------------------------

The CACE water example pairs the receiver and sender embeddings with
``channel_outer``. A square linear map with ``init: identity`` can learn
a separate receiver embedding. ``bond_length`` exposes the supplied
distance as a column. ``bond_direction`` divides the displacement by
that distance with a lower bound of ``1e-12``. This keeps both inputs
differentiable when supplied independently.

.. code-block:: yaml

   - [radial, mul, rbf, window]
   - [angular, cartesian_basis, bond_direction, 3]
   - [edge, density_product, radial, angular, pair]
   - [raw, sum_receiver, edge]
   - [bank, shell_filter, raw, 12]
   - [mixed, shell_mix, raw, bank]
   - [initial, density_invariants, mixed, 3]

Choose a nonnegative maximum angular degree. Degree three gives
20 monomials including the constant. With six radial channels and
nine pair channels the edge density has shape ``[edges, 6 * 20, 9]``.
``shell_filter`` uses the density layout to size its parameters.
``shell_mix`` applies that bank independently at each degree and chemical
channel, here changing six radial functions to twelve. Pass the same
``bank`` to later mixes to share its weights. For invariant orders 1
through 4, the checker derives the width from the allowed contractions.
Order three in this example gives six invariants per radial function
and channel, hence 648 scalar features per atom.

``shell_gate`` multiplies each degree and chemical channel by a scalar
shared across radial functions. In the ethanol example, the following
branch also filters the sender density. The rate and amplitude are
learned independently for each degree, radial function and channel.
The final argument sets the length used to initialize the rates.

.. code-block:: yaml

   - [source, sender, mixed]
   - [filtered, shell_decay, source, bond_length, window, 4.0]
   - [a, sum_receiver, filtered]
   - [total, add, a, b]
   - [neighbors, scale, total, 0.31622776601683794]
   - [memory, shell_scale, mixed, 0.25]
   - [updated, add, neighbors, memory]

Here ``b`` is the pooled, radially mixed gate branch. The factor
is the inverse square root of ten neighbors. The memory uses a
learnable diagonal map initialized to 0.25 and bypasses that factor.
For BPA, change ``num_rbf`` to 8, ``window_exponent`` to 2, and both
``cutoff_sr`` and the decay initialization length to 6.0.

Radial features and recursive products
--------------------------------------

Both the native presets and their recipes compute distance features
before the Core. The short-range edge order is the same for ``rbf``,
``vij_sr`` and any supplied window. For example, the beginning of the
REANN layer list is

.. code-block:: yaml

   layers:
     - name: RangeSeparation
     - name: RandomAtomEmbedding
     - name: SpeciesGaussianRBF
     - name: EdgeEnvelope
       params: {kind: squared_cosine}
     - name: Core

``SpeciesGaussianRBF`` learns a table of centers and exponents per
sender species. Its output has shape ``[edges, num_rbf]``. The window
is a separate scalar per edge because EquiREANN also uses it to gate a
neighbor's previous orbital. Set ``window_input: edge_envelope_weight``
in a recipe. The corresponding ``window_kind: squared_cosine`` supplies
the same window when calling the recipe directly with distances.

To change the distance basis while keeping the recursive updates, replace
the two layers just before ``Core`` with the following pair. Keep the
same ``num_rbf`` and set the recipe's fallback ``window_kind`` to
``cosine``. Turning off the built-in Bessel cutoff avoids applying the
window twice.

.. code-block:: yaml

   - name: BesselRBF
     params: {flavor: default, apply_cutoff_fn: false}
   - name: EdgeEnvelope
     params: {kind: cosine}

The first REANN density can be written as

.. code-block:: yaml

   - [powers, cartesian_powers, bond_vector, window, 2]
   - [pair, mul, rbf, powers]
   - [coeff, linear, x, {width: 8, init: zero, bias: 0.1}]
   - [neighbor0, sender, coeff]
   - [weighted0, mul, neighbor0, pair]
   - [psi0, sum_receiver, weighted0]
   - [bank, power_filter, psi0, {width: 108, count: 1}]
   - [mixed0, power_mix, psi0, bank, 0]
   - [density0, power_norm, mixed0]

``bond_vector`` retains the displacement magnitude. The scalar,
three vector components and nine ordered second-order products give
13 components per channel. The maximum degree can be 0 through 6.
``power_mix`` applies one channel matrix per degree and
``power_norm`` sums squares over components. Pass the same zero-based
bank index at each step to share matrices, or increase ``count`` and
choose a separate index for each step. In the coefficient MLP,
``tempered`` takes an activation kind and the input width ``fan``
used to initialize the activation. For an explicit initialization use
``params`` instead of ``fan``. For example, to attach one learnable
scale and temperature to a scalar feature array, use this instruction.

.. code-block:: yaml

   - [activated, tempered, hidden, {kind: swish, params: {dim_feature: 1, initial_alpha: 0.9, initial_beta: 1.15, learnable: true}}]

The ``params`` form accepts ``swish``, ``shifted_softplus``, ``relu_like`` and
``tanh_like``. Set ``dim_feature`` to the width of the input for separate
parameters per channel. When sharing a single configuration across
layers of different widths, use one shared value per layer.

To apply the same learned module again within a block, reference its first
output name. Both inputs must have the same width. For example,
``[delta, tempered, message, {share: activated}]`` reuses the parameters
of ``activated`` above. Gradients from both calls update a single pair of
parameters.

The CAMP example shares the distance expansion across steps. Each step
keeps its own pair table and each path keeps its own radial MLP.
``CAMPRadial`` concatenates these gates in step order. With four channels
and ``path_counts: [3, 6]``, the result has 36 columns. Update both
``num_rbf`` and the split widths when adding a path.

Biased path projections may remain nonzero at the cutoff. To taper
their output add ``switch_width: 1.0`` to the ``CAMPRadial`` layer
parameters. The default is zero. See the
:ref:`switching equations and boundary checks <recipe-switch-controls>`.

For example, the following path contributes a vector to each receiver.
The sender vector and radial gate each have ``C`` channels.

.. code-block:: yaml

   - [d2, cartesian_dyad, bond_vector, 2]
   - [s1, sender, vector]
   - [c12, cartesian_contract, s1, d2]
   - [e12, mul, w12, c12]
   - [a12, sum_receiver, e12]

``cartesian_dyad`` uses a unit vector and accepts ranks zero through
six. ``cartesian_contract`` contracts every index of the first operand
against the leading indices of the second. A singleton channel broadcasts.
Use ``cartesian_path_mix`` with the number of equal-width paths after
concatenation. A state declared as ``irrep: 'cartesian:2'`` stores **nine**
ordered components. Each tensor index takes three values, giving a
flattened width of ``3**rank``. Use ``0e`` and ``1o`` for scalars and
polar vectors.

In DPA4C the five degree-two components are symmetric and traceless.
``cartesian_harmonics`` returns one port per degree, starting at one,
using the specified smoothing epsilon. The type checker distinguishes this
basis from a full Cartesian tensor and from spherical coefficients.
``DPA4CRadial`` supplies a separate C³ window so that the ordered-pair
shift is tapered too. ``sqrt_offset`` takes the square root after adding
a positive offset. ``normalize_moment`` divides each node's coefficients
by its scalar mass. Apply ``channel_gram`` to keep all channel pairs or
``orthonormal_probe`` to project the channels before computing
``vector_tensor_invariants`` or ``gaunt_bispectrum``. Repeated degrees
in a bispectrum must reference the same probe. ``descriptor_calibration``
stores a fixed mean and scale and starts as the identity.

The standalone :download:`radial mode example <../../../enerzyme/config/recipes/radial_modes.yaml>`
uses ``mix_modes`` to combine an arbitrary scalar basis with pair-dependent
coefficients. For ``M`` profiles and ``C`` output channels, supply
``C*M`` coefficients with the profile index varying fastest.

GRACE uses a different input layout. ``GRACERadial`` applies the
cutoff and produces all degree gates. Each projection width equals
the number of chemical channels times ``lmax + 1``. In the 1L example
32 channels and five degrees give ``num_rbf: 160``. A native multilayer
preset concatenates one projection per layer, sharing the basis and
window. A replacement layer must supply the same widths and ordering.

.. code-block:: yaml

   - [chemical, linear_no_bias, x, {width: 32, init: torch}]
   - [neighbor, sender, chemical]
   - [harmonics, irreps_harmonics, 4]
   - [message, degree_modulate, rbf, neighbor, harmonics]
   - [atomic, sum_receiver, message]
   - [mixed, degree_mix, atomic, {width: 32}]
   - [pair, sparse_cg, mixed, mixed, 4]
   - [scalar, degree_scalars, pair]
   - [density, species_linear, scalar, {elements: 95, width: 13, bias: true}]

``degree_mix`` can truncate the degrees and change channel width.
``sparse_cg`` contracts corresponding channels through the requested
maximum degree. Both operands need the same width. Use
``degree_scalars`` to read the degree-zero channels and
``species_linear`` to apply a map selected by atomic number.
The map accepts one node irrep and uses the same weight for every
magnetic component. A bias is allowed only for ``0e``.
The :download:`species feedback example <../../../enerzyme/config/recipes/species_feedback.yaml>`
splits a local environment into scalar and vector parts, projects each
part separately and sends both back to neighboring atoms.

For the Finnis–Sinclair example, use FP64 to compile CPU force
training with Inductor. Ordinary ``torch.compile`` keeps FP32 CPU force
training on native derivatives for this combination of sparse products
and fractional powers. Inference can compile in both precisions.
