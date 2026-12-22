Cartesian, fragment and direct-sum attention
============================================

To adapt the two-head example in :doc:`recipe_design`, first choose the
:ref:`normalization group <eq-probability>` and :ref:`cutoff placement <eq-envelope>`.
Then choose whether the values live on atoms, fragments or a direct sum.
See :doc:`math/attention` for the score and value equations.

Cartesian attention and polarization
------------------------------------

ET, ViSNet, QuinNet, FreeCG and ViSNet-PiMA use compact examples with
16 channels, four heads, eight radial channels and three local updates.
The layer names allocate independent weights. Repeating one name in the
schedule ties that layer's parameters. The native ET and ViSNet family
defaults can have different widths, depth and normalization.

The short-range stack adds missing zero-distance self pairs before
``ExpNormalSmearing``. An atom's nonzero periodic images remain distinct
from its on-site pair. ``sum_other_receiver`` omits equal atom indices
from the neighbor embedding. The attention still sees all short edges.

* ``head_split`` takes an integer head count and can split local SO(2)
  features along their channel axis. With three outputs it views
  the last dimension as ``[heads, 3, channels_per_head]`` and flattens
  each part separately. ``split`` is appropriate for contiguous parts.
* ``embedding_inputs: {atom_vector_embedding: C}`` accepts a polar
  ``[N, 3, C]`` initial state. For degrees one and two use
  ``{atom_vector_embedding: {irrep: "polynomial:2", width: C}}`` and
  supply ``[N, 8, C]``. Missing input gives zeros. Bind this field in
  the first block's ``returns``. Selecting a ``polynomial:2`` node state
  for ``output_features.atom_vector_feature`` also emits
  ``atom_l2_feature`` with the remaining five components.
* ``vector_rejection`` removes a vector's projection along its second
  operand. ``learned_sum`` learns one coefficient per scalar input.
  ``group_sparse_cg`` takes two matching degree-one and degree-two
  node states and a group count dividing their width. ``roll_channels``
  shifts the resulting channels by the specified number of positions.

In ViSNet-PiMA, ``multipoles`` builds a single field operator from
``idx_i``, ``idx_j`` and ``vij_lr`` before the scheduled updates. Include
all required long-range pairs in the input neighbor list. Changing the
local cutoff does not extend that list. Zero-length pairs and distances
at or above the field cutoff have zero interaction.

.. code-block:: yaml

   multipoles: {cutoff: 15.0, backend: auto, charges: false}

To taper the complete interaction matrix over the final length unit,
add ``switch_width: 1.0`` inside ``multipoles``. Its default is zero.
See the :ref:`switching equations and boundary checks <recipe-switch-controls>`
before changing a fitted potential.

``auto`` selects a dense matrix for sufficiently occupied small systems
and an edge reduction otherwise. ``dense`` and ``sparse`` force either
representation. All responses reuse the operator. To tie two response
steps, delete the ``response2`` block and use the following schedule.

.. code-block:: yaml

   schedule: [embed, layer1, layer2, layer3, seed, response1, response1, integrate]

Each ``[field, multipole_field, source, field_operator]`` reads dipoles
and returns a polar vector of the same width at each atom. To include
monopoles, set ``charges: true`` and supply scalar charges of that width.
The following instructions normalize both fields with shared gains, then
return the field and scalar potential. The charged test in
``test/recipe_models/test_recipe_visnet_pima.py`` also shows the source projections
and the energy contraction.

.. code-block:: yaml

   - [[mu_norm, q_norm], vector_norm, mu, q, {mode: max_min, trainable: false}]
   - [[field, potential], multipole_field, mu_norm, q_norm, field_operator]

Atom–fragment attention
-----------------------

The ViSNet-LSRM example uses polar vectors (``lmax=1``) and the default
short graph without added self pairs. ``sum_other_receiver`` excludes
self pairs from the neighbor sum. The edge embedding can still use the
original basis. ``rejection_inner`` correlates vectors after removing
their components along the bond. Both branches use ``vector_norm``.

Declare a second graph under ``recipe``. For example, to use labels
from the dataset, replace the online clustering options with this mapping.

.. code-block:: yaml

   fragments: {mode: precomputed, center: atomic_number, cutoff: 9.0, min_nodes: 24, seed: 0}

Supply one integer ``cluster_ids`` entry per atom. Structures can reuse
labels in a batch. The online modes are ``kmeans``, ``single_linkage``
and, for the uncapped graph, ``spectral``.
``atomic_number`` weights the center by nuclear charge.
``geometric`` gives all atoms equal weight. Membership and radius
selection are discrete. Distances and directions differentiate through
both the atom and the current center. Keep the ``exp_normal`` cutoff
in sync with the fragment cutoff when changing the range of the example.

For a fixed checkpoint, preserve the original assignment by recording
its cluster labels and co-permuting them with the atoms. The named
``visnet_lsrm`` and ``e2former_lsr`` Cores accept
``fragment_mode: precomputed``. The certification interface reads
``cluster_ids`` from a graph or an integer array in extended XYZ.

For a new model, ``fragment_mode: single_linkage`` groups atoms using
only pair distances. For :math:`n` atoms and ``min_nodes`` :math:`m`,
set :math:`k=\min(n,1+\lfloor n/\min(m,\lfloor n/2\rfloor+1)\rfloor)`.
Start with singletons. If :math:`k<n`, increase the distance threshold
until the number of connected components first reaches :math:`k` or less.
Merge the entire last shell, including every tie. This removes any need
to choose a particular atom as a seed. The schema keeps the ``seed``
field for compatibility. Single linkage ignores its value.

This CPU operation uses quadratic storage per molecule and can connect
many atoms along a chain. It changes the model. Component membership
may jump when distances cross, and any later top-k truncation has its
own tie conditions. Use unwrapped positions for the fragment assignment.

* ``fragment_mean`` pools the current node features into fragments.
  ``fragment_receiver`` gathers atoms and ``fragment_sender`` gathers
  fragments onto the same ``fragment_edge`` rows.
* ``fragment_distance`` and ``fragment_direction`` supply the geometry.
  ``head_dot`` and ``head_mul`` require all operands to share one edge
  domain. Mixing short edges and fragment edges is a type error.
* ``sum_fragment_edges`` reduces messages to atoms. ``fragment_residual``
  skips the update when the whole batch has no atom–fragment contacts.
  The saved short features are normalized independently before concatenation.

Inspect the final block with
``python -m enerzyme.models.mp.recipe enerzyme/config/recipe_visnet_lsrm.yaml``.
The ``terminal_vector`` entry in the block plan lists the tensors passed
from the energy graph and the operations used only for the vector output.
This split lets the optimizer skip those weights on energy and force
batches while keeping them trainable with vector supervision.

With ``max_min`` vector normalization, small changes in FP32 basis
gradients can affect the force loss near the short cutoff. The layer
compiler keeps the two short-range projections separate in FP32 unless
calibration verifies and selects their grouping for the workload.
In the separate ``torch.compile`` path, CPU Inductor also exceeded the
FP32 parameter-gradient tolerance with individual projections. Recipes
combining ``max_min`` with ``fragment_residual`` use native differentiation
for ordinary CPU Inductor FP32 force training. FP64 training and inference
in both precisions can compile.

Attention on direct sums
------------------------

In schema 2, ``embedding_inputs`` can specify the layout of each flat
embedding. Declaring a layout for ``atom_embedding`` also determines the
type of ``x``. Each block returns that same type. Select a separate scalar
state for readout. The Equiformer example uses the following declarations.

.. code-block:: yaml

   embedding_inputs:
     atom_embedding: {irreps: 32x0e + 16x1e + 8x2e}
   state:
     out: {domain: node, irrep: 0e, width: C}
   output_state: out

* ``ones`` creates one constant scalar per row of its input.
  ``irreps_so3_harmonics`` uses the same component normalization as
  ``irreps_harmonics`` and assigns even parity to every degree. Use this
  convention for rotations when inversion symmetry is unnecessary.
* ``irreps_depthwise`` uses external weights, one per input channel pair
  and allowed path. ``irreps_depthwise_shared`` learns shared weights and
  takes no weight input. Both preserve the left channel, sort by degree
  with even terms first and retain the separate paths within each type.
* ``irreps_linear_rs`` and ``irreps_fc_rs`` use fan-in rescaling for a
  linear map or a fully connected tensor product. Supply an output layout
  or a mapping such as ``{out: 32x0e, bias: true, merge: false}``.
  By default adjacent input terms of one type merge before the projection.
  Missing paths contribute zero. Bias applies only to even scalars.
  An all-``0e`` output feeds ordinary scalar operations.
* ``irreps_layer_norm`` normalizes each term and centers the even scalars.
  ``irreps_sigmoid_gate`` keeps a packed output. Supply leading even scalar
  channels, one extra scalar per gated copy, then the gated terms.
  Its scalar SiLU and sigmoid gate use second-moment normalization.

The score and value branches can be edited independently. For example,
given 32 scalar score inputs and values of type ``32x0e + 16x1o + 8x2e``,
each of two heads acts on ``16x0e + 8x1o + 4x2e``.

.. code-block:: yaml

   - [activated, normalized_smooth_leaky_relu, sep_alpha]
   - [score, head_score, activated, {heads: 2, init: glorot}]
   - [prob, softmax_receiver, score, {eps: 1.0e-16, detach_max: true}]
   - [weighted, irreps_head_mul, prob, value]
   - [pooled, sum_receiver, weighted]

The score activation uses slope 0.2 and second-moment normalization.
The softmax can detach the segment maximum and add a positive epsilon
to the denominator. The compiler checks that each term's multiplicity
is divisible by the head count. A private product followed by receiver
summation can use the shared sparse attention reduction.

To make the vector channels reachable in this rotation-only model,
edit the two value instructions shared by both attention blocks.
Keep their YAML anchors so that the final block sees the same changes.

.. code-block:: yaml

   - &value_dw [value_dw, irreps_depthwise_shared, gated, sh, [0e, 1e, 2e]]
   - &value [value, irreps_linear_rs, value_dw, 32x0e + 16x1e + 8x2e]

This creates a different network with additional learned paths. Both
blocks now produce nonzero vector channels on the test batch. The
compiler keeps all 120 components in the reduction. Train this variant
with its own parameters.

On CPU with PyTorch 2.13, the compiled training graph for this combination
of depthwise products, equivariant normalization and attention produced
incorrect energies and forces in both FP32 and FP64. Ordinary
``torch.compile`` uses the native force-training path for these recipes.
This safeguard applies with either setting of ``fuse_edges``.
Compiled inference remains available. Both precisions passed the energy,
force and repeated coordinate derivative checks.
