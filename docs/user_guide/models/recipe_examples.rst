Standalone blocks and complete model files
==========================================

For the first exercise use :download:`first_network.yaml <../../../example/compiler/first_network.yaml>`.
The standalone programs below isolate individual mechanisms. The Modelhub
files include the surrounding model settings. Some models illustrate
several mechanisms and are listed once, by the feature to study first.

.. contents:: Browse by task
   :local:
   :depth: 2

Standalone examples
-------------------

Start with a message
^^^^^^^^^^^^^^^^^^^^

See :doc:`recipe_tutorial`.

* :download:`scalar.yaml <../../../enerzyme/config/recipes/scalar.yaml>` expresses
  one scalar continuous-filter interaction. The parity test maps the weights
  from the corresponding SchNet block.
* :download:`vector.yaml <../../../enerzyme/config/recipes/vector.yaml>` expresses
  two vector interactions with shared filters and shared updates. The test
  compares them to PaiNN with the same sharing policy.
* :download:`hybrid.yaml <../../../enerzyme/config/recipes/hybrid.yaml>` combines
  an invariant radial filter, explicit vector messages and a separate angular
  readout. A compiler pass recognizes the gated reduction.
* :download:`angular.yaml <../../../enerzyme/config/recipes/angular.yaml>` carries
  scalar bond and path state plus a degree-two node field. It uses spherical
  harmonics, an edge-frame channel map and a Clebsch–Gordan contraction.

Change how neighbors compete
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

See :doc:`recipe_design`.

* :download:`sparse_attention.yaml <../../../enerzyme/config/recipes/sparse_attention.yaml>`
  scores pairs of scalar node features with four heads and a radial bias.
* :download:`windowed_attention.yaml <../../../enerzyme/config/recipes/windowed_attention.yaml>`
  uses two heads, a post-softmax window and dropout. The two updates
  share their weights and draw separate masks during training.
* :download:`alignment_attention.yaml <../../../enerzyme/config/recipes/alignment_attention.yaml>`
  reduces scalar alignments over channels with ``channel_max`` to bias
  edge scores. The second step uses the vectors made in the first.
* :download:`so2_transport.yaml <../../../enerzyme/config/recipes/so2_transport.yaml>`
  mixes degrees up to three in a local frame truncated at order one.
* :download:`equivariant_attention.yaml <../../../enerzyme/config/recipes/equivariant_attention.yaml>`
  expresses the graph-attention sublayer of default EquiformerV3.
* :download:`focus_attention.yaml <../../../enerzyme/config/recipes/focus_attention.yaml>`
  combines scalar queries and keys, an order-zero bias and a DPA4 normalization.

Build an invariant from several inputs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

See :doc:`recipe_products`.

* :download:`moment_normalization.yaml <../../../enerzyme/config/recipes/moment_normalization.yaml>`
  normalizes pooled scalar and vector moments over a batch, then normalizes
  a second projection per atom. The final contraction measures alignment
  between the two representations. See the
  :doc:`isolated-atom example <recipe_training_probe>` for the role of
  the two smoothing radii in force training.
* :download:`chiral_moment.yaml <../../../enerzyme/config/recipes/chiral_moment.yaml>`
  combines three polar moments into a signed volume using an ordered
  matrix product.
* :download:`cartesian_correlation.yaml <../../../enerzyme/config/recipes/cartesian_correlation.yaml>`
  projects a rank-two dyad, mixes its channels and contracts it to
  a scalar with an element-dependent output map.
* :download:`channel_mixing.yaml <../../../enerzyme/config/recipes/channel_mixing.yaml>`
  maps four input channels to three scalar channels and two quadrupole
  channels with a separate matrix for each edge and path.
* :download:`weighted_paths.yaml <../../../enerzyme/config/recipes/weighted_paths.yaml>`
  gives each angular path its own block of edge weights. Several paths
  can feed the same output slot.
* :download:`cluster_correlation.yaml <../../../enerzyme/config/recipes/cluster_correlation.yaml>`
  builds an invariant of order three from scalar, vector and quadrupole
  moments. It uses the same tensor products as the cluster bindings.

These are architecture examples with initialized weights. Train and validate
a model on the target system before using its predictions.

Modelhub files by architecture
------------------------------

The 71 Modelhub files cover all 65 named architectures. See
:doc:`recipe_public_variants` for release-specific examples and checkpoint
compatibility. YAML anchors reuse the instructions. Distinct
block names create independent parameters. Repeat a name in the schedule
to share its weights.

Radial filters, vector messages and local frames
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

See :doc:`recipe_states`.

* :download:`SchNet <../../../enerzyme/config/recipe_schnet.yaml>` runs
  four independent blocks and predicts both energy and charge before the
  physical corrections.
* :download:`PhysNet <../../../enerzyme/config/recipe_physnet.yaml>`
  runs five gated interactions with residual stacks. Each step has a
  separate energy and charge prediction and contributes to the
  non-hierarchicality loss.
* :download:`PaiNN <../../../enerzyme/config/recipe_painn.yaml>` runs
  three independent blocks with separate radial filters.
* :download:`xPaiNN <../../../enerzyme/config/recipe_xpainn.yaml>` uses
  XequiNet's optional embedding on the original edge list. Its three
  message and update pairs are specified independently of XequiNet's Core.
  Source inspection of the recipe needs no XequiNet installation. Building
  the full stack imports ``XEmbedding`` for ``XPaiNNEmbedding``. The
  named ``xpainn`` preset also uses XequiNet interaction modules.
  See :ref:`xpainn-shift` before using an existing checkpoint.
* :download:`NewtonNet (paper) <../../../enerzyme/config/recipe_newtonnet.yaml>`
  evolves force and displacement features and accumulates a latent force.
  The :download:`repository variant <../../../enerzyme/config/recipe_newtonnet_repo.yaml>`
  transports force features from each neighbor.
* :download:`LEFTNet <../../../enerzyme/config/recipe_leftnet.yaml>`
  computes edge weights in molecule-centered frames once, then runs
  four Cartesian message and transition blocks.
* :download:`AlphaNet <../../../enerzyme/config/recipe_alphanet.yaml>`
  centers each edge frame on the receiver's neighbors, rotates scalar
  channels by the previous phase and contracts a complex state at each step.
* :download:`SpookyNet <../../../enerzyme/config/recipe_spookynet.yaml>`
  combines scalar, vector and degree-two neighbor messages with
  molecule-wide random-feature attention. It sums the three output
  features before projecting energy and charge.

Angles, triplets and line graphs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

See :doc:`recipe_graphs`.

* :download:`ALIGNN <../../../enerzyme/config/recipe_alignn.yaml>` updates
  directed bonds and angle features on a line graph. :download:`CHGNet
  <../../../enerzyme/config/recipe_chgnet.yaml>` shares one state across
  both directions of a bond and exposes magnetic moments.
* :download:`DimeNet <../../../enerzyme/config/recipe_dimenet.yaml>`
  contracts the angular and incoming features with a learned bilinear
  tensor, then sums the contributions over paths ending at each bond.
* :download:`DimeNet++ <../../../enerzyme/config/recipe_dimenetpp.yaml>`
  updates directed bonds along paths. It reads node features after bond
  initialization and after each of four interactions.
* :download:`GemNet-T <../../../enerzyme/config/recipe_gemnet.yaml>`,
  :download:`GemNet-Q <../../../enerzyme/config/recipe_gemnet_q.yaml>`
  and :download:`GemNet-OC <../../../enerzyme/config/recipe_gemnet_oc.yaml>`
  share angular projections and bilinear aggregation. Q uses separate
  outer and central bonds. OC also exchanges messages between atom and
  edge neighborhoods with different neighbor limits.
* :download:`M3GNet <../../../enerzyme/config/recipe_m3gnet.yaml>`
  combines pairs of bonds about one center, updates the bonds and then
  the atoms. Its three-body cutoff is shorter than its pair cutoff.
* :download:`M3GNet MP <../../../enerzyme/config/recipe_m3gnet_mp.yaml>`
  uses smooth pair features and a separate nine-channel angle expansion.
* :download:`MatterSim <../../../enerzyme/config/recipe_mattersim.yaml>`
  interleaves the same three-body program with two attention blocks.
  A second radial expansion supplies centrality and attention biases.
* :download:`MatterSim v1.0.0 1M <../../../enerzyme/config/recipe_mattersim_v1_1m.yaml>`
  and :download:`MatterSim v1.0.0 5M <../../../enerzyme/config/recipe_mattersim_v1_5m.yaml>`
  use three or four material blocks and condition the angular message
  on the central atom. Both omit the attention stack.
* :download:`SpinConv <../../../enerzyme/config/recipe_spinconv.yaml>`
  uses three circular convolutions and combines eight experts at each
  edge. The energy readout produces conservative forces.

Cartesian moments, virtual sites and moving clouds
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

See :doc:`math/cloud`.

* :download:`TensorNet <../../../enerzyme/config/recipe_tensornet.yaml>`
  and :download:`TensorNet2 <../../../enerzyme/config/recipe_tensornet2.yaml>`
  expose the O(3) matrix residual and two independent updates. TensorNet2
  passes equilibrated charge channels to the next update and to the
  Coulomb layer.
* :download:`FACTO <../../../enerzyme/config/recipe_facto.yaml>`
  demonstrates three blocks with grouped scalar queries, tensor feedback,
  transport and a shared isolated-atom reference.
* :download:`HyFF Presto <../../../enerzyme/config/recipe_hyff.yaml>`
  seeds vectors and traceless tensors at 3.5 Å, then transports them at
  4.5 Å. Both blocks read the same radial embedding.
* :download:`PENNe <../../../enerzyme/config/recipe_penne.yaml>`
  uses two virtual-site updates and two charge sites in the readout.
  The physical layers evaluate polarization and dispersion.
* :download:`TUCIP <../../../enerzyme/config/recipe_tucip.yaml>` uses the
  :doc:`cloud state and edge memory <tucip>` of a mobile Gaussian graph.

Densities, orbital updates and recursive products
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

See :doc:`recipe_density`.

* :download:`CACE water <../../../enerzyme/config/recipe_cace.yaml>` builds
  Cartesian densities with one shared radial filter. The
  :download:`ethanol variant <../../../enerzyme/config/recipe_cace_ethanol.yaml>`
  adds distance-dependent messages and a learned local memory.
* :download:`CAMP <../../../enerzyme/config/recipe_camp.yaml>` contracts
  full Cartesian moments with bond directions and then with one another.
  The two steps expose separate path weights and intermediate features.
* :download:`REANN <../../../enerzyme/config/recipe_reann.yaml>`
  updates the scalar coefficients of neighbor orbitals.
  :download:`EquiREANN <../../../enerzyme/config/recipe_equireann.yaml>`
  also sends the previous orbital tensors across edges.
* :download:`GRACE 1L <../../../enerzyme/config/recipe_grace.yaml>`
  and :download:`GRACE FS <../../../enerzyme/config/recipe_grace_fs.yaml>`
  reuse a second-order product to construct third and fourth orders.
  The two pipelines use different angular limits and energy heads.
* :download:`DPA4C Nano <../../../enerzyme/config/recipe_dpa4c.yaml>`
  combines ordered-pair modulation, Cartesian harmonics, normalized
  neighbor moments, channel Grams and cubic and quartic invariants.
* :download:`TACE <../../../enerzyme/config/recipe_tace.yaml>` uses the
  spherical tensor basis, degree-three messages and two orders of
  element-conditioned features.
* :download:`TECE <../../../enerzyme/config/recipe_tece.yaml>` combines
  rotary attention in a bond frame with two element-conditioned cluster
  expansions on atoms.

Equivariant products and cluster expansions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

See :doc:`recipe_irreps`.

* :download:`NequIP <../../../enerzyme/config/recipe_nequip.yaml>`
  builds four convolutions from explicit radial weights, tensor products,
  self-connections and parity-aware gates.
* :download:`BOTNet <../../../enerzyme/config/recipe_botnet.yaml>`
  uses a species-conditioned first interaction and a residual second
  interaction. Its energy head reads the flat irreps from both steps.
* :download:`MACE <../../../enerzyme/config/recipe_mace.yaml>`
  follows each convolution with a symmetric product conditioned on the
  atomic species. The two products can have different correlation orders.
* :download:`MACE-Polar <../../../enerzyme/config/recipe_mace_polar.yaml>`
  sends both interaction outputs to the energy readout and to a
  spin-resolved Gaussian multipole layer. The example uses two polarization
  updates, an analytic field for new training and open boundaries.
* :download:`Allegro <../../../enerzyme/config/recipe_allegro.yaml>`
  updates directed pairs using environments accumulated at the centers.
  Its readout maps the pair history to edge energies.
* :download:`Nequix <../../../enerzyme/config/recipe_nequix.yaml>` and
  :download:`EQNorm <../../../enerzyme/config/recipe_eqnorm.yaml>` use
  different normalizations of packed irreducible representations. EQNorm
  also updates a scalar stream after each convolution.
* :download:`EquFlash <../../../enerzyme/config/recipe_equflash.yaml>`
  has three independent convolutions, 16 channels and degrees 0 through 2.
  Its middle layer retains all eleven natural-parity product paths.
* :download:`EquFlashV2 <../../../enerzyme/config/recipe_equflashv2.yaml>`
  uses channelwise convolutions, two explicit bilinear gates and residual
  connections. Both gates use the rotation-preserving copy order.

Vector, fragment and molecular attention
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

See :doc:`recipe_attention`.

* :download:`ET <../../../enerzyme/config/recipe_et.yaml>` splits scalar
  values and vector gates within each head. :download:`ViSNet
  <../../../enerzyme/config/recipe_visnet.yaml>` carries angular and edge
  features across layers.
* :download:`QuinNet <../../../enerzyme/config/recipe_quinnet.yaml>` learns
  the relative weights of six scalar contractions. :download:`FreeCG
  <../../../enerzyme/config/recipe_freecg.yaml>` couples groups of angular
  features and permutes channels between groups.
* :download:`ViSNet-PiMA <../../../enerzyme/config/recipe_visnet_pima.yaml>`
  follows three local interactions with two induced dipole updates and a
  scalar contraction on the long-range graph.
* :download:`ViSNet-LSRM <../../../enerzyme/config/recipe_visnet_lsrm.yaml>`
  runs six short-range vector updates and two atom–fragment updates.
  The scalar and vector outputs each concatenate both branches.
* :download:`SO3krates <../../../enerzyme/config/recipe_so3krates.yaml>`
  learns separate filters for scalar messages and spherical coordinates.
* :download:`EFA <../../../enerzyme/config/recipe_efa.yaml>` inserts
  molecule-wide Euclidean attention after each of the first two local blocks.
* :download:`SO3LR <../../../enerzyme/config/recipe_so3lr.yaml>`
  uses four angular degrees, charge and spin embeddings, two normalizations
  per local block and explicit repulsion, electrostatics and dispersion.
* :download:`SO3LR-EFA <../../../enerzyme/config/recipe_so3lr_efa.yaml>`
  combines those layers with two Euclidean attention updates.

Order convolutions and spherical attention
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

See :doc:`recipe_spherical`.

* :download:`Equiformer <../../../enerzyme/config/recipe_equiformer.yaml>`
  constructs the degree embedding, two nonlinear attention blocks and
  a final scalar projection for energy and charge prediction.
* :download:`Equiformer-V2 <../../../enerzyme/config/recipe_equiformer_v2.yaml>`
  initializes the local order-zero coefficients from radial features.
  It gates individual orders and applies separate scalar and S² activations.
* :download:`Equiformer-V3 <../../../enerzyme/config/recipe_equiformer_v3.yaml>`
  shares radial gates across orders of the same degree. Its attention
  and gated grid network use separate parameters in both blocks.
* :download:`eSCN <../../../enerzyme/config/recipe_escn.yaml>` filters the
  sender and receiver separately for each order in the bond frame, then
  applies pointwise maps on local and global spherical grids.
* :download:`eSEN <../../../enerzyme/config/recipe_esen.yaml>` creates a
  spherical node state, then alternates bond-frame SO(2) convolutions
  with atomwise updates. The edge state retains the radial basis and
  both endpoint embeddings.

Routed attention, neighbor slots and graph descriptors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

See :doc:`recipe_routing`.

* :download:`E2Former <../../../enerzyme/config/recipe_e2former.yaml>` uses
  two first-order Wigner sums with gated query–key attention.
* :download:`E2Former-V2 <../../../enerzyme/config/recipe_e2former_v2.yaml>`
  combines two weighted sums with first-order SO(2) products on atoms.
* :download:`E2Former-V3 <../../../enerzyme/config/recipe_e2former_v3.yaml>`
  and :download:`Flash <../../../enerzyme/config/recipe_e2former_v3_flash.yaml>`
  route spherical messages between two groups of atoms. Flash uses
  different channel counts for the two groups.
* :download:`E2Former-LSR <../../../enerzyme/config/recipe_e2former_lsr.yaml>`
  combines four atom updates and two atom–fragment updates. The head
  normalizes the short and long branches separately before mixing them.
* :download:`AllScAIP <../../../enerzyme/config/recipe_allscaip.yaml>`
  applies attention in the two neighbor orderings and separates the
  central atom from its neighbor slots before global attention.
* :download:`DPA3 <../../../enerzyme/config/recipe_dpa3.yaml>`
  carries bond and angle state through two RepFlow updates. The angle
  neighborhood includes the diagonal pair for a single neighbor.
* :download:`DPA4 <../../../enerzyme/config/recipe_dpa4.yaml>` exposes the
  environment modulation, three local SO(2) steps, envelope attention
  and Lebedev feed-forward network of each interaction.
* :download:`Geodite <../../../enerzyme/config/recipe_geodite.yaml>`
  updates edge features and polynomial moments together. The physical
  layers retain the isolated-atom reference and screened repulsion.

Mapping parameters for parity tests
-----------------------------------

Use :doc:`recipe_checkpoints` for a trained preset. Independent examples
generally have their own checkpoint layout. One exception is the shipped
TUCIP cloud program, which preserves the named model's parameter paths.
See :doc:`tucip` for its constraints. Initializers can
differ from the original presets. For weight mappings and checks of energy,
forces and joint loss gradients, see ``test/recipes/test_recipe.py``,
``test/recipe_models/test_recipe_dimenetpp.py``, ``test/recipe_models/test_recipe_materials.py`` and
``test/recipes/test_recipe_spherical.py``. For the two residual networks, see
``test/recipe_models/test_recipe_physnet.py`` and ``test/recipe_models/test_recipe_spookynet.py``.
The frame examples share a mapping in ``test/helpers/recipe_frames.py``. See
``test/recipe_models/test_recipe_leftnet.py``, ``test/recipe_models/test_recipe_alphanet.py`` and
``test/recipe_models/test_recipe_nequip.py`` for the frame and convolution checks.
``test/recipe_models/test_recipe_newtonnet.py`` matches the initial weights by seed.
``test/recipe_models/test_recipe_equiformer.py`` maps the native weights, including
the radial offset and per-head scoring vector, to the recipe parameters.
``test/recipe_models/test_recipe_equiformer_v2.py``, ``test/recipe_models/test_recipe_equiformer_v3.py``
and ``test/recipe_models/test_recipe_botnet.py`` also check which parameters receive a
zero gradient and which remain unused on a graph with no edges.
``test/recipe_models/test_recipe_mace.py``, ``test/recipe_models/test_recipe_allegro.py`` and
``test/recipe_models/test_recipe_cace.py`` map all trainable tensors of the corresponding
defaults and compare the intermediate features and force loss gradients.
``test/recipe_models/test_recipe_escn.py`` checks the full spherical state at each layer.
``test/recipe_models/test_recipe_equflashv2.py`` checks the inputs to the interaction
and feed-forward gates against the native model.
``test/recipe_models/test_recipe_tace.py``, ``test/recipe_models/test_recipe_tece.py``,
``test/recipe_models/test_recipe_e2former.py`` and ``test/recipe_models/test_recipe_visnet_lsrm.py``
show how to map the native weights and compare force gradients.
These maps are specific to the layer counts, layouts and options
used in the examples.
