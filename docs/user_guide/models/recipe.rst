Declarative message passing
============================

For an existing architecture and its usual Core parameters, see
:doc:`named_models`. To write your first block and test its derivatives,
follow :doc:`recipe_tutorial`. This page documents the full language,
architecture bindings and advanced examples.

Use ``architecture: recipe`` to design the Core inside a regular Enerzyme
force field. Both schema versions are experimental. Each block is a fixed list of
operations with explicit inputs and outputs. Construction checks the types
and compiles the list into a PyTorch FX module. Training, force differentiation,
checkpoint loading and the surrounding layers use the regular pipeline.

Start with a model
------------------

The following Modelhub fragment uses one block twice with shared parameters
inside 3 Å, then mixes its vector features over a 5 Å graph. It concatenates
the three scalar outputs for a learned atomic energy readout. Use a neighbor
list that covers the largest cutoff in both directions.

.. literalinclude:: ../../../enerzyme/config/recipe_layers_example.yaml
   :language: yaml

Keep the dataset, target fields and training sections of your configuration.
The default layers perform range separation, a Gaussian radial expansion,
atomic embedding, the Core, a two-layer energy readout, energy reduction and
force differentiation. To change the outer layers, supply the usual
``layers`` list. The recipe may also be passed as ``Core.params.recipe``.
An explicit layer parameter takes precedence over the matching build parameter.

The Modelhub examples cover all 65 named architectures, including two variants
each of NewtonNet, CACE and GRACE. YAML anchors reuse the instructions. Distinct
block names create independent parameters. Repeat a name in the schedule
to share its weights.

* :download:`TUCIP <../../../enerzyme/config/recipe_tucip.yaml>` uses the
  :doc:`cloud state and edge memory <tucip>` of a mobile Gaussian graph.
* :download:`SchNet <../../../enerzyme/config/recipe_schnet.yaml>` runs
  four independent blocks and predicts both energy and charge before the
  physical corrections.
* :download:`PaiNN <../../../enerzyme/config/recipe_painn.yaml>` runs
  three independent blocks with separate radial filters.
* :download:`xPaiNN <../../../enerzyme/config/recipe_xpainn.yaml>` uses
  XequiNet's optional embedding on the original edge list. Its three
  message and update pairs are specified independently of XequiNet's Core.
* :download:`Nequix <../../../enerzyme/config/recipe_nequix.yaml>` and
  :download:`EQNorm <../../../enerzyme/config/recipe_eqnorm.yaml>` use
  different normalizations of packed irreducible representations. EQNorm
  also updates a scalar stream after each convolution.
* :download:`EquFlash <../../../enerzyme/config/recipe_equflash.yaml>`
  has three independent convolutions, 16 channels and degrees 0 through 2.
  Its middle layer retains all eleven natural-parity product paths.
* :download:`eSEN <../../../enerzyme/config/recipe_esen.yaml>` creates a
  spherical node state, then alternates bond-frame SO(2) convolutions
  with atomwise updates. The edge state retains the radial basis and
  both endpoint embeddings.
* :download:`AllScAIP <../../../enerzyme/config/recipe_allscaip.yaml>`
  applies attention in the two neighbor orderings and separates the
  central atom from its neighbor slots before global attention.
* :download:`MACE-Polar <../../../enerzyme/config/recipe_mace_polar.yaml>`
  sends both interaction outputs to the energy readout and to a
  spin-resolved Gaussian multipole layer. The example uses two polarization
  updates, the displaced field backend and open boundaries.
* :download:`SpinConv <../../../enerzyme/config/recipe_spinconv.yaml>`
  uses three circular convolutions and combines eight experts at each
  edge. The energy readout produces conservative forces.
* :download:`NewtonNet (paper) <../../../enerzyme/config/recipe_newtonnet.yaml>`
  evolves force and displacement features and accumulates a latent force.
  The :download:`repository variant <../../../enerzyme/config/recipe_newtonnet_repo.yaml>`
  transports force features from each neighbor.
* :download:`PhysNet <../../../enerzyme/config/recipe_physnet.yaml>`
  runs five gated interactions with residual stacks. Each step has a
  separate energy and charge prediction and contributes to the
  non-hierarchicality loss.
* :download:`SpookyNet <../../../enerzyme/config/recipe_spookynet.yaml>`
  combines scalar, vector and degree-two neighbor messages with
  molecule-wide random-feature attention. It sums the three output
  features before projecting energy and charge.
* :download:`LEFTNet <../../../enerzyme/config/recipe_leftnet.yaml>`
  computes edge weights in molecule-centered frames once, then runs
  four Cartesian message and transition blocks.
* :download:`AlphaNet <../../../enerzyme/config/recipe_alphanet.yaml>`
  centers each edge frame on the receiver's neighbors, rotates scalar
  channels by the previous phase and contracts a complex state at each step.
* :download:`NequIP <../../../enerzyme/config/recipe_nequip.yaml>`
  builds four convolutions from explicit radial weights, tensor products,
  self-connections and parity-aware gates.
* :download:`BOTNet <../../../enerzyme/config/recipe_botnet.yaml>`
  uses a species-conditioned first interaction and a residual second
  interaction. Its energy head reads the flat irreps from both steps.
* :download:`MACE <../../../enerzyme/config/recipe_mace.yaml>`
  follows each convolution with a symmetric product conditioned on the
  atomic species. The two products can have different correlation orders.
* :download:`Allegro <../../../enerzyme/config/recipe_allegro.yaml>`
  updates directed pairs using environments accumulated at the centers.
  Its readout maps the pair history to edge energies.
* :download:`CACE water <../../../enerzyme/config/recipe_cace.yaml>` builds
  Cartesian densities with one shared radial filter. The
  :download:`ethanol variant <../../../enerzyme/config/recipe_cace_ethanol.yaml>`
  adds distance-dependent messages and a learned local memory.
* :download:`GRACE 1L <../../../enerzyme/config/recipe_grace.yaml>`
  and :download:`GRACE FS <../../../enerzyme/config/recipe_grace_fs.yaml>`
  reuse a second-order product to construct third and fourth orders.
  The two pipelines use different angular limits and energy heads.
* :download:`REANN <../../../enerzyme/config/recipe_reann.yaml>`
  updates the scalar coefficients of neighbor orbitals.
  :download:`EquiREANN <../../../enerzyme/config/recipe_equireann.yaml>`
  also sends the previous orbital tensors across edges.
* :download:`CAMP <../../../enerzyme/config/recipe_camp.yaml>` contracts
  full Cartesian moments with bond directions and then with one another.
  The two steps expose separate path weights and intermediate features.
* :download:`DPA4C Nano <../../../enerzyme/config/recipe_dpa4c.yaml>`
  combines ordered-pair modulation, Cartesian harmonics, normalized
  neighbor moments, channel Grams and cubic and quartic invariants.
* :download:`DPA3 <../../../enerzyme/config/recipe_dpa3.yaml>`
  carries bond and angle state through two RepFlow updates. The angle
  neighborhood includes the diagonal pair for a single neighbor.
* :download:`DPA4 <../../../enerzyme/config/recipe_dpa4.yaml>` exposes the
  environment modulation, three local SO(2) steps, envelope attention
  and Lebedev feed-forward network of each interaction.
* :download:`Geodite <../../../enerzyme/config/recipe_geodite.yaml>`
  updates edge features and polynomial moments together. The physical
  layers retain the isolated-atom reference and screened repulsion.
* :download:`E2Former-V3 <../../../enerzyme/config/recipe_e2former_v3.yaml>`
  and :download:`Flash <../../../enerzyme/config/recipe_e2former_v3_flash.yaml>`
  route spherical messages between two groups of atoms. Flash uses
  different channel counts for the two groups.
* :download:`GemNet-T <../../../enerzyme/config/recipe_gemnet.yaml>`,
  :download:`GemNet-Q <../../../enerzyme/config/recipe_gemnet_q.yaml>`
  and :download:`GemNet-OC <../../../enerzyme/config/recipe_gemnet_oc.yaml>`
  share angular projections and bilinear aggregation. Q uses separate
  outer and central bonds. OC also exchanges messages between atom and
  edge neighborhoods with different neighbor limits.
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
* :download:`EquFlashV2 <../../../enerzyme/config/recipe_equflashv2.yaml>`
  uses channelwise convolutions, two explicit bilinear gates and residual
  connections. Both gates use the rotation-preserving copy order.
* :download:`TACE <../../../enerzyme/config/recipe_tace.yaml>` uses the
  spherical tensor basis, degree-three messages and two orders of
  element-conditioned features.
* :download:`TECE <../../../enerzyme/config/recipe_tece.yaml>` combines
  rotary attention in a bond frame with two element-conditioned cluster
  expansions on atoms.
* :download:`E2Former <../../../enerzyme/config/recipe_e2former.yaml>` uses
  two first-order Wigner sums with gated query–key attention.
* :download:`E2Former-V2 <../../../enerzyme/config/recipe_e2former_v2.yaml>`
  combines two weighted sums with first-order SO(2) products on atoms.
* :download:`E2Former-LSR <../../../enerzyme/config/recipe_e2former_lsr.yaml>`
  combines four atom updates and two atom–fragment updates. The head
  normalizes the short and long branches separately before mixing them.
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
* :download:`M3GNet <../../../enerzyme/config/recipe_m3gnet.yaml>`
  combines pairs of bonds about one center, updates the bonds and then
  the atoms. Its three-body cutoff is shorter than its pair cutoff.
* :download:`MatterSim <../../../enerzyme/config/recipe_mattersim.yaml>`
  interleaves the same three-body program with two attention blocks.
  A second radial expansion supplies centrality and attention biases.
* :download:`SO3krates <../../../enerzyme/config/recipe_so3krates.yaml>`
  learns separate filters for scalar messages and spherical coordinates.
* :download:`EFA <../../../enerzyme/config/recipe_efa.yaml>` inserts
  molecule-wide Euclidean attention after each of the first two local blocks.
* :download:`SO3LR <../../../enerzyme/config/recipe_so3lr.yaml>`
  uses four angular degrees, charge and spin embeddings, two normalizations
  per local block and explicit repulsion, electrostatics and dispersion.
* :download:`SO3LR-EFA <../../../enerzyme/config/recipe_so3lr_efa.yaml>`
  combines those layers with two Euclidean attention updates.

These examples train with the recipe checkpoint layout. Initializers can
differ from the original presets. For weight mappings and checks of energy,
forces and joint loss gradients, see ``test/test_recipe.py``,
``test/test_recipe_dimenetpp.py``, ``test/test_recipe_materials.py`` and
``test/test_recipe_spherical.py``. For the two residual networks, see
``test/test_recipe_physnet.py`` and ``test/test_recipe_spookynet.py``.
The frame examples share a mapping in ``test/recipe_frames.py``. See
``test/test_recipe_leftnet.py``, ``test/test_recipe_alphanet.py`` and
``test/test_recipe_nequip.py`` for the frame and convolution checks.
``test/test_recipe_newtonnet.py`` matches the initial weights by seed.
``test/test_recipe_equiformer.py`` maps the native weights, including
the radial offset and per-head scoring vector, to the recipe parameters.
``test/test_recipe_equiformer_v2.py``, ``test/test_recipe_equiformer_v3.py``
and ``test/test_recipe_botnet.py`` also check which parameters receive a
zero gradient and which remain unused on a graph with no edges.
``test/test_recipe_mace.py``, ``test/test_recipe_allegro.py`` and
``test/test_recipe_cace.py`` map all trainable tensors of the corresponding
defaults and compare the intermediate features and force loss gradients.
``test/test_recipe_escn.py`` checks the full spherical state at each layer.
``test/test_recipe_equflashv2.py`` checks both gate layouts and the inputs
to their tensor products.
``test/test_recipe_tace.py``, ``test/test_recipe_tece.py``,
``test/test_recipe_e2former.py`` and ``test/test_recipe_visnet_lsrm.py``
show how to map the native weights and compare force gradients.
These maps are specific to the layer counts, layouts and options
used in the examples.

Standalone files include ``channels``, ``num_rbf`` and ``cutoff``. Inline
recipes inherit these from ``dim_embedding``, ``num_rbf`` and ``cutoff_sr``.
Explicit values must agree. The minimum radial width is one, except that
``biknn`` requires at least two Gaussian centers. When the recipe
supplies no radial layer and needs a Gaussian basis of width one,
the builder uses the PhysNet Gaussian. The SchNet Gaussian derives its
width from the spacing between two centers.
With no supplied recipe, the preset uses
``hybrid.yaml`` at the configured dimensions. The standalone loader accepts
YAML or JSON and rejects duplicate mapping keys and Python tags. Use the
:download:`JSON Schema <../../../enerzyme/config/recipes/recipe.schema.json>`
for editor hints. The compiler also checks dependencies and representation
types that the JSON Schema cannot express.

From a checkout, check a program and save both the expanded recipe and
execution plan. The second command generates the Modelhub section of a
configuration. Adjust the default maximum atomic number of 94 and the
example unit weights for energy and force MSE to suit your data.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipes/hybrid.yaml > plan.json
   python -m enerzyme.models.mp.recipe enerzyme/config/recipes/angular.yaml --modelhub > model.yaml

The inspector defaults to ``FF01`` in a Modelhub file. Select a
force field with ``--ff ID``, including a named model.
This preserves the supplied layer stack and the Core parameter overrides.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_newtonnet.yaml > plan.json

A complete CPU training example uses the small dataset in the repository.
Run it from a checkout with Enerzyme installed in the current environment.

.. code-block:: bash

   cd example/L3-COMT-aselmdb-smoke
   enerzyme train -c config/train_otf_batch_recipe.yaml -o /tmp/enerzyme-recipe

The trainer writes ``FF01-recipe/recipe_plan.json`` beside the model
checkpoints. This file records the expanded recipe and its parameter paths.

The Python interface exposes the same objects.

.. code-block:: python

   from enerzyme.models.mp.recipe import build_recipe, load_recipe

   spec = load_recipe("enerzyme/config/recipes/hybrid.yaml")
   core = build_recipe(spec)
   print(core.recipe_plan["blocks"]["local"]["rewrites"])
   print(core.blocks[0].fn.code)

.. _recipe-checkpoints:

Using a recipe with an existing checkpoint
------------------------------------------

All 65 named presets can run a declarative Core on the original parameters
with their default configurations. Set
``block_backend: recipe`` in the existing ``build_params`` and keep the
preset name and layer list. A value in ``Core.params`` takes precedence.
The default is ``native``. The UMA wrappers use their own execution path.

.. code-block:: yaml

   architecture: painn
   build_params:
     dim_embedding: 128
     num_rbf: 20
     max_Za: 94
     cutoff_sr: 5.0
     cutoff_fn: cosine
     block_backend: recipe

To edit the actual template of a bound preset, export it as YAML.
Use ``--core-params`` for the same Core options you set in Modelhub.

.. code-block:: bash

   python -m scripts.audit_recipe_migration visnet \
       --core-params '{"num_layers":2,"vertex_type":"edge"}' \
       --export-template attention.yaml --out comparison.json
   python -m enerzyme.models.mp.recipe attention.yaml --variants --algebra

The YAML contains the program and its required input fields. It excludes
the learned weights and the surrounding data and readout layers. Use the
matching Modelhub example to supply these layers for an independent
``architecture: recipe`` model. Continue to use the named preset and
``block_backend: recipe`` to load an existing checkpoint directly.

The preset still owns the embedding, readout, physical corrections,
initialization and parameter order. PaiNN projects its radial filters in
the embedding, with independent switches for filter and interaction
sharing. NewtonNet keeps the displacement and latent force in the paper
variant and the optional normalization steps in both variants. SchNet
keeps its original energy and charge head. The generated blocks can
use the same layer fusion plan as the native blocks.

.. _recipe-bound-search:

Searching a bound preset
^^^^^^^^^^^^^^^^^^^^^^^^

All 65 default presets have candidates with algebra search enabled.
Inspect the bound model to see the operations that can actually change
on its parameter tree. For example, PaiNN supplies the windowed filters
as inputs to each interaction. Sharing an interaction reuses its selected
graph even when the filters differ.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import explain_rewrites
   from enerzyme.models.presets import default_params

   params, layers = default_params("painn")
   model = build_model("painn", build_params={**params, "block_backend": "recipe"},
                       layer_params=layers, verbose=0)
   print(explain_rewrites(model, algebra=True)["candidates"])

To compare the reference and measured variants on a small training batch,
run the following command. Substitute your target device and a representative
batch for deployment. The command saves its measurements in a new profile.
The preset's default plan stays unchanged.

.. code-block:: bash

   python -m scripts.calibrate_layers --only dimenet --block-backend recipe \
       --mode train --device cpu --dtype float64 --atoms 12 --repeats 8 \
       --algebra --max-variants 12 --workspace-mib 32 --expected-calls 1000 \
       --replay --out dimenet-profile.json

DimeNet can move its learned bilinear map after the triplet sum. The
pooled outer products require additional workspace, so the search also
tries this edit on the first half of the eligible blocks. At 114 bonds
and 1,000 paths, three FP64 blocks require an estimated 26.1 MiB and
all six require 52.2 MiB. Raising ``--workspace-mib`` to 96 admits both
choices. Compare ``replay`` and ``skipped`` in the two profiles. A candidate
can pass the numerical checks and still lose on time or memory.

.. _recipe-fixed-graph:

Reusing a neighbor graph for force inference
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If the same atoms stay within the cutoff over many evaluations, the
compiler can reuse their sparse indices and pack frozen weights once.
Start with a standalone recipe or a named model with recipe blocks.
Load the checkpoint and select the device and precision before freezing.
This example computes energy and conservative forces on CUDA.

.. code-block:: python

   import torch
   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import freeze_recipe

   model = build_model("visnet", build_params={"block_backend": "recipe"},
                       verbose=0).cuda().eval()
   i, j = torch.where(~torch.eye(4, device="cuda", dtype=torch.bool))
   batch = dict(Ra=torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                                 [0., 0., 1.]], device="cuda", requires_grad=True),
                Za=torch.tensor([6, 1, 1, 1], device="cuda"),
                idx_i=i, idx_j=j, N=[4], batch_seg=torch.zeros_like(i[:4]))
   snapshot = freeze_recipe(model, batch, triton=True)
   print(snapshot.blocks[0].fn.fixed_ops)
   out = snapshot(dict(batch))
   print(out["E"], out["Fa"])

The snapshot owns a copy of the weights. Rebuild it after a checkpoint,
device or precision change. Keep gradients enabled for coordinates.
The default ``triton=False`` uses PyTorch and also runs on CPU. The
Triton path targets FP32 CUDA inference with a single coordinate
derivative. Use the ordinary model for training with a force loss.

The ``fixed_ops`` list shows what the compiler selected for each block.

* ``parallel_linear`` packs independent projections of the same tensor.
  For example, moving a value projection after the score calculation
  still lets it share a matrix multiply with the query and key.
* ``filtered_head_dot`` reads the two node banks and a channel filter
  directly. ET and ViSNet both use this form. The unfiltered
  ``head_dot`` and ``weighted_sum`` also apply to the standalone
  :download:`sparse attention example <../../../enerzyme/config/recipes/sparse_attention.yaml>`.
* ``sum`` reduces incoming edge values. The sparse index handles
  unsorted receivers without changing the order of the edge features.

The sparse calls compare the live endpoints with the saved indices.
A changed cutoff list uses the original sparse math for that call.
The optimized path becomes available again when the endpoints and
their order match. Checking fresh CUDA indices can synchronize the
device. The snapshot skips the layer calibration plan and raises an
error if no block exposes compatible operations. The default named
model keeps its usual execution plan.

Time both paths with the same weights and positions. The benchmark
checks energy and forces against the native model and reports extra
peak CUDA allocation above resident weights and caches.

.. code-block:: bash

   python -m scripts.bench_recipe_binding visnet --device cuda --sizes 216 \
       --fixed triton --warmup 3 --repeats 20

Two V100 trials in :file:`test/fixtures/validation/fixed_recipe.json`
compared a frozen recipe with its optimized copy. Each trial used
20 alternating pairs after warmup. The ratio below is the median
of paired times, ordinary divided by optimized. A ratio below 1
means the optimized path took longer. Snapshot setup and resident
allocations are excluded.

.. list-table:: Energy and force inference with random FP32 weights
   :header-rows: 1

   * - Model
     - Atoms
     - Trial 1
     - Trial 2
     - Extra peak memory saved
   * - ET
     - 64
     - 0.964
     - 0.962
     - 10.8%
   * - ET
     - 216
     - 0.978
     - 0.967
     - 11.1%
   * - ET
     - 384
     - 1.015
     - 1.017
     - 11.2%
   * - ViSNet
     - 64
     - 1.014
     - 1.003
     - 3.1%
   * - ViSNet
     - 216
     - 1.030
     - 1.029
     - 4.0%
   * - ViSNet
     - 384
     - 1.026
     - 1.029
     - 4.0%

For training, ``explain_rewrites(model, algebra=True)`` can offer
``parallel_linear`` separately on live matrix projections. Calibrate
that candidate on your own batch using :ref:`recipe-bound-search`.
This version reads the current weights on every call and preserves
which branches receive a gradient.

Other binding options
^^^^^^^^^^^^^^^^^^^^^

PhysNet keeps the radial basis in the embedding and binds each interaction's
filter to its own projection. Its energy and charge heads still run after
each block. Exporting a learned activation preserves the shared scale and
temperature at the start and end of an interaction. The central and
neighbor projections have their own activation parameters.

SpookyNet accepts the usual electronic embeddings and keeps the electrostatic
and dispersion layers outside the interaction. Its local branch combines
s, p and d orbital messages. The nonlocal branch can use Performer or
Euclidean fast attention (EFA). To export two layers with a smaller EFA
grid, run

.. code-block:: bash

   python -m scripts.audit_recipe_migration spookynet \
       --core-params '{"num_modules":2,"use_efa":true,"efa_lebedev_num":50}' \
       --export-template spooky_efa.yaml --out comparison.json

With ``use_irreps: false``, the bound model uses six coefficients of a
symmetric tensor. The exported recipe contracts the equivalent full
Cartesian dyads. Keep ``Ra`` available for EFA and provide ``Q`` and ``S``
for the charge and spin embeddings.

xPaiNN takes its radial features, envelope and edge harmonics from
``XPaiNNEmbedding``. Keep the embedding's ``edge_irreps`` and the recipe's
``moments`` layout in sync when editing an export. The named preset also
preserves the XequiNet output head. Use ``norm_type: nonorm``, ``layer``
or ``batch``. During force training the batch normalization variant uses
native derivatives so each batch updates the running statistics once.

Allegro keeps the pair embedding and a growing list of scalar features.
Its exported ``local`` program names every intermediate tensor product.
The preset can vary depth, parity, angular degree (0 through 5),
environment weights and path sharing. Only the final product needs
to contain even scalars alone.

GRACE supports the one- and two-layer presets and the Finnis–Sinclair
student. Each layer consumes its own slice of ``GRACERadial`` output.
The second layer couples spherical harmonics to the message from
the first layer. To inspect a model with different angular limits
in its two layers, run

.. code-block:: bash

   python -m scripts.audit_recipe_migration grace \
       --core-params '{"preset":"2L-L"}' \
       --export-template grace_2l.yaml --out comparison.json
   python -m enerzyme.models.mp.recipe grace_2l.yaml --variants --algebra

When building this export independently, set ``num_rbf: 338`` and
replace the ``GRACERadial`` parameters with ``{preset: 2L-L}``.
The first layer uses 42 channels at five degrees and the second
uses 32 channels at four degrees. Keep the ``linear_mlp`` energy head
from the 1L example.

LEFTNet supports ``fte_scalarization: l2`` and ``fte_scalarization: frame``.
The embedding supplies the damped bond directions and the optional
node frames once. A per-structure list of atom counts in ``N`` lets
the centering operation infer its output size without a device read.

REANN shares its orbital filter across steps. EquiREANN uses a bank
per step and carries the previous orbital messages as well as the
coefficient updates. Both accept separate element networks with
``elemental: true`` and ``atomic_numbers`` in the Core parameters.
The exported ``orbital`` program includes their scalar subprograms.
For example, to examine a hydrogen, carbon and oxygen model, run

.. code-block:: bash

   python -m scripts.audit_recipe_migration equireann \
       --core-params '{"elemental":true,"atomic_numbers":[1,6,8]}' \
       --export-template orbital.yaml --out comparison.json

With ``block_backend: recipe``, compiled inference for these five presets
can evaluate energy and forces in one graph. Use traceable tensor products
for Allegro. GRACE defaults to separate evaluation on CPU. To reduce
the peak memory of a joint CUDA run, try ``cuda_force_inference: split``
in the Core parameters and measure both memory and latency on your batch.

DPA3 reads the bond seed, distance, two windows and protected squared
distance from ``DPA3Radial``. Its exported RepFlow program supports
multiple edge messages, optional angles, compressed angular inputs,
the three residual styles and sequential updates. For example, run

.. code-block:: bash

   python -m scripts.audit_recipe_migration dpa3 \
       --core-params '{"nlayers":3,"sequential_update":true,"a_compress_rate":2,"n_multi_edge_message":2}' \
       --export-template repflow.yaml --out comparison.json
   python -m enerzyme.models.mp.recipe repflow.yaml --variants --algebra

When changing the radial settings, carry them into ``DPA3Radial`` in the
standalone pipeline. Its output width is ``4 + e_dim``. The angular input
at the start of each step follows the strict triplet cutoff. For
``smooth_edge_update: false``, bonds outside that cutoff use their
current state as the input to the angle-to-bond output map.

AllScAIP and SpinConv expose a separate embedding program to fusion
search. AllScAIP accepts zero or more attention blocks. Set
``equivariant_mode: true`` on the named preset to use invariant inputs
instead of laboratory-frame harmonics. SpinConv applies its symmetric
neighbor cap to the radial rows before computing the initial messages.
Keep ``PairGaussianRBF`` for species-dependent distances. For
``scale_distances: false`` use a ``GaussianRBF`` with ``flavor: spinconv``
and ``apply_cutoff_fn: false``. The energy head consumes the pooled
features after the last message.

All nine HyFF variants support binding. To run an independent export,
preserve the element order and the layer cutoffs. Set ``HyFFRadial``'s
``basis_cutoff`` to the largest layer cutoff if the neighbor list extends
farther. Use the matching ``AtomicStateEmbedding`` fields and radial family.

* Presto, Vivace and Moderato use Cartesian moments. Andante and Largo
  add a field update. Largo also reads the three values in ``graph_state``.
  Its CPU training path limits Inductor fusion for the force loss.
* Mol-Flash and Mat-Flash use ``family: flash``, ``element_embedding`` and
  three channels of ``graph_state``. Both limit CPU fusion for force
  training and inference. The
  :download:`coordination example <../../../enerzyme/config/recipes/coordination_attention.yaml>`
  uses ``coordination``, ``coordination_scale`` and ``graph_softmax`` in a
  small scalar program.
* Mol-Pro and Mat-Pro use ``family: pro`` and four channels of
  ``electronic_state``. The
  :download:`polar quadrature example <../../../enerzyme/config/recipes/polar_quadrature.yaml>`
  combines degree projections, SO(2) orders and a Lebedev product.

The following choices matter when changing a bound program or using
its template outside the named preset.

* AlphaNet and LEFTNet share local frames. AlphaNet carries the previous
  rotary angle and complex state across updates. The exported state uses
  real and imaginary channels. The optional ``l1`` scalarization depends
  on the laboratory axes. Use ``l2`` for rotation invariance.
* Geodite keeps the radial window and species-dependent isolated reference.
  The program follows the selected polynomial degrees, attention heads,
  dropout and edge update flags. Only nonterminal blocks can update bonds.
* CAMP needs one ``CAMPRadial.path_counts`` entry per layer, in path order.
  FACTO needs ``FACTORadial`` with the matching scalar width, tensor widths
  and radial count. Its final step reads the tensor state for feedback.
* PENNe uses ``VirtualSiteEmbedding`` with ``pack_charges: true`` for an
  independent recipe. Set ``PENNeRadial.layer_cutoffs`` and ``modes_per_cutoff``.
  The exported RBF width counts the modes for each distinct cutoff once.
  Moving virtual sites require new distances in every subsequent step.
  The named model keeps its tiled path for large graphs.
* GemNet, GemNet-Q and GemNet-OC share bond, triplet and output programs.
  Keep the angular basis sizes and supply the radial fields for every
  edge view. For a last-layer feature export use a single readout.
* Equiformer binds its degree embedding and attention. Its direct readouts
  stay in the named head. The template ends at the features. Use
  one invariant node attribute and ordered head irreps
  containing even scalars. EquFlashV2 supports channelwise products,
  feedforward gates and symmetric contractions.

Use ordinary ``torch.compile`` to let the bound model choose a validated
force path. CUDA FP32 force training uses ``aot_eager`` for AlphaNet and
PENNe. For Equiformer, set ``e3nn_codegen: fx`` to include the e3nn
operations in the training graph. On CPU also use ``backend="aot_eager"``.
For joint energy and charge training, the ordinary compilation wrapper
keeps independent charge parameters outside the energy derivative.

DPA3, AllScAIP, SpinConv and Cartesian HyFF use joint energy and force
inference with Inductor for the bound defaults and the corresponding
standalone examples. Use ``cuda_force_inference: split`` in
``build_params`` to compare the two paths on a different workload.

So3krates, SO3LR, EFA and SO3LR-EFA use one local attention program.
The preset determines the number of layers, heads and spherical degrees,
the normalization and the two optional residual MLPs. Set
``era_use_in_iterations`` in ``Core.params`` to select the zero-based
layers that also run Euclidean Fast Attention. For example, ``[0, 2]``
adds it after the first and third local updates in a three-layer model.
Changing these positions changes which weights the model needs.
SO3LR and SO3LR-EFA keep their charge and spin embeddings and their
repulsion, electrostatics and dispersion layers.

CACE keeps its shared shell mixer and invariant contractions. Each
message adds a set of invariant features to the readout. A local CACE
model with zero message steps uses just the initial density. M3GNet
initializes the bonds and updates the bond and atom features at each
step. When a batch contains bonds but no valid triplets, the bond MLP
still receives a zero three-body contribution. Both presets keep the
radial basis layer before the Core. Inspect ``bound.embed.fn.code`` and
``bound.block_recipe["embedding_bindings"]`` to see how the initial
features use the original modules.

MatterSim alternates M3GNet updates with Graphormer attention. Use
``num_blocks`` and ``num_attn_layers`` to set their depths independently.
Extra layers of either kind run at the end. The Gaussian expansion feeds
both the optional centrality encoder and the per-head distance biases.
Keep it in the layer list unless both ``use_centrality: false`` and
``num_attn_layers: 0`` are set. In that case remove the Gaussian layer
and keep the spherical Bessel expansion. The checkpoint guarantee covers
Enerzyme's own MatterSim preset with matching options. To inspect the
attention program, look up a block using its index in the saved plan.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.presets import default_params

   params, layers = default_params("mattersim")
   params["block_backend"] = "recipe"
   model = build_model("mattersim", layers, params)
   index = model.block_recipe["attention_blocks"][0]
   print(model.blocks[index].fn.code)
   print(model.block_recipe["radial_sources"])

With ``torch.compile`` and Inductor, CACE, M3GNet and MatterSim can compute
energy and forces together on CPU and CUDA with either block backend.
The returned energy remains differentiable. The same optimization applies
to standalone recipes that combine ``shell_mix`` and
``density_invariants`` or use a zonal triplet basis.

DimeNet (``dimenet``) and DimeNet++ (``dimenet++`` or ``dimenetpp``) take
``rbf`` and ``triplet_rbf`` from the embedding stack. The bound programs
compute the initial bond, the update along each k → j → i path and the
atom features for each readout. Use ``model.block_recipe["bindings"]["update"]``
to locate the original bilinear weights or DimeNet++ bottleneck. The
readout weights remain separate at each depth. The programs support
SiLU, Swish, shifted softplus, ``relu_like``, ``tanh_like`` and linear layers
without an activation. The exported ``tempered`` instruction keeps any
learnable activation parameters on the corresponding dense layer when
bound to a checkpoint.

Ordinary ``torch.compile(model)`` uses joint energy and force inference
on both CPU and CUDA. Force training uses the following PyTorch backends
to preserve mixed derivatives. Explicit custom backends control their
own lowering.

.. list-table::
   :header-rows: 1

   * - Preset
     - CPU FP32
     - CUDA FP32
     - CPU and CUDA FP64
   * - DimeNet
     - ``aot_eager``
     - ``eager``
     - ``aot_eager``
   * - DimeNet++
     - ``aot_eager``
     - ``aot_eager``
     - ``inductor``

The ``eager`` backend captures the joint graph with Dynamo and keeps
the native backward pass. ``aot_eager`` also traces the backward pass
and executes ATen kernels. For strict full-graph tracing select the
backend explicitly and supply the required discrete topology.
For a reproducible CUDA comparison, configure ``CUBLAS_WORKSPACE_CONFIG=:4096:8``
before starting Python and enable ``torch.use_deterministic_algorithms(True)``.
The model respects the caller's determinism setting. During ordinary
force training a batch without any short-range edges uses native
autograd so that unused weights retain ``grad=None``. Dimers with an
edge and no three-atom path can still run the joint graph.

MACE, MACE-Polar, BOTNet, NequIP, EquFlash, EQNorm and Nequix generate
a schema 2 program for each interaction.
In ``model.block_recipe["template"]``, the state slots describe the actual
flat e3nn layouts, including parity. Each layer reads the previous layout
and writes its own. Use ``model.block_recipe["bindings"]`` to find the live
module or buffer for each learned operation. MACE's product order,
BOTNet's species-dependent weights and NequIP's gate or norm activation
follow the configured Core. The native atom embedding, radial basis and
readout remain in the preset. For MACE's ``direct`` mode, the template
describes the interaction features only. The per-layer heads stay native.

EquFlash exports the denominator of each convolution, the optional
feed-forward residual and the spherical harmonic convention. Nequix
keeps the paths separate before the second linear projection. EQNorm
exports both the equivariant feature and the running scalar sum. Its
first projection stays in the preset's embedding and is listed in
``model.block_recipe["embedding_bindings"]``. MACE-Polar shares the MACE
convolutions and passes their layer features to the original open-boundary
``PolarField`` readout. Periodic electrostatics remain unsupported by
this readout.

For an independent model, start from the corresponding example, such
as ``recipe_eqnorm.yaml``. To edit a specific preset variant, replace
the example's ``build_params.recipe`` with its exported template and
match the embedding width, radial basis, cutoff and readout. For example,
the EquFlash example uses 16 channels and the default preset uses 256.
An independent recipe creates its own parameters. Keep the preset name
and select ``block_backend: recipe`` when loading an existing checkpoint.

With traceable e3nn kernels, the seven named presets support joint
energy and force inference. EquFlash keeps its scripted default. Use
``e3nn_codegen: dual`` to trace its contractions. Set
``cuda_force_inference: split`` for separate CUDA evaluation. In the 48-atom FP32 NequIP probe on a V100, the joint
path was 1.35 times as fast and used 0.92 MiB more peak memory above
the warmed model. Check memory at your target batch size.

For MACE-Polar, ordinary ``torch.compile`` uses native derivatives for
FP32 force training on CPU and CUDA. CPU FP32 inference uses ``aot_eager``
for the joint energy and force graph so subsequent coordinate derivatives
remain accurate. Use FP64 to compile the force loss through the field
updates with Inductor. These settings also apply to an independent
recipe with the same ``PolarField`` readout.

To inspect optional algebraic rewrites, run
``explain_rewrites(model, algebra=True)``. The first scalar convolution can
sum each angular degree separately. A single scalar envelope per edge
can move before the angular expansion when the product has no other
consumer. NequIP can also group radial input projections. Calibrate with
representative graph sizes before selecting a rewrite.

.. code-block:: bash

   python -m scripts.calibrate_layers --only nequip --block-backend recipe \
       --mode train --algebra --atoms 48 --reference float64 --out nequip.json

ALIGNN keeps the distance Gaussian in the layer list. The embedding
expands bond angles on the directed line graph. Set ``update_order`` to
``code`` for atom updates first or ``paper`` for line updates first.
Setting ``alignn_layers: 0`` removes the angular branch. CHGNet keeps
both Bessel layers, one for each cutoff. It reuses the projected atom
and angle filters across updates and sends the atom features before
the last update to the magnetic head. Inspect ``model.block_recipe["bindings"]``
for the parameter paths of each type of update.

Both line graph presets compute energy and forces together on CPU under
Inductor. On CUDA, CHGNet uses a joint graph by default. ALIGNN defaults
to separate evaluation so it can recompute gates and reduce peak memory.
To override the CUDA default, set ``cuda_force_inference`` to ``joint``
or ``split`` in ``build_params``. These options also work with the two
standalone YAML files. They affect compiled inference only. Measure
peak memory with realistic neighbor counts before increasing the batch size.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.presets import default_params

   params, layers = default_params("painn")
   native = build_model("painn", layers, params)
   params["block_backend"] = "recipe"
   bound = build_model("painn", layers, params)
   bound.load_state_dict(native.state_dict(), strict=True)
   print(bound.block_recipe["bindings"])
   print(bound.blocks[0].fn.code)

The trainer saves ``block_recipe`` in ``recipe_plan.json`` beside the
preset checkpoint. It records the checked template, actual schedule,
bound block indices, module paths and rewrites. For the So3krates family,
``block_recipe["nonlocal_blocks"]`` lists the layers with an extra
``nonlocal_fn`` graph. The local graph is available as ``fn``. Both
run within a single preset block. A hook on a parent module restores that
block's original call path. The spherical presets keep receiver tiling for
large molecular dynamics inputs. SchNet retains its specialized CUDA
molecular dynamics path. Use
``architecture: recipe`` to write a different graph with its own
parameter names. Checkpoint compatibility applies to the same preset
and options across the two block backends.

.. _recipe-so2-bindings:

Binding SO(2), descriptor and cluster interactions
--------------------------------------------------

Use the named preset to keep its initial atom projection, edge frames,
radial basis and feature head. Each interaction runs an FX graph that
reads the existing weights. The following example prints the first
interaction and the candidate rewrites for the whole stack.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import explain_rewrites
   from enerzyme.models.presets import default_params

   params, layers = default_params("equiformer_v3")
   model = build_model("equiformer_v3", layers, dict(params, block_backend="recipe"))
   print(model.blocks[0].fn.code)
   print(explain_rewrites(model, algebra=True))

The exported ``model.block_recipe["template"]`` includes the embedding
as ``seed`` and the final normalization, when present. The native
schedule counts only interactions. To train a new model from the
exported program, put the template in ``build_params.recipe`` of the
corresponding standalone example. Match the atom embedding, radial
basis, cutoff and readout widths. The standalone model owns its weights.

* eSCN keeps separate sender and receiver maps for every retained
  order. Its first update replaces the input. Later updates add a skip.
* eSEN shares endpoint features and a polynomial window between the
  degree embedding and the interactions. Choose ``gate`` or ``s2`` for the
  edge activation and ``spectral`` or ``grid`` for the atom update.
  Truncated eSEN and eSCN use a literal transpose for the inverse.
* EquiformerV2 supports gates, joint or separable S² activations and
  the grid feed-forward option. Choose degree or order radial weights,
  optional endpoint embeddings and attention renormalization. For a
  truncated order range, the inverse uses the preset's degree rescaling.
  Set attention dropout and projection dropout to zero.
* EquiformerV3 uses the preset's rescaled inverse. The binding supports
  the default ``sep-merge_gates2_swiglu`` attention and grid FFN with zero
  attention and projection dropout. You can change the head count, widths,
  grid resolutions, normalization, softcap and endpoint embedding.
  Radial weights may be indexed by degree or by order. The additive
  endpoint merge requires degree weights.

All three Equiformer generations support ``0 <= drop_path_rate < 1``.
The attention and feed-forward residuals use independent masks, with
one decision for every molecule in the batch. To export two layers
with stochastic depth and inspect the available rewrites, run

.. code-block:: bash

   python -m scripts.audit_recipe_migration equiformer_v3 \
       --core-params '{"num_layers":2,"drop_path_rate":0.2}' \
       --export-template stochastic.yaml --out comparison.json
   python -m enerzyme.models.mp.recipe stochastic.yaml --variants --algebra

In the exported YAML, change either ``graph_drop_path`` probability in
a single layer to customize one residual branch.

For these programs, choose ``1 <= lmax <= 4`` and
``0 <= mmax <= lmax``. The grid must satisfy the sampling requirements
of its activation. Under ``torch.compile``, the bound preset computes
energy and forces together. Use ``cuda_force_inference: split`` to
evaluate the CUDA derivatives separately. Empty edge lists and parent
hooks use the original interaction.

The same binding interface handles three other kinds of interaction.

* DPA4 receives projected edge features from its embedding. It keeps
  one frame per edge across the stack and splits the local channels by
  focus. Use the same random seed to compare the training frame with the
  native model. FP64 force inference keeps the internal FP32 normalization
  in a separate step. FP64 force training uses native derivatives.
* DPA4C receives the smoothed direction and radial features from the
  preceding layers. Its descriptor graph ends at the unnormalized
  invariants. The native statistics and readout stay in place.
* TACE and TECE export the actual correlation order of each
  layer. Both support average neighbor counts and learned densities.
  In TECE, set ``use_graph_softmax: false`` to use the requested
  ``scatter_norm``. TECE works in the local edge frame. TACE defaults to
  spherical harmonics. For Cartesian tensors set ``tensor_basis: cartesian``
  in ``Core.params``. Use ``e3nn_codegen: dual`` to trace generated e3nn
  kernels under Inductor.

Vector attention and matrix updates
------------------------------------

ET, ViSNet, QuinNet, FreeCG, ViSNet-LSRM and ViSNet-PiMA share a local
program for head scores, scalar aggregation and directional transport.
The embedding supplies the radial basis and the cutoff window. ET can
filter keys, values, both or neither. ViSNet keeps the selected node or
edge angle term. QuinNet binds the six learned coefficients in their
original order. FreeCG keeps the grouped product and the channel roll
separate. Set ``e3nn_codegen: dual`` to compile its generated kernels.

ViSNet-LSRM adds an atom–fragment graph and a sequence of attention
updates. The binding requires at least one long-range layer and zero
dropout. The long-range radial basis needs at least two functions. With
``lmax: 2``, the combined scalar and polar outputs have width ``2C`` while
``atom_l2_feature`` keeps the short-range width ``C``. ViSNet-PiMA shares
one differentiable field operator across the induced dipoles and the
final energy contraction. It accepts the sparse and dense backends with
or without charge interactions.

With ``vecnorm_type: max_min``, both long-range bindings keep native
autograd for FP32 force training. The bound blocks still run. Use FP64
for compiled force training with this normalization. Both inference
precisions support joint energy and force graphs. When checking CUDA
FP32 force-training gradients, use deterministic reductions for both
the original and the bound model. Repeated native runs with default
reductions can differ in the gradients of the vector gates.

TensorNet and TensorNet2 keep the tensor state across interactions.
TensorNet2 records every intermediate charge for the native readout.
The default O(3) update uses the anticommutator. With
``equivariance_group: SO(3)`` the ordered ``matrix_product`` can distinguish
a structure from its mirror image. Standalone recipes using this
operation must declare the group explicitly.

E2Former checkpoint options
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``block_backend: recipe``, the named model keeps its embedding, head,
parameter order and checkpoint paths. Each interaction reads these parameters
directly. The exported YAML also describes the embedding and final projection
so you can edit them in a standalone recipe.

* ``e2former`` supports zero-, first- and second-order value updates.
  ``e2former_v2`` reuses one atom frame across its SO(2) blocks.
  Keep consecutive degrees, a positive neighbor cap and ``proj_drop: 0``.
  The score can use ``QK_alpha``, ``dot_alpha`` or ``dot_alpha_small``.
* ``e2former_lsr`` computes the fragment Gaussian basis once when the
  fragment graph becomes available. The long-range blocks reuse it.
  With ``fragment_mode: precomputed``, supply ``cluster_ids`` for each atom.
  Centers remain differentiable with respect to the current coordinates.
* ``e2former_v3`` and ``e2former_v3_flash`` export the actual route order,
  cycle count, widths and head sizes. Flash needs a fixed ``hoh_o_mask``.
  An empty edge set keeps the native feed-forward update. Explicitly
  padded attention kernels also retain the native implementation.

For example, export the operations for a small directional score with
one fragment block. Apply the same Core options when loading the checkpoint.

.. code-block:: bash

   python -m scripts.audit_recipe_migration e2former_lsr \
       --core-params '{"tp_type":"dot_alpha_small","long_layers":1}' \
       --export-template lsr.yaml --out comparison.json

For compiled forces, choose ``e3nn_codegen: fx`` for the Wigner blocks.
The CPU training backend for LSR is ``aot_eager``. V2 uses pointwise
concatenation for CUDA FP32 force training. The unequal-width V3 binding
uses it on CPU and CUDA for both training and inference. Ordinary
``torch.compile`` applies these options locally.

The export is a Core specification. To train an edited version, put it under
``build_params.recipe`` in the corresponding standalone configuration.
To keep the existing weights, select the named model and its recipe backend.

Standalone examples
-------------------

* :download:`moment_normalization.yaml <../../../enerzyme/config/recipes/moment_normalization.yaml>`
  normalizes pooled scalar and vector moments over a batch, then normalizes
  a second projection per atom. The final contraction measures alignment
  between the two representations.
* :download:`alignment_attention.yaml <../../../enerzyme/config/recipes/alignment_attention.yaml>`
  reduces scalar alignments over channels with ``channel_max`` to bias
  edge scores. The second step uses the vectors made in the first.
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
* :download:`so2_transport.yaml <../../../enerzyme/config/recipes/so2_transport.yaml>`
  mixes degrees up to three in a local frame truncated at order one.
* :download:`sparse_attention.yaml <../../../enerzyme/config/recipes/sparse_attention.yaml>`
  scores pairs of scalar node features with four heads and a radial bias.
* :download:`windowed_attention.yaml <../../../enerzyme/config/recipes/windowed_attention.yaml>`
  uses two heads, a post-softmax window and dropout. The two updates
  share their weights and draw separate masks during training.
* :download:`equivariant_attention.yaml <../../../enerzyme/config/recipes/equivariant_attention.yaml>`
  expresses the graph-attention sublayer of default EquiformerV3.
* :download:`focus_attention.yaml <../../../enerzyme/config/recipes/focus_attention.yaml>`
  combines scalar queries and keys, an order-zero bias and a DPA4 normalization.

These are architecture examples with initialized weights. Train and validate
a model on the target system before using its predictions.

Program and state
-----------------

Each instruction is ``[output, operation, input, ...]``. Names begin with
an ASCII letter and may contain letters, digits and underscores. Assign
each name once per block. Operands must be defined before use. Only the
operations below are permitted. A block binds the next state with
``returns``, so updates use the old state until an explicit new value is
referenced. Model dimensions can be positive integers, ``C`` (the embedding
width), or a multiple such as ``3C``. Schema 2 state widths also accept
``C+R`` and multiples such as ``3C+R``, where ``R`` is the width of ``rbf``.

By default ``x`` starts with a node embedding of type ``0e`` and width ``C``.
With ``vectors: true``, ``v`` starts as a zero polar vector field of type
``1o`` with width ``C``, including when ``x`` holds a direct sum.
Schema 2 accepts a separate positive ``vector_channels`` count for ``v``.
Other inputs are the edge radial basis ``rbf``,
the scalar ``window`` (cosine by default) and the unit vector ``direction``. The window
is explicit. Apply it where the message must vanish at the cutoff. Pay
particular attention to means, attention denominators and triplet paths
when checking continuity.

* ``edge_convention: receiver_i`` uses ``idx_i_sr`` as receiver and
  ``idx_j_sr`` as sender, with ``vij_sr`` for the displacement.
  ``swap`` exchanges endpoints and negates the displacement.
* A block ``cutoff`` selects edges strictly inside that radius. Its window
  uses that radius. Its radial inputs are rows of the original basis.
  Only node state may cross blocks using a narrower graph.
* Extra ``state`` entries specify ``domain`` (node, edge, triplet or
  ``fragment_edge`` with a fragment graph), ``irrep`` and ``width``.
  They start at zero. Return a mapping binding
  every state key including ``x`` and optional ``v``. Without extra state,
  the shorthand ``[x_next]`` or ``[x_next, v_next]`` is also accepted.
* Each single-degree value has a real e3nn basis and parity. The
  magnetic axis precedes the channel axis, giving shape
  ``[rows, 2*l+1, width]`` for positive degree and ``[rows, width]``
  for degree zero. Single-degree states support degrees 0 through 6. For programs using
  only these irreps, scalar energy features must be even under inversion.
* ``schedule`` executes every named block at least once. Repeating a name
  shares its parameters. Give identical blocks different names to learn
  independent weights. First appearance fixes the module index, even if a
  YAML writer sorts the block definitions.
* ``output_mode`` controls ``atom_feature``. The default ``feature`` selects
  the final scalar state. ``sum`` and ``concat`` combine every block output.
  Schema 2 can set ``output_state`` to a named ``0e`` node state or,
  in ``feature`` or ``layers`` mode, a spherical node state. The names ``scalar``
  and ``equi`` are reserved by the head.
  ``layers`` stacks the selected state as ``[nodes, width, steps]`` for a
  ``HierachicalReadout``. The default ``SimpleReadout`` selects the last
  slice in this mode. Vector models also expose the final
  ``atom_vector_feature`` for compatible property heads. To use a named
  polar vector state, set ``output_features: {atom_vector_feature: vectors_out}``
  and declare ``vectors_out`` with node domain and irrep ``1o``.
* To predict per-pair energies, give ``output_state`` a scalar edge
  state and set ``output_field: edge_feature``. This selects final features
  only. The default pipeline uses ``EdgeReadout`` to predict ``Eij`` and
  ``EdgeEnergyReduce`` to sum them onto the center atoms.

Reusing instructions across blocks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In schema 2, wrap a nonempty list of instructions in ``sequence`` to
reuse a portion of a block. A YAML anchor lets you edit one copy. Here
the second block adds a residual connection and owns its own weights.
Scheduling ``second`` twice shares those weights across the last two steps.

.. code-block:: yaml

   blocks:
     first:
       ops:
         - &filter
           sequence:
             - [radial, linear, rbf, C]
             - [delta, sum_receiver, radial]
       returns: [delta]
     second:
       ops:
         - *filter
         - [out, add, x, delta]
       returns: [out]
   schedule: [first, second, second]

Each sequence expands in place before type checking and optimization.
It can use earlier values and expose its results to later instructions.
The block's single-assignment rule applies throughout. Nested sequences
are invalid. Equivalent flat and grouped declarations produce the same
parameter paths and calibration signature.

Operations
----------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Operation and operands
     - Semantics
   * - ``linear, x, width`` or ``linear_no_bias, x, width``
     - Map the last axis. Bias is allowed for ``0e`` and S² grid samples. In schema 2 use
       ``{width: C, gain: 0.001}`` for a positive Xavier gain or
       ``{width: C, init: torch}`` for PyTorch's linear initialization.
   * - ``silu, x`` or ``shifted_softplus, x``
     - Apply a scalar activation to ``0e`` or independently at every S² grid point.
   * - ``add, x, y`` or ``concat, x, y``
     - Require identical domains and irreps. Addition also requires equal widths.
   * - ``[[a, b], split, x]``
     - Divide the channels evenly among two or more named outputs.
   * - ``mul, gate, x``
     - Multiply by an invariant scalar with matching domain. Channel widths must match or one must be 1.
   * - ``contract, x, ..., {equation: 'ic,ic->c'}``
     - Give spatial and channel indices explicitly. See :ref:`recipe-indexed-contractions` for complete schema 2 examples.
   * - ``dot, x, y`` or ``norm, x, eps``
     - Contract matching non-scalar irreps, or compute the square root of the squared norm plus a positive epsilon.
       For a polar vector only, ``norm, x, l1`` sums absolute Cartesian components and disables the parity claim.
   * - ``sender, x`` or ``receiver, x``
     - Gather nodes onto edges at the selected endpoint.
   * - ``sum_receiver, x``, ``sum_sender, x`` or ``mean_receiver, x``
     - Reduce edges onto the selected nodes.
   * - ``softmax_receiver, x``
     - Normalize invariant logits over incoming edges per receiver and channel.
   * - ``incoming, x`` or ``outgoing, x``
     - Gather the supplying or target edge of a triplet. The default uses directed paths k → j → i and permits a return to another periodic image.
   * - ``sum_triplets, x``
     - Sum triplet values onto their target edge.
   * - ``transport_sum, v, a, b``
     - Sum ``a * direction + b * sender(v)`` per receiver. Both scalar edge gates have the vector channel width.
   * - ``harmonics, degree``
     - Component-normalized real spherical harmonics of degree 1 through 6, one channel per edge.
   * - ``couple, x, y, degree``
     - Channel-wise Clebsch–Gordan product with orthonormal columns. The triangle rule limits the degree. Output parity is the product of input parities.
   * - ``axial_linear, x, width``
     - Rotate an edge irrep into the bond frame, apply one bias-free channel map per absolute magnetic order and rotate back. The degree is preserved and opposite orders share weights.

.. _recipe-indexed-contractions:

Writing an indexed contraction
------------------------------

Schema 2 accepts a ``contract`` instruction with one to three input
fields and an explicit output. It uses Einstein notation with an
implicit leading axis for the current atoms, edges, triplets or
clouds. Every operand must already be on that same row domain.
Use ``sender``, ``receiver`` or a triplet gather to change domains.
Use a separate sum to reduce rows.

For example, if ``direction`` has shape ``[edges, 3, 1]`` and
``gate`` has shape ``[edges, C]``, these lines construct an
attention-independent polar moment at each atom.

.. code-block:: yaml

   - [ray, contract, direction, gate, {equation: 'ic,c->ic'}]
   - [moment, sum_receiver, ray]

The letter ``i`` is a spatial coordinate. It survives into the result.
The trailing ``c`` is a channel axis. A singleton channel broadcasts
to match the other operands. The next four lines build a local second
moment and evaluate a quadratic form for each channel of ``moment``.

.. code-block:: yaml

   - [outer, contract, direction, direction, {equation: 'ic,jc->ijc'}]
   - [metric_edge, mul, window, outer]
   - [metric, sum_receiver, metric_edge]
   - [response, contract, moment, metric, moment, {equation: 'ic,ijc,jc->c'}]

The final expression computes :math:`v_c^\mathsf{T} M v_c`.
Both spatial indices occur twice in the inputs, so the compiler sums
them. It keeps the channel index. The same equation works with a
learned covariance in a :doc:`cloud block <tucip>`.

.. list-table:: Building other products from the same notation
   :header-rows: 1

   * - Equation
     - Result for each row
   * - ``ic,ic->c``
     - Inner product of matching vectors, or of two copies of the same SO(2) order.
   * - ``iic->c``
     - Trace of a Cartesian matrix.
   * - ``ijc->jic``
     - Transpose of a Cartesian matrix.
   * - ``ic,ijc->jc``
     - Project the first matrix axis onto the vector.
   * - ``hd,hd->h``
     - Dot product within each head. Supply ``heads`` explicitly.
   * - ``ihd,ihd->h``
     - Sum over spatial components and channels within each head.
   * - ``h,ihd->ihd``
     - Weight every component in a head by the same scalar.

Use ``hd`` in place of ``c`` to split contiguous channels into
heads. An input ending in ``h`` supplies the head count. Otherwise
set ``heads`` to a positive divisor of the channel width.
All other lower-case letters except ``z`` are available for spatial
indices. Enerzyme reserves ``z`` for the implicit row. A free spatial
index must occur once among the inputs and once in the output. A
contracted spatial index must occur twice in the inputs and have
matching representations. These rules reject an elementwise vector
product ``ic,ic->ic`` and the inner product of orders 1 and 2 even
though each order has two real components. Ordered Cartesian results
can have up to six spatial axes. Mixed-parity matrix channels, grids
and packed direct sums require their dedicated operators.

The :download:`indexed attention block <../../../enerzyme/config/recipes/indexed_attention.yaml>`
combines the quadratic form above with ordinary multi-head attention.
The residual branch divides by a learned affine function of the sum of
cutoff weights. At initialization the divisor is one plus this smooth
neighbor count. This limits the growth of repeated sums in dense regions.
The :download:`SO(2) attention block <../../../enerzyme/config/recipes/order_attention.yaml>`
uses a separate squared norm for each nonzero order. A roll of the
bond frame rotates the two real components of each order together,
leaving their joint squared norm unchanged.

.. code-block:: yaml

   - [power1, contract, m1, m1, {equation: 'ihd,ihd->h', heads: 4}]
   - [power2, contract, m2, m2, {equation: 'ihd,ihd->h', heads: 4}]
   - [power, add, power1, power2]

Inspect the equations, then compare the available execution plans.

.. code-block:: bash

   spec=enerzyme/config/recipes/indexed_attention.yaml
   python -m enerzyme.models.mp.recipe "$spec" --contractions
   python -m enerzyme.models.mp.recipe "$spec" --variants --algebra
   python -m scripts.bench_recipe "$spec" --device cpu --atoms 128 --degree 24 --reps 10
   python -m scripts.check_compiled_forces recipe --recipe-config "$spec" \
       --mode training --backend aot_eager --dtype float64

In Python, ``explain_contractions(core)`` in ``enerzyme.models.mp.recipe``
also works on named presets with ``block_backend="recipe"``. The report
lists supported products before fusion. Rows in the ``local`` family
show the normalized equation, input reads, reference contraction steps,
local kernel and direct sum consumers. An empty list means no supported
product was exposed in that block. Use the normal execution plan to
inspect later fusions such as ``sparse_head_dot``.

.. _recipe-composite-products:

Reading a composite product
----------------------------

A packed tensor may contain several copies of one angular momentum.
The position of a copy determines which radial weight and output
channel it uses. To see the actual coupling paths, run

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipes/cluster_correlation.yaml --contractions
   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_grace.yaml --contractions
   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_tucip.yaml --contractions

The first example starts with a scalar–harmonic product and then
builds a second and a third order correlation. Inspect the three
``cg`` records in the ``correlation`` block. The ``layouts`` field gives the
left, right and output representations. Each entry of ``paths`` contains
three zero-based term indices in that order. A weight offset counts
scalar entries from the start of the weight bank. Its order can differ
from the output order.

For example, the formula ``ui,vj,ijk,uv->uk`` contracts the magnetic
indices ``i,j`` with the normalized Clebsch–Gordan tensor ``ijk``.
The weights mix the right multiplicity ``v`` into the left multiplicity
``u``. The result keeps ``u`` and the output magnetic index ``k``.
In ``ui,uj,ijk->uk``, both inputs use the same channel. A scalar path
weight, when present, multiplies the entire term.

In the GRACE example, find the ``pair`` product. Its ``paths`` array
contains 42 entries. Each list in ``shared_pairs`` indexes paths that
read the same ordered pair of input slots. For example, the two
degree-two inputs feed degrees zero, two and four. Their common outer
product can be computed once. Each output still has its own coefficients
and weight. The ``exchange_pairs`` field identifies a different opportunity
when the same operand occurs on both sides and the two paths write to
the same output slot. Both fields use zero-based path indices.

For a channel-preserving product (``uvu``), ``weight_axes`` tells you
whether each row supplies a new matrix (``row, u, v``) or the same
matrix is shared (``u, v``). Check ``projection_groups`` to see which
paths read the same ordered pair of input slots. The report keeps
the original path number, output slot, magnetic dimension and scalar
offset of each weight block. See :ref:`recipe-weighted-paths` for a
worked example.

These equations in the report describe the internals of checked
operators. Use ``irreps_tp``, ``irreps_uuu`` or ``sparse_cg`` to supply
their coefficient tensors and layout rules. The ``contract`` syntax
above takes fields already available in the program.

* A ``symmetric`` record gives one polynomial order for one output
  irrep. For a scalar output at order two the equation is
  ``ijp,epc,e,ci,cj->c``. The first tensor contains the angular basis,
  the second the weights, and ``e`` the element attributes. The last
  two operands are copies of the same density. With one-hot attributes,
  selecting a weight row by species gives the same result.
* A ``cartesian`` record includes the scale for the contracted axes.
  For two rank-two fields coupled to a scalar, use ``ijc,ijc->c``
  with scale ``1/3``.
* A ``gaussian`` record describes one of the two directional variances,
  the trace, the squared Mahalanobis distance or the Frobenius product
  of the endpoint covariances. The report shows the actual input
  labels, including the side of the pair used to read the covariance.
  The determinant, precision solve and nonlinear functions remain in
  the overlap operator.

Triplets and additional radial inputs
--------------------------------------

Schema 2 can choose the triplet topology and compute a joint radial and
angular basis once per forward pass. All blocks see the same read-only
``angular`` tensor of shape ``[triplets, degrees * num_rbf]``. Omitting
``triplets`` keeps the original line graph without this tensor.

.. code-block:: yaml

   triplets:
     kind: path
     basis: {kind: spherical_bessel, degrees: 7, exponent: 5}

For a path k → j → i, ``incoming`` reads k → j and ``outgoing`` reads
j → i. DimeNet and DimeNet++ exclude k = i by atom index, including
periodic images. Both compute the primary ``rbf`` and the spherical
Bessel factors ``triplet_rbf`` before the Core. Their shapes are
``[edges, num_rbf]`` and ``[edges, degrees, num_rbf]``. The Core gathers
the factors on the incoming bonds and multiplies by the angular functions
at j. In DimeNet, ``bilinear`` combines two scalar channel arrays with
a learned weight of shape ``[output, left, right]``. The offline algebra
search can move this projection after ``sum_triplets``. This alternative
materializes ``left * right`` entries per path and per destination bond.

For a directed line graph use the following options.

.. code-block:: yaml

   triplets:
     kind: line_graph
     backtracking: true
     basis: {kind: gaussian_cosine, width: 40}

ALIGNN retains reverse paths by default. Setting ``backtracking: false``
excludes immediate reversals, including the matching periodic image.
The ``angular`` channels expand the cosine between the two bonds.
``divide_offset`` divides by the second input plus a positive constant.

CHGNet uses ``bond_graph: {cutoff: 3.0}`` and two more state domains.
``bond`` stores a single feature for the two directions of a bond.
``bond_representative`` selects one directed edge per bond and
``edge_bond`` maps both directions back to that row. ``bond_angle``
stores ordered pairs at an atom. The first bond can lie at the cutoff
and the second must lie strictly inside. ``angle_left`` and ``angle_right``
index the bonds, ``angle_center`` indexes the atom and ``angle_radians``
feeds ``fourier_basis``. ``row_sum`` takes the result length from its
third input. ``row_residual`` preserves the old state when the index is
empty, so unused parameters keep absent gradients.

For a loss on magnetic moments alone, select the magnetic output before
compilation. This keeps gradients absent for the energy head and final
atom update, so AdamW skips these parameters. The callable uses the
original model and works with the standard CHGNet preset, either block
backend and the standalone CHGNet recipe.

.. code-block:: python

   from enerzyme.models.chgnet.compile import compile_magnetic_moments

   model.train()
   moments = compile_magnetic_moments(model)
   optimizer.zero_grad(set_to_none=True)
   loss = (moments(batch) - target_moments).square().mean()
   loss.backward()
   optimizer.step()

Use the full model for a combined energy, force and magnetic loss.

The following example uses two incoming edges at the same receiver.

.. code-block:: yaml

   triplets:
     kind: receiver
     cutoff: 4.0
     window_exponent: 3
     basis: {kind: zonal, degrees: 3}
   radial_inputs:
     - {name: gaussian, width: 16}

For a common receiver i, the supplying edge is k → i and the target is
j → i. Both bonds must be at or inside the triplet cutoff. Distinct edges
from different images of the same atom are allowed. The zonal basis
multiplies the supplying bond's radial channels by the corresponding
spherical harmonics of the angle at i. Use a primary ``SphericalBesselRBF``
with ``max_l`` equal to ``degrees``. Its width is ``degrees * num_rbf``.
The optional triplet ``window_exponent`` exposes ``triplet_window``, the
product of the two polynomial windows, with shape ``[triplets, 1]``.
Multiply by it explicitly where needed.

The receiver list excludes diagonal pairs by default. With
``include_self: true`` each edge also pairs with itself. This adds no
new bonds. Use ``strict: true`` to exclude the triplet cutoff itself.
DPA3 uses both options and computes the angle from the two bond vectors.
``cross_gram`` contracts moments of the same degree, keeping every ordered
channel pair. The banks can have different widths. ``clamp`` takes
finite ``min`` or ``max`` bounds. A fourth entry on ``channel_scale`` sets
the initial value of the learned per-channel gains. Pass ``{std: 0.1}``
for a zero-mean normal initialization.

The :download:`pair response example <../../../enerzyme/config/recipes/pair_response.yaml>`
uses ``abs`` to compare two chemical feature vectors.
``[y, where_lt, test, a, b, t]`` selects the row from ``a`` when its
single test value is strictly below ``t`` and the row from ``b``
otherwise. Both inputs must have matching scalar channels on the same
domain. The discrete choice has no derivative. In this example the
choice depends only on the initial atom features, so moving the atoms
cannot change it. The same score controls a sigmoid gate, which provides
a gradient for the scoring weights. ``[y, silut, x, 2.5]`` joins SiLU to
a tanh tail at 2.5 with a continuous first derivative.

List any additional radial expansions after the primary expansion and
before ``Core`` in ``layers``. Each ``radial_inputs`` entry names one in
that order. For example, ``gaussian`` above reads a 16-channel second
expansion. The CLI's ``--modelhub`` template uses Gaussian expansions for
these entries. You can substitute a layer that emits ``rbf`` with the
declared width. For example, ``FACTORadial`` with ``scalar_dim: 8``,
``tensor_channels: [4, 4]``, ``num_radial: 6`` and ``r_short: 1.0``
also produces 16 channels. Only its ``rbf`` output is renamed. Other
outputs such as ``edge_envelope_weight`` keep their field names.
The new geometry inputs are available on the full graph.
The planner groups direct projections by basis field and bias convention.
MatterSim has six projections of ``rbf`` and a separate pair of projections
of ``gaussian``, even if the bases have the same width.

The optional top-level ``window_cutoff`` controls the radius of the
internally computed ``window`` on the full graph. It defaults to the
graph cutoff. Smaller values keep distant edges in the receiver softmax.
For example, to reproduce MatterSim attention with a 3 Å mask on a 5 Å
graph, set ``cutoff: 5.0``, ``window_cutoff: 3.0`` and
``window_exponent: 3``. Apply the window after normalization.

.. code-block:: yaml

   - [prob, softmax_receiver, logits, {clamp_min: 1.0e-12, detach_max: false}]
   - [weight, mul, prob, window]

``clamp_min`` sets a lower bound on the softmax denominator. Use
``eps`` instead to add a constant to the denominator. Centrality uses
the same window before the affine map, so each edge still contributes
one bias. A block with its own ``cutoff`` selects a subgraph and uses
its own radius for the window.

Schema 2 also provides ``sigmoid``, ``gelu`` and channel-wise ``layer_norm``
on even scalars. ``[sampled, dropout, features, 0.15]`` applies dropout
to scalar features during training. The probability must be at least
zero and at most one. With ``{p: 0.15, skip_empty: true}``, dropout
returns its input without drawing a mask when the graph has no edges.
This preserves the random sequence in subsequent blocks.

``[branch, graph_drop_path, update, 0.2]`` applies stochastic depth
before a residual addition. It shares a mask across all atoms, channels
and angular components within each graph. Supply a node field and a
probability in ``[0, 1)``. In training, each surviving update is divided
by its survival probability. Evaluation keeps the whole update. Supply
per-structure atom counts in ``N`` to avoid inferring the number of
structures from ``batch_seg`` inside a compiled graph.

``[scaled, scale, score, 0.25]`` applies a finite scalar factor.
``[next_x, edge_residual, x, update]`` adds matching node fields
when the graph has edges. On an empty graph it returns ``x`` so the unused
branch keeps absent gradients.

.. code-block:: yaml

   - [delta, gated_mlp, features, {widths: [C, C], bias: true, activate_last: true}]

The value and gate branches each read ``features``. Both use SiLU on
hidden layers. The last width is the output width. The last gate uses a
sigmoid and multiplies the value, whose final SiLU is optional.
Set ``norm`` to ``layer`` or ``batch`` to normalize each branch before
its final activation. The optional ``dropout`` probability applies
before the final linear maps. The compiler can combine private
concatenations feeding the two branches while preserving any shared inputs.

Use ``feature_norm`` to normalize a scalar field and skip empty batches.
The optional second field controls whether the interaction ran. In
the second example, bonds retain their values and BatchNorm statistics
when no angles exist.

.. code-block:: yaml

   - [nodes, feature_norm, updated_atoms, layer]
   - [bonds, feature_norm, updated_bonds, angle, batch]

Several edge sets on the same atoms
------------------------------------

Use ``edge_views`` when different interactions require different directed
edges. A view takes bonds strictly inside its cutoff from the original
short-range graph. An optional ``limit`` keeps the nearest incoming bonds
per receiver. Each view selects rows from an existing radial input.
The cutoff selects edges. To change the basis itself, configure the
corresponding pre-Core expansion and name it with ``radial``.

.. code-block:: yaml

   radial_inputs:
     - {name: central_radial, width: 18}
   edge_views:
     main: {cutoff: 5.0, reverse: true}
     bridge: {cutoff: 10.0, radial: central_radial}
   angle_views:
     triplet: {target: main, source: main, degrees: 3, images: false}
   torsion_views:
     quad: {edge: main, bridge: bridge, degrees: 3, images: false, basis: spherical_harmonics}

This excerpt assumes a 10 Å input graph. A block can keep state on
``edges:main``, ``angles:triplet`` and ``torsions:quad``. Each set has
its own row numbering. For instance, gather a sender feature with
``[source, row_gather, x, main_sender]`` and reduce it back to atoms
with ``[total, node_sum, source, main_receiver]``. A bridge row cannot
index a main-edge feature, even if both sets have the same length.

* ``reverse: true`` matches opposite edges in place. ``mirror: true``
  keeps the canonical half of the capped graph and appends its reverse.
  Both expose ``main_reverse``. Only a literal subset exposes
  ``main_rows`` for gathering other original-edge inputs.
* ``triplet_source`` and ``triplet_target`` select two edges with a
  common receiver. They can refer to different views. ``triplet_angular``
  holds one zonal harmonic per degree. For a single graph the compact
  ``triplets`` declaration also supports ``basis.kind: legendre``.
* For c → a – b ← d, ``quad_source`` selects d → b, ``quad_target``
  selects c → a and ``quad_center`` selects the bridge. ``quad_zonal``
  describes the angle at b. ``quad_angular`` has ``degrees²`` columns.
  The default ``legendre`` basis forms an outer product of zonal functions.
  ``spherical_harmonics`` uses the real harmonics of the angle at a and
  the dihedral. By default both views distinguish periodic images.
  ``images: false`` tests atom identity alone.

``basis_projection`` maps a flattened basis with L orders and R radial
channels to W × L filters. Set ``shared: true`` to apply all L filters
to one R-channel basis. ``order_contract`` contracts each row with its L
angular values. ``angular_bilinear`` aggregates source messages using
the angular rows, destination filters and destination indices.

Local frames and phases
-----------------------

The standalone :download:`frame response example <../../../enerzyme/config/recipes/frame_response.yaml>`
projects the average of incoming vectors onto a node frame and sends a
weighted scalar response back to the contributing atoms. It shares the
same learned maps across two iterations.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipes/frame_response.yaml --modelhub

Set ``local_frame: {center: molecule, eps: 1.e-10}`` for per-molecule
centering or use ``center: neighbors`` for the centroid of the receiver's
neighbors. Both use ``Ra``, check that edges stay inside one molecule,
and check distances against the supplied displacements. The direction
includes periodic image offsets. Frame centers use the in-cell positions.
The read-only ``frame_direction`` is the displacement divided by its length
plus ``eps``. The read-only ``edge_frame`` stores three axes as columns.
Use both edge fields on the full short-range graph.

* ``[pair, frame_pair, environment, edge_frame, {order: sender_receiver, normalize: false}]``
  projects the polar vectors at both endpoints onto the edge axes. A
  shared three-input MLP mixes the projections and adds the longitudinal
  component. The result has twice the input width. Use ``receiver_sender``
  to reverse the two halves or ``normalize: true`` to divide the result by
  the square root of the input width.
* Molecule centering also supplies ``node_frame``. In the LEFTNet example,
  replacing the ``norm`` instruction with
  ``[length, frame_reduce, a, node_frame]`` learns a bias-free map from the
  three node projections to one scalar per channel. Both projections
  take the absolute value on the pseudovector axis. A collinear node
  position and neighbor centroid have no transverse axes. Isolated atoms
  and centroids coincident with the atom use an identity frame.
* ``[out, scale, values, inv_sqrt_C]`` divides by the square root of the
  embedding width. ``[out, layer_norm, values, {affine: false}]`` omits the
  affine parameters. The same mapping accepts a positive ``eps``.

The phase operations work on even scalar fields on the same domain.
Real and imaginary halves share one real-valued state port.

.. code-block:: yaml

   - [phase, mps_phase, scalar, gate, {heads: 16, hidden: 96, channels: 24, rank: 6, dropout: true}]
   - [rotated, rotary, x, angles]
   - [updated, complex_contract, rotated, packed, 1.e-10]

The first instruction computes ``channels`` angles from a matrix-product
state. The number of heads divides ``hidden`` and cannot exceed the scalar
input width. The gate input can have a different width. Dropout uses
probability 0.5 on each of the two projected components during training.
The second instruction rotates pairs of channels by one angle in radians
per pair. The third contracts a learned complex kernel with the first
input and the packed state, then divides each component by its magnitude
clamped below by the supplied epsilon. The AlphaNet example accumulates
edge phases and projects them to node angles for the following iteration.
Its ``output_features: {quantum_feature: quantum}`` exposes a final auxiliary
node state. Direct feature names must end in ``_feature`` and be distinct from
the standard feature outputs. This option requires a feature head.

FP32 temporal phase stacks use a calibrated policy for projection grouping.
On CPU, ordinary Inductor training with forces uses native derivatives for
the combination of matrix-product phases, rotary updates and complex state
contractions in FP32. Use FP64 for compiled training of this combination.

Force and displacement states
-----------------------------

NewtonNet applies the polynomial window after the radial linear map so
that the window covers its bias too. In the paper variant each iteration
adds a directional pair force to a one-channel polar state. The displacement
is replaced with a weighted sum of sender displacements plus the local
force response. The scalar update uses their Cartesian dot product.

.. code-block:: yaml

   vectors: true
   window_exponent: 9
   state:
     displacement: {domain: node, irrep: 1o, width: C}
     latent: {domain: node, irrep: 1o, width: 1}
   output_features:
     latent_force: {state: latent, reduce: sum}

The feature head sums the last axis of a polar node field to obtain
``[atoms, 3]``. The repository variant uses ``{state: v, reduce: sum}``.
The optional ``latent_force_cosine`` loss supervises this direction.
The ``Force`` layer still computes ``Fa`` by differentiating energy.

Isolated references and Cartesian updates
-----------------------------------------

For a local message network with scalar layer outputs, use
``output_mode: layers`` and ``isolated_references: true``. The head emits
both ``atom_feature`` and ``isolated_atom_feature`` with shape
``[atoms, channels, steps]``. An isolated atom starts from the same
embedding and has no incident edges. In FACTO the compiler can prove that
the tensor states stay zero and the scalar increment is independent of
the species. It evaluates the increment on a single row at each step.
Other local programs can use disconnected copies of the atoms.

Geodite uses the disconnected copies to compute the isolated contribution
with the same weights. ``polynomial:2`` holds the three degree-one and five
degree-two components in a single field. Use ``split_degrees`` to apply
``rejection_inner`` with the corresponding bond axis in each degree.
``tensor_rms`` accepts the scalar and angular states together. The screened
repulsion still runs as a separate physical layer on the original graph.

In the three-block example, ``FACTOAtomEmbedding`` supplies the projected
element descriptors. ``coupled_rms`` normalizes the scalar and tensor banks
together, using the scalar mean square in each tensor denominator.
``repeat_channels`` repeats a bank as a group so several queries can share
one set of keys and values.

HyFF Presto stores each symmetric traceless rank-two tensor in five
components (``stf:2``). ``stf_outer`` takes the traceless symmetric part
of a pair of vectors, ``stf_apply`` applies the matrix to a vector and
``stf_trace_cube`` returns the trace of its cube. ``switch_window`` takes a
cutoff, transition width and order (2 or 3). ``rsqrt_offset`` adds a
positive offset before the inverse square root. ``tanh_channel_scale``
bounds a learned gain and ``species_mlp`` routes nodes to element-specific
networks. The recipe exposes the two Presto blocks separately.

The compact form ``{atomic_numbers: [8, 6, 1], hidden: 64, width: 32}``
uses a bank of two-layer SiLU networks. The first weight row belongs
to oxygen, the second to carbon and the third to hydrogen. The order
is part of the checkpoint layout. Use ``max_Za`` instead of
``atomic_numbers`` for consecutive rows starting at hydrogen.

For independently parameterized networks, give ``species_mlp`` a list
of ``atomic_numbers`` and a scalar program. The inner ``x`` contains
the rows selected from the input for one element. Each element gets
its own weights. The last instruction sets the output width.

.. code-block:: yaml

   - - delta
     - species_mlp
     - x
     - atomic_numbers: [1, 6, 8]
       ops:
         - [hidden, linear, x, C]
         - [active, mish, hidden]
         - [update, linear, active, C]
         - [result, add, x, update]

The rows retain their order within each element. Only elements present
in the batch run their networks. An unknown atomic number raises an
error. Use pointwise operations such as projections, activations,
normalization, dropout and residual additions here. Gather neighbors
and reduce messages in the surrounding graph.

Mixed matrices and molecular charges
------------------------------------

Declare a node state with ``irrep: matrix`` for a 3 × 3 channel whose
skew part represents a polar vector. Inversion transposes this matrix.
The type checker keeps it separate from an ordinary ``cartesian:2``
dyad. ``stf_matrix`` symmetrizes a dyad and removes its trace.
``matrix_pack`` combines an isotropic coefficient, a polar vector and
a symmetric traceless matrix of the same width.

.. code-block:: yaml

   - [product, anticommutator, node, message]
   - [norm2, dot, product, product]
   - [one, ones_like, norm2]
   - [denom, add, norm2, one]
   - [normalized, normalize_moment, product, denom]
   - [[iso, polar, traceless], matrix_split, normalized]

``anticommutator`` returns AB + BA and ``matrix_square`` returns A².
The internal row shape is ``[9, C]``. Exporting a matrix state through
``output_features`` restores ``[N, 3, 3, C]``. In the TensorNet pipelines
``RangeSeparation`` uses ``include_self: true`` to append missing on-site
pairs before the radial expansion. Periodic images with nonzero displacement
remain separate.

``total_charge`` broadcasts molecular ``Q`` to the atoms and defaults to zero.
``[q, equilibrate_charge, raw, weights, total_charge]`` redistributes the
charge residual within each molecule and channel. Supply nonnegative weights.
TensorNet2 squares the predicted weights and concatenates the charge states
from the embedding and both updates. The output mapping
``charge_channels: history`` feeds ``WeightedCoulombEnergy``. Supply one
weight per stage or per channel. The builder checks that the weight
count divides the total width of the charge history.

Moving sites and polarization
-----------------------------

The :download:`mobile-site example <../../../enerzyme/config/recipes/mobile_sites.yaml>`
builds an interaction on two moving points per atom. It uses the ordinary
schema 2 atom graph. Three steps share the same weights.

.. literalinclude:: ../../../enerzyme/config/recipes/mobile_sites.yaml
   :language: yaml

Each auxiliary polar state in ``site_bounds`` starts at zero. ``site_step``
adds the update to ``memory`` times the old offset, then squashes the
length of each vector to at most ``radius``. The offset stays relative
to the original nucleus at every step. ``memory`` ranges from zero to one.
The checker verifies the bound on every return, including shared blocks.

``site_neighbors`` crosses the two banks of offsets on each supplied
``receiver_i`` edge, including the image in ``bond_vector``. The sender
channel varies fastest. For each pair it returns the vector from the
sender site to the receiver site, its distance and a smooth C3 envelope
that vanishes at the site cutoff. Multiply the message by this envelope
before reducing. A biased projection after masking can reintroduce a
contribution from a distant pair.

Supply all desired owner edges. The operation cannot create missing
edges, including on-site edges. The checker requires a parent cutoff
of at least the site cutoff plus both motion bounds. Here a 4 Å
interaction needs a 5 Å graph because each site can move 0.5 Å.
For an explicit graph of independently evolving Gaussian centers with
persistent edge memory, see :doc:`tucip`.

PENNe selects edges by nuclear distance. ``site_vectors`` computes the
receiver sites relative to the sender nucleus directly on that graph
and needs no displacement bound. In PENNe the nuclear basis comes from ``PENNeRadial``. Five modes at each
of two distinct cutoffs give ``num_rbf: 10``. The moving sites depend on
the current vector state. To compute their distances, keep the following
instructions inside a block.

.. code-block:: yaml

   - [[rv, nv], site_vectors, v, bond_vector]
   - [vj, sender, v]
   - [modes, windowed_sine, nv, {cutoff: 4.0, modes: 5}]
   - [vv, pair_distance, rv, vj]
   - [shift, sub, vv, bond_length]

``pair_distance`` compares all pairs of channels on the same nodes or
edges, varying the second index fastest. A singleton scalar or vector
channel broadcasts in ``sub``. ``windowed_sine`` expands each distance
using integer sine modes with a sixth-power window. ``power_window``
evaluates the positive part of one minus distance divided by cutoff,
raised to the requested power. ``species_select`` chooses between two
scalar edge features using the atomic number at either endpoint.

``VirtualSiteEmbedding`` with ``pack_charges: true`` exposes initial total
and core charges in ``charge_embedding``. Opposite endpoint sums conserve
charge in each molecule. With algebra search enabled, ``incidence_sum``
can combine the sums when they read the same field and only their
difference is needed. This also works on one-way edges and repeated
periodic images. The feature head reduces a scalar state with
``charge_feature: {state: q, reduce: sum}`` to one value per atom.
Keep ``vector_channels`` in the recipe and ``VirtualSiteReadout`` aligned.

.. code-block:: yaml

   - name: DrudeEnergy
     params:
       polarization: true
       scf_depth: 8
       scf_steps: 64
       scf_tol: 0.0001
       adjoint: local_spring

The solver mixes up to ``scf_depth`` Anderson iterates. Depth one gives
plain fixed-point iteration. The largest site displacement residual
must fall within ``scf_tol`` before the iteration budget runs out.
During force fitting, ``local_spring`` approximates the inverse response
using the spring Hessian of each site. It omits couplings between sites
in that inverse. For diagnostics, ``adjoint: frozen`` retains the relaxed
energy and forces and omits the response term in mixed derivatives.
It changes the parameter gradient of a force loss.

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
   python -m scripts.calibrate_layers --recipe "$spec" --device cpu --atoms 32 \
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
list can change predictions. Install XequiNet to use ``XPaiNNEmbedding``.
Its ``edge_irreps`` parameter selects the emitted harmonic layout.

* ``irreps_scale`` accepts one weight per row or one per irrep copy.
* ``irreps_dot`` contracts matching copies from two identical layouts.
  ``irreps_norm`` returns the length of each copy. Its optional
  ``component_shift`` precedes the norm and ``offset`` follows it.
  The xPaiNN example reproduces its small component shift. Omit the
  shift for a strictly invariant norm.
* ``irreps_batch_norm`` applies e3nn batch normalization to packed features.
  ``irreps_shifted_layer_norm`` centers even scalars, normalizes each row by
  the root mean square of its irrep lengths and learns one weight per copy.
  It accepts the same two shifts as ``irreps_norm``. Use ``{}`` for zero shifts.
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
The ``spin_frame`` table holds the detached interpolation weights and
indices for one update. For example, with 32 input channels this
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

   - [message, irreps_channelwise, src, sh, weights, {out: Cx0e + Cx1o + Cx2e, mode: uvu}]
   - [pooled, sum_receiver, message]
   - [conv, divide, pooled, 1.0]
   - [mid, irreps_linear, conv, 6Cx0e + Cx1o + Cx2e + Cx1o + Cx2e]
   - [[raw, gates, left, right], irreps_bilinear_split, mid, {out: Cx0e + Cx1o + Cx2e, copy_major: true}]
   - [act, silu, raw]
   - [coeff, silu, gates]
   - [higher, irreps_channelwise, left, right, coeff, {out: Cx1o + Cx2e, mode: uuu, min_dim: true}]
   - [joint, irreps_pack, act, higher]

* ``uvu`` preserves the left channel and sums over the right channels.
  ``uuu`` combines matching channels of the two inputs. Both sum paths
  directly into the declared output terms. The compiler checks the path
  multiplicities and the required weight count. In ``uuu`` mode,
  ``min_dim: true`` keeps only paths with left degree at least the right
  degree. This example needs five scalar gates per channel.
* ``irreps_bilinear_split`` reads the gate weights first, then the scalar
  activation inputs and two copies of the higher degrees. It returns the
  activation inputs, gate weights and two factors. The right factor starts
  with unit scalars. The activation and the product remain separate.
* ``irreps_rms_norm`` centers even scalars and balances the contribution
  of each degree to a shared RMS. ``irreps_embed`` copies terms of equal
  multiplicity and type, drops unused terms and zero-fills new ones.
  ``irreps_unpack`` gives one output per packed term, with the magnetic
  axis before channels for nonzero degrees.

Keep ``copy_major: true`` for new networks. It reads one complete copy
of the higher degrees at a time. The native EquFlashV2 preset retains its
historical split for checkpoint compatibility. To match that layout,
set ``copy_major: false`` in the shared ``&split`` mapping. With several
higher degrees, the historical split mixes components across degrees
and can change the energy under rotation. To match the recipe from the
native Core, set ``copy_major: true`` in both ``nonlinear_kwargs`` and
``ff_nonlinear_kwargs``.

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
^^^^^^^^^^^^^^^^^^^^^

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
atom frames within a forward call. The roll is random in training and
zero in evaluation. Paths remain separate until ``path_mix`` applies a
learned channel map for each output degree.

``neighbor_value_sum`` reads a spherical array or separate axial paths
with channels interleaved as ``[channels_per_head, heads]``. Supply one
weight per head and zero weights for padding slots. The channel width
must be divisible by the head count. The weighted sums above allow the
relative-position update to use products at atoms only.

CPU compilation of Wigner sums
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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
``test/test_recipe_visnet_pima.py`` also shows the source projections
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
labels in a batch. The other modes, ``kmeans`` and ``spectral``, compute
labels online. ``atomic_number`` weights the center by nuclear charge.
``geometric`` gives all atoms equal weight. Membership and radius
selection are discrete. Distances and directions differentiate through
both the atom and the current center. Keep the ``exp_normal`` cutoff
in sync with the fragment cutoff when changing the range of the example.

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
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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

``s2_grid`` accepts global or local coefficients and uses ``integral`` or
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

Spherical edge fusion
^^^^^^^^^^^^^^^^^^^^^

Write the individual operations in the recipe. The optimizer recognizes
the following sequences when no other branch or block output needs an
intermediate tensor.

* ``zonal_inverse`` combines ``zonal_seed`` and ``rotate_inv``. It multiplies
  just the first ``lmax+1`` columns of the inverse by the nonzero rows.
* ``gather_degree_rotate`` reads one endpoint or a concatenated pair from
  the same spherical node field. It applies the compact per-degree gates
  and rotates the result to local coordinates. Endpoint order is preserved.
* ``rotated_sum`` combines ``head_mul``, ``rotate_inv`` and ``sum_receiver``.
  The weight of a head is shared across its magnetic components. This
  works with full and truncated order sets, including the inverse scale.
  With ``index_add_receiver`` it preserves the gradient connection on
  empty graphs, so unused messages still give explicit zero gradients.
  The attention normalization, envelope and any dropout stay upstream.
* ``activation_head_score`` combines a private ``silu`` or ``smooth_leaky_relu``
  result with the following ``head_score``. A second consumer keeps the
  activation explicit. Both named modules remain available for hooks.
* In ``so2_linear`` the two signs of each nonzero order can be multiplied
  by a single real block matrix. The original complex weight parameters
  are packed at execution time, so optimizer updates need no conversion.
  The plan lists these layers under ``order_packing_candidates``.

Set ``fuse_edges: false`` in the recipe model's ``build_params`` or pass
``--no-edge-fusion`` to the plan inspector to isolate these changes while
keeping the earlier optimizations. On small graphs and unsupported
layouts the same plan uses ordinary tensor operations. The new Triton
paths target eager CUDA FP32 and support force-loss gradients. They
are skipped under autocast, deterministic algorithms and graph capture
by ``torch.compile``. The head score and scalar S² gate also support FP64.
On frozen FP64 SO(2) layers with at least 512 edges, packing the two
noncontiguous sign rows can avoid a slower batched matrix multiplication.

For internally generated frames with ``lmax`` from 1 through 3, set
``use_cartesian: true`` or pass ``--cartesian`` to evaluate Wigner matrices
with Cartesian polynomials. This independent option defaults to false.
It supports CPU and CUDA FP32 and FP64. Explicit ``edge_rot_mat`` inputs,
rotation masking and autocast keep the Euler implementation.

Combining species, radial features and reductions
--------------------------------------------------

``species_filter.yaml`` combines two element tables, a radial MLP and
attention with a null alternative. Its two updates share model parameters
and reuse the radial profile. Use the plan inspector to see the three
rewrites in the ``filter`` block.

.. code-block:: bash

   spec=enerzyme/config/recipes/species_filter.yaml
   python -m enerzyme.models.mp.recipe "$spec"
   python -m scripts.bench_recipe "$spec" --edge-fusion --device cpu --dtype float64

* ``species_projection`` splits the first linear map on a concatenation of
  ``rbf`` and one or more ``species`` lookups. The compiler projects each
  element table once, looks up the projected rows and adds the radial
  term and one bias. The RBF can occur anywhere in the column order.
  A table must have fewer rows than the edge list, and its projected
  storage must fit within that of the original edge lookups. Linear
  and embedding hooks retain the original module calls.
* ``factor_sum`` moves a value shared by all rows in a segment outside
  the sum. For example, the sum of ``scale * receiver(x)`` at each
  receiver is the sum of the scales multiplied by ``x`` on the nodes.
* ``gather_weighted_sum`` uses the sparse attention contraction when the
  values come from the other endpoint. It accepts one weight per row or
  per channel. Both reduction rules support ``sum_sender``,
  ``sum_receiver`` and ``sum_triplets``. The optimizer preserves
  intermediates read elsewhere or returned as block state.

These are internal instructions. Write the ordinary operations in YAML
and use ``fuse_edges: false`` for the earlier execution plan. Reordering
floating-point arithmetic can change individual gradients substantially
when large contributions cancel. Check your own weights, loss and data.

Choosing an equivalent graph
----------------------------

Use ``--variants`` to inspect a search without timing a model. Each
candidate lists its graph ID, the applied rules and the output names
where they matched. A shared block uses the same graph on every call.
Two instances of the same pattern at different outputs can be optimized
independently. The unmodified graph is always available as a reference.
In Python, ``enerzyme.models.mp.recipe.explain_rewrites(core)`` returns
the same report without changing the installed plan.

.. code-block:: bash

   spec=enerzyme/config/recipes/species_filter.yaml
   python -m enerzyme.models.mp.recipe "$spec" --variants
   python -m enerzyme.models.mp.recipe enerzyme/config/recipes/equivariant_attention.yaml \
       --variants --max-variants 24

The filter has seven nonempty combinations of three independent edits.
The spherical attention example has 23 alternatives. Its inverse rotation
and weighted reduction can run separately, fuse into ``rotated_sum``, or
exchange order when all local orders are present. These choices can combine
with three other edits. The search keeps the static plan first. Without
``--algebra``, it then expands the original graph one edit at a time
by default. The limit of 16
candidates excludes the reference. Increase ``--max-variants`` up to 128
if the report says ``truncated`` and more trials are affordable.

To select a graph by local evidence, install a ``fuse_layers`` mapping as
described in :doc:`/user_guide/operations/performance`. For example, to
collect measurements for the filter, run the following command.

.. code-block:: bash

   python -m scripts.calibrate_layers --recipe "$spec" --device cpu \
       --hcg-frame 0 --holdout 3 6 --mode train --expected-calls 10000 \
       --repeats 6 --replay --out local.json

The CLI uses initialized weights and the declared Modelhub layers when
present. Standalone recipes use the default layer stack. Use
``calibrate_layers(model, batch, max_variants=24)`` for trained weights.
One decision covers the complete recipe, including eligible grouped
RBF projections across blocks. The policy uses the search limit recorded
in the profile. An empty policy executes the original expressions with
the same shared radial cache and backend settings. With no policy installed,
the optimized recipe still runs the static plan. The ``replay`` section
measures the calibration geometry. The ``holdout`` section reports decisions
on separate frames. Changing the edge or triplet count of even one block
can trigger fallback.

.. _recipe-neighbor-replay:

Reusing a profile across neighbor lists
----------------------------------------

A molecular dynamics trajectory usually keeps the number of atoms
constant while the number of neighbors changes. A rewrite confined to
atom rows can still be useful when the edge count differs. Try this
with the named GRACE preset and its usual parameters.

.. code-block:: bash

   python -m scripts.calibrate_layers --only grace --block-backend recipe \
       --device cpu --dtype float64 --atoms 64 --algebra --repeats 10 \
       --expected-calls 500 --replay --holdout-seeds 81 102 941 --out grace.json

.. code-block:: python

   import json
   from pathlib import Path

   data = json.loads(Path("grace.json").read_text())
   for seed, trial in data["holdout_seeds"]["grace"].items():
       choice = next((c for c in trial["choices"] if c["selected"]), None)
       if choice:
           print(seed, choice["operations"], choice["reason"],
                 choice["layout"], choice["source_edges"], trial["verified"])
       else:
           print(seed, "reference", [c["reason"] for c in trial["choices"]])

``layout`` lists the live edge and triplet counts in each block.
``measured saving`` denotes a direct match. ``measured node saving``
means the compiler verified that the changes are confined to nodes
and the profile supports reuse from the counts in ``source_edges``.
For instance, a profile measured on 1,958 edges can select the
combination of ``exchange_cg`` and ``shared_cg`` on 1,720 edges.
Any combination that also changes the edge reduction needs its own
matching measurements. The compiler never removes a rule from a
measured combination and assumes the remainder will be fast.

Inspect ``verified`` and both step times before deploying the profile.
A change in atom count, a graph with no edges or a layout with triplets
still needs separate measurements. Exact matches take priority.
A short run or a tight memory budget can leave the reference selected
even when a reusable candidate exists.

Exploring equivalent contractions
----------------------------------

Pass ``--algebra`` to both inspection and calibration to include additional
rules. In Python use ``explain_rewrites(core, algebra=True)``
or ``calibrate_layers(model, batch, algebra=True)``. The profile remembers
this choice. Static optimization and parameter names stay unchanged.

With ``--algebra``, the default search order is ``coverage``. It tries
one rule across compatible sites before spending the remaining budget
on individual sites. For example, EquiformerV2 can try one SO(2)
contraction method in both convolutions of both layers in a single
trial. Each such graph must pass the numerical and timing checks as a
whole. A rule that helps in only one layer may need a larger budget.

To compare search orders on the same model, run the following commands.

.. code-block:: bash

   for order in breadth_first coverage; do
     python -m scripts.calibrate_layers --only et --block-backend recipe \
       --algebra --search-strategy "$order" --max-variants 8 \
       --atoms 16 --mode train --repeats 8 --expected-calls 1000 \
       --replay --holdout-seeds 33 26 --out "$order.json"
   done

Inspect ``search.candidates`` for the proposed sites and ``replay.et.choices``
for the decision. The holdout seeds change the molecule after calibration
on seed 25. A different shape may leave no eligible choice. Check
``holdout_seeds.et`` for this before interpreting a timing difference.
For HcgC frames use ``--hcg-frame`` with ``--holdout`` instead.

Both inspection and calibration accept ``--search-strategy breadth_first``
to prioritize single edits. The Python keyword is ``search_strategy``.
The profile records the order so replay reconstructs the same graph
prefix. Profiles predating this field retain breadth-first order.

The following alternatives operate on typed inputs, so a custom network
can use them without naming an architecture.

* ``addcmul_transport_sum`` combines the neighbor vector product and
  the addition of the directional message. This avoids one edge tensor
  and can change rounding. PaiNN and the Cartesian NewtonNet variant
  can both use it.
* ``windowed_triplet_sum`` multiplies the angular basis by the scalar
  triplet window before gathering and weighting the incoming edge.
  The three intermediate values must be private to the reduction.
  M3GNet and MatterSim can use this rule on nonempty triplet sets.
* ``scalar_tp_sum`` reduces a scalar times weighted spherical harmonics
  by degree in the first convolutions of MACE, BOTNet, NequIP, TACE
  and TECE. It reads the radial slots in output order, including when
  the layout puts degree two before degree zero. A second consumer of
  the edge product prevents this rewrite.
* ``exchange_cg`` combines two paths with exchanged input terms when a
  single field is coupled to itself and both contributions accumulate
  into the same output slot. Both learned path weights remain active.
* ``shared_cg`` projects an ordered pair of input slots to several
  output slots in one matrix multiplication. The current implementation
  supports ``sparse_cg`` on atom and edge rows. It can also run after
  ``exchange_cg``. The search can try just the node sites in a mixed
  program, so they remain eligible on a changing neighbor list.
* ``project_uvu`` and ``factor_uvu`` share a projection across paths
  of ``irreps_tp``, ``irreps_channelwise``, ``irreps_depthwise`` and
  ``irreps_depthwise_shared`` when the coupling preserves the left
  channels. The first builds a common outer product and the second
  contracts the right input with the angular matrices first. Each
  path still consumes its original weights. Use ``--algebra`` with
  ``--block-backend recipe`` for a named EquFlash or Equiformer model.
  Calibration compares complete graphs and enforces the workspace
  budget. A change in the edge count requires a matching measurement.
* ``project_uvw`` mixes channels in a full tensor product. A fixed
  element table permits integer indexing. A trainable scalar embedding
  retains its complete projection and gradient.
* ``reduce_product`` combines a private product with its receiver,
  sender or triplet sum. Shared full channel maps can run after the sum.
  With dynamic weights the compiler reduces the weighted contributions
  from each left input slot before packing the output. An additional
  consumer of the edge message prevents this rewrite.
* ``share_outer`` constructs one dyad for multiple quadratic forms
  with the same ordered vector operands. Each matrix can arrive at a
  different point in the block. The rule also applies to the two
  directional variances in Gaussian overlap.
* ``indexed_contraction`` selects symmetric-product weights by atomic
  number when the conditioning input is the fixed element table.
* ``weighted_channels_sum`` reduces each term in a weighted environment
  before concatenation. Both Allegro environments share one decision.
* ``density_sum`` accumulates Cartesian moments by degree, including
  gated messages. ``gate_before_density`` multiplies the smaller pair
  channels first and keeps a single reduction over all degrees.
  Compare both time and memory on your own graph. CUDA calibration
  records the two peak allocations in ``peaks``, in bytes.
* ``degree_modulate_sum`` accumulates the channel-major radial gates
  and spherical harmonics one degree at a time.
* ``dyad_sum`` first projects an incoming tensor onto the bond direction,
  then applies the scalar gate and expands only the outgoing rank.
* ``packed_moment_sum`` shares a receiver reduction across harmonic
  degrees with exactly the same edge gate. The outputs retain separate
  types and can use different normalizations.
* ``power_density`` computes each degree's contribution to the squared
  norm without building the full mixed tensor. ``symmetric_powers``
  keeps one copy of each monomial, scaled by the square root of its
  multiplicity. The latter can span several recursive steps when every
  path preserves the component layout until the invariant norm.

.. code-block:: bash

   spec=enerzyme/config/recipe_cace_ethanol.yaml
   python -m enerzyme.models.mp.recipe "$spec" --variants --algebra
   python -m scripts.calibrate_layers --recipe "$spec" --atoms 64 --mode train \
       --algebra --repeats 7 --expected-calls 1000 --replay --out local.json

The ``grid_after_concat`` alternative concatenates two coefficient arrays
before applying one common S² projector. It requires identical grids
and exclusive use of both sample arrays by the concatenation. In each
eSCN layer this moves the concatenation from 42 samples to 9 coefficients
per atom. Both layers can make this choice independently. Together with
the RBF projection group this gives seven alternatives to the original
graph. Inspect them with the following command.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_escn.yaml --variants --algebra

For AllScAIP, ``gather_concat_projection`` splits the input columns of
a linear map over concatenated features. Each repeated node row can be
projected before gathering it into neighbor slots. TensorNet, TensorNet2
and DPA4C use the same rule on edges. The slot dimensions enter both
the workspace estimate and the calibration key.

For triplets, ``endpoint_concat`` can pack the local and two endpoint
fields once for several projections. ``triplet_projection`` splits an
affine map along the same columns. It projects each repeated edge row
before gathering it, combines terms from the same leg and adds the bias
once. The local term still runs on the triplet rows. Try both on a batch
with typical neighbor counts.

SpinConv offers two alternatives and their combination.
``factor_species_gates`` computes the source and target contributions to
the expert logits once per node. The final softmax still runs for each
edge. ``spin_fft`` uses the full periodic kernel along longitude, followed
by the same activation and pooling. The additional workspace can exceed
the default 32 MiB budget. To evaluate a larger budget locally, run

.. code-block:: bash

   python -m scripts.calibrate_layers --recipe enerzyme/config/recipe_spinconv.yaml \
       --atoms 32 --device cuda --mode train --algebra --workspace-mib 512 \
       --repeats 7 --expected-calls 256 --replay --out spin.json

Keep the budget appropriate to the machine. Small graphs can favor the
existing convolution. The same rewrites can be calibrated on the
bound model. For example, to include SpinConv's
initial edge gate and the gates in every interaction, run

.. code-block:: bash

   python -m scripts.calibrate_layers --only spinconv --block-backend recipe \
       --atoms 16 --device cpu --mode train --algebra --workspace-mib 128 \
       --reference float64 --repeats 8 --expected-calls 1000 --replay --out spin-bound.json

For padded neighborhoods, ``neighbor_degree_sum`` contracts a single
harmonic channel with radial profiles one degree at a time. It avoids
materializing the full spherical message on every slot. With
``--algebra``, ``neighbor_qk`` can also combine the query and key gathers,
head dot product and per-head gate. The search tests the two rewrites
separately and together. The number of choices stays the same when adding
more blocks with the same score pattern.

With ``--algebra``, ``paired_neighbor_sum`` can combine two
``neighbor_value_sum`` operations that share weights, indices and channel
width. Both sources must be available at the first reduction. The
combined bank is gathered once and split after reduction. The two
original names remain available to all consumers. Together with the
degree and query–key rewrites this gives seven alternatives for
E2Former-V2. Calibrate them on the target device and workload.

.. code-block:: bash

   spec=enerzyme/config/recipe_e2former_lsr.yaml
   python -m enerzyme.models.mp.recipe "$spec" --variants --algebra
   python -m scripts.calibrate_layers --recipe "$spec" --atoms 32 --mode train \
       --algebra --repeats 5 --replay --out local.json

The ``prune_irreps_sum`` alternative omits terms with no allowed input
path or bias during attention reduction. In the default Equiformer
value projection, both input factors contain only even types. The
16 copies of ``1o`` are therefore zero. The reduction packs 72 of 120
components per edge, then restores the declared layout on the nodes.
This changes only the reduction width. The policy measures the whole
step and can keep the original program. The 17 reduction and radial
alternatives can now combine with both weighted projection orders.
Inspect the full search before choosing a calibration budget.

.. code-block:: bash

   spec=enerzyme/config/recipe_equiformer.yaml
   python -m enerzyme.models.mp.recipe "$spec" --variants --algebra --max-variants 128
   python -m scripts.calibrate_layers --recipe "$spec" --atoms 32 --mode train \
       --max-variants 16 --algebra --repeats 5 --replay --out local.json

The ``scaled_transport_sum`` alternative recognizes a uniformly scaled
sum of two gated vectors, one gathered from a sender and one supplied
on each edge. It preserves the original edge axis, including the damping
in ``frame_direction``, and moves the scale after receiver summation.
The change in accumulation order requires numerical validation. A second
consumer of an intermediate prevents this rewrite.

The :download:`SO(2) bottleneck example <../../../enerzyme/config/recipes/so2_bottleneck.yaml>`
uses twice the state width inside a truncated convolution. Its final
degree-wise map reduces the channels from ``2C`` to ``C``. The
``map_before_inverse`` alternative does this while the features are still
in local coordinates, halving the channels in the inverse rotation.

.. code-block:: bash

   spec=enerzyme/config/recipes/so2_transport.yaml
   python -m enerzyme.models.mp.recipe "$spec" --variants --algebra --max-variants 64
   for search in graph algebra; do
       flag=""
       if [ "$search" = algebra ]; then flag="--algebra"; fi
       python -m scripts.calibrate_layers --recipe "$spec" $flag --max-variants 64 \
           --atoms 24 --device cpu --dtype float64 --mode train --expected-calls 10000 \
           --repeats 6 --replay --out "$search.json"
   done
   python -m scripts.bench_recipe_algebra --pair graph.json algebra.json \
       --repeats 16 --out comparison.json

The example has 47 expanded candidates. The comparison reconstructs the
initialized model and displaces the first atom. It alternates the order
of four measurements using the same parameters and inputs. They cover
the original expressions, static optimization, graph search and expanded
search. Use a separate validation batch with your own checkpoint before
deploying a profile.

* ``so2_separate``, ``so2_packed`` and ``so2_gauss`` evaluate the positive
  and negative order components with separate real products, a packed
  real block matrix, or three real products and extra additions. Each
  SO(2) layer can use a different choice. Order zero retains its original
  linear map, bias and auxiliary outputs. The default ``auto`` path can
  already use packing. A duplicate packed trial is declined.
* ``rotate_before_map`` moves degree gates or SO(3) projections to the
  retained local coefficients. ``map_before_inverse`` similarly moves an
  SO(3) projection before the inverse rotation. Neither transformation
  requires retaining every order. A projection mixing different degrees
  would not satisfy this identity.
* ``weighted_inverse_sum`` recognizes scalar or per-channel edge weights
  applied directly after inverse rotation and before receiver reduction.
  It reuses the weighted rotation operator from attention.

With ``--algebra``, search starts from both the original and statically
optimized programs. The limit counts distinct graphs from both starting
points. A large search can select a timing fluctuation. The policy
therefore requires consistent paired wins across the two rounds, with a
correction for the number of candidates. More repeats can help distinguish
a small gain from noise. See ``test/fixtures/validation/recipe_algebra.json``
for the four-way comparison and ``order_contractions.json`` for isolated
layer timings.

Execution and verification
--------------------------

To group independent projections across blocks, add ``fuse_layers: true``
to the enclosing model's ``build_params``. The compiler recognizes
``linear`` and ``linear_no_bias`` directly consuming ``rbf``. Bias conventions
must match within a group. A repeated block contributes a projection
once. Blocks that select their own cutoff keep separate edge domains.
Inspect the built model with ``explain_layers(model)`` as shown in
:doc:`/user_guide/operations/performance`.

Use ``optimize: false`` alongside ``recipe`` in ``build_params``, or
``--reference`` in the inspection command, to run the expanded PyTorch
operations. The same checkpoint loads in both modes. The optimized plan
moves linear projections across pure row selections, recognizes a gated
sum when its internal results have no other consumers and caches shared
radial subgraphs within a single forward. The cache is rebuilt for the
next geometry and preserves training gradients. In eligible frozen CUDA MD
calls the same gated kernel also serves native models. Atomic reductions
can change floating-point summation order. Measure the actual speedup on your device.

The plan records port types, graph requirements, schedule, rewrites and
parameter paths. Keep the recipe with the checkpoint. Loading native
architecture weights requires an explicit mapping, as in
``test/test_recipe.py``. The current vocabulary covers fixed schedules
over a short-range graph and its subsets. Arbitrary loops, independent
long-range graphs and self-consistent solvers still require dedicated modules.

To keep native checkpoint names, set ``use_fused_edges: true`` in the
EquiformerV2 or EquiformerV3 Core parameters. V2 uses the compact
degree-gate path when ``use_m_share_rad`` is enabled. V3 can independently
enable ``use_fused_grid`` and ``use_cartesian``. All three native options
default to false. For example, the following loads a standard V3 state
dict without converting attention layers.

.. code-block:: python

   from enerzyme.models.equiformer_v3.defaults import DEFAULT_BUILD_PARAMS
   from enerzyme.models.ff import build_model

   params = dict(DEFAULT_BUILD_PARAMS, use_fused_edges=True,
                 use_fused_grid=True, use_cartesian=True)
   model = build_model("equiformer_v3", build_params=params)
   model.load_state_dict(state_dict, strict=True)

To reuse a trained default EquiformerV3 model with the compiled sublayers,
load the original checkpoint first. Replace its attention modules before
constructing the optimizer. The bridge checks every weight and buffer.
It preserves the native embedding, residuals, normalization, feed-forward
network and readout. Running the standalone recipe uses the recipe layer
stack and new weights.

.. code-block:: python

   from enerzyme.models.equiformer_v3.recipe import RecipeAttention

   for block in model.blocks:
       block.module.ga = RecipeAttention(block.module.ga)

To time both plans, use a synthetic directed graph and compare the same
random weights. This includes the layer stack and coordinate derivatives.
The force-loss case also differentiates the loss with respect to weights.

.. code-block:: bash

   python -m scripts.bench_recipe enerzyme/config/recipes/hybrid.yaml --width 128
   python -m scripts.bench_recipe enerzyme/config/recipes/hybrid.yaml --width 128 --device cuda --atoms 512 --degree 32
   python -m scripts.bench_recipe enerzyme/config/recipes/equivariant_attention.yaml --native-v3 --device cuda --dtype float32 --atoms 512 --degree 48 --reps 10

Add ``--edge-fusion`` to compare against the previously optimized plan.
With ``--native-ops`` both models retain their native V3 layers and the
candidate enables grid and edge fusion. In this mode ``--edge-fusion``
also enables the grid product in the baseline. The optional
``--cartesian`` flag only changes the candidate.
``--hcg-frame`` selects a 545-atom geometry from the HcgC fixture.
The neighbor list is constructed outside the timed calls.

.. code-block:: bash

   spec=enerzyme/config/recipes/equivariant_attention.yaml
   python -m scripts.bench_recipe "$spec" --native-v3 --edge-fusion --device cuda --dtype float32 --atoms 512 --degree 48 --reps 10
   python -m scripts.bench_recipe "$spec" --native-ops --cartesian --device cuda --dtype float32 --hcg-frame 0 --reps 8
   python -m scripts.bench_recipe "$spec" --native-v2 --device cuda --dtype float32 --hcg-frame 0 --reps 8
