Pipeline analysis and shared layer operations
=============================================

Work outside the Core
---------------------

Use ``enerzyme audit layers --inventory --out inventory.json``
to check registered default stacks. In ``test/fixtures/validation/layer_inventory.json``
there are 67 preset names and 65 nonempty stacks. ``RangeSeparation`` appears
in all 65. ``RandomAtomEmbedding`` appears in 54, ``BesselRBF`` in 23
(24 instances), ``GaussianRBF`` in 14 and ``ExpNormalSmearing`` in 10.
Layers created inside a Core, user overrides and alternative deployment
adapters are outside this count.

To locate the work in an actual model, the profiler labels the pre-sequence,
the Core call and the post-sequence individually. A coordinate backward
inside ``Force`` inherits the owner of each forward operation. The second
backward follows the nodes created by the first. Unlinked launches stay in
``unassigned``. The sum of activity durations can differ from elapsed time
when streams overlap or the host stalls. Compare paired, uninstrumented
runs before changing dispatch.

Reusable computations
---------------------

* ``GatherAtomEmbedding`` discovers fields in a set. It sums the auxiliary
  fields in lexical order, then adds the atom table. For charge and spin
  this gives :math:`(h_Q+h_S)+h_Z`. Two corrections of :math:`2^{-24}`
  added separately to one both round away in FP32. Combining them first
  preserves the representable increment :math:`2^{-23}`. The optional
  normalization divides the sum by the square root of the field count.
  ``EnergyReduce`` also processes the additional energy terms in lexical
  order. This removes Python hash order from these two sums. Parallel
  scatter operations may still round differently between runs.
* Charge and spin attention use a differentiable two-row table of dot
  products with the one-hot query weights. Each atom still contributes to
  its graph's normalization. Single-graph electronic states broadcast their
  keys and values. A large CPU pair embedding interleaves its two element
  tables before lookup. ``mp.nn.guards.can_inline`` protects module hooks
  for embeddings, SO(2) and MD. A trial that projected graph scalars before
  broadcasting slowed backward and was dropped. See ``embedding_projection.json``.
* Gaussian, GemNet-OC and ExpNormal expansions share a coordinate, a
  center, a coefficient and an optional scalar envelope. The backward
  differentiates the transformed coordinate and the envelope independently.
  Preserve cutoff conventions when an architecture applies a second window
  after radial projection. ``radial_basis.json`` covers large tensors and
  a small ET model. Bessel and exponential Gaussian bases have different
  frequency, scaling and parameter conventions.
* ``layers._zbl`` shares the screened sum, with separate screening length,
  unit and envelope rules for each consumer. The eager CUDA path uses FP32
  from 1,024 edges on supported layouts. It retains repeated images and
  differentiates the external cutoff. CPU compaction is useful when most
  edges are inactive. See ``zbl_cpu.json`` and ``zbl_cuda.json``.
* ``layers.molecular_blocks.intramolecular_pairs`` constructs only in-graph
  upper pairs in the original order. Weighted Coulomb moves channel weights
  to the source rows, leaving a scalar radial kernel times a sparse dot
  product. A directed image list keeps its original multiplicities. The
  molecular all-pairs path adds each pair to both atoms.
* D4 first projects the reference matrix against the receiver's environment
  once per neighboring species. A second dot with the sender completes
  each edge. Frozen D3 can use this rule only after checking its reference
  grid, mask and logit range. A trained D3 table can have independent
  centers. On large CUDA lists it retains the full pair softmax and gathers
  through atom rows so backward accumulates into many more destinations
  before reducing to the elements. ``physical_layers.json`` compares these
  rewrites on layers and complete models. The indexed dot is the same
  ``mp.ops.attention.sparse_head_dot`` used in attention.
* The displaced Gaussian projection in MACE Polar separates geometry from
  the two changing spin densities. Retain the projection in the current
  autograd graph only. The final energy uses a different displacement and
  must build its own sites. Native FP32 retains the independent calls
  because the small energy offset makes its sums sensitive to cancellation.
  ``polar_projection.json`` compares two optional precision policies to
  frozen and trainable FP64 controls. See :doc:`/user_guide/operations/performance`.

Compiling a built pipeline
--------------------------

Run ``enerzyme audit coverage --probe-rbf --out coverage.json``
to inventory canonical presets, their resolved blocks and layer plans.
Append preset names or aliases to restrict the scan. The summary counts
named architectures separately from the generic recipe and the two UMA
wrappers. Missing optional dependencies produce a partial report and a
nonzero exit status. The recipe scan covers standalone YAML under
``enerzyme/config/recipes`` and builds complete ``enerzyme/config/recipe_*.yaml``
pipelines under ``recipes.modelhub``. Both sets contribute to vocabulary
and rewrite coverage, with up to 128 alternatives per example and algebra
enabled. The separate ``recipe_cores`` list covers only the default
construction of named presets. Use ``recipes.by_architecture`` to look up
the YAML examples by canonical preset name. This groups both NewtonNet
variants, the two CACE and two GRACE pipelines, and file names such as
``dimenetpp``.
``recipes.without_example`` lists the remaining named architectures across
the registry, even when the preset probe was restricted to a subset.
The generic layer template appears in ``recipes.unassigned``. This index
tracks which examples ship with the project. Equivalence tests cover
specific options and depths.

The 69 Modelhub files cover all 65 named presets. They include one
generic template and two pipelines each for NewtonNet, CACE and GRACE.
Together with 30 standalone programs the scan exercises all 286 operation
names and finds all 57 rewrite rules. A matching rule establishes eligibility.
Use the calibration reports to determine which candidates actually ran
and whether their speed justified replay.

The eight additions in :file:`test/fixtures/validation/recipe_complete.json`
cover Nequix, EQNorm, EquFlash, eSEN, AllScAIP, MACE-Polar, SpinConv and
xPaiNN. The audit counts a preset when its own YAML exists. EquFlash
uses a smaller configuration in the recipe. The UMA wrappers and the
generic recipe have no preset-specific coverage requirement.
Without XequiNet the audit still lowers the xPaiNN Core. It records a
``provider_error`` and leaves the pipeline parameter count unavailable.

The original FP64 force probe captured graphs for 65 of the 68 Modelhub files.
DPA4, E2Former-LSR and Equiformer used native derivatives in that run.
The later E2Former binding checks below also capture LSR with AOTAutograd. All eight additions produced graphs. The search found
``scalar_tp_sum`` for Nequix, EQNorm, EquFlash and MACE-Polar. MACE-Polar
also exposed ``indexed_contraction``. In eSEN, the greedy pass found
``zonal_inverse`` and ``rotated_sum``, and exploration reached its limit
of 128 candidates. The subsequent algebra pass adds two SpinConv
rules and a gathered projection shared by AllScAIP, TensorNet,
TensorNet2 and DPA4C.

Checking whether a recipe can replace native blocks
---------------------------------------------------

Run ``enerzyme audit migration --probe-device cpu --out migration.json``
to compare the named default stacks with each corresponding example.
Specify preset names to restrict the scan. Optional force probes apply
only to bound presets. Use ``--probe-device cuda`` for a CUDA probe.
Pass ``--core-params`` with a JSON object to exercise a particular Core
configuration on both sides of a comparison. For example, run

.. code-block:: shell

   enerzyme audit migration tace --core-params '{"tensor_basis":"cartesian"}' --probe-device cpu
   enerzyme audit forces tensornet2 --block-backend recipe --core-params '{"equivariance_group":"SO(3)"}' --probe-charge-spin

The migration command accepts one preset when overriding Core options.
The separate :file:`test/fixtures/validation/tucip.json` records the
cloud model. Its named, bound and YAML forms use the same checkpoint
keys and optimizer order. See :doc:`user_guide/models/tucip` for
topology preparation and measured CPU and GPU results.

Choosing a moving-site representation
-------------------------------------

Use ``site_vectors`` when the nuclear graph itself defines the support,
as in PENNe. Use ``site_neighbors`` when the displacements change which
pairs interact. The latter keeps site pairs in the channel dimension.
The static proof in ``mp.recipe.sites.check_bounds`` starts from
zero-initialized auxiliary states and checks each block's output bound.
The :doc:`recipe guide <user_guide/models/recipe>` contains a complete
example independent of PENNe and TUCIP.

For a lifted graph, ``mp.ops.sites.SitePairs`` carries an explicit row
index through compaction. Restore omitted rows before a recurrent edge
state leaves the block. A pair can re-enter later with the same memory
and gradient path. During frozen replay ``split_support`` takes the union
over calls to each shared block. The runtime must recheck every omitted
pair before trusting the results. The fixed graph compiler runs during
snapshot creation. Calibration can also group live projections without
freezing their parameters.

Reusing the cloud operators
---------------------------

The graph operations accept ordinary node and edge tensors. For example,
the following calculation sums incoming edge scores for each of three heads.
The fourth node has no incoming edges and gets a zero row.

.. code-block:: python

   import torch
   from enerzyme.models.mp.ops.csr import FrozenCSR

   i = torch.tensor([0, 0, 1, 2])  # receivers, sorted
   j = torch.tensor([1, 2, 3, 1])  # senders in matching edge order
   graph = FrozenCSR(i, j, size=4)
   query, key = torch.randn(2, 4, 12)
   scores = graph.head_dot(query, key, heads=3)
   totals = graph.sum(scores)
   assert totals.shape == (4, 3) and totals[3].eq(0).all()

Keep edge state aligned with this order. With unsorted receivers, pass
``allow_unsorted=True``. The layout stores the permutation for reduction
and keeps every edge feature in its original row. Build both index
orientations once per fixed topology. ``anchored_weights`` normalizes edge scores with
a learned mass on the receiver. ``HeadBanks`` restarts the head ordering
inside each packed feature bank.

* ``mp.basis.hybrid`` evaluates a radial basis on squared distances. Its
  ``pairs`` method also produces softened directions on a fixed graph.
* ``mp.nn.field_norm`` provides ``BiasFreeRMSNorm`` and ``PerIrrepO3RMSNorm``.
  The latter normalizes scalar, vector and rank-two fields separately.
* ``mp.ops.gaussian`` computes overlap and shell features from covariances.
* ``mp.ops.cartesian_messages`` builds pair invariants, updates polar edge
  memory and reduces scalar-weighted Cartesian moments.

Use the default PyTorch operations for training with force losses. With
frozen weights and FP32 CUDA tensors, pass ``triton=True`` to ``FrozenCSR``
to enable local kernels for a single coordinate derivative. The model
chooses the grouping of projection weights and how to evolve the sites.
None of these operators imports the upstream model.

In the TUCIP preset, ``models/tucip/kernels.py`` connects these operations
to the learned projections. The order of feature banks, the coupling of
the seven state fields and the energy readouts belong to the preset.
Reusing one operator in another network does not require adopting this
state layout.
