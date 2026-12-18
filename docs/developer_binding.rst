Binding existing models and reusing geometry
============================================

Extending fixed graph execution
-------------------------------

Start with :ref:`recipe-fixed-graph`. For a single functional FX block
that owns its parameters, call ``mp.recipe.freeze_block(block.fn, graph)``.
The returned module takes the original arguments. Its ``fixed_ops``
attribute records the selected operations. Freeze only uninstrumented
evaluation code with immutable inputs and no side effects.

* Expose ordinary matrix projections as ``nn.Linear`` calls. The FX pass
  groups reads of one definition with compatible device, dtype and
  input width. A chain of groups reads the newly produced slices.
  The algebra search records live parameter paths on the checked program
  so the same grouping can run during training. A bound activation,
  an existing radial cache or a distinct input can prevent a match.
* Emit ``sparse_head_dot``, ``sparse_weighted_sum`` or ``scatter_sum``
  from the standard graph operators. A dot of two endpoint gathers
  multiplied together and a full-width edge filter also qualifies.
  The pass keeps any gathers used by other branches. The backward of a
  weighted sum uses the same edge dot and a sum on the reverse graph.
* For a distinct graph domain, extend ``mp.recipe.fixed.FixedLowering``
  and bind its fields to that domain. Emit an optimized call only when
  the actual input definitions prove its assumptions. Returning
  ``None`` keeps the ordinary operation. For example, the Cartesian sum
  needs a harmonic of the same direction and sender-side values. The
  live graph can contain a second attention branch or a new residual.
  Only unused values disappear after all consumers have been emitted.

Exercise rewiring and the coordinate derivative with
:file:`test/test_fixed_recipe.py`, :file:`test/test_graph_primitives.py`
and :file:`test/test_recipe_tucip.py`. Check the force-loss backward
of live projections with :file:`test/test_recipe_algebra.py`.

To check the independent site recipe and its force-loss gradients, run

.. code-block:: shell

   python -m scripts.check_compiled_forces recipe --recipe-config enerzyme/config/recipes/mobile_sites.yaml --mode training --require-projection --dtype float64

The snapshot in :file:`test/fixtures/validation/recipe_migration.json`
covers 67 examples of the 64 presets available before TUCIP. The ``unbound`` and ``missing`` lists are both empty.
The former checks for a live preset binding and the latter for a shipped
example. For each comparison below at least one example must satisfy
every condition in that comparison.

* 43 of 64 presets have equal total parameter counts. 37 have the same
  multiset of tensor shapes and trainability flags across the whole stack.
  Restricting the comparison to the registered block lists gives 15 matches.
* Seven with matching parameter shapes also match pre- and post-layer
  types and field mappings, Core
  input and output fields, feature specification and graph requirements.
  These are CACE, EFA, M3GNet, NewtonNet, So3krates, SO3LR and SO3LR-EFA.
  This screen does not compare activation functions or prove equality of
  the computations. In particular, the comparison ignores initialization.
* None of the independent recipe examples match all native checkpoint
  keys and shapes. A different grouping can represent the same model.
  PaiNN stores all untied filters in a single projection in its embedding.

The opt-in ``block_backend: recipe`` path in ``mp.recipe.bind`` lowers
a checked interaction template against the preset's existing modules.
The native schedule determines depth and sharing. Each FX graph takes
its owner as an argument and reads the current submodules by path.
Missing and unused bindings fail at construction. This leaves the
original initialization, optimizer ordering and checkpoint names intact.
The generated function has no parameters of its own. PaiNN consumes
the views produced by its embedding. NewtonNet keeps normalization steps
as independent entries in the schedule. The SchNet and NewtonNet blocks
read the same optional grouped projection cache as their native versions.
The original code remains available for hooks on a parent module.

Use ``python -m scripts.check_compiled_forces painn --block-backend recipe``
to compare a compiled bound model directly with native eager execution.
``test/test_recipe_binding.py`` also checks parameter replacement, Adam
continuation, layer fusion, isolated atoms and strict loads in both
directions. The two NewtonNet variants use different templates and share
their native embedding and head conventions.

The 64 defaults in the migration probe support strict checkpoint loads
in both directions with ``block_backend: recipe``. The CPU probe checks
energy, forces, parameter gradients and gradient participation in FP32
and FP64. The 65th preset, TUCIP, has separate coverage in
:file:`test/test_recipe_tucip.py`. Its named binding and shipped cloud
recipe both load the native checkpoint strictly and compare energy,
forces and force-loss gradients in FP64.

The migration report also distinguishes the bound rewrite search from
the independent YAML examples. ``without_rewrite_search`` lists adapters
with a fixed lowering. ``without_rewrite_candidate`` lists searchable
programs for which the search found no alternate execution. Each
``bound.rewrite_search`` records the operations encountered and whether
the algebra search reached its limit of 128 variants. These counts
describe the actual program after cutting the native embedding and head
boundaries. All 64 defaults in that report have at least one candidate. Twelve hit the
limit. Use calibration on the target device before enabling an alternative.

Multiple calls per interaction
------------------------------

``register_stage`` in ``mp/recipe/bind.py`` records a checked source block,
its input and output boundary, native parameter paths and the module and
attribute that own the call. Use ``install_stages`` to lower a repeated
fragment once and install the static graph at each owner. At search time
``stage_programs`` rebuilds the unoptimized slices. The ordered descriptors
enter the profile signature. Every call looks up its alternate graph only
in the current graph context. No profile can replace a module or its weights.

* SO3krates and SO3LR share the local stage. EFA and SO3LR-EFA also
  register each active nonlocal call on the same block. An atom-only
  call has zero edge and triplet rows in the workspace calculation.
* ALIGNN resolves the inner convolution on each wrapper. CHGNet, M3GNet
  and MatterSim keep a separate call for graphs with no angles. Their
  workload keys use the same cached geometry as the live embedding.
  The selector merges candidates with identical code on the active path.
* DimeNet and DimeNet++ register the initializer, each path update and
  only the taps consumed by the head. CACE registers the initial density
  even with zero message steps. PaiNN consumes the native filter views.
  NewtonNet keeps normalization outside the interaction schedule used
  for lowering. SchNet preserves its specialized MD path.
* The optional ``partial_group`` flag lets a rule offer one additional
  prefix covering half the eligible blocks, rounded down. Repeated calls
  to the same block always use one graph. This keeps the number of
  bilinear schedules bounded while giving a smaller workspace option.

See :ref:`recipe-bound-search` for a runnable example and
:file:`test/fixtures/validation/recipe_stage_search.json` for the CPU and
V100 probes. The earlier :file:`test/fixtures/validation/recipe_extended_binding.json`
records coverage before these 14 bindings acquired search.

Use ``--build-params`` with ``check_compiled_forces`` to change settings
shared by the embedding, Core and readout. Both stacks receive the same
values. Keep the backend selection separate. For example, run

.. code-block:: shell

   python -m scripts.check_compiled_forces hyff --block-backend recipe \
       --build-params '{"preset":"largo","dim_embedding":11,"max_Za":12,"num_rbf":7,"cutoff_sr":8.0,"tensor_channels":4,"edge_channels":3,"mlp_hidden":9,"radial_hidden":15,"ffn_channels":6}' \
       --probe-charge-spin --mode training --dtype float64 --atol 1e-8 --rtol 1e-8

Borrowed geometry and attention
-------------------------------

* CAMP preserves the ordered Cartesian powers through rewrite matching.
  For a rank-a input and rank-b output, ``dyad_sum`` can reuse both
  powers when they are defined earlier on the same displacement.
  Binding then substitutes the powers from the native embedding.
  Hyper moments reuse identical partial contractions across output ranks.
* FACTO keeps its isolated scalar update and reuses the radial filters
  and normalized harmonics. Geodite specializes the angular degrees,
  rejection terms, attention dropout and edge updates. Its CPU attention
  score uses one batched dot product per head during compilation.
* AlphaNet binds rotary phases and indexed slices of the live temporal
  kernels. PENNe evaluates the exported pointwise expert paths on their
  assigned rows and restores the original edge order. The algebra rule
  ``incidence_sum`` recognizes subtraction of two private sums of the
  same scalar edge field at opposite endpoints. It adds and subtracts
  into one node buffer in the order specified by the subtraction.
  No reverse edge is required. In a 12-atom FP64 CPU training trial,
  calibration retained both original sums in all four PENNe blocks.
  It selected ``dyad_sum`` for two CAMP blocks on that workload. With
  32 atoms and 12 repeats, CAMP again selected the CPU rewrite, while
  the V100 retained the reference. PENNe retained both endpoint sums
  on both devices. Its V100 replay used a separate Drude pair rule.
* Equiformer can include its degree embedding in the search. The original
  Equiformer and both SO(2) variants use ``graph_drop_path`` for stochastic
  depth. Attention and feed-forward branches each draw one mask per
  structure. Passing the structure counts in ``N`` avoids a device read in
  the force graph and includes empty structures in the random draw.
  The fixture's ``stochastic_depth`` probes set ``drop_path_rate`` to
  0.35 and match random draws on CPU and CUDA in FP64.
  EquFlashV2 can factor a scalar channelwise tensor product into ``scalar_tp_sum``
  when each output degree occurs once in order. GemNet-Q uses
  ``head_mul`` on the bridge to apply one weight per angular order.
  GemNet-OC retains gradient absence for empty auxiliary graphs.

The force probes in :file:`test/fixtures/validation/recipe_extended_binding.json`
cover the ten presets above on CPU and CUDA in both precisions. Each
training probe checks the gradients of an energy and force loss, including
which weights have no gradient. Inference checks two more derivatives of
the returned energy. Of 80 cases, 73 captured projections with Inductor
and two with AOTAutograd and eager kernels. Five used native derivatives,
including CPU FP32 AlphaNet training and all four default Equiformer
training cases. The fixture records these paths separately.

* In CUDA FP32 training, AlphaNet and PENNe use ``aot_eager``. Under
  unrestricted Inductor, the force loss changed readout gradients in
  PENNe and mixed derivatives in AlphaNet. For AlphaNet, use
  ``--match-rng --deterministic`` to separate the compiler error from
  variation already present in repeated native CUDA reductions.
* With ``--e3nn-codegen fx``, Equiformer can trace the force loss. The
  training wrapper recognizes an independent charge affine followed by
  charge conservation, dipole, energy reduction and force layers. It
  leaves the energy affine in the coordinate VJP and evaluates the
  charge branch on the same readout afterward. This keeps the two
  charge-only gradients absent unless the loss uses those outputs.
  Hooks, field remapping or extra energy terms prevent the split.
  Use ``--backend aot_eager`` for the CPU FX check.
* The separate HyFF checks use reduced widths, net charges of +1 and
  -1 and nonzero spins. The fixture includes each variant's pipeline
  parameters. Bound Flash models limit ``cpp.max_horizontal_fusion_size``
  and ``max_fusion_size`` to one during CPU force training and inference.
  Largo applies these limits only in CPU force training. Unrestricted
  fusion changed mol-Flash energies and Largo force derivatives in both
  precisions.

Run the CUDA FX probe or recalibrate the two reductions with

.. code-block:: shell

   python -m scripts.check_compiled_forces equiformer --block-backend recipe \
       --e3nn-codegen fx --device cuda --mode training --require-projection
   python -m scripts.calibrate_layers --only penne camp --block-backend recipe \
       --algebra --mode train --dtype float64 --device cpu --atoms 12 \
       --repeats 6 --expected-calls 1000 --replay --max-variants 8 --out calibration.json

Neighborhood embeddings, triplets and Cartesian shells
------------------------------------------------------

AllScAIP and SpinConv register an optional ``embedding_program`` alongside
their interaction programs. Its ``embedding_ports`` describe inputs and
outputs on the live embedding. The execution plan can select a rewrite
there and in an interaction in one search. It resolves every learned
map on the owning module. This keeps the parameter order, optimizer
state and embedding, interaction and readout boundaries intact.

* AllScAIP prepares neighbor indices once. The geometry layer supplies
  both slot orderings, the radial features and the angular basis. The
  invariant path uses a traceable tensor product. Check the captured
  projections as well as the numerical errors. A scripted product can
  cause the coordinate derivative to fall back to native execution.
* SpinConv counts the edges retained by the symmetric neighbor cap.
  The three-layer example has seven places to factor species gates,
  including the initial edge embedding. A separate rewrite uses FFTs
  on the periodic longitude axis.
* DPA3 reads switches and the initial bond from ``DPA3Radial``.
  ``endpoint_concat`` can pack a shared concatenation for several
  projections. ``triplet_projection`` partitions the columns of a
  linear map, sums terms that use the same triplet leg before gathering,
  and adds the bias once. The selector accounts for the number of
  triplets inside the angular cutoff. Sequential updates must read the
  new angle when projecting back to edges.
* HyFF prepares a compact element index once for its Cartesian shells.
  Preserve the order of ``atomic_numbers`` when binding expert weights.
  Presto, Vivace and Moderato use these shells directly. Andante and Largo
  add the field update. The two Flash variants use coordination and
  graph-level attention. The two Pro variants share polar rotations and
  Lebedev quadrature, with ``zonal_inverse`` and ``rotated_sum`` candidates.

:file:`test/fixtures/validation/recipe_neighborhood_binding.json` records
the native checkpoint checks and Inductor comparisons. The four named
presets, sequential DPA3 and invariant AllScAIP use native eager
references. The four standalone examples and the independent
``pair_response`` and ``slot_invariants`` examples use their own eager
references. Training compares energy, forces and parameter gradients
of a joint loss. Inference differentiates the returned energy twice.
Each of the 96 FP32 and FP64 probes captured one Inductor graph
containing learned operations on its target device.

Check the returned force separately from a subsequent backward through
the returned energy. For one-layer AllScAIP with invariant input on
CUDA, the unguarded FP32 joint graph gave a force error of 0.09045
even though a fresh coordinate gradient agreed within 5e-8. The native,
bound and exported graphs all exhibited the problem. The shared BiKNN
setup requests ``force_pointwise_cat=True`` during CUDA FP32 inference
with invariant input. This leaves training, CPU, FP64 and the default
directional embedding unchanged.

The following ratios compare split with joint FP32 force inference
using the same binding and two 16-atom molecules. Each cell gives the
median of 12 alternating pairs after four warmups. Joint inference
captured one graph in each case. Split AllScAIP reached the Dynamo
recompilation limit on both devices, so its timings include fallback
costs. The measurements apply to these shapes and devices.

.. list-table::
   :header-rows: 1

   * - Model
     - Split graphs
     - Xeon
     - V100
   * - DPA3
     - 20
     - 1.27
     - 1.39
   * - AllScAIP
     - 24
     - 1.18
     - 1.82
   * - SpinConv
     - 23
     - 1.38
     - 1.41
   * - HyFF
     - 20
     - 1.87
     - 1.87

The separate FP32 training search verified eight candidates per device
against FP64 on a 16-atom batch with a 128 MiB workspace budget.
CPU replay selected FFTs in the three SpinConv layers and took
532.58 ms versus 987.96 ms. That candidate needs an estimated 69.1 MiB,
above the default 32 MiB budget. On eight atoms the combined FFT and
gate rewrite fit in 28.8 MiB and took 184.99 ms versus 292.99 ms on
CPU. The V100 replays kept the original programs at both sizes. Run
calibration on the intended device and batch before selecting a policy.

Local environments, product ladders and orbital updates
-------------------------------------------------------

The layers of a preset can have different inputs and output widths. A
binding can name a single checked ``interaction_program`` and list each
layer's input and output fields in ``interaction_ports``. Export keeps
the complete dataflow in one program. Lowering extracts the part between
each pair of ports and resolves the weights against the owning layer.
The search uses the actual schedule and can compare combinations of
rewrites across these boundaries. Keep any live sibling of a supplied
multi-output value available when cutting the graph.

* Allegro carries a growing list of scalar features across products.
  Pair embedding stays before the interactions. The last tensor product
  can drop every channel except even scalars. GRACE consumes separate
  radial slices for its layers and sends a degree-dependent indicator
  to the next layer. The CG ladder can pass its outputs by degree,
  avoiding a concatenation and immediate split. Both bindings read the
  current neighbor normalization from the embedding.
* LEFTNet uses the batch lengths in ``N`` to size the centering reduction
  without reading a scalar from the device. Its local frame and radial
  cache are shared across updates.
* REANN reuses one filter bank. EquiREANN indexes a bank at each step
  and updates both the coefficients and the orbital messages. Set
  ``elemental: true`` to bind a pointwise ``species_mlp`` to the original
  networks. The executor prepares the element groups once per batch,
  keeps atom order within each group and skips absent elements. This
  preserves dropout order and leaves unused parameter gradients unset.

:file:`test/fixtures/validation/recipe_local_binding.json` records 114
Inductor comparisons. Each of the five named bindings uses native eager
execution as its reference. The matching independent YAML examples use
their own eager models. The independent ``species_feedback`` example
checks a second neighbor exchange with element-specific scalars and
vectors. Additional runs cover a two-layer GRACE model,
both orbital models with element-specific networks and an explicit joint
CPU inference pass for GRACE. FP32 and FP64 training compare the gradients
of a combined energy and force loss. Inference differentiates the returned
energy twice. The probes activate initially zero orbital matrices to
exercise the update paths. All 56 training probes and 54 joint inference
probes recorded a single graph. The four split CPU inference probes
for GRACE each recorded ten graphs.

The 16-atom training search verified 35 candidates on each device against
FP64, including all 31 nonempty combinations for LEFTNet. CPU replay
selected the radial projection and vector reductions in layers 1 and 3
of LEFTNet (zero-based), taking 182.47 ms versus 191.86 ms. On a V100,
EquiREANN selected the two power density contractions and took 18.46 ms
versus 20.04 ms. The other replays kept the reference programs.

The table gives the median ratio of split to joint energy and force
inference times for the same bound model. Values above one favor the
joint path. Each cell uses 12 alternating FP32 pairs after four warmups.
Column sizes give the atom counts of two molecules.

.. list-table::
   :header-rows: 1

   * - Model
     - Xeon, 16 + 16
     - Xeon, 48 + 16
     - V100, 16 + 16
   * - Allegro
     - 1.45
     - 1.30
     - 1.55
   * - GRACE
     - 0.98
     - 0.93
     - 1.32
   * - LEFTNet
     - 2.21
     - 2.27
     - 1.32
   * - REANN
     - 1.38
     - 1.36
     - 1.54
   * - EquiREANN
     - 1.27
     - 1.30
     - 1.49

The joint path recorded one graph per model, down from ten or eleven.
The split Allegro runs reached Dynamo's recompilation limit, so their
timings include fallback overhead. For LEFTNet the extra peak allocation
above the resident CUDA models and caches rose from 46.80 to 73.05 MiB.
GRACE keeps split CPU inference by default. Repeat the benchmark on the
target device with representative sizes before selecting a policy.

Residual stacks and packed moments
----------------------------------

PhysNet, SpookyNet and xPaiNN borrow the original parameters in their
interaction graphs. The layer plan can project their radial filters
together. The search uses the number of rows in each projection weight
to account for the workspace of both ``DenseLayer`` and ``nn.Linear``.
The embedding and physical corrections remain in the preset layer stack.

* PhysNet and DimeNet share the code that binds an affine map and its
  activation to a native dense layer. The PhysNet export also reuses
  the pre-activation parameters at the update. Check every tap, charge,
  energy, dipole, regularizer and parameter gradient against a model with
  active filter and readout matrices. Their default zero initialization
  can hide a disconnected radial path.
* SpookyNet shares the geometry of its p and d orbitals across the local
  branches. Its nonlocal branch can use Performer or the EFA projection
  and frequency options from the spherical bindings. The migration probe
  checks all three projection gradients per EFA layer. Loading weights
  into a model already in evaluation mode refreshes the nuclear table
  after the electronic configuration projection has loaded.
* xPaiNN passes the current features as the initial value of each
  ``index_add_receiver`` reduction. This preserves the native order of
  floating-point additions. A rotation and reduction rewrite must retain
  that initial value or skip the match. The default and layer-normalized
  interactions support coordinate VJPs. Batch normalization updates running
  statistics, so force training uses native derivatives for those blocks.

The probes in :file:`test/fixtures/validation/recipe_physnet_spookynet_xpainn_binding.json`
compare the native eager model with the bound Inductor model and test
standalone compilation separately. FP32 and FP64 training compare all
participating gradients of a joint energy and force loss. Inference
differentiates the returned energy twice to check that the graph survives
force evaluation. The calibration experiment covers 16 atoms and up to
12 interaction variants per architecture. All 25 CPU and 26 GPU candidates
passed verification against the FP64 reference. Only the CPU PhysNet run
selected grouped radial projections for replay. The search hit the cap
for PhysNet and SpookyNet.

The inference benchmark alternates split and joint coordinate derivatives
with the same bound weights. It reports the median of 12 paired FP32
latency ratios after four warmups. PhysNet and SpookyNet each went from
ten recorded graphs to one. Their split paths reached the Dynamo
recompilation limit. The ratios include the effect of that fallback.
On a single Xeon thread the ratios were 2.36 and 1.61 for two 16-atom
molecules, and 2.73 and 1.49 for a batch of 48 and 16 atoms. On a V100
the two 16-atom molecules gave 1.69 and 1.94. xPaiNN went from seven
graphs to one on CPU, but the ratio changed from 1.06 to 0.98 as the
batch grew. On the V100 the 32-atom xPaiNN batch gave a ratio of 1.26.
Its peak allocation above the resident model and compiler cache increased
from 18.2 to 19.0 MiB. The joint path keeps the graph intact without using
a device-specific size threshold. Benchmark the intended workload before
assuming a latency gain.

.. code-block:: shell

   python -m scripts.audit_recipe_migration physnet spookynet xpainn \
       --probe-device cpu --probe-device cuda --deterministic --out three.json
   python -m scripts.check_compiled_forces spookynet --block-backend recipe \
       --core-params '{"use_efa":true,"efa_lebedev_num":50,"use_irreps":false}' \
       --activate-zero-matrices 0.04 --probe-charge-spin --require-projection \
       --device cpu --dtype float64 --atol 1e-8 --rtol 1e-8
   python -m scripts.bench_recipe_binding physnet --cpu-inference recipe \
       --sizes 16 16 --warmup 4 --repeats 12
