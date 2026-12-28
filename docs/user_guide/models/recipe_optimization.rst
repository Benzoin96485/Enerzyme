Fusion, calibration and equivalent graphs
=========================================

Start with :doc:`recipe_inspection` for a small example. The sections below
describe when two expressions are interchangeable, how to measure their
cost and when a saved decision applies to a different neighbor list.

Spherical edge fusion
---------------------

The :ref:`frame maps <eq-rotation>` act on components while the
:ref:`head weights <eq-heads>` multiply entire channel groups.
Linearity of the return map :math:`I_e` gives the fused reduction

.. math::

   \Delta X_{i,a,c}=\sum_{e\to i}\sum_b
   (I_e)_{ab}\,\alpha_{e,h(c)}\,V_{e,b,c}.

The compiler can accumulate directly into the node rows if no other
operation needs the weighted edge values.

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
   python -m scripts.benchmarks.compiler.bench_recipe "$spec" --edge-fusion --device cpu --dtype float64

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

   enerzyme calibrate --recipe "$spec" --device cpu \
       --hcg-frame 0 --holdout 3 6 --mode train --expected-calls 10000 \
       --repeats 6 --replay --out local.json

The CLI initializes weights with seed 241 by default. Pass
``--checkpoint trained.pt`` to measure a fitted model. A standalone recipe
uses the default layer stack. A Modelhub file supplies its own layers.
Both ``calibrate`` and ``diagnose`` ignore the previous ``fuse_layers`` plan
when building a fresh baseline with ``--recipe`` or ``--config``. For
``calibrate --test-frames`` the independent comparison also times
a requested static plan (``fuse_layers: true``) at the chosen precision.
To assess predictions with an existing policy mapping, run
``enerzyme assess`` on that YAML.
For a model already loaded in Python, use
``calibrate_layers(model, batch, max_variants=24)``.

One decision covers the complete recipe, including eligible grouped
RBF projections across blocks. The policy uses the search limit recorded
in the profile. What happens when no measured candidate qualifies?

* With ``keep_recipe: true`` in the profile, the model keeps its installed
  block code. Grouping projections across blocks still requires evidence.
  Calibration sets this flag for a recipe search when the YAML requests
  ``fuse_layers: true``. In Python pass ``keep_recipe=True`` to
  ``calibrate_layers``.
* Without that flag, the unselected plan runs the original expressions
  with the shared radial cache and backend settings.

The ``replay`` section
measures the calibration geometry. The ``holdout`` section reports decisions
on separate frames. Changing the edge or triplet count of even one block
can trigger fallback.

How much search is worth paying for?
-------------------------------------

Three settings answer different questions. ``--max-variants`` limits
the number of alternative graphs. ``--expected-calls`` sets the number
of repeated calls over which each kernel can recover its startup cost.
To limit the time spent finding kernels as well, give a fraction of
the projected unoptimized workload.

.. code-block:: bash

   enerzyme calibrate --only schnet --block-backend recipe --algebra \
       --mode train --atoms 32 --repeats 8 --max-variants 8 \
       --expected-calls 500 --search-fraction 0.1 --out limited.json

The soft limit here is the cost of 50 ordinary training steps. See
:doc:`../operations/performance` for the stopping rule and a check of
whether **all** calibration costs pay back on separate examples.

When deterministic algorithms are required, a kernel that always
declines that mode no longer consumes a graph slot. A CUDA program
with external row weights and higher angular degrees can therefore
try a polynomial contraction with just one slot. The live checks on
device, dtype, graph, workspace and numerical agreement still apply.
Use the same execution settings to build and replay the profile.

For one small example, a SchNet training workload used four sets
of MD17 aspirin frames on a single Xeon Platinum 8260 thread with
PyTorch 2.5.1 and 2.13.0. At 500 planned steps, the first candidate
fit a 10% allowance in all eight runs. The search actually consumed
10.85–11.38% of the projected work including controls and confirmation.
Independent test timings put the break-even point at 279–304 steps.
A search over all eight candidates took 1,410–1,577 steps to break
even. This is an example of a short horizon. Re-estimate on the
target workload, especially after changing the batch size.

When the last edge disappears
-------------------------------

For force training on changing neighbor lists, use ordinary
``torch.compile(model)`` if you use TorchDynamo. It can specialize
outside the coordinate derivative. Suppose one step in an AdamW
run has no active short-range pairs. A parameter used only by
messages then has ``grad=None`` in the original program. A zero tensor
in its place would allow weight decay or old momentum to move that
parameter even with identical energies and forces.

A single ``fullgraph=True`` training graph cannot in general switch
between those gradient structures. For short-range recipes with a
standard distance and range prefix, joint full-graph training
requires at least one selected edge. Switch to ordinary compilation
if a batch can be empty. An explicit check inside the neighbor
selection keeps this guard active even with backends that discard
standalone shape assertions. The check covers only the primary
short-range list. Additional filters or
triplet paths may empty independently. Include those cases in your
training checks, including which parameters received a gradient.

.. _recipe-neighbor-replay:

Reusing a profile across neighbor lists
----------------------------------------

A molecular dynamics trajectory usually keeps the number of atoms
constant while the number of neighbors changes. A rewrite confined to
atom rows can still be useful when the edge count differs. Try this
with the named GRACE preset and its usual parameters.

.. code-block:: bash

   enerzyme calibrate --only grace --block-backend recipe \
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

The typed source and the execution plan answer different questions.
``explain_rewrites`` lists changes to the source graph. A lowered plan
also knows the device and the available tensor layouts. To see which
additional schedules will compete for measurements, inspect the plan
after placing the model on its target.

.. code-block:: python

   from enerzyme.certification import load_model
   from enerzyme.models.mp.fusion import plan_layers
   from enerzyme.models.mp.fusion_cost import FusionPolicy

   net = load_model("enerzyme/config/recipes/weighted_paths.yaml", init_seed=7)
   plan = plan_layers(net, policy=FusionPolicy(algebra=True, max_variants=8))
   for candidate in plan.recipe_search.describe()["candidates"]:
       print(candidate["operations"])

For example, a :ref:`channel product followed by a receiver sum
<cpu-receiver-contraction>` can add ``bmm_channel_products`` on CPU.
Schedules are considered before the remaining graph alternatives and
count towards the same ``max_variants``. Listing one guarantees neither
its eligibility for every input shape nor a speedup. Verification
compares observations under the specified error tolerance. It does
not prove floating-point equality.

With ``--algebra``, the default search order is ``coverage``. It tries
one rule across compatible sites before spending the remaining budget
on individual sites. For example, EquiformerV2 can try one SO(2)
contraction method in both convolutions of both layers in a single
trial. Each such graph must pass the numerical and timing checks as a
whole. A rule that helps in only one layer may need a larger budget.

To compare search orders on the same model, run the following commands.

.. code-block:: bash

   for order in breadth_first coverage; do
     enerzyme calibrate --only et --block-backend recipe \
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
   enerzyme calibrate --recipe "$spec" --atoms 64 --mode train \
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

   enerzyme calibrate --recipe enerzyme/config/recipe_spinconv.yaml \
       --atoms 32 --device cuda --mode train --algebra --workspace-mib 512 \
       --repeats 7 --expected-calls 256 --replay --out spin.json

Keep the budget appropriate to the machine. Small graphs can favor the
existing convolution. The same rewrites can be calibrated on the
bound model. For example, to include SpinConv's
initial edge gate and the gates in every interaction, run

.. code-block:: bash

   enerzyme calibrate --only spinconv --block-backend recipe \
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
   enerzyme calibrate --recipe "$spec" --atoms 32 --mode train \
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
   enerzyme calibrate --recipe "$spec" --atoms 32 --mode train \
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
       enerzyme calibrate --recipe "$spec" $flag --max-variants 64 \
           --atoms 24 --device cpu --dtype float64 --mode train --expected-calls 10000 \
           --repeats 6 --replay --out "$search.json"
   done
   python -m scripts.benchmarks.compiler.bench_recipe_algebra --pair graph.json algebra.json \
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

On PyTorch 2.5 a force derivative may need the discrete neighbor rows
before evaluating the differentiable part of the model. For example,
an exported HyFF block can use a shorter cutoff and a different order
for its per-element networks. The compiler prepares each distinct
strict cutoff on the root graph once per call, alongside the element
groups. Distances and their derivatives remain live. Routed subgraphs
use their own indices. A block pre-hook that could change the graph
uses the ordinary force path.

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
``test/recipes/test_recipe.py``. The current vocabulary covers fixed schedules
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

   python -m scripts.benchmarks.compiler.bench_recipe enerzyme/config/recipes/hybrid.yaml --width 128
   python -m scripts.benchmarks.compiler.bench_recipe enerzyme/config/recipes/hybrid.yaml --width 128 --device cuda --atoms 512 --degree 32
   python -m scripts.benchmarks.compiler.bench_recipe enerzyme/config/recipes/equivariant_attention.yaml --native-v3 --device cuda --dtype float32 --atoms 512 --degree 48 --reps 10

Add ``--edge-fusion`` to compare against the previously optimized plan.
With ``--native-ops`` both models retain their native V3 layers and the
candidate enables grid and edge fusion. In this mode ``--edge-fusion``
also enables the grid product in the baseline. The optional
``--cartesian`` flag only changes the candidate.
``--hcg-frame`` selects a 545-atom geometry from the HcgC fixture.
The neighbor list is constructed outside the timed calls.

.. code-block:: bash

   spec=enerzyme/config/recipes/equivariant_attention.yaml
   python -m scripts.benchmarks.compiler.bench_recipe "$spec" --native-v3 --edge-fusion --device cuda --dtype float32 --atoms 512 --degree 48 --reps 10
   python -m scripts.benchmarks.compiler.bench_recipe "$spec" --native-ops --cartesian --device cuda --dtype float32 --hcg-frame 0 --reps 8
   python -m scripts.benchmarks.compiler.bench_recipe "$spec" --native-v2 --device cuda --dtype float32 --hcg-frame 0 --reps 8
