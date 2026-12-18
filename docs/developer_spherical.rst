Spherical and tensor-product binding checks
===========================================

E2Former bindings
-----------------

Five of the checkpoint-compatible presets belong to the E2Former family.
``bind_e2former`` builds bounded atom and fragment programs. The QK path
exposes the bilinear features, head dot product, radial modulation and
normalization. In the directional path, a two-output ``so3_linear`` owns
one projection for both endpoint domains. A broadcast ``degree_dot``
then contracts each degree with the bond harmonics. ``bind_e2roles``
specializes the high and low routes of V3 from the live module widths.

The bound modules keep the original state dictionary. Each FX interaction
accepts the weight owner as an argument and stores no parameters or buffers.
The embedding and head bindings describe their standalone equivalents.
``TopKRequest`` and ``BankTopology`` prepare the discrete rows outside
the coordinate VJP. The LSR graph can add fragment membership to the
same cache. Distances, centers, frames, radial features and cutoffs are
computed from the live coordinates.

The force tests check all participating parameters. On the named LSR
probe, the unguarded CPU Inductor graph passed energy and force tolerances
but missed 190 FP32 and 295 FP64 gradients. Use ``aot_eager`` for these
two training graphs. In V2, pointwise concatenation restored 87 gradients
in CUDA FP32 training. Equal-width V3 needs no concatenation override.
The device and precision controls apply only to force graphs.

See :file:`test/fixtures/validation/recipe_e2former_binding.json` for
the force comparisons and calibration results. Run, for example,

.. code-block:: bash

   python -m scripts.audit_recipe_migration e2former e2former_lsr e2former_v2 \
       e2former_v3 e2former_v3_flash --probe-device cpu --probe-device cuda \
       --deterministic --out e2former.json
   python -m scripts.check_compiled_forces e2former_lsr --block-backend recipe \
       --e3nn-codegen fx --mode training --dtype float64 --device cpu --require-projection
   python -m scripts.check_compiled_forces e2former_v2 --block-backend recipe \
       --e3nn-codegen fx --mode training --dtype float32 --device cuda \
       --atol 5e-4 --rtol 5e-4 --require-projection

Four presets use ``mp.recipe.bind_spherical``.
So3krates, SO3LR, EFA and SO3LR-EFA share a Core factory. The builder
passes the registry name through to the trainer so the plan identifies
the requested preset. The adapter specializes the local and nonlocal
templates in :file:`enerzyme/config/recipe_efa.yaml` and checks the
expanded schedule. Each local program reads the preset's head matrices,
degree buffers and radial projections. An optional EFA program reads
the live grid and frequencies, including changes made by a checkpoint.
It uses the input feature precision for the grid under autocast.

The EFA output projection starts at zero, which can hide errors in all
three attention projections. The migration probe perturbs the zero
matrices and verifies nonzero gradients in every EFA projection.
SO3LR probes include two systems with opposite charges and nonzero spin.
Run the following checks to reproduce the device and compiler comparisons
in :file:`test/fixtures/validation/recipe_spherical_binding.json`.

.. code-block:: bash

   python -m scripts.audit_recipe_migration so3krates so3lr efa so3lr_efa \
       --probe-device cpu --probe-device cuda --out pair.json
   python -m scripts.check_compiled_forces so3lr_efa --block-backend recipe \
       --activate-zero-matrices 0.04 --probe-charge-spin --require-projection \
       --mode training --dtype float32 --atol 5e-4 --rtol 5e-4

For CPU Inductor force inference, the spherical presets and independent
recipes with ``sphc`` and ``head_linear`` use the joint coordinate VJP.
The discrete radius selection stays outside the differentiable graph.
The two feature streams, optional EFA updates, energy terms and force
calculation can then share one trace. The caller can still differentiate
the returned energy more than once. CUDA uses its existing inference path.

To measure the cost of changing the block backend, run the first command
below. It applies ``compile_layers`` to both models. The second command
keeps the block backend fixed and compares split and joint CPU Inductor
inference. Use ``--cpu-inference native`` to check the same optimization
with native blocks. Each command checks energies and forces against
native eager results, warms up both models and alternates execution order.
Times exclude compilation. Use a fresh process per input shape.

.. code-block:: bash

   OMP_NUM_THREADS=1 python -m scripts.bench_recipe_binding so3lr_efa --sizes 16 16
   OMP_NUM_THREADS=1 python -m scripts.bench_recipe_binding so3lr_efa \
       --cpu-inference recipe --sizes 64 64 64 64 --out timing.json

CACE, M3GNet and MatterSim use ``mp.recipe.optimize.subprogram`` to follow data
dependencies backwards from specific outputs of a checked program.
A supplied input stops the traversal at an existing feature or a cached
tensor. Each extracted graph resolves its module paths against the
original embedding or message block at execution time. The trainer
records the two sets of paths in ``embedding_bindings`` and ``bindings``.

* CACE splits the initial density from the updates and preserves the
  shared mixer and symmetrizer. Each update returns the new density
  and its invariants. The native head concatenates all invariant taps.
  Direct Core calls can supply distances and cutoff weights separately
  from edge vectors. Empty graphs keep the original zero-density path.
* M3GNet binds the initializer, the triplet and pair updates, and the
  grouped radial projections. A second graph, ``pair_fn``, takes a zero
  three-body aggregate when there are edges but no triplets. The
  projection into the angular basis then has no gradient, as in the
  original block. The triplet window product is reused across blocks.
  Dropout still runs on edges first and then on nodes.
* MatterSim reuses the material programs and binds a separate Graphormer
  program to each attention layer. The schedule interleaves the two
  families while parameter registration keeps the original order.
  ``attention_blocks`` gives the indices in the native module list.
  ``attention_bindings`` identifies the original projections, norms and
  feed-forward layers. The Gaussian projection reads the
  ``graphormer_rbf`` cache entry through the ``radial_sources`` mapping.
  The initial graph reuses the attention window for centrality. Empty
  graphs keep the native normalization and feed-forward path.
  In the exported program, only the material dropout operations use
  ``skip_empty``. The attention operations still draw both masks.
  ``mp.nn.drop.NativeDropout`` preserves the final bond draw during
  compiled training even when the head consumes only node features.
  Omitting this draw shifts the masks for the node update and all
  subsequent attention layers.

All three presets use joint force inference under CPU and CUDA Inductor.
Independent recipes using density invariants with shell mixing or a
zonal triplet basis also use this route. The CACE CPU vectorization
guard stays in effect. The switch is independent of the block backend.
To compare the two derivative paths on the same device, run
``check_compiled_forces`` with ``--inference-path split`` and then
``--inference-path joint``. Omit the flag to test the preset default.

The compiler probes record ``compile_attempts`` separately from
``graphs``. A backend request to restart tracing increments the former.
Only a successful backend return contributes to the graph count.
See :file:`test/fixtures/validation/recipe_multibody_binding.json` for
the paired measurements and :file:`test/test_recipe_multibody_binding.py`
for checkpoint, gradient and topology checks.

.. code-block:: bash

   python -m scripts.audit_recipe_migration cace m3gnet --probe-device cpu --probe-device cuda
   python -m scripts.check_compiled_forces cace --block-backend recipe \
       --mode inference --dtype float64 --atol 1e-8 --rtol 1e-8 --require-projection
   OMP_NUM_THREADS=1 python -m scripts.bench_recipe_binding m3gnet \
       --cpu-inference recipe --sizes 48 48 --repeats 12
   OMP_NUM_THREADS=1 python -m scripts.bench_recipe_binding cace \
       --device cuda --cuda-inference native --sizes 256 256 --repeats 16

In the FP32 measurements, joint inference reduced CACE from ten
compiled graphs to one and M3GNet from eighteen to one. The CPU
confirmation used 32 and 96 atoms and yielded 1.16–1.44× speedups.
Tests on a V100 also included 512 atoms and yielded 1.10–1.54×
speedups across all three sizes. These ratios compare derivative
paths at fixed weights and block backend. Changing only the block
backend had a much smaller effect in the separate ``compile_layers``
measurements. Repeat the paired benchmark for other hardware and
input sizes.

The corresponding MatterSim measurements are in
:file:`test/fixtures/validation/recipe_mattersim_binding.json`.
At 32 and 96 atoms the bound preset used 19 graphs for split inference
and one graph for joint inference. The measured speedups were
1.18–1.31× on one Xeon 8260 thread and 1.32–1.61× on a V100.
The joint path is also available to the native preset. With
``compile_layers`` on both models, switching to the bound program
yielded 1.00–1.03× on CPU and 1.05–1.16× on the V100 across the
training and inference samples. Only the GPU layer benchmark included
512 atoms. These are workload-specific observations.

.. code-block:: bash

   python -m scripts.audit_recipe_migration mattersim --probe-device cpu --probe-device cuda
   python -m scripts.check_compiled_forces mattersim --block-backend recipe \
       --mode training --device cpu --dtype float32 --atol 5e-4 --rtol 5e-4 --require-projection
   OMP_NUM_THREADS=1 python -m scripts.bench_recipe_binding mattersim \
       --device cuda --cuda-inference recipe --sizes 48 48 --repeats 12

MACE, MACE-Polar, BOTNet, NequIP, EquFlash, EQNorm and Nequix use
``mp.recipe.bind_irreps`` to specialize a sender gather, weighted tensor
product, receiver sum and linear projection. The generator reads each layer's e3nn layouts
and radial widths. The exported schema 2 program names one state slot
per distinct layout. For nonuniform BOTNet layers, ``irreps_embed`` fills
missing terms with zeros only for the stacked feature tap. The next
interaction still sees the unpadded features. The binding extracts the
live subprogram for each native block, so the preset allocates no extra
state tensors for these slots.

The original modules own the parameters and their hooks. MACE uses the
same contraction with species indices in eager execution and the dense
form in compiled force graphs. NequIP can reuse its grouped radial
projections. Its empty-graph path leaves the radial parameters unused.
When the input has a single even scalar term, ``scalar_tp_sum`` can
contract each degree directly into a receiver sum. Use
``explain_rewrites(model, algebra=True)`` to inspect candidates and
``compile_layers`` with a measured ``FusionPolicy`` to select a graph. The
candidate and reference borrow the same parameters. Instrumented
containers restore the original calls.

The binding records the live inputs and outputs of every block. EQNorm
cuts the graph after its species projection. The two inputs initially
share the projected tensor. Subsequent blocks take an equivariant state
and the previous scalar sum. Each block evaluates the tensor branch
before the scalar branch and returns both states. A degree normalizer
is computed once for the two branches. The sum uses a floor of one for
isolated atoms. Nequix preserves the unmerged path layout and blockwise
normalization. EquFlash reads the denominator directly from the preset
and keeps the streamed CUDA path for large frozen MD batches.

For a scalar input the angular product can use natural parity or the
SO(3) convention. The rewrite can commute a private ``irreps_scale``
through the product if there is one scalar per edge. This avoids
materializing a second copy of the expanded edge features. Separate
gates per multiplicity or an additional reader of the message prevent
this transformation.

MACE, BOTNet and NequIP default to joint compiled force inference with
traceable kernels. Preparing the discrete radius graph outside the
coordinate derivative reduced eleven Inductor graphs to one on the
default probe. Both FP32 and FP64 checks include two further coordinate
derivatives of the returned energy. Training checks every parameter
gradient, including whether it is absent. See
``test/fixtures/validation/recipe_irreps_binding.json`` for the device,
sizes, tolerances and timings.

For a synthetic 48-atom FP32 system, the median of 16 alternating
split-to-joint time ratios for MACE, BOTNet and NequIP was 1.10, 1.11
and 1.19 on a single Xeon thread and 1.44, 1.63 and 1.35 on a V100.
These measure the native preset's force inference path after warmup.
The NequIP CUDA run used 0.92 MiB more peak memory above the warmed
model. A separate force-training calibration on 48 atoms selected
none of the optional scalar product or radial projection rewrites.
Repeat both experiments on the target hardware and graph distribution.

Reproduce one comparison with

.. code-block:: bash

   OMP_NUM_THREADS=1 python -m scripts.bench_recipe_binding mace \
       --device cpu --cpu-inference native --sizes 48 --density 0.08 --seed 82 --repeats 16
   python -m scripts.check_compiled_forces nequip --block-backend recipe \
       --device cuda --mode inference --dtype float32 --atol 5e-4 --rtol 5e-4 --require-projection

Checking the SO(2) bindings
---------------------------

For eSCN, eSEN, EquiformerV2 and EquiformerV3, ``mp.recipe.so2_templates`` exports one
schema 2 program with the preset's actual widths, order cutoff and grid
resolutions. The embedding and final normalization remain in the template
for standalone execution. The named preset calls them once in their native
positions. ``mp.recipe.bind.interactions`` uses ``interaction_ports`` to extract the
interactions for both execution and rewrite search. The resulting FX
modules read the current weights, including parameters replaced during a
strict load. See :ref:`recipe-so2-bindings` for supported options.

The rotation for each degree and order cutoff is shared across layers.
In eSEN the embedding also computes one polynomial window for the seed and
all matching interactions. A grid can return coefficients stored as
``[coefficients, edges, channels]``. The SO(2) contractions accept this
layout and reshape each order separately. The packed variant budgets
for a copy of the two signs when only one degree remains.

.. code-block:: bash

   python -m scripts.audit_recipe_migration escn esen equiformer_v3 \
       --probe-device cpu --probe-device cuda --deterministic
   python -m scripts.check_compiled_forces equiformer_v3 --block-backend recipe \
       --device cuda --mode training --dtype float32 --atol 5e-4 --rtol 5e-4 --require-projection
   python -m scripts.calibrate_layers --only escn esen equiformer_v3 --block-backend recipe \
       --mode train --algebra --max-variants 12 --reference float64 --dtype float32 \
       --device cuda --repeats 8 --atoms 24 --expected-calls 1000 --replay --out policy.json

:file:`test/fixtures/validation/recipe_so2_binding.json` records the strict
load checks and 24 Inductor comparisons on a Xeon and a V100. Each compiled
run produced a single graph with learned operations. The CPU FP64 cases
needed two compiler attempts per graph. Force training checks
all parameter gradients. Inference checks two further energy gradients
with respect to positions.

On a separate 24-atom force-training batch the search covered all seven
eSCN candidates and the first twelve each for eSEN and EquiformerV3.
Only the CPU EquiformerV3 run selected a rewrite. It combined degree
modulation and rotation, head scoring, inverse rotation and reduction,
and endpoint projections in both layers. Replay took 363.60 ms compared
with 363.67 ms for the reference, too close to recommend changing defaults.
Seven EquiformerV3 candidates on the V100 exceeded the gradient limit of
``1e-4`` against FP64. The FP32 reference itself measured ``1.03e-4`` in
that run. Reduction order can change which candidates clear this limit.

The timing section compares the two preset backends with ``compile_layers``
on a 24-atom FP32 force inference workload. It excludes Inductor compilation
and the optional training rewrites. Across 16 alternating pairs, the median
native-to-bound ratios on CPU and CUDA were 1.10 and 1.09 for eSCN, 1.05
and 1.05 for eSEN, and 1.01 and 1.01 for EquiformerV3. Remeasure these
short runs with the intended model and batch distribution.

Binding attention, descriptors and cluster products
---------------------------------------------------

``mp.recipe.bind.bind_interactions`` checks each embedding, block and
head path and lowers the interaction between its declared ports. The
same adapter lowers every candidate in ``mp.recipe.execution``. This
keeps the parameter tree and the native schedule intact when a policy
changes the arithmetic. The full template remains available for training
as an independent program. See :ref:`recipe-so2-bindings` for the
supported preset options.

EquiformerV2 and V3 share the score and aggregation program. In V2 a
truncated inverse needs a scale per degree. The embedding prepares it at
the model precision before coordinate differentiation. The radial
projection can move ahead of species indexing when the projected tables
are smaller than the per-edge embeddings. DPA4 computes the radial
features before the focus stack. Its boundary projection has a separate
calibration record and can run alongside a local rotation rewrite.
DPA4C keeps the native normalization statistics after the raw descriptor.

TACE and TECE use the same correlation expansion on the atom features.
``irreps_square`` drops paths that vanish for identical operands.
``irreps_uuu`` couples the result to another copy of the original features.
The latter retains antisymmetric paths between independent operands.
The schema example :file:`enerzyme/config/recipes/cluster_correlation.yaml`
illustrates a third-order invariant. For learned density normalization the message
and density MLPs consume the same endpoint features. The ``density_normalize``
instruction reads the current slope and intercept of the interaction.
TACE and TECE keep their own edge updates and can use dual e3nn dispatch
for joint coordinate derivatives.

.. code-block:: bash

   python -m scripts.audit_recipe_migration equiformer_v2 dpa4 dpa4c tace tece \
       --probe-device cpu --probe-device cuda --deterministic
   python -m scripts.check_compiled_forces dpa4 --block-backend recipe \
       --device cpu --mode training --dtype float32 --atol 5e-4 --rtol 5e-4 \
       --activate-zero-matrices 0.04 --match-rng --require-projection
   python -m scripts.check_compiled_forces tece --block-backend recipe \
       --device cuda --mode inference --dtype float64 --atol 1e-8 --rtol 1e-8 \
       --activate-zero-matrices 0.04 --e3nn-codegen dual --require-projection
   python -m scripts.calibrate_layers --only equiformer_v2 dpa4 dpa4c tace tece \
       --block-backend recipe --mode train --algebra --max-variants 12 \
       --activate-zero-matrices 0.04 --reference float64 --dtype float32 \
       --device cuda --repeats 8 --atoms 16 --expected-calls 1000 --replay --out policy.json

:file:`test/fixtures/validation/recipe_interaction_binding.json` covers
20 deterministic force-training comparisons after strict checkpoint
loading. It also records 40 comparisons against the native eager model
with Inductor requested. Of these, 36 used a single graph with learned
operations. DPA4 keeps FP32 normalization inside the FP64 stack. On
both devices its FP64 inference used 25 graphs, ten with learned
projections. FP64 force training used the preset's native derivatives.

Multi-model calibration stores the search and reference checks under
``searches[preset]``. Replay uses each preset's candidate count to
adjust the win test. The FP64 comparison and the replay baseline both
use the unmodified graph. The calibration flag that perturbs zero
matrices is intended for checking initialized models. Omit it when
measuring a trained checkpoint.

On the 16-atom training example all 36 candidates passed the numerical
checks on each device. One of the 36 was the independent DPA4 boundary
projection. Only DPA4C's packed moment reduction was selected on CPU,
with replay at 16.23 ms versus 16.28 ms for the reference. The CUDA
policy kept the reference on all five models.

On 24-atom FP32 force inference with ``compile_layers``, EquiformerV2
took less time with the binding in all 16 alternating pairs on both
devices. The median native-to-bound time ratios were 1.076 on CPU
and 1.057 on a V100. For the other four presets they ranged from
0.989 to 1.038. These synthetic measurements concern the layer plan
alone. They do not measure Inductor throughput.

Vector attention, matrix updates and Cartesian products
-------------------------------------------------------

``mp.recipe.vector_templates`` builds six local stacks from one set of
attention and transport instructions. ``mp.recipe.vector_long`` adds the
fragment or polarization program. For ViSNet-LSRM, prepare discrete
membership and contacts before the coordinate pullback. Compute centers,
distances and directions inside the pullback. A singleton's center is
exactly its atom. A multiply followed by a divide can make that self
edge appear to have a nonzero direction in FP32.

``mp.recipe.tensor_templates`` keeps the total molecular charge and the
TensorNet2 charge history separate. The SO(3) update orders the factors
of a matrix product. The default O(3) program adds both orders.
``mp.equivariant.cartesian_rank`` supplies rank-preserving channel maps
and contractions for both TACE and the recipe instructions. A serialized
Cartesian TACE template can omit terminal projections that have no path
to the output. The bound model retains the complete parameter tree.

The CPU Inductor scheduler can split the backward broadcast over heads
and the transposed endpoint gradient along incompatible axes. The six
vector bindings scope ``max_fusion_size=1`` to CPU force training, with
the same restriction for ET and ViSNet-PiMA force inference. This leaves
the layer rewrite plan and CUDA scheduling unchanged. The migration
audit records differences in CPU kernel settings separately. An
additional native derivative restriction must be declared by the adapter.
Both long-range bindings declare it for FP32 force training with
``max_min`` normalization. The strict checks on parameter order, readout
restrictions and graph requirements remain in place.

Use ``--core-params`` with the migration, force, calibration and timing
commands to exercise the same option on each side of a comparison.

.. code-block:: bash

   python -m scripts.bench_recipe_binding tace --core-params '{"tensor_basis":"cartesian"}' --training
   python -m scripts.calibrate_layers --only tace --core-params '{"tensor_basis":"cartesian"}' \
       --block-backend recipe --mode train --algebra --reference float64 --replay --out policy.json

:file:`test/fixtures/validation/recipe_vector_tensor_binding.json`
records 44 deterministic force-training comparisons. These cover eight
default presets, Cartesian TACE and both SO(3) TensorNet variants.
The separate compiler matrix uses the eight defaults and Cartesian
TACE. Of 72 probes, 54 captured one graph with learned operations and
14 captured two. The other four used the FP32 derivative guard.

On the V100, repeated native FP32 force-training steps with the same
weights and inputs also exceeded the tolerance in ViSNet-LSRM and
ViSNet-PiMA. Use ``--deterministic`` with
``scripts.check_compiled_forces`` for those two comparisons. The report
includes the default and deterministic results. Model construction
leaves the process-wide reduction setting unchanged.

For a 16-atom training batch, 148 of 196 layer candidates passed the
numerical checks against FP32 and FP64 on CPU and CUDA combined. The
48 rejected candidates were all from the two long-range stacks. On
CUDA even repeated reference steps exceeded the calibration threshold
for those stacks. Four plans qualified for replay. ET selected vector
transport, weighted sums and grouped radial projections on both
devices. On this input the CPU step went from 149.29 to 125.17 ms
and the V100 step from 57.58 to 56.14 ms. The two CPU TensorNet
selections had mixed results on replay. These timings compare two
layer plans on the bound model and exclude Inductor compilation.

Checking the four additional tensor-product bindings
----------------------------------------------------

The device and derivative comparisons for EQNorm, EquFlash, Nequix
and MACE-Polar are in :file:`test/fixtures/validation/recipe_normalized_binding.json`.
The migration audit compares the native model and the bound layer plan
with identical weights. It uses deterministic reductions on a batch
of five, four and one atoms. The compiler probe separately compares
the bound model with native eager execution. It counts a compiled
projection only after the backend successfully lowers the graph.

.. code-block:: bash

   python -m scripts.audit_recipe_migration eqnorm equflash nequix mace_polar \
       --probe-device cpu --probe-device cuda --deterministic
   python -m scripts.check_compiled_forces equflash --e3nn-codegen dual \
       --block-backend recipe --device cpu --mode training --dtype float32 \
       --atol 5e-4 --rtol 5e-4 --require-projection
   python -m scripts.check_compiled_forces mace_polar --probe-charge-spin \
       --block-backend recipe --device cpu --mode inference --dtype float32 \
       --atol 5e-4 --rtol 5e-4 --require-projection

For a 24-atom FP32 force-training batch, the CPU and CUDA calibration
runs kept the original graph on all four presets. The first convolution
of EQNorm, Nequix and EquFlash passed numerical validation, with no
consistent saving. MACE-Polar exceeded the entrywise validation threshold.
Retain the measured policy for its own target and workload.

DimeNet and DimeNet++ use ``mp.recipe.bind_path`` for the bond initializer,
the two stacks of residual layers around the long skip and each readout.
The native DenseLayer owns its activation. The binding consumes the
corresponding activation instruction once and reads the live module.
``endpoint_concat`` packs both endpoints and the edge features into one
concatenation before the affine map. It preserves column order and stops
at values that have other users or appear in a program's returns.
Across the bundled DimeNet, DimeNet++, DPA4, GemNet, TACE, TECE and
TensorNet2 schedules this rule removes 12 intermediate concatenations.
TensorNet2 reaches the 128-candidate audit limit with or without this rule.
The programmable and native bilinear contractions share ``mp.nn.pair.bilinear``.
A graph with no directed path keeps the unused parameters disconnected
so AdamW skips those weights. Without any short-range edges, the
coordinate VJP can materialize zeros for disconnected inputs. The
ordinary training entry point uses native autograd for this batch,
as it does for empty MACE graphs. The grouped MD path stays available.

A single incoming gather uses row-wise ``index_select``. For two endpoints,
the CPU compiler still needs the column-wise gather that separates the
two gradient reductions. On the six-block DimeNet check, applying this
workaround to the incoming path alone changed 48 FP32 gradient tensors
beyond tolerance. Grouped FP32 radial projections require calibration
for both presets. See :file:`test/fixtures/validation/recipe_path_binding.json`
for the mixed derivatives, inference checks and binding timings.

To compare the selected training path with raw Inductor, repeat the
first command with ``--backend inductor``. Use ``--deterministic`` and set
``CUBLAS_WORKSPACE_CONFIG=:4096:8`` for repeatable CUDA comparisons.

.. code-block:: bash

   python -m scripts.check_compiled_forces dimenet --block-backend recipe --atol 5e-4 --rtol 5e-4 --require-projection
   python -m scripts.audit_recipe_migration dimenet dimenet++ --probe-device cpu --probe-device cuda --deterministic

ALIGNN and CHGNet share the binding code in ``mp.recipe.bind_line``.
It lowers a separate program for the embedding and each kind of update,
using the original module paths. ALIGNN keeps its directed line graph
and supports both update orders. Large tiled MD calls use the existing
streaming convolutions. CHGNet caches expanded edge and angle filters
once per forward. Its atom-only program handles the last update and
batches without angles, preserving the charge feature before the last
update. The two Bessel bases retain independent cutoffs and weights.

The ``gated_concat`` rule flattens single-use concatenations feeding a
gated MLP. A shared or exported subtree remains an input to the combined
concatenation. The default CHGNet schedule goes from 23 concatenations
to 13. The rule preserves the gated module and both normalization paths.
The ``feature_norm`` instruction can use a second tensor as a row guard,
so an empty angle set also skips normalization of nonempty bonds.

:file:`test/fixtures/validation/recipe_line_binding.json` separates
``compile_layers`` timings from Inductor measurements of the coordinate
derivative. For native ALIGNN, joint inference on a V100 was 1.35–1.76×
as fast as split inference on 24 and 64 atoms. At 64 atoms its peak
extra allocation rose from 160 to 289 MiB. Split CUDA inference keeps
the original gate checkpointing and remains the default. Native CHGNet
used one joint graph and ran 1.40–1.42× as fast. At 64 atoms its extra
allocation rose from 84 to 86 MiB. The split path reached Dynamo's
default recompilation limit of eight. Repeating the comparison with
a limit of 64 gave 1.39–1.41×. CHGNet uses joint inference by default
on CPU and CUDA. On one Xeon 8260 thread the same comparison gave
1.26–1.53× for ALIGNN and 1.31× for CHGNet.

With ``compile_layers`` on both models, changing only the block backend
from native to recipe gave 1.03–1.10× on CPU and 1.04–1.06× on the V100
for ALIGNN. CHGNet measured 1.02–1.04× on CPU and 1.10–1.20× on the V100.
These timings exclude compilation and cover two small batches. Use the
following commands to check a different workload.

.. code-block:: bash

   python -m scripts.audit_recipe_migration alignn chgnet --probe-device cpu --probe-device cuda
   python -m scripts.check_compiled_forces chgnet --block-backend recipe --probe-magnetic \
       --mode training --device cuda --dtype float32 --atol 5e-4 --rtol 5e-4 --require-projection
   OMP_NUM_THREADS=1 python -m scripts.bench_recipe_binding alignn \
       --device cuda --cuda-inference native --sizes 32 32 --repeats 12

The radial probe observed a pre-Core ``rbf`` producer in each of
the 64 named default stacks in this audit. The later :doc:`TUCIP <user_guide/models/tucip>`
preset also exposes its initial cloud basis in a pre-Core layer.
This counts providers, including the original-edge XequiNet embedding.
It does not imply that every interaction has static geometry.
PENNe still expands distances to moving sites in each interaction and
can defer the nuclear expansion on graphs that exceed its tile budget.
HyFF keeps the layer-specific switches and pair chemistry in the network.
All repeated linear reads observed by this probe have a matching projection
group. There are 30 native presets with groups. ET can group its
neighborhood map with all compatible radial key and value maps. ViSNet,
QuinNet, FreeCG and ViSNet-PiMA share the neighbor and edge input
projections. For the built-in stacks, ``RangeSeparation`` adds missing
self pairs before the radial expansion. Direct callers can still supply
an incomplete list with its matching basis. The embedding fills only
missing on-site rows in this case.

Geodite combines three
initialization maps and xPaiNN combines filters across message blocks.
DPA4 opts into a boundary protocol on the last pre-Core layer and the
Core embedding. Each ``boundary_radial_projection()`` returns a compatible
linear prefix only when its enclosing modules can be inlined. The plan
checks the input field mapping, runs the joint projection once and passes
the two outputs as private arguments to the respective tails. It retains
no parameter copies or intermediate tensor between calls.

TensorNet groups three input maps with two radial gate projections.
TensorNet2 groups the three input maps. Its gates depend on the latest
equilibrated charges, so they stay in the interaction loop.

Calibrate groups separately for each workload. A 32-atom FP32 force-training
comparison of Geodite, xPaiNN and DPA4
selected only Geodite on the V100 (89.77 to 88.36 ms on replay).
All three CPU workloads kept separate reads. The probe checks identity of
the basis tensor in the default configuration. Nonlinear consumers, views
and other graph sizes require separate measurements. See
:file:`test/fixtures/validation/recipe_response.json` for the measured
choices, mapped native comparisons and CPU Inductor checks.

Use ``mp.radial_stack.register_radial_inputs`` to bind providers for
both a native preset and a configured pipeline. A provider can also
emit a window and auxiliary geometry. A direct call fills only missing
fields. The checkpoint mapping accepts a path relative to the radial
provider or a pair of field name and relative path for another provider.
The trainer uses this mapping for EMA and optimizer state as well as
model weights. Test the old names on the assembled stack because the
provider's position can differ between configurations.

See :file:`test/fixtures/validation/recipe_vector_graph.json` for ET,
ViSNet, QuinNet, FreeCG, ViSNet-PiMA, DimeNet, ALIGNN and CHGNet.
``test_recipe_directional.py`` compares native weights against their
explicit YAML equivalents, including the force loss and unused parameters.
DimeNet uses deterministic CUDA reductions for this comparison. For
reproducible cuBLAS execution set ``CUBLAS_WORKSPACE_CONFIG=:4096:8``
before the test process starts.

The separate CPU Inductor checks compare a compiled model with its own
eager evaluation. Raw Inductor exceeds the elementwise force-training
tolerance for DimeNet in both precisions and for DimeNet++ in FP32 on
the recorded CPU batch. Ordinary compilation uses ``path_force_options``
for the two presets and spherical Bessel recipes. It retains ATen kernels
for these derivatives and uses the native backward for CUDA FP32 DimeNet.
The full native ViSNet-PiMA still needs eager FP32 training for reference
gradients. For CHGNet, a joint compiled training
step used only for magnetic moments can materialize zero gradients for
unused energy weights. The dedicated moment graph in
:file:`test/test_recipe_chgnet.py` avoids this. The AdamW regression in
:file:`test/test_recipe_line_binding.py` checks that weight decay leaves
the energy head and final atom update unchanged.

The recipe inspection, calibration and compiled-force commands accept
both standalone programs and Modelhub files with a recipe in ``FF01``.
The force check honors the file's ``e3nn_codegen`` setting unless
``--e3nn-codegen`` explicitly overrides it. Inspect the graph count as
well as the error report to distinguish native fallback from compilation.
Use ``--require-projection`` to fail the check when no graph contains a
learned projection or embedding. A graph containing only an index
calculation can otherwise make a fallback look like a compiled model.

.. code-block:: console

   python -m scripts.check_compiled_forces recipe --recipe-config enerzyme/config/recipe_e2former_v3_flash.yaml --dtype float64 --probe-charge-spin --require-projection

For the eight additions, :file:`test/test_recipe_directional.py` checks
32 native-to-recipe comparisons on CPU and a V100 in FP32 and FP64.
It resolves parameter names before moving the modules, then compares
energies, forces, gradient values and which parameters received a
gradient. SpinConv uses deterministic CUDA reductions for this comparison
because the interpolation longitude can change at a pole.

The separate CPU Inductor run checks each implementation against its
own eager execution. Of 64 combinations of precision, mode and model,
62 captured a learned projection and passed. Select ``--e3nn-codegen fx``
for the full-width native EquFlash comparison. Its default still uses
scripted kernels. The activation probe for AllScAIP uses
``--activate-zero-matrices 0.03 --probe-charge-spin`` to exercise the
initially dormant branches.

The other two combinations use native FP32 derivatives during force
training through ``PolarField``. Small spin-resolved Fukui sums amplify
rounding in the response. Before the guard, 10 native and 11 recipe
gradient tensors exceeded the elementwise tolerances on the first batch.
On a second initialization with matched weights, both neutral runs
passed but the charged inputs still produced three and four failures,
respectively. Using FP64 field arithmetic alone did not resolve this.
See :file:`test/fixtures/validation/recipe_complete.json` for the
per-run graph counts and errors, including the unguarded measurements.

The charged binding probe found that even eager execution of the
functional coordinate VJP can change FP32 force-loss gradients through
``PolarField``. This readout requests native FP32 training derivatives on
CPU and CUDA. The restriction follows the readout into a custom recipe.
Ordinary MACE is unaffected. On CPU, FP32 Inductor inference passed
the energy and force checks but missed the tolerance on two subsequent
energy derivatives. The joint VJP uses ``aot_eager`` for that combination.
CUDA inference and both FP64 modes retain Inductor. Full-graph callers
must choose a compatible backend and precision. The checker preserves
the requested eager backend when recording graphs so the force guards
see the same backend as in ordinary execution.

The directional examples in :file:`test/fixtures/validation/recipe_directional.json`
compare native and optimized recipe outputs, forces and parameter
gradients on CPU and V100. The CPU Inductor checks compare each model to
its own eager execution. Inference repeats the energy gradient query on
the same graph. The DPA4 FP64 force-training guard keeps native derivatives
because the degree normalization uses FP32 statistics. Count this case
separately from runs with compiled projections. These tests use small
batches and measure numerical agreement only.

Run the mapped checks with ``python -m pytest -q test/test_recipe_directional.py``.
The V3 Flash comparison includes both atom groups. The GemNet-OC checks
include a separate CPU compiler probe with 64 and 128 Gaussian channels.
The following safeguards apply to ordinary CPU Inductor force training.

* When several views select rows from one GemNet-OC Gaussian expansion,
  ``guard_shared_radial_views`` requests ``max_fusion_size=1``. The unguarded
  coordinate gradients failed at different widths for the native preset
  and the recipe. Inspect the providers after binding the pre-Core stack
  so custom recipes with the same dependency receive the same protection.
* A ``bank_join`` between different role widths requests
  ``force_pointwise_cat=True`` for CPU and CUDA training and inference.
  The bound Flash program also needs this option. Without it the CPU
  FP32 inference energy error reached 0.079 on the probe batch. Training
  checks include gradients of the high-width readout and lift.

Zero-initialized output projections and neutral inputs can hide entire
branches in a force check. For an additional training comparison on the
same geometry, seed the trainable all-zero matrices with Gaussian noise
and give the two molecules different charges and nonzero spins.

.. code-block:: console

   python -m scripts.check_compiled_forces recipe --recipe-config enerzyme/config/recipe_spookynet.yaml --dtype float64 --activate-zero-matrices 0.08 --probe-charge-spin

The diagnostic changes only the test instance. The report lists the
modified tensors and counts nonzero reference gradients separately
from gradient participation. See ``test/fixtures/validation/recipe_residual.json``
for the default, activated and charged checks of PhysNet and SpookyNet.

Read the three kinds of evidence separately.

* ``force_guards`` lists static reasons for native coordinate derivatives
  during ordinary Inductor training. A ``native_cpu_dtype`` entry limits
  that CPU guard to the indicated dtype. For scripted e3nn kernels, the audit
  rebuilds with ``e3nn_codegen: fx`` to check which guards remain. Runtime
  conditions such as hooks and empty graphs can change this dispatch.
  The separate ``cpu_training_options`` mapping lists compiler settings
  applied just while lowering that model's CPU force-training graph.
  Add ``--probe-forces`` to check guarded presets and Modelhub recipes on two small
  molecules in CPU FP64. A recording Dynamo backend executes the captured
  graphs directly. The probe checks energy, force and active parameter
  gradients against the same default eager weights with absolute and
  relative tolerances of 1e-8. It also reports changes between absent
  and present gradients. This check does not run Inductor code generation.
* ``layer_matches`` records eligible windows, projections and energy pairs.
  Calibration candidates may overlap them. These are planning results
  before execution and timing.
* The optional FP64 CPU probe uses one six-atom graph. It counts distinct
  named weights passed to ``F.linear`` on the same pipeline basis tensor,
  separated by bias convention. Views, transformed weights and bases
  computed inside the Core are outside this probe. A repeated read
  outside a planned group calls for a dependency and lifetime check
  before considering a rewrite.
  The summary lists presets with planned groups in ``projection_groups``
  and any dtype restrictions in ``projection_requires_calibration``.

``mp.fusion.plan_layers(model)`` inspects resolved field names, the actual
block schedule and compatible energy layers. ``compile_layers(model)`` installs
the plan in place. The plan stores paths and sequence positions. Activations
and packed weights live only for the current call. The execution checks are
repeated to respect late hooks, field remapping and changes of mode. The
outer fullgraph compiler can still trace the original tensor operations.

* A ``radial_window()`` consumer declares the transition function, cutoff
  and lower endpoint. The compiler traces the last definitions of both
  ``Dij_sr`` and ``cutoff_values_sr``. A consumer accepts the result only on
  the identical distance tensor. A dtype cast or a narrower neighborhood
  therefore computes its own window.
* A ``radial_projection()`` or ``radial_projections()`` consumer exposes the
  direct affine map on the common edge basis. Group by bias convention,
  concatenate along the output channels, then split once. Only live
  branches contribute to the backward, preserving ``grad=None`` on unused
  parameters. SchNet keeps the nonlinear tail of each filter. Recipe
  blocks use the same rule for direct linear reads of ``rbf``, including
  reads in a shared radial subgraph. Explicit subgraphs stay separate.
  DimeNet and DimeNet++ group the live head projections with those in
  the interaction blocks. M3GNet and MatterSim group the node and edge
  projections across blocks. A ``named_radial_projections()`` consumer
  supplies pairs of input field and affine map. MatterSim's two attention
  projections read a second Gaussian expansion and form a separate group.
  Plans record the input of each group under ``projection_fields``.
  SO3krates, SO3LR, EFA and SO3LR-EFA expose the first biased radial
  linear layer in each scalar and geometric filter. Three local blocks
  yield a group of six. The subsequent nonlinearities and the filters on
  coordinate differences remain independent. The native blocks preserve
  their checkpoint aliases and use the live attention modules for lookup.
  A binding MD edge limit prevents materializing the full grouped tensor.
  See ``test/fixtures/validation/recipe_spherical.json`` for whole-model
  checks with mapped weights and a separate Inductor comparison.
  SpookyNet groups nine bias-free projections on the main basis in
  ordinary execution. The CUDA MD path keeps its receiver-sorted,
  per-module projection and local kernel. PhysNet's five zero-initialized
  projections can use the same grouping rule in its recipe.
  LEFTNet and AlphaNet group the initial radial filter with the direction
  gates at every step. NequIP groups the first affine in each radial MLP.
  The scheduler checks the whole sequence for hooks and in-place operations
  before consuming an affine prefix. Nonlinear tails run independently.
  In FP32 the temporal phase stack needs a measured policy for grouped
  projections on any device. ``explain_layers`` reports this constraint
  under ``projection_requires_calibration``. Uncalibrated ``fuse_layers``
  keeps individual projections for that dtype. The V100 control with
  deterministic reductions isolates the change in projection arithmetic.
  NewtonNet uses the per-block projection before applying its envelope.
  Sharing one interaction across steps contributes just one weight.
  Equiformer groups the degree embedding and the two attention filters.
  Its nonlinear profile tails and learned offsets remain separate. A
  direct attention readout can contribute a fourth filter.
  In a separate algebraic search, ``prune_irreps_sum`` identifies zero
  terms from the input irreps of a projection. It retains even-scalar
  bias paths and restores the node layout after reduction. Hooks on the
  contributing modules disable this substitution. The validation record
  covers all 17 Equiformer execution alternatives on CPU and a Tesla V100.
  Neither device selected a consistently faster force-training alternative
  for the 32-atom example.
  eSCN groups just the distance maps of the two edge blocks. Each
  retains its own element embeddings and order-specific gates. For
  EquFlashV2 the grouping ends before the first SiLU in each radial MLP.
  Both the native presets and the recipes expose these projection pairs.
  On 16 atoms and 240 directed edges, grouping alone produced no consistent
  end-to-end improvement on the tested Xeon or Tesla V100.
* In TECE each interaction can read the same radial basis for its phase
  and bias projection. In ViSNet-LSRM the neighborhood filter and the
  edge embedding can share a projection group if both read the same
  short-range basis. Adding self pairs to only one input disqualifies
  the group. Both presets and both recipes expose their projection pairs.
  A six-atom probe of 56 presets found no remaining ungrouped direct
  reads by compatible linear layers. This probe cannot detect reuse
  through intervening nonlinearities or graph-dependent index changes.
* For ViSNet-LSRM, test the force-loss gradients near the short cutoff
  before enabling FP32 grouping. On a five-atom sweep, an unguarded
  group exceeded the elementwise tolerance in 9 of 18 CPU checks and
  7 of 18 deterministic V100 checks. The maximum scaled energy or force
  difference was below 5e-7. The default FP32 guard kept all 36 results
  identical to the individual projections. Calibration on a separate
  32-atom batch kept the reference for both recipes on both devices.
  See :file:`test/fixtures/validation/recipe_tece_lsrm.json` for the
  structures, tolerances, searches and timings.
* The optional ``grid_after_concat`` rule moves a channel concatenation
  before two otherwise private, identical S² projections. It reuses
  the first projector's buffer and leaves the learned weights untouched.
  Each of the two eSCN layers can apply this rule independently. The
  two choices and one RBF projection group yield seven alternatives
  to the reference graph. On a 710-edge force-training example, every
  alternative passed the FP32 checks on CPU and GPU. Calibration kept
  the reference on both devices. The comparisons and commands are in
  :file:`test/fixtures/validation/recipe_so2_flash.json`.
* The pair rule admits either order of the SO3LR electrostatic and TS-QDO
  layers when both use identical directed indices and distance fields and
  neither writes into the other's inputs or outputs. Each retains its
  own switch, counting factor, cutoff and atomic output. CPU pruning uses
  the larger of the two finite cutoffs. CUDA uses ``mp.pair_program`` to
  compile three pure tensor functions, the energies, their VJP and the
  VJP of that VJP. The last one differentiates the two upstream weights
  as well. This avoids asking the compiler to differentiate an already
  compiled backward. Atomic TS-QDO table checks and the chain rule through
  the Hirshfeld ratios remain outside this region.

``test/test_layer_fusion.py`` covers each rule and the rejected cases.
``scripts/bench_layer_fusion.py`` checks the joint dispatch, separate
atomic outputs, full-model forces, gradient participation and an
independent pure force loss. It records the first call separately.
