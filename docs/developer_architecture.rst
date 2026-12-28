Implement a model and compile its derivatives
=============================================

Layer stack
-----------

The architecture registry in :code:`enerzyme.models.ff` resolves the preset.
:code:`enerzyme.models.pipeline` builds its ordered :code:`layers` list.

- :code:`get_ff_core(architecture)` returns :code:`Core`, :code:`DEFAULT_BUILD_PARAMS`, :code:`DEFAULT_LAYER_PARAMS`
- :code:`build_model()` instantiates each layer by name from :code:`enerzyme/models/layers/`
- Physics and readout layers (:code:`ChargeConservation`, :code:`ElectrostaticEnergy`, :code:`EnergyReduce`, :code:`Force`, :code:`ShallowEnsembleReduce`, etc.) are composed around the architecture :code:`Core`

:code:`ModelHub` creates :code:`FF_single` or :code:`FF_committee` per active entry in :code:`internal_FFs` / :code:`external_FFs`.

Adding an internal architecture
-------------------------------

1. Define the preset factory in :code:`enerzyme/models/presets/`. Compose an
   :code:`Embed`, a sequence of :code:`Block` modules and a :code:`Head` in
   :code:`ComposableCore`. Set :code:`GraphRequires` and the input field names.
2. Set the default build parameters and YAML layers. Add the factory, defaults
   and aliases to :code:`enerzyme/models/presets/builtin.py`. Extensions can
   also use :code:`register_architecture`.
3. Set the head's output fields and the parameters that its downstream readout
   needs, such as :code:`dim_feature_out` and :code:`feature_irreps`.
4. Add a runnable configuration and tests for forward values, forces,
   symmetries and checkpoint parity. Record the preset in the
   :doc:`/user_guide/models/architecture_catalog`.

The shared :code:`edge_rotation` function defaults to the recursive Clebsch–Gordan
backend. It had the shortest median time for the forward pass and coordinate
gradient at 64 and 1,024 edges, for every tested degree from 1 to 4 in both
precisions on a Xeon Gold 6130 and a Tesla V100. The benchmark supplies the
same Cartesian frame to all backends. Existing presets select their upstream
frame convention explicitly. The measurements in :code:`test/fixtures/bench_rotations.json`
can be reproduced with :code:`scripts/benchmarks/operators/bench_rotations.py`.

The rotation tests select :code:`equivariant_mode=True` for AllScAIP and
the analytic electrostatics backend for MACE-Polar. EquFlashV2 runs with
its preset settings. See :ref:`equflashv2-gate-witness` and
:ref:`dpa4-gain-witness` for reproducible comparisons with the original
implementations, including controls that activate the affected paths.

The EquFlashV2 preset and recipe select the copy-major order explicitly. In a
seeded FP64 check, rotating the same ten atoms changed the historical
model's energy by up to 0.00937. With both gates in copy-major order the
maximum difference was below 9 × 10⁻¹². The two layouts in
:file:`test/fixtures/validation/recipe_so2_flash.json` describe a
historical comparison. The current native and recipe models use
copy-major order only. Follow the
:doc:`GGNN weight conversion <user_guide/models/recipe_public_variants>`
to repack a published checkpoint before comparing forces.

The paired GPU measurements in :code:`test/fixtures/bench_gpu/` cover the
three acceptance systems in both precisions. Run
:code:`python scripts/benchmarks/compiler/report_eager_gates.py` to summarize the archived ratios
against Phase 0 and the main checkpoints, including missing comparisons.

For ordinary :code:`torch.compile`, the paired V100 results are in
:code:`test/fixtures/bench_gpu/raw_compile_v100.json`. Its :code:`assessment`
counts comparable timings and peak allocations and identifies values over
the 3% threshold. To reproduce a pair, run the same driver in two fresh
processes on the same GPU. Set :code:`BASELINE_TREE` to a checkout of
:code:`1aa0f8b` and use the same frozen snapshot for both runs. The archived
results record the SHA-256 of each original local fixture. If the fixtures
are available, set :code:`SNAPSHOT_DIR` to their absolute directory. For a
fresh comparison, set it to a separate empty directory and generate the
reference in the baseline checkout. This command freezes SchNet.

.. code-block:: shell

   (cd "$BASELINE_TREE" && PYTHONPATH=. python scripts/snapshot_cores.py --only schnet --out "$SNAPSHOT_DIR")

The path above is specific to the Phase 0 checkout. For a new reference
in the current tree, use ``python -m scripts.fixtures.snapshot_cores --only schnet``.
It writes to ``test/fixtures/snapshots/current``. Reserve
``test/fixtures/presnapshot`` for the original Phase 0 files.

The parity test replays those files at their recorded precision. It
loads the saved coefficients after changing dtype, since GRACE can rebuild
its coupling tables on conversion. For EquFlashV2, both gates use the
layout of the archived weights. For SpinConv, the test alone restores
the old input distances to isolate the Core. The paired benchmark keeps
each checkout's actual geometry, so a difference at a polar singularity
can still fail the force or gradient comparison.

Run these two commands in the current checkout for the Phase 0 comparison.

.. code-block:: shell

   python scripts/benchmarks/compiler/bench_frozen_compile.py --model-tree "$BASELINE_TREE" --snapshot "$SNAPSHOT_DIR/schnet.pt" --precision float64 --out baseline.json
   python scripts/benchmarks/compiler/bench_frozen_compile.py --model-tree . --snapshot "$SNAPSHOT_DIR/schnet.pt" --precision float64 --out candidate.json

Each process runs the molecular batch, periodic cell and 2,000-atom cluster
in order. It checks the first compiled run against its own eager energy,
forces and active weight gradients, then records the median time and peak
allocation after warmup. A model can reuse a graph captured for a previous
system. The per-system graph counters report only newly captured operations.

To measure a trained main-branch model, use :code:`--main-fixture` with one
of the :code:`test/fixtures/main_legacy/*.pt.gz` files and pass the same
fixture to both runs. Save an :code:`--eager-grad-out` file for each checkout.
Compare the two reports from the same GPU with the following command.

.. code-block:: shell

   python scripts/benchmarks/compiler/bench_frozen_compile.py --compare-main baseline.json candidate.json --reference-grads baseline.pt candidate.pt --out comparison.json

The comparison checks gradients using the original parameter names and
reports a timing ratio when both runs have valid numerical results. The
reports also record the checkpoint hash, source revisions, PyTorch version,
physical GPU and measurement intervals.

To check force training with the installed Inductor backend, run the following
from the checkout. The report compares the energy, forces, and every parameter
gradient for identical initial weights and coordinates. It records captured
operations, numerical errors, and changes between an absent and a zero gradient.
The command exits with a nonzero status on a mismatch. For dropout comparisons,
add :code:`--match-rng` to use matching random draws. For presets using the
optional e3nn FX kernels, pass :code:`--e3nn-codegen fx`. Use
:code:`--e3nn-codegen dual` to retain scripted eager kernels while tracing FX.
Use :code:`--mode inference` to compare the reported energy and forces and
differentiate the returned energy twice with respect to the coordinates.
On PyTorch versions with :code:`donated_buffer`, the two additional gradient
calls request reusable saved tensors with
:code:`torch._functorch.config.patch(donated_buffer=False)`.

If a forward hook rescales a force or replaces its input energy, its changes
also affect the force-loss gradients. Ordinary compiled training invokes the
original :code:`ForceLayer` whenever that layer has hooks. Use ordinary
:code:`torch.compile(model)` when installing such hooks, including hooks added
after the first call. When a forward hook changes a layer inside the ordinary
energy/force training graph, the next call uses the current hooks. This also
applies when removing a hook from a running model.

If you first trace a strict graph and later plan to change module hooks,
set :code:`skip_nnmodule_hook_guards=False` in the initial
:code:`torch._dynamo.config.patch` where available. On PyTorch 2.5.1 and
2.13.0, a later ordinary compile of the same model and backend can reuse
the strict graph and miss newly installed hooks. Use ordinary compilation
from the beginning for hooks that change force inputs.

On CPU, ordinary Inductor compiles the CACE and GRACE force calculations with
scalar C++ kernels. This preserves their coordinate and parameter derivatives
on PyTorch 2.13, where the vectorized kernels can terminate the process. The
default EquiformerV3 and CAMP training graphs and the Nequix and EquFlashV2 FX
training graphs use the same setting. EquFlash with dual code generation
uses it for FP32 training. The model restores the compiler settings
before returning. An explicit conflicting backend override uses native
derivatives for that call.

One exception concerns mixed derivatives in FP32 CPU force training.
When a sparse Clebsch–Gordan product feeds a Finnis–Sinclair readout
with a power between zero and one, small density differences can change
the gradient of the force loss substantially. Both the native and recipe
FS checks exceeded the elementwise tolerance on 20 parameter tensors.
Ordinary CPU Inductor uses native derivatives for this case. FP64 training
and retained force inference in both precisions still compile. The
restriction leaves CUDA and the linear-plus-MLP head unchanged.

CPU Inductor can also combine a biased edge map and a sum incorrectly
during force training. The native MatterSim centrality layer and the
recipe lowering share ``mp.ops.scatter.affine_scatter_sum``. For each
destination, reduce the inputs and their count together, then multiply
by the weight matrix with the bias as its last column. Isolated destinations
therefore get zero. Recipe blocks identify single-use linear values
consumed by ``sum_receiver`` or ``sum_sender``. The plan lists these under
``affine_sums``. Eager execution and instrumented modules retain the
per-edge call. While the linear module has hooks, ordinary CPU force
training uses native derivatives. Removing the hooks restores the
compiled path.

DPA4 uses native derivatives for CPU and CUDA float64 force training under ordinary
Inductor. Its published degree normalization accumulates in float32. Compiling
the full coordinate derivative changes rounding enough to alter forces and
force-loss parameter gradients. Float64 force inference on these devices uses native
degree normalization and envelope attention weights within otherwise compiled layers.
The attention softmax also runs in float32. Initialize the zero post-mix
matrices to exercise this path when checking a compiler change. For both modes, use
:code:`torch.compile(model)` on Inductor. The float64 force path reports
the restriction when :code:`fullgraph=True`. The checks and measured errors
are in :code:`test/fixtures/validation/dpa4_degree_norm_inference.json`.

.. code-block:: shell

   PYTHONPATH=. enerzyme audit forces mattersim --dtype float64
   PYTHONPATH=. enerzyme audit forces chgnet --dtype float64 --prepared-energy-forces
   enerzyme audit forces recipe --recipe-config enerzyme/config/recipe_m3gnet.yaml --dtype float64

The per-preset CPU results are in
:code:`test/fixtures/validation/compiled_forces_cpu.json`. Each entry identifies
the revision, either directly or through its enclosing run. A numerical match
without a captured learned operator is recorded as native differentiation.
The report keeps the original sweep and subsequent checks with corrected
models or matched dropout masks. An auxiliary weight with an explicit zero
gradient can receive an optimizer update even when the corresponding eager
gradient is absent. The inference results in
:code:`test/fixtures/validation/compiled_inference_cpu.json` include the energy,
forces, both coordinate derivatives, and the revision used for each check.
The complete CPU runs at :code:`5a994c4` and :code:`66c842a` cover all 58
default presets in both precisions. All 116 inference cases passed in both
runs. The latter also checked tensor shapes, dtypes and finiteness throughout.
In its training sweep, 77 cases passed with learned operators captured, 25
matched through native gradients, and 14 had a numerical or gradient-participation
mismatch. The earlier training sweep recorded 77, 24 and 15 respectively.
The full training sweep at :code:`882b187` recorded 86 compiled matches, 25
matches with native gradients, and five numerical mismatches. Gradient
participation matched eager in all 116 cases. The per-parameter errors appear
in :code:`test/fixtures/validation/compiled_training_882b187_cpu.json`.
The subsequent sweep at :code:`041cdbc` recorded 87 compiled matches and 25
matches with native gradients. DimeNet++ passed in both precisions after the
Bessel product fix. The four remaining mismatches were DimeNet in both
precisions, AlphaNet in float32, and ViSNet-LSRM in float32. All four
retained the same set of active weights as eager. The comparisons are in
:code:`test/fixtures/validation/compiled_training_041cdbc_cpu.json`, with
separate frozen-weight and timing controls in
:code:`test/fixtures/bench_gpu/dimenet_bessel_product_order.json`.

The second command prepares the batch's discrete neighbors before compiling
the graph that returns energy and forces for the loss. On CHGNet this leaves
the magnetic-moment head's gradient absent during energy/force fitting.

With CHGNet's standard stack, ordinary compiled training also places the
magnetic readout in a separate differentiable graph using native tensor
operations. An energy/force loss
leaves its weight and bias gradients absent. Adding a magnetic loss trains
both through the same atom features. Readout hooks use native derivatives
so changes to their inputs and outputs take effect on the next call. Batches
with an empty bond-angle table also use native derivatives, preserving
absent gradients for radial basis weights that do not contribute to the loss.
On PyTorch 2.13, selecting ``Ma`` from the completed force trace can give
unused weights explicit zero gradients. For magnetic-only training, use
``enerzyme.models.chgnet.compile.compile_magnetic_moments``. This selects
the output before AOTAutograd builds the backward graph. It also skips
the energy readout, reduction and coordinate derivative.

:code:`GraphContext` caches geometry for the duration of one forward pass.
The context crosses compiler graph breaks and Dynamo guards on its cache keys,
so every key is a constant. Graphs derived with :code:`within`,
:code:`closest` or :code:`subset(indices, key=...)` carry a constant
provenance :code:`key` that pair tables and quadruplets of related graphs use
as their own key. Name a selection with :code:`key` when a block reuses it;
an unnamed subset is rebuilt on every call. Caching under a tensor or another
context object recompiles the model on every forward pass.
Each block returns a :code:`BlockState` carrying node, edge or auxiliary
features. The head can consume the final state or request intermediate
states. The SchNet preset in :code:`enerzyme/models/presets/scalar.py`
shows a complete scalar example. Its energy and force pipeline can be built
from a checkout using the training example below.

.. code-block:: python

    from pathlib import Path
    import yaml
    from enerzyme.models.ff import build_model
    from enerzyme.models.presets import available_architectures

    path = Path("example/L3-COMT-aselmdb-smoke/config/train_otf_batch_schnet.yaml")
    entry = yaml.safe_load(path.read_text())["Modelhub"]["internal_FFs"]["FF_OTF_SchNet"]
    model = build_model(entry["architecture"], entry["layers"], entry["build_params"])
    assert "schnet" in available_architectures("scalar")

Recent internal example: :code:`DimeNet` under :code:`enerzyme/models/dimenet/`
(Bessel RBF + atom embedding as pre-core layers; Core emits hierarchical
:code:`atom_feature`; shared :code:`HierachicalReadout` / physics layers after
the Core). Also :code:`CHGNet` under :code:`enerzyme/models/chgnet/`
(two GemNet Bessel bases and the species embedding outside the Core;
undirected bonds and the angle line graph inside; :code:`Ma` from
:code:`AbsoluteLinearReadout`). Also :code:`GemNet` under :code:`enerzyme/models/gemnet/`
(GemNet Bessel flavor and atom embedding outside the Core; directional
triplets, and dihedral quadruplets for GemNet-Q, inside the Core; shared
bias-free :code:`HierachicalReadout`). GemNet-OC is the same package
(:code:`stages_oc.py`): a ``gemnet-oc`` Gaussian stays outside the Core, and
the interaction hierarchy reuses the GemNet blocks. Also :code:`So3krates` under :code:`enerzyme/models/so3krates/`
(scalar atom embedding + RBF as pre-core layers; Core emits invariant
:code:`atom_feature` and SPHC :code:`atom_sphere_feature`; shared
:code:`SimpleReadout` / physics layers after the Core). Also:
:code:`EquiformerV2` under :code:`enerzyme/models/equiformer_v2/`
(scalar atom embedding + RBF as pre-core layers; Core emits :code:`atom_feature` /
:code:`atom_sphere_feature` with :code:`feature_irreps`; shared :code:`SimpleReadout`
or optional :code:`EquiformerV2FeedForwardReadout` / physics layers after the Core),
:code:`EquiformerV3` under :code:`enerzyme/models/equiformer_v3/`
(same latent contract, with merged layer norm and SwiGLU-S² in
:code:`mp/equivariant/` and envelope attention in :code:`mp/ops/`),
:code:`EquFlash` and :code:`EquFlashV2` under :code:`enerzyme/models/equflash/`
(shared irreps, Bessel flavor, and XPLOR window; each Core emits flat
:code:`atom_feature`),
:code:`Nequix` under :code:`enerzyme/models/nequix/`
(one-hot species + equflash Bessel / NequIP envelope outside the Core;
separable convolution emits scalar :code:`atom_feature`),
:code:`EQNorm` under :code:`enerzyme/models/eqnorm/`
(same one-hot and radial window; the Core's species linear starts a tensor
branch and a scalar accumulator),
:code:`Equiformer` (:code:`enerzyme/models/equiformer/`), and
:code:`escn` (:code:`enerzyme/models/escn/`), and
:code:`eSEN` under :code:`enerzyme/models/esen/native/`
(UMA wrappers stay in the same package and still load fairchem only when
:code:`uma_qs` / :code:`uma_flow_qs` is selected). Also :code:`Geodite`
under :code:`enerzyme/models/geodite/` (Bessel basis, covalent window, and
screened ZBL outside the Core; hierarchical scalars plus a polynomial
steerable state; shared :code:`HierachicalReadout`). Also :code:`CACE`
under :code:`enerzyme/models/cace/` (default Bessel basis and chemical
embedding outside the Core; Cartesian invariants inside; linear-plus-MLP
readout outside). Also :code:`CAMP` under :code:`enerzyme/models/camp/`
(chemical embedding outside the Core; a species-pair Chebyshev basis inside
each moment layer; per-layer linear / final MLP readout outside). Also :code:`TensorNet` and :code:`TensorNet2` under :code:`enerzyme/models/tensornet/`
(exponential-normal basis and species embedding outside the Core; Cartesian
3×3 messages inside; TensorNet2 equilibrates charge channels inside the
messages; shared :code:`SimpleReadout` and :code:`WeightedCoulombEnergy`
after the norm embedding).

Compiled energy and force losses
--------------------------------

When fitting only energy and forces, the compiled function can select those
two outputs from the usual model dictionary. This lets AOTAutograd see which
auxiliary parameters contribute to the loss. AdamW skips a parameter whose
gradient is :code:`None` and applies weight decay to a parameter with an
explicit zero gradient.

For the standard ViSNet, QuinNet and FreeCG force-training stacks, :code:`torch.compile(model)`
returns the full output dictionary and computes the final vector update in a
separate differentiable graph. An energy/force loss leaves
:code:`blocks[-1].module.s_proj` unused. Supervising Cartesian vectors, the
degree-two features or a dipole head differentiates this projection. FreeCG
also places its last group tensor-product weights in the vector graph. Custom
layers that replace coordinates before force evaluation use native differentiation
with respect to the replacement tensor. A backward hook within the message stack
or a custom forward on the final update also uses native differentiation.
When training exclusively on vectors, AOTAutograd can still assign zeros to
unused scalar readout weights.

The standard ViSNet-LSRM model applies this split to its final atom–fragment
update. An energy/force loss leaves the ten parameter tensors of
:code:`mlp_pos`, :code:`mlp_vec` and the first two :code:`mix` projections
unused. Vector or dipole supervision differentiates them. A batch with no
atom–fragment edges reuses the prepared indices for native differentiation,
so disconnected weights keep absent gradients. Configurations with no long-range
layers or a degree-two short-range head retain the joint execution path.
In ordinary compiled training, ViSNet-LSRM, Geodite and AlphaNet use PyTorch's
random draws for configured dropout so the caller can reproduce eager masks.

In the pre-refactor ViSNet-LSRM model, reordering the same directed edges
in the 32-molecule batch left energies and forces within tolerance, but 158
weight-gradient elements crossed the elementwise limit. One atom had only two
neighbors, both close to the cutoff, and its vector normalization divided by
a channel span of about :math:`4.11\times10^{-9}`.
:file:`test/fixtures/validation/lsrm_fp32_force_gradients.json` records the
matched edge-order, precision and compiler comparisons for all three systems.

For the trained SchNet checkpoint on 2000 atoms, the charge-readout bias
feeds an element-dependent affine scale followed by molecular charge
centering. The per-atom derivatives largely cancel when summed for the
bias. Two native FP32 readings were −1.760254 and −1.741699, with disjoint
acceptance intervals. The independently projected FP64 derivative was
−1.753249819. The original comparisons and the per-element derivation are
in :file:`test/fixtures/bench_gpu/schnet_charge_bias_sensitivity.json`.

On frozen AlphaNet FP32 weights, ordinary CPU Inductor exceeded the gradient
tolerance in 50 parameter tensors for the 32-molecule batch and 21 for the
periodic system. Native force training reproduced every reference tensor,
with median step times 32% and 33% longer in the same-node comparisons.
Raising the precision of the complex contraction changed native gradients
on these inputs. The measured alternatives and per-case errors are in
:file:`test/fixtures/validation/alphanet_fp32_force_gradients.json`.

The same sensitivity occurs in the temporal recipe with matrix-product
phases, rotary updates and complex state contraction. Five seeded batches
of two molecules exposed FP32 CPU Inductor force-loss gradient differences
in all five native-preset cases and three recipe cases. Ordinary
``torch.compile`` uses the native force-training path for FP32 on CPU in
both implementations. Their FP64 paths remain eligible for Inductor.
The capture count in the guarded FP32 check is zero. See
:file:`test/fixtures/validation/recipe_frame_irreps.json` for the individual
comparisons, including the unguarded control.

The Equiformer recipe uses an FX atom embedding and traceable kernels
for the depthwise tensor products. On CPU with PyTorch 2.13.0, Inductor
captured a 2,020-operation force-training graph and produced incorrect
energies, forces and parameter gradients in both FP32 and FP64. Recipes
combining ``irreps_depthwise``, ``irreps_layer_norm`` and ``irreps_head_mul``
therefore use native CPU derivatives during training. This check runs
before rewrites. The guarded runs captured zero graphs and reproduced
all 90 participating gradients, including the force-loss contribution.
The two NewtonNet recipes captured learned operations and passed the
same checks through Inductor. Ordinary Equiformer recipe inference
also captured learned operations in both precisions and reproduced the
coordinate gradients on two successive evaluations. See
:file:`test/fixtures/validation/recipe_force_attention.json`.

The two-layer eSCN and EquFlashV2 recipes passed the same CPU Inductor
checks in FP32 and FP64. Their training graphs captured 581 and 692
operations respectively. The checks compared 87 and 34 parameter
gradients, including the force-loss contributions. Inference checked
the energy, forces and two successive coordinate derivatives. The
validation record uses initialized weights and synthetic structures.

The TECE and ViSNet-LSRM recipes map all 105 and 192 parameter tensors
respectively from the default native presets. The tests compare the
presence of each gradient as well as its value. For TECE the phase and
bias maps start at zero. The training check also fills zero matrices
with nonzero values to exercise the rotary path. For ViSNet-LSRM the
coordinate VJP can reuse discrete memberships and atom–fragment edges
across the force and feature paths. The centers, distances and unit
directions remain differentiable. A regression test alternates empty
and nonempty contact sets on one compiled model. The empty branch leaves
the corresponding gradients absent, which matters for optimizers with
weight decay.

For a named vector output, the recipe compiler walks backward from the
final scalar and vector states. It keeps shared computations in the
energy graph and moves supported operations used only by the vector
into a second graph. The second graph reads the live modules of the
original block and the boundary tensors, including any fragment indices.
This preserves checkpoint keys. The ViSNet-LSRM FP64 training check
captured 1126 and 103 operations. It matched all 182 participating
gradients and kept ten absent. With the same split, CPU Inductor in
FP32 exceeded the tolerance for eight biases even with individual
projections. For recipes combining ``fragment_residual`` and ``max_min``
normalization, ordinary CPU Inductor FP32 force training therefore uses
native differentiation. The FP32 and FP64 inference checks both passed
with reusable coordinate gradients. The measured errors and controls
are in :file:`test/fixtures/validation/recipe_tece_lsrm.json`.

The spherical TACE recipe covers all 43 parameter tensors. An equivariant
affine map commutes with receiver and sender gathers, even when its output
has different multiplicities. The rewrite preserves the output layout and
changes only the row domain before the gather. Repeated sites form one
calibration decision. After projecting both endpoints, the compiler
can also pack the concatenated edge features. With algebra enabled
the search now finds 5 alternatives for TACE and 107 for TECE, in
addition to the explicit reference.

The first-order E2Former and E2Former-LSR recipes map 147 and 365 tensors
respectively. The native ``alpha_dot`` parameters belong to another
attention mode. The long-range head also bypasses its inherited
single-branch normalization. These parameters are absent in the recipes.
The tests verify that the corresponding native gradients stay absent.
The Wigner recoupling, degree-wise bilinear maps and padded neighborhoods
are shared with the native implementations. A separate direct contraction
on relative positions checks the Wigner result independently of that reuse.

The padded query–key rewrite passes two source arrays, a row of source
indices per atom and a gate to ``mp.equivariant.kernels.sparse_qk``.
The query rows stay on atoms. Keys may come from a smaller fragment
array. Additional consumers of a gathered operand or the dot product
prevent the rewrite. The candidate is available with algebra enabled.
On a synthetic 16-atom force-training workload all three alternatives
for each example passed calibration on CPU and V100. Neither target
selected a faster alternative consistently.

With PyTorch 2.13, default CPU Inductor lowering changed the joint Wigner
attention force-training graph's energy, forces and weight gradients in
both precisions. Turning off the recipe rewrites or using scalar C++
kernels still produced incorrect energies. For the short-range recipe,
lowering with ``pattern_matcher=False`` matched all 145 participating
gradients. The option is scoped to lowering. A conflicting explicit
option in ordinary compilation selects native differentiation.

With padded fragment neighbors, the same setting restored energies
and forces but failed the tolerance for 195 gradients in FP32 and 295
in FP64. With three, two and one precomputed fragments across a batch,
``aot_eager`` matched all 359 nonzero gradients. Ordinary compilation now
uses this backend for the CPU force-training graph. Both recipes
retained compiled CPU inference with reusable coordinate gradients. See
:file:`test/fixtures/validation/recipe_tace_e2.json` for the unguarded
controls, inference results, cross-device comparisons and calibration.

The E2Former-V2 recipe expands first-order paths on centered atoms.
The native implementation and recipe share the Wigner frame and sparse
Clebsch–Gordan tables in ``mp/equivariant/rotation/axial.py`` and
``mp/equivariant/so2/paths.py``. Build each Wigner degree once per
forward and reuse it for every inverse path. The recipe keeps one copy
of the index and coefficient tables and one trainable path mixer per
block. The native model retains its original checkpoint names.
The ``paired_neighbor_sum`` alternative requires identical head weights
and indices, equal channel widths and a legal move of the second
reduction to the first site. Replay budgets include the combined bank.

The default BOTNet, Equiformer-V2, Equiformer-V3 and E2Former-V2 recipes
all captured learned operations under CPU Inductor in both precisions
with PyTorch 2.13. Training matched 20, 89, 97 and 153 participating
parameter gradients respectively. The native-weight FP64 comparisons
also cover isolated atoms, sparse batches and directed edges. See
:file:`test/fixtures/validation/recipe_so2_family.json` for the tolerances,
search limits and CPU and V100 results.

The MACE, Allegro, CACE water and CACE ethanol recipes compare 33, 17,
14 and 17 participating parameter gradients respectively in compiled
CPU force training. The two CACE graphs inherit the native CPU
``cpp.simdlen=1`` setting for training and inference. Keep the setting
on density derivatives when combining these operations with other
blocks. The periodic tests also differentiate through the Cartesian
image shifts and compare the stress with an independent deformation
of the complete cell. The stress tests run the eager and replay graphs.
See :file:`test/fixtures/validation/recipe_body_order.json`.

The GRACE 1L and Finnis–Sinclair examples, REANN and EquiREANN all
start from a precomputed ``rbf`` field. Their native Core requirements
omit distances. The GRACE input concatenates one channel-major projection
per block. REANN and EquiREANN receive a separate ``edge_envelope_weight``
so that a transmitted orbital can reuse the same cutoff independently
of the radial features. Their ``bond_vector`` is the signed displacement
including periodic offsets.

The native preset builders bind existing providers or insert them for
older layer lists. For direct :code:`get_output` calls with distances,
only missing inputs run their providers. The default REANN widths are 8
and 20 for REANN and EquiREANN, respectively. A legacy ``nwave`` must
agree with any explicit radial width. The old ``embed.rs`` and
``embed.inta`` attributes still refer to the provider's parameters.
The state dict holds each parameter once. Both raw loaders and
:func:`enerzyme.models.compat.upgrade_checkpoint` translate the old
parameter names. The trainer also permutes EMA tensors and single-group
optimizer slots. Group layouts that cannot be matched issue a warning
and restart optimizer history. See :file:`test/operators/test_radial_stack.py`.

The recursive product tests check unused gradients as well as their
values. Adjacent degree mixes and products can exchange lists of tensors
directly. Concatenating and slicing would connect unused degrees to the
loss and produce a zero gradient where the native model has no gradient.
The orbital tests perturb the initially zero mappings and cover a change
of distance basis and cutoff. See :file:`test/recipe_models/test_recipe_grace.py`,
:file:`test/recipe_models/test_recipe_reann.py` and
:file:`test/fixtures/validation/recipe_recursion.json`.

The CAMP and DPA4C recipes expose the contraction, gating and reduction
steps separately. In algebra search, ``dyad_sum`` projects a tensor onto
the incoming directions before expanding the outgoing directions.
``packed_moment_sum`` concatenates harmonics with the same gate, reduces
them together and splits the result by degree. Both rules check that
the products they remove have no other consumers. The calibration
estimates include the temporary edge channels. In a 15-repeat trial,
only the 64-atom DPA4C CPU case selected a rewrite. Its median training
step went from 28.44 to 26.88 ms. Neither rewrite was selected on the
V100 at 16 or 64 atoms. Keep the selection local to the measured workload.

:file:`test/fixtures/validation/recipe_frontier.json` records the two
recipes and eight native pipelines on CPU Inductor. It covers both
precisions, training with a force loss and inference with two subsequent
energy derivatives. The only native control in these 40 checks is DPA4
FP64 force training, which retains its mixed-precision normalization.
The DPA4C checks excite initially zero matrices.

Use ordinary ``torch.compile`` for force training if the radius filter may
remove the last neighbor. A graph can still contain self pairs while the
neighbor embedding or ``sum_other_receiver`` has no messages. Ordinary
compilation checks the selected rows before the coordinate VJP and uses
native autograd for such batches. This keeps unused gradients at ``None``.
A symbolic ``fullgraph=True`` trace can turn them into zero tensors and
allow AdamW to change those weights. The guarded reductions reject such
batches during strict training.

On PyTorch 2.5.1 and 2.13.0, compiling the same function again with the
same backend can reuse the strict trace. If switching to ordinary
compilation in the same process, call ``torch.compiler.reset()`` first.
This also clears the compiler cache for other models in the process.

The compiler keeps only discrete row numbers and fragment counts across
the coordinate VJP boundary. Atom positions, distances, relative vectors
and learned features remain live. In tiled PENNe each expert sees row
numbers relative to its tile after cutoff filtering. The ordinary
training loop can checkpoint a tile. Inside a functional VJP the saved
tensor hooks needed for checkpointing are unavailable, so measure memory
again for the compiled path.

On PyTorch 2.5, CPU Inductor training with stochastic force updates uses
scalar code generation and disables loop fusion where the backward can
otherwise split a length-two loop into length-four tiles or request a
vectorized strided atomic store. The options must reach the backend
that compiles the weight backward after the original call returns.
An explicit custom backend owns its lowering options. The MatterSim
and ViSNet-LSRM tests show how to pass them to the compiler.

DPA3 CPU force training and PENNe CPU force training and inference use
``cpp.max_horizontal_fusion_size=1`` and ``max_fusion_size=1`` during
lowering. On PyTorch 2.13, horizontal fusion limits alone left incorrect
force derivatives on sparse DPA3 graphs and isolated PENNe systems.
The isolated Drude solve runs the detached Anderson iterations in
``enerzyme::drude_equilibrium``. The energy, forces and spring adjoint
remain differentiable in the graph. The periodic mesh uses its own
field evaluation. Its mixed derivatives have a separate functional
VJP test in :file:`test/physics/test_drude.py`.

The Drude layer supplies its CPU compiler options to any enclosing
``ComposableCore``. The builder merges compatible settings with the
Core's own restrictions. ``mp.ops.response.solve_scf`` takes a fixed-point
map and a vector field. In CUDA graph replay it retains the first converged
iterate and updates a device flag for the caller to check. The detached
solution enters the energy evaluation. ``local_spring_correction`` adds
a quadratic in the displacement gradient minus its detached value.
Its value and first derivative vanish. The second derivative carries the
local spring contribution to the force-loss gradient.

For a recipe with isolated references, ``mp.recipe.isolated`` checks each
block for an update of the form ``x + shift`` with a node-independent
shift and zero auxiliary state. An empty neighbor sum cuts the backward
path to its inputs. Multiplication by that zero still has a zero derivative
to the other factor. The compiler retains those node maps in a one-row FX
program and reads weights from the original block. This preserves the
distinction between absent gradients and explicit zeros. If a block fails
the proof, a disconnected copy of each node follows the original schedule.
Inspect ``core.recipe_plan["blocks"][name].get("isolated_shift")`` to see
which blocks use the shared increment.

The shared ZBL screening layer also accepts a symbolic edge count after
radius filtering. On CPU it unrolls the four exponentials when the lower
bound is at least 2,048 pairs. For an unknown count it evaluates the
batched expression, avoiding a graph break on the selected indices.

To reproduce a recipe force check, choose ``dpa3``, ``facto``, ``hyff``
or ``penne`` in the filename. For inference change the mode to
``inference`` to test two additional derivatives of the returned energy.

.. code-block:: shell

   enerzyme audit forces recipe \
       --recipe-config enerzyme/config/recipe_penne.yaml \
       --device cpu --mode training --dtype float64 --atol 1e-8 --rtol 1e-8

On the recorded CPU setup, each of these four configurations captured
one differentiable graph for both modes and precisions. This count
excludes discrete topology preparation and the iterations inside the
Drude custom operator. The mapped comparisons against native weights
run separately on CPU and CUDA. See the results and tolerance settings
in :file:`test/fixtures/validation/recipe_response.json`.

When Dynamo reaches its recompilation limit, the coordinate VJP can run
eagerly. The dual e3nn dispatcher uses the generated FX graph and the
plain spherical harmonics function while ``torch.func`` is active. The
scripted contractions can reproduce the forces while losing part of
their derivatives with respect to the weights. Scripted harmonics can
also try to access storage that transformed CUDA tensors do not expose.
The test in :file:`test/compiler/test_e3nn_codegen.py` exercises this path
independently of Dynamo's cache state. All eight presets using dual
dispatch matched ordinary autograd on CPU and a Tesla V100. The largest
absolute difference in an FP64 force-loss gradient was 4.1e-14.
See :file:`test/fixtures/validation/recipe_so2_flash.json`.

The same dispatcher recognizes a complete partition of an e3nn linear
map's input and internal weights. For consecutive, disjoint slices
:math:`P_1,\dots,P_k` covering the last dimension, the pullback is

.. math::

   \sum_{i=1}^k P_i^\mathsf{T} g_i
     = \operatorname{concat}(g_1,\ldots,g_k).

Replacing separate ``narrow`` calls with one ``split`` per tensor lets
autograd concatenate the adjoints. This avoids a full zero-filled tensor
for every slice. The contraction order and parameter names stay unchanged.
The compiler checks the generated graph, slice widths and offsets against
the irreducible representations and the weight instructions. Gaps,
overlaps, bias, external weights and unrecognized consumers keep the
original graph. Splitting changes the mutation rules for sibling views,
so the rewrite requires read-only uses and a fresh output allocation.

The following CPU example uses the same model, weights, two structures and
squared loss as the recorded checks. Run it from the repository checkout.
Keep the dynamic-shape and scalar capture settings active when executing the
compiled function. The coordinate tensor must require gradients.

.. code-block:: python

    import torch
    from enerzyme.diagnostics.harness import build, make_batch, random_molecules

    torch.manual_seed(142)
    model = build("visnet").float().train()
    batch = make_batch(random_molecules(107, [5, 4], density=0.12), torch.float32)
    batch["Ra"].requires_grad_(True)
    capture = dict(capture_dynamic_output_shape_ops=True, capture_scalar_outputs=True)

    def energy_forces(inputs):
        outputs = model(inputs)
        return outputs["E"], outputs["Fa"]

    with torch._dynamo.config.patch(**capture):
        predict = torch.compile(energy_forces, fullgraph=True)
        energy, forces = predict(batch)
        (energy.square().sum() + forces.square().sum()).backward()

To include the loss inside the graph, compile the following function instead.
A supervised fit can pass its energy and force targets as additional inputs.

.. code-block:: python

    def force_loss(inputs):
        energy, forces = energy_forces(inputs)
        return energy.square().sum() + forces.square().sum()

    model.zero_grad(set_to_none=True)
    with torch._dynamo.config.patch(**capture):
        torch.compile(force_loss, fullgraph=True)(batch).backward()

On CPU with PyTorch 2.13.0, both wrappers preserved all 197 participating
ViSNet parameter gradients and all 223 FreeCG gradients. The unused final-layer
parameters retained :code:`grad is None` (two for ViSNet, three for FreeCG).
For the energy/force wrapper, maximum force errors against eager FP32 were
:code:`4.77e-7` and :code:`1.49e-7`, respectively. Both wrappers also preserved
ViSNet-LSRM's 182 participating gradients and ten absent gradients. Four LSRM
bias tensors had individual FP32 elements outside the recorded tolerance.
The LSRM energy/force wrapper passed all 182 gradients in FP64 with
:code:`atol=1e-10` and :code:`rtol=1e-8`. Its maximum force error was
:code:`2.06e-15`.

QuinNet preserves all 182 participating gradients and both absent gradients
with either wrapper in both precisions at revision :code:`b6796ea`.
The maximum FP64 energy and force errors were each below :code:`7e-16`.
The ordinary fullgraph call on CHGNet at revision :code:`2fa0e3d` stops when
constructing reverse edges from a data-dependent edge count. Per-model
results, tolerances and the independent FP64 controls are recorded in
:code:`test/fixtures/validation/vector_force_inductor_cpu.json`.

Adding an external wrapper
--------------------------

The optional xPaiNN preset in :code:`enerzyme/models/presets/xpainn.py` composes XequiNet's embedding, message/update pairs, and output head. Its defaults live in :code:`enerzyme/models/xpainn/`. The two UMA wrappers load their external models directly. A wrapper should meet the following requirements.

- Lazy or guarded imports so core install still works
- Add package names to :code:`autosummary_mock_imports` in :code:`docs/conf.py` if autodoc cannot import them on RTD
- Clearly state optional dependencies in User Guide and Getting Started
