Developer Guide
===============

This guide is for contributors who modify Enerzyme core: adding models, extending tasks, changing data pipelines, or maintaining docs and tests. It does **not** repeat end-user tutorials in :doc:`/getting_started` or configuration reference in :doc:`/user_guide`. For class-level API details, see :doc:`/api`.

For compiler development, start with
:doc:`/user_guide/models/recipe_tutorial`. It follows an interaction from
YAML through type checking, graph rewrites and gradient verification.
The :doc:`/user_guide/models/recipe` reference covers the full vocabulary.
Use :doc:`/user_guide/models/named_models` to test a binding on the
original model configuration.

Development setup
-----------------

Editable install
^^^^^^^^^^^^^^^^

From the repository root:

.. code-block:: bash

    pip install -e .

This registers the :code:`enerzyme` console script via :code:`setup.py` and exposes the package for local development.

Environment files
^^^^^^^^^^^^^^^^^

Three dependency contexts matter:

- **Runtime** — :code:`setup.py` :code:`install_requires` (NumPy, PyTorch, ASE, RDKit, Lightning, etc.)
- **Development** — :code:`requirements.yaml` at the repo root (conda env for day-to-day coding; see :doc:`/getting_started/installation`)
- **Documentation** — :code:`docs/requirements.yaml` (Sphinx, pydata theme, editable install for autodoc)

For a first-time contributor setup, follow :doc:`/getting_started/installation`, then install in editable mode as above.

Optional dependencies
^^^^^^^^^^^^^^^^^^^^^

Not every contributor needs all optional stacks. Install only what your change touches:

- **PhysNet parity tests** — TensorFlow 1.x compatibility mode and the reference PhysNet package
- **XPaiNN** — :code:`XequiNet` and its transitive deps
- **PLUMED workflows** — :code:`py-plumed` and a PLUMED-enabled build
- **QM annotation** — TeraChem executable/license, RDKit formal charges
- **Bond assignment** — QuantumPDB-style PDB inputs and template SDFs
- **Server mode** — Flask/Waitress (already in core :code:`install_requires`)

Smoke test after setup:

.. code-block:: bash

    python -c "import enerzyme; print(enerzyme.__file__)"
    enerzyme -h
    enerzyme train -h
    enerzyme predict -h
    enerzyme simulate -h

Repository map
--------------

CLI and command wrappers
^^^^^^^^^^^^^^^^^^^^^^^^

:code:`enerzyme/cli.py` defines argparse subcommands and dispatches to thin wrapper classes:

- :code:`train` → :code:`enerzyme/train.py` (:code:`FFTrain`)
- :code:`predict` → :code:`enerzyme/predict.py` (:code:`FFPredict`)
- :code:`simulate` → :code:`enerzyme/simulate.py` (:code:`FFSimulate`)
- :code:`extract` → :code:`enerzyme/extract.py` (:code:`FFExtract`, reuses :code:`FFPredict`)
- :code:`collect` → :code:`enerzyme/collect.py` (:code:`FFCollect`)
- :code:`annotate` → :code:`enerzyme/annotate.py` (:code:`QMAnnotate`)
- :code:`bond` → :code:`enerzyme/bond/bond.py`
- :code:`listen` / :code:`request` / :code:`kill` → :code:`enerzyme/listen.py`, :code:`enerzyme/request.py`, HTTP shutdown helper in :code:`cli.py`

Core packages
^^^^^^^^^^^^^

- :code:`enerzyme/data/` — dataset loading, standard fields, transforms, HDF5 preload cache (:code:`DataHub`, :code:`FieldDataset`)
- :code:`enerzyme/models/` — architecture cores, layer stack, :code:`ModelHub`, loss registration
- :code:`enerzyme/tasks/` — training, metrics, simulation, extraction, server, splitting, active-learning picking
- :code:`enerzyme/qm/` — QM driver adapters for :code:`annotate`
- :code:`enerzyme/bond/` — PDB bond-order assignment
- :code:`enerzyme/utils/` — logging, YAML I/O (:code:`YamlHandler`)

Reference YAML configs live in :code:`enerzyme/config/`. After training, the resolved :code:`config.yaml` in the output directory is the canonical model config for :code:`predict` and :code:`simulate`.

Runtime architecture
--------------------

Enerzyme is YAML-driven. User-facing behavior is defined by config sections; Python classes implement those sections.

.. code-block:: text

    enerzyme <command> -c config.yaml -o out/
        -> YamlHandler.read_yaml()
        -> DataHub / Trainer / task-specific wrapper
        -> ModelHub (for train) or loaded checkpoints (for predict/simulate/extract)
        -> artifacts under out/

Training path (:code:`FFTrain`):

.. code-block:: text

    config.yaml
        -> DataHub(dump_dir=out/, **Datahub)
        -> Trainer(out_dir, Metric, **Trainer)
        -> ModelHub(datahub, trainer, **Modelhub)
        -> FF_single / FF_committee.train() or .active_learn()
        -> out/config.yaml, processed_dataset_<hash>/, FFxx/, logs/

Prediction and simulation load the saved model config (:code:`-mc` or default :code:`model_dir/config.yaml`), rebuild active models, and run task code without retraining.

.. note::

   Treat YAML schema and output directory layout as **public contracts**. External workflows (including `Enerzymette <https://github.com/Benzoin96485/Enerzymette>`_) depend on checkpoint names, :code:`config.yaml`, and per-iteration folder names documented in :doc:`/user_guide/workflows/active_learning`.

Configuration development rules
-------------------------------

YAML handling
^^^^^^^^^^^^^

:code:`enerzyme/utils/config_handler.py` loads YAML into :code:`addict.Dict` objects. Training writes the resolved config back to :code:`out/config.yaml` at startup.

When adding or renaming a config field:

1. Add a default or example in the relevant file under :code:`enerzyme/config/`
2. Wire the field in the consumer (wrapper class or :code:`tasks/*` module)
3. Document semantics in :doc:`/user_guide` (user-facing) or this guide (developer-facing)
4. Add a smoke test or minimal pytest case if behavior is non-trivial

Config section ownership
^^^^^^^^^^^^^^^^^^^^^^^^

- :code:`Datahub` — consumed by :code:`DataHub`; may be partially overridden in predict/extract configs
- :code:`Modelhub` — consumed by :code:`ModelHub` (train) or model rebuild (predict/simulate/extract)
- :code:`Trainer` / :code:`Metric` — training loop, early stopping, committee, active learning
- :code:`Simulation` / :code:`System` — :code:`enerzyme/tasks/simulator.py`
- :code:`Extractor` — :code:`enerzyme/tasks/extractor.py`
- :code:`Supplier` / :code:`QMDriver` — :code:`enerzyme/annotate.py`

Backward compatibility
^^^^^^^^^^^^^^^^^^^^^^

- **Published releases** — avoid breaking existing YAML keys or artifact paths without a migration note
- **Unreleased :code:`devel` branch** — schema changes may land directly, but update reference YAML and docs in the same PR

Data pipeline extension points
------------------------------

Standard fields
^^^^^^^^^^^^^^^

Registered in :code:`enerzyme/data/datatype.py` (:code:`N`, :code:`Ra`, :code:`Za`, :code:`E`, :code:`Fa`, :code:`Qa`, :code:`Q`, :code:`M2`, etc.). See :doc:`/user_guide/concepts/units_and_fields`.

Custom fields
^^^^^^^^^^^^^

Register under :code:`Datahub.fields` with :code:`is_atomic: true/false`. Map raw dataset keys via :code:`features` and :code:`targets`.

Transforms
^^^^^^^^^^

:code:`enerzyme/data/transform.py` applies dataset-level and global transforms during preload. Common developer touchpoints:

- :code:`negative_gradient` — sign flip for QC gradients
- :code:`atomic_energy` / :code:`total_energy_normalization` — energy offsets

Preload cache
^^^^^^^^^^^^^

:code:`SingleDataHub` hashes data path, neighbor-list mode, and transform settings into :code:`processed_dataset_<hash>/` with :code:`pre_transformed.hdf5` and :code:`datahub.yaml`. Changing hash inputs invalidates the cache — document this when adding transform keys.

Checklist: new data field or transform
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. Register type in :code:`datatype.py` if it is a new standard name
2. Ensure loader supports the source format (:code:`pickle`, :code:`npz`, :code:`aselmdb`, or HDF5 cache)
3. Add transform logic in :code:`transform.py` if preprocessing is required
4. Update :code:`train.yaml` example and :doc:`/user_guide/data/datahub_reference`
5. Run :code:`enerzyme collect -c <yaml> -o <out>` to validate mapping without training

Model development
-----------------

Layer stack
^^^^^^^^^^^

The architecture registry in :code:`enerzyme.models.ff` resolves the preset.
:code:`enerzyme.models.pipeline` builds its ordered :code:`layers` list.

- :code:`get_ff_core(architecture)` returns :code:`Core`, :code:`DEFAULT_BUILD_PARAMS`, :code:`DEFAULT_LAYER_PARAMS`
- :code:`build_model()` instantiates each layer by name from :code:`enerzyme/models/layers/`
- Physics and readout layers (:code:`ChargeConservation`, :code:`ElectrostaticEnergy`, :code:`EnergyReduce`, :code:`Force`, :code:`ShallowEnsembleReduce`, etc.) are composed around the architecture :code:`Core`

:code:`ModelHub` creates :code:`FF_single` or :code:`FF_committee` per active entry in :code:`internal_FFs` / :code:`external_FFs`.

Adding an internal architecture
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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
can be reproduced with :code:`scripts/bench_rotations.py`.

The registry retains the original checkpoint-compatible defaults. The rotation
tests select :code:`equivariant_mode=True`
for AllScAIP, :code:`copy_major=True` in both EquFlashV2 nonlinearities, and
the analytic electrostatics backend for MACE-Polar. The default EquFlashV2
and MACE-Polar configurations reproduce rotation residuals present in the
pre-refactor models.

The EquFlashV2 recipe selects the copy-major order explicitly. In a
seeded FP64 check, rotating the same ten atoms changed the historical
model's energy by up to 0.00937. With both gates in copy-major order the
maximum difference was below 9 × 10⁻¹². Both recipe layouts reproduce
their corresponding native outputs and derivatives. Keep the layout
with the weights when comparing checkpoints. See
:file:`test/fixtures/validation/recipe_so2_flash.json` for the rotation,
reflection and force checks.

The paired GPU measurements in :code:`test/fixtures/bench_gpu/` cover the
three acceptance systems in both precisions. Run
:code:`python scripts/report_eager_gates.py` to summarize the archived ratios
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

   (cd "$BASELINE_TREE" && python scripts/snapshot_cores.py --only schnet --out "$SNAPSHOT_DIR")

.. code-block:: shell

   python scripts/bench_frozen_compile.py --model-tree "$BASELINE_TREE" --snapshot "$SNAPSHOT_DIR/schnet.pt" --precision float64 --out baseline.json
   python scripts/bench_frozen_compile.py --model-tree . --snapshot "$SNAPSHOT_DIR/schnet.pt" --precision float64 --out candidate.json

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

   python scripts/bench_frozen_compile.py --compare-main baseline.json candidate.json --reference-grads baseline.pt candidate.pt --out comparison.json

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

   PYTHONPATH=. python scripts/check_compiled_forces.py mattersim --dtype float64
   PYTHONPATH=. python scripts/check_compiled_forces.py chgnet --dtype float64 --prepared-energy-forces
   python -m scripts.check_compiled_forces recipe --recipe-config enerzyme/config/recipe_m3gnet.yaml --dtype float64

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
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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
and restart optimizer history. See :file:`test/test_radial_stack.py`.

The recursive product tests check unused gradients as well as their
values. Adjacent degree mixes and products can exchange lists of tensors
directly. Concatenating and slicing would connect unused degrees to the
loss and produce a zero gradient where the native model has no gradient.
The orbital tests perturb the initially zero mappings and cover a change
of distance basis and cutoff. See :file:`test/test_recipe_grace.py`,
:file:`test/test_recipe_reann.py` and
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
The DPA4C checks excite initially zero matrices. Use ordinary
``torch.compile`` when all edges might disappear at the radius filter.
It prepares the discrete selection before tracing the coordinate VJP.
With ``fullgraph=True`` and a symbolic edge count, an empty reduction can
materialize zero gradients for otherwise unused weights, affecting optimizers
that apply weight decay.

DPA3 CPU force training and PENNe CPU force training and inference use
``cpp.max_horizontal_fusion_size=1`` and ``max_fusion_size=1`` during
lowering. On PyTorch 2.13, horizontal fusion limits alone left incorrect
force derivatives on sparse DPA3 graphs and isolated PENNe systems.
The isolated Drude solve runs the detached Anderson iterations in
``enerzyme::drude_equilibrium``. The energy, forces and spring adjoint
remain differentiable in the graph. The periodic mesh uses its own
field evaluation. Its mixed derivatives have a separate functional
VJP test in :file:`test/test_drude.py`.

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

   python -m scripts.check_compiled_forces recipe \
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
The test in :file:`test/test_e3nn_codegen.py` exercises this path
independently of Dynamo's cache state. All eight presets using dual
dispatch matched ordinary autograd on CPU and a Tesla V100. The largest
absolute difference in an FP64 force-loss gradient was 4.1e-14.
See :file:`test/fixtures/validation/recipe_so2_flash.json`.

The following CPU example uses the same model, weights, two structures and
squared loss as the recorded checks. Run it from the repository checkout.
Keep the dynamic-shape and scalar capture settings active when executing the
compiled function. The coordinate tensor must require gradients.

.. code-block:: python

    import torch
    from scripts.core_harness import build, make_batch, random_molecules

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
^^^^^^^^^^^^^^^^^^^^^^^^^^

The optional xPaiNN preset in :code:`enerzyme/models/presets/xpainn.py` composes XequiNet's embedding, message/update pairs, and output head. Its defaults live in :code:`enerzyme/models/xpainn/`. The two UMA wrappers load their external models directly. A wrapper should meet the following requirements.

- Lazy or guarded imports so core install still works
- Add package names to :code:`autosummary_mock_imports` in :code:`docs/conf.py` if autodoc cannot import them on RTD
- Clearly state optional dependencies in User Guide and Getting Started

Work outside the Core
^^^^^^^^^^^^^^^^^^^^^

Use ``python -m scripts.profile_layers --inventory --out inventory.json``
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

**Reusable computations**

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

**Compiling a built pipeline**

Run ``python -m scripts.audit_coverage --probe-rbf --out coverage.json``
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

**Checking whether a recipe can replace native blocks**

Run ``python -m scripts.audit_recipe_migration --probe-device cpu --out migration.json``
to compare the named default stacks with each corresponding example.
Specify preset names to restrict the scan. Optional force probes apply
only to bound presets. Use ``--probe-device cuda`` for a CUDA probe.
Pass ``--core-params`` with a JSON object to exercise a particular Core
configuration on both sides of a comparison. For example, run

.. code-block:: shell

   python -m scripts.audit_recipe_migration tace --core-params '{"tensor_basis":"cartesian"}' --probe-device cpu
   python -m scripts.check_compiled_forces tensornet2 --block-backend recipe --core-params '{"equivariance_group":"SO(3)"}' --probe-charge-spin

The migration command accepts one preset when overriding Core options.
The separate :file:`test/fixtures/validation/tucip.json` records the
cloud model. Its named, bound and YAML forms use the same checkpoint
keys and optimizer order. See :doc:`user_guide/models/tucip` for
topology preparation and measured CPU and GPU results.

**Choosing a moving-site representation**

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

**Reusing the cloud operators**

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

**Choosing a contraction path**

See :ref:`recipe-indexed-contractions` for the syntax. The typed
representation in ``mp.recipe.contractions`` keeps the row domain
separate from the spatial and channel axes. ``check`` validates the
index incidence and canonicalizes spatial names. ``from_op`` exposes
compatible existing gates, dot products and Cartesian contractions.
The generic executable path reshapes each row to its logical axes.
For three factors it selects the smallest intermediate by element
count, accounting for singleton channels. This local estimate excludes
strides and kernel launch costs.

The static ``contract_kernel`` rule recovers scalar gates, Cartesian
products and head operations. Ordinary downstream rewrites can then
eliminate private gathers. The quadratic form implementation locates
the two vector factors by their row and column indices. It also
serves Gaussian directional variances. The SO(2) component norm
uses the same component reduction as the sparse attention backward.

A reduction can move inside a bilinear product when one input is
constant within each destination row. For example,
:math:`\sum_{e:i(e)=n} x_n^\mathsf{T} y_e = x_n^\mathsf{T}\sum_{e:i(e)=n} y_e`.
The row proof requires a private product and a private gather indexed
by the reduction target. The scalar gate rules reuse that proof.
For ``sum_triplets`` the target is the outgoing edge. Reassociation can
change rounding and require a wider accumulator, so ``factor_contraction``
is an algebra search candidate with a workspace estimate. A free index
retains its position even when the result is a vector or a dyad. An
empty scatter must retain absent parameter gradients. The regression tests
in :file:`test/test_recipe_indexed.py` cover both operand positions,
multi-user barriers, rotations, force training and policy replay.

During search, the local kernel substitutions form a single choice.
The planner checks the type and layout of each product separately
but skips arbitrary subsets of those substitutions. Downstream
gather and reduction rules can still compete. With algebra enabled,
the two examples above used to exhaust a budget of 128 alternatives.
Grouping the local choices left 27 alternatives for ``indexed_attention``
and 23 for ``order_attention``. Each retained the six rewrite families
seen in its original search.

To inspect mathematical coverage, run the preset audit.

.. code-block:: bash

   python -m scripts.audit_coverage --contractions --out coverage.json

The audit counts products once per checked block definition, before
fusion. Look up the equations in ``presets.<name>.contractions``, or in
``recipes.examples.<example>.contractions`` for a standalone program.
For instance the two ``ihd,ihd->h`` sites in ``order_attention`` measure
different orders. Scheduling that block twice still yields two sites.

Of 65 default presets built with the recipe backend, 55 expose a
supported product. The 1,052 reported equations include 946 local
products, 60 Clebsch–Gordan products, 16 terms of symmetric
polynomials and 30 contractions inside Gaussian overlaps. See
``contraction_families`` in the summary. The 502 angular coupling
paths are counted separately in ``coupling_paths``. Several paths
can contribute to a single output term. ``repeated_cg_inputs`` counts
additional paths reading an already used ordered pair of input slots
within one operator, broken down by operation. This describes potential
reuse even for weight layouts without an executable sharing rule.
The default presets have 117 such repeated reads across nine architectures.
Of these, 17 occur in ``sparse_cg``. Inspection of generated e3nn 0.5.6
graphs shows that 47 other outer products already feed two projections
each (32 in EquFlash, 12 in Equiformer and three in TACE). Specialized
paths can also avoid forming a full outer product. Inspect the lowered
graph before assigning a cost to a repeated read.

``weighted_projection_groups`` counts pairs of input slots with more
than one output path and a channel-preserving weight matrix. The 65
presets contain 80 such pairs with dynamic weights and four with shared
weights. EquFlash has 56 dynamic pairs. Equiformer has 12 dynamic and
four shared pairs. The remaining 12 dynamic pairs occur in BOTNet,
MACE, MACE-Polar, NequIP and TACE. Counting pairs here differs from
counting extra reads because one pair may have three or more outputs.

**Lowering composite products**

The :ref:`composite product report <recipe-composite-products>` and
the planner use ``mp.recipe.products.Coupling``. The ordered paths
come from the instruction generators used by the native modules.
Keep the slots separate until all offsets are assigned. For example,
``scalar_harmonics()`` pairs the output degree with its radial slot.
The lowering permutes views of the weights and skips the full angular
edge message. It requires a unique normalized scalar path for every
output slot.

For a square, two paths with inputs in opposite order and the same
accumulator contribute a single effective coefficient tensor

.. math::

   D_{ijk} = w_a C^{(a)}_{ijk} + w_b C^{(b)}_{jik}.

The ``exchange_cg`` candidate forms this tensor before contracting
over nodes and channels. Both normalized weights and both saved
coefficient tensors take part in the calculation. This preserves
the sign of a reversed angular coupling and works with independently
loaded buffers. Shared storage of the two inputs must follow from
the same graph definition. Matching dimensions or equal output
degrees in separate slots do not justify a merge.

The ``shared_cg`` rule eliminates a different common subexpression.
Let :math:`u` be a channel and :math:`a,b` the ordered input slots.
For every group of paths reading this pair, form

.. math::

   P_{nu,ij} = x^{(a)}_{nui} y^{(b)}_{nuj}, \qquad
   [Z^{(1)}\,\ldots\,Z^{(s)}] =
      P [C^{(1)}\,\ldots\,C^{(s)}].

Flatten the magnetic pair :math:`ij` into the contraction axis. Split
the projected columns at the original output widths, apply each path
weight and add to the corresponding accumulator. If exchange was folded
first, use :math:`D` for those paths with both weights already included.
The schedule stores only indices. Every invocation reads the current
buffers and parameters. Groups with one path retain their original
contraction order.

In the first GRACE tower the 42 paths use 25 ordered slot pairs.
After exchange folding there are 27 contributions and 15 pairs.
``pair_groups`` in ``mp.equivariant.cg`` supplies the same grouping
for reporting, workspace accounting and execution. Charge the concatenated
coefficient bank once and the outer product and projected columns
per channel per row. The row domain determines whether to multiply by
the number of nodes or the block's edge count.

For repeated bilinear forms, ``share_outer`` identifies the ordered
pair of vector operands from their index incidence. It inserts one
dyad before the first use and leaves each matrix read in place. In
Gaussian overlap the dyad stays inside the pair operator. The existing
specialized fixed-graph kernel retains priority when available.
These algebraic choices account for temporary storage and require
calibration for replay.

:file:`test/fixtures/validation/composite_products.json` records the
initial numerical checks and timings for exchange folding alone.
The expanded comparison in
:file:`test/fixtures/validation/shared_cg_replay.json` also tests
shared projections. To run the named preset on independent molecules
and on successive molecular dynamics frames, use

.. code-block:: bash

   python -m scripts.calibrate_layers --only grace --block-backend recipe \
     --device cuda --dtype float32 --atoms 64 --holdout-seeds 81 102 41 63 73 113 941 1016 \
     --algebra --expected-calls 500 --repeats 10 --replay --out grace.json
   python -m scripts.calibrate_layers --only grace --block-backend recipe \
     --device cuda --dtype float32 --hcg-frame 0 --holdout 1 2 3 4 5 6 \
     --workspace-mib 128 --algebra --expected-calls 500 --repeats 10 --replay --out md.json

Seeds 941 and 1016 have the same edge count as calibration seed 25.
All six other seeds changed it. On these six molecules the policy
selected the independently measured combination of ``exchange_cg``
and ``shared_cg``. The edge reduction remained unchanged. End-to-end
energy and force speedups over the unmodified graph ranged from 1.31
to 1.39 on a single CPU thread in FP64 and from 1.44 to 1.45 on a
V100 in FP32. In a separate test against exchange folding alone,
shared projection improved the paired median by factors of 1.10 to
1.16 on CPU and 1.20 to 1.21 on CUDA. That comparison used 32 and
128 atoms, both frozen inference and backpropagation through forces.

In the two-layer GRACE preset, one additional product operates on
edges. ``Rule.node_subset`` lets the search rematch only node sites
when a group spans both domains. The 32-atom search measured 11 graphs.
Both devices selected the mixed group at 710 edges and the node group
at 654, 656 and 732 edges. In a separate MACE recipe run, changing the
edge count left no eligible graph. On CUDA its node candidate needed
1,273 calls to recover the startup cost, beyond the 500-call horizon.

On the 545-atom HcgC trajectory, frame zero had 31,082 directed edges.
All six held-out frames had different counts from frame zero. On the
V100 they passed verification and replayed both node rules. The median
frame time fell from 40.95 to 28.38 ms and the median CUDA peak fell
from 397.91 to 364.18 MiB. On one CPU thread with FP64 inputs the
median fell from 1,039.42 to 903.24 ms. The CPU calibration skipped
one mixed candidate that exceeded 128 MiB of estimated workspace.
These measurements use initialized weights. They check numerical
agreement and execution cost. No profile is installed by these experiments.

The ``projection_probe`` section of the same fixture asks whether two
projections of an outer product already shared by e3nn can also share
a matrix multiplication. It tests the 256-channel shapes observed in
EquFlash, with separate row weights applied after projection. On the
V100 the FP32 forward speed ratio ranged from 0.94 to 1.25. Including
the vector-Jacobian product gave 1.06 to 1.10. These are isolated
operator timings. The following measurements exercise the complete
energy and force pipeline.

.. _recipe-uvu-projection:

**Multi-output projections with independent weights**

The ``uvu`` channel mode keeps the left channel ``u`` and sums over the
right channel ``v``. Write ``e`` for an edge, ``p`` for an instruction
and :math:`s(p)` for its destination slot. For a fixed pair of input
slots, the contribution to that slot is

.. math::

   Z^{s(p)}_{euk} \mathrel{+}=
       \sum_{vij} X_{eui} Y_{evj} C^p_{ijk} W^p_{euv}.

The coefficient includes the path normalization. Shared weights omit
the ``e`` axis. Each instruction keeps its own contiguous block of
:math:`u\times v` weights even when another instruction writes the
same slot. ``Coupling.weighted_groups()`` groups by ordered input slots
and carries the path number, weight offset, output slot and magnetic
dimension. Matching degrees alone do not establish that two slots
hold the same data. See :ref:`recipe-weighted-paths` for a sparse
example in which radial order and output order differ.

Concatenate the columns of :math:`C^p` across paths, then compare two
orders of evaluation for each group.

* ``project_uvu`` forms :math:`X_{eui}Y_{evj}` once and projects the
  flattened :math:`ij` axis to all magnetic columns together.
* ``factor_uvu`` first contracts :math:`Y_{evj}` with the concatenated
  matrix along :math:`j`. A batched matrix product then contracts
  :math:`X_{eui}` along :math:`i`. This avoids the full outer product.

Both split the result into path views, apply the independent weights
and accumulate in instruction order. The schedule contains indices
and sizes. The code reads the live coefficients, normalization and
shared weights on each call, including after a checkpoint reload.
Specialized scalar paths use the corresponding scalar product or
normalized identity. The Equiformer binding adds its separately owned
radial offset before either schedule. An incompatible instruction
layout or missing coefficient buffer declines the candidate and runs
the original module.

Search offers each order on all matching blocks and on a prefix to
bound temporary storage. A second order can cover the remaining
blocks. To bound the search, prefixes and mixed schedules are tried
on the original and greedy graphs. Full schedules can combine with
other rewrites throughout the search. The estimate counts packed
coefficients and row-dependent
intermediates, including the extra weight reduction for multiple
right channels. Runtime measurements also check peak allocation.
Edge schedules require a matching neighbor count.

.. code-block:: bash

   python -m scripts.calibrate_layers --only equiformer --block-backend recipe \
       --device cuda --dtype float32 --atoms 36 --mode frozen --algebra \
       --max-variants 12 --workspace-mib 64 --expected-calls 500 \
       --repeats 8 --holdout-seeds 245 81 --replay --out local.json

See :file:`test/fixtures/validation/weighted_projections.json` for the
per-case settings, verification errors and independent geometries.
The table uses independent geometries with the same edge counts as
calibration. It compares median FP32 step times in milliseconds before
and after applying the saved policy. Frozen steps include energy and
forces. Training steps also backpropagate the energy and force loss.
The CPU used one Xeon Gold 6248 thread. CUDA used a V100. Weights
were initialized with seed 241.

.. list-table::
   :header-rows: 1

   * - Preset
     - Device and mode
     - Atoms / edges
     - Schedule
     - Plain ms
     - Replay ms
     - Budget MiB
   * - EquFlash
     - CPU frozen
     - 8 / 56
     - ``factor_uvu``
     - 503.89
     - 317.94
     - 512
   * - EquFlash
     - CUDA frozen
     - 12 / 128
     - ``project_uvu``
     - 143.15
     - 134.39
     - 512
   * - EquFlash
     - CUDA train
     - 8 / 56
     - ``project_uvu``
     - 413.48
     - 366.87
     - 256
   * - Equiformer
     - CPU frozen
     - 36 / 608
     - Reference
     - 84.91
     - 86.47
     - 64
   * - Equiformer
     - CUDA frozen
     - 36 / 608
     - ``project_uvu``
     - 51.90
     - 47.59
     - 64
   * - Equiformer
     - CUDA train
     - 8 / 52
     - ``project_uvu``
     - 138.81
     - 131.39
     - 256

EquFlash used the same projection order in eight blocks. At 128 edges
the compiler estimated 324.1 MiB of workspace. CUDA peak allocation rose
from 349.32 to 377.47 MiB. Equiformer projected five sites, including
the degree embedding and two shared value products. The CPU policy
kept the reference for Equiformer.

A separate 32-atom EquFlash case at 710 edges failed verification on
seed 207. The largest absolute FP64 force component on that geometry
was about 8,732. Across eight FP32 evaluations even the unmodified
graph varied by up to 0.000270 in the elementwise metric, above the
0.0001 tolerance. The corresponding variation on calibration seed 25
was 0.00000573. Replaying with ``--holdout-seeds 207 81`` disabled
all five candidates in that profile. The failure is included in the
fixture and excluded from the timing table.

.. _recipe-full-projection:

**Full channel products and neighbor sums**

For ``uvw``, the output has an independent multiplicity ``w``.
Let :math:`A^p_{euvk}=\sum_{ij}X_{eui}Y_{evj} C^p_{ijk}`.
For receiver :math:`n`, a shared map can move outside the sum,

.. math::

   Z^{s(p)}_{nwk} \mathrel{+}=
   \sum_{uv} W^p_{uvw}\left(\sum_{e\to n} A^p_{euvk}\right).

``reduce_product`` pools the concatenated angular columns of an
ordered pair before applying these shared channel maps. For a dynamic
map :math:`W^p_{euvw}`, the channel contraction must stay inside the
edge sum. The compiler groups paths by their left input slot, weights
them, pools one group at a time and restores the declared output order
on the destination rows. This also works for multi-output ``uvu``
products. A scalar envelope can multiply the narrower input before
projection. The choice preserves a shared weight bank and avoids
allocating an edge copy of every weight. ``Dataflow.private`` guards
both the product and any absorbed envelope. Source- and destination-row
workspace estimates use their respective domains.

``project_uvw`` also handles products without a sum. The report field
``channel_mix`` and the audit's ``full_channel_products`` distinguish
the following cases.

* ``species`` uses integer labels only for the one-hot table supplied
  by the graph. This selects a matrix per atom for MACE and BOTNet.
* ``unit`` eliminates a single scalar generated by ``ones``, as in
  the standalone Equiformer recipe.
* ``scalar`` multiplies by a supplied scalar before applying the
  shared channel matrix. The Equiformer binding reads the live
  attribute, applies the original biases and keeps the gate separate.
* ``dense`` contracts all scalar attributes with the weight bank
  before acting on the left features. This keeps derivatives with
  respect to learned embeddings such as those in NequIP.
* ``shared`` and ``row`` retain general angular coupling. See
  :ref:`recipe-full-channels` for a complete dynamic example.

The two orders have different costs. On a V100 with 12 atoms and 128
edges, EquFlash selected ``project_uvu``. With 64 atoms and 1,958 edges
it selected ``reduce_product`` during calibration. On holdout seed
941, frozen FP32 energy and force time fell from 210.44 to 199.65 ms,
and CUDA peak allocation fell from 2,634.41 to 2,615.80 MiB. The search
used a 6,144 MiB workspace budget. At 1,720 edges the policy reverted
to the reference, whose repeated evaluation exceeded the tolerance.
Seed 1016 at 1,958 edges also failed verification with the selected
graph, so replay rejected the entire 64-atom FP32 inference profile.
At 64 atoms the FP32 training reference failed the gradient repeat
check. Treat training and inference as separate workloads.

On the same 1,958-edge holdout in FP64, EquFlash training took
1,293.98 ms per step with the original graph and 993.60 ms with
``reduce_product`` at eight sites. This includes backpropagation
through both energies and forces. CUDA peak allocation fell by
811 MiB. The largest elementwise error across 66 parameter gradients
on seed 941 was :math:`3.33 \times 10^{-13}`, below the FP64
tolerance of :math:`10^{-8}`. A second holdout with the same number
of edges (seed 1016) failed the gradient check at
:math:`6.08 \times 10^{-5}`. The replay guard therefore rejects
this training profile. The initialized model produces a maximum
absolute force component above 3.6 million on seed 1016. Across
eight FP64 reference evaluations, the largest elementwise gradient
variation reached :math:`1.10 \times 10^{-4}`. PyTorch deterministic
mode made four reference evaluations agree exactly. Even in that mode,
the fused graph differed from the reference by
:math:`8.11 \times 10^{-5}`. Reproducible execution alone cannot
guarantee that a reordered contraction passes the gradient check.
To include both holdouts, run

.. code-block:: bash

   python -m scripts.calibrate_layers --only equflash --block-backend recipe \
       --mode train --device cuda --dtype float64 --atoms 64 --holdout-seeds 941 1016 81 \
       --replay --algebra --max-variants 7 --workspace-mib 11500 \
       --expected-calls 500 --repeats 8 --out local.json

On one CPU thread the MACE policy combined ``project_uvw`` with
``factor_uvu``. The 32-atom holdout fell from 18.15 to 17.26 ms.
NequIP kept its original graph. Transferring a BOTNet node projection
to a different edge count slowed one run from 12.83 to 13.63 ms.
On the GPU, the dynamic example combined ``degree_modulate_sum``
and ``project_uvw`` at 504 edges (6.19 to 5.73 ms). Its CPU search
kept the reference. The models used initialized weights. See
:file:`test/fixtures/validation/channel_mixing.json` for controls,
error checks and the cost of competing schedules.

:file:`test/fixtures/validation/indexed_contractions.json` records two
paired FP32 energy and force benchmarks on a V100 at 64, 216 and 384
atoms. The static plan includes all enabled recipe rewrites. Relative
to unoptimized execution, the median paired speedups ranged from
1.16 to 1.18 across the two examples. Selecting just the new
``factor_contraction`` in the indexed example reduced the extra peak
allocation by 6.5–7.1% and took about 1% longer. Calibrate on the
intended device before selecting it.

**Extending fixed graph execution**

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

The results in :file:`test/fixtures/validation/recipe_migration.json`
cover 67 named examples. The ``unbound`` and ``missing`` lists are both empty.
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

All 65 named defaults pass strict checkpoint loading in both directions
with ``block_backend: recipe``. The CPU migration probe checks energy,
forces, parameter gradients and gradient participation in FP32 and FP64.

The migration report also distinguishes the bound rewrite search from
the independent YAML examples. ``without_rewrite_search`` lists adapters
with a fixed lowering. ``without_rewrite_candidate`` lists searchable
programs for which the search found no alternate execution. Each
``bound.rewrite_search`` records the operations encountered and whether
the algebra search reached its limit of 128 variants. These counts
describe the actual program after cutting the native embedding and head
boundaries. All 64 defaults in that report have at least one candidate. Twelve hit the
limit. Use calibration on the target device before enabling an alternative.

**Multiple calls per interaction**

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

**Borrowed geometry and attention**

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

**Neighborhood embeddings, triplets and Cartesian shells**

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

**Local environments, product ladders and orbital updates**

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

**Residual stacks and packed moments**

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

**E2Former bindings**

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

**Checking the SO(2) bindings**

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

**Binding attention, descriptors and cluster products**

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

**Vector attention, matrix updates and Cartesian products**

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

**Checking the four additional tensor-product bindings**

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

**Tracking dependencies through multiple layers**

``mp.dataflow.Dataflow`` records the defining operation seen at each
input. Assignments that reuse a field name have distinct versions.
The recipe optimizer requires a private result for any intermediate
it removes. Returning a value counts as a use. A layer plan checks that
the current short-range distance and cutoff still have the same definition.
The plan's ``pair_spans`` describe the inclusive positions of two
compatible energy laws. The second calculation may move earlier only
if no intervening operation writes an input, reads its output or writes
the same output. Field aliases are resolved before this check. Unknown
effects, dynamic energy collectors and instrumented layers act as barriers.
Execution repeats the checks and publishes the two outputs at the
original positions, preserving field insertion order.

``scripts/bench_layer_fusion.py --interleave-dipole`` places the dipole
between electrostatics and dispersion in both models. The benchmark
checks the dipole and both atomic energies in addition to total energy,
forces and gradients. See ``recipe_contractions.json`` for the three
HcgC frames, cold calls and separate window-only control.

**Deciding which rewrites to run**

``mp.calibration.calibrate_layers`` discovers candidates on a real batch,
then tries each candidate with an identical PyTorch RNG state.
The default timing control leaves exact cutoff reuse enabled on both sides.
Training differentiates a loss on energy and forces, including the mixed
derivatives. Compare outputs, the set of participating weights and the
gradients of each parameter separately. A backend that falls back during
validation cannot provide evidence of a speedup. The exponential Gaussian
and Drude implementations acknowledge dispatch on the current layer through
a context variable scoped to its invocation. This keeps the module's own
forward routine, aliases and hooks in place.

``mp.fusion_cost.FusionPolicy`` takes a versioned JSON profile. Targets
include CPU model, thread count, PyTorch version, precision and determinism.
CUDA adds device name, compute capability, multiprocessor count, device
memory and runtime version. Equivalent devices can share a record across
ordinals. The workload includes a digest of module types, parameter shapes,
block schedule and recipe plan at installation, plus mode, autograd,
input dtype, shape, strides and rule-specific features at execution.
Reinstall the plan after editing the model structure. The digest excludes
learned values. A profile is local evidence for the sampled geometry,
weights and software build. Recheck it after code or weight changes.

For each paired observation let :math:`d_i=t_{plain,i}-t_{candidate,i}`.
Require a strict majority of positive differences. Discount the median
difference by one median absolute deviation to obtain :math:`s`. Reject
nonpositive savings. The startup charge :math:`c` is the positive part
of the first candidate time minus its warm median. A run of :math:`n`
matching calls must satisfy :math:`ns>c`. The decision also checks the
estimated workspace and measured additional CUDA peak separately. These
tests apply per candidate. Combined effects, total peak memory and the
cost of compiling again for another specialization require a full replay.
No forward invokes a timer or fits a device-specific curve.

.. _numerical-diagnosis:

**Diagnosing numerical differences**

Use ``scripts.diagnose_numerics`` to investigate a rejected rule without
writing a profile. It selects the isolated candidate with the most sites
for that rule within the search budget. A tie between different plans,
a missing candidate or a fallback raises an error. The rest of the model
uses the same calibration baseline on both sides. For example, run

.. code-block:: bash

   python -m scripts.diagnose_numerics --mesh-side 3 --dtype float32 \
       --operation drude_mesh_field --fp64-anchor --out mesh.json
   CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m scripts.diagnose_numerics \
       --only equflash --device cuda --dtype float64 --deterministic \
       --atoms 64 --seed 1016 --operation reduce_product --max-variants 7 \
       --workspace-mib 11500 --loss forces --out force.json

The first command runs periodic PENNe on CPU. The second runs a large
synthetic training example that can require several GiB of device memory.
For an existing checkpoint, use the Python interface on a representative
batch, with autograd enabled and the model in its intended mode.

.. code-block:: python

   from scripts.diagnose_numerics import diagnose

   report = diagnose(model, batch, "project_uvu", repeats=4, fp64_anchor=True)
   print(report["comparison"]["gradients"])
   print(report["against_fp64"]["reference"]["errors"])

Read the results in this order.

#. **Check the control.** Compare the original graph with itself and the
   candidate with itself. Each run resets the Torch RNG on a private model
   copy. Two warmup pairs keep startup effects visible in ``first_to_warm``.
   Check ``reference_repeats``, ``candidate_repeats`` and ``paired_repeats``
   for later variation. Stateful layers, stochastic forwards and different
   reduction schedules can complicate these comparisons.
#. **Locate the difference.** ``comparison`` describes the first warm pair.
   A missing gradient, a nonfinite entry or a layout change invalidates it.
   For a reference entry :math:`x` and a candidate :math:`y`, the check is
   :math:`|y-x|/(1+|x|)` at every entry, with limits of ``1e-4`` for FP32 and
   ``1e-8`` for FP64. Each section reports the failing count, strict sign
   reversals among those failures, the worst tensor and flat index, and
   the relative L2 difference over the concatenated section. A small L2
   difference alone cannot certify small components. It is undefined for
   a zero reference norm.
#. **Check precision separately.** ``--fp64-anchor`` promotes the same FP32
   inputs and weights and runs the original graph in double precision.
   Compare both arms to this control. It still uses the model's cutoffs,
   regularization and discretization. It cannot validate these modeling
   choices or recover information already lost when storing the inputs.
#. **Separate loss terms.** For training use ``--loss energy``, ``forces``
   or, on the mesh, ``stress``. The joint loss adds mean squared energy,
   mean squared force and, where enabled, squared Frobenius stress.
   Frozen inference still computes forces. Compare several geometries
   with the same edge count, then exercise changed neighbor lists.

The initialized examples in
:file:`test/fixtures/validation/numerical_diagnosis.json` show why these
controls matter.

* On one 64-atom EquFlash geometry, recomputing each of eight reduced
  products with identical operands gave a maximum local relative L2
  difference of ``1.65e-16`` or less in FP64. Peak input magnitudes grew
  from 4 to nearly 5,000. The final gradient differed by ``1.06e-11`` in
  relative L2, yet 9,908 entries exceeded the pointwise limit. Scaling
  the convolutions by the square root of the mean degree suppressed this
  amplification. Changing ``conv_denominator`` changes the model and
  requires separate model validation.
* In periodic PENNe on CPU, the FP32 energy-only comparison failed for 85
  gradient entries. The separate force and stress checks passed. Both
  FP32 paths differed more from the promoted graph than from each other.
  In TUCIP, deterministic FP32 sharing of the outer product passed against
  the original, yet both paths failed the FP64 control.
* At the same precision, the five-site Equiformer ``project_uvu``
  candidate passed every check on two eight-atom inputs. Both paths
  also passed against their FP64 control. This evidence is specific to
  the sampled weights and geometries.
* An approximation can be more accurate than the direct expression.
  In the earlier TUCIP kernel, the small-distance series
  kept the FP32 radial second derivative within ``1e-7`` of a longer
  double-precision series for unit scale. Just beyond the series branch,
  the direct expression lost about ``1e-3`` in that derivative. None of
  the 792 cloud pairs evaluated in the three 12-atom controls fell in
  the tested interval, so this local hazard cannot explain those runs.
* Even exact algebraic identities can lose precision. With real input
  1, imaginary input 0 and weights 1 and :math:`2^{24}`, the three-product
  SO(2) algorithm rounds the sum of the weights to :math:`2^{24}` in FP32.
  Subtracting the imaginary weight loses the entire real component.
  Test imbalanced channels and the actual weight distribution before
  selecting a contraction.
* Check analytic invariants independently. Expanded polynomial windows
  can turn negative just inside the cutoff. Use a factored polynomial
  and its derivatives as a control. The DPA3 exponential switch guards
  the inner exponent where the outer gate and its first two derivatives
  already round to zero, avoiding nonfinite derivatives on the tail.

.. _conditioning-probe:

**Measuring sensitivity without a rewrite**

Use ``--conditioning`` in place of ``--operation``. This mode uses the
named model's ordinary backend, disables optional layer plans and
runs both sides in double precision. For example, run

.. code-block:: bash

   CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m scripts.diagnose_numerics \
       --only equflash --atoms 64 --seed 1016 --dtype float32 \
       --device cuda --deterministic --conditioning --direction-seed 0 \
       --out response.json

The probe rounds the input coordinates to FP32 once, moves each component
to an adjacent FP32 number in a seeded random direction, then promotes
both coordinate sets to FP64. Parameters and other inputs stay fixed.
Block hooks compare sender and receiver indices where available and
reject a changed observed neighbor list. ``blocks`` tracks scalar and
equivariant node states in execution order. The response for a quantity
:math:`f` is

.. math::

   A_f = \frac{\lVert f(R+\delta R)-f(R)\rVert_2 / \lVert f(R)\rVert_2}
              {\lVert\delta R\rVert_2 / \lVert R\rVert_2}.

A zero reference norm gives an undefined relative change. Check
``repeat_gradients`` and ``repeat_outputs`` on the identical input before
interpreting the perturbation. This finite difference measures a single
direction. It depends on the coordinate origin, weights, batch and loss.
It does not estimate a worst-case bound. Keep the probe separate from timing.

In three directions on the initialized 64-atom EquFlash example above,
the joint gradient amplification ranged from 159,942 to 183,713.
With ``--core-params '{"conv_denominator":5.531161722459396}'`` the
same three probes ranged from 0.57 to 1.08. This ablation changes the
model. The default denominator and checkpoint convention are unchanged.
See :file:`test/fixtures/validation/stability_controls.json` for the
per-block results and comparisons with Equiformer, TUCIP and SchNet.

**Validating stable primitives**

For the polynomial windows, evaluate the factored form that vanishes
at the closer endpoint. If :math:`x=r/r_c`, the outer form is
:math:`(1-x)^q \sum_{i=0}^{p-1}\binom{q+i-1}{i}x^i`.
Near the origin exchange :math:`p,q` and :math:`x,1-x` and take the
complement. The covalent ZBL CUDA path uses the corresponding factored
first and second derivatives. Check both signs, the values outside
support and mixed derivatives with respect to distances and radii.

For the Gaussian Coulomb potential shared by TUCIP and SO3LR, use
:math:`u=(ar)^2` and expand :math:`\mathrm{erf}(\sqrt{u})/\sqrt{u}`
through degree 7 in FP32 and degree 12 in FP64 for :math:`u\leq 1/4`.
Feed safe arguments to *both* branches before selecting a value. Check
the analytic limit at coincidence and the derivative used in the
force shift. ``VecLayerNorm`` evaluates FP16 and BF16 inputs in FP32
before casting back, retaining its existing normalization floor.
The independent boundary tests are in :file:`test/test_stable_numerics.py`.

A charge correction has a subtraction in its backward as well as in
its forward pass. Rounding before summing the shared bias gradient
can undo a more accurate mean. The optional ``include_readout`` path
uses the layer stack at construction to keep this reduction in FP64.
Its nonpersistent dtype buffer follows ``model.to(...)``. In the
two trained SchNet fixtures the extended path reduced charge bias
gradient errors on CPU and V100. Interaction parameters on FF07
still exceeded the pointwise limit with this change alone. See the local accumulation examples
in :doc:`/user_guide/operations/performance`.

.. _local-precision-search:

**Inferring local precision before fusion**

Start with the trained module in its intended mode. Use an FP32 batch and
provide one or more separate validation batches. Run offline with autograd
enabled and autocast disabled, before wrapping the model in a compiler or
creating an optimizer. A static inspection does not need a batch.

.. code-block:: python

   from enerzyme.models.mp.fusion import explain_layers
   from enerzyme.models.mp.precision import compile_precision

   choices = explain_layers(model)
   for key in ("precision_regions", "core_precision_regions"):
       for region in choices[key]:
           print(region["operations"], region["params"])

   prepared, evidence = compile_precision(
       model, batch,
       calibration_batches=[second_training_batch],
       holdouts=[validation_batch],
       loss_reduction="sum",
       tolerance=1e-4,
       max_variants=16,
       exhaustive=True,
   )
   for row in evidence["candidates"]:
       print(row["regions"], row["verified"], row.get("accuracy"))
   if evidence["verified"]:
       model = prepared

The first group, also returned by ``precision_regions(model)`` in
``mp.precision``, ends at reductions with known rounding boundaries. ``EdgeEnergyReduce`` can widen its sum and normalization.
For ``EnergyReduce`` and ``ChargeConservation`` the compiler walks
the specific versions of ``Ea`` or ``Qa`` consumed by the reduction.
It can keep an arbitrary number of preceding ``AtomicAffine`` operations
in FP64 while an unrelated layer uses other fields. It stops at an
additional reader, field alias, conditional producer, shared producer,
hook or opaque access to the input dictionary. A compatible final dense
readout can also retain its bias through centering. This path leaves the
matrix product in FP32 and rounds the other channels after the affine.
The compiler evaluates the original settings first. Each expansion adds
one reduction or one private producer. The queue visits combinations in
order of the number of added operations, breaking ties by layer indices.
``max_variants`` counts alternatives beyond the baseline. The first
passing configuration wins. ``exhaustive=True`` continues collecting
evidence within the same budget. A wider candidate may fail after a
narrower one passes. The ordering minimizes scope and makes no assumption
about which GPU runs an FP64 operation fastest.

**Following a gradient error into the Core**

If the first group fails, the remaining budget covers the second group,
``core_precision_regions``. Set ``search_core=False`` to disable this phase.
Read ``evidence["core_search"]`` to find the following information.

* ``anchor`` indexes the candidate whose postprocessing is retained.
  When the worst original gradient belongs to the head, prefer a
  measured correction covering that parameter over an unrelated
  reduction that happens to bring its error below the limit.
* ``residual_parameter`` identifies the worst remaining gradient above
  the bound. The compiler locates each execution of its block on the
  schedule. A parameter can have several uses.
* ``boundaries`` records the largest scaled discrepancy in each observed
  state and, in training, in its loss derivative. Register the gradient
  probes after computing forces and stress so they see the training
  backward pass. Reject a trace that disagrees with unobserved execution.
  In evaluation only the forward states guide selection.

Try the failing block, its immediate producers and intervals covering
them before distant operations. Prefer short spans and standalone
projections, then larger loss-derivative discrepancies. These signals
rank trials. Every trial must still pass the end-to-end checks below.
The search has a finite budget and does not prove global minimality or
select the fastest passing configuration.

Inside one span, use differentiable FP64 views of the current weights
and cast declared floating inputs at entry. Round the state on exit
and round side outputs tapped by a head. Preserve checkpoint keys,
integer indices and the optimizer's FP32 parameters. The index in
``steps.i`` is the zero-based execution position. A tied block can run
at different precisions on different steps. A private linear projection
can also form its own closed span. Disable cross-layer reuse of projections
and windows that would hand an already rounded value to a wider step.

For example, the following TUCIP Core parameters keep precision through
the subtraction of neighboring cloud centers and the initial radial
basis. A second span widens the embedding. The public output of the
preprocessor is rounded between the two spans. The centers used for
discrete neighbor selection keep their original precision.

.. code-block:: yaml

   precision_spans:
     - [pre_sequence.0.centers, pre_sequence.0.displacement, pre_sequence.0.radial]
     - [embed]

To expose a new stateless stage, declare ``precision_fields`` as a tuple
of the floating ``GraphContext`` fields it reads, possibly empty.
Embedding data fields come from ``input_fields``. A message can declare
``precision_projections`` for private linear submodules. A preprocessor
can implement ``precision_paths()`` and ``bind_precision_path(path)`` to
own its rounding boundaries. Implementations must preserve the public
layout and discrete topology. Avoid mutable state and hidden tensor
inputs. Hooked stages, scripted modules and batch normalization prevent
a span from crossing that stage. The builder checks a requested list
against the supported paths, including order and contiguity.

**Calibration and independent validation**

The reference promotes the same weights and floating inputs to FP64 in
an unfused copy. Check first and repeated calls under the same torch RNG.
Reference repetitions must agree within the tighter of the requested
tolerance and ``1e-8``. For every candidate compare each element to the
reference using ``abs(candidate - reference) / (1 + abs(reference))``.
Validate energy, forces, atomic energies, charges, dipole and the available
physical terms. Training adds every participating parameter gradient of
the squared energies and forces with ``mean`` (default) or ``sum``
reduction. ``stress=True`` also checks a single periodic system's stress
and adds its squared Frobenius norm to the loss. Preserve the public
tensor layouts, gradient participation and dtypes. Compare repeat calls
at candidate precision as well. An unstable reference, failed search or
failed holdout leaves the original precision settings in place.
The primary batch and optional ``calibration_batches`` all participate
in selection. The first failing baseline input guides the search.
For multiple inputs, ``calibration_focus`` identifies that batch (zero
is the primary input). Each candidate records the checks it ran under
``calibration``. Stop on a failing input to avoid redundant probes.
Only after selection do holdouts check the winner. They can veto it
and never select a replacement.

The return value is a clean copy without a fusion plan. Build the optimizer
on that copy, or merge the selected layer arguments into the original
configuration and reload the same checkpoint. A precision change changes
the program signature. Calibrate fusions again on the accepted baseline.
``scripts.calibrate_layers --auto-precision`` performs these two phases
in order with initialized parameters and the mean training loss. The
second phase still checks both its baseline and the FP64 reference.
An unverified precision result produces no fusion records for that model.
The decision is specific to the inputs, loss, weights and device tested.

**Reproducing the trained checkpoint comparison**

.. code-block:: bash

   PYTHONPATH=. PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
     python scripts/bench_precision.py test/fixtures/main_legacy/schnet_default.pt.gz \
       --device cuda --repeats 16 --out precision.json

Repeat with ``--device cpu`` and ``schnet_ff07.pt.gz``. The benchmark
uses a 2,000-atom synthetic geometry with 83,828 directed edges and a
held-out batch of 32 molecules with 20 atoms each. It evaluates all
12 combinations, including the original, under the sum objective.
The entries below are the largest scaled gradient errors on the large
geometry for the default checkpoint.

.. list-table::
   :header-rows: 1

   * - Scope
     - CPU
     - V100
   * - Original
     - 4.73e-4
     - 1.48e-3
   * - Charge centering
     - 5.44e-3
     - 1.71e-3
   * - Affine through centering
     - 6.51e-4
     - 4.14e-4
   * - Bias through centering
     - 7.19e-5
     - 6.64e-5
   * - Bias through centering plus energy sum
     - 1.26e-4
     - 7.64e-5

Both devices selected the bias-through-centering region at ``1e-4``.
Holdout gradient errors were 9.60e-6 and 1.56e-5 respectively.
Rebuilding from ordinary layer arguments reproduced the selected
outputs and gradients exactly. The median selected/original time ratios
over 16 alternating pairs were 0.989 on CPU and 1.018 on V100.
The FF07 checkpoint had no passing combination of these postprocessing
regions on either device. See :file:`test/fixtures/validation/auto_precision.json`
for the original comparison and initialized-model controls.

**Measuring Core precision on SchNet and TUCIP**

The trained SchNet FF07 fixture uses the same systems and sum objective
as above. The TUCIP preset uses initialized weights (seed 241), eight
atoms, mean reduction, calibration seed 25 and validation seed 44.
Repeat with ``--device cpu`` and with ``--block-backend recipe``.
Run the audit on the native model to measure transfer after selection.

.. code-block:: bash

   export PYTHONPATH=. PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
   python scripts/bench_precision.py test/fixtures/main_legacy/schnet_ff07.pt.gz \
       --block-backend native --first --device cuda --out ff07.json
   python scripts/bench_precision.py --preset tucip --block-backend native \
       --first --device cuda --audit --out clouds.json

Both implementations chose the same regions and rebuilt exactly from
the reported layer parameters. The table gives the largest scaled
gradient error and the median ratio of selected to original training
time over 12 alternating pairs on the native path.

.. list-table::
   :header-rows: 1

   * - Workload
     - Original
     - Selected
     - Holdout
     - Time ratio
   * - FF07 CPU
     - 3.91e-3
     - 6.30e-5
     - 1.60e-5
     - 1.004
   * - FF07 V100
     - 3.84e-4
     - 1.81e-5
     - 9.65e-6
     - 1.089
   * - TUCIP CPU
     - 1.56e-3
     - 6.19e-5
     - 1.87e-5
     - 1.005
   * - TUCIP V100
     - 1.58e-3
     - 8.42e-5
     - 2.04e-5
     - 1.001

Both SchNet runs retained the bias through charge centering. The CPU
added only ``steps.0.message.pre``. The V100 needed ``embed`` through
``steps.0``. TUCIP initially exceeded the bound in thousands of gradient
elements despite small output errors. The V100 selected the first
geometry span shown above. The CPU also selected the embedding.

On 16 additional TUCIP geometries (8 and 16 atoms, seeds 1 through 8),
the selected plan passed all 16 on CPU and 15 on V100. One V100
gradient error reached 1.35e-4. To include that difficult input in
a separate search and test the resulting plan on new molecules, run

.. code-block:: bash

   python scripts/bench_precision.py --preset tucip --block-backend native \
       --first --device cuda --calibration-seeds 2 --max-variants 32 \
       --audit --audit-start 101 --out clouds-multiple.json

The CPU kept the same spans. The V100 kept the center and displacement
calculations wide, rounded at the geometry boundary, then widened the
embedding through the third interaction. Each device passed the two
calibration inputs and the holdout. In an independent single-step audit on seeds
101 through 108, each passed 15 of 16 geometries. The remaining case
exceeded the bound for the gradient of ``blocks.2.cov_mlp.2.weight``
on the 16-atom input with seed 103. Its largest scaled gradient error was 5.53e-4 on CPU and 1.43e-4
on V100. The original V100 path passed that case. Increasing precision
over a larger subgraph can change cancellation elsewhere. Include
representative sizes in the holdouts before deploying a plan. The audit
reports transfer after selection and cannot change the winner.
See :file:`test/fixtures/validation/core_precision.json` for the measurements.

**Contraction rules and replay**

The recipe contraction pass lowers a private concatenation tree to
an ordered set of column slices of the original affine map. Preserve
the declaration order of embedding modules separately from the column
order. This keeps state keys and optimizer ordering unchanged. Lower
the product of an edge gate and a row selection according to the two
index maps. Equal maps permit factoring out a common row. Different
maps reuse the sparse attention weighted sum. An empty reduction
preserves the independent zero and thus ``grad=None``.

``mp.recipe.rules`` defines ordered rules on typed programs. A matcher
checks the root and current def-use graph and returns an edit or declines.
An edit can replace additional named producers and introduce a typed
temporary. Recompute liveness before matching again. For example, moving
an SO(3) projection before endpoint selection exposes the gather, degree
gate and rotation in ``so2_transport.yaml``. Preserve parameter names and
the radial and dynamic module boundaries when adding a rule. New edits
must terminate under repeated application.

``mp.recipe.optimize`` takes the first legal edit until the graph stops
changing. ``mp.recipe.search`` includes that result first. The
``breadth_first`` order then explores one edit at a time across distinct
scheduled blocks. Two paths reaching the same operations and returns count once.
The optional grouped projection of the shared RBF is part of the graph
identity. A search limit applies to distinct candidates and excludes the
reference. The ``truncated`` flag requires finding at least one further
distinct graph.

The ``coverage`` order, the default with ``algebra=True``, first tries
each matching rule across compatible sites. Rules absent from the static
plan take priority. Discover matches on the input and the static plan so
that a rule such as ``addcmul_transport_sum`` can act on the newly exposed
transport reduction. Each edit uses a fresh def-use check. A shared
block counts once regardless of how often it runs. Resume breadth-first
search for local alternatives. Keep the set of graphs emitted early
separate from the traversal's visited set so their descendants remain
reachable. Replaying an older profile without ``search_strategy`` uses
``breadth_first`` at the recorded budget.

Run ``python -m scripts.audit_recipe_search --out search.json`` to
compare both orders on each bound preset. The audit counts distinct
output and rule pairs (``site_rules``). For each rule it also counts
the largest number of sites rewritten together in a single candidate
and sums these maxima (``joint_sites``). Both metrics count a site
separately for each preset. The audit compares complete graph ID sets
only for searches that finish within the largest requested budget.

At eight candidates per preset the two orders proposed 307 graphs each
across 64 defaults. Coverage increased ``site_rules`` from 339 to 393
and ``joint_sites`` from 319 to 393. Twelve presets still reached the
128-graph limit. The number of different rule combinations can decrease
for an individual model, and a large coordinated rewrite can exceed the
workspace budget. Check the measured replay on fresh inputs. See
``test/fixtures/validation/recipe_search_quality.json`` for the sample,
timings and limitations.

``mp.recipe.execution`` lowers alternatives to FX functions at plan
installation. They receive the block's original module as an argument
and carry no parameters or buffers. Reuse unchanged block code across
graphs. The workload includes each block's local edge and triplet counts,
the trainability of its parameters, the graph ID and the rewrite sites.
The reference keeps shared radial caching and SO(2) backend settings.
Graph construction precedes the first timed model call.

For ordinary replay, index verified graphs by program signature. Skip
workspace estimation for graphs with no potentially profitable record
at the current horizon and memory budget. First resolve duplicate paths
on dormant stages, then filter candidates in their original order.
``trace_fusions()`` reports the full set of active choices and rejection
reasons. A timed calibration trial only runs its exact requested graph.

**Matching a changed neighbor list**

An exact match has priority, including a rejected or ambiguous record
for that graph. For :ref:`replay across edge counts <recipe-neighbor-replay>`,
``mp.recipe.execution._node_local`` compares the live candidate with the
reference. It checks both sides of the diff, including deleted producers,
inserted intermediates and all changed input and output ports. Every
changed operation must be a known row-local computation on node tensors.
A reduction that returns nodes still reads edges and fails this check.
Grouped radial projections, staged bindings and edge, triplet or slot
workspace also exclude this fallback. The proof comes from the live
program. A saved profile cannot grant this permission.

For such a candidate, ``_node_workload`` removes just the common positive
edge count from the leading input axis and each block's edge count.
All blocks must use that edge count and zero triplets. The number of
blocks, node count, strides, remaining dimensions, gradient flags, target
and graph identity must match. Each source count needs one verified
record with confirmation and the search-wide timing screen. A skipped,
ambiguous or unprofitable source vetoes transfer. After checking both
memory budgets and the call horizon, rank by the smallest net saving
over all matching source counts. Exact eligible candidates rank ahead
of transferred ones. The trace preserves the actual workload and reports
the supporting counts separately in ``source_edges``.

Calibration checks that the reference reproduces its own outputs and
gradients within tolerance. If this fails, the recipe stays on the
reference path. Test the first-round winners again after the screen,
reversing the first pair's order. Use the smaller of the two conservative
savings, the larger startup charge and the larger extra peak. Rank
verified alternatives by :math:`s-c/n` and select one graph for all
scheduled calls. The selected combination must have been measured as
a unit. See ``rewrite_search.json`` for the individual graph decisions
and ``test_recipe_search.py`` for extension tests.

**Expanding the algebraic search**

Set ``algebra=True`` to add a second search root at the static plan.
The ``ALGEBRA`` rules in ``mp.recipe.rules`` are excluded from greedy
planning. When swapping a projection and a rotation, retype the
private intermediate to the new channel width and retained coefficient
layout. For a given degree the Wigner block acts on magnetic components
and a shared linear map acts on channels. The two commute even under
order truncation, including the degree-dependent inverse rescaling.
Only the invariant row carries a bias. A radial gate can cross rotation
when shared across magnetic components of the same degree. In general
it cannot cross the channel projection.

**Gathered projections and periodic spin kernels**

``gather_concat_projection`` splits a linear map after a private
concatenation. If one endpoint is gathered from nodes, project its
rows first, add the bias once, then accumulate the edge-local term
with ``addmm``. If both sides come from nodes, gather two projected
tables. ``factor_species_gates`` uses this same operation for the two
logit contributions after endpoint projection. The softmax stays on
edges. In AllScAIP the slot dimensions are part of the workload and the
workspace bound uses the padded grid size.

``spin_fft`` shares the full-length periodic cross-correlation and
longitude pool with the molecular dynamics kernel. It retains the
activated samples used by the native pool, including for even lengths.
The planner uses the selected edges after the symmetric cap and accounts
for the filter spectrum as well as the edge-dependent buffers. Test
odd and even lengths through the coordinate derivatives and verify
nonzero periodic offsets. A hook on a bypassed module prevents replay.

:file:`test/fixtures/validation/recipe_block_fusion.json` records timings
for the complete energy and force pipelines. On the 32-atom, 740-edge
SpinConv batch in FP32, the FFT alone reduced single-thread CPU training
from 3752 to 1942 ms and V100 training from 116.81 to 40.03 ms.
The estimated workspace was 197 MiB. The run allowed 512 MiB and the
V100 training peak increased by about 20 MiB. The default 32 MiB limit
rejects this candidate. The smaller graph did not consistently benefit.

On AllScAIP with 960 atoms and 32 slots, an isolated FP64 projection
on V100 fell from 0.877 to 0.420 ms. The full energy and force step
fell only from 252.87 to 252.66 ms. Calibration rejected DPA4C FP32
training on the 64- and 256-atom probes because the elementwise gradient
error exceeded the configured limit. Keep these rewrites in the
measured search and validate them on the intended workload.

**Spherical and Cartesian receiver moments**

``mp.ops.moments.outer_sum`` multiplies two row vectors on each edge
and sums the flattened outer products by receiver. Three rules choose
the factors from different typed programs.

* A single even scalar irrep times one copy of each harmonic has one
  path per requested degree. The component normalization cancels the
  scalar Clebsch–Gordan coefficient. ``scalar_tp_sum`` reads the path
  weights in sorted output order, including for nonconsecutive degrees.
  Higher-degree inputs keep the general tensor product.
* ``weighted_channels_sum`` instead reads the channel-major layout of
  ``WeightedSphericalChannels``. Each component slice is reduced before
  assembling the direct sum. Both rules require a private edge product.
* ``density_sum`` builds the radial and Cartesian factors separately by
  degree. The gate multiplies chemical channels before the outer product.
  Combine the reduced shells along the angular axis to preserve the
  radial-major layout. A shared raw product remains live if a consumer
  still reads it. A second candidate, ``gate_before_density``, retains a
  single scatter over the entire gated density.

The workspace estimates include the extra reduced terms and the new
edge factors. CUDA measurements also record peak allocations during
training. For CACE water with 64 atoms and 1,610 directed edges, splitting
both scatters reduced the measured peak from 58.1 to 39.9 MiB on a
V100 and increased median step time by 25%. Moving the gate alone used
53.4 MiB and increased step time by 2%. The time-based policy kept the
original graph. The smaller MACE timing gains also varied on repeat.
All these choices remain opt-in through algebraic search.

``indexed_contraction`` is independent of the receiver moments. The
second input must be the fixed one-hot ``attributes`` port. A learned
mixture of the same width still needs dense contraction. Replay shares
the original modules, and a hook on any block disables graph substitution.
See :file:`test/test_recipe_body_order.py` for forced replay checks and
:file:`test/test_recipe_periodic_moments.py` for the stress checks.

``degree_modulate_sum`` reuses the same receiver reduction as
``scalar_tp_sum`` with a view of the channel-major radial weights.
``dyad_sum`` factors a direction tensor of rank ``a+b`` into two
powers of the same unit vector. Contracting the rank-``a`` source first
leaves a scalar per channel for the radial gate. The rank-``b`` power
expands the result for reduction. This requires a dyad producer and
private contraction and product results. ``packed_moment_sum`` packs
the coefficient axes of sibling harmonics, applies one common gate and
splits the reduced tensor into the original typed outputs. Both rewrites
are available for calibration with ``--algebra``.

``power_density`` reduces each projected shell immediately if its
only consumer takes the invariant norm. The separate
``symmetric_powers`` rule follows all users of the ordered powers.
It replaces a shell of size :math:`3^l` by
:math:`(l+1)(l+2)/2` monomials, multiplying each by the square root of
its permutation count. Component-wise linear operations preserve that
factor. The final square restores the original multiplicity. Returning
a packed intermediate, using an unsupported operation or combining
compressed and uncompressed tensors prevents the rewrite.

For the initialized EquiREANN recipe on 64 atoms and 1,958 directed
edges, replaying both rules on one Xeon thread reduced the median FP32
training step from 85.8 to 66.9 ms. A second run with 15 pairs measured
87.8 and 65.1 ms. On a V100 the same candidate used 44.1 MiB of peak
additional allocation, down from 62.3 MiB. The time-based policy
retained the original graph on that device. Recalibrate using the
actual weights, neighbor list and training objective before selecting
a variant.

``OrderLinear`` accepts a contraction per invocation. For real blocks
:math:`A,B` and inputs :math:`x,y`, the Gauss candidate forms
:math:`p=(A+B)x`, :math:`p-B(x+y)` and :math:`p+A(y-x)`. This saves
one real matrix product per nonzero order at the cost of extra sums.
Packed and separate products offer two further choices. The search
charges the workspace for all retained orders. Test both numerical
agreement and the measured cost of backpropagation through forces.

For expanded search, let :math:`G` count the enumerated graphs,
:math:`n` the combined timing pairs across the two rounds and :math:`w`
the strictly faster pairs. Reject a candidate when the one-sided
binomial tail for at least :math:`w` wins out of :math:`n` fair trials,
multiplied by :math:`G`, exceeds 0.05. Extend short confirmations enough
that winning all pairs could pass. This is a conservative screen for
timing noise. Shared host load can correlate trials, so an independent
replay is still important. The profile indexes records by graph ID and
then checks the target and workload under the matching rules above.
Duplicate measurements at a single shape still fail.

For a single periodic system, ``mp.calibration`` treats positions, cell
and Cartesian image offsets as independent variables. Their three
virial contributions give the affine derivative, divided by the absolute
cell volume. A cell derivative that already includes motion of the
image vectors would count that contribution twice. A delayed kernel
selection in the Drude layer can inspect the actual periodic mesh before
making a decision. See ``test_periodic_mesh_policy.py`` for the SCF
failure, instrumentation and replay contracts.

``scripts/calibrate_layers.py`` can reserve geometries for the final
replay. ``fusion_cost.json`` records timings and rejected trials. On the
same 1,306 by 128 SchNet basis, grouping affine projections reduced a
one-thread CPU training step from 215.86 to 167.92 ms. The V100 step went
from 20.59 to 20.79 ms and the rule was rejected. For PENNe, small
polarization energies differed enough from native FP32 to fail the
default gate on the 545-atom frame. Using an explicit FP64 reference on
the same weights gave a maximum atomic polarization error of 2.89e-4 for
native FP32 and 1.66e-7 for the candidate. Check the seven-frame SCF
trace and force errors alongside the timings. The double-reference run
reused the earlier compiler cache.

**Profiling results and remaining work**

``layer_profile.json`` records eleven default models on both geometries.
On the 545-atom frame, the explicit D3 layer accounts for 90% of SchNet
and 76% of PhysNet force-training device work. The optimized shares fall
to 46% and 24%. The following measurements target the remaining work.

* PENNe spent about 73% of force-training device activity in Drude energy.
  The isolated CUDA implementation assigns one receiving site to a program
  for pair energy, field and mixed derivatives. Moving virtual sites
  triggers a fresh evaluation. The original SCF convergence check and
  retry strategy still apply. See ``drude.json`` for seven frames against
  a double-precision reference.
* Periodic Drude systems optionally differentiate the mesh interpolation
  analytically. With density :math:`\rho` and self-adjoint mesh operator
  :math:`G`, the derivative of :math:`\rho^T G\rho/2` with respect
  to the density is :math:`G\rho`. Interpolate that same potential
  with one spline derivative per grid axis, transform from
  fractional grid coordinates and subtract home interactions. Reuse the
  core deposition only during the detached SCF solve. Rebuild all sources
  for the mixed derivative, retaining the cell and core charge dependence.
  See ``periodic_mesh.json`` and ``test/test_periodic_mesh_field.py``.
* For periodic point charges, ``use_fused_ewald`` keeps the lexicographic
  half of the symmetric integer box before applying the same spherical
  cutoff. The two nonzero opposite modes have conjugate structure
  factors, so double the retained contribution. Differentiate the
  reciprocal basis and volume at fixed integer membership. Reuse the
  sine and cosine in the phase JVP and VJP, and apply the receiver charge
  once after the real-space reduction. ``ewald_program.json`` measures the
  complete layer including membership selection. On a 512-atom V100
  case with two charge channels, the FP64 force and stress loss with
  mixed derivatives took 10.60 ms versus 17.03 ms and 332 versus 830
  MiB incremental peak. ``test/test_ewald_program.py`` covers skewed
  lattices, charged cells, multiple channels and a PhysNet pipeline.
* In SO3LR, TS-QDO accounted for 14% of force training. The joint program
  improves warm throughput but has a substantial compilation cost.
  ``layer_fusion.json`` includes a control that shares just the window.
* ``radial_projection.json`` separates trainable exponential Gaussians
  from grouped affine maps. The former saves memory even when PhysNet
  latency is unchanged. The latter is sensitive to graph size and device.
  For short graphs measure range separation, species lookup and readout
  together. Bessel limits at contact need checks through second order.
* ``head_score.json`` isolates two scalar branches in equivariant attention
  and the layout of frozen SO(2) projections. On 4,032 edges, retaining
  strided sign pairs lost time in FP64 inference. A contiguous pair folds
  both signs into the row dimension for one matrix multiplication. With
  the existing edge and grid options enabled, the V100 EquiformerV3
  energy and force median went from 78.94 to 33.47 ms in FP64. The FP32
  force-loss median went from 66.42 to 63.82 ms.
* ``focus_order.json`` compares a real block matrix acting on both signs
  with that contiguous implementation for frozen projections. DPA4
  batches the same operation across focus streams. With :math:`I` inputs,
  :math:`O` outputs per sign and :math:`E` edges, require a view of sign
  pairs and :math:`6IO \leq 2EO` for the additional packed storage.
  This bounds storage only. Against the prior FP64 EquiformerV3 path,
  frozen energy and forces ran at 1.016 times the speed on V100 and
  0.970 times on CPU. On a 64-atom V100 DPA4 run, the FP32 force-loss
  step went from 77.48 to 72.28 ms. The benchmark resamples the initial
  zero output mixing matrices to exercise the order maps.
* For DPA4, ``focus_transport.json`` compares the packed order baseline
  with radial and reduction changes individually and together. The
  radial mixer and attention bias read only the zero order. For the
  rank-one degree-channel mixer, apply the channel factor to source
  nodes before rotation. Combine each focus weight with its outer
  cutoff, reuse ``rotated_sum`` and apply the per-degree restoration
  factor once per receiver. Short CPU measurements and reduction-only
  CUDA measurements include small regressions.

Execution plans and shared kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For :doc:`/user_guide/models/recipe`, the typed operations in
``mp/recipe/ir.py`` and ``v2.py`` represent channel widths, graph domains,
O(3) irreps and packed SO(3) and SO(2) coefficients. Add an operation
to the grammar, type inference, JSON Schema
and FX lowering together. Keep derived graph inputs in ``GraphRequires``.
Compare the explicit and optimized programs using the same state dict,
including parameter order and gradient participation. Run
``python -m pytest test/test_recipe.py test/test_recipe_attention.py`` for native parity, mixed
derivatives, symmetry, checkpoint and training tests.

The following components are also used by native presets.

* ``mp.equivariant.so2.program`` groups the retained orders once for
  cross-degree mixing. A single split makes the backward concatenate
  disjoint gradients. The shared Jd rotation changes coordinates near
  the two Euler poles before computing angles, then restores each degree.
  For a complex weight ``A + iB``, the real block matrix with rows
  ``[A, -B]`` and ``[B, A]`` computes both signs of an order in one
  matrix multiplication. It removes the four intermediate edge projections
  with the same arithmetic count. Weights are packed in the autograd
  graph on every call. Observed linear modules keep their regular calls.
* ``mp.equivariant.so2.radial`` fuses endpoint selection, compact degree
  gates and edge rotation. The compiler preserves the original gate's
  buffer name. For gathered node rows X, broadcast gates G and rotation
  A, the output is ``A @ (X * G)``. The pullback reduces gate gradients
  by degree and adds node gradients across repeated indices. The matrix
  gradient includes off-block entries even for block-diagonal inputs.
  The CUDA path needs at least 512 edges, 65,536 expanded scalars and
  at most 16 global coefficients.
* ``mp.ops.attention`` handles multi-head dot products and weighted
  reductions, including the padded E2Former kernels. On unpadded CUDA
  graphs the two contractions implement each other's derivatives.
  ``mp.ops.rotated_sum`` combines per-head weights, the inverse matrix
  and receiver accumulation when both intermediate results are private.
  Rotation acts on coefficients and attention acts on channels. This
  permits either multiplication order. The fused reduction handles
  at least 768 edges, four heads of width 16, nine global coefficients
  and 3, 7 or 9 local coefficients. The fallback can commute weights
  through a full inverse and keeps weights local for truncated frames.
  Both new edge kernels compute the second adjoint by differentiating
  the first adjoint in the supplied direction. Hessian symmetry gives
  the required transpose. Keeping a graph for third derivatives selects
  differentiable PyTorch expressions for the second adjoint.
* ``mp.equivariant.rotation.wigner_cartesian`` contracts the two
  Clebsch–Gordan factors into fixed, nonpersistent buffers. It applies
  each degree's map to the outer product of the frame and the previous
  degree. The edge-frame projection preserves the JD choice of chart and
  azimuth near the poles. Use the raw polynomial on orthogonal matrices
  only. Its ambient derivatives differ from those of the Euler projection.
* ``mp.equivariant.s2.product`` evaluates a bilinear grid product in one
  CUDA tile. The adjoints reuse this operation with transposed grid
  matrices, keeping intermediate features in coefficient space. The
  fast path targets eager FP32 tensors with at most 16 coefficients
  and 64 grid points, at least 65,536 input elements, fixed transforms
  and no grid dropout. Other layouts, deterministic execution and
  unavailable Triton installations use PyTorch.
* ``mp.ops.gated_vector`` transports node features and edge directions in
  the same angular basis. Its CUDA implementation accepts three or eight
  components and interleaved attention heads. The first derivative has a
  CUDA path. Higher derivatives use differentiable PyTorch operations.
  Small, incompatible or deterministic workloads keep the PyTorch path.
* ``mp.message.angular_tiles`` splits edge lists in frozen CUDA MD and
  recomputes each slice for coordinate gradients. QuinNet contributes
  partial sums at both endpoints. Geodite completes the full density
  normalization and node residuals before its second edge pass.
* ``mp.replay.EnergyForceReplay`` provides CUDA Graph recording and
  output ownership for E2Former-V3, HyFF and PENNe. Neighbor validity,
  SCF convergence and eager retries belong to each adapter.
  ``mp.basis.hermite`` shares uniform radial table construction between
  UMA and Tauri while preserving their specialized evaluators.

Measured results and reproduction commands live in
``test/fixtures/validation/``. The V100 runs used initialized weights
and PyTorch 2.13. These measurements check implementation behavior.
Physical accuracy requires trained weights and a separate validation set.

* ``recipe.json`` compares both execution plans on fixed synthetic graphs.
  With 512 atoms and 32 directed edges per atom, the FP32 hybrid recipe
  took 6.27 and 4.38 ms for energy and forces, respectively. The force-loss
  runs including parameter gradients took 16.48 and 13.66 ms.
* ``recipe_attention.json`` records the earlier plans before edge fusion and a
  comparison replacing the two attention sublayers of default EquiformerV3.
  On the 512-atom FP32 graph with 48 neighbors per atom, the full model
  energy and force time went from 122.87 to 106.00 ms. Force-loss time
  went from 265.71 to 212.52 ms with incremental peak memory decreasing
  from 9,327 to 5,697 MiB. The 128-atom model saw little timing change.
  ``attention_program.json`` records forced and automatic dispatch,
  including cases where the padded or ordinary PyTorch path was faster.
* ``edge_fusion.json`` isolates the newer rewrites with the earlier
  optimizations enabled in both models. The two compiled attention
  layers inside V3 reduced energy and force time from 107.00 to
  59.81 ms and force-loss time from 213.46 to 184.74 ms on the same
  512-atom graph shape. On 16 atoms, the edge rewrites alone gave
  essentially unchanged timings. Separate runs cover native V2 and
  V3 and three 545-atom HcgC frames with heterogeneous neighborhoods.
* ``radial_rotation.json`` and ``rotated_sum.json`` isolate setup and
  reduction with synthetic dense matrices. Use
  ``python -m scripts.bench_radial_rotation --cycles 10`` and
  ``python -m scripts.bench_rotated_sum``. For the optional low-degree
  rotation see ``cartesian_wigner.json``. The kernel speedups cover
  different portions of the forward and backward passes.
* ``equivariant_profile.json`` compares eleven initialized presets on a
  fixed 16-atom geometry. Reproduce with
  ``python -m scripts.profile_equivariant --out profile.json``.
  Percentages partition summed device activity by launch scope, including
  backward operations traced to their forward callers. Timings come
  from separate runs without the profiler. The decomposition covers
  that workload and revision. Reprofile for different graph sizes.
* ``so2_program.json`` isolates the order-wise linear, reordering and
  Wigner operations. The FP32 order-wise linear with mixed input and
  parameter gradients ran 1.32 to 1.33 times faster on V100.
* ``e2former_projection.json`` tests a change motivated by the large
  share of time in attention scoring. The invariant Q/K feature maps
  now perform their two channel projections in one matrix multiplication
  and preserve both parameter names. On the 16-atom example the default
  E2Former-V3 energy and force time decreased from 53.10 to 49.15 ms,
  with an additional 1.16 MiB of peak allocated memory.
  ``e2former_degree.json`` takes the packed projection as the baseline.
  For wide degree-two inputs the CPU path uses three matrix products
  without expanding weights. On CUDA the implementation keeps the batched
  product and fuses the three invariant contractions and their adjoints.
  On the 16-atom example the latter reduced force-loss time from
  164.59 to 158.87 ms.
* ``gated_vector.json`` isolates the shared reduction in three default
  presets. The 256-atom FP32 ASE step improved by factors of 1.03 for ET,
  1.31 for ViSNet and 1.13 for FreeCG. The small-system ET sweep motivates
  the separate 3 MiB threshold for multi-head FP32 gates.
* ``md_angular_tiles.json`` compares with revision ``e623e74``. The
  545-atom FP32 ASE energy and force speedups were 2.04 for QuinNet and
  1.32 for Geodite. At 5,999 atoms both previously exhausted 32 GiB.
  Peak allocated memory was 12.40 and 5.48 GiB respectively in FP32
  and 23.04 and 10.05 GiB in FP64. Both benchmarks use the seven-frame
  geometries in ``hcg_md_frames.npz``.
* ``gemnet_quad_counts.json`` counts 4,923,449,686 valid quadruplets on the
  5,999-atom nonperiodic graph with 5 Å and 10 Å cutoffs. Seven explicit
  int64 arrays would take 256.78 GiB. The tiled path avoids this allocation.
  The unsigned dihedral sine can still have full matrix rank, as shown by
  ``test/test_gemnet_quad_counts.py``. A rank-two factorization of the
  cosine term alone cannot remove the full pair dependence.

Checkpoint resolution
^^^^^^^^^^^^^^^^^^^^^

:code:`get_pretrain_path()` in :code:`modelhub.py` resolves :code:`best` vs :code:`last`, version suffixes, and committee member ranks. Do not rename checkpoint files without updating this logic and downstream docs.

Task and CLI development
------------------------

Adding or changing a subcommand
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. **Parser** — add subparser and arguments in :code:`cli.py` :code:`get_parser()`
2. **Dispatch** — branch in :code:`main()` and implement :code:`<command>(args)`
3. **Wrapper** — thin class in top-level :code:`enerzyme/<task>.py` that reads YAML and calls :code:`tasks/*`
4. **Config** — example YAML in :code:`enerzyme/config/` if the command is config-driven
5. **Docs** — Getting Started tutorial (if user-facing) + User Guide reference + this guide if extension points change

Task modules
^^^^^^^^^^^^

- :code:`trainer.py` — training loop, resume, EMA, Lightning multi-GPU, active learning hooks
- :code:`simulator.py` — ASE tasks (:code:`sp`, :code:`opt`, :code:`scan`, :code:`md`, :code:`neb`, :code:`plumed`, :code:`plumed_scan`)
- :code:`extractor.py` — uncertainty-based fragment picking
- :code:`server.py` — HTTP prediction server used by :code:`listen`
- :code:`splitter.py` — dataset partitions including :code:`withheld` for internal AL
- :code:`picker.py` — active-learning sample selection

Plugin patches
^^^^^^^^^^^^^^

:code:`FFSimulate` loads :code:`-cp` (calculator) and :code:`-pp` (PLUMED generator) via :code:`importlib` from user-supplied :code:`.py` files.

- **Calculator patches** — expose a factory function (e.g. :code:`get_uma_calculator`) referenced by :code:`external_calculator.name`.
- **PLUMED patches** — expose a :code:`PlumedConfigGenerator` subclass; YAML sets :code:`plumed_config_generator.name` and :code:`method`. Enerzyme also accepts legacy callables, but new Enerzymette plugins follow the class-based contract.

See :doc:`/user_guide/workflows/enhanced_sampling_plumed` and :doc:`/user_guide/integrations/enerzymette`.

Stable artifact paths
^^^^^^^^^^^^^^^^^^^^^

Avoid renaming without strong reason:

- :code:`out/config.yaml`
- :code:`out/processed_dataset_<hash>/`
- :code:`out/FF<id>-<arch>[-suffix]/` — :code:`model_best.pth` / :code:`model_last.pth` (committee: :code:`model0_best.pth`, …)
- Simulation outputs such as :code:`md.traj.xyz`, :code:`plumed.traj.xyz`, :code:`neb.xyz`

Testing strategy
----------------

Test layout
^^^^^^^^^^^

Tests live in :code:`test/`:

- :code:`test_scatter.py` — :code:`torch_scatter` equivalence (CPU/GPU parametrized)
- :code:`test_spookynet.py` — SpookyNet layer and forward tests
- :code:`test_physnet.py` — PhysNet parity against reference TensorFlow implementation (heavy optional stack)
- :code:`test_equiformer.py` — Equiformer forward smoke, feature mode, SO(3) energy/force checks
- :code:`test_equiformer_readout.py` — 0e extract, :code:`two_layer` SimpleReadout, GraphAttention readout
- :code:`test_equiformer_parity_*.py` — numerical parity vs vendored upstream Equiformer
  (ops / Core latent incl. feature ``get_output`` / direct E·F / grads /
  feature-mode + GraphAttention readout; no training loop; production
  :code:`SimpleReadout` Dense MLP is not LinearRS-parity)
- :code:`test_escn_parity_*.py` — numerical parity vs vendored fairchem v1 eSCN (SO3 ops / Message+Layer blocks; injected edge frames)
- :code:`test_equiformer_v2_core.py` — EquiformerV2 shapes, SimpleReadout contract, build_model E/F, SO(3) scalar invariance
- :code:`test_equiformer_v2_parity_*.py` — numerical parity vs vendored EquiformerV2 upstream (SO2 conv / LinearV2 / norms / FFN / TransBlockV2)
- :code:`test_equiformer_v3_core.py` — EquiformerV3 shapes, SimpleReadout contract, build_model E/F, SO(3) scalar invariance, YAML smoke, force finite-difference conservation / Wigner autograd
- :code:`test_equiformer_v3_parity_*.py` — numerical parity vs vendored EquiformerV3 upstream (MergeLN / SO2Linear / envelope / FFN / TransBlockV3); SwiGLU-S² ``_mem`` vs eager consistency
- :code:`test_e2former_core.py` — E2Former shapes, build_model E/F, SO(3) / translation checks, top-K truncation
- :code:`test_e2former_wigner6j.py` — Wigner-6j TP vs vanilla forward (orders 1–2)
- :code:`test_e2former_parity_ops.py` — E2Former Wigner-6j / SO2 TP numerical parity vs vendored UBio-MolFM fixtures
- :code:`test_e2former_v2_core.py` — E2Former-V2 SO2 attention shapes, build_model E/F, SO(3) / translation, YAML smoke
- :code:`test_e2former_so2_tp.py` — EAAS / SO2 TP shapes, rotation equivariance, Triton PyTorch fallback
- :code:`test_e2former_triton_parity.py` — QK index convention / CPU fallback guards; CUDA Triton vs PyTorch parity (skipped without GPU)
- :code:`test_e2former_lsr_core.py` — E2Former-LSR shapes, kmeans/precomputed fragments, bipartite graph batch isolation, build_model E/F, SO(3) / translation, YAML smoke
- :code:`test_dpa3_ops.py` — DPA3 polynomial / exponential gates, SiLUT join, symmetrizer, angle pairs, residual combiners
- :code:`test_dpa3_core.py` — DPA3 registration / YAML smoke, rotation / inversion / translation / permutation, batch isolation, build_model E/F, force finite-difference conservation
- :code:`test_dpa4_core.py` — DPA4 shapes, registration / YAML smoke, geometry autograd, SO(3) scalar invariance, build_model E/F, force finite-difference conservation
- :code:`test_dpa4_parity_ops.py` — DPA4 indexing / C³ envelope / SO2Linear / envelope-gated softmax algebraic checks (no runtime deepmd dependency)
- :code:`test_dpa4c_ops.py` — DPA4C degree profile, Cartesian harmonics, STF isometry, raw Bessel, pair FiLM bounds, Gram isometry, residual fitting head
- :code:`test_dpa4c_core.py` — DPA4C registration / YAML smoke, rotation / inversion / translation / permutation, batch isolation, calibration, build_model E/F, force finite-difference conservation
- :code:`test_tace_core.py` — TACE registration / YAML smoke, spherical+Cartesian feature shapes, build_model E/F
- :code:`test_tace_spherical_ops.py` — CGTP path / scatter TP / CgtpACE smoke
- :code:`test_tace_cartesian_ops.py` — cartnn ICTD / harmonics / Cartesian contraction smoke
- :code:`test_tace_parity_ops.py` — TACE spherical / Cartesian numerical parity vs vendored tace v0.1.0 fixtures
- :code:`test_tece_core.py` — TECE registration / YAML smoke, feature shapes, build_model E/F, ECE/RRA flag sensitivity
- :code:`test_equflash_core.py` — EquFlash irrep schedule, XPLOR / Bessel flavor, registration, SO(3) feature equivariance, build_model E/F and finite-difference forces
- :code:`test_equflash_v2_core.py` — EquFlashV2 registration, bilinear-gate equivariance, rotation, and energy/force finite difference
- :code:`test_tece_ops.py` — WignerD / LayoutTransform / uvSO2Linear / SO2Gate / ComplexProductBasis / RRA path smoke
- :code:`test_so3_wigner_backend.py` — shared e3nn/Jd Wigner-D backend (packed orthogonality, SO3_Rotation / fused / DPA4 quaternion adapters, high-l smoke)
- :code:`test_so3_grid.py` — unified flat lat–long :code:`SO3Grid` / :code:`S2GridProjector` protocol (roundtrip, Lebedev duck-type, grid table)
- :code:`test_dimenet_ops.py` — DimeNet envelope / Bessel flavor / SBF / triplets / bilinear interaction
- :code:`test_dimenet_core.py` — DimeNet registration / YAML smoke, hierarchical features, SO(3) invariance, build_model E/F conservation
- :code:`test_dimenet_parity_ops.py` — numerical parity vs PyG original DimeNet (not ++); energy uses PyG angles at atom ``i``; production Core uses paper angles at ``j``
- :code:`test_dimenetpp_core.py` — DimeNet++ registration / YAML smoke, hierarchical features at ``out_emb_size``, SO(3) invariance, build_model E/F, pair graph with no triplets
- :code:`test_dimenetpp_parity_ops.py` — numerical parity of ``DimeNetPPInteractionBlock`` vs PyG ``InteractionPPBlock`` (all-edge down-projection, then triplet gather), including an empty triplet list
- :code:`test_gemnet_ops.py` — GemNet Bessel flavor, reverse edges, receiver triplets, dihedral quadruplets, two-cutoff central bonds, real harmonics, bilinear aggregation
- :code:`test_gemnet_core.py` — GemNet-T/Q registration, hierarchical features, rotation / inversion / translation, batch isolation, build_model energy and conservative forces, example YAML cutoffs
- :code:`test_gemnet_oc_ops.py` — GemNet-OC scaled Gaussian, neighbor cap, canonical-half symmetrization, mixed-image triplets, legendre outer product, periodic quadruplet images
- :code:`test_gemnet_oc_core.py` — GemNet-OC registration / YAML smoke, isolated atom, rotation / inversion / translation / edge order, batch isolation, neighbor cap, build_model energy and conservative forces
- :code:`test_m3gnet_ops.py` — M3GNet spherical Bessel (``l = 0`` closed form, zero at the cutoff), ``r_ik`` joint basis, receiver triplets including periodic images, gated MLP
- :code:`test_m3gnet_core.py` — M3GNet registration / YAML smoke, three-body cutoff, rotation / inversion / translation / edge order, batch isolation, build_model energy and conservative forces
- :code:`test_mattersim_ops.py` — Graphormer segment softmax, centrality sum, post-softmax polynomial mask
- :code:`test_mattersim_core.py` — MatterSim registration / aliases / YAML smoke, M3GNet reduction when attention and centrality are off, attention cutoff, rotation / inversion / translation / edge order, batch isolation, build_model energy and conservative forces
- :code:`test_chgnet_ops.py` — CHGNet Fourier order, gemnet smooth Bessel, undirected bonds including periodic images, bond-graph cutoff, gated MLP layer norm
- :code:`test_chgnet_core.py` — CHGNet registration / YAML smoke, bond cutoff, charge latent, rotation / inversion / translation / edge order, batch isolation, build_model energy, magmom, and conservative forces
- :code:`test_alignn_ops.py` — ALIGNN Gaussian width ``1/Δ``, directed line graph and cosines, periodic images, per-channel edge gate, code versus paper layer order
- :code:`test_alignn_core.py` — ALIGNN registration / YAML smoke, when angles reach the atoms, rotation / inversion / translation / edge order, batch isolation, envelope, build_model energy and conservative forces including a finite difference
- :code:`test_spinconv_ops.py` — SpinConv Gaussian width ``σ = 3Δ``, symmetric neighbor cap, equivariant edge frame, leaf and cutoff frames, latitude mass under a roll, longitude pool versus a reflection
- :code:`test_spinconv_core.py` — SpinConv registration / YAML smoke, angles at fixed bond lengths, rotation / translation / edge order, inversion sensitivity, batch isolation, pair-distance scale, build_model energy and autograd forces
- :code:`test_et_ops.py` — ET neighbor embedding, attention versus the TorchMD-Net formula, vector cutoff, self pairs
- :code:`test_et_core.py` — ET registration / aliases / YAML smoke, rotation / inversion / translation / edge order, batch isolation, neighbor embedding, build_model energy, dipole, and conservative forces
- :code:`test_quinnet_ops.py` — QuinNet six-term mix, sender scatter of five-body II, distance-influence filters
- :code:`test_quinnet_core.py` — QuinNet registration / aliases / YAML smoke, rotation / inversion / translation / edge order, batch isolation, neighbor embedding, build_model energy, dipole, and conservative forces
- :code:`test_freecg_ops.py` — FreeCG four CG paths, group weights, 1.5-group channel roll, rotation and reflection, zero-vector match to ViSNet
- :code:`test_freecg_core.py` — FreeCG registration / aliases / YAML smoke, rotation / reflection / edge order, batch isolation, build_model energy, dipole, and conservative forces
- :code:`test_visnet_lsrm_ops.py` — ViSNet-LSRM fragment radius graph, Z-weighted centers, bipartite block rotation
- :code:`test_visnet_lsrm_core.py` — ViSNet-LSRM registration / YAML smoke, precomputed and k-means fragments, batch isolation, rotation / translation, build_model energy, dipole, and conservative forces
- :code:`test_tensornet_ops.py` — TensorNet decomposition, skew roundtrip, traceless outer product, O(3) product, TorchMD-Net pure-PyTorch op parity
- :code:`test_tensornet_core.py` — TensorNet registration / YAML smoke, self pairs, charge scale, rotation / inversion / translation / edge order, batch isolation, periodic image, build_model energy, dipole head, and conservative forces
- :code:`test_tensornet2_ops.py` — neutral charge equilibration, AIMNet damping, weighted Coulomb, reaction field, charge-conditioned message, fixed ZBL pair
- :code:`test_tensornet2_core.py` — TensorNet2 registration / YAML smoke, per-channel charge sum, rotation / inversion / batch isolation, build_model energy and conservative forces
- :code:`test_facto_ops.py` — FACTO cutoff derivative, Gaussian window, descriptor table, and algebraic attention / feedback / injection / transport reductions
- :code:`test_facto_core.py` — FACTO registration / YAML smoke, isolated-atom head, batch isolation, rotation / inversion / translation, force finite-difference conservation
- :code:`test_grace_ops.py` — GRACE Chebyshev / spherical Bessel / cutoff, channel-aligned CG equivariance, Finnis–Sinclair powers, linear density head
- :code:`test_grace_core.py` — GRACE registration / YAML smoke, preset table, batch isolation, 2L message ablation, rotation / inversion / translation, force finite-difference conservation, SimpleReadout contract
- :code:`test_cace_ops.py` — CACE monomials, invariant counts, two-body dot-product identity, rotation / inversion of the contraction, per-shell radial mix
- :code:`test_cace_core.py` — CACE registration / YAML smoke, cacefit preset widths, batch isolation, scalar-message ablation, rotation / inversion / translation, force finite-difference conservation, SimpleReadout contract
- :code:`test_camp_ops.py` — CAMP Chebyshev on ``r/rc``, species-pair envelope, supplement moment rules, dyad contraction, one-neighbor atomic moment
- :code:`test_camp_core.py` — CAMP registration / YAML smoke, Table S5 widths, batch isolation, edge order, rotation / inversion / translation, force finite-difference conservation, SimpleReadout on the last layer
- :code:`test_geodite_ops.py` — polynomial envelope, covalent attenuation, radial window, screened ZBL pair formula, Geodite spherical harmonics, vector rejection, zero-basis isolated match
- :code:`test_geodite_core.py` — Geodite registration / YAML smoke, published widths, batch isolation, isolated-atom energy, rotation / inversion / translation, force finite-difference conservation
- :code:`test_so3krates_core.py` — So3krates shapes, SimpleReadout contract, build_model E/F, SO(3) energy/force checks
- :code:`test_so3krates_parity_ops.py` — numerical parity vs vendored So3krates-torch (SH / L0 / FilterNet / attention / interaction)
- :code:`test_so3lr.py` — SO3LR priors (ZBL / erf-Coulomb / TS–QDO), readouts, and :code:`architecture: so3lr` build_model smoke test
- :code:`test_efa.py` — ERoPE / Lebedev / EFABlock, batch isolation, :code:`efa` / :code:`so3lr_efa` / SpookyNet :code:`use_efa` smoke tests
- :code:`test_sphere_sample_readout.py` — SphereSampleReadout shapes / scalar invariance smoke
- :code:`test_extractor.py` — fragment extraction: single C–C bonds stay capped when the search reaches a carbon by two routes (e.g. around a ring)
- :code:`test_scatter_speed.py` — performance-oriented scatter checks

Suggested commands
^^^^^^^^^^^^^^^^^^

.. code-block:: bash

    python -m pytest test/test_scatter.py -q
    python -m pytest test/test_spookynet.py -q

PhysNet parity tests require TensorFlow and the external PhysNet reference code — skip unless you are modifying PhysNet layers.

What to add for a PR
^^^^^^^^^^^^^^^^^^^^

- **Bug fix** — regression test when feasible
- **New layer or architecture** — at least forward-pass or numerical parity test
- **New CLI flag** — argparse help text + docs; optional integration smoke script
- **Config schema change** — update reference YAML and run :code:`enerzyme collect` or a minimal train job locally

Documentation workflow
----------------------

Local Sphinx build
^^^^^^^^^^^^^^^^^^

.. code-block:: bash

    conda env create -f docs/requirements.yaml   # once
    conda activate docs_Enerzyme                 # env name from file
    sphinx-build -b html docs docs/_build/html

Open :code:`docs/_build/html/index.html` and confirm the Developer Guide card and toctree link work.

Sphinx configuration
^^^^^^^^^^^^^^^^^^^^

- :code:`docs/conf.py` — extensions, autosummary, mock imports for optional deps
- :code:`.readthedocs.yaml` — RTD build uses :code:`docs/requirements.yaml`

When user-visible behavior changes, update in the same change set:

- :doc:`/getting_started` — tutorial path and copy-paste commands
- :doc:`/user_guide` — schema, tuning, troubleshooting
- :doc:`/api` — only if public modules/classes change (autosummary regenerates on build)

RST style notes
^^^^^^^^^^^^^^^

- Prefer bullet lists over wide grid tables (malformed tables break :code:`sphinx-build`)
- Section underlines must be at least as long as the title text
- Cross-link with :code:`:doc:\`/path\`` rather than hard-coded HTML paths

Contribution checklist
----------------------

New YAML field
^^^^^^^^^^^^^^

- [ ] Default in :code:`enerzyme/config/*.yaml`
- [ ] Read in wrapper/task code
- [ ] User Guide section updated
- [ ] Smoke command or test

New internal model
^^^^^^^^^^^^^^^^^^

- [ ] :code:`presets/builtin.py` registration
- [ ] Example train config
- [ ] Tests in :code:`test/`
- [ ] Architecture catalog entry

New task or simulation mode
^^^^^^^^^^^^^^^^^^^^^^^^^^^

- [ ] :code:`simulator.py` (or relevant task) implementation
- [ ] Example YAML
- [ ] Getting Started + User Guide workflow pages
- [ ] Artifact names documented

New QM driver or supplier
^^^^^^^^^^^^^^^^^^^^^^^^^

- [ ] :code:`enerzyme/qm/` adapter
- [ ] :code:`annotate.yaml` example
- [ ] Dependency and status notes (ORCA/PySCF/Psi4 if partial)

Docs-only change
^^^^^^^^^^^^^^^^

- [ ] :code:`sphinx-build` passes
- [ ] No broken :code:`:doc:` references

Out of scope for V1
-------------------

This Developer Guide intentionally does **not** duplicate:

- Full API listings (:doc:`/api`)
- Per-architecture theory (:doc:`/user_guide/models/architecture_catalog`)
- Release engineering or versioning policy (not formalized in-repo yet)
- Enerzymette internal development — only the integration boundary (:doc:`/user_guide/integrations/enerzymette`)

When to split into sub-pages
----------------------------

Keep this single page while the contributor surface is still evolving. Split into :code:`docs/developer_guide/` when any section grows past ~200 lines or needs its own deep dive (for example, a dedicated “Adding a new architecture” cookbook). The entry :code:`docs/developer_guide.rst` would then become a short overview plus layered toctree, mirroring :doc:`/user_guide`.

DimeNet (:code:`dimenet`)
^^^^^^^^^^^^^^^^^^^^^^^^^

Gasteiger et al. (ICLR 2020) lives under :code:`enerzyme/models/dimenet/`
(:code:`interaction.py`, :code:`basis.py`, :code:`triplets.py`),
adapted from `gasteigerjo/dimenet <https://github.com/gasteigerjo/dimenet>`_ (MIT).
This is **original DimeNet** (bilinear SBF), not DimeNet++. Shared
:code:`DimeNetEnvelope` lives in :code:`enerzyme/models/mp/basis/envelope.py` with the
other radial envelopes. YAML :code:`BesselRBF` uses :code:`flavor: dimenet`.
Both DimeNet presets register the spherical Bessel tables under the
pre-Core ``PathRadialLayer``. The Core combines ``triplet_rbf`` with
the angular factors. Previous checkpoint keys are remapped on load.
The optional ``Head.project_tap`` protocol lets the readout store a
node tensor for each step and release the full edge state when no other
consumer needs it. Head hooks still see the original taps. Deep bilinear
paths amplify rounding in the shared basis gradient, so the FP32
projection group requires calibrated replay.

The Core emits hierarchical :code:`atom_feature`. Compose
:code:`HierachicalReadout` (:code:`head_type: mlp`) + :code:`EnergyReduce` /
:code:`Force` outside the Core. SBF zeros / normalizers use :code:`scipy`
(:code:`scipy.special.spherical_jn` + Brent). PyG parity
(:code:`test/test_dimenet_parity_ops.py`) uses optional
:code:`torch_geometric` (numpy 2 ``np.math`` shim in the test helper;
``DimeNet.forward`` is not called — no torch-sparse / torch-cluster).
Enerzymette only needs :code:`architecture: dimenet` plus a resolved
:code:`config.yaml`.

GemNet (:code:`gemnet`, :code:`gemnet-q`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Gasteiger, Becker, and Günnemann (NeurIPS 2021, arXiv:2106.08903) live under
:code:`enerzyme/models/gemnet/` (:code:`layers.py`,
:code:`basis.py`, :code:`geometry.py`). This is an original implementation.
`TUM-DAML/gemnet_pytorch <https://github.com/TUM-DAML/gemnet_pytorch>`_ is
Hippocratic License 2.0; do not vendor it, and do not import it from tests.
Register :code:`gemnet` / :code:`gemnet-t` / :code:`gemnett` and
:code:`gemnet-q` / :code:`gemnetq` in :code:`get_ff_core`. Reuse
:code:`BesselRBF(flavor="gemnet")`, :func:`enerzyme.models.cutoff.polynomial_envelope`,
DimeNet spherical-Bessel zeros and :code:`real_sph_harm_l0`,
:code:`RandomAtomEmbedding`, :code:`segment_sum_coo`, and
:meth:`BaseFFCore.adopt_radius_stack`. The triplet index is local: two
incoming edges share the receiver, which is not the DimeNet path triplet.
Use ``SubgraphRadialLayer`` for the degree-dependent Bessel inputs. It
selects the strict subgraph before evaluating each basis. The Q variant
also needs the wider central-bond graph. Prepare these row indices in
the topology pass and keep the distances in the differentiable graph.
The embedding retains aliases for direct calls and legacy checkpoints.
The Core emits hierarchical :code:`atom_feature`. Compose bias-free
:code:`HierachicalReadout` (:code:`head_type: dense`) + :code:`EnergyReduce` /
:code:`Force`. ``basis_cutoff`` must equal ``emb_cutoff``. GemNet-Q sets
``cutoff_sr`` and ``int_cutoff`` above that embedding cutoff. Variance scales
stay at 1. Upstream checkpoints are not loaded: the harmonic channel order,
the species-table initialization, and the fitted scales differ.
Enerzymette only needs :code:`architecture: gemnet-t` or
:code:`architecture: gemnet-q` plus a resolved :code:`config.yaml`.

GemNet-OC (:code:`gemnet-oc`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Gasteiger et al. (TMLR 2022, arXiv:2204.02782) extend that package with
:code:`stages_oc.py` and :code:`oc.py`. The interaction block follows
`facebookresearch/fairchem <https://github.com/facebookresearch/fairchem/tree/ocp2.0/ocpmodels/models>`__
on branch ``ocp2.0`` (MIT). Do not vendor it, and do not import it from tests.
Register :code:`gemnet-oc` / :code:`gemnetoc` / :code:`gemnet_oc`. Reuse
:class:`~enerzyme.models.gemnet.layers.TripletInteraction`,
:class:`~enerzyme.models.gemnet.layers.QuadrupletInteraction`,
:class:`~enerzyme.models.gemnet.layers.BilinearAggregate`, and
:func:`enerzyme.models.cutoff.polynomial_envelope`. The radial basis is
:code:`GaussianRBF(flavor="gemnet-oc")` at ``cutoff_sr``. Each capped
graph with the same cutoff selects the corresponding rows. Mirror the
canonical rows along with the main bonds. A different cutoff changes
the scaled distances and envelope and requires a separate expansion.
Tiled execution can also recompute rows to bound memory. Bind the layer with
``object.__setattr__`` so it stays parented only by ``pre_sequence``.
Quadruplet images use :func:`enerzyme.models.gemnet.geometry.quadruplet_graph`
with ``images=True``. GemNet-Q keeps the default ``images=False``. The Core
emits hierarchical :code:`atom_feature`. Compose the same bias-free
:code:`HierachicalReadout` and conservative :code:`Force`. Direct forces and
``qint_tags`` are not implemented. fairchem checkpoints do not load: the
edge concatenation order, the missing tag filter, the unit variance scales,
and the energy head all differ. Enerzymette only needs
:code:`architecture: gemnet-oc` plus a resolved :code:`config.yaml`.

M3GNet (:code:`m3gnet`)
^^^^^^^^^^^^^^^^^^^^^^^

Chen and Ong (Nat. Comput. Sci. 2022) live under :code:`enerzyme/models/m3gnet/`
(:code:`interaction.py`, :code:`basis.py`, :code:`geometry.py`).
The update rules follow `materialyzeai/matgl <https://github.com/materialyzeai/matgl>`_
(BSD). Do not import matgl, and do not load its checkpoints. Register
:code:`m3gnet` in :code:`get_ff_core`. Reuse
:func:`enerzyme.models.cutoff.polynomial_envelope` (order 3 on the three-body
term), DimeNet spherical-Bessel zeros / :code:`spherical_jn` /
:code:`real_sph_harm_l0`, :class:`~enerzyme.models.mp.nn.mlp.GatedMLP`,
:code:`RandomAtomEmbedding`, :code:`segment_sum_coo`, and
:meth:`BaseFFCore.adopt_radius_stack`. The bond expansion is the layer
:code:`SphericalBesselRBF` (flavor ``m3gnet``), not a :code:`BesselRBF` flavor:
its width is ``max_l * num_rbf`` and it carries no envelope.
:code:`threebody_cutoff` must be at most :code:`cutoff_sr`. The Core emits
flat :code:`atom_feature`. Compose :code:`SimpleReadout` (:code:`head_type: gated`)
+ :code:`EnergyReduce` / :code:`Force`. The gated head's hidden width follows
Core :code:`readout_hidden_width` (``units``). An isolated atom is the species
embedding, so the baseline is in that head rather than a zero descriptor.
:code:`Force` returns zero when that energy does not depend on coordinates.
Example: :code:`m3gnet_layers_example.yaml`. Tests: :code:`test/test_m3gnet_ops.py`,
:code:`test/test_m3gnet_core.py`. Enerzymette only needs :code:`architecture: m3gnet`
plus a resolved :code:`config.yaml`.

MatterSim (:code:`mattersim`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Yang et al. (arXiv:2405.04967) live under :code:`enerzyme/models/mattersim/`
(:code:`attention.py`). The :func:`~enerzyme.models.presets.triplet.mattersim` preset shares the M3GNet triplet-update components. Register :code:`mattersim`,
:code:`m3gnet-graphormer`, and :code:`m3gnet_graphormer`. The three-body
convolution, spherical Bessel basis, gated MLP, triplet index, and polynomial
envelope are the M3GNet ones. The added structural encoder is supplementary
section S1.3: a centrality sum :code:`Linear(m_ij Φ_ij)` on the receiver, then
multi-head attention whose logits add :code:`Linear(Φ_ij)` and whose weights
are multiplied by the order-3 polynomial mask after the softmax. :code:`Φ` is
:code:`GaussianRBF` with ``flavor: SchNet`` and ``apply_cutoff_fn: false``;
the Core renames that output to ``graphormer_rbf``. Keys and values are read
from ``idx_j``, which is the in-cell atom of a periodic image. ``num_attn_layers: 0``
and ``use_centrality: false`` is M3GNet. The paper's GeoMFormer direct-force
decoder and lattice stress head are not this potential. Forces stay on
:code:`Force`. :code:`microsoft/mattersim` ships M3GNet checkpoints only and
raises ``NotImplementedError`` for Graphormer; those checkpoints do not load.
Example: :code:`mattersim_layers_example.yaml`. Tests:
:code:`test/test_mattersim_ops.py`, :code:`test/test_mattersim_core.py`.
Enerzymette only needs :code:`architecture: mattersim` plus a resolved
:code:`config.yaml`.

CHGNet (:code:`chgnet`)
^^^^^^^^^^^^^^^^^^^^^^^

Deng et al. (Nat. Mach. Intell. 2023) live under :code:`enerzyme/models/chgnet/`
(:code:`interaction.py`, :code:`basis.py`, :code:`geometry.py`).
The update rules follow `CederGroupHub/chgnet <https://github.com/CederGroupHub/chgnet>`_.
Do not import that package, and do not load its checkpoints. Register
:code:`chgnet` in :code:`get_ff_core`. Reuse
:code:`BesselRBF(flavor="gemnet")` for both smooth radial bases,
:class:`~enerzyme.models.mp.nn.mlp.GatedMLP` (optional ``norm`` and
``dropout``), :func:`~enerzyme.models.m3gnet.geometry.receiver_triplets`,
:code:`RandomAtomEmbedding`, :code:`segment_sum_coo`, and
:meth:`BaseFFCore.adopt_radius_stack`. The angle Fourier series stays in the
Core because the bond graph is part of the interaction. The second Bessel
layer's ``cutoff_sr`` is ``bond_cutoff``; the Core renames its output to
``rbf_bg``. The neighbor list must be bidirectional. The Core emits
``atom_feature`` and ``atom_feature_charge``. Compose
:code:`AbsoluteLinearReadout` (field :code:`Ma`) and :code:`SimpleReadout`
(``head_type: mlp``, two hidden layers, ``use_bias_out: true``) +
:code:`EnergyReduce` / :code:`Force`. Energies are eV
(``Hartree_in_E ≈ 27.211``) and distances are Å. The reference layer norms
are ``gmlp_norm: layer`` and ``readout_norm: layer``. Example:
:code:`chgnet_layers_example.yaml`. Tests: :code:`test/test_chgnet_ops.py`,
:code:`test/test_chgnet_core.py`. Enerzymette only needs
:code:`architecture: chgnet` plus a resolved :code:`config.yaml`.

ALIGNN (:code:`alignn`)
^^^^^^^^^^^^^^^^^^^^^^^

Choudhary and DeCost (npj Comput. Mater. 2021) live under
:code:`enerzyme/models/alignn/` (:code:`interaction.py`,
:code:`geometry.py`). The update follows
`usnistgov/alignn <https://github.com/usnistgov/alignn>`_, including
``ALIGNNAtomWise``. Do not import that package, and do not load its
checkpoints. Register :code:`alignn` in :code:`get_ff_core`. Reuse
:func:`enerzyme.models.layers.rbf.alignn_gaussian_terms` through
:code:`GaussianRBF(flavor="alignn")` for the bond expansion,
:func:`enerzyme.models.cutoff.polynomial_envelope` only when
``multiply_envelope`` is set,
:code:`RandomAtomEmbedding`, :code:`segment_sum_coo`, and
:meth:`BaseFFCore.adopt_radius_stack`. Do not reuse
:func:`enerzyme.models.m3gnet.geometry.receiver_triplets` or the CHGNet bond
graph: ALIGNN's line graph is the directed head-to-tail graph, and the
message updates the outgoing bond. The cosine Gaussian on ``[-1, 1]`` stays
in the Core. ``update_order`` is ``code`` or ``paper``; the gate stays the
released per-channel sigmoid. One incoming edge cancels that gate, so the
angle reaches an atom only after the updated bond competes with another
incoming bond. The Core emits flat :code:`atom_feature`.
Compose :code:`SimpleReadout` (:code:`head_type: dense`) +
:code:`EnergyReduce` / :code:`Force`. The default widths are ALIGNN-FF.
``PUBLISHED_PROPERTY_CORE_PARAMS`` is the 4 + 4, hidden-256, batch-norm
property model. Batch norm needs more than one row; the force field uses
layer norm. Example: :code:`alignn_layers_example.yaml`. Tests:
:code:`test/test_alignn_ops.py`, :code:`test/test_alignn_core.py`.
Enerzymette only needs :code:`architecture: alignn` plus a resolved
:code:`config.yaml`.

SpinConv (:code:`spinconv`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Shuaibi et al. (arXiv:2106.09575) live under :code:`enerzyme/models/spinconv/`
(:code:`interaction.py`, :code:`geometry.py`). The grid
convolution follows
`facebookresearch/fairchem <https://github.com/facebookresearch/fairchem/blob/ocp2.0/ocpmodels/models/spinconv.py>`__
on branch ``ocp2.0``. Do not import that module, and do not load its
checkpoints. Register :code:`spinconv` in :code:`get_ff_core`. Reuse
:func:`enerzyme.models.layers.rbf.spinconv_gaussian_terms` through
:code:`GaussianRBF(flavor="spinconv")`,
:func:`enerzyme.models.layers.rbf.gaussian_expansion`,
:func:`enerzyme.models.cutoff.cosine_transition` for the second-axis weight,
:func:`enerzyme.models.activation.get_activation_fn` with fixed Swish
(``beta = 1``), :code:`RandomAtomEmbedding`, :code:`segment_sum_coo`, and
:meth:`BaseFFCore.adopt_radius_stack`. The latitude–longitude projection and
the species mixture stay in the Core. Each block maps a shared species
table. With ``scale_distances`` enabled, ``PairGaussianRBF`` owns the
ordered-pair gains, offsets and Gaussian buffers. The native stack keeps
the existing unscaled ``rbf`` output. Direct callers can override
``scaled_rbf`` in short-range edge order. The radial checkpoint map
translates the old ``embed.pair_scale.*``, ``embed.gaussian_center`` and
``embed.gaussian_coeff`` keys. Both implementations select neighbors on
physical distances. Their shared projection request records one frame
sample per convolution step when CUDA reductions are nondeterministic. ``residual_first`` defaults to false,
matching the released loop. The Core emits flat :code:`atom_feature` of
width ``mid_hidden_channels``. Compose :code:`SimpleReadout`
(:code:`head_type: dense`) + :code:`EnergyReduce` / :code:`Force`. Detach
the bilinear weights. That is the released ``force_estimator: grad`` path:
the bond partner sits on the pole, and the latitude / longitude Jacobian is
undefined there. When the second axis is parallel to the bond or has
zero weight, build the normal from a lab axis so the frame stays a
rotation. Do not add the released lab-frame ``1e-4``. The force-centric
direct head is not a layer. Example: :code:`spinconv_layers_example.yaml`.
Tests: :code:`test/test_spinconv_ops.py`, :code:`test/test_spinconv_core.py`.
Enerzymette only needs :code:`architecture: spinconv` plus a resolved
:code:`config.yaml`.

External UMA (:code:`uma_qs`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Register in :code:`get_ff_core` like other architectures. Keep fairchem imports inside :code:`enerzyme/models/esen/` so non-UMA installs do not import it until selected. Prefer shared :code:`layers/readout.py` and :code:`layers/spin.py` for Q/S heads. Package name :code:`esen/` is historical (UMA / eSCN-MD lineage); it is **not** the 2023 paper eSCN.

Native eSEN (:code:`esen`)
^^^^^^^^^^^^^^^^^^^^^^^^^^

Fu et al. (2025, arXiv:2502.12147) lives under :code:`enerzyme/models/esen/native/`
and is registered as :code:`architecture: esen`. The parent package
:code:`enerzyme/models/esen/` still exports :code:`UMAWrapperQS` lazily, so
importing the native Core does not import fairchem. The Core reuses shared
:code:`SO2_Convolution`, :code:`GateActivation`, :code:`SO3Linear`,
:code:`get_normalization_layer`, :code:`RadialFunction`, and
:code:`polynomial_envelope`. Species and distance embeddings stay in
:code:`RandomAtomEmbedding` and :code:`GaussianRBF(flavor="esen")` or
:code:`BesselRBF(flavor="esen")`. Compose :code:`SimpleReadout` +
:code:`EnergyReduce` + :code:`Force` outside the Core. Example:
:code:`esen_layers_example.yaml`. Tests: :code:`test/test_esen_core.py`.
Enerzymette only needs :code:`architecture: esen` plus a resolved
:code:`config.yaml`.

Native eSCN (:code:`escn`)
^^^^^^^^^^^^^^^^^^^^^^^^^^

Paper eSCN (Passaro & Zitnick, 2023) lives under :code:`enerzyme/models/escn/` with shared SO(2)/SO(3) primitives in :code:`enerzyme/models/mp/equivariant/` (including :code:`Jd.pt` in package data). The Core emits :code:`atom_feature` (l=0 scalars with :code:`feature_irreps = "Cx0e"`) and :code:`atom_sphere_feature` (SH grid layout for :code:`SphereSampleReadout`); compose :code:`SimpleReadout` / :code:`SphereSampleReadout` / :code:`EnergyReduce` / :code:`Force` outside the Core. No fairchem dependency. Offline numerical parity against vendored fairchem :code:`fairchem_core-1.10.0` blocks is in :code:`test/test_escn_parity_*.py` (ops + Message/LayerBlock; injected edge frames; not OC20 E/F). Enerzymette and other YAML-driven workflows only need :code:`architecture: escn` plus a resolved :code:`config.yaml` — checkpoint layout is unchanged.

EquiformerV2 (:code:`equiformer_v2`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Liao et al. (ICLR 2024) lives under :code:`enerzyme/models/equiformer_v2/` and uses rotation, component grids and :code:`SO3_LinearV2` from :code:`mp/equivariant/`. The Core emits the same :code:`atom_feature` / :code:`atom_sphere_feature` contract as eSCN; compose :code:`SimpleReadout` or :code:`EquiformerV2FeedForwardReadout` plus :code:`EnergyReduce` / :code:`Force` outside the Core. Offline parity vs vendored :code:`atomicarchitects/equiformer_v2` nets is in :code:`test/test_equiformer_v2_parity_*.py`. Enerzymette only needs :code:`architecture: equiformer_v2` plus a resolved :code:`config.yaml`.

EquFlashV2 (:code:`equflashv2`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Samsung Electronics' EquFlashV2 lives next to EquFlash in
:code:`enerzyme/models/equflash/` (:code:`defaults_v2.py`, :code:`interaction_v2.py`,
shared :code:`irreps.py`). Register via :code:`get_ff_core("equflashv2")`
(alias :code:`equflash_v2`). The reference repository is CC BY-NC-SA 4.0 and
uses cuequivariance; this stack is an e3nn reimplementation and does not load
those checkpoints. It reuses EquFlash's :code:`BesselRBF(flavor="equflash")`,
:code:`xplor` / :code:`cuton`, and :meth:`BaseFFCore.adopt_radius_stack`.
The channelwise convolution writes onto the requested irreps, so it does not
use :func:`tp_out_irreps_with_instructions` (that helper keeps one slot per
path for EquFlash's following linear). Messages go through
:func:`segment_sum_coo`. :code:`EquivariantRMSNormSH`,
:code:`SimpleReadout` (``activate_hidden: false``, ``use_bias: false``), and
:code:`AtomicAffine(order="scale_then_shift")` stay outside the convolution.
The Core emits flat :code:`atom_feature`. Example:
:code:`equflashv2_layers_example.yaml`. Tests: :code:`test/test_equflash_v2_core.py`.
Enerzymette: :code:`architecture: equflashv2` plus a resolved :code:`config.yaml`.

Nequix (:code:`nequix`)
^^^^^^^^^^^^^^^^^^^^^^^

Koker and Smidt (arXiv:2508.16067) lives under :code:`enerzyme/models/nequix/`
(:code:`interaction.py`). Register via
:code:`get_ff_core("nequix")`. Reuse :code:`OneHotAtomEmbedding`,
:code:`BesselRBF(flavor="equflash")`, :code:`cutoff_fn: nequip`,
:code:`RMSLayerNorm` in :code:`e3nn_nn`, a bias-free :code:`SimpleReadout`,
and :code:`AtomicAffine(order="scale_then_shift")`. The external
:code:`nequip` wrapper is unchanged and is not this model. Published MPtrj
hyperparameters are :code:`PUBLISHED_MP_CORE_PARAMS`. The default stack keeps
those widths small and uses the MPtrj neighbor normalization. Example:
:code:`nequix_layers_example.yaml`. Tests:
:code:`test/test_nequix_core.py`. Enerzymette: :code:`architecture: nequix`
plus a resolved :code:`config.yaml`.

EquiformerV3 (:code:`equiformer_v3`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Liao et al. (2026, arXiv:2604.09130) lives under :code:`enerzyme/models/equiformer_v3/` and uses merged layer norm, SwiGLU-S², :code:`SO2Linear`, :code:`SO3RotationFused` and :code:`SO3Grid` from :code:`mp/equivariant/`. Its attention uses :code:`PolynomialEnvelope` from :code:`mp/basis/` and :code:`GraphSoftmax` from :code:`mp/ops/`. The Core emits the same :code:`atom_feature` / :code:`atom_sphere_feature` contract as eSCN/V2; compose :code:`SimpleReadout` plus :code:`EnergyReduce` / :code:`Force` outside the Core. Offline parity vs vendored :code:`atomicarchitects/equiformer_v3` experimental nets is in :code:`test/test_equiformer_v3_parity_*.py`. Enerzymette only needs :code:`architecture: equiformer_v3` plus a resolved :code:`config.yaml`.

E2Former (:code:`e2former`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Li et al. (NeurIPS 2025 Spotlight, arXiv:2501.19216) lives under :code:`enerzyme/models/e2former/`,
adapted from `liyy2/E2Former <https://github.com/liyy2/E2Former>`_ (MIT). Register via
:code:`get_ff_core("e2former")`. The Core uses Wigner-6j factorization for equivariant
attention, reuses shared :code:`so3` RMSNorm / :code:`SO3Linear` and EquiformerV2's S²
:code:`FeedForwardNetwork`, and emits :code:`atom_feature` / :code:`atom_sphere_feature`.
Compose :code:`SimpleReadout` + :code:`EnergyReduce` / :code:`Force` outside the Core.
Requires equal channel multiplicity across degrees. Example:
:code:`e2former_layers_example.yaml`. Tests: :code:`test/test_e2former_core.py`,
:code:`test/test_e2former_wigner6j.py`, :code:`test/test_e2former_parity_ops.py`.

E2Former-V2 (:code:`e2former_v2`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Huang et al. (2026, arXiv:2601.16622) **reuses** :code:`E2FormerCore` with defaults in
:code:`e2former/v2.py` (:code:`attn_type: so2-first-order`, optional Triton sparse QK).
Same latent contract and post-core stack as V1. Example:
:code:`e2former_v2_layers_example.yaml`. Tests: :code:`test/test_e2former_v2_core.py`,
:code:`test/test_e2former_so2_tp.py`, :code:`test/test_e2former_triton_parity.py`.

E2Former-V3 (``e2former_v3``, ``e2former_v3_flash``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :mod:`enerzyme.models.presets.so2` factories build a ``ComposableCore``.
:mod:`enerzyme.models.e2former.roles` packs atom indices in high/low
order. Each role graph addresses its own query and source rows. Periodic
images share projected primary atoms and keep their individual edge data.
:mod:`enerzyme.models.e2former.v3` reuses invariant Q/K projections,
SO(3) linear maps, RMS normalization, EquiformerV3's S² grid MLP and
segment softmax. The latter uses a null logit of log(0.001) so the
softmax floor has the same scale before and after stabilization.
``PairRadialMLP`` projects the two node terms before edge gathering.
``RoleReadout`` is a separate layer. Run ``test/test_e2former_v3.py``
for equation, masking, periodic, training and replay checks.

E2Former-LSR (:code:`e2former_lsr`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Wang et al. (arXiv:2601.03774) adds atom–fragment bipartite long-range attention on top of
the short-range E2Former package (:code:`cutoff_lr`, :code:`long_layers`, late fusion).
Fragmentation defaults to online k-means; :code:`fragment_mode: precomputed` uses Datahub
:code:`cluster_ids`. Still emits :code:`atom_feature` / :code:`atom_sphere_feature`.
Example: :code:`e2former_lsr_layers_example.yaml`. Tests: :code:`test/test_e2former_lsr_core.py`.

DPA3 (:code:`dpa3`)
^^^^^^^^^^^^^^^^^^^^^

Zhang et al. (arXiv:2506.01686) live under :code:`enerzyme/models/dpa3/` (:code:`interaction.py`, :code:`geometry.py`). Register via :code:`get_ff_core("dpa3")`. DeePMD-kit is not imported. The Core is the order-2 repflow update only. Reuse :func:`enerzyme.models.cutoff.polynomial_transition` (the DeePMD radial gate), :func:`enerzyme.models.cutoff.exponential_switch` (Eq. 12), :func:`enerzyme.models.layers.symmetrize.dp_symmetrize`, :func:`enerzyme.models.functional.reduce_edge`, :func:`enerzyme.models.activation.resolve_scalar_activation` (including :code:`silut`), and :meth:`BaseFFCore.adopt_radius_stack`. :code:`RandomAtomEmbedding` is the initial node state. :code:`SimpleReadout`, :code:`AtomicAffine`, :code:`EnergyReduce`, and :code:`Force` stay outside. ``e_sel`` / ``a_sel`` are :math:`N_m`, not a fixed neighbor cap. Published widths are :code:`PUBLISHED_CORE_PARAMS`. Example: :code:`dpa3_layers_example.yaml`. Tests: :code:`test/test_dpa3_ops.py`, :code:`test/test_dpa3_core.py`. Enerzymette: :code:`architecture: dpa3` plus a resolved :code:`config.yaml`.

DPA4 (:code:`dpa4`)
^^^^^^^^^^^^^^^^^^^^^

DPA4 (Li et al., 2026, arXiv:2606.02419) lives under :code:`enerzyme/models/dpa4/` as :code:`interaction.py` / :code:`so2.py`. EMFA orchestration (:code:`SO2Convolution`, :code:`DynamicRadialDegreeMixer`, :code:`EdgeCache`) stays local. Shared pieces in :code:`enerzyme/models/mp/equivariant/` include :code:`C3CutoffEnvelope`, Apache e3x Lebedev tables (:code:`lebedev_grids.npz`, also used by EFA) / :code:`S2LebedevProjector`, packed/m-major :code:`indexing`, :code:`FocusSO2Linear`, :code:`SO3FocusLinear`, :code:`SO3GatedActivation`, :code:`EquivariantDegreeRMSNorm`, :code:`BesselC3RadialBasis` / :code:`RadialMLP`, and quaternion edge frames (:code:`build_edge_quaternion`) that share the e3nn/:code:`Jd` Wigner-D backend (:code:`wigner_from_rotation_matrix`) with eSCN / EquiformerV2 / EquiformerV3. :code:`WignerDCalculator` maps :code:`R(q)` into DPA4's historical Cartesian basis (:code:`A R Aᵀ`) before that backend so SO(2) / GIE stay equivariant for any :code:`lmax` in :code:`Jd.pt`. Flat lat–long :code:`SO3Grid` and Lebedev :code:`S2LebedevProjector` share the :code:`S2GridProjector` contract (:code:`to_grid` / :code:`from_grid`); EquiformerV3 FFN uses :code:`SO3Grid`, DPA4 FFN defaults to Lebedev. The Core emits :code:`atom_feature` / :code:`atom_sphere_feature`; compose :code:`SimpleReadout`, :code:`EnergyReduce`, and :code:`Force` outside it. Tests: :code:`test/test_dpa4_core.py`, :code:`test/test_dpa4_parity_ops.py`, :code:`test/test_so3_wigner_backend.py`, :code:`test/test_so3_grid.py`. Enerzymette only needs :code:`architecture: dpa4` plus a resolved :code:`config.yaml`.

DPA4C (:code:`dpa4c`)
^^^^^^^^^^^^^^^^^^^^^

Li et al. (arXiv:2608.19041) live under :code:`enerzyme/models/dpa4c/` (:code:`geometry.py`, :code:`radial.py`, :code:`readout.py`). Register via :code:`get_ff_core("dpa4c")`. DeePMD-kit is not imported. The :code:`DPA4CRadial` layer computes the shared SwiGLU radial map. The Core applies ordered-pair FiLM from the atom embedding, real Cartesian harmonics through degree 4 and fixed polynomial invariants (Grams, bispectrum, projected quartic). Reuse :class:`~enerzyme.models.cutoff.C3CutoffEnvelope`, :class:`~enerzyme.models.mp.basis.radial.BesselC3RadialBasis` with ``apply_envelope=False``, :func:`~enerzyme.models.functional.reduce_edge`, and :func:`~enerzyme.models.mp.equivariant.s2.lebedev.load_lebedev_rule` for the Gaunt tables. :code:`RandomAtomEmbedding` is the initial scalar feature and is concatenated again at the end of the descriptor. :code:`SimpleReadout` with ``head_type: mlp`` and ``identity_residual: true`` is the energy MLP. :code:`AtomicAffine`, :code:`EnergyReduce`, and :code:`Force` stay outside. Published grades are :code:`PUBLISHED_GRADES`. :meth:`DPA4CCore.fit_output_calibration` freezes the diagonal preconditioner; a geometric column with RMS at most ``1e-12`` keeps scale 1, and the default preconditioner is the identity. ``build`` rejects ``cutoff_fn`` and the forward rejects self-loops. Duo blocks, native spin, charge conditioning, and compressed CUDA inference are outside this port. Example: :code:`dpa4c_layers_example.yaml`. Tests: :code:`test/test_dpa4c_ops.py`, :code:`test/test_dpa4c_core.py`. Enerzymette: :code:`architecture: dpa4c` plus a resolved :code:`config.yaml`.

TACE (:code:`tace`)
^^^^^^^^^^^^^^^^^^^

Xu et al. (arXiv:2509.14961; Cartesian-3j arXiv:2512.16882) lives under :code:`enerzyme/models/tace/` (:code:`interaction.py`), adapted from `xvzemin/tace <https://github.com/xvzemin/tace>`_ (MIT). Shared flat-Irreps helpers (:code:`IrrepsLinear`, :code:`generate_paths`, :code:`O3ScatterTensorProduct`, :code:`get_gated_nonlinear`, …) live in :code:`enerzyme/models/mp/equivariant/e3nn/`; radial channel MLPs use :code:`blocks.radial_mlp.RadialMLP`. Register via :code:`get_ff_core("tace")`. Core param :code:`tensor_basis` selects spherical e3nn CGTP or Cartesian ICT (:code:`cartnn` vendored from tace v0.1.0 + :code:`cartesian/`). Scope includes edge embedding/update, BB element-aware residual, and density/avg scatter-norm; TECE / SO2 / RRA live under :code:`architecture: tece`; ZBL / LES / UIE stay out. Emit :code:`atom_feature` for :code:`SimpleReadout`. Examples: :code:`tace_layers_example.yaml`, :code:`tace_cartesian_layers_example.yaml`. Tests: :code:`test/test_tace_*.py`.

TECE (:code:`tece`)
^^^^^^^^^^^^^^^^^^^

Xu et al. (arXiv:2607.10664) lives under :code:`enerzyme/models/tece/` (:code:`interaction.py`), adapted from `xvzemin/tace <https://github.com/xvzemin/tace>`_ v0.2.0 (MIT). Register via :code:`get_ff_core("tece")`. The Core seeds equivariant features from scalar embeddings, then stacks uvSO2 interactions with Edge Cluster Expansion (:code:`ComplexProductBasis`) and Radial Rotary Attention, plus node-side :code:`CgtpACE` reused from TACE. Shared SO(2) primitives (:code:`WignerD` recursive/direct, :code:`uvSO2Linear`, :code:`SO2Gate`, :code:`LayoutTransform`) live in :code:`enerzyme/models/mp/equivariant/`. Requires :code:`Lmax == lmax`. Do not conflate RRA with EFA Euclidean RoPE. Emit :code:`atom_feature` for :code:`SimpleReadout`. Example: :code:`tece_layers_example.yaml`. Tests: :code:`test/test_tece_*.py`. Enerzymette: :code:`architecture: tece` + resolved :code:`config.yaml`.

Allegro (:code:`allegro`)
^^^^^^^^^^^^^^^^^^^^^^^^^

Musaelian et al. (Nat. Commun. 2023) live under :code:`enerzyme/models/allegro/` (:code:`interaction.py`, :code:`irreps.py`). Register via :code:`get_ff_core("allegro")`. Reuse :code:`BesselRBF(flavor="nequip")`, :class:`~enerzyme.models.mp.nn.mlp.VariancePreservingMLP` (the NequIP scalar-MLP init, also the :code:`EdgeReadout` head), :func:`enerzyme.models.nequip.interaction.tp_path_exists`, and :meth:`BaseFFCore.adopt_radius_stack`. The species tables are :code:`PairChemicalRadial`, not inside the Core. The Core emits ``edge_feature``. :code:`EdgeReadout` and :code:`EdgeEnergyReduce` are shared layers so a later pair model can reuse the same head and the same directed sum. ``avg_num_neighbors`` is a build parameter read by both the environment sum and the energy sum. Example: :code:`allegro_layers_example.yaml`. Tests: :code:`test/test_allegro_core.py`. Enerzymette: :code:`architecture: allegro` + resolved :code:`config.yaml`. Checkpoints from mir-group/allegro are not weight-compatible.

NequIP (:code:`nequip`)
^^^^^^^^^^^^^^^^^^^^^^^

Batzner et al. (Nat. Commun. 2022) live under :code:`enerzyme/models/nequip/` (:code:`interaction.py`). Register via :code:`get_ff_core("nequip")`. The external ``nequip`` wrapper has been removed; do not import that package. Reuse :code:`BesselRBF(flavor="nequip")` (sinc basis × :code:`PolynomialEnvelope` × :math:`2\pi/r_{\max}^2`), :code:`RandomAtomEmbedding`, :code:`tp_out_irreps_with_instructions` / e3nn :code:`Gate`, :func:`enerzyme.models.activation.resolve_scalar_activation`, and :meth:`BaseFFCore.adopt_radius_stack`. The species embedding is the initial scalar state and the fixed node attribute for the self-connection. The first layer omits that connection unless :code:`sc_first` (isolated atoms stay at zero). The last convolution emits :math:`\ell=0` only, so :code:`atom_feature` is ``{F}x0e`` for :code:`SimpleReadout`. Per-element shift is :code:`AtomicAffine`, not a head inside the Core. Presets ``S``–``XL`` follow the current foundation widths; ``paper`` is the 2022 radial MLP. Example: :code:`nequip_layers_example.yaml`. Tests: :code:`test/test_nequip_core.py`. Enerzymette: :code:`architecture: nequip` + resolved :code:`config.yaml`. Checkpoints from mir-group/nequip are not weight-compatible.

EQNorm (:code:`eqnorm`)
^^^^^^^^^^^^^^^^^^^^^^^

Chen, Fu, Yang, and Chen live under :code:`enerzyme/models/eqnorm/`
(:code:`interaction.py`, :code:`layernorm.py`). The update
follows `yzchen08/eqnorm <https://github.com/yzchen08/eqnorm>`_ (MIT). Do not
import that package, and do not load its checkpoints. Register :code:`eqnorm`
in :code:`get_ff_core`. Reuse :code:`OneHotAtomEmbedding`,
:code:`BesselRBF(flavor="equflash")` windowed by :code:`cutoff_fn: nequip`,
:func:`enerzyme.models.nequip.interaction.tp_path_exists`, e3nn :code:`Gate`
and :code:`FullyConnectedNet`, :func:`enerzyme.models.functional.reduce_edge`,
:class:`~enerzyme.models.mp.nn.mlp.VariancePreservingMLP` (the scalar head),
and :meth:`BaseFFCore.adopt_radius_stack`. The species linear stays in the
Core: both the tensor state and the scalar accumulator start there.
:func:`enerzyme.models.eqnorm.interaction.eqnorm_tp_paths` keeps the reference
instruction order; :func:`tp_out_irreps_with_instructions` sorts that order
for Nequix, so the two must not be swapped.
:class:`~enerzyme.models.eqnorm.layernorm.EqnormRMSNorm` is the reference
degree-balanced norm. eSEN :class:`~enerzyme.models.mp.equivariant.e3nn.rms_norm.RMSLayerNorm`
uses a different reduction and does not replace it. Each layer is a tensor
convolution, a gate, and a scalar convolution. The scalar convolution does
not write the tensor state. ``normalization`` is ``constant`` (MPtrj, and the
max variant with ``message_envelope``) or ``degree`` (OMat).
``polynomial_p`` is the second window and is read only when
``message_envelope`` is true. :func:`enerzyme.models.cutoff.nequip_envelope`
is fixed at exponent 6, so that Core value stays 6 and the two windows match.
The Core emits
flat :code:`atom_feature`. Compose :code:`SimpleReadout`
(``head_type: variance_preserving``, hidden width ``num_features // 2``) +
:code:`AtomicAffine` (``order: scale_then_shift``) + :code:`EnergyReduce` /
:code:`Force`. Published widths are :code:`PUBLISHED_MPTRJ_CORE_PARAMS`,
:code:`PUBLISHED_MAX_CORE_PARAMS`, and :code:`PUBLISHED_OMAT_CORE_PARAMS`.
Example: :code:`eqnorm_layers_example.yaml`. Tests:
:code:`test/test_eqnorm_ops.py`, :code:`test/test_eqnorm_core.py`.
Enerzymette only needs :code:`architecture: eqnorm` plus a resolved
:code:`config.yaml`.

FACTO (:code:`facto`)
^^^^^^^^^^^^^^^^^^^^^

Liu et al. (arXiv:2611.03276) live under :code:`enerzyme/models/facto/` (:code:`geometry.py`, :code:`interaction.py`, :code:`readout.py`). There is no upstream repository. Register via :code:`get_ff_core("facto")`. The degree-9 window is :func:`enerzyme.models.cutoff.facto_polynomial_cutoff` (YAML :code:`cutoff_fn: facto`), distinct from :class:`~enerzyme.models.cutoff.C3CutoffEnvelope`. Real spherical harmonics reuse :func:`enerzyme.models.mp.basis.angular.spherical_harmonics` with ``layout="e3nn"`` and integral normalization, which covers ``L=6``. The Core emits hierarchical scalars plus isolated-atom states; :code:`FACTOEnergyReadout` and :code:`ZBLRepulsionEnergy` stay outside it. The 31-d elemental table is an Enerzyme stand-in — the paper does not list the components — and stops at Z=94. CUDA neighbor kernels and BF16×3 emulation are intentionally not ported. Tests: :code:`test/test_facto_ops.py`, :code:`test/test_facto_core.py`. Enerzymette: :code:`architecture: facto` + resolved :code:`config.yaml`.

CACE (:code:`cace`)
^^^^^^^^^^^^^^^^^^^

Cheng (npj Comput. Mater. 2024) lives under :code:`enerzyme/models/cace/` (:code:`basis.py`, :code:`interaction.py`, :code:`readout.py`, :code:`presets.py`). Register via :code:`get_ff_core("cace")`. This is an original implementation of the published Cartesian contraction. `BingqingCheng/cace <https://github.com/BingqingCheng/cace>`_ is CC BY-NC 4.0 and is not imported; do not vendor it, and do not expect its checkpoints to load. Reuse :code:`BesselRBF` (default flavor, ``apply_cutoff_fn: false``), :code:`RandomAtomEmbedding`, :func:`enerzyme.models.cutoff.polynomial_envelope`, and :code:`EnergyReduce` / :code:`Force`. The monomial list and the body-order contraction stay in the package: they are the Cartesian cluster expansion, and a spherical-harmonic tensor product is not used. The Core emits :code:`atom_feature` ``[N, F]``. :code:`CACEEnergyReadout` is the linear map plus the SiLU MLP; :code:`SimpleReadout` also fits. Presets follow the cacefit training scripts (``water``, ``water-local``, ``ethanol``, ``bpa``, ``hea``). Leave ``cutoff_fn`` unset so the envelope order stays on the Core. Tests: :code:`test/test_cace_ops.py`, :code:`test/test_cace_core.py`. Enerzymette: :code:`architecture: cace` + resolved :code:`config.yaml`.

CAMP (:code:`camp`)
^^^^^^^^^^^^^^^^^^^

Wen, Huang, Dai, and Adhikari (npj Comput. Mater. 2025) live under :code:`enerzyme/models/camp/` (:code:`moment.py`, :code:`radial.py`, :code:`rules.py`, :code:`readout.py`, :code:`presets.py`). Register via :code:`get_ff_core("camp")`. This is an original implementation of the published Cartesian moments. `wengroup/camp <https://github.com/wengroup/camp>`_ is not imported; do not vendor it, and do not expect its checkpoints to load. Reuse :code:`RandomAtomEmbedding`, :code:`RangeSeparation`, :func:`enerzyme.models.cutoff.polynomial_envelope`, and :code:`EnergyReduce` / :code:`Force`. The :code:`CAMPRadial` layer shares the Chebyshev expansion of ``r / cutoff`` while keeping a distinct species-pair table per step and an MLP per path. The moment rules are the supplement's full contraction onto the highest rank, not a spherical Clebsch–Gordan product. The Core emits :code:`atom_feature` ``[N, C, T]``. :code:`CAMPEnergyReadout` is the per-layer head; :code:`SimpleReadout` reads the last layer. Presets follow Table S5. ``dim_embedding`` is ``max_u + 1``. Leave ``cutoff_fn`` unset. Tests: :code:`test/test_camp_ops.py`, :code:`test/test_camp_core.py`. Enerzymette: :code:`architecture: camp` + resolved :code:`config.yaml`. Set ``atomic_numbers`` and ``avg_num_neighbors`` in that YAML.

GRACE (:code:`grace`)
^^^^^^^^^^^^^^^^^^^^^

Lysogorskiy, Bochkarev, and Drautz (arXiv:2508.17936; method in Phys. Rev. X 14, 021036) live under :code:`enerzyme/models/grace/` (:code:`basis.py`, :code:`coupling.py`, :code:`radial.py`, :code:`readout.py`, :code:`presets.py`). Register via :code:`get_ff_core("grace")`. This is an original implementation of the published recursion. `grace-tensorpotential <https://github.com/ICAMS/grace-tensorpotential>`_ is Academic Software License and is not imported; do not vendor it, and do not expect its checkpoints to load. Reuse :code:`RandomAtomEmbedding`, :code:`RangeSeparation`, real spherical harmonics (:code:`layout="e3nn"`), :func:`enerzyme.models.cutoff.powered_cosine_window`, :func:`enerzyme.models.functional.reduce_edge`, and :code:`EnergyReduce` / :code:`Force`. The :code:`GRACERadial` layer evaluates the basis and powered cosine once, then applies each block's independent projection. :code:`mp.equivariant.product_ladder` supplies the channel-aligned products to native blocks and recipes. The Core emits :code:`atom_feature` ``[N, n_densities]``. :code:`GRACEEnergyReadout` implements the foundation linear+MLP head and the Finnis–Sinclair powers; :code:`SimpleReadout` also fits. Presets follow Table S1 and the public preset defaults. Tests: :code:`test/test_grace_ops.py`, :code:`test/test_grace_core.py`. Enerzymette: :code:`architecture: grace` + resolved :code:`config.yaml`.

Geodite (:code:`geodite`)
^^^^^^^^^^^^^^^^^^^^^^^^^

Reschützegger et al. (J. Chem. Theory Comput. 2026, doi:10.1021/acs.jctc.6c00712) live under :code:`enerzyme/models/geodite/` (:code:`geometry.py`, :code:`interaction.py`). Register via :code:`get_ff_core("geodite")`. Adapted from `IBM/materials <https://github.com/IBM/materials/tree/main/models/pos_egnn/mlip>`_ (Apache-2.0). IBM checkpoints do not load. Reuse :code:`BesselRBF` (default flavor, ``apply_cutoff_fn: false``), :code:`RandomAtomEmbedding`, :code:`HierachicalReadout` (bias-free dense heads), :code:`EnergyReduce` / :code:`Force`, and :func:`enerzyme.models.cutoff.polynomial_envelope` (scalar or per-edge cutoff). New shared layers are :code:`RadialWindow`, :code:`IsolatedAtomResidual`, and :code:`ScreenedZBLRepulsionEnergy`. The polynomial spherical harmonics through :code:`lmax` 4 live in :mod:`enerzyme.models.mp.basis.angular` and are re-exported from the package. ViSNet uses the ``lmax <= 2`` prefix. The component order is the inner-product basis (``l = 1`` is ``(x, y, z)``). :func:`enerzyme.models.mp.ops.rejection.vector_rejection` is shared with ViSNet. The Core emits :code:`atom_feature` ``[N, C, K]``, :code:`isolated_atom_feature`, and :code:`atom_steerable_feature`. Leave ``cutoff_fn`` unset so the envelope stays in :code:`RadialWindow`. The default stack is Geodite-MP in eV. Example: :code:`geodite_layers_example.yaml`. Tests: :code:`test/test_geodite_ops.py`, :code:`test/test_geodite_core.py`. Enerzymette: :code:`architecture: geodite` + resolved :code:`config.yaml`.

PaiNN (:code:`painn`)
^^^^^^^^^^^^^^^^^^^^^

Schütt, Unke, and Gastegger (ICML 2021, arXiv:2102.03150) live under :code:`enerzyme/models/painn/` (:code:`interaction.py`), adapted from SchNetPack 2.0.4 (MIT). Register via :code:`get_ff_core("painn")`. Reuse :code:`BesselRBF(flavor="painn")`, :code:`cosine` cutoff values from :code:`RangeSeparation`, and :code:`RandomAtomEmbedding`. The Core emits :code:`atom_feature` and Cartesian :code:`atom_vector_feature` ``[N, 3, F]``. Scalar properties use :code:`SimpleReadout` (:code:`two_layer` + :code:`pyramidal: true` matches the SchNetPack two-layer width schedule; pass SiLU as ``swish`` with ``alpha=beta=1``, ``learnable: false``). Dipole and polarizability use :code:`EquivariantDipole` / :code:`EquivariantPolarizability`. The gated block itself is :code:`enerzyme.models.mp.nn.gate` so later Cartesian cores can share it. The optional :code:`xpainn` preset uses XequiNet. Examples: :code:`painn_layers_example.yaml`, :code:`painn_spectra_layers_example.yaml`. Tests: :code:`test/test_painn_*.py`. Enerzymette: :code:`architecture: painn` + resolved :code:`config.yaml`. The ASE calculator and :code:`enerzyme listen` copy :code:`polarizability` when the stack emits it.

REANN (:code:`reann`)
^^^^^^^^^^^^^^^^^^^^^

Zhang, Xia, and Jiang (J. Chem. Phys. 2022) live under :code:`enerzyme/models/reann/` (:code:`density.py`, :code:`network.py`). Register via :code:`get_ff_core("reann")`. Do not import `zhangylch/REANN <https://github.com/zhangylch/REANN>`_; its checkpoints do not load. Reuse :code:`RandomAtomEmbedding`, :code:`SpeciesGaussianRBF`, :code:`EdgeEnvelope` with :code:`kind: squared_cosine`, :class:`~enerzyme.models.activation.ReluLike`, :class:`~enerzyme.models.activation.TanhLike`, :class:`~enerzyme.models.activation.Swish`, and :code:`SimpleReadout`. The new shared head is :class:`~enerzyme.models.layers.response.DerivativePolarizabilityLayer` for any scalar Core. ``num_iterations = 0`` is EANN. ``RangeSeparation`` ``cutoff_sr`` must equal the Core cutoff, because the neighbor list and the squared cosine window share that radius. Per-element coefficient networks need ``atomic_numbers``. The energy head stays a shared readout. :func:`enerzyme.models.reann.density.lift_orbitals`, :func:`enerzyme.models.reann.density.aggregate_weighted_orbitals`, and :func:`enerzyme.models.reann.density.invariant_orbital_density` are the pieces EquiREANN reuses. Example: :code:`reann_layers_example.yaml`. Tests: :code:`test/test_reann_ops.py`, :code:`test/test_reann_core.py`. Enerzymette: :code:`architecture: reann` + resolved :code:`config.yaml`.

EquiREANN (:code:`equireann`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Wu, Xia, Zhang, and Jiang (J. Phys. Chem. A 2024) live under :code:`enerzyme/models/equireann/` (:code:`message.py`). Register via :code:`get_ff_core("equireann")`. Aliases are :code:`equi-reann` and :code:`equi_reann`. Do not import `bjiangch/EquiREANN <https://github.com/bjiangch/EquiREANN>`_; its checkpoints do not load. The :func:`~enerzyme.models.presets.cartesian_tensor.equireann` and :func:`~enerzyme.models.presets.cartesian_tensor.reann` presets share their orbital-density construction and use their respective contraction tensors. Both presets consume the same precomputed neighbor basis and cutoff window. The window multiplies each new pair orbital and each transmitted neighbor orbital exactly once. :func:`enerzyme.models.equireann.message.add_neighbor_orbital` is the only new tensor step: ``pair + fc * ψ_neighbor``. The Core still emits invariant :code:`atom_feature`, so :code:`SimpleReadout`, :code:`AtomicCharge2Dipole`, and :code:`DerivativePolarizability` apply unchanged. ``num_iterations = 0`` matches REANN. The contraction has one slice per iteration. Example: :code:`equireann_layers_example.yaml`. Tests: :code:`test/test_equireann_ops.py`, :code:`test/test_equireann_core.py`. Enerzymette: :code:`architecture: equireann` + resolved :code:`config.yaml`.

NewtonNet (:code:`newtonnet`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Haghighatlari et al. (Digital Discovery 2022, arXiv:2108.02913) live under :code:`enerzyme/models/newtonnet/` (:code:`interaction.py`, :code:`loss.py`). Register via :code:`get_ff_core("newtonnet")`. Do not import `THGLab/NewtonNet <https://github.com/THGLab/NewtonNet>`_; its checkpoints do not load. Reuse :code:`BesselRBF` (default flavor, ``apply_cutoff_fn: false``), :code:`RandomAtomEmbedding`, :func:`enerzyme.models.cutoff.polynomial_envelope`, :func:`enerzyme.models.functional.segment_sum_coo`, and :code:`SimpleReadout` (``head_type: mlp``, ``hidden_dims: [128, 64]``). The envelope is applied inside the Core after each layer's radial linear. The default order is 9. ``variant: paper`` is Eqs. 7–17, including a separate displacement. ``variant: repo`` is ``InteractionNet`` on the repository ``main`` branch; its energy head is two hidden layers of width ``F``. Both emit :code:`atom_feature`, Cartesian :code:`atom_vector_feature` ``[N, 3, F]``, and :code:`latent_force` ``[N, 3]``, so :code:`EquivariantDipole` / :code:`EquivariantPolarizability` apply unchanged. Conservative forces stay on :code:`Force`. ``layer_norm`` applies to the invariant features only. ``latent_force_cosine`` is available to both the NewtonNet and recipe presets. Example: :code:`newtonnet_layers_example.yaml`. Tests: :code:`test/test_newtonnet_ops.py`, :code:`test/test_newtonnet_core.py`. Enerzymette: :code:`architecture: newtonnet` + resolved :code:`config.yaml`.

LEFTNet (:code:`leftnet`) and AlphaNet (:code:`alphanet`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Du et al. (NeurIPS 2023, arXiv:2304.04757) live under :code:`enerzyme/models/leftnet/`. Yin et al. (npj Comput. Mater. 2025, arXiv:2501.07155) live under :code:`enerzyme/models/alphanet/`. Register via :code:`get_ff_core("leftnet")` and :code:`get_ff_core("alphanet")`. Do not import `yuanqidu/LeftNet <https://github.com/yuanqidu/LeftNet>`_ or `zmyybc/AlphaNet <https://github.com/zmyybc/AlphaNet/tree/jax_and_zbl>`_; their checkpoints do not load. Shared frames, local substructure encoding, the radial filter, the Cartesian message, and the frame transition live in :code:`enerzyme/models/mp/message/frame/`. LEFTNet reads :code:`ExpNormalSmearing` with ``alpha: 1`` and centers each graph before the edge cross product. ``fte_scalarization: l2`` is the released norm. ``frame`` is the paper node-frame update. AlphaNet reads :code:`BesselRBF` (``flavor: equflash``, ``apply_cutoff_fn: false``), LayerNorms one species embedding, and keeps a complex matrix-product state beside the scalar stream. The released edge frame is unnormalized, and its first axis is the unit ``vij``. The default frame transition is ``l2``, so the Core stays rotationally equivariant. ``l1`` is the released sum of absolute Cartesian components and is opt-in. Atoms with no neighbors use the identity node frame. Both Cores emit :code:`atom_feature` and Cartesian :code:`atom_vector_feature` ``[N, 3, F]``. AlphaNet also emits :code:`quantum_feature`. :code:`SimpleReadout`, :code:`AtomicAffine`, :code:`EnergyReduce`, and :code:`Force` stay outside, so :code:`EquivariantDipole` applies. The reference ZBL term is not inside the Core. Examples: :code:`leftnet_layers_example.yaml`, :code:`alphanet_layers_example.yaml`. Tests: :code:`test/test_local_frame_ops.py`, :code:`test/test_leftnet_core.py`, :code:`test/test_alphanet_core.py`. Enerzymette: :code:`architecture: leftnet` or :code:`architecture: alphanet` + resolved :code:`config.yaml`.

Equivariant Transformer (:code:`et`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Thölke and De Fabritiis (ICLR 2022, arXiv:2202.02541) live under :code:`enerzyme/models/et/` (:code:`interaction.py`). Register via :code:`get_ff_core("et")`. Aliases are :code:`torchmd-et`, :code:`torchmd_et`, and :code:`equivariant-transformer`. The pure PyTorch rules follow ``torchmdnet.models.torchmd_et`` (MIT). Do not import that package, do not port the Warp neighbor kernels, and do not expect its checkpoints to load. Reuse :code:`ExpNormalSmearing`, :code:`cosine` windows from :code:`RangeSeparation`, :code:`RandomAtomEmbedding` (the atom state and, inside the neighbor block, the second species table), :func:`enerzyme.models.mp.ops.self_pairs.unit_direction`, :func:`enerzyme.models.functional.reduce_edge`, and :code:`SimpleReadout` (``two_layer`` + ``pyramidal: true``, exact SiLU). ET and TensorNet share the pre-Core self-pair construction. The Core emits invariant :code:`atom_feature` and Cartesian :code:`atom_vector_feature` ``[N, 3, F]``, so :code:`EquivariantDipole` and :code:`EquivariantPolarizability` apply. ``vector_cutoff: true`` is the current MD17/QM9 example; ``false`` is the 2022 paper. QM9 widths are :code:`PUBLISHED_QM9_CORE_PARAMS`. Example: :code:`et_layers_example.yaml`. Tests: :code:`test/test_et_ops.py`, :code:`test/test_et_core.py`. Enerzymette: :code:`architecture: et` + resolved :code:`config.yaml`.

QuinNet (:code:`quinnet`)
^^^^^^^^^^^^^^^^^^^^^^^^^

Wang et al. (NeurIPS 2023) live under :code:`enerzyme/models/quinnet/` (:code:`interaction.py`). Register via :code:`get_ff_core("quinnet")`. Aliases are :code:`quin-net` and :code:`quin_net`. The pure PyTorch rules follow ``src/models/quinnet.py`` in `Zun-Wang/QuinNet <https://github.com/Zun-Wang/QuinNet>`_ (MIT). Do not import that package and do not expect its checkpoints to load. Reuse :code:`ExpNormalSmearing`, :code:`cosine` windows from :code:`RangeSeparation`, :code:`RandomAtomEmbedding`, :class:`~enerzyme.models.et.interaction.ETNeighborEmbedding`, :class:`~enerzyme.models.visnet.interaction.EdgeEmbedding`, :func:`enerzyme.models.mp.basis.angular.polynomial_spherical_harmonics`, :func:`enerzyme.models.mp.ops.rejection.vector_rejection`, and :code:`SimpleReadout` (``two_layer`` + ``pyramidal: true``, exact SiLU). The angular state is the 8-channel ``lmax`` 2 prefix and starts at zero, so the six geometric channels enter on the second block. The public vector is the ``l = 1`` slice, so the Cartesian tensor heads apply. ``atom_l2_feature`` is the other five channels. The three edge invariants scatter onto the sender. The reference neighbor cap of 32 is not applied. Aspirin widths are :code:`PUBLISHED_MD17_CORE_PARAMS`. Example: :code:`quinnet_layers_example.yaml`. Tests: :code:`test/test_quinnet_ops.py`, :code:`test/test_quinnet_core.py`. Enerzymette: :code:`architecture: quinnet` + resolved :code:`config.yaml`.

ViSNet (:code:`visnet`)
^^^^^^^^^^^^^^^^^^^^^^^

Wang et al. (Nat. Commun. 2024, doi:10.1038/s41467-023-43720-2) live under :code:`enerzyme/models/visnet/` (:code:`interaction.py`). Register via :code:`get_ff_core("visnet")`. Aliases are :code:`vis-net` and :code:`vis_net`. The pure PyTorch rules follow ``visnet.models.visnet_block`` on `microsoft/AI2BMD <https://github.com/microsoft/AI2BMD/tree/ViSNet>`_ branch ``ViSNet`` (MIT). Do not import that package and do not expect its checkpoints to load. Reuse :code:`ExpNormalSmearing`, :code:`cosine` windows from :code:`RangeSeparation`, :code:`RandomAtomEmbedding`, :class:`~enerzyme.models.et.interaction.ETNeighborEmbedding`, :func:`enerzyme.models.mp.basis.angular.polynomial_spherical_harmonics`, :func:`enerzyme.models.mp.ops.rejection.vector_rejection`, and :code:`SimpleReadout` (``two_layer`` + ``pyramidal: true``, exact SiLU). ``lmax`` 1 or 2 only; VecLayerNorm accepts 3 or 8 angular channels. The public vector is the ``l = 1`` slice, so the Cartesian tensor heads apply at ``lmax: 2``. ``atom_l2_feature`` is the other five channels. ``vertex_type: none`` is the published YAML null. The reference neighbor cap of 32 is not applied. MD17 widths are :code:`PUBLISHED_MD17_CORE_PARAMS`. QM9 is :code:`PUBLISHED_QM9_CORE_PARAMS` (``vecnorm_type: max_min``). :meth:`ViSNetCore.encode_state` is the pre-norm stack ViSNet-LSRM calls. Example: :code:`visnet_layers_example.yaml`. Tests: :code:`test/test_visnet_ops.py`, :code:`test/test_visnet_core.py`. Enerzymette: :code:`architecture: visnet` + resolved :code:`config.yaml`.

PENNe (:code:`penne`)
^^^^^^^^^^^^^^^^^^^^^^

The factory in :code:`models/presets/penne.py` combines :code:`FieldEmbed`,
:code:`SiteInteraction` blocks and a feature head. The vector sign in S1 is
the opposite of Enerzyme's :code:`vij_sr`. All C site charges start equal
and receive the same transfer in S6, so the state stores one total per atom.
Adding each directed transfer to the sender and subtracting it from the
receiver handles periodic images without a reverse-edge lookup.

Table S1 does not specify the intermediate projection width or a function
for bounding the vector coefficients. :code:`dim_interaction` defaults to
the scalar width and a half-scaled tanh bounds the coefficients before
tapering. The readout floors polarizability at 1e-6 Å³ for the spring solve.
The first block collapses identical radial inputs into one projection.
Later blocks reuse nuclear Fourier features and expert indices. The
:code:`chunk_size` option trades recomputation for activation memory on
large edge lists. Use :code:`route_experts: false` and
:code:`prune_edges: false` to evaluate the dense reference path.

The soft kernel uses the b ≈ 1.63 parameterization of
`Predescu et al. <https://arxiv.org/abs/1911.01377>`_ (Eq. 24 and Table 1).
SCF iterates run outside the autograd graph. At stationarity the first
derivative holds the solution fixed. During force fitting a quadratic
correction with zero value and gradient adds the inverse spring Hessian
term to mixed second derivatives, omitting electrostatic curvature as in
S1.6.5. Check :code:`test/test_penne.py` and :code:`test/test_drude.py`
for the edge equations, charge conservation, convergence and reciprocal
reference checks.

ViSNet-PIMA (:code:`visnet_pima`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`~enerzyme.models.mp.nonlocal_.pima.PIMABlock` runs after the last
ViSNet residual and before :code:`AngularFeatureHead`. For displacement
``r = R_j + offset - R_i``, the dipole kernel is
``(I - 3 u u^T) / |r|^3``, where ``u = r / |r|``. In charge mode the
first row is ``[1/|r|, r^T/|r|^3]`` and the first column below it is
``-r/|r|^3``. The response uses only the bottom three rows. Separate
scalar and vector normalization shares a per-channel gain.

Each layer applies its source projection before aggregation and the receiver
projection afterwards. The integration step uses the same projection at
both endpoints. :code:`pima_backend: dense` folds Cartesian axes into the
atom axes and sums repeated image blocks. This reuses one matrix across all
steps without gathering edge-sized feature tensors. :code:`sparse` filters
the edge list and uses batched products and receiver sums. :code:`auto`
selects dense for nonempty graphs with at most 1024 atoms when the number
of directed edges plus diagonal slots reaches one eighth of the squared
atom count. This includes batches of up to eight equal full molecules.

Run :code:`python scripts/bench_visnet_pima.py --device cuda --batch-size 4` to compare
median energy and force times, force-loss backward times and peak allocated
memory for the two paths. :code:`test/test_visnet_pima.py` checks the
operators against an edge-wise calculation, including second derivatives.

FreeCG (:code:`freecg`)
^^^^^^^^^^^^^^^^^^^^^^^

Shao, Geng, Wang, and Cui (arXiv:2407.02263) live under :code:`enerzyme/models/freecg/` (:code:`interaction.py`, :code:`cg.py`). Register via :code:`get_ff_core("freecg")`. Aliases are :code:`free-cg` and :code:`free_cg`. The :func:`~enerzyme.models.presets.cartesian_vector.freecg` preset shares the ViSNet embedding and builds its blocks with :class:`~enerzyme.models.freecg.interaction.FreeCGInteraction`. Do not import `ShihaoShao-GH/FreeCG <https://github.com/ShihaoShao-GH/FreeCG>`_; its checkpoints do not load. Reuse :code:`ExpNormalSmearing`, :code:`cosine` windows, :code:`RandomAtomEmbedding`, :class:`~enerzyme.models.et.interaction.ETNeighborEmbedding`, :func:`enerzyme.models.mp.basis.angular.polynomial_spherical_harmonics`, :func:`enerzyme.models.mp.ops.rejection.vector_rejection`, and :code:`SimpleReadout`. ``lmax`` is 2. :class:`~enerzyme.models.freecg.cg.GroupSparseCG` is the grouped four-path product and the channel roll. It does not own the embedding or the energy MLP, so a later model can call it on abstract edges of shape ``[N, 8, F]``. ``num_groups`` must divide ``dim_embedding``. ``shuffle_scale: 1.5`` is ``1.5 * F / G`` channels forward. ``attention_enhancer`` is ``linear``, ``max``, or ``none``. Table 7 widths are :code:`PUBLISHED_MD17_CORE_PARAMS` (8 groups). Example: :code:`freecg_layers_example.yaml`. Tests: :code:`test/test_freecg_ops.py`, :code:`test/test_freecg_core.py`. Enerzymette: :code:`architecture: freecg` + resolved :code:`config.yaml`.

ViSNet-LSRM (:code:`visnet_lsrm`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Li et al. (ICLR 2024) live under :code:`enerzyme/models/visnet/lsr.py` and :code:`long_range.py`. Register via :code:`get_ff_core("visnet_lsrm")`. Aliases are :code:`visnet-lsrm`, :code:`visnet_lsr`, and :code:`visnet-lsr`. The :func:`~enerzyme.models.presets.cartesian_vector.visnet_lsrm` preset extends the shared ViSNet short-range blocks with fragment interactions. Do not import `liyy2/LSR-MP <https://github.com/liyy2/LSR-MP>`_; its checkpoints do not load. Fragment ids and the cluster-count heuristic live in :mod:`enerzyme.models.layers.fragments`, which E2Former-LSR re-exports from :mod:`enerzyme.models.e2former.cluster`. The long-range block is :class:`~enerzyme.models.visnet.long_range.FragmentBipartiteBlock`. It does not own the species table, the short-range basis, or the energy MLP. The long-range basis is another :class:`~enerzyme.models.layers.rbf.ExpNormalSmearing` stored on the Core, because those distances are atom–fragment distances. ``dim_feature_out`` is ``2 * dim_embedding``. ``atom_l2_feature`` stays width ``dim_embedding`` when ``lmax`` is 2. MD22 widths are :code:`PUBLISHED_MD22_CORE_PARAMS`. Example: :code:`visnet_lsrm_layers_example.yaml`. Tests: :code:`test/test_visnet_lsrm_ops.py`, :code:`test/test_visnet_lsrm_core.py`. Enerzymette: :code:`architecture: visnet_lsrm` + resolved :code:`config.yaml`. Optional :code:`cluster_ids` is the same Datahub field as E2Former-LSR.

TensorNet (:code:`tensornet`) and TensorNet2 (:code:`tensornet2`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Simeon and De Fabritiis (NeurIPS 2023, arXiv:2306.06482) live under :code:`enerzyme/models/tensornet/` (:code:`interaction.py`, :code:`ops.py`). Register via :code:`get_ff_core("tensornet")`. TensorNet2 (Farr et al., arXiv:2601.00581) is :code:`tensornet2` in :code:`enerzyme.models.presets.cartesian_tensor` with the charge update in :code:`charge.py`. Register via :code:`get_ff_core("tensornet2")`. It reuses :meth:`TensorNetCore._prepare_graph`, the embedding, and :func:`tensor_message_update`. The charge head and neutral charge equilibration stay inside the Core because the next message reads them. :code:`WeightedCoulombEnergy` and :code:`StandardZBLRepulsionEnergy` are shared layers. The pure PyTorch rules follow `torchmd/torchmd-net <https://github.com/torchmd/torchmd-net>`_ (MIT). Do not import that package, do not port the Warp kernels, and do not expect its checkpoints to load. Reuse :code:`ExpNormalSmearing`, :code:`cosine` windows from :code:`RangeSeparation`, :code:`RandomAtomEmbedding`, :func:`enerzyme.models.functional.reduce_edge`, and :code:`SimpleReadout` (``two_layer`` + ``pyramidal: true``, exact SiLU). The basis already contains a cosine window; the Core multiplies :code:`cutoff_values_sr` again, which is the repository product when both windows are the Behler cosine at the same cutoff. With ``include_self`` enabled, :code:`RangeSeparation` inserts missing zero-distance self pairs before the radial basis. Nonzero periodic images remain neighbors. Only direct callers supplying a basis without the prepared topology need the Core fallback. The Core emits invariant :code:`atom_feature` ``[N, F]``, skew :code:`atom_vector_feature` ``[N, 3, F]``, and :code:`atom_tensor_feature` ``[N, 3, 3, F]``. TensorNet2 also emits :code:`charge_channels`. ``Q`` is the optional molecular total charge; a length-``N`` value must be constant inside each molecule. ``WeightedCoulombEnergy`` weights are checked against ``(L+1) q`` in :meth:`TensorNet2Core.build`. A charge channel with all-zero weights is shifted uniformly. Examples: :code:`tensornet_layers_example.yaml`, :code:`tensornet2_layers_example.yaml`. Tests: :code:`test/test_tensornet_ops.py`, :code:`test/test_tensornet_core.py`, :code:`test/test_tensornet2_ops.py`, :code:`test/test_tensornet2_core.py`. Enerzymette: :code:`architecture: tensornet` or :code:`architecture: tensornet2` + resolved :code:`config.yaml`.

EquFlash (:code:`equflash`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

SamsungDS GGNN EquFlash lives under :code:`enerzyme/models/equflash/` (:code:`interaction.py`, :code:`irreps.py`). Register via :code:`get_ff_core("equflash")`. The Core is the convolution stack only. Reuse :code:`RandomAtomEmbedding`, :code:`BesselRBF(flavor="equflash")` (``(2/c) sin(nπr/c)/r``, trainable frequencies by default), and :code:`RangeSeparation` with :code:`cutoff_fn: xplor` plus :code:`cuton`. :func:`equflash_irreps` builds the scalar → natural-parity → scalar schedule; :code:`irreps_manual` overrides it. Messages use :func:`tp_out_irreps_with_instructions` and an :code:`e3nn` gate. Scalar nonlinearities go through :func:`enerzyme.models.activation.resolve_scalar_activation`, shared with NequIP. :meth:`BaseFFCore.adopt_radius_stack` places the radius layers. The Core emits :code:`atom_feature` and :code:`feature_irreps` for :code:`SimpleReadout`. :code:`conv_denominator` rescales the scatter (default 1; GGNN's OMat yaml uses the dataset neighbor count). Cuequivariance / FlashTP are not wired. Example: :code:`equflash_layers_example.yaml`. Tests: :code:`test/test_equflash_core.py`. Enerzymette: :code:`architecture: equflash` + resolved :code:`config.yaml`.

So3krates (:code:`so3krates`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Frank et al. (NeurIPS 2022) lives under :code:`enerzyme/models/so3krates/` with shared :code:`RealSphericalHarmonics` and :code:`L0Contraction` (:code:`cgmatrix.npz`) in :code:`enerzyme/models/mp/equivariant/`. The Core emits invariant :code:`atom_feature` and SPHC :code:`atom_sphere_feature` (``[N, m_tot]``, not eSCN/EquiformerV2 channel layout). Compose :code:`SimpleReadout` + :code:`EnergyReduce` / :code:`Force` (and optional ZBL / electrostatics / dispersion) outside the Core. Offline parity vs So3krates-torch fixtures: :code:`test/test_so3krates_parity_ops.py`. Enerzymette only needs :code:`architecture: so3krates` plus a resolved :code:`config.yaml`.

SO3LR (:code:`so3lr`)
^^^^^^^^^^^^^^^^^^^^^

Kabylda et al. (JACS 2025) is registered as :code:`architecture: so3lr` but **reuses** :code:`So3kratesCore`. Defaults and layers live in :code:`enerzyme/models/so3krates/so3lr.py`. Physics uses shared modules with SO3LR options: :code:`ZBLRepulsionEnergy` (:code:`switch_off`), :code:`ElectrostaticEnergy` (:code:`flavor: SO3LR`), :code:`TSQDODispersionEnergy` under :code:`enerzyme/models/layers/dispersion/`, plus :code:`SimpleReadout(Qa)` / :code:`AtomicAffine` / :code:`HirshfeldReadout` / :code:`ChargeSpinEmbedding`. Grimme D3/D4 remain for PhysNet/SpookyNet stacks. Cutoff alias :code:`phys` → polynomial. Tests: :code:`test/test_so3lr.py`. Enerzymette: :code:`architecture: so3lr` + resolved :code:`config.yaml` (see :code:`enerzyme/config/so3lr_layers_example.yaml`).

EFA (:code:`efa` / :code:`so3lr_efa`) and SpookyNet :code:`use_efa`
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Frank et al. (arXiv:2412.08541) — shared package :code:`enerzyme/models/efa/` (ERoPE + Lebedev linear attention). Lebedev point tables live in :code:`enerzyme/models/mp/equivariant/data/lebedev_grids.npz` (e3x Apache-2.0) and are imported from :code:`enerzyme.models.mp.equivariant.s2.lebedev` (also re-exported on the :code:`efa` package).

* Register :code:`efa` / :code:`so3lr_efa` in :code:`get_ff_core` (both use :code:`So3kratesCore` with :code:`era_use_in_iterations`).
* SpookyNet: Core / :code:`InteractionModule` flag :code:`use_efa` swaps :code:`NonlocalInteraction` for :code:`EFABlock` (pass :code:`Ra`).
* Adding EFA to a **new** Core: (1) include :code:`Ra` and :code:`batch_seg` in Core :code:`input_fields`; (2) :code:`build_efa_blocks(...)` or construct :code:`EFABlock`; (3) after a local layer, :code:`x = x + apply_efa_if_configured(x, Ra, batch_seg, block)`. Keep EFA inside the Core, not as a post-core YAML physics layer.
* Tests: :code:`test/test_efa.py`. Examples: :code:`efa_layers_example.yaml`, :code:`so3lr_efa_layers_example.yaml`.

BOTNet (:code:`botnet`)
^^^^^^^^^^^^^^^^^^^^^^^^^

Batatia et al. (Nat. Mach. Intell., doi:10.1038/s42256-024-00956-x, arXiv:2205.06643) live under :code:`enerzyme/models/botnet/` (:code:`interaction.py`, :code:`readout.py`). Register via :code:`get_ff_core("botnet")`. Aliases are :code:`body_ordered` and :code:`body-ordered`. Do not import `gncs/botnet <https://github.com/gncs/botnet>`_; its checkpoints do not load. The interaction classes are the ones already in :mod:`enerzyme.models.mace.interaction` (``AgnosticNonlinearInteractionBlock``, ``AgnosticResidualNonlinearInteractionBlock``, ``ResidualElementDependentInteractionBlock``). MACE's ``RealAgnostic*`` blocks return a product-basis tensor and are rejected. Reuse :code:`BesselRBF(flavor="mace")` with ``polynomial_p: 6``, :code:`RandomAtomEmbedding`, :meth:`BaseFFCore.adopt_radius_stack`, and :class:`~enerzyme.models.mace.blocks.feature_spec`. The symmetric contraction stays in MACE. The Core emits :code:`atom_feature`. :code:`BOTNetEnergyReadout` is the linear-per-layer head with a scalar MLP on the last layer. :code:`AtomicAffine`, :code:`EnergyReduce`, and :code:`Force` stay outside. Published widths are :code:`PUBLISHED_CORE_PARAMS` and :code:`PUBLISHED_3BPA_HIDDEN_IRREPS`. Example: :code:`botnet_layers_example.yaml`. Tests: :code:`test/test_botnet_ops.py`, :code:`test/test_botnet_core.py`. Enerzymette: :code:`architecture: botnet` + resolved :code:`config.yaml`.

AllScAIP (:code:`AllScAIP`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Enerzyme's AllScAIP is an **experimental, modified (魔改)** attention Core under :code:`enerzyme/models/allscaip/`. Do **not** treat it as the recommended production model; document regressions and keep example FF entries inactive unless deliberately testing. The Core returns :code:`atom_feature` only — YAML stacks must include :code:`SimpleReadout` / NSE heads (see :code:`DEFAULT_LAYER_PARAMS`).

Flow matching (:code:`uma_flow_qs`)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Requires optional :code:`torchdiffeq` (:code:`pip install -e ".[flow]"`) for ODE integration in :code:`enerzyme/tasks/generator_ode.py`. Keep ODE utilities in tasks/, not inside Core modules.
