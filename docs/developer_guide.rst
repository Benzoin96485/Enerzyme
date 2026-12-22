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

Use :doc:`developer_architecture` to add an implementation and :doc:`developer_models` for notes on existing architectures. To change what a network computes through YAML, start with :doc:`/user_guide/models/recipe_tutorial`. The :doc:`/user_guide/models/recipe_math` explains the mathematical contracts.

.. toctree::
   :maxdepth: 1

   developer_architecture
   developer_models

Compiler development
--------------------

Follow an operation from a layer or typed block to an execution decision. Check the mathematical definition and the gradient tests before changing its lowering.

.. toctree::
   :maxdepth: 1

   developer_layers
   developer_products
   developer_binding
   developer_spherical
   developer_fusion
   developer_precision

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

``scripts/benchmarks/compiler/bench_layer_fusion.py --interleave-dipole`` places the dipole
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

    python -m pytest test/operators/test_scatter.py -q
    python -m pytest test/models/test_spookynet.py -q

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
