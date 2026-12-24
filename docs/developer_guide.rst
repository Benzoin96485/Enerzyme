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
- **XPaiNN** — :ref:`the compatible XequiNet revision and dependencies <xpainn-install>`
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
- :code:`certify` → :code:`enerzyme/certification/` for single structures and frame collections
- :code:`precision` → :code:`enerzyme/models/mp/rotation_precision.py` for inference selection and replay
- :code:`audit`, :code:`benchmark`, :code:`pretrained` and :code:`examples` → :code:`enerzyme/diagnostics/`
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
   developer_certification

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

Start in the repository root. Tests are grouped under ``test/`` by
the question they answer. For a particular architecture, filter by
name across suites, for example ``python -m pytest test -k equiformer_v3``.

.. list-table::
   :header-rows: 1
   :widths: 31 69

   * - Directory under ``test/``
     - What to check
   * - ``operators``, ``physics``
     - Shared tensor operations, geometry, physical priors, devices and derivatives.
   * - ``models``, ``model_ops``
     - Native model inputs, parameter ownership and architecture-specific kernels.
   * - ``recipes``, ``recipe_models``
     - Language contracts and standalone programs with independent parameter layouts.
   * - ``bindings``
     - Execution on the same trained parameters through a named and a recipe Core.
   * - ``certification``
     - Representation laws, gradient consistency, rotation enclosures, roundoff, risk and precision replay.
   * - ``compiler``
     - Rewrite guards, calibration, compiled derivatives, profiling and CLI examples.
   * - ``compatibility``, ``parity``
     - Historical checkpoints, converted weights and comparisons with upstream implementations.
   * - ``data``, ``training``, ``dynamics``
     - Data preparation, distributed jobs, optimizers, simulation and calculators.

Use ``test/helpers`` for shared builders and ``test/fixtures`` for
test records and independent references. Keep historical benchmark
records tied to the revision that produced them. Use the installed
``enerzyme`` commands for repeatable user workflows. Source-only
benchmarks, pinned upstream controls and fixture generators live in
``scripts/``. See the :download:`source tools index <../scripts/README.md>`
and the :download:`test index <../test/README.md>`.

Choose the smallest relevant check
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

    python -m pytest -q test/operators/test_scatter.py
    python -m pytest -q test/compiler/test_diagnostics.py test/certification/test_certification.py
    python -m pytest -q test/recipes test/bindings
    python -m pytest -q -rs test

Use ``-rs`` to inspect skips for hardware, optional software and external
weights. The Arb tests require :doc:`the certification extra <getting_started/installation>`.
PhysNet parity uses an additional TensorFlow stack. For GPU comparisons
keep precision, batch, weights and random draws fixed and report the
actual device. Include a separate CPU reference where available.

Audit a compiler change
^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

    enerzyme audit presets --backend recipe schnet painn
    enerzyme audit layers --plans --only schnet
    enerzyme audit rewrites --family named --max-variants 4 schnet
    enerzyme audit contracts --cases cases.csv > contracts.csv

Read the per-instruction counts in ``contracts.csv`` and the individual
signatures in ``cases.csv``. See :doc:`developer_certification` for an
example of reading the output contracts and testing a counterexample.
A bounded search can miss reachable candidates. For a numerical
discrepancy, retain the smallest failing configuration, input, seed,
dtype and checkpoint identity. Compare eager and compiled implementations
with the same parameter and input order before attributing an effect to
the original architecture. For user-facing checks see
:doc:`user_guide/models/recipe_certification` and
:doc:`user_guide/operations/performance`.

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
