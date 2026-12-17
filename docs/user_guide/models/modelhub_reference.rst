Modelhub Reference
==================

:code:`Modelhub` defines one or more force fields (:code:`FF` IDs), their architectures, layer stacks, losses, and per-model metrics.

Use :doc:`named_models` for a runnable PaiNN configuration and commands
to inspect the exact layers of any internal force field before training.

Structure
---------

This example keeps SpookyNet's default embedding, interaction parameters
and physical layers. It enables the generated blocks for the active model.
Provide the fields expected by the preset, including charge and spin, or
use the complete PaiNN training example above.

.. code-block:: yaml

    Modelhub:
        internal_FFs:
            FF02:
                suffix: '19'
                architecture: SpookyNet
                active: true
                build_params:
                    block_backend: recipe
                loss:
                    rmse:
                        E: 1
                        Fa: 0.91656181
                Metric:
                    E:
                        rmse: 1
                    Fa:
                        rmse: 0.91656181
        external_FFs:
            FF06:
                architecture: XPaiNN
                active: false

Key fields
----------

:code:`active`
    Only active models are trained, loaded for predict/simulate, or served by :code:`listen`.

:code:`suffix`
    Appended to checkpoint directory names (e.g. :code:`FF02-SpookyNet-19/`).

:code:`pretrain_path`
    Previous run directory (or an explicit :code:`.pth` file) whose
    :code:`model*_best.pth` / :code:`model*_last.pth` weights initialize training.

:code:`build_params`
    Shared hyperparameters passed to all layers unless overridden in :code:`params`.
    Omitting this mapping selects preset defaults. Named models also keep
    defaults if the mapping contains only execution settings. When supplying
    model hyperparameters, include all required shared settings.

:code:`layers`
    Complete ordered stack. Omit it for the preset stack. The entry named
    :code:`Core` uses the factory selected by :code:`architecture`.

:code:`build_params.block_backend`
    Select :code:`native` (default) or :code:`recipe` on a named architecture.
    The latter uses the original weights in generated interaction blocks.
    An explicit :code:`Core.params.block_backend` takes precedence.

:code:`build_params.fuse_layers`
    Use :code:`false` (default), :code:`true` for static eager fusion or
    a mapping with a measured profile. See :doc:`../operations/performance`.

:code:`loss`
    Weighted sum of registered loss types (:code:`rmse`, :code:`mae`, :code:`crps`, etc.).

:code:`Metric`
    Per-model validation metric for early stopping (:code:`judge_score`).

Output layout
-------------

After training with :code:`-o out/`:

.. code-block:: text

    out/
    ├── config.yaml
    ├── FF02-SpookyNet-19/
    │   ├── model_best.pth
    │   └── model_last.pth
    └── logs/

For committees, expect :code:`model0_best.pth`, :code:`model0_last.pth`, :code:`model1_best.pth`, …
in the same model directory (no :code:`best/` / :code:`last/` subfolders).

Multiple models
---------------

You may define many :code:`FF` entries in one YAML but set :code:`active: true` only on those you want. Predict and simulate load all active models from the saved :code:`config.yaml`.
