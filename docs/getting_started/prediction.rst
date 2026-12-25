Evaluating a Trained Model
==========================

After training, use :code:`enerzyme predict` to run inference on a test set and report metrics. The reference config is :code:`enerzyme/config/predict.yaml`.

Basic command
-------------

.. code-block:: bash

    enerzyme predict -c predict.yaml -o results/ -m model_dir/ -mc train.yaml

Choose the model and input files with these arguments.

- :code:`-c` / :code:`--config_path` — prediction config (test :code:`Datahub`, optional :code:`Metric`)
- :code:`-m` / :code:`--model_dir` — directory containing trained checkpoints (from :code:`enerzyme train -o`)
- :code:`-mc` / :code:`--model_config_path` — training config used to build the model (defaults to :code:`model_dir/config.yaml` if omitted)
- :code:`-o` / :code:`--output_dir` — Datahub dump directory and location of the metrics CSV (prediction pickles land under each dataset's :code:`processed_dataset_<hash>/` there)

Configuration
-------------

Prediction YAML overrides the training :code:`Datahub` for an external test set while keeping transforms and neighbor-list settings consistent with training.

.. code-block:: yaml

    Datahub:
        data_path: "test.pkl"
        data_format: pickle
        features:
            Ra: coord
            Za: atom_type
            Q:
            N:
        preload: true
        targets:
            E: energy
            Fa: grad
            Qa: chrg
            M2: dipole
    Metric:
        E:
            rmse: 1
        Fa:
            rmse: 52.917721
    Trainer:
        non_target_features:
            - E_var
            - Qa_var

The following settings control the evaluation.

- :code:`data_path` — external test set; if omitted, data comes from the training config
- :code:`Metric` — overrides per-model metrics from training for this evaluation
- :code:`non_target_features` — extra outputs saved to prediction pickles (e.g. committee uncertainty :code:`E_var`, :code:`Qa_var` when using shallow ensembles)

Simple prediction mode
----------------------

For inference only (no metrics), pass :code:`--simple_predict`.

.. code-block:: bash

    enerzyme predict -c predict.yaml -o results/ -m model_dir/ -mc train.yaml -s

Use a precision policy
----------------------

This step is optional. First select the acceptable change in the model's
energy and forces, **before** Datahub applies any inverse transform. Follow
:doc:`../user_guide/models/recipe_certification` to prepare representative
graphs in model input units. Include the same species, edge convention,
offsets, charges and other features that prediction will receive.

For example, suppose ``model_dir/config.yaml`` enables one SchNet potential
with ID ``FF01``, a CPU trainer and ``dtype: float64``. The calibration
file has at least three graphs. Use the exact checkpoint, including any
version suffix, that prediction will load.

.. code-block:: bash

   enerzyme precision model_dir/config.yaml --ff FF01 --test-mode \
     --checkpoint model_dir/FF01-schnet/model_best.pth --device cpu --dtype float64 \
     --dataset calibration.jsonl --frames 0 1 --holdout-frames 2 \
     --tolerance E=0.001 --tolerance Fa=0.001 --min-latency-gain 0.05 \
     --output precision.json

   enerzyme predict -m model_dir -c predict.yaml -o results/ \
     --precision-policy precision.json

The limits in this example also apply to drift from the original model.
Choose limits suited to your task. Inspect ``selected`` and ``validation``
in the policy as shown in :doc:`../user_guide/models/recipe_rotation_selection`.
If no policy passes, keep the original execution and investigate the
failing metrics. Replaying a policy never changes the checkpoint.

* ``--test-mode`` matches the prediction branch, including ``test_only``
  and ``test_exclude`` layers. Use the same source dtype, device, thread
  count and EMA settings for selection and prediction.
* Prediction checks the weights and the execution environment after
  loading the checkpoint. A policy mismatch stops the run. Supply one
  active force field with ordinary dictionary inputs. Separate committees,
  flow generators and PyG batches need their own selection.
* With a policy, prediction evaluates one structure at a time. It constructs
  the model inputs in the selected precision and retains the original
  trainer precision for reference labels. Test timing on your workload.
  The rotation risk applies to the graphs used for validation. It gives
  no guarantee for new configurations, preprocessing or output transforms.
* If your input files preserve double precision, add ``--try-fp64-inputs``
  to the selection command to try keeping coordinates in FP64 with a
  primarily FP32 network. ``predict`` reads the selected input type
  automatically. The predicted energy and forces can have different dtypes.

Outputs
-------

By default Enerzyme evaluates all **active** models and writes the following results.

- Per-model prediction pickles named :code:`{FF_ID}-prediction.pkl` under each dataset's
  :code:`processed_dataset_<hash>/` directory inside :code:`output_dir` (the Datahub
  :code:`preload_path`)
- A summary CSV :code:`metric.csv` in :code:`output_dir` with aggregated metrics when :code:`Metric` is defined

Default (metric) pickles store evaluation columns such as :code:`predict_E` / :code:`predict_Fa`.
:code:`enerzyme extract -s` instead expects **simple-predict** pickles (from
:code:`enerzyme predict ... -s`), which keep raw prediction fields like :code:`Ra` for
fragment building. Without :code:`-s`, :code:`extract` reruns simple prediction itself.

.. note::
    Uncertainty fields require a committee-trained model or another UQ-capable setup. See :doc:`active_learning`.

Next steps
----------

- Run constrained optimization or MD: :doc:`simulation`
- Rank uncertain structures for relabeling: :doc:`fragment_extraction`
