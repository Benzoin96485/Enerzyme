Reproducibility and Archiving
=============================

Practices for traceable MLFF projects.

Seeds
-----

:code:`Trainer.seed` controls Python, NumPy, and PyTorch RNGs for splitting and initialization.

:code:`Trainer.Splitter.seed` controls partition indices separately.

.. caution::
    CUDA kernels may still introduce nondeterminism even with fixed seeds.

Archive with each model
-----------------------

Minimum artifact set:

- :code:`config.yaml` from training output
- :code:`model_best.pth` and optionally :code:`model_last.pth` (committee: :code:`model0_best.pth`, …)
- Training :code:`train.yaml` (or Enerzymette-generated :code:`train.yaml` per iteration)
- :code:`processed_dataset_<hash>/` or instructions to rebuild from raw pickle
- Split index files if :code:`Splitter.save: true`

Document environment
--------------------

Record:

- Python, PyTorch, torch-scatter, Enerzyme commit hash
- Optional: XPaiNN / XequiNet, PLUMED, TeraChem versions
- Conda export or :code:`requirements.yaml` used

Recheck a saved potential after an upgrade
------------------------------------------

Keep a small validation set with the original predictions. For a
nonperiodic example, suppose ``config.yaml`` describes ``FF01``,
the selected checkpoint is ``model_best.pth`` and the geometries
are in ``validation.extxyz``. Run the following in a fresh output
directory with those three files. See :doc:`../models/recipe_certification`
for input units, periodic graphs and the first water example.

.. code-block:: bash

   enerzyme certify config.yaml --ff FF01 --checkpoint model_best.pth \
     --test-mode --gradient-consistency --json

   enerzyme certify config.yaml --ff FF01 --checkpoint model_best.pth \
     --test-mode --dataset validation.extxyz --method sampled \
     --all-frames --pairs 16 --seed 419 --output rotations.jsonl

The first command checks the source model, including its advertised
coordinate derivative. The second measures execution on CPU by default.
Use the same device, precision and weight choice as in the deployment.
The default uses moving-average weights when available. Keep the new
report separate from the old one. Inspect it with the installed API.

.. code-block:: python

   from enerzyme.certification import read_reports

   for report in read_reports("rotations.jsonl"):
       m = report.metadata
       print(m["frame"], m["graph_sha256"], m["tensors_sha256"])
       print(report.checks["rotation_Fa"]["max"])

1. **Match the inputs.** Compare frame IDs and graph fingerprints,
   including edge order and periodic offsets. A different tensor
   fingerprint can reflect a changed buffer or precision even when the
   learned parameters agree. Keep the exact code revision alongside
   the package versions in ``metadata.runtime``.
2. **Compare the same poses.** Save energies and force arrays from
   :doc:`../workflows/prediction` in both environments and compare
   corresponding components in common units. A rotation report alone
   cannot detect a change that affects both poses equally. Check the
   original validation loss too. For published molecular calculators
   see :ref:`pretrained-rotation-check`.
3. **Exercise sensitive cases.** Include a single molecule and a mixed
   batch, close contacts, boundary neighbors and ties. Pair distances
   now regularize the squared length isotropically. Segment extrema
   exclude empty-slot fills from the gradient of a tie. Coordinate
   differentiation disables the enclosing autocast context. These
   choices can change forces without changing the checkpoint layout.
   :doc:`../models/recipe_preset_checks` gives model-specific controls.
4. **Revalidate the decision.** Replay a seed to compare like poses.
   Use fresh trials for a new probability statement. Repeat
   :doc:`../models/recipe_rotation_selection` after changing weights,
   software or device. Archive the tolerances, sampling rule, frame
   split, policy and validation reports together. A resumed journal
   belongs to one unchanged calculation.

Enerzymette task archives
-------------------------

For external AL, archive the entire task root:

- :code:`config/` templates
- :code:`al.sh` launcher
- :code:`cluster.xyz`, :code:`cluster.mol`
- Each :code:`FFxx_*` iteration directory or symlink policy
- Reference PDB/SDF paths cited in configs

Pretrain chains
---------------

:code:`pretrain_path` links iterations. When publishing results, note the full chain :code:`FF00 → FF01 → ... → FFxx` and which checkpoint (:code:`best` vs :code:`last`) was used for production simulations.

Config drift
------------

Enerzymette rewrites paths each round. The **resolved** :code:`config.yaml` in :code:`FFxx_training/` is the authoritative record for that iteration, not the top-level template alone.

QM data provenance
------------------

Store:

- Annotate :code:`annotate.yaml` per round
- Fragment SDF inputs
- TeraChem template/settings reference
- :code:`terachem_timing` reports for failed-run triage
