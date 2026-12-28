API Documentation
=================

Offline model checks
--------------------

To evaluate one design, follow :doc:`user_guide/models/recipe_assessment`.

.. autofunction:: enerzyme.assess

.. autofunction:: enerzyme.diagnostics.compare_assessments

For examples see :doc:`user_guide/models/recipe_certification`,
:doc:`user_guide/models/recipe_trace` and
:doc:`user_guide/models/recipe_rotation_selection`.

.. autofunction:: enerzyme.certify

.. autofunction:: enerzyme.certify_frames

.. autoclass:: enerzyme.certification.CertificationReport
   :members: summary, to_dict, to_json, compare_errors, compare_rotations

.. autofunction:: enerzyme.certification.read_reports

.. autofunction:: enerzyme.certification.summarize_reports

.. autofunction:: enerzyme.certification.load_model

.. autofunction:: enerzyme.certification.molecular_graph

.. autofunction:: enerzyme.check_rotation_budgets

.. autofunction:: enerzyme.compile_rotation_precision

.. autofunction:: enerzyme.apply_rotation_precision

.. autofunction:: enerzyme.rebuild_precision_tables

.. autofunction:: enerzyme.diagnostics.benchmark

.. autofunction:: enerzyme.diagnostics.benchmark_pair

.. autofunction:: enerzyme.diagnostics.benchmark_ase

.. autofunction:: enerzyme.diagnostics.measure_ase_rotations

Package reference
-----------------

.. autosummary::
   :toctree: autosummary
   :recursive:

   enerzyme.bond
   enerzyme.data
   enerzyme.models
   enerzyme.qm
   enerzyme.tasks
   enerzyme.utils
