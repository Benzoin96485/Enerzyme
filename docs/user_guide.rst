User Guide
==========

This guide is the in-depth reference for Enerzyme. It explains configuration schemas, model design, workflow mechanics, and operational practices. For a linear first-run tutorial, start with :doc:`getting_started`.

For model design, choose the starting point that fits your goal.
Use :doc:`user_guide/models/named_models` to tune a preset or follow
:doc:`user_guide/models/recipe_tutorial` to write your own network.
The :doc:`user_guide/models/recipe_operators` index links each instruction
to its equation and a complete configuration.
Use :doc:`user_guide/models/recipe_assessment` to evaluate one design
against reference labels, topology changes and performance budgets.

.. toctree::
   :maxdepth: 2
   :caption: Concepts

   user_guide/concepts/overview
   user_guide/concepts/units_and_fields
   user_guide/concepts/configuration_system

.. toctree::
   :maxdepth: 2
   :caption: Data

   user_guide/data/datahub_reference
   user_guide/data/dataset_formats
   user_guide/data/preprocessing_and_collect
   user_guide/data/splitting

.. toctree::
   :maxdepth: 2
   :caption: Models

   user_guide/models/modelhub_reference
   user_guide/models/layer_stack
   user_guide/models/named_models
   user_guide/models/recipe
   user_guide/models/recipe_assessment
   user_guide/models/architecture_catalog
   user_guide/models/tucip
   user_guide/models/loss_metrics_uncertainty
   user_guide/models/checkpoints_resume

.. toctree::
   :maxdepth: 1
   :caption: Advanced verification

   user_guide/models/recipe_certification
   user_guide/models/recipe_trace
   user_guide/models/recipe_rotation_selection
   user_guide/models/recipe_symmetry
   user_guide/models/recipe_preservation
   user_guide/models/recipe_precision_report
   user_guide/models/recipe_checkpoint_audit
   user_guide/models/recipe_numerics
   user_guide/models/recipe_spherical_bounds
   user_guide/models/recipe_wigner_bounds
   user_guide/models/recipe_nonpolynomial

.. toctree::
   :maxdepth: 2
   :caption: Workflows

   user_guide/workflows/distributed_training
   user_guide/workflows/prediction
   user_guide/workflows/simulation_tasks
   user_guide/workflows/enhanced_sampling_plumed
   user_guide/workflows/active_learning
   user_guide/workflows/fragment_extraction
   user_guide/workflows/qm_annotation

.. toctree::
   :maxdepth: 2
   :caption: Integrations

   user_guide/integrations/enerzymette
   user_guide/integrations/server_mode
   user_guide/integrations/bond_assignment
   user_guide/integrations/orca_terachem

.. toctree::
   :maxdepth: 2
   :caption: Operations

   user_guide/operations/troubleshooting
   user_guide/operations/performance
   user_guide/operations/reproducibility
