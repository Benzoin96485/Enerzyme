Build your own message-passing network
======================================

An Enerzyme recipe is a list of tensor operations and a schedule for running them. With ``architecture: recipe``, you define the network inside the Core. The surrounding layers still build the geometry and embeddings, read the output and differentiate the energy. Both recipe schemas are experimental.

If you want to keep a trained model and change how it executes, use :doc:`named_models`. For a new interaction, start with a blank YAML file and follow the three lessons in order.

Learn by building
-----------------

When the network runs, follow :doc:`recipe_assessment` to check the
proposed interaction, test a checkpoint and compare two implementations
under a common budget. The advanced verification chapters cover
:doc:`recipe_symmetry` and :doc:`recipe_preservation` in detail.

.. toctree::
   :maxdepth: 1

   recipe_tutorial
   recipe_design
   recipe_inspection

Look up syntax and equations
----------------------------

Use :doc:`recipe_language` for state, sharing, dimensions and Modelhub. The :doc:`recipe_operators` has a working row for every instruction. Follow its links to see how each equation acts on tensor indices.

.. toctree::
   :maxdepth: 1

   recipe_language
   recipe_math
   recipe_operators

Choose a building block
-----------------------

Choose by the information your model needs to exchange. For example, use triplets for angles, a vector state for directions that persist across layers, and angular coupling paths to control which representations can interact.

.. toctree::
   :maxdepth: 1

   recipe_graphs
   recipe_states
   recipe_products
   recipe_irreps
   recipe_density
   recipe_attention
   recipe_routing
   recipe_spherical

Reuse a model or optimize execution
-----------------------------------

.. toctree::
   :maxdepth: 1

   recipe_examples
   recipe_public_variants
   recipe_checkpoints
   recipe_bindings
   recipe_optimization
   recipe_inference
   recipe_continuity_sources
