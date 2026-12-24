Inspect rewrites and test derivatives
=====================================

This walkthrough uses the five programs from :doc:`recipe_design`.
Check the plan first, compare outputs and derivatives next, then measure
performance on your workload. Run the commands in the repository root.
To check how each Core output transforms before allocating weights, see
:doc:`recipe_symmetry`. To check that a static plan or search candidate
computes the same function as the source, see :doc:`recipe_preservation`.

.. code-block:: bash

   recipes=enerzyme/config/recipes

1. Find out why a rewrite fired
--------------------------------

The compiler checks every name and port, finds dependencies, replaces
eligible subgraphs, and lowers the plan to PyTorch FX modules. Inspect
the intermediate results directly.

.. code-block:: python

   from enerzyme.models.mp.recipe import build_recipe, check_recipe, load_recipe

   spec = load_recipe("enerzyme/config/recipes/scalar.yaml")
   state, blocks = check_recipe(spec)
   print(blocks["filter"].ports["m"])
   core = build_recipe(spec)
   block = core.recipe_plan["blocks"]["filter"]
   print(block["rewrites"])         # ['gather_weighted_sum s']
   print(block["parameters"])       # Original operation names and module paths
   print(core.recipe_plan["schedule"])  # [0]

Here ``h_j`` and ``m`` are each used once. The compiler can combine
gathering, weighting and summing into one operation rooted at ``s``. It can
discard intermediate values that no longer have consumers. The plan names
the replacement. Continue writing the public instructions in the YAML.

**Test the boundary.** Replace only ``[s, sum_receiver, m]`` with these
three rows. This deliberately doubles the aggregate to demonstrate how a
second consumer changes the plan.

.. code-block:: yaml

   - [s1a, sum_receiver, m]
   - [s1b, sum_receiver, m]
   - [s, add, s1a, s1b]

The new graph is valid. Both sums read ``m``, so the private-message
rule no longer matches. Now change the first sum to
``[s1a, sum_receiver, x]``. The checker reports ``sum_receiver needs edge``
and identifies the instruction. Both tensors have 12 channels, but ``x``
belongs to atoms. Insert a gather when the intended input is a neighbor.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Diagnostic
     - What to check
   * - ``undefined input`` or ``duplicate name``
     - Define each local value once, before its first use. Use a fresh name for an update.
   * - ``unused results``
     - Connect the result to another operation or return it. Remove abandoned experiments.
   * - ``cannot combine node and edge``
     - Use ``sender`` or ``receiver`` to gather, and ``sum_receiver`` to aggregate.
   * - ``return … requires …``
     - Match the state's domain, representation and width. A vector norm returns a scalar.
   * - Empty ``rewrites``
     - Check the operation pattern, multiple consumers and enabled flags. Search-only alternatives appear under ``--variants``.

2. Check outputs, gradients and cost
-------------------------------------

A strict checkpoint load gives two implementations the same parameter
values. The following CPU check builds both **full pipelines** with the
same default energy stack, uses a fresh differentiable coordinate tensor
for each run, and repeats the dropout seed.

.. code-block:: bash

   python example/compiler/verify.py "$recipes/scalar.yaml" "$recipes/hybrid.yaml" \
     "$recipes/windowed_attention.yaml" "$recipes/so2_bottleneck.yaml" \
     example/compiler/attention_so2.yaml

.. literalinclude:: ../../../example/compiler/verify.py
   :language: python
   :start-at: def verify(
   :end-before: if __name__

The :download:`complete script <../../../example/compiler/verify.py>`
checks energy, force, the set of participating parameters and their
gradients under an energy-plus-force loss. This exercises mixed derivatives.
Its three-atom FP64 example is a smoke test. Add rotated and translated
structures, disconnected atoms, boundary distances, periodic images where
applicable, deployment precision and representative training batches before
adopting a new implementation.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Tool
     - Question it answers
   * - ``check_recipe(spec)``
     - Do the operations, state transitions and layouts type-check?
   * - ``build_recipe(spec)``
     - What does the optimized Core look like? It has no surrounding Modelhub stack.
   * - ``--reference`` or ``optimize=False``
     - What does the explicit graph look like with rewrites and radial caching disabled?
   * - ``--no-edge-fusion``
     - Which transformations survive disabling edge fusion? Other rewrites may still apply.
   * - ``--variants --algebra``
     - Which equivalent graphs can the bounded search enumerate? Check ``sites`` and ``truncated``.
   * - ``calibrate_layers`` and ``trace_fusions``
     - Which variants pass numerical checks, and which ones does the policy actually select?

To time a standalone program, run the following in the checkout. Use
``--config`` with a Modelhub file for :doc:`named_models`.

.. code-block:: bash

   enerzyme calibrate --recipe "$recipes/so2_bottleneck.yaml" \
     --mode train --atoms 12 --dtype float64 --repeats 5 --algebra \
     --max-variants 8 --expected-calls 1000 --replay --out so2-profile.json

Use :doc:`../operations/performance` for measurements on trained weights.
A search result describes graph legality. A profile records measurements
under specific conditions. Keep both with the model definition when
reporting performance.

3. Extend the compiler
-----------------------

YAML composes a fixed vocabulary. Arbitrary Python, new geometric layouts
and new kernels require implementation work. Start by deciding whether
your change introduces new model semantics or another implementation of
existing semantics.

* **A new model operation** needs public syntax, input and output types,
  shape checks and a differentiable implementation. Start in
  ``enerzyme/models/mp/recipe/ir.py`` and ``v2.py``, follow the relevant
  operation into ``lower.py`` or ``lower_v2.py``, and update
  :download:`the editor schema <../../../enerzyme/config/recipes/recipe.schema.json>`.
  Add graph requirements for new geometry, invalid-input tests and an
  executable model. Keep reusable physical layers and embeddings in the
  regular stack when they supply independent inputs or consume predictions.
* **A new equivalent implementation** can remain private. Follow
  ``_gated_reduction`` in ``rules.py``. Check the root, all consumers,
  representations and widths before returning an edit. Use the search-only
  rules for an alternative with an uncertain performance or numerical
  trade-off. Compare the original and rewritten graphs on identical weights.
  Add a counterexample where an extra consumer or a different domain blocks
  the rule.
* **A named binding** must read the original live parameters. Follow
  ``bind.py`` and the matching ``bind_*.py`` adapter. Verify strict loading
  in both directions, optimizer order, shared parameters and force training.
  For multi-layer changes across the Core boundary, inspect ``mp/fusion.py``
  and its field, hook and runtime guards.

Start with ``test/compiler/test_compiler_guides.py`` for the examples,
``test/compiler/test_recipe_search.py`` for graph selection and
``test/bindings/test_recipe_binding.py`` for named checkpoints. Use
:ref:`recipe-so2-bindings` for larger spherical networks and
:doc:`recipe_operators` for individual rows. See :doc:`recipe_examples`
to choose a complete architecture.
