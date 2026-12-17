Design and inspect a message-passing Core
==========================================

Use this tutorial when you want to change **what an interaction computes**.
For a named model with ordinary layer arguments, start with
:doc:`named_models`. For the complete operation catalog, see :doc:`recipe`.
Both recipe schemas are experimental.

The worked examples use the same public interface. Geometry, the radial
basis and atom embeddings provide inputs to the Core. A program updates
features inside it. A readout converts those features to atomic energies,
then ``EnergyReduce`` and ``Force`` produce molecular energies and forces.
You can replace one part at a time.

Run the commands from an installed source checkout. The first three commands
check a file, compare it with the explicit implementation and generate a
Modelhub fragment suitable for a training configuration.

.. code-block:: bash

   recipes=enerzyme/config/recipes
   python -m enerzyme.models.mp.recipe "$recipes/scalar.yaml"
   python -m enerzyme.models.mp.recipe "$recipes/scalar.yaml" --reference
   python -m enerzyme.models.mp.recipe "$recipes/scalar.yaml" --modelhub > scalar-model.yaml

The first two commands print JSON plans. They do not compare predictions.
Section 7 runs that test. The third command writes YAML. Use its ``Modelhub``
section with your own ``Datahub``, ``Trainer`` and metrics. The default energy
template supplies the surrounding layers. Replace them explicitly when
your features need another basis, embedding or readout.

1. Read one interaction
------------------------

Here is the entire :download:`scalar program <../../../enerzyme/config/recipes/scalar.yaml>`.

.. literalinclude:: ../../../enerzyme/config/recipes/scalar.yaml
   :language: yaml

Read a row as ``[result, operation, operands..., options...]``. Each operation
defines its own final arguments. In ``[w0, linear, rbf, C]``, ``rbf`` is an
input and ``C`` is the requested output width. The name ``w0`` identifies
both the value and the corresponding learned map in this block.

For ``N`` atoms and ``M`` directed edges, use ``i`` for the logical receiver
and ``j`` for its neighbor. The example uses ``swap``, which exchanges
the input indices and reverses the displacement. With ``receiver_i``
the receiver is the input ``idx_i``. Always check this convention on
directed graphs.

.. list-table::
   :header-rows: 1
   :widths: 22 24 54

   * - Value
     - Shape
     - Meaning
   * - ``x``
     - ``[N, 12]``
     - The current invariant atom features. ``C`` is 12 here.
   * - ``rbf``, ``window``
     - ``[M, 6]``, ``[M, 1]``
     - Basis channels and a scalar cutoff envelope for each edge.
   * - ``w0 → w1 → w2 → w``
     - ``[M, 12]``
     - A learned radial filter, explicitly multiplied by the window.
   * - ``h → h_j``
     - ``[N, 12] → [M, 12]``
     - Project each atom once, then gather source rows.
   * - ``m → s``
     - ``[M, 12] → [N, 12]``
     - Weight each source by its edge filter and sum incoming messages.
   * - ``delta → x_out``
     - ``[N, 12]``
     - Transform the aggregate and add it to the old state.

The block computes :math:`s_i = \sum_j w_{ij} \odot h_j`. A radial
window is an explicit operand. Its placement matters when a later map
has a bias or an attention denominator depends on the neighbors.

**Try a model change.** In a copy, change ``schedule`` to
``[filter, filter]``. The second call receives the first call's ``x_out``
as ``x`` and reuses the same weights. To give it independent weights, name
two blocks and use ``schedule: [first, second]``. YAML anchors can copy the
same instructions to both definitions. The block names determine ownership.
See the three definitions in
:download:`recipe_painn.yaml <../../../enerzyme/config/recipe_painn.yaml>`.

2. Find out why a rewrite fired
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

3. Add vectors and persistent state
------------------------------------

The :download:`hybrid example <../../../enerzyme/config/recipes/hybrid.yaml>`
writes the vector message explicitly. It uses one local interaction twice
and a separate invariant readout block.

.. literalinclude:: ../../../enerzyme/config/recipes/hybrid.yaml
   :language: yaml
   :start-at: blocks:

With ``vectors: true``, ``v`` starts as a zero polar vector field of shape
``[N, 3, C]``. ``direction`` is a unit vector per edge. The nested output
list in ``split`` divides ``3C`` scalar channels into three groups.
One group updates the scalar feature. The other two give

.. math::

   \Delta v_i = \sum_j \left(a_{ij}\,\hat r_{ij} + b_{ij}\,v_j\right).

The final ``dot`` converts vector information back to an invariant.
The local plan records ``project before sender context`` because a row-wise
projection commutes with the gather. It also records ``transport_sum dv``
for the vector equation. Check ``cache_radial`` for reuse of pure radial
work **within one forward**. The updated node features still change on
each call. Coordinates and their derivatives are recomputed on the next
batch.

For memory beyond ``x`` and ``v``, declare extra ports and return every
state by name. A type combines a graph domain, a transformation law and a
channel width. In the :download:`angular example <../../../enerzyme/config/recipes/angular.yaml>`,
``0e`` is an even scalar, ``1o`` a polar vector and ``2e`` has five components
per channel.

.. literalinclude:: ../../../enerzyme/config/recipes/angular.yaml
   :language: yaml
   :start-at: state:
   :end-before: blocks:

.. literalinclude:: ../../../enerzyme/config/recipes/angular.yaml
   :language: yaml
   :start-at:     returns:

The bond and angle memory lives on this particular graph. A block with a
smaller ``cutoff`` can carry only node state across that boundary.
For scalar and vector node states, see the two radii and
``output_mode: concat`` in
:download:`a complete training example <../../../example/L3-COMT-aselmdb-smoke/config/train_otf_batch_recipe.yaml>`.

4. Write attention with an explicit normalization domain
---------------------------------------------------------

Schema 2 adds operations for attention, spherical features and more
specialized geometries. The
:download:`windowed attention program <../../../enerzyme/config/recipes/windowed_attention.yaml>`
shows why the order of operations matters.

.. literalinclude:: ../../../enerzyme/config/recipes/windowed_attention.yaml
   :language: yaml
   :start-at: schema:

* Split 32 channels into two heads of 16 channels each after the QKV map.
  Each edge gets two logits. The scale is :math:`1/\sqrt{16} = 0.25`.
  The radial bias must also have two channels.
* ``softmax_receiver`` normalizes over all neighbors of each receiving atom
  inside the 5 Å graph. The window then tapers contributions at 3.5 Å.
  A neighbor at 4 Å can still change other neighbors' normalized weights.
  Pruning the graph to 3.5 Å changes this model.
* ``head_mul`` applies each probability to the corresponding value channels.
  The static plan recognizes ``sparse_head_dot score`` and
  ``sparse_weighted_sum pooled``.

**Try four heads.** Change the last operand of ``head_dot`` and the width
of ``bias`` to 4. For scaled dot-product attention change the scale to
:math:`1/\sqrt{8}`. Recheck the file and train new weights. The changed
bias shape affects checkpoint compatibility.

5. Mix channels in a local SO(2) frame
---------------------------------------

The :download:`SO(2) bottleneck <../../../enerzyme/config/recipes/so2_bottleneck.yaml>`
alternates between global and edge-local coordinates.

.. literalinclude:: ../../../enerzyme/config/recipes/so2_bottleneck.yaml
   :language: yaml
   :start-at: sphere:

With ``C=32`` and ``lmax=2``, global coefficients have
:math:`1+3+5=9` components. Restricting local orders to ``mmax=1`` retains
:math:`1+3+3=7`. The checker distinguishes the local and global layouts
even when a choice of orders happens to give the same size.

.. code-block:: text

   wide     [M, 9, 64]   global, twice the state width
   local    [M, 7, 64]   rotate into the edge frame
   mixed    [M, 7, 64]   apply SO(2) maps within orders
   world    [M, 9, 64]   return to global coordinates
   value    [M, 9, 32]   reduce channels before aggregation
   next_s   [N, 9, 32]   residual update
   next_x   [N, 32]      expose degree zero for the scalar head

Inspect the alternative graphs without changing the model.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe "$recipes/so2_bottleneck.yaml" \
     --variants --algebra --max-variants 8

Look for ``rotate_before_map``. The degree-wise channel map acts on a
different axis from the rotation. Moving the rotation before the widening
map lets it process 32 channels instead of 64. The analog on the return
path can narrow channels before the inverse rotation. An arbitrary
nonlinearity between the operations would invalidate that argument.
``so2_separate`` and ``so2_packed`` explore how to execute the order maps.
Their relative costs depend on the workload.

6. Combine attention with SO(2) values
---------------------------------------

Build a new interaction by keeping the scalar score path from section 4
and borrowing the local value path from section 5. The complete
:download:`two-head example <../../../example/compiler/attention_so2.yaml>`
has no dependency on a named architecture.

.. literalinclude:: ../../../example/compiler/attention_so2.yaml
   :language: yaml
   :start-at: schema:
   :emphasize-lines: 19,20,26-29

Three design choices make the combination work.

* **Normalize and taper.** Here ``attention`` includes the window inside
  receiver normalization. The subsequent ``mul`` also tapers the message
  amplitude. With one neighbor, normalized weights alone could stay near
  one until that neighbor disappears.
* **Keep the score invariant.** Each scalar head weight acts on 16 value
  channels and all seven local components within those channels.
  ``rotate_inv`` puts messages from different bonds in a common frame
  before summation. Applying a separate scalar weight to each magnetic
  component would generally break the transformation law.
* **Carry both states.** The next call sees the updated spherical feature
  ``s`` and its degree-zero projection ``x``. The radial gate can be cached
  across the two calls. Queries, keys and values depend on updated state
  and must be recomputed.

.. code-block:: bash

   model=example/compiler/attention_so2.yaml
   python -m enerzyme.models.mp.recipe "$model"
   python -m enerzyme.models.mp.recipe "$model" --modelhub > attention-model.yaml

In ``plan.blocks.exchange`` look for ``cache_radial: true`` and three
rewrites. ``sparse_head_dot score`` combines endpoint gathers and the
score. ``gather_degree_rotate local`` combines selection, radial gating
and rotation. ``rotated_sum delta`` joins the weighted inverse rotation
and receiver sum. These are graph transformations. Their runtime cost
depends on the lower-level kernels and the actual batch.

To train this network, copy
``example/L3-COMT-aselmdb-smoke/config/train_otf_batch_painn.yaml`` to
``train_attention.yaml`` in the same directory. Replace its entire
``Modelhub`` section with the generated section in ``attention-model.yaml``.
Keep the fixture, metrics and one-epoch trainer. From the repository root
run the following command.

.. code-block:: bash

   (cd example/L3-COMT-aselmdb-smoke && \
     enerzyme train -c config/train_attention.yaml -o run-attention)

This is a new model. Its checkpoint belongs to ``FF01-recipe``.

7. Check outputs, gradients and cost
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

   python -m scripts.calibrate_layers --recipe "$recipes/so2_bottleneck.yaml" \
     --mode train --atoms 12 --dtype float64 --repeats 5 --algebra \
     --max-variants 8 --expected-calls 1000 --replay --out so2-profile.json

Use :doc:`../operations/performance` for measurements on trained weights.
A search result describes graph legality. A profile records measurements
under specific conditions. Keep both with the model definition when
reporting performance.

8. Extend the compiler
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

Start with ``test/test_compiler_guides.py`` for the examples,
``test/test_recipe_search.py`` for graph selection and
``test/test_recipe_binding.py`` for named checkpoints. Use
:ref:`recipe-so2-bindings` for larger spherical networks and
:doc:`recipe` for the complete vocabulary and architecture examples.
