Recipe syntax, tensor types and state
=====================================

Start with :doc:`recipe_tutorial` for a runnable network. This page explains the fields that stay the same across architectures. The :doc:`recipe_operators` links each instruction to its equation and a complete example.

Standalone files include ``channels``, ``num_rbf`` and ``cutoff``. Inline
recipes inherit these from ``dim_embedding``, ``num_rbf`` and ``cutoff_sr``.
Explicit values must agree. The minimum radial width is one, except that
``biknn`` requires at least two Gaussian centers. When the recipe
supplies no radial layer and needs a Gaussian basis of width one,
the builder uses the PhysNet Gaussian. The SchNet Gaussian derives its
width from the spacing between two centers.
With no supplied recipe, the preset uses
``hybrid.yaml`` at the configured dimensions. The standalone loader accepts
YAML or JSON and rejects duplicate mapping keys and Python tags. Use the
:download:`JSON Schema <../../../enerzyme/config/recipes/recipe.schema.json>`
for editor hints. The compiler also checks dependencies and representation
types that the JSON Schema cannot express.

Program and state
-----------------

Each instruction is ``[output, operation, input, ...]``. Names begin with
an ASCII letter and may contain letters, digits and underscores. Assign
each name once per block. Operands must be defined before use. The :doc:`operator index <recipe_operators>` lists the permitted names. A block binds the next state with
``returns``, so updates use the old state until an explicit new value is
referenced. Model dimensions can be positive integers, ``C`` (the embedding
width), or a multiple such as ``3C``. Schema 2 state widths also accept
``C+R`` and multiples such as ``3C+R``, where ``R`` is the width of ``rbf``.

By default ``x`` starts with a node embedding of type ``0e`` and width ``C``.
With ``vectors: true``, ``v`` starts as a zero polar vector field of type
``1o`` with width ``C``, including when ``x`` holds a direct sum.
Schema 2 accepts a separate positive ``vector_channels`` count for ``v``.
Other inputs are the edge radial basis ``rbf``,
the scalar ``window`` (cosine by default) and the unit vector ``direction``. The window
is explicit. Apply it where the message must vanish at the cutoff. Pay
particular attention to means, attention denominators and triplet paths
when checking continuity.

* ``edge_convention: receiver_i`` uses ``idx_i_sr`` as receiver and
  ``idx_j_sr`` as sender, with ``vij_sr`` for the displacement.
  ``swap`` exchanges endpoints and negates the displacement.
* A block ``cutoff`` selects edges strictly inside that radius. Its window
  uses that radius. Its radial inputs are rows of the original basis.
  Only node state may cross blocks using a narrower graph.
* Choose new names for extra ``state`` entries. The names ``x``,
  ``v`` (even with ``vectors: false``), ``rbf``, ``window``,
  ``direction`` and existing input and state ports are reserved.
  Specify ``domain`` (node, edge, triplet or
  ``fragment_edge`` with a fragment graph), ``irrep`` and ``width``.
  Schema 2 also accepts ``domain`` and ``irreps`` together for packed
  node and edge states. Extra states start at zero. Return a mapping binding
  every state key including ``x`` and optional ``v``. Without extra state,
  the shorthand ``[x_next]`` or ``[x_next, v_next]`` is also accepted.
* Each single-degree value has a real e3nn basis and parity. The
  magnetic axis precedes the channel axis, giving shape
  ``[rows, 2*l+1, width]`` for positive degree and ``[rows, width]``
  for degree zero. Single-degree states support degrees 0 through 6. For programs using
  only these irreps, scalar energy features must be even under inversion.
* ``schedule`` executes every named block at least once. Repeating a name
  shares its parameters. Give identical blocks different names to learn
  independent weights. First appearance fixes the module index, even if a
  YAML writer sorts the block definitions.
* ``output_mode`` controls ``atom_feature``. The default ``feature`` selects
  the final scalar state. ``sum`` and ``concat`` combine every block output.
  Schema 2 can set ``output_state`` to a named ``0e`` node state or,
  in ``feature`` or ``layers`` mode, a spherical node state. The names ``scalar``
  and ``equi`` are reserved by the head.
  ``layers`` stacks the selected state as ``[nodes, width, steps]`` for a
  ``HierachicalReadout``. The default ``SimpleReadout`` selects the last
  slice in this mode. Vector models also expose the final
  ``atom_vector_feature`` for compatible property heads. To use a named
  polar vector state, set ``output_features: {atom_vector_feature: vectors_out}``
  and declare ``vectors_out`` with node domain and irrep ``1o``.
* To predict per-pair energies, give ``output_state`` a scalar edge
  state and set ``output_field: edge_feature``. This selects final features
  only. The default pipeline uses ``EdgeReadout`` to predict ``Eij`` and
  ``EdgeEnergyReduce`` to sum them onto the center atoms.

Reusing instructions across blocks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In schema 2, wrap a nonempty list of instructions in ``sequence`` to
reuse a portion of a block. A YAML anchor lets you edit one copy. Here
the second block adds a residual connection and owns its own weights.
Scheduling ``second`` twice shares those weights across the last two steps.

.. code-block:: yaml

   blocks:
     first:
       ops:
         - &filter
           sequence:
             - [radial, linear, rbf, C]
             - [delta, sum_receiver, radial]
       returns: [delta]
     second:
       ops:
         - *filter
         - [out, add, x, delta]
       returns: [out]
   schedule: [first, second, second]

Each sequence expands in place before type checking and optimization.
It can use earlier values and expose its results to later instructions.
The block's single-assignment rule applies throughout. Nested sequences
are invalid. Equivalent flat and grouped declarations produce the same
parameter paths and calibration signature.

Common instruction signatures
-----------------------------

These are useful for a first block. For the full vocabulary, select a
name in :doc:`recipe_operators`. See :doc:`math/scalar` for activations
and :doc:`math/graph` for the distinction between gathering and pooling.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Operation and operands
     - Semantics
   * - ``linear, x, width`` or ``linear_no_bias, x, width``
     - Map the last axis. Bias is allowed for ``0e`` and S² grid samples. In schema 2 use
       ``{width: C, gain: 0.001}`` for a positive Xavier gain or
       ``{width: C, init: torch}`` for PyTorch's linear initialization.
   * - ``silu, x`` or ``shifted_softplus, x``
     - Apply a scalar activation to ``0e`` or independently at every S² grid point.
   * - ``add, x, y`` or ``concat, x, y``
     - Require identical domains and irreps. Addition also requires equal widths.
   * - ``[[a, b], split, x]``
     - Divide the channels evenly among two or more named outputs.
   * - ``mul, gate, x``
     - Multiply by an invariant scalar with matching domain. Channel widths must match or one must be 1.
   * - ``contract, x, ..., {equation: 'ic,ic->c'}``
     - Give spatial and channel indices explicitly. See :ref:`recipe-indexed-contractions` for complete schema 2 examples.
   * - ``dot, x, y`` or ``norm, x, eps``
     - Contract matching non-scalar irreps, or compute the square root of the squared norm plus a positive epsilon.
       For a polar vector only, ``norm, x, l1`` sums absolute Cartesian components and disables the parity claim.
   * - ``sender, x`` or ``receiver, x``
     - Gather nodes onto edges at the selected endpoint.
   * - ``sum_receiver, x``, ``sum_sender, x`` or ``mean_receiver, x``
     - Reduce edges onto the selected nodes.
   * - ``softmax_receiver, x``
     - Normalize invariant logits over incoming edges per receiver and channel.
   * - ``incoming, x`` or ``outgoing, x``
     - Gather the supplying or target edge of a triplet. The default uses directed paths k → j → i and permits a return to another periodic image.
   * - ``sum_triplets, x``
     - Sum triplet values onto their target edge.
   * - ``transport_sum, v, a, b``
     - Sum ``a * direction + b * sender(v)`` per receiver. Both scalar edge gates have the vector channel width.
   * - ``harmonics, degree``
     - Component-normalized real spherical harmonics of degree 1 through 6, one channel per edge.
   * - ``couple, x, y, degree``
     - Channel-wise Clebsch–Gordan product with orthonormal columns. The triangle rule limits the degree. Output parity is the product of input parities.
   * - ``axial_linear, x, width``
     - Rotate an edge irrep into the bond frame, apply one bias-free channel map per absolute magnetic order and rotate back. The degree is preserved and opposite orders share weights.

From a program to a trainable pipeline
--------------------------------------

The following Modelhub fragment uses one block twice with shared parameters
inside 3 Å, then mixes its vector features over a 5 Å graph. It concatenates
the three scalar outputs for a learned atomic energy readout. Use a neighbor
list that covers the largest cutoff in both directions.

.. literalinclude:: ../../../enerzyme/config/recipe_layers_example.yaml
   :language: yaml

Keep the dataset, target fields and training sections of your configuration.
The default layers perform range separation, a Gaussian radial expansion,
atomic embedding, the Core, a two-layer energy readout, energy reduction and
force differentiation. To change the outer layers, supply the usual
``layers`` list. The recipe may also be passed as ``Core.params.recipe``.
An explicit layer parameter takes precedence over the matching build parameter.

From a checkout, check a program and save both the expanded recipe and
execution plan. The second command generates the Modelhub section of a
configuration. Adjust the default maximum atomic number of 94 and the
example unit weights for energy and force MSE to suit your data.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipes/hybrid.yaml > plan.json
   python -m enerzyme.models.mp.recipe enerzyme/config/recipes/angular.yaml --modelhub > model.yaml

The inspector defaults to ``FF01`` in a Modelhub file. Select a
force field with ``--ff ID``, including a named model.
This preserves the supplied layer stack and the Core parameter overrides.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_newtonnet.yaml > plan.json

A complete CPU training example uses the small dataset in the repository.
Run it from a checkout with Enerzyme installed in the current environment.

.. code-block:: bash

   cd example/L3-COMT-aselmdb-smoke
   enerzyme train -c config/train_otf_batch_recipe.yaml -o /tmp/enerzyme-recipe

The trainer writes ``FF01-recipe/recipe_plan.json`` beside the model
checkpoints. This file records the expanded recipe and its parameter paths.

The Python interface exposes the same objects.

.. code-block:: python

   from enerzyme.models.mp.recipe import build_recipe, load_recipe

   spec = load_recipe("enerzyme/config/recipes/hybrid.yaml")
   core = build_recipe(spec)
   print(core.recipe_plan["blocks"]["local"]["rewrites"])
   print(core.blocks[0].fn.code)
