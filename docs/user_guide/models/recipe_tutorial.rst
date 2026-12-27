Your first network in six instructions
======================================

Start with a single rule. An atom keeps its own features and adds a
distance-weighted contribution from each neighbor. By the end of this
lesson you will have a runnable energy model and a way to check its forces.
You need an installed Enerzyme checkout. Run the commands at its root.

A **layer** reads or writes named fields such as positions or energy. The
**Core** is the layer that updates hidden features. A **recipe** describes
its blocks and the order in which they run. If an existing model already
implements the rule you want, :doc:`named_models` shows how to use its settings.

What should one atom receive?
-----------------------------

Let :math:`x_i` be a row of :math:`C` features for atom :math:`i`. In a directed pair
:math:`j\to i`, :math:`j` sends and :math:`i` receives. Write :math:`b_{ij}` for a row of radial
basis values and :math:`f_{ij}` for a scalar envelope that goes to zero at
the cutoff. Choose a learned matrix :math:`W` and bias :math:`a`. Our entire block is

.. math::

   w_{ij}=f_{ij}(W b_{ij}+a),\qquad
   m_{ij}=w_{ij}\odot x_j,\qquad
   x'_i=x_i+\sum_{j\to i}m_{ij}.

The symbol :math:`\odot` multiplies corresponding channels. Each neighbor
contributes a vector of the same width as :math:`x_i`. The last addition is
a residual connection. An isolated atom keeps its input.

Trace one channel by hand. Take :math:`x=(2,3,5)` and imagine the filter has
already produced the following weights.

.. list-table::
   :header-rows: 1

   * - Edge
     - Gathered :math:`x_j`
     - Weight
     - Message
   * - :math:`1\to0`
     - 3
     - 0.5
     - 1.5
   * - :math:`2\to0`
     - 5
     - 0.2
     - 1.0
   * - :math:`0\to1`
     - 2
     - 0.5
     - 1.0

Summing by receiver gives :math:`(2.5,1.0,0)`, so the output is
:math:`(4.5,4,5)`. This deliberately asymmetric graph makes a reversed
gather easy to spot. You can reproduce these weights with :math:`W=0`,
:math:`a=1` and the default :ref:`cosine window <eq-layer-window>`.
At half the cutoff the window is :math:`0.5`. At distance
:math:`r_c\arccos(-0.6)/\pi` it is :math:`0.2`. The force test below uses both
directions and randomly initialized parameters.

Write the YAML
--------------

Save this :download:`complete file <../../../example/compiler/first_network.yaml>`
as ``example/compiler/first_network.yaml`` or use the checked-in version.

.. literalinclude:: ../../../example/compiler/first_network.yaml
   :language: yaml
   :start-at: schema:

Read an instruction as ``[new_name, operation, inputs..., options...]``.
You can read an input only after it exists. ``returns`` chooses the next
state. ``schedule`` calls the named blocks from left to right.

Three names in this example come from outside the block. The embedding
layer supplies ``x``, the radial layer supplies ``rbf`` and the graph supplies
``window``. Both ``rbf`` and ``window`` are edge rows, so they can multiply
the gathered ``neighbor`` directly. The return value ``next_x`` becomes
the ``x`` of the next call or the input to the readout.

The header selects schema 1 and supplies dimensions. ``channels`` sets
:math:`C=8`, ``num_rbf`` sets :math:`R=4`, and ``cutoff`` is in the position units of
your data. ``vectors: false`` starts with invariant features only.
``receiver_i`` gives the first index the receiving role. Let :math:`N` be the
number of atoms, :math:`M` the number of directed edges.

.. list-table::
   :header-rows: 1
   :widths: 21 25 54

   * - Result
     - Shape
     - Calculation
   * - ``filter``
     - :math:`M\times8`
     - ``linear`` learns :math:`W\in\mathbb R^{8\times4}` and :math:`a\in\mathbb R^8`.
   * - ``weight``
     - :math:`M\times8`
     - ``mul`` broadcasts an :math:`M\times1` window across the eight channels.
   * - ``neighbor``
     - :math:`M\times8`
     - ``sender`` copies a node row for each directed edge.
   * - ``message``
     - :math:`M\times8`
     - Both inputs now refer to the same edges.
   * - ``total``
     - :math:`N\times8`
     - ``sum_receiver`` restores one row per atom.
   * - ``next_x``
     - :math:`N\times8`
     - ``add`` can now combine the total with the original ``x``.

The six rows create just :math:`8\times4+8=40` learned parameters in this
block. The embedding and readout have their own parameters. Leave the
window after the linear map so the bias also vanishes at the cutoff.

Run three checks
----------------

.. code-block:: bash

   model=example/compiler/first_network.yaml
   python -m enerzyme.models.mp.recipe "$model" > plan.json
   python example/compiler/verify.py "$model"
   python -m enerzyme.models.mp.recipe "$model" --modelhub > first-model.yaml

1. Inspect ``plan.json``. A single call to ``exchange`` gives schedule
   ``[0]``. Look for ``gather_weighted_sum total`` in ``rewrites``.
   The compiler can combine gathering, weighting and summing because
   no other row needs the intermediate message. If you replace ``message`` in the sum with ``x``, the checker
   reports that it needs an edge input. The width is right but the rows
   refer to atoms.
2. Look for ``passed for E, Fa`` in the verifier output. It loads the same
   weights into the explicit and optimized models, runs a three-atom
   molecule and compares predictions and parameter gradients. This tests
   implementation agreement. Predictive accuracy requires trained weights.
3. Open ``first-model.yaml``. The generated ``Modelhub.internal_FFs.FF01``
   selects ``architecture: recipe``. Its build settings supply the dimensions.
   Use this Modelhub section with your data, units, loss and trainer.
   See :doc:`recipe_language` for the full layer list and training command.

The default layers provide :math:`x_i=\mathrm{Embedding}(Z_i)` and the Gaussian
basis before the Core. Afterwards a two-layer scalar readout produces
atomic energies. For molecule :math:`g` the model predicts

.. math::

   E_g=\sum_{i\in g}\mathrm{MLP}(x'_i),\qquad
   \mathbf F_i=-\frac{\partial E_g}{\partial\mathbf R_i}.

A force loss therefore differentiates through the radial filter and
window. See :doc:`math/layers` for the layer equations.

Make it your own
----------------

**Give the network a second hop.** Change only the last line to
``schedule: [exchange, exchange]``. The second call uses :math:`x'` where
the first used :math:`x`, reaching neighbors of neighbors with the same
40 parameters. The plan now contains ``[0, 0]``. To learn a second
independent filter, name a second block. See :doc:`recipe_language` for
a YAML anchor that avoids copying the rows.

**Change the message.** Insert the following after the ``filter`` row,
replacing the original ``weight`` row. Keep all other rows.

.. code-block:: yaml

   - [gate, sigmoid, filter]
   - [weight, mul, gate, window]

Use ``schema: 2`` for ``sigmoid``. The filter is now
:math:`w_{ij}=f_{ij}/(1+\exp[-(W b_{ij}+a)])` channel by channel.
This bounds each weight between zero and the window. It does not bound
the total when many neighbors contribute. Rerun all three commands with
your edited file. In the original hand calculation,
replace ``sum_receiver`` with ``mean_receiver`` and predict the new
value of atom 0 before checking :ref:`the reduction formula <eq-reduce>`.

Check your edited file with :doc:`recipe_assessment`. Continue with
:doc:`recipe_design` for vector states, attention and SO(2) convolutions,
or find a row and its equation in :doc:`recipe_operators`.
