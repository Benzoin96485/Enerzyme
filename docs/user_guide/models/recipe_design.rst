From scalar filters to SO(2) attention
======================================

Work through :doc:`recipe_tutorial` first. Keep the same receiver sum
as you learn a nonlinear filter, carry a vector between steps, make
neighbors compete, and move the values into a bond frame. The fifth
example combines these choices. The files are independent, so you can
check each change before continuing.

Run the commands at the root of an installed checkout.

.. code-block:: bash

   recipes=enerzyme/config/recipes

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

Compared with the first network, a second learned map now shapes the
filter, and a separate network transforms the pooled message. Writing
:math:`\phi` for :ref:`shifted softplus <eq-sigmoid>` and :math:`L_k` for independent
linear maps, the rows implement

.. math::

   \begin{aligned}
   w_{ij}&=f_{ij}\,L_2(\phi(L_1(b_{ij}))), &
   h_j&=W_h x_j,\\
   s_i&=\sum_{j\to i}w_{ij}\odot h_j, &
   x'_i&=x_i+L_4(\phi(L_3(s_i))).
   \end{aligned}

The radial window is an explicit operand. Its placement matters when a later map
has a bias or an attention denominator depends on the neighbors.

**Try a model change.** In a copy, change ``schedule`` to
``[filter, filter]``. The second call receives the first call's ``x_out``
as ``x`` and reuses the same weights. To give it independent weights, name
two blocks and use ``schedule: [first, second]``. YAML anchors can copy the
same instructions to both definitions. The block names determine ownership.
See the three definitions in
:download:`recipe_painn.yaml <../../../enerzyme/config/recipe_painn.yaml>`.

2. Add vectors and persistent state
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

3. Write attention with an explicit normalization domain
---------------------------------------------------------

Schema 2 adds operations for attention, spherical features and more
specialized geometries. The
:download:`windowed attention program <../../../enerzyme/config/recipes/windowed_attention.yaml>`
shows why the order of operations matters.

.. literalinclude:: ../../../enerzyme/config/recipes/windowed_attention.yaml
   :language: yaml
   :start-at: schema:

For head :math:`h`, call the radial bias :math:`b_{ijh}` and the two radii
:math:`r_g=5` and :math:`r_w=3.5`. Read the rows up to ``pooled`` as

.. math::

   s_{ijh}=\tfrac14 q_{ih}^\top k_{jh}+b_{ijh},\qquad
   y_{ih}=\sum_{j:r_{ij}<r_g}
   \frac{\exp s_{ijh}}{\sum_{k:r_{ik}<r_g}\exp s_{ikh}}\,
   f(r_{ij};r_w)v_{jh}.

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

4. Mix channels in a local SO(2) frame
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

Let :math:`G_{ij}` repeat one gate per degree, :math:`R_{ij}` and :math:`I_{ij}` be
the two :ref:`frame maps <eq-rotation>`, and :math:`K` the
:ref:`SO(2) map <eq-orders>`. Here :math:`A` widens channels and :math:`B` narrows
them. The complete update is

.. math::

   S'_i=S_i+\sum_{j\to i}f_{ij}\,
   B\!\left(I_{ij} K(R_{ij}\,A(G_{ij} S_j))\right),\qquad
   x'_i=(S'_i)_{00}.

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

5. Combine attention with SO(2) values
---------------------------------------

Build a new interaction by keeping the scalar score path from section 3
and borrowing the local value path from section 4. The complete
:download:`two-head example <../../../example/compiler/attention_so2.yaml>`
has no dependency on a named architecture.

.. literalinclude:: ../../../example/compiler/attention_so2.yaml
   :language: yaml
   :start-at: schema:
   :emphasize-lines: 19,20,26-29

Compare the denominator with section 3. Here the window participates
in the competition. For a nonempty group with positive weights,
omitting the small numerical guard for clarity,

.. math::

   p_{ijh}=\frac{f_{ij}\exp s_{ijh}}{\sum_k f_{ik}\exp s_{ikh}},
   \qquad
   \Delta S_{ih}=\sum_{j\to i} I_{ij}\left(
   f_{ij}p_{ijh}\,[K(R_{ij}G_{ij}S_j)]_h\right).

The subscript :math:`h` selects a group of channels after the local map.
For the exact cutoff conventions see :ref:`attention weights <eq-envelope>`.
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

Continue to :doc:`recipe_inspection` to test the design and inspect its execution plan.
