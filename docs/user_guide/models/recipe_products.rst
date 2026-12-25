Indexed contractions and composite products
===========================================

This chapter starts with an explicit :ref:`Cartesian contraction <eq-contraction>`
and then inspects the :ref:`coupling paths <eq-ir-path>` that a composite
instruction creates. See :doc:`math/tensors` and :doc:`math/irreps` for
the two index conventions.

.. _recipe-indexed-contractions:

Writing an indexed contraction
------------------------------

Schema 2 accepts a ``contract`` instruction with one to three input
fields and an explicit output. It uses Einstein notation with an
implicit leading axis for the current atoms, edges, triplets or
clouds. Every operand must already be on that same row domain.
Use ``sender``, ``receiver`` or a triplet gather to change domains.
Use a separate sum to reduce rows.

For example, if ``direction`` has shape ``[edges, 3, 1]`` and
``gate`` has shape ``[edges, C]``, these lines construct an
attention-independent polar moment at each atom.

.. code-block:: yaml

   - [ray, contract, direction, gate, {equation: 'ic,c->ic'}]
   - [moment, sum_receiver, ray]

The letter ``i`` is a spatial coordinate. It survives into the result.
The trailing ``c`` is a channel axis. A singleton channel broadcasts
to match the other operands. The next four lines build a local second
moment and evaluate a quadratic form for each channel of ``moment``.

.. code-block:: yaml

   - [outer, contract, direction, direction, {equation: 'ic,jc->ijc'}]
   - [metric_edge, mul, window, outer]
   - [metric, sum_receiver, metric_edge]
   - [response, contract, moment, metric, moment, {equation: 'ic,ijc,jc->c'}]

Suppressing the atom index and writing :math:`u_e` for ``direction``, the
four rows compute

.. math::

   M=\sum_{e\to i} f_e u_e u_e^\top,\qquad
   y_c=v_c^\top M v_c=\sum_{e\to i}f_e(u_e^\top v_c)^2 .

The right-hand side gives a useful check. For nonnegative windows every
response must be nonnegative in exact arithmetic.
Both spatial indices occur twice in the inputs, so the compiler sums
them. It keeps the channel index. The same equation works with a
learned covariance in a :doc:`cloud block <tucip>`.

.. list-table:: Building other products from the same notation
   :header-rows: 1

   * - Equation
     - Result for each row
   * - ``ic,ic->c``
     - Inner product of matching vectors, or of two copies of the same SO(2) order.
   * - ``iic->c``
     - Trace of a Cartesian matrix.
   * - ``ijc->jic``
     - Transpose of a Cartesian matrix.
   * - ``ic,ijc->jc``
     - Project the first matrix axis onto the vector.
   * - ``hd,hd->h``
     - Dot product within each head. Supply ``heads`` explicitly.
   * - ``ihd,ihd->h``
     - Sum over spatial components and channels within each head.
   * - ``h,ihd->ihd``
     - Weight every component in a head by the same scalar.

Use ``hd`` in place of ``c`` to split contiguous channels into
heads. An input ending in ``h`` supplies the head count. Otherwise
set ``heads`` to a positive divisor of the channel width.
All other lower-case letters except ``z`` are available for spatial
indices. Enerzyme reserves ``z`` for the implicit row. A free spatial
index must occur once among the inputs and once in the output. A
contracted spatial index must occur twice in the inputs and have
matching representations. These rules reject an elementwise vector
product ``ic,ic->ic`` and the inner product of orders 1 and 2 even
though each order has two real components. Ordered Cartesian results
can have up to six spatial axes. Mixed-parity matrix channels, grids
and packed direct sums require their dedicated operators.

The :download:`indexed attention block <../../../enerzyme/config/recipes/indexed_attention.yaml>`
combines the quadratic form above with ordinary multi-head attention.
The residual branch divides by a learned affine function of the sum of
cutoff weights. At initialization the divisor is one plus this smooth
neighbor count. This limits the growth of repeated sums in dense regions.
The :download:`SO(2) attention block <../../../enerzyme/config/recipes/order_attention.yaml>`
uses a separate squared norm for each nonzero order. A roll of the
bond frame rotates the two real components of each order together,
leaving their joint squared norm unchanged.

.. code-block:: yaml

   - [power1, contract, m1, m1, {equation: 'ihd,ihd->h', heads: 4}]
   - [power2, contract, m2, m2, {equation: 'ihd,ihd->h', heads: 4}]
   - [power, add, power1, power2]

Inspect the equations, then compare the available execution plans.

.. code-block:: bash

   spec=enerzyme/config/recipes/indexed_attention.yaml
   python -m enerzyme.models.mp.recipe "$spec" --contractions
   python -m enerzyme.models.mp.recipe "$spec" --variants --algebra
   python -m scripts.benchmarks.compiler.bench_recipe "$spec" --device cpu --atoms 128 --degree 24 --reps 10
   enerzyme audit forces recipe --recipe-config "$spec" \
       --mode training --backend aot_eager --dtype float64

In Python, ``explain_contractions(core)`` in ``enerzyme.models.mp.recipe``
also works on named presets with ``block_backend="recipe"``. The report
lists supported products before fusion. Rows in the ``local`` family
show the normalized equation, input reads, reference contraction steps,
local kernel and direct sum consumers. An empty list means no supported
product was exposed in that block. Use the normal execution plan to
inspect later fusions such as ``sparse_head_dot``.

.. _recipe-composite-products:

Reading a composite product
----------------------------

A packed tensor may contain several copies of one angular momentum.
The position of a copy determines which radial weight and output
channel it uses. To see the actual coupling paths, run

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipes/cluster_correlation.yaml --contractions
   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_grace.yaml --contractions
   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_tucip.yaml --contractions

The first example starts with a scalar–harmonic product and then
builds a second and a third order correlation. Inspect the three
``cg`` records in the ``correlation`` block. The ``layouts`` field gives the
left, right and output representations. Each entry of ``paths`` contains
three zero-based term indices in that order. A weight offset counts
scalar entries from the start of the weight bank. Its order can differ
from the output order.

For example, the formula ``ui,vj,ijk,uv->uk`` contracts the magnetic
indices ``i,j`` with the normalized Clebsch–Gordan tensor ``ijk``.
The weights mix the right multiplicity ``v`` into the left multiplicity
``u``. The result keeps ``u`` and the output magnetic index ``k``.
In ``ui,uj,ijk->uk``, both inputs use the same channel. A scalar path
weight, when present, multiplies the entire term.

In the GRACE example, find the ``pair`` product. Its ``paths`` array
contains 42 entries. Each list in ``shared_pairs`` indexes paths that
read the same ordered pair of input slots. For example, the two
degree-two inputs feed degrees zero, two and four. Their common outer
product can be computed once. Each output still has its own coefficients
and weight. The ``exchange_pairs`` field identifies a different opportunity
when the same operand occurs on both sides and the two paths write to
the same output slot. Both fields use zero-based path indices.

For a channel-preserving product (``uvu``), ``weight_axes`` tells you
whether each row supplies a new matrix (``row, u, v``) or the same
matrix is shared (``u, v``). Check ``projection_groups`` to see which
paths read the same ordered pair of input slots. The report keeps
the original path number, output slot, magnetic dimension and scalar
offset of each weight block. See :ref:`recipe-weighted-paths` for a
worked example.

These equations in the report describe the internals of checked
operators. Use ``irreps_tp``, ``irreps_uuu`` or ``sparse_cg`` to supply
their coefficient tensors and layout rules. The ``contract`` syntax
above takes fields already available in the program.

* A ``symmetric`` record gives one polynomial order for one output
  irrep. For a scalar output at order two the equation is
  ``ijp,epc,e,ci,cj->c``. The first tensor contains the angular basis,
  the second the weights, and ``e`` the element attributes. The last
  two operands are copies of the same density. With one-hot attributes,
  selecting a weight row by species gives the same result.
* A ``cartesian`` record includes the scale for the contracted axes.
  For two rank-two fields coupled to a scalar, use ``ijc,ijc->c``
  with scale ``1/3``.
* A ``gaussian`` record describes one of the two directional variances,
  the trace, the squared Mahalanobis distance or the Frobenius product
  of the endpoint covariances. The report shows the actual input
  labels, including the side of the pair used to read the covariance.
  The determinant, precision solve and nonlinear functions remain in
  the overlap operator.
