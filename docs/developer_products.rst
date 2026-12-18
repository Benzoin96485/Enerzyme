Lowering contractions and products
==================================

Choosing a contraction path
---------------------------

See :ref:`recipe-indexed-contractions` for the syntax. The typed
representation in ``mp.recipe.contractions`` keeps the row domain
separate from the spatial and channel axes. ``check`` validates the
index incidence and canonicalizes spatial names. ``from_op`` exposes
compatible existing gates, dot products and Cartesian contractions.
The generic executable path reshapes each row to its logical axes.
For three factors it selects the smallest intermediate by element
count, accounting for singleton channels. This local estimate excludes
strides and kernel launch costs.

The static ``contract_kernel`` rule recovers scalar gates, Cartesian
products and head operations. Ordinary downstream rewrites can then
eliminate private gathers. The quadratic form implementation locates
the two vector factors by their row and column indices. It also
serves Gaussian directional variances. The SO(2) component norm
uses the same component reduction as the sparse attention backward.

A reduction can move inside a bilinear product when one input is
constant within each destination row. For example,
:math:`\sum_{e:i(e)=n} x_n^\mathsf{T} y_e = x_n^\mathsf{T}\sum_{e:i(e)=n} y_e`.
The row proof requires a private product and a private gather indexed
by the reduction target. The scalar gate rules reuse that proof.
For ``sum_triplets`` the target is the outgoing edge. Reassociation can
change rounding and require a wider accumulator, so ``factor_contraction``
is an algebra search candidate with a workspace estimate. A free index
retains its position even when the result is a vector or a dyad. An
empty scatter must retain absent parameter gradients. The regression tests
in :file:`test/test_recipe_indexed.py` cover both operand positions,
multi-user barriers, rotations, force training and policy replay.

During search, the local kernel substitutions form a single choice.
The planner checks the type and layout of each product separately
but skips arbitrary subsets of those substitutions. Downstream
gather and reduction rules can still compete. With algebra enabled,
the two examples above used to exhaust a budget of 128 alternatives.
Grouping the local choices left 27 alternatives for ``indexed_attention``
and 23 for ``order_attention``. Each retained the six rewrite families
seen in its original search.

To inspect mathematical coverage, run the preset audit.

.. code-block:: bash

   python -m scripts.audit_coverage --contractions --out coverage.json

The audit counts products once per checked block definition, before
fusion. Look up the equations in ``presets.<name>.contractions``, or in
``recipes.examples.<example>.contractions`` for a standalone program.
For instance the two ``ihd,ihd->h`` sites in ``order_attention`` measure
different orders. Scheduling that block twice still yields two sites.

Of 65 default presets built with the recipe backend, 55 expose a
supported product. The 1,052 reported equations include 946 local
products, 60 Clebsch–Gordan products, 16 terms of symmetric
polynomials and 30 contractions inside Gaussian overlaps. See
``contraction_families`` in the summary. The 502 angular coupling
paths are counted separately in ``coupling_paths``. Several paths
can contribute to a single output term. ``repeated_cg_inputs`` counts
additional paths reading an already used ordered pair of input slots
within one operator, broken down by operation. This describes potential
reuse even for weight layouts without an executable sharing rule.
The default presets have 117 such repeated reads across nine architectures.
Of these, 17 occur in ``sparse_cg``. Inspection of generated e3nn 0.5.6
graphs shows that 47 other outer products already feed two projections
each (32 in EquFlash, 12 in Equiformer and three in TACE). Specialized
paths can also avoid forming a full outer product. Inspect the lowered
graph before assigning a cost to a repeated read.

``weighted_projection_groups`` counts pairs of input slots with more
than one output path and a channel-preserving weight matrix. The 65
presets contain 80 such pairs with dynamic weights and four with shared
weights. EquFlash has 56 dynamic pairs. Equiformer has 12 dynamic and
four shared pairs. The remaining 12 dynamic pairs occur in BOTNet,
MACE, MACE-Polar, NequIP and TACE. Counting pairs here differs from
counting extra reads because one pair may have three or more outputs.

Lowering composite products
---------------------------

The :ref:`composite product report <recipe-composite-products>` and
the planner use ``mp.recipe.products.Coupling``. The ordered paths
come from the instruction generators used by the native modules.
Keep the slots separate until all offsets are assigned. For example,
``scalar_harmonics()`` pairs the output degree with its radial slot.
The lowering permutes views of the weights and skips the full angular
edge message. It requires a unique normalized scalar path for every
output slot.

For a square, two paths with inputs in opposite order and the same
accumulator contribute a single effective coefficient tensor

.. math::

   D_{ijk} = w_a C^{(a)}_{ijk} + w_b C^{(b)}_{jik}.

The ``exchange_cg`` candidate forms this tensor before contracting
over nodes and channels. Both normalized weights and both saved
coefficient tensors take part in the calculation. This preserves
the sign of a reversed angular coupling and works with independently
loaded buffers. Shared storage of the two inputs must follow from
the same graph definition. Matching dimensions or equal output
degrees in separate slots do not justify a merge.

The ``shared_cg`` rule eliminates a different common subexpression.
Let :math:`u` be a channel and :math:`a,b` the ordered input slots.
For every group of paths reading this pair, form

.. math::

   P_{nu,ij} = x^{(a)}_{nui} y^{(b)}_{nuj}, \qquad
   [Z^{(1)}\,\ldots\,Z^{(s)}] =
      P [C^{(1)}\,\ldots\,C^{(s)}].

Flatten the magnetic pair :math:`ij` into the contraction axis. Split
the projected columns at the original output widths, apply each path
weight and add to the corresponding accumulator. If exchange was folded
first, use :math:`D` for those paths with both weights already included.
The schedule stores only indices. Every invocation reads the current
buffers and parameters. Groups with one path retain their original
contraction order.

In the first GRACE tower the 42 paths use 25 ordered slot pairs.
After exchange folding there are 27 contributions and 15 pairs.
``pair_groups`` in ``mp.equivariant.cg`` supplies the same grouping
for reporting, workspace accounting and execution. Charge the concatenated
coefficient bank once and the outer product and projected columns
per channel per row. The row domain determines whether to multiply by
the number of nodes or the block's edge count.

For repeated bilinear forms, ``share_outer`` identifies the ordered
pair of vector operands from their index incidence. It inserts one
dyad before the first use and leaves each matrix read in place. In
Gaussian overlap the dyad stays inside the pair operator. The existing
specialized fixed-graph kernel retains priority when available.
These algebraic choices account for temporary storage and require
calibration for replay.

:file:`test/fixtures/validation/composite_products.json` records the
initial numerical checks and timings for exchange folding alone.
The expanded comparison in
:file:`test/fixtures/validation/shared_cg_replay.json` also tests
shared projections. To run the named preset on independent molecules
and on successive molecular dynamics frames, use

.. code-block:: bash

   python -m scripts.calibrate_layers --only grace --block-backend recipe \
     --device cuda --dtype float32 --atoms 64 --holdout-seeds 81 102 41 63 73 113 941 1016 \
     --algebra --expected-calls 500 --repeats 10 --replay --out grace.json
   python -m scripts.calibrate_layers --only grace --block-backend recipe \
     --device cuda --dtype float32 --hcg-frame 0 --holdout 1 2 3 4 5 6 \
     --workspace-mib 128 --algebra --expected-calls 500 --repeats 10 --replay --out md.json

Seeds 941 and 1016 have the same edge count as calibration seed 25.
All six other seeds changed it. On these six molecules the policy
selected the independently measured combination of ``exchange_cg``
and ``shared_cg``. The edge reduction remained unchanged. End-to-end
energy and force speedups over the unmodified graph ranged from 1.31
to 1.39 on a single CPU thread in FP64 and from 1.44 to 1.45 on a
V100 in FP32. In a separate test against exchange folding alone,
shared projection improved the paired median by factors of 1.10 to
1.16 on CPU and 1.20 to 1.21 on CUDA. That comparison used 32 and
128 atoms, both frozen inference and backpropagation through forces.

In the two-layer GRACE preset, one additional product operates on
edges. ``Rule.node_subset`` lets the search rematch only node sites
when a group spans both domains. The 32-atom search measured 11 graphs.
Both devices selected the mixed group at 710 edges and the node group
at 654, 656 and 732 edges. In a separate MACE recipe run, changing the
edge count left no eligible graph. On CUDA its node candidate needed
1,273 calls to recover the startup cost, beyond the 500-call horizon.

On the 545-atom HcgC trajectory, frame zero had 31,082 directed edges.
All six held-out frames had different counts from frame zero. On the
V100 they passed verification and replayed both node rules. The median
frame time fell from 40.95 to 28.38 ms and the median CUDA peak fell
from 397.91 to 364.18 MiB. On one CPU thread with FP64 inputs the
median fell from 1,039.42 to 903.24 ms. The CPU calibration skipped
one mixed candidate that exceeded 128 MiB of estimated workspace.
These measurements use initialized weights. They check numerical
agreement and execution cost. No profile is installed by these experiments.

The ``projection_probe`` section of the same fixture asks whether two
projections of an outer product already shared by e3nn can also share
a matrix multiplication. It tests the 256-channel shapes observed in
EquFlash, with separate row weights applied after projection. On the
V100 the FP32 forward speed ratio ranged from 0.94 to 1.25. Including
the vector-Jacobian product gave 1.06 to 1.10. These are isolated
operator timings. The following measurements exercise the complete
energy and force pipeline.

.. _recipe-uvu-projection:

Multi-output projections with independent weights
-------------------------------------------------

The ``uvu`` channel mode keeps the left channel ``u`` and sums over the
right channel ``v``. Write ``e`` for an edge, ``p`` for an instruction
and :math:`s(p)` for its destination slot. For a fixed pair of input
slots, the contribution to that slot is

.. math::

   Z^{s(p)}_{euk} \mathrel{+}=
       \sum_{vij} X_{eui} Y_{evj} C^p_{ijk} W^p_{euv}.

The coefficient includes the path normalization. Shared weights omit
the ``e`` axis. Each instruction keeps its own contiguous block of
:math:`u\times v` weights even when another instruction writes the
same slot. ``Coupling.weighted_groups()`` groups by ordered input slots
and carries the path number, weight offset, output slot and magnetic
dimension. Matching degrees alone do not establish that two slots
hold the same data. See :ref:`recipe-weighted-paths` for a sparse
example in which radial order and output order differ.

Concatenate the columns of :math:`C^p` across paths, then compare two
orders of evaluation for each group.

* ``project_uvu`` forms :math:`X_{eui}Y_{evj}` once and projects the
  flattened :math:`ij` axis to all magnetic columns together.
* ``factor_uvu`` first contracts :math:`Y_{evj}` with the concatenated
  matrix along :math:`j`. A batched matrix product then contracts
  :math:`X_{eui}` along :math:`i`. This avoids the full outer product.

Both split the result into path views, apply the independent weights
and accumulate in instruction order. The schedule contains indices
and sizes. The code reads the live coefficients, normalization and
shared weights on each call, including after a checkpoint reload.
Specialized scalar paths use the corresponding scalar product or
normalized identity. The Equiformer binding adds its separately owned
radial offset before either schedule. An incompatible instruction
layout or missing coefficient buffer declines the candidate and runs
the original module.

Search offers each order on all matching blocks and on a prefix to
bound temporary storage. A second order can cover the remaining
blocks. To bound the search, prefixes and mixed schedules are tried
on the original and greedy graphs. Full schedules can combine with
other rewrites throughout the search. The estimate counts packed
coefficients and row-dependent
intermediates, including the extra weight reduction for multiple
right channels. Runtime measurements also check peak allocation.
Edge schedules require a matching neighbor count.

.. code-block:: bash

   python -m scripts.calibrate_layers --only equiformer --block-backend recipe \
       --device cuda --dtype float32 --atoms 36 --mode frozen --algebra \
       --max-variants 12 --workspace-mib 64 --expected-calls 500 \
       --repeats 8 --holdout-seeds 245 81 --replay --out local.json

See :file:`test/fixtures/validation/weighted_projections.json` for the
per-case settings, verification errors and independent geometries.
The table uses independent geometries with the same edge counts as
calibration. It compares median FP32 step times in milliseconds before
and after applying the saved policy. Frozen steps include energy and
forces. Training steps also backpropagate the energy and force loss.
The CPU used one Xeon Gold 6248 thread. CUDA used a V100. Weights
were initialized with seed 241.

.. list-table::
   :header-rows: 1

   * - Preset
     - Device and mode
     - Atoms / edges
     - Schedule
     - Plain ms
     - Replay ms
     - Budget MiB
   * - EquFlash
     - CPU frozen
     - 8 / 56
     - ``factor_uvu``
     - 503.89
     - 317.94
     - 512
   * - EquFlash
     - CUDA frozen
     - 12 / 128
     - ``project_uvu``
     - 143.15
     - 134.39
     - 512
   * - EquFlash
     - CUDA train
     - 8 / 56
     - ``project_uvu``
     - 413.48
     - 366.87
     - 256
   * - Equiformer
     - CPU frozen
     - 36 / 608
     - Reference
     - 84.91
     - 86.47
     - 64
   * - Equiformer
     - CUDA frozen
     - 36 / 608
     - ``project_uvu``
     - 51.90
     - 47.59
     - 64
   * - Equiformer
     - CUDA train
     - 8 / 52
     - ``project_uvu``
     - 138.81
     - 131.39
     - 256

EquFlash used the same projection order in eight blocks. At 128 edges
the compiler estimated 324.1 MiB of workspace. CUDA peak allocation rose
from 349.32 to 377.47 MiB. Equiformer projected five sites, including
the degree embedding and two shared value products. The CPU policy
kept the reference for Equiformer.

A separate 32-atom EquFlash case at 710 edges failed verification on
seed 207. The largest absolute FP64 force component on that geometry
was about 8,732. Across eight FP32 evaluations even the unmodified
graph varied by up to 0.000270 in the elementwise metric, above the
0.0001 tolerance. The corresponding variation on calibration seed 25
was 0.00000573. Replaying with ``--holdout-seeds 207 81`` disabled
all five candidates in that profile. The failure is included in the
fixture and excluded from the timing table.

.. _recipe-full-projection:

Full channel products and neighbor sums
---------------------------------------

For ``uvw``, the output has an independent multiplicity ``w``.
Let :math:`A^p_{euvk}=\sum_{ij}X_{eui}Y_{evj} C^p_{ijk}`.
For receiver :math:`n`, a shared map can move outside the sum,

.. math::

   Z^{s(p)}_{nwk} \mathrel{+}=
   \sum_{uv} W^p_{uvw}\left(\sum_{e\to n} A^p_{euvk}\right).

``reduce_product`` pools the concatenated angular columns of an
ordered pair before applying these shared channel maps. For a dynamic
map :math:`W^p_{euvw}`, the channel contraction must stay inside the
edge sum. The compiler groups paths by their left input slot, weights
them, pools one group at a time and restores the declared output order
on the destination rows. This also works for multi-output ``uvu``
products. A scalar envelope can multiply the narrower input before
projection. The choice preserves a shared weight bank and avoids
allocating an edge copy of every weight. ``Dataflow.private`` guards
both the product and any absorbed envelope. Source- and destination-row
workspace estimates use their respective domains.

``project_uvw`` also handles products without a sum. The report field
``channel_mix`` and the audit's ``full_channel_products`` distinguish
the following cases.

* ``species`` uses integer labels only for the one-hot table supplied
  by the graph. This selects a matrix per atom for MACE and BOTNet.
* ``unit`` eliminates a single scalar generated by ``ones``, as in
  the standalone Equiformer recipe.
* ``scalar`` multiplies by a supplied scalar before applying the
  shared channel matrix. The Equiformer binding reads the live
  attribute, applies the original biases and keeps the gate separate.
* ``dense`` contracts all scalar attributes with the weight bank
  before acting on the left features. This keeps derivatives with
  respect to learned embeddings such as those in NequIP.
* ``shared`` and ``row`` retain general angular coupling. See
  :ref:`recipe-full-channels` for a complete dynamic example.

The two orders have different costs. On a V100 with 12 atoms and 128
edges, EquFlash selected ``project_uvu``. With 64 atoms and 1,958 edges
it selected ``reduce_product`` during calibration. On holdout seed
941, frozen FP32 energy and force time fell from 210.44 to 199.65 ms,
and CUDA peak allocation fell from 2,634.41 to 2,615.80 MiB. The search
used a 6,144 MiB workspace budget. At 1,720 edges the policy reverted
to the reference, whose repeated evaluation exceeded the tolerance.
Seed 1016 at 1,958 edges also failed verification with the selected
graph, so replay rejected the entire 64-atom FP32 inference profile.
At 64 atoms the FP32 training reference failed the gradient repeat
check. Treat training and inference as separate workloads.

On the same 1,958-edge holdout in FP64, EquFlash training took
1,293.98 ms per step with the original graph and 993.60 ms with
``reduce_product`` at eight sites. This includes backpropagation
through both energies and forces. CUDA peak allocation fell by
811 MiB. The largest elementwise error across 66 parameter gradients
on seed 941 was :math:`3.33 \times 10^{-13}`, below the FP64
tolerance of :math:`10^{-8}`. A second holdout with the same number
of edges (seed 1016) failed the gradient check at
:math:`6.08 \times 10^{-5}`. The replay guard therefore rejects
this training profile. The initialized model produces a maximum
absolute force component above 3.6 million on seed 1016. Across
eight FP64 reference evaluations, the largest elementwise gradient
variation reached :math:`1.10 \times 10^{-4}`. PyTorch deterministic
mode made four reference evaluations agree exactly. Even in that mode,
the fused graph differed from the reference by
:math:`8.11 \times 10^{-5}`. Reproducible execution alone cannot
guarantee that a reordered contraction passes the gradient check.
To include both holdouts, run

.. code-block:: bash

   python -m scripts.calibrate_layers --only equflash --block-backend recipe \
       --mode train --device cuda --dtype float64 --atoms 64 --holdout-seeds 941 1016 81 \
       --replay --algebra --max-variants 7 --workspace-mib 11500 \
       --expected-calls 500 --repeats 8 --out local.json

On one CPU thread the MACE policy combined ``project_uvw`` with
``factor_uvu``. The 32-atom holdout fell from 18.15 to 17.26 ms.
NequIP kept its original graph. Transferring a BOTNet node projection
to a different edge count slowed one run from 12.83 to 13.63 ms.
On the GPU, the dynamic example combined ``degree_modulate_sum``
and ``project_uvw`` at 504 edges (6.19 to 5.73 ms). Its CPU search
kept the reference. The models used initialized weights. See
:file:`test/fixtures/validation/channel_mixing.json` for controls,
error checks and the cost of competing schedules.

:file:`test/fixtures/validation/indexed_contractions.json` records two
paired FP32 energy and force benchmarks on a V100 at 64, 216 and 384
atoms. The static plan includes all enabled recipe rewrites. Relative
to unoptimized execution, the median paired speedups ranged from
1.16 to 1.18 across the two examples. Selecting just the new
``factor_contraction`` in the indexed example reduced the extra peak
allocation by 6.5–7.1% and took about 1% longer. Calibrate on the
intended device before selecting it.
