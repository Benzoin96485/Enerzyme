Rewrites, scheduling and shared kernels
=======================================

Contraction rules and replay
----------------------------

The recipe contraction pass lowers a private concatenation tree to
an ordered set of column slices of the original affine map. Preserve
the declaration order of embedding modules separately from the column
order. This keeps state keys and optimizer ordering unchanged. Lower
the product of an edge gate and a row selection according to the two
index maps. Equal maps permit factoring out a common row. Different
maps reuse the sparse attention weighted sum. An empty reduction
preserves the independent zero and thus ``grad=None``.

``mp.recipe.rules`` defines ordered rules on typed programs. A matcher
checks the root and current def-use graph and returns an edit or declines.
An edit can replace additional named producers and introduce a typed
temporary. Recompute liveness before matching again. For example, moving
an SO(3) projection before endpoint selection exposes the gather, degree
gate and rotation in ``so2_transport.yaml``. Preserve parameter names and
the radial and dynamic module boundaries when adding a rule. New edits
must terminate under repeated application.

``mp.recipe.optimize`` takes the first legal edit until the graph stops
changing. ``mp.recipe.search`` includes that result first. The
``breadth_first`` order then explores one edit at a time across distinct
scheduled blocks. Two paths reaching the same operations and returns count once.
The optional grouped projection of the shared RBF is part of the graph
identity. A search limit applies to distinct candidates and excludes the
reference. The ``truncated`` flag requires finding at least one further
distinct graph.

The ``coverage`` order, the default with ``algebra=True``, first tries
each matching rule across compatible sites. Rules absent from the static
plan take priority. Discover matches on the input and the static plan so
that a rule such as ``addcmul_transport_sum`` can act on the newly exposed
transport reduction. Each edit uses a fresh def-use check. A shared
block counts once regardless of how often it runs. Resume breadth-first
search for local alternatives. Keep the set of graphs emitted early
separate from the traversal's visited set so their descendants remain
reachable. Replaying an older profile without ``search_strategy`` uses
``breadth_first`` at the recorded budget.

Run ``enerzyme audit search --out search.json`` to
compare both orders on each bound preset. The audit counts distinct
output and rule pairs (``site_rules``). For each rule it also counts
the largest number of sites rewritten together in a single candidate
and sums these maxima (``joint_sites``). Both metrics count a site
separately for each preset. The audit compares complete graph ID sets
only for searches that finish within the largest requested budget.

At eight candidates per preset the two orders proposed 307 graphs each
across 64 defaults. Coverage increased ``site_rules`` from 339 to 393
and ``joint_sites`` from 319 to 393. Twelve presets still reached the
128-graph limit. The number of different rule combinations can decrease
for an individual model, and a large coordinated rewrite can exceed the
workspace budget. Check the measured replay on fresh inputs. See
``test/fixtures/validation/recipe_search_quality.json`` for the sample,
timings and limitations.

``mp.recipe.execution`` lowers alternatives to FX functions at plan
installation. They receive the block's original module as an argument
and carry no parameters or buffers. Reuse unchanged block code across
graphs. The workload includes each block's local edge and triplet counts,
the trainability of its parameters, the graph ID and the rewrite sites.
The reference keeps shared radial caching and SO(2) backend settings.
Graph construction precedes the first timed model call.

For ordinary replay, index verified graphs by program signature. Skip
workspace estimation for graphs with no potentially profitable record
at the current horizon and memory budget. First resolve duplicate paths
on dormant stages, then filter candidates in their original order.
``trace_fusions()`` reports the full set of active choices and rejection
reasons. A timed calibration trial only runs its exact requested graph.

Matching a changed neighbor list
--------------------------------

An exact match has priority, including a rejected or ambiguous record
for that graph. For :ref:`replay across edge counts <recipe-neighbor-replay>`,
``mp.recipe.execution._node_local`` compares the live candidate with the
reference. It checks both sides of the diff, including deleted producers,
inserted intermediates and all changed input and output ports. Every
changed operation must be a known row-local computation on node tensors.
A reduction that returns nodes still reads edges and fails this check.
Grouped radial projections, staged bindings and edge, triplet or slot
workspace also exclude this fallback. The proof comes from the live
program. A saved profile cannot grant this permission.

For such a candidate, ``_node_workload`` removes just the common positive
edge count from the leading input axis and each block's edge count.
All blocks must use that edge count and zero triplets. The number of
blocks, node count, strides, remaining dimensions, gradient flags, target
and graph identity must match. Each source count needs one verified
record with confirmation and the search-wide timing screen. A skipped,
ambiguous or unprofitable source vetoes transfer. After checking both
memory budgets and the call horizon, rank by the smallest net saving
over all matching source counts. Exact eligible candidates rank ahead
of transferred ones. The trace preserves the actual workload and reports
the supporting counts separately in ``source_edges``.

An audit also compares the admitted graphs before subtracting startup.
The optional ``startup_alternative`` records both scores in milliseconds
per call when this reverses the choice. Compute the warm minimum over
all supporting counts separately. A late backend decline clears this
evidence. Timed calls do not collect the alternatives.

Calibration checks that the reference reproduces its own outputs and
gradients within tolerance. If this fails, the recipe stays on the
reference path. Test the first-round winners again after the screen,
reversing the first pair's order. Use the smaller of the two conservative
savings, the larger startup charge and the larger extra peak. Rank
verified alternatives by :math:`s-c/n` and select one graph for all
scheduled calls. The selected combination must have been measured as
a unit. See ``rewrite_search.json`` for the individual graph decisions
and ``test_recipe_search.py`` for extension tests.

Expanding the algebraic search
------------------------------

Set ``algebra=True`` to add a second search root at the static plan.
The ``ALGEBRA`` rules in ``mp.recipe.rules`` are excluded from greedy
planning. When swapping a projection and a rotation, retype the
private intermediate to the new channel width and retained coefficient
layout. For a given degree the Wigner block acts on magnetic components
and a shared linear map acts on channels. The two commute even under
order truncation, including the degree-dependent inverse rescaling.
Only the invariant row carries a bias. A radial gate can cross rotation
when shared across magnetic components of the same degree. In general
it cannot cross the channel projection.

Gathered projections and periodic spin kernels
----------------------------------------------

``gather_concat_projection`` splits a linear map after a private
concatenation. If one endpoint is gathered from nodes, project its
rows first, add the bias once, then accumulate the edge-local term
with ``addmm``. If both sides come from nodes, gather two projected
tables. ``factor_species_gates`` uses this same operation for the two
logit contributions after endpoint projection. The softmax stays on
edges. In AllScAIP the slot dimensions are part of the workload and the
workspace bound uses the padded grid size.

``spin_fft`` shares the full-length periodic cross-correlation and
longitude pool with the molecular dynamics kernel. It retains the
activated samples used by the native pool, including for even lengths.
The planner uses the selected edges after the symmetric cap and accounts
for the filter spectrum as well as the edge-dependent buffers. Test
odd and even lengths through the coordinate derivatives and verify
nonzero periodic offsets. A hook on a bypassed module prevents replay.

:file:`test/fixtures/validation/recipe_block_fusion.json` records timings
for the complete energy and force pipelines. On the 32-atom, 740-edge
SpinConv batch in FP32, the FFT alone reduced single-thread CPU training
from 3752 to 1942 ms and V100 training from 116.81 to 40.03 ms.
The estimated workspace was 197 MiB. The run allowed 512 MiB and the
V100 training peak increased by about 20 MiB. The default 32 MiB limit
rejects this candidate. The smaller graph did not consistently benefit.

On AllScAIP with 960 atoms and 32 slots, an isolated FP64 projection
on V100 fell from 0.877 to 0.420 ms. The full energy and force step
fell only from 252.87 to 252.66 ms. Calibration rejected DPA4C FP32
training on the 64- and 256-atom probes because the elementwise gradient
error exceeded the configured limit. Keep these rewrites in the
measured search and validate them on the intended workload.

Spherical and Cartesian receiver moments
----------------------------------------

``mp.ops.moments.outer_sum`` multiplies two row vectors on each edge
and sums the flattened outer products by receiver. Three rules choose
the factors from different typed programs.

* A single even scalar irrep times one copy of each harmonic has one
  path per requested degree. The component normalization cancels the
  scalar Clebsch–Gordan coefficient. ``scalar_tp_sum`` reads the path
  weights in sorted output order, including for nonconsecutive degrees.
  Higher-degree inputs keep the general tensor product.
* ``weighted_channels_sum`` instead reads the channel-major layout of
  ``WeightedSphericalChannels``. Each component slice is reduced before
  assembling the direct sum. Both rules require a private edge product.
* ``density_sum`` builds the radial and Cartesian factors separately by
  degree. The gate multiplies chemical channels before the outer product.
  Combine the reduced shells along the angular axis to preserve the
  radial-major layout. A shared raw product remains live if a consumer
  still reads it. A second candidate, ``gate_before_density``, retains a
  single scatter over the entire gated density.

The workspace estimates include the extra reduced terms and the new
edge factors. CUDA measurements also record peak allocations during
training. For CACE water with 64 atoms and 1,610 directed edges, splitting
both scatters reduced the measured peak from 58.1 to 39.9 MiB on a
V100 and increased median step time by 25%. Moving the gate alone used
53.4 MiB and increased step time by 2%. The time-based policy kept the
original graph. The smaller MACE timing gains also varied on repeat.
All these choices remain opt-in through algebraic search.

``indexed_contraction`` is independent of the receiver moments. The
second input must be the fixed one-hot ``attributes`` port. A learned
mixture of the same width still needs dense contraction. Replay shares
the original modules, and a hook on any block disables graph substitution.
See :file:`test/recipes/test_recipe_body_order.py` for forced replay checks and
:file:`test/recipes/test_recipe_periodic_moments.py` for the stress checks.

``degree_modulate_sum`` reuses the same receiver reduction as
``scalar_tp_sum`` with a view of the channel-major radial weights.
``dyad_sum`` factors a direction tensor of rank ``a+b`` into two
powers of the same unit vector. Contracting the rank-``a`` source first
leaves a scalar per channel for the radial gate. The rank-``b`` power
expands the result for reduction. This requires a dyad producer and
private contraction and product results. ``packed_moment_sum`` packs
the coefficient axes of sibling harmonics, applies one common gate and
splits the reduced tensor into the original typed outputs. Both rewrites
are available for calibration with ``--algebra``.

``power_density`` reduces each projected shell immediately if its
only consumer takes the invariant norm. The separate
``symmetric_powers`` rule follows all users of the ordered powers.
It replaces a shell of size :math:`3^l` by
:math:`(l+1)(l+2)/2` monomials, multiplying each by the square root of
its permutation count. Component-wise linear operations preserve that
factor. The final square restores the original multiplicity. Returning
a packed intermediate, using an unsupported operation or combining
compressed and uncompressed tensors prevents the rewrite.

For the initialized EquiREANN recipe on 64 atoms and 1,958 directed
edges, replaying both rules on one Xeon thread reduced the median FP32
training step from 85.8 to 66.9 ms. A second run with 15 pairs measured
87.8 and 65.1 ms. On a V100 the same candidate used 44.1 MiB of peak
additional allocation, down from 62.3 MiB. The time-based policy
retained the original graph on that device. Recalibrate using the
actual weights, neighbor list and training objective before selecting
a variant.

``OrderLinear`` accepts a contraction per invocation. For real blocks
:math:`A,B` and inputs :math:`x,y`, the Gauss candidate forms
:math:`p=(A+B)x`, :math:`p-B(x+y)` and :math:`p+A(y-x)`. This saves
one real matrix product per nonzero order at the cost of extra sums.
Packed and separate products offer two further choices. The search
charges the workspace for all retained orders. Test both numerical
agreement and the measured cost of backpropagation through forces.

For expanded search, let :math:`G` count the enumerated graphs,
:math:`n` the combined timing pairs across the two rounds and :math:`w`
the strictly faster pairs. Reject a candidate when the one-sided
binomial tail for at least :math:`w` wins out of :math:`n` fair trials,
multiplied by :math:`G`, exceeds 0.05. Extend short confirmations enough
that winning all pairs could pass. This is a conservative screen for
timing noise. Shared host load can correlate trials, so an independent
replay is still important. The profile indexes records by graph ID and
then checks the target and workload under the matching rules above.
Duplicate measurements at a single shape still fail.

The edge count can be a runtime bound in a generated polynomial
row or a ``weighted_lift``. Test this by changing only the divisibility
of the count. Preserve specialization of the feature layout and of
the number of indexed centers. These can affect memory access widths.
A lower count of compiled kernels tells us about reuse. Measure first
use and steady-state time separately.

For a bilinear lift :math:`L(B,W)`, let :math:`G` denote the output
cotangent. A force loss differentiates the two gradients of
:math:`\langle G,L(B,W)\rangle`. Its mixed contribution to the
cotangent of :math:`G` is

.. math::

   \bar G = L(P,W) + L(B,Q),

where :math:`P,Q` are the cotangents of the basis and gate gradients.
The CUDA terminal backward writes this sum once with contraction
disabled. Check it on the **same operands** against the separate
products and addition. Also compare ordinary repeats of the full step.
Scatter into a shared atom can change the operands before they reach
the lift. Tests in :file:`test/compiler/test_weighted_lift.py` also
request a further derivative, a batched VJP and a missing term. A
compiler failure after the forward pass must preserve the derivatives
and mark the trial as declined.

A CUDA backward may run on a worker that has no access to the caller's
context variables. Even when the thread is unchanged, two forwards can
precede either backward. For a trial with a late guard, capture a
``BackendTrial`` in the forward and pass it along any differentiable
pullback. It refers to one selection record and optional counters.
Use ``trial.workspace(bytes)`` for a requirement that becomes known
during differentiation. Use ``trial.decline()`` before a late fallback.
Check that the original forward loses credit and that a second forward
or a nested trace remains unchanged.

For a single periodic system, ``mp.calibration`` treats positions, cell
and Cartesian image offsets as independent variables. Their three
virial contributions give the affine derivative, divided by the absolute
cell volume. A cell derivative that already includes motion of the
image vectors would count that contribution twice. A delayed kernel
selection in the Drude layer can inspect the actual periodic mesh before
making a decision. See ``test_periodic_mesh_policy.py`` for the SCF
failure, instrumentation and replay contracts.

``enerzyme calibrate`` can reserve geometries for the final
replay. ``fusion_cost.json`` records timings and rejected trials. On the
same 1,306 by 128 SchNet basis, grouping affine projections reduced a
one-thread CPU training step from 215.86 to 167.92 ms. The V100 step went
from 20.59 to 20.79 ms and the rule was rejected. For PENNe, small
polarization energies differed enough from native FP32 to fail the
default gate on the 545-atom frame. Using an explicit FP64 reference on
the same weights gave a maximum atomic polarization error of 2.89e-4 for
native FP32 and 1.66e-7 for the candidate. Check the seven-frame SCF
trace and force errors alongside the timings. The double-reference run
reused the earlier compiler cache.

.. _basis-recipe-plans:

Differentiate a radial projection on CPU
----------------------------------------

Suppose a lowered program reads the shared radial basis
:math:`X\in\mathbb R^{E\times D}` through an affine map with
:math:`W\in\mathbb R^{H\times D}` and bias :math:`b`. For upstream
derivative :math:`G`, exchange the free indices of a single contraction,

.. math::

   T(X,G,W)=\sum_{e,d,h} X_{ed} G_{eh} W_{hd},\qquad
   Y_{eh}=b_h+\partial_{G_{eh}}T.

The two matrix pullbacks and the optional bias pullback are

.. math::

   \bar X=GW,\qquad \bar W=(X^\top G)^\top,\qquad
   \bar b_h=\sum_e G_{eh}.

For a force loss, differentiating :math:`\bar X` with cotangent :math:`U`
gives :math:`UW^\top` for :math:`G` and :math:`(U^\top G)^\top` for
:math:`W`. The latter product contracts over many edges. Its operand
order can matter even if the forward times are identical.

* ``cpu_basis_layout`` makes the :math:`D\times H` right operand
  contiguous and leaves differentiation to PyTorch. In particular,
  calculating forces alone can skip unused weight gradients. Reserve
  :math:`\sum_i n_i D_i H_i` elements for the packed weights, where
  :math:`n_i` counts scheduled uses of site :math:`i`. Several packs can
  live until the same backward. The transpose is rebuilt from each live
  weight, including after an optimizer step.
* ``cpu_basis_linear`` chooses the product for the missing argument of
  :math:`T` at each derivative order. It saves only the original operands
  needed by those derivatives. If the first operand :math:`A` of a
  forward or weight product contains subnormals, a second option within
  this implementation is

  .. math::

     (A,B) \longmapsto (2^p A, 2^{-p}B),\qquad
     p=23\ \text{(FP32)},\quad p=52\ \text{(FP64)}.

  Each scalar product is unchanged in real arithmetic. Use the shift
  only on finite contiguous operands when the lift stays finite, its
  inverse restores the input bits and the shrunk entries are all zero
  or normal with no nonzero entry lost. Apply it inside a single
  unrecorded contraction. Differentiating through the scaled operands
  could overflow an intermediate derivative. Tensor fallbacks cover
  transformed derivatives. The extra scratch estimate in elements is
  :math:`ED+\max(ED,DH,EH)+2` per site. Omit :math:`EH` when no weight
  derivative is needed. Count the peak because the buffers are temporary.

Both candidates keep the stored weights and bias. The checks in
:file:`test/compiler/test_basis_linear.py` cover scaling at the exponent
boundaries, mixed derivatives, repeated weights and the workspace limit.
The packed layout checks the original weight version when computing
input gradients. Run a fresh forward after each optimizer step.

A declined projection can restart a complete step. Restoring the RNG
cannot undo a second update to running statistics or to spectral
normalization vectors. A replayable plan therefore excludes active
running statistics (including e3nn normalization), parametrizations
and unverified hooks. This matters even when the current energy is
unchanged. The next evaluation can read different buffers.

The scaling guard covers operand range. At extreme cancellation,
different reduction orders can still overflow even when the ordinary
path stays finite. Compare the full step with an ordinary repeat and a
wider reference. See :ref:`basis-recipe-calibration`.

.. _vector-recipe-plans:

Transport and projected inner products
--------------------------------------

Let :math:`e=(j\to i)` denote a directed edge, :math:`u_e\in\mathbb R^M`
its angular features and :math:`v_{jc}\in\mathbb R^M` the state of sender
:math:`j` in channel :math:`c`. Both transform by the same orthogonal
representation. Scalar gates :math:`a,b` may be views into a multihead
value projection. The transport sum is

.. math::

   y_{ic} = \sum_{e=(j\to i)}(a_{ec}u_e+b_{ec}v_{jc}).

The rule applies to the typed sum or its gather, multiply, add and
receiver reduction. A shared intermediate must still be available to
its other consumers. When the gates have matching head partitions the
kernel can read both with their original strides. It accumulates directly
into the receiver, avoiding an :math:`E\times M\times C` message.
With upstream :math:`g_{ic}=\partial L/\partial y_{ic}`, the pullback is

.. math::

   \bar a_{ec} &= u_e^\top g_{ic}, &
   \bar b_{ec} &= v_{jc}^\top g_{ic}, \\
   \bar u_e &= \sum_c a_{ec}g_{ic}, &
   \bar v_{jc} &= \sum_{e=(j\to i)} b_{ec}g_{ic}.

In the last sum :math:`j` is fixed. Repeated senders require accumulation
just as repeated receivers do in the forward pass. The direction derivative
must include **all channels**. A force loss differentiates the pullback,
including its dependence on :math:`g`. If a gate has no gradient request,
its partner may still contribute. An absent gradient must stay absent.

Let :math:`p,q,r,s` be the incoming derivatives of the loss with
respect to :math:`\bar v,\bar u,\bar a,\bar b`. The derivative with
respect to :math:`g` is a receiver sum once more,

.. math::

   \dot y_{ic} = \sum_{e=(j\to i)}
      (s_{ec} v_{jc} + r_{ec} u_e + a_{ec} q_e + b_{ec} p_{jc}).

The remaining derivatives reuse the first pullback with the partner
replaced by its probe, e.g. :math:`\sum_{e=(j\to i)}s_{ec} g_{ic}`
for :math:`v_{jc}`. A missing :math:`s` disconnects this derivative
and removes its term from :math:`\dot y` before loading :math:`v`.
A supplied tensor of zeros still requests a derivative.

For two angular features on an edge use :math:`P(u)=I-uu^\top`. The second
direction can be :math:`-u` because :math:`P(-u)=P(u)`. The row operation is

.. math::

   r_c = (P(u)x_c)^\top(P(u)y_c), \qquad
   P(u)^2 = I + (u^\top u-2)uu^\top .

Only a unit direction gives the usual orthogonal projection. With a
concatenated angular basis the norm may differ from one. Replacing
:math:`P^2` by :math:`P` would change the values and derivatives.
For a perturbation :math:`h` in the direction and :math:`p` in a feature,

.. math::

   D(P(u)x)[h,p] = P(u)p-h(u^\top x)-u(h^\top x).

Apply this formula on both sides of the inner product. This remains
defined for a zero direction. Rows are independent in this operation.
It needs no atomic update across edges.

To differentiate a force loss, write :math:`X_c=P x_c`,
:math:`Y_c=P y_c` and let :math:`p_c,q_c,h` be probes for
:math:`x_c,y_c,u` respectively. Dots denote directional derivatives
with those probes and :math:`g_c` is now the cotangent of :math:`r_c`.
The second pullback with respect to :math:`g_c` is

.. math::

   \dot r_c = \sum_k \left(\dot X_{kc}Y_{kc} + X_{kc}\dot Y_{kc}\right),
   \qquad \dot P = -hu^\top-uh^\top .

Add both contributions **before** summing the angular axis :math:`k`.
Two sums can overflow separately even when their terms cancel.
For the other outputs keep :math:`g` fixed and differentiate the first
pullback. With :math:`C(x,Y)=(u^\top x)Y+(u^\top Y)x`,

.. math::

   \dot{\bar x}_c &= g_c(\dot P Y_c+P\dot Y_c), \\
   \dot{\bar y}_c &= g_c(\dot P X_c+P\dot X_c), \\
   \dot{\bar u} &= -\sum_c g_c D\left(C(x_c,Y_c)+C(y_c,X_c)\right)[p,q,h].

These formulas use a single edge at a time. An ordinary force call needs
only the first pullback. Force training uses the mixed derivatives when
the selected graph and all live strides permit it. A further derivative
reconstructs the differentiable expression and cancels timing credit
for this trial.

:mod:`enerzyme.models.mp.recipe.vector_contractions` constructs the joint
plan and the two isolated plans from typed operations. The combined trial
has its own graph ID, workspace observations and force-loss checks.
For an executable example see :ref:`vector-recipe-calibration`.

A shared radial projection can precede these operations. For radial
features :math:`X\in\mathbb R^{E\times D}` and distinct maps
:math:`W_i\in\mathbb R^{H_i\times D}`, stack the weights and biases,

.. math::

   [Y_1,\ldots,Y_k] =
   X [W_1^\top,\ldots,W_k^\top] + [b_1,\ldots,b_k].

Repeated calls to the same site reuse the same slice. With element
size :math:`s`, reserve :math:`R=s\sum_i H_i(D+E+\mathbf 1_{b_i})`
bytes for the pack and outputs. At site :math:`j` with temporary
storage :math:`T_j`, require :math:`R+T_j\le B` for workspace limit
:math:`B`. Each backward uses the reservation from its own forward,
even if it runs on a different worker. A refused execution releases
its private cache before recomputing the reference. Whole-step CUDA
peaks also include activations outside this estimate.

Only a single unpadded radial group with all sites on the same edge
rows can enter this combination. A measured graph ID and both
confirmed endpoints are required for interpolation. Independent
records for the two parts cannot establish the cost of their
composition or replace a candidate in an older bounded search.

.. _sparse-execution-decisions:

Measure sparse kernels inside a force step
------------------------------------------

Two different mechanisms can save work on the same neighbor graph.
The first changes how often the compiler runs. The second changes what
a kernel reads or keeps live. Measure them separately, then time the
whole step with the original model and graph.

**Variable edge counts.** For FP32 gated vector transport with more
than one edge, the forward, reverse and tangent kernels take the edge
count as a runtime bound without specializing on its divisibility.
The last tile still masks rows past the end and the forward checks
both endpoints. Keep singleton and FP64 specialization. In one FP64
tangent control, removing the count specialization also changed the
width of generated loads. Changing node counts, strides, pointer
alignment or feature shapes can still create new binaries. See
:ref:`vector-recipe-calibration` for the whole-step comparison.

**Multi-head attention.** Let :math:`p=eH+h` index an edge and head
and let :math:`m` index components. A score and a weighted sum are

.. math::

   s_{eh} &= \sum_{m,d} Q_{i(e)mhd} K_{j(e)mhd},\\
   Y_{imhd} &= \sum_{e:i(e)=i} w_{eh} V_{j(e)mhd}.

For a tile of :math:`B` rows with :math:`H\mid B`, load and validate
:math:`B/H` endpoint pairs. Broadcast the endpoints across the
:math:`H` heads while preserving the reduction within each row. If a
tile splits a head group, compute :math:`e=\lfloor p/H\rfloor` per row.
Both paths check the padded final tile. The weight derivative is another
score, so a backward may execute both kinds of kernel.

**SO(2) transport.** For one endpoint write
:math:`Z_{erc}=X_{i(e)rc} G_{e,\ell(r),c}`, where :math:`\ell(r)` maps
each packed row to its degree. A rectangular rotation :math:`A_e` can
keep fewer local rows than input rows. The output and its tangent are

.. math::

   Y_e &= A_e Z_e,\\
   \dot Y_e &= \dot A_e Z_e + A_e \dot Z_e,\\
   \dot Z_{erc} &=
      \dot X_{i(e)rc}G_{e,\ell(r),c}+X_{i(e)rc}\dot G_{e,\ell(r),c}.

In a first layer the input embedding may have no coordinate tangent.
Its parameters can still receive gradients. The full mixed reverse
pass can need both primal and tangent tiles. For 9 to 16 input rows
and a multiple of 64 channels, inspect the compiled 64-column entry
when the rotation and gate tangents and all four outputs are needed.
On the tested CUDA toolchains, ``n_spills`` reports local storage in
32-bit words per thread. For the single-warp entry, use two consecutive
32-column products when :math:`32\,n_{\rm spills}\ge 2\cdot16\cdot64`.
Missing metadata leaves 64 columns. This is an empirical rule. Local
storage alone does not measure memory traffic. Keep just the most
recent decision with and without a node tangent, including the device,
dimensions and pointer alignment.

**Keep the channel reduction together.** For an incoming gradient
:math:`U_e`, hold the tangents fixed. The rotation contribution is

.. math::

   \frac{\partial \langle U_e,\dot Y_e\rangle}{\partial A_{e,kr}}
   = \sum_c U_{e,kc}\dot Z_{e,rc}.

Independent programs for the two halves can lose a residual even
when both products use FP32. In a 64-channel example, let one row
of :math:`\dot Z` be 8 and divide a row of :math:`U` into four
16-channel groups with values :math:`2,0,-2,2^{-20}`. The large terms
cancel. The remainder is :math:`16\cdot8\cdot2^{-20}=2^{-13}`.
The independent 32-column products returned zero on both V100
software stacks. One program now passes the running accumulator to
the second product and issues one atomic update per original
64-channel tile. This recovered the residual in all 16 controls,
including cases without a node tangent. Other sums, including
reductions across tiles, can still change with execution order.

The revised rule selected 94 of 192 fresh operator comparisons.
All 94 ran faster in paired CUDA graph replays. On two V100s, none
of eight full force-training configurations cleared the repeated-run
noise threshold across all four comparisons per configuration. Measure
a complete training step before attributing a speedup to this choice.

When a derivative has no raw storage
------------------------------------

A force-loss step differentiates a derivative. A successful forward launch
therefore covers only the first of several calls. For example, write the
trilinear channel coupling with receiver indices :math:`j(e)` as

.. math::

   Y_{eo}=\sum_{abc} C_{oabc} X_{ea} Z_{j(e)b} W_{ec},\qquad
   \bar Z_{ib}=\sum_{e:j(e)=i}\sum_{oac}
       C_{oabc} \bar Y_{eo} X_{ea} W_{ec}.

The second expression reuses the same columns with one argument exchanged
for :math:`\bar Y`. For shared :math:`W_c`, sum its gradient over edges too.
A batched or implicitly zero :math:`\bar Y` can reach the first or second
pullback even if all three inputs were ordinary dense tensors. Contiguous
strides alone do not establish that the kernel can read the tensor.

At each derivative boundary check both the saved inputs and incoming
cotangents. Resolve logical signs before a raw read. Use tensor operations
for storage-free probes, preserving the batch dimension, repeated indices
and absent derivatives. Channel products also preserve the direct or
pairwise addition order and report a declined kernel trial. The same
storage checks cover attention and rotation pullbacks and the short-range
repulsion, Gaussian projection and Drude paths. Check the complete
training call with the actual loss and any saved-tensor hooks in use.

Pullbacks of scaled Swish
-------------------------

With channel parameters :math:`a,b`, let
:math:`u=ax,\ s=\sigma(bx),\ r=1-s,\ y=us`.
For incoming cotangent :math:`g` set :math:`h=gu`. The pullback is

.. math::

   \bar x=(gs)a+(hrs)b,\qquad
   \bar a=\sum (gs)x,\qquad \bar b=\sum(hrs)x .

Each sum reduces just the broadcast axes. Keep :math:`hrs` in this
order. Forming :math:`x^2` first can overflow at a saturated input
and then multiply infinity by zero. Preserve the two rounded products
in :math:`\bar x` before adding them near a cancellation.

A force loss often supplies a cotangent :math:`t` only for
:math:`\bar x`. With :math:`p=(tb)rs,\ m=gp` and
:math:`z=((ta)g+(tb)h(1-2s))rs` the next pullback gives

.. math::

   \begin{aligned}
   D_g &= (ta)s + pu, & D_x &= ma + zb,\\
   D_a &= \sum t(gs) + \sum mx, & D_b &= \sum t(hrs) + \sum zx.
   \end{aligned}

Reduce the two contributions independently before adding. The incoming
:math:`g` can itself depend on :math:`x`. Return its derivative to the
outer graph. For probes of other outputs, batched cotangents or higher
derivatives, ``nn.guards.recompute_vjp`` rebuilds the ordinary formula
on separate views. This preserves independent arguments even when
they refer to the same tensor. Keep a missing partial derivative
absent so the optimizer can skip that parameter.

Use an explicit scope for eager CUDA, with the same model mode, frames,
precision and loss on both sides. A force head must see differentiable
positions. Compare all outputs and parameter gradients before timing.

.. code-block:: python

   from enerzyme.models.mp.nn.md_kernels import scaled_swish_kernels

   with scaled_swish_kernels() as calls:
       out = model({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
       if model.training:
           (out["E"].square().mean() + out["Fa"].square().mean()).backward()
   print(calls["executed"], calls["attempts"])

These counters track forward calls. The scope leaves fixed SiLU alone.
It respects a calculator's explicit kernel opt-out. Unsupported inputs
retain ordinary execution. A receiver tile restores the forward choice
when its backward recomputes the tile.

On V100, an initialized PhysNet recipe with 128-channel learned Swish
gave median frozen time ratios of 1.056 and 1.028 on PyTorch 2.13 and
2.5.1. Each ratio compares the same recipe with and without the scope
on a second pose across four molecules and both precisions. For the
published SpookyNet weights the corresponding ratios were 1.029 and
1.001. Training results were less consistent. Keep this scope opt-in
and include a repeated ordinary control. The separate calibration
experiment changed other recipe rewrites and could increase memory.

Profiling results and remaining work
------------------------------------

``layer_profile.json`` records eleven default models on both geometries.
On the 545-atom frame, the explicit D3 layer accounts for 90% of SchNet
and 76% of PhysNet force-training device work. The optimized shares fall
to 46% and 24%. The following measurements target the remaining work.

* PENNe spent about 73% of force-training device activity in Drude energy.
  The isolated CUDA implementation assigns one receiving site to a program
  for pair energy, field and mixed derivatives. Moving virtual sites
  triggers a fresh evaluation. The original SCF convergence check and
  retry strategy still apply. See ``drude.json`` for seven frames against
  a double-precision reference.
* Periodic Drude systems optionally differentiate the mesh interpolation
  analytically. With density :math:`\rho` and self-adjoint mesh operator
  :math:`G`, the derivative of :math:`\rho^T G\rho/2` with respect
  to the density is :math:`G\rho`. Interpolate that same potential
  with one spline derivative per grid axis, transform from
  fractional grid coordinates and subtract home interactions. Reuse the
  core deposition only during the detached SCF solve. Rebuild all sources
  for the mixed derivative, retaining the cell and core charge dependence.
  See ``periodic_mesh.json`` and ``test/physics/test_periodic_mesh_field.py``.
* For periodic point charges, ``use_fused_ewald`` keeps the lexicographic
  half of the symmetric integer box before applying the same spherical
  cutoff. The two nonzero opposite modes have conjugate structure
  factors, so double the retained contribution. Differentiate the
  reciprocal basis and volume at fixed integer membership. Reuse the
  sine and cosine in the phase JVP and VJP, and apply the receiver charge
  once after the real-space reduction. ``ewald_program.json`` measures the
  complete layer including membership selection. On a 512-atom V100
  case with two charge channels, the FP64 force and stress loss with
  mixed derivatives took 10.60 ms versus 17.03 ms and 332 versus 830
  MiB incremental peak. ``test/compiler/test_ewald_program.py`` covers skewed
  lattices, charged cells, multiple channels and a PhysNet pipeline.
* In SO3LR, TS-QDO accounted for 14% of force training. The joint program
  improves warm throughput but has a substantial compilation cost.
  ``layer_fusion.json`` includes a control that shares just the window.
* ``radial_projection.json`` separates trainable exponential Gaussians
  from grouped affine maps. The former saves memory even when PhysNet
  latency is unchanged. The latter is sensitive to graph size and device.
  For short graphs measure range separation, species lookup and readout
  together. Bessel limits at contact need checks through second order.
* ``head_score.json`` isolates two scalar branches in equivariant attention
  and the layout of frozen SO(2) projections. On 4,032 edges, retaining
  strided sign pairs lost time in FP64 inference. A contiguous pair folds
  both signs into the row dimension for one matrix multiplication. With
  the existing edge and grid options enabled, the V100 EquiformerV3
  energy and force median went from 78.94 to 33.47 ms in FP64. The FP32
  force-loss median went from 66.42 to 63.82 ms.
  When the complex weights are unpacked, the CUDA path now requires
  at least 1,024 rows and :math:`E\,I\,J\,s\ge 2^{30}`. Here :math:`E`
  is the number of pairs of rows, :math:`I,J` are the dimensions of
  the stored linear weight and :math:`s` is the element size in bytes.
  This counts the logical weight traffic of :math:`E` separate
  multiplications. It predicts neither a memory allocation nor the
  number of hardware reads. In 100 V100 comparisons, 70 kept the
  original layout. Of 30 changed cases, 23 beat the repeated-control
  variation in both orders. The remaining seven had medians
  0.4–0.9% slower. Remeasure on a different target.
* ``focus_order.json`` compares a real block matrix acting on both signs
  with that contiguous implementation for frozen projections. DPA4
  batches the same operation across focus streams. With :math:`I` inputs,
  :math:`O` outputs per sign and :math:`E` edges, require a view of sign
  pairs and :math:`6IO \leq 2EO` for the additional packed storage.
  This bounds storage only. Against the prior FP64 EquiformerV3 path,
  frozen energy and forces ran at 1.016 times the speed on V100 and
  0.970 times on CPU. On a 64-atom V100 DPA4 run, the FP32 force-loss
  step went from 77.48 to 72.28 ms. The benchmark resamples the initial
  zero output mixing matrices to exercise the order maps.
* For DPA4, ``focus_transport.json`` compares the packed order baseline
  with radial and reduction changes individually and together. The
  radial mixer and attention bias read only the zero order. For the
  rank-one degree-channel mixer, apply the channel factor to source
  nodes before rotation. Combine each focus weight with its outer
  cutoff, reuse ``rotated_sum`` and apply the per-degree restoration
  factor once per receiver. Short CPU measurements and reduction-only
  CUDA measurements include small regressions.

Execution plans and shared kernels
----------------------------------

For :doc:`/user_guide/models/recipe`, the typed operations in
``mp/recipe/ir.py`` and ``v2.py`` represent channel widths, graph domains,
O(3) irreps and packed SO(3) and SO(2) coefficients. Add an operation
to the grammar, type inference, JSON Schema
and FX lowering together. Keep derived graph inputs in ``GraphRequires``.
Compare the explicit and optimized programs using the same state dict,
including parameter order and gradient participation. Run
``python -m pytest test/recipes/test_recipe.py test/recipes/test_recipe_attention.py`` for native parity, mixed
derivatives, symmetry, checkpoint and training tests.

The following components are also used by native presets.

* ``mp.equivariant.so2.program`` groups the retained orders once for
  cross-degree mixing. A single split makes the backward concatenate
  disjoint gradients. The shared Jd rotation changes coordinates near
  the two Euler poles before computing angles, then restores each degree.
  For a complex weight ``A + iB``, the real block matrix with rows
  ``[A, -B]`` and ``[B, A]`` computes both signs of an order in one
  matrix multiplication. It removes the four intermediate edge projections
  with the same arithmetic count. Weights are packed in the autograd
  graph on every call. Observed linear modules keep their regular calls.
* ``mp.equivariant.so2.radial`` fuses endpoint selection, compact degree
  gates and edge rotation. The compiler preserves the original gate's
  buffer name. For gathered node rows X, broadcast gates G and rotation
  A, the output is ``A @ (X * G)``. The pullback reduces gate gradients
  by degree and adds node gradients across repeated indices. The matrix
  gradient includes off-block entries even for block-diagonal inputs.
  The CUDA path needs at least 512 edges, 65,536 expanded scalars and
  at most 32 global coefficients, at most five gate rows and no more
  local than global coefficients. A rectangular 19 by 25 rotation can
  use this path without adding six zero rows to the local basis.
* ``mp.ops.attention`` handles multi-head dot products and weighted
  reductions, including the padded E2Former kernels. On unpadded CUDA
  graphs the two contractions implement each other's derivatives.
  ``mp.ops.rotated_sum`` combines per-head weights, the inverse matrix
  and receiver accumulation when both intermediate results are private.
  Rotation acts on coefficients and attention acts on channels. This
  permits either multiplication order. The fused reduction handles
  at least 768 edges, four heads of width 16, nine global coefficients
  and 3, 7 or 9 local coefficients. The fallback can commute weights
  through a full inverse and keeps weights local for truncated frames.
  Both edge fusions share a pullback. Take one edge after gathering its
  rows and broadcasting its degree gates or attention weights. Given
  :math:`Y=A(X\odot G)` and output cotangent :math:`D`, write
  :math:`U=A^\mathsf{T}D`. Then

  .. math::

     \bar X=U\odot G,\qquad \bar G=U\odot X,\qquad
     \bar A=D(X\odot G)^\mathsf{T}.

  Sum :math:`\bar X` into the corresponding node rows and
  :math:`\bar G` over the shared components. To differentiate a force
  loss, take a direction :math:`(x,g,a)` in those inputs. Differentiate
  the three formulas at fixed :math:`D` and propagate

  .. math::

     \bar D = a(X\odot G) + A(x\odot G + X\odot g).

  For example, a probe of :math:`\bar X` alone creates no direct path
  to :math:`X`. Returning a zero gradient for that path can make AdamW
  decay an otherwise unused parameter. Preserve an absent gradient and
  retain any dependence through :math:`D` or shared inputs. The bias of
  the degree-zero query/key contraction has the same property. Batched
  cotangents use tensor formulas even when the forward pass used CUDA.
  Keeping a graph for third derivatives also selects a differentiable
  second adjoint.
* ``mp.equivariant.rotation.wigner_cartesian`` contracts the two
  Clebsch–Gordan factors into fixed, nonpersistent buffers. It applies
  each degree's map to the outer product of the frame and the previous
  degree. The edge-frame projection preserves the JD choice of chart and
  azimuth near the poles. Use the raw polynomial on orthogonal matrices
  only. Its ambient derivatives differ from those of the Euler projection.
* ``mp.equivariant.s2.product`` multiplies two fields on a common grid.
  For fixed transforms :math:`A,B` to the grid and :math:`P` back to
  coefficients, the result and first pullback are

  .. math::

     Y=P((AX)\odot(BZ)),\qquad
     \bar X=A^\mathsf{T}((P^\mathsf{T}D)\odot(BZ)),\qquad
     \bar Z=B^\mathsf{T}((AX)\odot(P^\mathsf{T}D)).

  The same operation with transposed transforms gives each derivative.
  Wide grids accumulate up to 32 samples at a time. The fast path
  accepts eager FP32 tensors with at most 32 coefficients and 128 grid
  points, at least 65,536 input elements, fixed transforms and no grid
  dropout. For the checkpointed SwiGLU grid activation, ``use_fused_grid``
  permits this product to save the coefficients directly. When it cannot
  run, the original checkpoint policy still applies. Compare on the
  target device with the same checkpoint policy, precision and derivative
  order. Releasing a graph after inference is a separate memory choice.
* ``mp.ops.gated_vector`` transports node features and edge directions in
  the same angular basis. Its CUDA implementation accepts three or eight
  components and interleaved attention heads. For an admitted plan the
  first derivative can use CUDA even when building the force-loss graph.
  Further derivatives have a differentiable PyTorch path. Deterministic
  execution excludes the atomic sum. See :ref:`vector-recipe-plans`.
* ``mp.message.angular_tiles`` splits edge lists in frozen CUDA MD and
  recomputes each slice for coordinate gradients. QuinNet contributes
  partial sums at both endpoints. Geodite completes the full density
  normalization and node residuals before its second edge pass.
* ``mp.replay.EnergyForceReplay`` provides CUDA Graph recording and
  output ownership for E2Former-V3, HyFF and PENNe. Neighbor validity,
  SCF convergence and eager retries belong to each adapter.
  ``mp.basis.hermite`` shares uniform radial table construction between
  UMA and Tauri while preserving their specialized evaluators.

Measured results and reproduction commands live in
``test/fixtures/validation/``. The V100 runs used initialized weights
and PyTorch 2.13. These measurements check implementation behavior.
Physical accuracy requires trained weights and a separate validation set.

* ``recipe.json`` compares both execution plans on fixed synthetic graphs.
  With 512 atoms and 32 directed edges per atom, the FP32 hybrid recipe
  took 6.27 and 4.38 ms for energy and forces, respectively. The force-loss
  runs including parameter gradients took 16.48 and 13.66 ms.
* ``recipe_attention.json`` records the earlier plans before edge fusion and a
  comparison replacing the two attention sublayers of default EquiformerV3.
  On the 512-atom FP32 graph with 48 neighbors per atom, the full model
  energy and force time went from 122.87 to 106.00 ms. Force-loss time
  went from 265.71 to 212.52 ms with incremental peak memory decreasing
  from 9,327 to 5,697 MiB. The 128-atom model saw little timing change.
  ``attention_program.json`` records forced and automatic dispatch,
  including cases where the padded or ordinary PyTorch path was faster.
* ``edge_fusion.json`` isolates the newer rewrites with the earlier
  optimizations enabled in both models. The two compiled attention
  layers inside V3 reduced energy and force time from 107.00 to
  59.81 ms and force-loss time from 213.46 to 184.74 ms on the same
  512-atom graph shape. On 16 atoms, the edge rewrites alone gave
  essentially unchanged timings. Separate runs cover native V2 and
  V3 and three 545-atom HcgC frames with heterogeneous neighborhoods.
* ``radial_rotation.json`` and ``rotated_sum.json`` isolate setup and
  reduction with synthetic dense matrices. Use
  ``python -m scripts.benchmarks.operators.bench_radial_rotation --cycles 10`` and
  ``python -m scripts.benchmarks.operators.bench_rotated_sum``. For the optional low-degree
  rotation see ``cartesian_wigner.json``. The kernel speedups cover
  different portions of the forward and backward passes.
* ``equivariant_profile.json`` compares eleven initialized presets on a
  fixed 16-atom geometry. Reproduce with
  ``python -m scripts.benchmarks.compiler.profile_equivariant --out profile.json``.
  Percentages partition summed device activity by launch scope, including
  backward operations traced to their forward callers. Timings come
  from separate runs without the profiler. The decomposition covers
  that workload and revision. Reprofile for different graph sizes.
* ``so2_program.json`` isolates the order-wise linear, reordering and
  Wigner operations. The FP32 order-wise linear with mixed input and
  parameter gradients ran 1.32 to 1.33 times faster on V100.
* ``e2former_projection.json`` tests a change motivated by the large
  share of time in attention scoring. The invariant Q/K feature maps
  now perform their two channel projections in one matrix multiplication
  and preserve both parameter names. On the 16-atom example the default
  E2Former-V3 energy and force time decreased from 53.10 to 49.15 ms,
  with an additional 1.16 MiB of peak allocated memory.
  ``e2former_degree.json`` takes the packed projection as the baseline.
  For wide degree-two inputs the CPU path uses three matrix products
  without expanding weights. On CUDA the implementation keeps the batched
  product and fuses the three invariant contractions and their adjoints.
  On the 16-atom example the latter reduced force-loss time from
  164.59 to 158.87 ms.
* ``gated_vector.json`` isolates the shared reduction in three default
  presets. The 256-atom FP32 ASE step improved by factors of 1.03 for ET,
  1.31 for ViSNet and 1.13 for FreeCG. The small-system ET sweep motivates
  the separate 3 MiB threshold for multi-head FP32 gates.
* ``md_angular_tiles.json`` compares with revision ``e623e74``. The
  545-atom FP32 ASE energy and force speedups were 2.04 for QuinNet and
  1.32 for Geodite. At 5,999 atoms both previously exhausted 32 GiB.
  Peak allocated memory was 12.40 and 5.48 GiB respectively in FP32
  and 23.04 and 10.05 GiB in FP64. Both benchmarks use the seven-frame
  geometries in ``hcg_md_frames.npz``.
* ``gemnet_quad_counts.json`` counts 4,923,449,686 valid quadruplets on the
  5,999-atom nonperiodic graph with 5 Å and 10 Å cutoffs. Seven explicit
  int64 arrays would take 256.78 GiB. The tiled path avoids this allocation.
  The unsigned dihedral sine can still have full matrix rank, as shown by
  ``test/models/test_gemnet_quad_counts.py``. A rank-two factorization of the
  cosine term alone cannot remove the full pair dependence.
