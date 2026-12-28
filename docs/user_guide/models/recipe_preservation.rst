Check whether an optimization preserves the program
====================================================

A symmetry check answers how a field transforms. A rewrite check answers
whether two typed blocks compute the same function. Keep both results.
For example, an exact fusion of a finite spherical grid calculation
preserves any quadrature error already present in the source.

Check a static plan
-------------------

Run the following in the repository root.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe example/compiler/attention_so2.yaml \
       --require-rewrites

The JSON report has scope ``recipe_ir``. Each block lists the identities
used in ``steps``. In this example look for ``sparse_head_dot``,
``gather_degree_rotate`` and ``rotated_sum``. Inspect the named inputs,
head count, frame layout and endpoint order. A block with an empty list
and ``status: certified`` kept its instructions unchanged.

Use ``--verify-rewrites`` for an exploratory report. Use
``--require-rewrites`` in CI to fail if any block has status ``unknown``.
The latter includes unsupported laws, missing plans and mismatched
operands. A missing proof alone does not demonstrate a numerical error.

To require both properties on an assembled force field, run

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_tucip.yaml \
       --model-symmetry --require-symmetry 'E(3)' --require-symmetry permutation \
       --require-rewrites

Here ``outputs`` covers the energy and force paths in :doc:`recipe_symmetry`.
The ``preservation`` object checks the saved blocks and any installed
static layer plan. The same check runs in ``assess`` and in ``certify``
with ``--verify-rewrites``. When ``source_transfer`` is true, the
model checks also cover the static moves in ``layer_transfers`` under
their runtime guards. A measured policy needs separate evidence.

The static blocks may pass even when an installed policy can choose
different code. In that case the plan remains unverified. For a
nonfinite training gradient, ``assess`` can still point to an
unsmoothed norm or axial projection in the source. When
``branch_risk_scope`` is ``source only``, use the site to reproduce
the failure on the selected graph. It does not establish that the
failing execution reached that exact operation.
For a built recipe named ``model``, the equivalent Python checks are

.. code-block:: python

   from enerzyme.models.mp.recipe import (
       analyze_symmetry, require_rewrites, require_symmetry,
   )

   checked = analyze_symmetry(model, verify_rewrites=True)
   require_symmetry(checked, "E(3)", "permutation")
   report = checked["preservation"]
   require_rewrites(report)
   for name, block in report["blocks"].items():
       for step in block["steps"]:
           print(name, step["law"], step["inputs"], step["outputs"])

For a named model with ``block_backend: recipe``, the report can also
have scope ``bound_recipe_ir``. Inspect the actual target recorded at
lowering, together with its registered owner and borrowed parameter paths.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import analyze_rewrites, require_rewrites

   model = build_model("efa", build_params={"block_backend": "recipe"}, verbose=0)
   proof = analyze_rewrites(model)
   require_rewrites(proof)
   for name, region in proof["blocks"].items():
       print(name, region["owner"], region["attribute"], region["status"])

The entry point reconstructs the typed source at each registered boundary,
including native inputs and supplied taps. It checks each region against
the saved target. The ``fx`` entry gives the input order, auxiliary slots,
return names and node count. For inline blocks it also describes the
optional radial subgraph. The checker regenerates the calls with the live
owners, compares the ordered operands and outputs of the live FX graph,
and compares the generated forward code. This catches both an edited
graph awaiting recompilation and stale executable code after an edit
has been undone.

For a repeated block, write its state update as
:math:`s_{t+1}=D(s_t,b,R(b))`. Reusing :math:`R(b)` requires fixed edge
data :math:`b` over all calls. Every operation in the radial part reads
fixed inputs or earlier radial values. Its returned tuple must contain
exactly the values consumed by the dynamic part or exported by the
original block, in definition order. The checker compares that tuple,
its positions after the state and fixed inputs, and the block cache key.
The cache lives for one forward call and preserves the gradient graph.

Check a proposed layer plan
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following check also covers declared transfers before and after the
Core. It can be run before installing an execution policy.

.. code-block:: python

   from enerzyme.models.mp.fusion import plan_layers

   layers = plan_layers(model)
   proof = analyze_rewrites(model, layers=layers)
   require_rewrites(proof)
   print(proof["layer_transfers"])

Each entry has a specific interpretation.

* ``window`` identifies a distance and its last matching cutoff value.
  A consumer of :math:`w(r;r_{\rm on},r_{\rm cut})` must use the same
  transition, interval and edge set. Recomputing a new distance or
  overwriting its window invalidates reuse.
* ``projections`` records row slices for grouped affine maps. The
  ``prefix`` case moves the first embedding map across the final
  pre-Core projection. Both read the same field and each tail resumes
  with its own slice. In DPA4 this keeps the two nonlinear tails separate.
* ``pairs`` records which two physical laws use the same directed rows.
  For independent energies :math:`U,V` and output cotangents
  :math:`a,b` the shared reverse pass computes
  :math:`(DU)^\top a+(DV)^\top b`. A stage in between must neither
  provide an input for the later law nor observe its output early.
  If the CPU path removes rows, only the common zero tail
  :math:`r\ge\max(r_U,r_V)` can be deleted. Derivative statements hold
  on an open branch away from switching surfaces.

The result is conditional on the executor's input, effect and device
guards. The audit covers the registered moves, with the proposed
groups checked separately from which ones a timing policy selects.

How native inputs replace expressions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a region with a declared boundary, the planner proposes an
intermediate block :math:`M`. The checker verifies the rewrite from the
source to :math:`M`, checks the substitutions below against the live
modules, then compares the substituted block to the recorded target.
All three checks must succeed. The names in the report describe which
identities were used.

* **buffer_scale** checks a positive, fixed scalar :math:`s` against
  the literal in the source. The caller supplies :math:`s` for
  :math:`sx` and :math:`1/s` for :math:`x/s`. Changing the embedding buffer
  requires a new proof.
* **dense_activation** identifies :math:`\sigma(Wx+b)` with the call to
  its original dense module. The affine result must have a single
  consumer. The checker inspects the weights, bias, activation and hooks.
* **cached_dyad** replaces :math:`\hat r^{\otimes k}` by the corresponding
  embedding output. Both sides use the same zero-vector convention.
  Ranks must be consecutive and the flattened Cartesian axes retain
  their order in the :math:`3^k` rows of each edge.
* **smooth_direction** checks the provider and the mapped displacement
  for :math:`r/\sqrt{r^\top r+\epsilon^2}`. The guard must agree exactly.
  Other consumers of the raw vector would invalidate the substitution.
* **packed_gram** takes the upper triangle of :math:`G=X^\top X` in
  row order, storing :math:`G_{ii}` and :math:`\sqrt 2\,G_{ij}` for
  :math:`i<j`. The degree offsets, column indices and off-diagonal mask
  are checked against the live tables.
* **unused_views** records removal of unread split selections,
  transposes and unflatten operations before saving the executable graph.
  No value reaching the returned tuple may be removed.

Check the proof obligations
----------------------------

Let :math:`P` be a type-checked source block and :math:`P'` the target.
For all admissible inputs :math:`x`, graph data :math:`G` and parameter
bindings :math:`\theta`, the obligation is

.. math::

   \mathopen{[\![}P'\mathclose{]\!]}_\theta(x,G)
       = \mathopen{[\![}P\mathclose{]\!]}_\theta(x,G).

The equality covers the entire tuple of returned states. Induction over
the schedule gives equality at every tap, including repeated calls to a
shared block. The same differentiable readout then gives equal energy,
true forces and mixed derivatives wherever the equality holds on an open
neighborhood and the required derivatives exist. When a program uses
detached inputs or a custom backward, equality of the reverse programs
is a separate obligation.

Read ``reverse.frozen`` to locate the tracked stops, including segment
maxima and the interpolation supplied to a spin convolution. Write the
two blocks as :math:`H(x,m)` and :math:`H'(x,m)` with the stopped input
:math:`m` independent. The checker requires the same stopped operands and
options in the same order. An identity for every admissible :math:`(x,m)`
then implies :math:`\partial_x H=\partial_x H'` on a smooth branch.
Both implementations substitute the same :math:`m(x)` after taking the
partial derivative. Whether that derivative equals the total derivative
of the energy remains a separate question for :ref:`model-symmetry`.

* ``verify_rewrite(source, target)`` starts from a trusted ``Program``
  returned by ``check_recipe``. It checks the ports, binding table,
  fixed inputs, cutoff, frame convention, definition order and returns.
* The checker walks target instructions backwards. Each changed
  instruction must account for the original operands and every absorbed
  producer. Other uses and return bindings can prevent absorption.
  An optimizer may supply intermediate graphs. Each link must pass
  independently and the final graph must match the proposed target.
* ``analyze_rewrites`` also compares the block indices, schedule and
  serialized static programs with the built recipe. Rewrite names alone
  supply no evidence. The proof assumes the recorded parameter bindings
  and the semantics of each primitive.

Three examples illustrate why comparing shapes alone is insufficient.

Sparse attention
^^^^^^^^^^^^^^^^^^^^^

For receiver :math:`r(e)`, sender :math:`s(e)` and head :math:`h` the
fused dot and reduction implement

.. math::

   \ell_{eh}=\sum_d q_{r(e)hd}k_{s(e)hd},\qquad
   y_{ihd}=\sum_{e:r(e)=i} a_{eh}v_{s(e)hd}.

The dot factors may commute. Sending the wrong node feature into the
receiver slot changes the function even if every width matches. Each
repeated edge occurs with its original multiplicity. The definition of
the normalized weights :math:`a` remains in the graph. For a ``contract``
specialization the checker compares the named factors with their index
strings, the free indices and the partition into heads.

If an operand is gathered from the same endpoint used by the reduction,
bilinearity also gives

.. math::

   \sum_{e:r(e)=i} C(x_{r(e)},z_e)
      = C\left(x_i,\sum_{e:r(e)=i}z_e\right).

The check records which argument is constant and which segment is summed.
A sender gather in a receiver reduction lacks this premise.

Rotated reduction
^^^^^^^^^^^^^^^^^^^^^

Write :math:`L_e=D(F_e)^\top P^\top S` for the lift from the retained
orders in the edge frame. It may be rectangular. A scalar gate for each
head acts independently of the coefficient indices :math:`a,b`, hence

.. math::

   y_{iahd}
    =\sum_{e:r(e)=i}\sum_b (L_e)_{ab}(w_{eh}z_{ebhd})
    =\sum_{e:r(e)=i}w_{eh}\sum_b(L_e)_{ab}z_{ebhd}.

The lift remains inside the edge sum. Moving it outside would require
a common map on all incident edges. The checker also preserves the
reduction convention and refuses to drop an initial accumulator.

To move a projection through a frame, let :math:`U_\ell` act on
magnetic indices at degree :math:`\ell`, including any order selection.
An independent channel matrix :math:`W_\ell` satisfies

.. math::

   U_\ell(X_\ell W_\ell)=(U_\ell X_\ell)W_\ell.

The same argument works for a diagonal radial gate at each degree.
Bias is allowed only on the unchanged :math:`\ell=m=0` component.
Moving this map changes the layout of a private intermediate. The
checker follows its only use and verifies the retained coefficient count,
the new channel width and the original parameter owner.

Within a nonzero order, multiplying :math:`x+iy` by :math:`A+iB`
gives :math:`(Ax-By,Bx+Ay)`. The ``packed`` and ``separate`` variants
apply this real block matrix directly. The ``gauss`` variant forms

.. math::

   p=(A+B)x,\qquad
   p-B(x+y)=Ax-By,\qquad p+A(y-x)=Bx+Ay .

The checker requires the same inputs, weights and order-zero outputs.
The identity holds for real arithmetic. Cancellation in the three-product
form can still affect numerical accuracy.

Parallel projections
^^^^^^^^^^^^^^^^^^^^^

For projections sharing the same input, the output for branch :math:`j`
is the corresponding row slice of

.. math::

   \begin{bmatrix}W_1\\ \vdots\\ W_m\end{bmatrix}x+
   \begin{bmatrix}b_1\\ \vdots\\ b_m\end{bmatrix}.

A bias-free branch contributes a fixed zero bias. The proof checks the
parameter path for each branch and records its split width. Two matrices
of equal shape can belong to different trainable layers.

Projection after gathering rows
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let :math:`G_L,G_R` select node rows or act as the identity on local
columns. For the ordered concatenation ``gather_concat_projection`` uses

.. math::

   [W_L\; W_R]\begin{bmatrix}G_Lx\\G_Ry\end{bmatrix}+b
      =G_L(W_Lx)+G_R(W_Ry)+b.

The notation applies each matrix to the channel dimension. The two
weight views belong to the original projection. Its bias appears once.
The validator checks the split widths, endpoint of each gather, graph
identity for padded slots, ordered inputs and projection options.
Repeated rows pull back by summing their contributions.

For ``scaled_transport_sum`` a single scalar :math:`c` can move past
the sum

.. math::

   \sum_{e:\,i(e)=i} c(a_e d_e+b_e v_{j(e)})
   = c\sum_{e:\,i(e)=i}(a_e d_e+b_e v_{j(e)}).

The supplied direction :math:`d_e` can include frame damping. Replacing
it with a unit vector would change both the value and its derivative.
The validator checks the axis, sender, gate roles and exact scale literal.
The identity allows floating-point rounding to change.

Receiver sums and sparse couplings
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For receiver :math:`i`, channel :math:`c` and harmonic :math:`Y_{\ell m}`,
``weighted_channels_sum`` and ``degree_modulate_sum`` compute

.. math::

   u_{i,\ell cm}=\sum_{e:\,i(e)=i} w_{e,c,\ell} f_{e,c} Y_{e,\ell m}.

For the first law :math:`f=1` and the gate can be shared across degrees.
The other law uses sender features and channel-major radial gates.
Concatenating degree blocks commutes with this sum. Both laws require a
private lift feeding exactly the same reduction, with the same input
order and layout. The first also preserves the bound lift name.

For ``exchange_cg`` let :math:`A_{ijk}` and :math:`B_{jik}` be the
weighted forward and reverse coupling tables into one output slot.
With one repeated input the two contributions are

.. math::

   \sum_{ij} A_{ijk}x_{a,i}x_{b,j}+
   \sum_{ji} B_{jik}x_{b,j}x_{a,i}
   =\sum_{ij}(A_{ijk}+B_{jik})x_{a,i}x_{b,j}.

The reversed bank must be transposed. Different inputs can have
identical types, so the verifier checks the value names even when
``shared_cg`` absorbs the exchange. Sharing alone needs only the same
ordered pair. With :math:`z=\operatorname{vec}(x_a y_b^\top)`,
:math:`z^\top[C_1\;C_2]=[z^\top C_1\;z^\top C_2]` keeps both output
banks and their individual weights. Differentiation includes both
factors and both weights.

Weight slots and compressed moments
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let one angular path couple terms :math:`i,j` into term :math:`k`.
For input multiplicities :math:`u,v` and output multiplicity :math:`w`,

.. math::

   z_{wc} \mathrel{+}=
   \sum_{u,v,a,b} W_{uvw} C_{abc} x_{ua} y_{vb} .

In a channel-preserving path the third index of :math:`W` is identified
with the first, so the sum over :math:`u` disappears. A path consumes
:math:`UV` or :math:`UVW` consecutive weights for channel counts
:math:`U,V,W`. The checker reconstructs each interval from the typed
path list. It requires a bijection to the scheduled products, the same
angular tensor and exactly the original list of summands in every
output slot. A per-edge bank remains per edge. A scalar window may
multiply either operand before the row sum. A fixed one-hot attribute
selects a single species slice. A learned species mixture requires the
entire contraction. Pruning a slot requires absence of both contributing
paths and a scalar bias.

For a Cartesian power of degree :math:`d`, the monomial with exponents
:math:`a+b+c=d` occurs :math:`M=d!/(a!b!c!)` times in the ordered tensor.
Keeping one copy multiplied by :math:`\sqrt M` preserves inner products,

.. math::

   \sum_{j=1}^{3^d} x_j y_j =
   \sum_{a+b+c=d} (\sqrt M x_{abc})(\sqrt M y_{abc}).

This applies on the symmetric subspace. Each intermediate map must
preserve that subspace and commute with compression. The checker
follows all uses up to squared norms, rejecting a mixed layout or an
exported packed tensor. For a dyad the corresponding factorization is
:math:`T : r^{\otimes(p+q)}=(T:r^{\otimes p})r^{\otimes q}` for a
rank-:math:`p` tensor. Both factors must use the same displacement.

A shell-wise scalar :math:`g_{ed}` can enter the density product before
the receiver sum, giving
:math:`D_{id}=\sum_{e:r(e)=i} g_{ed}\,R_e\otimes Y_{ed}\otimes P_e`.
The ungated product may still have other readers. For two neighbor
banks :math:`X,Y` a common gather and weighted sum satisfies
:math:`A[X\;Y]=[AX\;AY]` only with the same neighbor map and head
partition. The two outputs retain their individual names and uses.

Cross-layer radial projections
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With the same edge rows :math:`B` at every reader, stacking affine
weights gives

.. math::

   Y_i = B W_i^\top + \mathbf 1 b_i^\top,\qquad
   [Y_1\;\cdots\;Y_k] = B [W_1^\top\;\cdots\;W_k^\top]
       + \mathbf 1 [b_1^\top\;\cdots\;b_k^\top].

For cotangents :math:`G_i` and live slots :math:`I`,

.. math::

   \bar B = \sum_{i\in I} G_i W_i,\qquad
   \bar W_i = G_i^\top B,\qquad \bar b_i = G_i^\top \mathbf 1
   \quad(i\in I).

Unused outputs leave their parameters disconnected. Optimizers can
treat an absent gradient differently from a tensor of zeros. The
checker matches each affine owner, field, cache lookup and contiguous
output slice. Native embedding readers that complete self pairs can
use the cache only while the basis still has its original rows.
A bare grouped candidate without the corresponding live model and
plan has status ``unknown``.

Inspect alternatives before benchmarking
----------------------------------------

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_tucip.yaml \
       --variants --algebra --verify-rewrites

In Python use ``explain_rewrites(model, algebra=True, verify=True)``.
Read ``preservation`` separately on each candidate. A recipe can have
an unchanged static plan and several nontrivial search alternatives.
The report does not select or time a candidate.

For a reproducible inventory of the built-in examples, run

.. code-block:: bash

   enerzyme audit rewrites --max-variants 128 > rewrites.csv

Use ``--family named schnet equiformer tece`` for a smaller audit.
A ``static`` row compares actual FX functions. A ``candidate`` row
checks the proposed algebraic rewrites, including any cross-layer
projection plan. The ``reverse`` column counts checked reverse
interfaces. The ``frozen`` column lists their stop types.
A true ``truncated`` flag means the search hit its configured limit.
To inspect a different traversal at the same limit, add
``--search-strategy breadth_first``. Compare ``graph_id`` within each
family and model, counting a repeated graph once. Even if two bounded
traversals emit identical sets, the frontier may still contain new
graphs. The count covers the emitted graphs only. The audit excludes wrappers,
the external XPaiNN implementation and the incomplete Modelhub example.

To inspect interactions that a candidate cap may miss, choose a depth
budget in the offline audit.

.. code-block:: bash

   enerzyme audit rewrites --family named --two-steps equiformer_v3 > pairs.csv

The search starts from the source and the greedy plan. A nonempty
greedy plan appears at depth zero. Each subsequent step calls the
breadth-first successor rule, which can apply a whole group in one
step. The audit retains one path per graph with its ``parent`` identifier
and newly applied ``edits``. The reference itself has no candidate row.
A nonempty ``open_witness`` identifies a distinct successor beyond
depth two. Its proof is outside this traversal. An empty field means
these breadth-first successors were exhausted. Coordinated coverage
probes are separate. The command has no candidate cap and leaves
production search limits unchanged.

Check the whole search space by block
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When a search reaches the candidate limit, you can still check
preservation across its entire family of rewrites.

.. code-block:: bash

   enerzyme audit rewrites --family named --block-closure 2048 equiformer_v3

.. code-block:: python

   from enerzyme.models.mp.recipe import analyze_search_space, require_rewrites

   proof = analyze_search_space(model, max_states_per_block=2048)
   require_rewrites(proof)
   print(proof["lower"], proof["upper"])

This is an offline proof on the current typed blocks and live projection
plan. For each block :math:`i` start with its source program and close
the set :math:`S_i` under each individual match, rebuilding def-use
information after the edit. Include every member of a grouped edit
separately. Track the complete typed state, including the ports of
eliminated values. Check every state directly against its source, including
frozen operands in the reverse pass. An unverified state or an unexplored
successor at the per-block limit gives ``unknown``.

**Why this covers the search.** A single match reads and writes just one
program. Edits on distinct blocks therefore commute when their selection
is independent. Greedy planning is a sequence of these edits. A grouped
successor rematches after each site, and a partial schedule selects a
prefix or a subset of these updates. By induction each resulting block
belongs to :math:`S_i`, including when a later rule becomes applicable
only after a previous change. The argument allows combinations that
grouping, liveness across a schedule or the tuning policy may never
select. It preserves every grouped candidate in the proof. The checker
verifies the optional radial projection against the reference and the
live layer plan separately, as in the individual candidate check.

Count distinct graph identities inside each block. Let :math:`s_i` count
all such identities, :math:`a_i` those reached using only independent
single-site edits, and :math:`p\in\{1,2\}` the number of projection
choices. For the uncapped rewrite relation, excluding the unchanged
reference, the count :math:`N` satisfies

.. math::

   p\prod_i a_i-1 \le N \le p\prod_i s_i-1.

The lower bound follows by concatenating the independent paths.
Only report an upper bound once the local sets are closed. Equal
bounds give an exact graph count. For the named EquiformerV3 example
the two blocks have 576 identities each, yielding 331,775 alternatives
from 1,152 local checks. This proof covers the algebra and the
fixed-branch reverse program. A deployed graph still needs its own
lowering, numerical and performance checks.

Count synchronized alternatives
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When the two bounds differ, request the number of distinct graphs reachable
by legal paths in the current catalog.

.. code-block:: bash

   enerzyme audit rewrites --block-closure 2048 --count-reachable

.. code-block:: python

   proof = analyze_search_space(model, count_reachable=True)
   print(proof["reachable"])  # inspect status before reading graphs

An ordinary single-site change in one block leaves every other block
available. Closing these changes independently gives a Cartesian product
of typed states. A synchronized rule acts on each coordinate of that
product in production match order. For a prefix schedule, first partition
each coordinate by whether the rule would change the block. Within a
partition the list of changed blocks is fixed, so the first half can
be updated exactly. Retain the previously used split rules and handle
competing contraction orders separately at the two allowed endpoints.
The radial projection flag forms another coordinate.

These operations preserve every legal path by induction. Conversely each
element of an image has a predecessor in its input product and a legal
sequence of edits. Identity images add no graphs. Include coverage probes
as individual points, without inventing successors for those probes.
Project each coordinate onto graph identities only at counting time.
For overlapping products :math:`B_j=H_j\times T_j`, partition by the
first coordinate and recurse on the distinct tails

.. math::

   \left|\bigcup_j B_j\right|
   =\sum_{h\in\bigcup_j H_j}\left|\bigcup_{j:h\in H_j}T_j\right|.

Subtract the untouched reference once. For example the inline MatterSim
recipe has 143 reachable alternatives between its bounds of 71 and 575.
Counts describe the path relation before traversal prunes repeated graph
identities. A bounded search can emit fewer candidates. The production
search budget is unchanged. Failed proofs, unhandled rule combinations
and exhausted state or prefix budgets give an unknown count and a nonzero
audit exit code. A separate successful block proof remains valid.

For a reproducible comparison, run the command above and the search
with ``--max-variants 128`` on the same installation. Compare rows by
``family`` and ``model``. The snapshot below includes the named,
inline and standalone programs supplied with the package.

.. csv-table::
   :header: "Family", "Programs", "Block states", "Candidates visited", "At cap", "Reachable alternatives"

   Named,64,3066,2809,13,597396
   Inline,67,4218,2941,9,2731964
   Standalone,30,1376,422,1,869
   Total,161,8660,6172,23,3330229

The third column counts typed states across 529 blocks. All passed
the local algebra and reverse checks. The bounded traversal checked
the 161 static plans and 6,172 individual alternatives. On 138
programs the candidate counts matched the exact counts. The other
23 each emitted 128 alternatives and reported truncation.
For example, the named EquiformerV3 has 331,775 reachable alternatives.
The final column counts distinct graph identities within each program
and sums those counts across programs. It measures the size of the
search space. Timing, target lowering and numerical checks still
require individual executions.

Check a rewrite with several consumers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Cloud pair compaction provides a useful example of a proof involving
several consumers. For squared separation :math:`d_e^2`, softening
radius :math:`r_0` and cutoff :math:`R`, the window argument is

.. math::

   x_e=\frac{\sqrt{d_e^2+r_0^2}-r_0}{\sqrt{R^2+r_0^2}-r_0}.

The implementation removes only pairs with :math:`d_e\ge R+10^{-4}`.
Their C3 window :math:`c(x_e)` vanishes in a neighborhood. With finite
logit :math:`\ell` on the fixed support and a positive on-site anchor
:math:`A_{ih}`, attention uses

.. math::

   n_{eh}=c(x_e)\exp(\ell_{eh}),\qquad
   a_{eh}=\frac{n_{eh}}{A_{r(e)h}+\sum_{f:r(f)=r(e)} n_{fh}}.

Removing zero numerators preserves the denominator, even for a receiver
with no contributing neighbors. The checker traces the zero factors into
every scalar, vector and quadrupole sum. Both memory increments must
vanish, and the restored rows must carry the original scalar and vector
memories forward. A later block may move the same pair back into range.
The rule requires the dropout-free pair contract.

Scope of the guarantee
-----------------------

These checks concern real arithmetic with identical external inputs,
faithful primitives and unchanged bindings. Static validation replays
the emitter at registered interfaces. It trusts the implementation of
each elementary lowering, the native caller supplying each input, the
runtime, and fallback paths. Agreement with replay cannot detect a bug
shared by both copies of the emitter. Search reports concern the
proposed block IR and eligible projection groups. They make no claim
about an installed kernel, runtime cache contents, floating-point
reassociation or precision policies. Compare forwards and derivatives using
:doc:`recipe_inspection` before relying on a particular backend.
