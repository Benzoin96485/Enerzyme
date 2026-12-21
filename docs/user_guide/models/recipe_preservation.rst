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
The separate ``preservation`` object covers the saved static block plan.
For a built recipe named ``model``, the equivalent Python checks are

.. code-block:: python

   from enerzyme.models.mp.recipe import (
       analyze_rewrites, analyze_symmetry, require_rewrites, require_symmetry,
   )

   require_symmetry(analyze_symmetry(model), "E(3)", "permutation")
   report = analyze_rewrites(model)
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
including native inputs and supplied taps. It checks every region against
the saved target. A claim about the entire execution still depends on
the adapter's specialization, transfers between regions, fallback paths
and faithful generation of executable code. Missing evidence or changed
bindings leave the check unresolved.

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
is a separate obligation. See :ref:`model-symmetry` for an example.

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
factors and both weights. Cross-layer radial projection grouping is
outside these four identities.

Inspect alternatives before benchmarking
----------------------------------------

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_tucip.yaml \
       --variants --algebra --verify-rewrites

In Python use ``explain_rewrites(model, algebra=True, verify=True)``.
Read ``preservation`` separately on each candidate. A recipe can have
an unchanged static plan and several nontrivial search alternatives.
The report does not select or time a candidate.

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
faithful primitives and unchanged bindings. Static validation requires
the source and saved target IR. Grouped layer alternatives and kernels
without a checked identity remain unresolved. The proof does not inspect
generated machine code, runtime caches, floating-point reassociation or
precision policies. Compare forwards and derivatives using
:doc:`recipe_inspection` before relying on a particular backend.
