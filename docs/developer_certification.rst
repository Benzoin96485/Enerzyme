Extend a certification rule
===========================

Start with :doc:`user_guide/models/recipe_certification` to run the
installed checks. This page follows one operator through the source
checker, the derivative contract and the rewrite verifier. It also
locates the two different numerical interpreters. Run the Python
examples in order in the same session.

One option changes the transformation law
-------------------------------------------

An ``irreps_norm`` instruction maps a complete polar vector copy to
a scalar. Both versions below return exactly the same port. Only the
first one is invariant under all rotations. The input ``moments`` is
a packed state, using the layout in :doc:`user_guide/models/recipe_irreps`.

.. code-block:: python

   from enerzyme.models.mp.recipe import analyze_symmetry, require_symmetry

   def length_program(shift):
       return {
           "schema": 2, "channels": 1, "num_rbf": 4, "cutoff": 5.0,
           "edge_convention": "receiver_i", "vectors": False,
           "state": {"moments": {"domain": "node", "irreps": "1x1o"}},
           "blocks": {"norm": {
               "ops": [["out", "irreps_norm", "moments", {
                   "component_shift": shift, "smoothing": 1e-5,
               }]],
               "returns": {"x": "out", "moments": "moments"},
           }},
           "schedule": ["norm"],
       }

   for shift in (0.0, 1e-12):
       report = analyze_symmetry(length_program(shift))
       node = report["values"]["0.norm.out"]
       print(shift, node["checks"])
       if shift == 0:
           require_symmetry(report, "E(3)", "permutation")
       else:
           print(node["issue"]["reason"])

The path ``0.norm.out`` identifies a call, block and result. In this
example the second call to ``analyze_symmetry`` reports ``violated``
for rotation and inversion at that path. Translation and permutation
remain certified. The local check considers **all** allowed vectors.
The extra state in this tiny program starts at zero and goes straight
through the block. Reaching the offending nonzero vectors in a real
model is a separate question.

Write :math:`s` for ``component_shift``, :math:`h` for the positive
smoothing radius and :math:`a` for an optional post-norm offset. For
a single vector copy the instruction computes

.. math::

   L_{s,h}(x) = \sqrt{\|x+s\mathbf 1\|^2+h^2}+a,\qquad
   (L_{s,h}(Qx)-a)^2-(L_{s,h}(x)-a)^2 =
   2s\,\mathbf 1^\mathsf{T}(Q-I)x .

A nonzero :math:`s` selects a direction. The scalar :math:`a` and
radial :math:`h` do not. Test layouts separately. With a single even
scalar the component shift is harmless for both actions. With a
pseudoscalar it can violate inversion even though rotations still act
trivially. The implementation checks degree and parity independently.

Why the derivative needs its own test
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Omit smoothing in a separate experiment. At zero the two length
values agree, yet for any positive shift,

.. math::

   \left.\nabla_x\big(L_{s,0}(x)-L_{s,0}(-x)\big)\right|_{x=0}
   =\frac{2\mathbf 1}{\sqrt{3}} .

.. code-block:: python

   import torch

   x = torch.zeros(3, dtype=torch.float64, requires_grad=True)
   def length(x):
       return torch.linalg.vector_norm(x + 1e-12)

   defect = length(x) - length(-x)
   slope, = torch.autograd.grad(defect, x)
   print(defect.item(), slope.norm().item())

The value is zero and the gradient norm is two up to rounding.
The same check on the lowered operator lives in
``test/recipes/test_recipe_contracts.py``. A small discrepancy at
the value level alone gives no bound on the error in the force. See
:doc:`user_guide/models/recipe_gradient` for smooth branches, discrete
choices and the distinction between a true gradient and a programmed
coordinate derivative.

.. _source-operator-contracts:

Register a source operator
--------------------------

Start in ``enerzyme/models/mp/recipe/contracts.py``. A contract selects
a symmetry lemma and an independently reviewed first-derivative rule.
The same spelling can have different contracts in different grammars.

.. code-block:: python

   from enerzyme.models.mp.recipe import contract_coverage, operator_contract

   print(operator_contract("irreps_norm").symmetry)          # copy_norm
   print(operator_contract("where_lt").predicate)           # 0
   print(operator_contract("contract").symmetry)             # contract
   print(operator_contract("contract", family="cloud").symmetry)  # cartesian
   print(contract_coverage())

The cloud language has a separate set of typed layouts. The ``layer``
family describes standard layer classes, and ``source`` covers the
synthetic input, head and selection nodes in a source trace. A lookup
returns a frozen description. A proof must still inspect the actual
options, layout, producer and module instance.

For a new instruction add a row to the appropriate family. The row for
``where_lt`` is ``add("scalar", "chain", "where_lt", predicate=0,
branches=("predicate",))``. Operand numbers are zero based. Use
``unreviewed`` for a missing pullback rule. A symmetry proof alone cannot
discharge it. Declare implicit inputs such as ``topology`` or ``direction``
when lowering reads a provider outside the explicit operand list.
Use ``layout="parameter"`` for a parameter factory that borrows a width
and ``layout="rows"`` for a constant that preserves the reference rows.

The check in ``test/certification/test_operator_contracts.py`` compares
each registry with its parser independently. The schema vocabulary must
also equal the union of the two grammars. Run ``enerzyme audit coverage``
to inspect ``recipes.operator_contracts`` in its JSON report. Counts refer
to registered spellings. The per-case audit below checks actual options.

.. _resolve-source-contract:

Resolve a contract for one call
-------------------------------

An instruction can have several independent hypotheses. For example,
let :math:`d` be a learned divisor and :math:`\mathcal E_b` the edge
list for this block call, after any local cutoff. With ``skip_empty``
enabled the computation is

.. math::

   y=\begin{cases}
       x & |\mathcal E_b|=0,\\
       x/d & |\mathcal E_b|>0.
   \end{cases}

The nonempty branch requires :math:`d\ne0`. A nonzero initializer
does not guarantee this after an optimizer step. Independently, a
change in edge count can switch between the two expressions. This
test uses the whole edge list of the call, even for a batch.

.. code-block:: python

   divide = operator_contract("divide")
   options = dict(value=2.0, trainable=True, skip_empty=True)
   call = divide.resolve(options)
   assert call.parameters == ("denominator",)
   assert call.domains == ("nonzero_parameter",)
   assert call.branches == ("empty_graph",)
   assert call.implicit == ("receiver_rows",)
   assert not divide.resolve(dict(options, skip_empty=False)).branches

Use a resolver when the checked literal, operand count or execution mode
changes which inputs are read. ``analyze_dependencies`` binds the result to
actual values. Read both ``domain_conditions`` and ``branch_conditions``.
The older ``condition`` field is present only for a single condition.
``row_guard`` identifies the operand whose row count selects a branch.
``edge_residual``, ``power_mix`` and ``shell_mix`` use the block receiver
list after routing. ``row_residual`` uses its explicit index operand,
which can represent a different graph. ``fragment_residual`` counts
atom-to-fragment edges. There can still be atoms assigned to fragments
after the last such edge disappears.

For ``dropout`` with ``skip_empty``, the two paths can differ in training
when :math:`p>0`. In evaluation and at :math:`p=0` both paths return the
input. A standalone source includes possible training effects.

Check the formula and its actual operands when adding a rule.

* ``divide_offset`` and ``distance_divide`` share :math:`x/(d+\epsilon)`.
  Both require :math:`d+\epsilon\ne0` since a scalar input can be signed.
* ``power_window`` computes :math:`\max(1-r/c,0)^p`. The ``radial_clip``
  record carries the inner radius :math:`c` even if the graph extends farther.
* ``normalize_receiver`` computes
  :math:`w_{ij}/\max(\sum_k w_{ik},\epsilon)`. Its ``receiver_floor``
  record identifies the weights, receiver indices and floor.

These records locate switching surfaces. Whether the two sides agree
in a particular composition requires a separate argument.

Trace a branch decision
-----------------------

A scalar comparison can respect rotations while switching between
different energies. Let :math:`s_i=\sum_j w(r_{ij})` with a positive
window inside the cutoff. Consider

.. math::

   y_i = s_i x_i + \begin{cases}
       x_i & -s_i < 0,\\
       -x_i & \text{otherwise}.
   \end{cases}

As the final neighbor leaves, the two limiting features are :math:`x_i`
and :math:`-x_i`. The selected branch has an ordinary coordinate
derivative on either open region. A subsequent readout can distinguish
the two limits.

.. code-block:: python

   from pathlib import Path
   from tempfile import TemporaryDirectory
   import yaml
   from enerzyme.certification import load_model
   from enerzyme.models.mp.recipe import analyze_dependencies, proof_obligations

   ops = [
       ["mass", "sum_receiver", "window"],
       ["test", "scale", "mass", -1.0],
       ["neg", "scale", "x", -1.0],
       ["chosen", "where_lt", "test", "x", "neg", 0.0],
       ["update", "mul", "mass", "x"],
       ["out", "add", "chosen", "update"],
   ]
   spec = dict(schema=2, channels=8, num_rbf=4, cutoff=5.0,
               edge_convention="receiver_i", vectors=False,
               blocks={"demo": dict(ops=ops, returns=["out"])}, schedule=["demo"])
   with TemporaryDirectory() as directory:
       path = Path(directory) / "model.yaml"
       path.write_text(yaml.safe_dump(spec))
       model = load_model(path, init_seed=9)

   report = analyze_symmetry(model)
   flow = analyze_dependencies(report, output="E")
   chosen = flow["0.demo.chosen"]
   print(chosen["data"])                # ['initial.x', '0.demo.neg']
   print(chosen["controls"])            # ['0.demo.test']
   print(chosen["activity"])            # fixed
   print(chosen["predicate_activity"])  # tracked
   for item in proof_obligations(report, output="E"):
       if item["kind"] == "predicate":
           print(item["predicate"], item["threshold"], item["trace"])

``activity`` tracks structural coordinate dependence along numerical
operands on the current branch. ``predicate_activity`` describes the
comparison operand. ``control_activity`` includes inherited decisions,
such as the construction of the edge list. For the one-step
``pair_response.yaml`` example the predicate is fixed for each atom pair
even though the selected radial values vary. A standalone Core can
report ``unknown`` when it lacks a producer. Use a built model to include
the actual embedding and readout.

``proof_obligations`` follows ``premises`` for symmetry. A composite
quadrature proof may bypass interior nodes. The derivative analysis
keeps the executed operands, including those interior nodes. Domain
requirements such as :math:`u+c>0` for
:math:`\operatorname{rsqrt\_offset}(u,c)=(u+c)^{-1/2}` carry the operand
and offset. A positive offset alone gives no lower bound on a signed
input. An assumed domain or branch condition states the scope of the
fixed-branch check. Matching across a boundary remains a separate question.

Compare limits on a live path
-----------------------------

``boundary_limits.py`` uses the same resolved ``OperatorContract``,
``analyze_dependencies`` and ``proof_obligations``. Follow numerical data
and decisions from the selected outputs, including each scheduled
call. A layout template can determine the shape of ``ones_like``
without contributing any numerical value. A row guard may read the
size of the entire edge list even when only one receiver loses its
last neighbor. Inspect both ``domain_conditions`` and
``branch_conditions``. A trainable divisor behind ``skip_empty`` has
both a domain requirement on nonempty calls and a matching condition
at zero rows.

Let :math:`t=R-r>0`. For factors admitting smooth one-sided expansions,
multiply by adding orders. A negative exponent needs a lower bound on
the base. For a simple affine zero :math:`a t` with :math:`a>0` the
leading power is known exactly. For instance,

.. math::

   (1-r/5)^2\left((5-r)^{-1/2}\right)^4
   =\frac{t^2}{25}t^{-2}=\frac1{25},\qquad
   p=2+4(-1/2)=0.

An absent edge contributes zero. Order zero above permits an energy
jump. Replacing the offset by 6 gives :math:`6-r\ge1` and restores
order two, sufficient through forces. A denominator merely nonzero
on the open branch cannot justify that bound. Unknown bounds remain
open. Summing orders presupposes controlled derivatives of the factors.

For a power :math:`b^a`, check the domain of the shifted operand
:math:`b` separately from its growth. When :math:`|b|=\Theta(t^p)`
and :math:`D^k b=O(t^{p-k})` for :math:`k=1,2`, the chain rule gives
:math:`D^k(b^a)=O(t^{ap-k})`. A positive lower bound can establish
the square root's domain even while the result diverges. For example,

.. math::

   \frac{t^2}{25}\sqrt{1+t^{-4}}
   =\frac{\sqrt{1+t^4}}{25}\longrightarrow\frac{1}{25}.

The root transfers order :math:`-4` to :math:`-2`. If a contraction
could cancel the leading term, the lower bound needed for this
derivative estimate may be lost. The analysis leaves that case open.

For a comparison on :math:`s=\sum_j w_{ij}`, compare the selected
values on the two sides. With a quadratic window and the last neighbor
leaving, :math:`s=O(t^2)`. The arms :math:`x+sx` and :math:`x` agree
through order one. Replacing the second arm by :math:`-x+sx` permits
a jump :math:`2x`. A downstream multiplier that vanishes on this same
surface can restore agreement. Products propagate differences by
telescoping, using the bound on the other factors. A sufficient
order for matching through derivative :math:`k` is :math:`p>k`.
Each later predicate has its own obligation.

Track the row of the comparison as well as its order. Suppose
:math:`s_i=\sum_j w_3(r_{ij})` and :math:`h_i` switches sign at
:math:`s_i=0`. Compare two placements of the gate.

.. math::

   s_i\sum_j w_5(r_{ij})h_j,\qquad
   \sum_j w_5(r_{ij})s_j h_j .

The first can jump when :math:`s_j` vanishes while :math:`s_i>0`.
In the second, the sender gate attenuates the difference before
mixing. The operator contract's ``row_map`` describes each gather,
reversal, segment and reduction. ``boundary_rows.py`` follows each
route back to the predicate. A sum over receiver segments preserves
the receiver identity and can mix different senders. Credit a
vanishing gate only along a proved matching route.

General cancellations, intersections of switching surfaces and
arbitrary external code may still require manual analysis.

Follow the implementation
--------------------------

Paths in this section start at ``enerzyme/models/mp/recipe/`` unless
stated otherwise.

1. **Specify the input.** The instruction grammar lives in
   ``enerzyme/config/recipes/recipe.schema.json``. ``ir.check_recipe``
   checks dimensions, row domains, schedules and bindings before
   allocating parameters. For this example ``moments.py`` checks
   the packed layout and the literal options, then lowers the map.
   Keep the check next to the operation's actual parameter sharing,
   dtype conversions and normalization order.
2. **State the identity.** Register the local contract in ``contracts.py``.
   In ``symmetry.py`` a rule records the
   explanation, assumptions and applicable actions. Check option
   values and layouts in ``_local`` or the relevant representation
   helper. A missing proof stays ``unknown``. Give a concrete
   witness for a violated identity. For composite rules, record the
   external premises and keep the interior nodes available for
   inspection. ``_record`` stores provenance. ``_checks`` combines
   each action with its premises.
3. **Check the executed model.** ``model_symmetry.py`` connects
   embedding, Core, readout and physics layers. Named bindings and
   special tensor layouts have additional checks. For example,
   ``packed_symmetry.py`` compares the live normalization parameters
   with the source literal. A model adapter must check the actual
   operation, including the path from the final energy to coordinates.
4. **Review the reverse path.** ``dependencies.py`` tracks which operands
   can affect each output. ``derivatives.py`` checks their pullbacks. Check detach
   operations, maxima, masks and shared state. Test both a smooth
   branch and a branch boundary if one exists. Specify assumptions
   for training randomness separately from evaluation.

The high-level ``enerzyme.certify`` report keeps the individual
action statuses. A failed local premise can leave the observable
``undetermined``. To see why, compare the zero initial state above
with an input in which a preceding operation fills ``moments``.

Check the verifier with a bad edit
-----------------------------------

The following example uses the internal typed program to test an
optimizer change. Each block is valid on its own. Only the unchanged
pair is covered by the identity rewrite.

.. code-block:: python

   from enerzyme.models.mp.recipe.ir import check_recipe
   from enerzyme.models.mp.recipe.preservation import verify_rewrite

   def block(shift):
       state, programs = check_recipe(length_program(shift))
       return programs["norm"]

   source = block(0.0)
   print(verify_rewrite(source, block(0.0))["status"])
   print(verify_rewrite(source, block(1e-12))["status"])

The expected results are ``certified`` and ``unknown``. An unrecognized
edit has no equivalence certificate. A local symmetry violation and
an unproved rewrite answer different questions. Two programs can both
be equivariant and disagree on every nonzero input.

For a new optimization, check the source and target graphs in
``preservation.py`` and its representation or lowering helpers. Record
the algebraic identity, what consumes each intermediate, which parameter
owners are shared and where the derivative is defined. Include a
negative test that changes a literal, operand, consumer or parameter
binding without changing the proposed optimization name. See
:doc:`user_guide/models/recipe_optimization`.

Decide which numerical question to support
-------------------------------------------

* **All poses of a fixed graph.** ``rotation_bounds.py`` lowers
  supported regions to error transfers. An interior value used
  elsewhere must stay visible. The interval interpreter in
  ``enerzyme/certification/_orbit/`` propagates the value and its
  coordinate tangent. Retain shared perturbations where justified
  and enclose all dropped terms. Test a small analytic case, a
  verified witness and a case outside the supported domain.
  See :doc:`user_guide/models/recipe_grid_bounds`.
* **One executed pose.** ``roundoff/trace.py`` captures operations
  and checks replay. ``roundoff/transfer.py`` propagates signed
  errors with fixed saved operands. ``roundoff/joint.py`` also tracks
  changes from the forward pass. A new kernel needs an arithmetic
  model, a treatment of exceptional inputs and tests against the
  measured output. An unsupported operation must leave a diagnostic.
  See :doc:`user_guide/models/recipe_rounding_model`.
* **A distribution of poses.** ``rotation_risk.py`` tests one joint
  failure event. ``enerzyme/models/mp/rotation_precision.py`` screens,
  times and validates candidate implementations. Keep timing samples
  and pilot poses out of the final test. See
  :doc:`user_guide/models/recipe_rotation_selection`.

To add a public check, follow ``enerzyme/certification/api.py`` for
option validation and dispatch, ``report.py`` for the result, and
``frames.py`` and ``journal.py`` for multi-frame use. Exercise the
CLI, resumption, a non-applicable input and report serialization.
A source rule by itself does not provide a numerical error model.

.. _developer-distance-rule:

Compare a gap with a binary64 threshold
----------------------------------------

The reference-only conflict test and the candidate tests must agree
on which side of a threshold a pair lies. Subtraction alone can turn
a strict violation into equality. For example, subtracting
:math:`-2^{-60}` from 1 and rounding to nearest gives 1 in binary64.

After alignment, write the two stored vectors on a common scale as
:math:`x_i=a_i/2^e` and :math:`y_i=b_i/2^e` with integer numerators.
Then :math:`D^2=S/2^{2e}` where :math:`S=\sum_i(a_i-b_i)^2`. The
reference check compares this rational directly with
:math:`(r+2c)^2`. For a candidate, ``enerzyme/certification/_dyadic.py``
uses the exact squared sum to return the smallest binary64 value
:math:`D^+` at least as large as :math:`D`. For a binary64 threshold
:math:`t` this implies :math:`D^+>t\iff D>t`. Taking maxima over ensemble
members preserves the decision. Keep that comparison separate from
the numerical calculation of the binomial confidence limits.

For long rows the common-exponent values are split into signed
base-:math:`2^{20}` digits. Let :math:`A_{ji}` be the difference in
digit :math:`j` for component :math:`i` and :math:`w_j` its place value.
The sum of squares on the integer scale is

.. math::

   S = \sum_{j,k} w_j w_k (AA^\mathsf T)_{jk}.

Each digit difference is smaller than :math:`2^{21}` in magnitude.
Within a block of at most :math:`2^{16}` entries the magnitude of any
partial dot product is below :math:`2^{58}`. The implementation can
therefore evaluate the small matrix in signed 64-bit integers.
It combines blocks with Python integers and uses that same fallback
for a wide exponent spread. No inference or training kernel changes.
See ``test/certification/test_rotation_risk.py`` for the strict tie,
near-overflow, subnormal and multi-block tests.

Verify a contribution
-----------------------

Run the focused tests first. The inventory reports distinct instruction
signatures in the packaged programs. Add a small example for a new
combination of literals and port actions to make it visible there.

.. code-block:: bash

   python -m pytest -q test/recipes/test_recipe_contracts.py test/certification/test_operator_contracts.py
   python -m pytest -q test/certification/test_recipe_preservation.py
   enerzyme audit contracts --cases cases.csv > contracts.csv
   enerzyme audit rewrites --family named --max-variants 4 schnet

The ``contracts`` command writes two CSV tables. ``contracts.csv`` summarizes
each instruction. Each row of ``cases.csv`` includes a location and a
signature. Read the CSV columns first, then decode the JSON in
``signature`` and ``contracts``. Compare the norm above with uses of the
same instruction in the packaged programs.

.. code-block:: python

   import csv
   import json

   with open("cases.csv", newline="", encoding="utf-8") as stream:
       for case in csv.DictReader(stream):
           if case["operation"] != "irreps_norm":
               continue
           print(case["file"], case["location"])
           print(json.loads(case["signature"])["literal"])
           for output in json.loads(case["contracts"]):
               print(output["rotation"], output["inversion"])

Compare ``recipe_xpainn.yaml`` with ``recipes/moment_normalization.yaml``.
The former uses a component shift and reports two violations. The latter
certifies both actions. This inspects the packaged recipes without
loading the optional XPaiNN backbone.

For an operator with an existing upstream implementation, save the
smallest executable example, match weights and tensor conventions,
then test the same inputs there. See
:doc:`user_guide/models/recipe_preset_checks` for useful controls.
