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
2. **State the identity.** In ``symmetry.py`` a rule records the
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
4. **Review the reverse path.** ``derivatives.py`` follows live
   dependencies and identifies coordinate activity. Check detach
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

   python -m pytest -q test/recipes/test_recipe_contracts.py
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
