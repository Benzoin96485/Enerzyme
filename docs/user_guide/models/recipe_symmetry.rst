Check the symmetry of a Core
============================

A scalar output port specifies a shape and an intended transformation.
For example, a vector's length and the sum of its absolute components
both fit in a scalar port. Only the length stays fixed under every
rotation. The source checker follows the computations that produce each
field and tests the required transformation laws separately.

Inspect a recipe
----------------

Run these commands from the repository root. The first prints a JSON
report. The second also requires every returned field to respect rigid
motions, reflections and atom permutations.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_painn.yaml --symmetry
   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_painn.yaml \
       --require-symmetry 'E(3)' --require-symmetry permutation

For a single field add ``--symmetry-output atom_vector_feature`` to the
second command. A failed requirement gives a nonzero exit code and an
explanation on standard error. The JSON report remains on standard output
for a valid source. A type error stops analysis before a report is created.

Both commands accept a standalone schema 1 or 2 program or a Modelhub
document with ``architecture: recipe``. Use ``--ff`` to select another
entry in ``internal_FFs``. Explicit ``Core.params`` take precedence over
``build_params``. For a named architecture, inspect an exported recipe
with matching dimensions. See :doc:`recipe_bindings` for the differences
between a template and a bound model.

.. code-block:: python

   from enerzyme.models.mp.recipe import analyze_symmetry, load_recipe, require_symmetry

   doc = load_recipe("enerzyme/config/recipe_painn.yaml")
   report = analyze_symmetry(doc, ff_id="FF01")
   print(report["outputs"]["atom_feature"]["checks"])
   print(report["values"]["1.layer1.length"])
   require_symmetry(report, "O(3)", "permutation", output="atom_feature")

Look for ``rotation``, ``inversion``, ``translation`` and ``permutation``.
``SO(3)`` requires proper rotations. ``O(3)`` adds inversion, which
together with proper rotations generates all reflections. ``SE(3)`` and
``E(3)`` add translations to these groups respectively. Request
``permutation`` separately.

Trace a failure
---------------

Change only the second interaction in the in-memory example. The YAML
uses aliases, so copy the block first.

.. code-block:: python

   from copy import deepcopy

   spec = doc["Modelhub"]["internal_FFs"]["FF01"]["build_params"]["recipe"]
   blocks = spec["blocks"]
   blocks["layer1"] = deepcopy(blocks["layer1"])
   length = next(row for row in blocks["layer1"]["ops"] if row[1] == "norm")
   length[-1] = "l1"
   report = analyze_symmetry(doc)
   issue = report["outputs"]["atom_feature"]["diagnostics"][0]
   print(issue["location"])  # blocks.layer1.ops[14]
   print(issue["trace"])     # starts at 1.layer1.length

A rotation through :math:`\pi/4` about the third axis sends
:math:`(1,0,0)` to :math:`(1,1,0)/\sqrt{2}`. The component sum changes
from :math:`1` to :math:`\sqrt{2}`, while inversion preserves it.
Restore ``length[-1] = 1e-8`` for
:math:`\sqrt{v^\top v + 10^{-8}}`. Recompute the report after each edit.

Version 1 reports give each value a step, block and local name. The
``location`` uses zero-based source indices, including nested ``sequence``
rows. Follow ``inputs`` towards the premises and look up ``rule`` in
``rules``. The ``representations`` table gives the intended spatial
action for each supported layout. For a gather or reduction, combine
``row_maps`` with the edge convention and triplet settings in ``graph``.
Each step records its cutoff and simultaneous ``returns`` bindings. A repeated
block gets fresh values even when it shares weights. ``feature`` reads
the last state. ``layers``, ``sum`` and ``concat`` consume every
post-block tap. Auxiliary fields select final states. An overwritten
value can therefore affect one output and disappear from another.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Status
     - Meaning for a requested action
   * - ``certified``
     - All live premises and local rules hold under the report's input assumptions.
   * - ``conditional``
     - An additional external producer must supply the declared transformation, for example a vector embedding or a custom window.
   * - ``unknown``
     - A rule or representation is missing, or the declaration limits the guarantee to proper rotations.
   * - ``violated``
     - A required local identity has a counterexample. Downstream cancellation or special weights can still hide the error in a particular output.

For each action, the last applicable status in this table wins. Strict
checks accept only ``certified``. Diagnostics include a shortest path
from the first issue of each kind to a live root. The full list of local
issues stays in ``values``. Specialized schedules and heads without a
state transition rule return ``unsupported`` and no outputs. A strict
check always fails in that case.

What the rules establish
------------------------

Let :math:`Q\in O(3)`, :math:`t\in\mathbb R^3` and let :math:`\pi`
relabel atoms. For :math:`r'_{\pi(i)}=Qr_i+t`, the induced map
:math:`\pi_D` reindexes the rows of node, edge or triplet domain :math:`D`.
A field with spatial action :math:`\rho` must satisfy, for every channel,

.. math::

   v'_{\pi_D(i),c}=\rho(Q)v_{i,c}.

For a single degree :math:`\ell`, a proper rotation acts by the real
orthogonal matrix :math:`D^\ell(Q)`. Inversion acts by the sign
:math:`p=+1` for ``e`` and :math:`p=-1` for ``o``. Thus ``0e`` is
invariant, ``1o`` transforms by :math:`Q`, and ``1e`` by
:math:`\det(Q)Q`. The source type checker first checks domains, widths,
degrees and parity constraints. Given these types, each covered operation
:math:`f` obeys the following identity for the requested action :math:`g`,
where :math:`T` includes both the row and spatial actions.

.. math::

   f_{gG}(T_1(g)x_1,\ldots,T_k(g)x_k)
     = T_{\mathrm{out}}(g) f_G(x_1,\ldots,x_k).

* **Gather and reduce.** A source index :math:`s` must satisfy
  :math:`s'(\pi_D(i))=\pi_S(s(i))`. Gathering then commutes with
  relabeling. A change of summation index proves the result for sums,
  means and the denominator of scalar receiver softmax.
* **Channels.** A shared channel map obeys
  :math:`(\rho X)W=\rho(XW)`. A bias requires a fixed subspace.
  Addition, splitting and concatenating matching representations preserve
  the action. Scalar nonlinearities and gates use invariant scalars,
  so :math:`a(\rho v)=\rho(av)`.
* **Geometry.** Orthogonality gives
  :math:`(\rho u)^\top(\rho v)=u^\top v`. The smoothed norm follows
  by taking :math:`u=v`. The two contributions to
  :ref:`transport_sum <eq-transport>` are invariant gates multiplying
  polar vectors. The bond direction is an implicit input.
* **Angular coupling.** Real spherical harmonics have inversion sign
  :math:`(-1)^\ell`. The Clebsch–Gordan map :math:`C` satisfies
  :math:`C(D^{\ell_1}\otimes D^{\ell_2})=D^L C` for proper rotations.
  The output inversion sign is :math:`p_1p_2`.
* **Mixed matrices.** In ``enerzyme/config/recipes/chiral_moment.yaml``
  the skew part encodes a polar vector. Proper rotations act by
  :math:`A\mapsto QAQ^\top` and inversion by :math:`A\mapsto A^\top`.
  Since :math:`(AB)^\top=B^\top A^\top`, the ordered product fails the
  inversion rule for noncommuting matrices. A square or
  :math:`AB+BA` respects transposition. A signed volume deliberately
  uses the ordered product and can require ``SE(3)``.

Induction over the single-assignment instructions proves the law for
each returned state. Induction over the schedule proves it for each
selected output. This reasoning assumes real arithmetic on defined
inputs, invariant default atom and radial features, covariant bond
vectors and consistent row maps, including at cutoff ties. Transform
periodic images and the cell with the system.

The report covers the source Core. It leaves the actual input producers,
readout, energy differentiation, optimized kernels and floating-point
error to separate checks. Finite spherical grids need their own action
and approximation analysis. A pointwise activation there cannot inherit
the scalar rule. Use :doc:`recipe_inspection` to test the executed model
and its derivatives.
