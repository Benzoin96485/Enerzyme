Check the symmetry of a Core
============================

A scalar output port specifies a shape and an intended transformation.
For example, a vector's length and the sum of its absolute components
both fit in a scalar port. Only the length stays fixed under every
rotation. The source checker follows the computations that produce each
field and tests the required transformation laws separately.
For an assembled force field, go to :ref:`model-symmetry`.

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
   * - ``assumed``
     - The action follows if the complete spherical activations listed for this output are equivariant. Only the explicit :ref:`activation hypothesis <spherical-activation-hypothesis>` can produce this status.
   * - ``conditional``
     - An additional external producer must supply the declared transformation, for example a vector embedding or a custom window.
   * - ``unknown``
     - A rule or representation is missing, or the declaration limits the guarantee to proper rotations.
   * - ``violated``
     - A required local identity has a counterexample. Downstream cancellation or special weights can still hide the error in a particular output.

For each action, the last applicable status in this table wins. Default
checks accept only ``certified``. A check with the activation hypothesis
also accepts ``assumed``. Diagnostics include a shortest path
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
  Matching representations obey
  :math:`\rho(u\pm v)=\rho u\pm\rho v`. A singleton multiplicity can
  repeat across channels. Splitting and concatenation preserve the action.
  Scalar gates use :math:`a(\rho v)=\rho(av)`.
* **Scalar bilinear contraction.** The two inputs of ``bilinear`` are
  invariant channels on the same rows. At row :math:`r`, the learned
  form :math:`z_{rk}=\sum_{a,b} W_{kab}x_{ra}y_{rb}` is invariant, and
  sharing :math:`W` across all rows preserves permutations.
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

The default report covers the source Core. It leaves the actual input producers,
readout, energy differentiation, optimized kernels and floating-point
error to separate checks. Finite spherical grids need their own action
and approximation analysis. A pointwise activation there cannot inherit
the scalar rule. Use :doc:`recipe_inspection` to test the executed model
and its derivatives.

.. _model-symmetry:

Check a built model through energy and forces
---------------------------------------------

Use ``--model-symmetry`` on a Modelhub document to build the model and
inspect the active layer stack. The default checks training mode. Add
``--eval`` to inspect the inference path. Use ``--symmetry-output Fa``
to require the presence of a certified force field specifically.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_painn.yaml \
       --model-symmetry --require-symmetry 'E(3)' --require-symmetry permutation
   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_schnet.yaml \
       --model-symmetry --eval --require-symmetry 'E(3)' --symmetry-output Fa

For an ordinary named model, the same Python call takes an assembled
model. Inspection leaves the model in its current mode, without a forward
pass or parameter initialization.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import analyze_symmetry, require_symmetry

   model = build_model("painn", verbose=0).double().eval()
   report = analyze_symmetry(model)
   require_symmetry(report, "E(3)", "permutation", output="Fa")
   print(report["scope"])                      # model_source
   print(report["layers"][-2]["inputs"])       # terms read by EnergyReduce
   print(report["outputs"]["Fa"]["checks"])
   print(report["core_outputs"]["atom_vector_feature"]["checks"])

The model report targets the active ``E`` and ``Fa`` fields. A model
without a force layer may expose only ``E``. Each entry in ``layers``
records activation in the selected mode. The trace uses the latest writer
of each mapped name. In particular, ``EnergyReduce`` discovers atomic
terms named ``E…a`` on its first call. The checker predicts those names
before that call and uses the saved input fields afterwards. A new,
unverified energy contribution blocks both energy and force certification.
An unrelated diagnostic field can remain outside both dependency paths.
The checker also compares the widths of the active atom embeddings and
radial expansions with their Core ports. An absent optional embedding
contributes nothing to the initial scalar state.

The supported named paths include PaiNN and SchNet with native blocks or
``block_backend: recipe``. The analysis specializes the shared templates
with the live module options, applies the actual schedule, and checks the
binding metadata. In PaiNN, ``module`` and ``filter_slice`` identify which
interaction and radial projection each invocation uses. Sharing one does
not imply sharing the other. The DimeNet and DimeNet++ inline examples
use a separate triplet radial provider and hierarchical readout. The two
NewtonNet recipes expose different state updates. The paper variant also
emits a latent vector field. The energy gradient supplies ``Fa`` in both.

Why the gradient transforms correctly
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For atom positions :math:`R` stored by row, a permutation matrix
:math:`P`, orthogonal :math:`Q` and translation :math:`t`, set
:math:`R'=PRQ^{\mathsf{T}}+\mathbf{1}t^{\mathsf{T}}`. Reindex species, batch
membership and the parent graph consistently, and rotate each Cartesian
image offset by the same :math:`Q`. The :ref:`distance and range rules
<eq-layer-distance>` give polar displacements and invariant lengths on
the corresponding edges. Species lookup, radial expansions and angular
bases supply the input actions required by the Core proof.

A scalar readout applied to each atom yields invariant atomic contributions.
Species-dependent affine maps, :ref:`charge correction <eq-layer-charge>`,
distance-based Coulomb terms and :ref:`D3 dispersion <eq-layer-dispersion>`
also preserve the action. For molecule :math:`b` and active terms
:math:`a_{ik}`,

.. math::

   E_b=\sum_{i\in b}\sum_k a_{ik},\qquad
   E_b(R',PZ)=E_b(R,Z).

For a charge-weighted molecular dipole the corresponding law is
:math:`\mu'_b=Q\mu_b+q_b t`. Translation invariance requires zero
net charge :math:`q_b`. The dipole carries this condition in ``values``
even when only the energies and forces are requested.

Let :math:`U=\sum_b E_b`. At differentiable points, vary the coordinates
by :math:`\delta R` at fixed offsets and graph membership. Using the
Frobenius inner product gives

.. math::

   \langle \nabla_{R'}U,P\,\delta R\,Q^{\mathsf{T}}\rangle
      = \langle\nabla_R U,\delta R\rangle,\qquad
   F(R',PZ)=P F(R,Z)Q^{\mathsf{T}},\quad F=-\nabla_R U.

The checker requires ``Force`` to differentiate the final reported energy
with respect to the original coordinates. An energy replaced after the
force calculation loses this connection. For an ensemble the argument
applies to each energy column separately.

Scope and assumptions
~~~~~~~~~~~~~~~~~~~~~

The ordinary dictionary input supplies ``Ra``, ``Za``, ``idx_i`` and
``idx_j``, optionally ``offsets``, ``batch_seg``, ``N`` and ``Q``.
Use gradients with respect to ``Ra``, consistent graph membership, and
inputs away from contacts, angular singularities and cutoff transitions.
Each report lists its assumptions. Supplying additional external fields
or changing modules calls for a new check of the relevant contracts.

This proof concerns the mathematical source program under faithful
compilation. It assumes the captured modules and lowered graphs are
unchanged. Unknown layer implementations and custom hooks can prevent
certification. Use :doc:`recipe_preservation` to check the identities
behind block rewrites. Layer fusion plans, precision spans, specialized
MD execution and floating-point accuracy need separate validation.
The checker leaves the layer stack and optimizer settings untouched.

Cartesian tensors and packed representations
---------------------------------------------

The report's ``representations`` table distinguishes three ways of
storing tensors. This matters even when two fields have identical shapes.

* A rank-:math:`r` Cartesian moment transforms by :math:`Q^{\otimes r}`.
  For example, a dyad transforms as :math:`(Qu)(Qv)^\top=Q(uv^\top)Q^\top`.
  Contracting two axes removes two factors of :math:`Q` because
  :math:`\sum_i Q_{ia}Q_{ib}=\delta_{ab}`. Symmetrization and removal
  of traces commute with this action. Inversion contributes
  :math:`(-1)^r`. These rules cover the moments in the CAMP example.
* A TensorNet mixed matrix includes a polar vector in the skew part.
  Its inversion is the transpose described above. A full rank-two
  Cartesian moment is even under inversion.
* A packed field carries a direct sum
  :math:`\bigoplus_k\mathbb R^{n_k}\otimes V_{\ell_k,p_k}` in storage
  order. A linear projection mixes copies of the same type with
  :math:`W_k\otimes I_{2\ell_k+1}`. Scalar edge weights may vary from
  edge to edge in a tensor product. Each path still needs
  :math:`|\ell_1-\ell_2|\le L\le\ell_1+\ell_2` and :math:`p=p_1p_2`.
  Iterating this rule and summing paths with invariant species weights
  covers symmetric products. Scalar activations on an odd scalar must
  obey :math:`f(-x)=-f(x)` if the output keeps odd parity.

The MACE and BOTNet readouts check the number of taps, the ordered
representations and the actual projections to even scalars. Replacing a
``1o`` by a ``1e`` keeps the number of components but changes the
required inversion law. Conversely, an ordinary scalar readout cannot
consume a packed tensor just because its flattened width matches.

In the original Equiformer example, the species embedding projects
one-hot inputs into the even scalar slots. Higher degrees start at zero.
The layer normalization uses a blockwise scale proportional to
:math:`(\varepsilon+\operatorname{mean}_{c,m} x_{cm}^2)^{-1/2}` and
centers and shifts only even scalars. These operations preserve the
declared actions. However, ``irreps_so3_harmonics`` assigns even labels
to every degree. The bond direction :math:`u` is polar, so
:math:`Y_1(-u)=-Y_1(u)` violates the local even label. You can require
``SE(3)`` and ``permutation`` on this example. Requesting ``E(3)``
also checks the failed inversion premise.

.. _recipe-frame-symmetry:

Check SO(2) attention in a bond frame
-------------------------------------

Each directed bond fixes one axis. Rotating the two transverse axes
independently on every edge should leave global predictions unchanged.
Request ``gauge`` to check this freedom in the choice of local frames.
Use it alongside ``SE(3)`` for changes of world coordinates.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe example/compiler/attention_so2.yaml \
       --require-symmetry 'SE(3)' --require-symmetry gauge --require-symmetry permutation
   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_esen.yaml \
       --model-symmetry --require-symmetry 'SE(3)' --require-symmetry gauge --symmetry-output Fa

Inspect ``frames`` for the axis convention and the maximum retained
order. In the first recipe, ``0.exchange.local`` is ``covariant``
under a frame change, ``0.exchange.world`` is ``invariant`` and the
output's ``gauge`` is ``certified``. An unresolved premise gives
``unknown`` and a ``gauge_blocker`` pointing into ``values``. A program
without a frame contract rejects a strict ``gauge`` request.

Why a change of axes cancels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Write :math:`F_e\in SO(3)` for the world-to-local frame whose second
row is the signed unit bond direction. For a proper rotation :math:`Q`
and a reindexing of edges, any consistent frames satisfy

.. math::

   F'_{\pi(e)} = H_e F_e Q^\top,\qquad H_e\in SO(2).

Here :math:`H_e` fixes the second axis. Let :math:`D` collect the degree
matrices and :math:`P` retain complete signed-order pairs through
:math:`m_{\max}`. Then :math:`z_e=P D(F_e)x_{s(e)}` transforms by the
retained blocks of :math:`D(H_e)`. In a complex basis each order
:math:`m>0` acquires a phase :math:`e^{im\theta_e}`.
An order-preserving map :math:`A_m+iB_m` commutes with this phase.
The :math:`m=0` rows, including extra scalar gates from ``so2_linear``,
carry the trivial action. A reduction over edges requires lifting the
local values to a common frame first.

For example, let :math:`a_{eh}` be receiver softmax of a scalar dot
product plus a radial bias, optionally weighted by a scalar window.
Reindexing the edges permutes these scores and their normalization
groups together. For a local map :math:`M` as above, one attention
head can return

.. math::

   u_{ih}=\sum_{e:\,r(e)=i}D(F_e)^\top P^\top S\,
                 a_{eh}\, M(z_e)_h .

The optional degree scale :math:`S` commutes with the retained order
action. The two occurrences of :math:`H_e` cancel on each edge, giving
:math:`u'_{\pi(i)h}=D(Q)u_{ih}`. This argument requires the same frame
on both paths and differentiable coordinate dependence for forces,
away from zero-length edges and frame singularities.

Under an improper world transformation the transverse change can
include complex conjugation. In general
:math:`\overline{(A+iB)z}=(A-iB)\bar z\ne(A+iB)\bar z`.
Unrestricted imaginary weights therefore leave inversion unresolved
for nonzero orders. A successful ``gauge`` check alone gives no
reflection guarantee. The checker tracks outputs separately so that
the extra scalar gates need only their own premises.

Run a numerical control
~~~~~~~~~~~~~~~~~~~~~~~

Run :download:`verify_frames.py <../../../example/compiler/verify_frames.py>`
from the repository root.

.. code-block:: bash

   PYTHONPATH=. python example/compiler/verify_frames.py

The example changes each transverse angle independently, including a
coordinate-dependent term. It compares energies, forces, global sphere
features, the parameter gradient of :math:`\sum_b E_b+\mathrm{mean}(F^2)`
and the derivative of that loss with respect to each angle. Supplying
frames here is an experimental intervention outside the ordinary model
input contract.

The default and denser EquiformerV2 variants both apply a nonlinearity on
a :ref:`finite grid <eq-s2>`. Even a tiny residual on this batch leaves
the exact rotation and local grid obligations open. A grid in the world
frame alone introduces no dependence on the transverse axes. The
``gated`` control replaces the grid nonlinearities by multiplication
with invariant scalars. It changes the model and serves as a positive
control for the algebraic rules. All variants load the same weights.

.. _spherical-activation-hypothesis:

Check the rest of a network with ideal spherical activations
------------------------------------------------------------

To isolate the effect of finite sampling, ask whether the other
operations would satisfy the requested symmetries if every complete
spherical activation were exactly equivariant. For example, inspect the
assembled EquiformerV3 recipe with

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_equiformer_v3.yaml \
       --model-symmetry --assume-spherical-activation \
       --require-symmetry 'SE(3)' --require-symmetry permutation --require-symmetry gauge

Here ``--model-symmetry`` also checks the producer of the external
radial window. The Core alone has a ``conditional`` obligation for that
input. In the assembled recipe both ``E`` and ``Fa`` have the following
results.

.. list-table::
   :header-rows: 1

   * - Action
     - Default
     - With the hypothesis
   * - Rotation and independent edge-frame changes
     - ``unknown``
     - ``assumed``
   * - Translation and permutation
     - ``certified``
     - ``certified``
   * - Inversion
     - ``unknown``
     - ``unknown``

Requiring ``E(3)`` still fails on the unconstrained imaginary weights
in ``so2_linear``. The hypothesis only changes the proof. It leaves the
weights, grid, activation, numerical outputs and optimization plan intact.

For an already built recipe model, request the same check in Python.

.. code-block:: python

   from enerzyme.models.mp.recipe import analyze_symmetry, require_symmetry

   report = analyze_symmetry(model, assume_spherical_activation=True)
   require_symmetry(report, "SE(3)", "permutation", "gauge")
   force = report["outputs"]["Fa"]
   print(force["checks"], force["gauge"])
   for key in force.get("assumption_sites", []):
       print(key, report["spherical_activation_assumptions"][key])

For coefficients :math:`c`, invariant auxiliary inputs :math:`u`,
sampling map :math:`S`, pointwise network :math:`f` and projection
:math:`P`, the additional premise concerns the composite map

.. math::

   A(c,u)=P f(Sc,u),\qquad
   A(\rho_{\rm in}(g)c,u)=\rho_{\rm out}(g)A(c,u).

For a world grid the representations are the declared spherical actions.
For a local grid they include the induced change of transverse frame.
The equality is assumed as a function of the inputs at differentiable
points for the force check. It gives no bound on the residual of the
sampled implementation.

The checker recognizes ``s2_swiglu`` and complete paths from ``s2_grid``
through a shared pointwise nonlinearity to ``s2_project``. These paths may
include channel mixing, splits, concatenations and products on a common
grid. Each coefficient input and each scalar gate keeps its own proof
obligation. A bare sampling round trip, a change of graph domain inside
the grid computation, and unrelated unknown operators keep their original
obligations. A world grid alone needs no edge-frame assumption.

In ``values``, ``inputs`` retains the actual operands. At an assumed
activation, ``premises`` lists the external inputs to the composite proof.
Intermediate samples retain their finite-grid diagnostics. Each output
lists only its own live ``assumption_sites``. To obtain the strict result
on the same model, call ``analyze_symmetry(model)`` again.

Mobile sites and cloud states
-----------------------------

For a parent atom :math:`i` and a fixed role :math:`a`, the lifted row
:math:`(i,a)` moves to :math:`(\pi(i),a)`. A relabeling also reindexes
the graph of candidate pairs, including pairs that are currently
inactive. The source trace for ``enerzyme/config/recipe_tucip.yaml``
follows seven simultaneous returns through the actual block schedule.

.. list-table::
   :header-rows: 1

   * - States
     - Action under :math:`(Q,t)` with :math:`Q\in O(3)`
   * - Scalar channels ``x`` and scalar pair memory ``w``
     - Reindex rows
   * - Polar vectors ``v`` and vector pair memory ``b``
     - :math:`v\mapsto Qv`
   * - Traceless quadrupoles ``q`` and covariance ``sigma``
     - :math:`M\mapsto Q M Q^\top`
   * - Centers ``mu``
     - :math:`\mu\mapsto Q\mu+t`

For example, with scalar memory coefficient :math:`\eta`, polar update
:math:`u`, movable mask :math:`m` and radius :math:`R`, write

.. math::

   z=u+\eta(\mu-\mu_0),\qquad
   \mu^+=\mu_0+m R\, f(z^\top z)z.

Here :math:`f` is the radial scale of ``radial_tanh``, including its
small-argument branch. Only the initial point :math:`\mu_0` contributes
a translation. The standalone ``mobile_sites.yaml`` example carries the
corresponding polar offsets, with pair distances measured from the
parent bond and the two site offsets.

The cloud shape factor :math:`A` adds scalar multiples of the identity,
vector dyads and quadrupoles. Its covariance
:math:`\Sigma=A A^\top` transforms by conjugation. A scalar triple product
:math:`(v_1\times v_2)\cdot u` gains a factor :math:`\det Q`. The paired
product used in the cloud features gains :math:`(\det Q)^2=1`. This
distinction matters when checking reflections.

For a built model the trace includes the lift, initial features,
intermediate readout taps, relative center geometry and active energy
terms. Use nonperiodic molecules and the ordinary internal candidate
graph. Derivatives assume locally fixed membership. With training
dropout, a pathwise permutation comparison requires co-permuted masks.
The direct force head lies outside the conservative force check.
See :doc:`recipe_preservation` for the additional conditions needed to
compact a cloud graph without changing its memory.

Periodic energy and stress
--------------------------

For the three-dimensional Ewald layer let :math:`A` store the lattice
vectors as rows, :math:`V=|\det A|` and :math:`B=2\pi A^{-\top}`.
The reciprocal row :math:`k=nB` for integer row :math:`n` transforms as
:math:`k'=kQ^\top` when :math:`A'=AQ^\top`. For real charges define

.. math::

   S(k) = \sum_j q_j \exp(i k r_j^\top),\qquad
   E_{\rm rec}=\frac{2\pi}{V}\sum_{0<\|k\|\le k_c}
       \frac{\exp(-\|k\|^2/(4\alpha^2))}{\|k\|^2}|S(k)|^2 .

These expressions omit the common electrostatic conversion factor.
Translation contributes a common phase. The magnitude is unchanged,
and :math:`S(-k)=\overline{S(k)}` permits a half shell with multiplicity
two. The real sum depends on co-transformed image distances. The self
and uniform background terms are scalars,

.. math::

   E_{\rm self}=-\frac{\alpha}{\sqrt{\pi}}\sum_j q_j^2,\qquad
   E_{\rm bg}=-\frac{\pi}{2 V \alpha^2}\left(\sum_j q_j\right)^2 .

To check the stress used by calibration, call
``analyze_symmetry(model, stress=True)`` and then
``require_symmetry(report, "E(3)", "permutation", output="stress")``.
The CLI accepts ``--model-symmetry --stress``. This adds a derived field
to the report and leaves the forward outputs unchanged.

For a single scalar energy in one fully periodic cell, take Cartesian
positions :math:`X`, cell :math:`A` and Cartesian image offsets :math:`O`
as independent gradient leaves. Deform them together on the right and
let :math:`F=-\nabla_X E`. The sign convention of ``calibration._stress``
is

.. math::

   T=\left.\frac{1}{V}\frac{\partial E(XD,AD,OD)}{\partial D}\right|_{D=I}
     =\frac{-X^\top F+A^\top\nabla_A E+O^\top\nabla_O E}{V}.

Omit the last term if there are no image offsets. Building the offsets
from a differentiable cell and then adding their derivative again would
count the same contribution twice. Translation invariance gives zero
net force. Each matrix contribution then transforms by conjugation,
so :math:`T'=Q T Q^\top`.

Use a nonsingular cell and a complete directed real-space image list.
Keep the real and reciprocal sets fixed locally, away from shell and
cutoff transitions. The following example checks all nine entries by
central differences on a charged triclinic cell, using the same SchNet
weights for the full shell and conjugate pairs.

.. code-block:: bash

   PYTHONPATH=. python example/compiler/verify_periodic.py

Download :download:`verify_periodic.py <../../../example/compiler/verify_periodic.py>`
to inspect the independent deformation and the force-field configuration.
