Check an energy and its force program
=====================================

After :doc:`recipe_symmetry`, check which energy the force uses
and how its derivative was computed. The mathematical implication
below assumes a differentiable invariant energy. The implemented
backward pass needs a separate check. A model can satisfy one
property and fail the other.

These derivative checks keep the graph fixed. Its changing membership
requires a separate :doc:`boundary check <recipe_continuity_sources>`.
:doc:`recipe_assessment` reports the two results independently.

Why the gradient transforms correctly
----------------------------------------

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

What the reverse program computes
----------------------------------

The ``derivatives`` section of a built-model report separates four questions.

* ``force_binding`` checks whether the active force layer reads the
  final ``E`` and original ``Ra``. A direct force head needs another contract.
* ``force_equivariance`` checks each action for the source reverse program.
  ``outputs.Fa.checks`` describes the source symmetry implication under
  the mathematical gradient premise. The reverse program can have
  additional unresolved obligations.
* ``gradient_consistency`` checks equality with the first coordinate
  derivative on a smooth branch. The audit visits the actual operands
  of live instructions, including grid operations inside a composite proof.
* ``continuity`` records possible switching sites. This local analysis
  leaves matching across switches ``unknown``. Equality of the limiting
  energy and force would require matching both values and first derivatives.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import analyze_symmetry, require_gradient_consistency

   report = analyze_symmetry(build_model("painn", verbose=0).eval())
   require_gradient_consistency(report)
   model = build_model("equiformer_v3", verbose=0).eval()
   evidence = analyze_symmetry(model)["derivatives"]
   print(evidence["force_equivariance"]["rotation"])
   print(evidence["gradient_consistency"], evidence["diagnostics"][0])

For example, freeze a segment maximum :math:`m` as an independent scalar
and write the energy as :math:`H(R,m)`. If the joint action on coordinates
and frozen scalars preserves :math:`H`, the partial gradient transforms
correctly after substituting :math:`m=m(R)`. To recover the true gradient
one must also establish that the omitted term vanishes,

.. math::

   \nabla_R E = \partial_R H + (D_R m)^{\mathsf T}\partial_m H.

Consider one incoming edge with logit :math:`z`, fixed positive window
:math:`w`, denominator stabilizer :math:`\epsilon>0` and
:math:`m=\operatorname{stopgrad}(z)`. The graph softmax weight includes
the window twice. Its forward value and reverse derivative are

.. math::

   a(z,m)=\frac{w^2 e^{z-m}}{w e^{z-m}+\epsilon},\qquad
   a(z,z)=\frac{w^2}{w+\epsilon},\qquad
   \left.\partial_z a\right|_{m=z}
      =\frac{w^2\epsilon}{(w+\epsilon)^2}.

The forward function is constant, yet the partial derivative is positive.
This gives a local counterexample to inferring AD consistency from the
forward value alone. The force discrepancy of a whole network also depends
on the other derivatives. In particular, the source rotation check for
EquiformerV3 can succeed while gradient consistency remains ``conditional``.
SpinConv's detached interpolation and PENNe's solved displacements raise
separate response terms. An unreviewed operation gives ``unknown``.

The same issue applies to Equiformer, EquiformerV2 and TECE when
their receiver normalization uses a detached maximum and a positive
denominator stabilizer. With independent shift :math:`m`, write
:math:`n_j=w_j e^{z_j-m}`, :math:`D=\sum_j n_j` and
:math:`a_j=n_j/(D+\epsilon)`. Then
:math:`\partial_m a_j=-\epsilon a_j/(D+\epsilon)`. With a hard
denominator floor and no additive stabilizer the derivative is
:math:`-a_j` on the strictly clamped branch and zero on the other
open branch. A null mass shifted by the same exponential
as every edge cancels the common shift. A small stabilizer can have
an undetectable effect in a particular floating-point experiment.
The symbolic condition still applies.

How small is the missing maximum response?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each ``detached_max`` diagnostic includes a ``max_response`` record.
On a smooth branch let :math:`D` be the sum of the shifted, nonnegative
masses **before** adding :math:`\epsilon`, including a shifted null
alternative if present. Let :math:`a` be the vector of returned edge
probabilities of a single receiver and head before the final window
or weight dropout. The missing Jacobian is the outer product

.. math::

   J_{\rm total}-J_{\rm AD}
   =-\frac{\epsilon}{D+\epsilon} a\,D_Rm .

Since :math:`\|a\|_1\le D/(D+\epsilon)`, a certified lower bound
:math:`L\le D` gives a coefficient per unit maximum derivative of

.. math::

   \|\partial_m a\|_1\le\sup_{D\ge L}\frac{\epsilon D}{(D+\epsilon)^2}
   =\frac{\epsilon t}{(t+\epsilon)^2},\qquad
   t=\max(\epsilon,L),\qquad \epsilon>0 .

The derivative of the rational function changes sign at
:math:`D=\epsilon`. The checker evaluates this upper bound with rational
arithmetic and rounds upward. Use a stronger proven mass floor with

.. code-block:: python

   from enerzyme.models.mp.recipe import softmax_shift_bound

   print(softmax_shift_bound(1e-16, mass_lower=0.0))  # 0.25
   print(softmax_shift_bound(1e-16, mass_lower=0.1))  # about 1e-15

For ``softmax_receiver`` at least one term is one in a nonempty
segment. The same lower bound holds for ``attention`` with
``normalization: softmax`` because its maximum includes log window
weights on active edges and any null logit. Account for
:math:`D_R\log w` if an active window sets the maximum.
A hard denominator floor below one on the unweighted receiver cannot
activate. With a higher floor use one as a response bound on smooth
branches. Ties and clamp boundaries require separate treatment.

In ``graph_softmax`` the maximum precedes exponential rescaling.
For logits :math:`(0,\log\epsilon)`, windows :math:`(0,1)` and
:math:`0<\epsilon<1`, the first edge sets the maximum, the second
supplies :math:`D=\epsilon` and the response magnitude is
:math:`1/4`, even after the final window. This is a worst-case local
example. To estimate a force error use reachable logits and windows,
propagate :math:`D_Rm`, and include later maps. For arbitrary final
window or dropout gains multiply by the largest absolute gain.

See :doc:`recipe_numerics` to follow the omitted coordinate response
through the complete potential, check a directional derivative and
measure the separate effects of floating-point execution.

Testing the restored maximum derivative
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When validating the correction, check that the reference differentiates
the maximum itself correctly. For :math:`z=(0,-1)` the unique maximizer
has derivative one. On PyTorch 2.13.0 CPU in double precision we found
that a zero-initialized raw scatter maximum with
``include_self=False`` assigned it one half. The excluded initial value
entered the backward tie count. See
`PyTorch issue 209400 <https://github.com/pytorch/pytorch/issues/209400>`_.
The standalone :download:`verify_scatter_extrema.py <../../../example/compiler/verify_scatter_extrema.py>`
only requires PyTorch. Run it on each target device from the repository
root, replacing ``cpu`` with ``cuda`` for a GPU.

.. code-block:: bash

   python example/compiler/verify_scatter_extrema.py --device cpu

The probe checks both extrema, nonzero fills and real ties. Translating
all sources together gives slope one even at a tie. For tracked extrema
with an excluded destination, Enerzyme uses a neutral infinity so no
finite winner can equal the initializer. An occupancy mask restores the
requested fill for empty segments. Explicitly included floors and
detached maxima keep their original evaluation. The probe concerns
automatic differentiation and does not measure rotational error.

TECE phases and the preset audit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For TECE positive order :math:`m`, denote each signed pair by
:math:`z_m=x_m+i y_m`. A shared scalar gate multiplies both components.
Products of orders :math:`p,q` give :math:`z_p z_q` at :math:`p+q`
and :math:`z_p\overline{z_q}` at :math:`p-q`, conjugating the latter
when storing a negative difference at positive order. The rotary
score contains terms
:math:`\operatorname{Re}(\overline{Q_m}K_m e^{im\phi})`.
Differentiating with respect to :math:`\phi` multiplies the complex
factor by :math:`im`. The audit checks the live signed-order tables,
the positive-order linear maps, product paths and gate expansion.
This phase calculation concerns proper rotations in the local frame.
An inversion claim needs its own parity argument.

To reproduce the audit from the repository root, run
``enerzyme audit presets > audit.csv``. The default selection
covers native presets with in-tree implementations, excluding wrappers and
the optional XequiNet dependency. With the :ref:`pinned package <xpainn-install>`,
run ``enerzyme audit presets xpainn`` separately. The
:ref:`XPaiNN example <xpainn-shift>` compares both normalization rules.
Each row describes one backend and mode.
``source`` requires both energy and force and includes atom permutations.
``with_spherical_assumption`` records a separate opt-in result. The script
performs static checks and leaves measured force errors to numerical tests.

Audit one instruction at a time
-------------------------------

To find a missing rule, start with a public instruction name. From the
repository root, run

.. code-block:: bash

   enerzyme audit contracts --cases cases.csv \
       --spherical-paths paths.csv > contracts.csv

``contracts.csv`` lists each spelling in the JSON schema. The first
three counts separate inline recipes, standalone examples and the
external XPaiNN recipe. Reading the last one requires only its YAML.
Each block declaration counts once, even if it runs at multiple steps.
The partial Modelhub example is excluded.

``cases.csv`` gives a file, step and source location for each distinct
case. The signature includes the normalized instruction, literal,
typed inputs and outputs, repeated operands, sphere and edge convention.
Different local outcomes of the same signature have separate witnesses.
The inventory measures options exercised by these documents. Further
widths, layouts, parameter combinations and compiled specializations may
need additional checks.

``paths.csv`` keeps a separate record for each call of a complete
sampling path. Zip the two JSON arrays ``values`` and ``cases`` to look
up each value's one-based data row in ``cases.csv`` from the same run.
The last entry is the projection. Both halves of a split can point
to one case. A composite quadrature proof can succeed while individual
grid values retain their local diagnostics.

* ``local_pass`` requires all outputs to pass all four local actions.
  ``unknown``, ``conditional`` and ``violated`` count cases with at least
  one such obligation. These columns can overlap. A downstream operator
  can pass locally even when an input has an unresolved premise.
* ``ad_reviewed`` counts cases where each output has a first-derivative
  contract on the smooth branch. ``ad_conditional`` records cases with a
  specified additional premise. ``ad_unknown`` counts cases missing a
  derivative rule for at least one output. These three counts partition
  the cases. The per-output ``contracts`` field records the reason for
  each gap. A consistent derivative can coexist
  with a symmetry violation. For instance, the historical EquFlashV2
  split differentiates the slices it actually took.
* When evaluating a single energy, hold the incoming module state fixed.
  Differentiate batch means and variances computed from the current
  training batch. Evaluation uses fixed saved statistics. Effects of an
  update on the next batch lie outside this derivative.

The packaged examples exercise all 286 instruction names. They yield
2,008 distinct local cases. In this snapshot 1,941 passed all four
actions, 37 had an unknown result, 22 had a violation and 8 needed
an extra assumption. For the derivative alone, 2,000 have a reviewed
rule and 8 have an additional condition. These counts describe the
listed configurations. They do not cover every possible argument.

To see which violations matter for a particular application, filter
the case table by action. For example, this prints the two finite
direction sums in EFA and SO3LR-EFA and the component shift before
the XPaiNN norm.

.. code-block:: python

   import csv
   import json

   with open("cases.csv", newline="") as handle:
       for case in csv.DictReader(handle):
           for output in json.loads(case["contracts"]):
               if output["rotation"] == "violated":
                   print(case["file"], case["location"], output["reason"])

Three local cases violate rotation, and twenty violate inversion.
One violates both. The local table includes the optional XPaiNN
definition. The default native preset audit excludes it. A failure
at a model input, such as the interpretation of raw harmonics in
AllScAIP, can also precede the first instruction. Check the complete
preset as well as its local rules.

For a structural negative control, ``test/recipes/test_recipe_contracts.py``
changes a literal in one checked program for every public spelling.
Additional tests exercise well-typed counterexamples including unequal
parities and a component shift before a norm.

Scope and assumptions
---------------------

The ordinary dictionary input supplies ``Ra``, ``Za``, ``idx_i`` and
``idx_j``, optionally ``offsets``, ``batch_seg``, ``N``, ``Q`` and scalar ``S``.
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
