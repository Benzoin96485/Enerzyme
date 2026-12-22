Check the symmetry of a Core
============================

A scalar output port specifies a shape and an intended transformation.
For example, a vector's length and the sum of its absolute components
both fit in a scalar port. Only the length stays fixed under every
rotation. The source checker follows the computations that produce each
field and tests the required transformation laws separately.
For an assembled force field, go to :ref:`model-symmetry`.
For a first CLI check on either implementation of a named Core,
follow :doc:`recipe_certification`.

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
``build_params``. For a named architecture use :ref:`model-symmetry`
to check the actual layer stack. An exported recipe with matching
dimensions can also be checked independently. See :doc:`recipe_bindings`
for the relation between a template and a bound model.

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
     - A premise remains open, such as an external embedding, reverse-complete edge selection or a fixed fragment partition.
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

After building a model as shown in :ref:`model-symmetry`, inspect
every distinct cause on the force path with

.. code-block:: python

   from enerzyme.models.mp.recipe import analyze_symmetry, symmetry_obligations

   report = analyze_symmetry(model, assume_spherical_activation=True)
   for issue in symmetry_obligations(report, output="Fa"):
       print(issue["status"], issue["actions"], issue["reason"])
       print(issue["occurrences"], "values", " -> ".join(issue["trace"]))

Each entry groups values with the same operation, status, actions and
reason. It gives one example path to the output. A shared intermediate
counts once even if several paths use it. The list includes explicit
assumptions. It follows the premises of each composite rule, so a grid
inside an assumed activation does not appear again as an independent
failure. An unsupported program raises ``ValueError``. Use
``require_symmetry`` for a pass or fail decision on a group.

Investigate a large symmetry residual
-------------------------------------

1. Identify the **first** failing value and its expected action. Record
   the versions, backend, dtype, mode, weights, geometry, transformed
   graph and randomness. Report absolute errors and the reference norm.
   Check the same realization in double precision with optimizations off.
2. Before assigning a cause to the architecture, pin the official source
   and run its corresponding operation with matched conventions. Check
   basis order, parity, edge direction, truncation and normalization.
   An adapted port can have no exact counterpart. Record that limitation.
3. Minimize the input. Prove the suspect branch is live by perturbing it.
   Include a passing control and an active output. Distinguish an exact
   identity failure from controlled quadrature error and roundoff.
4. Preserve the standalone command, raw measurements, scope and source
   links. When both implementations fail, isolate the upstream reproduction
   so its maintainers can run it independently. Include the expected law,
   affected versions, user impact, a regression test and a proposed fix
   in any upstream report. If only the port fails, document the local
   migration. An untested reference implementation remains unverified.

.. _dpa4-gain-witness:

DPA4 example with one bond
~~~~~~~~~~~~~~~~~~~~~~~~~~

From the repository root, run

.. code-block:: console

   python -m scripts.audits.check_dpa4_inverse_gain
   python -m scripts.audits.check_dpa4_inverse_gain --implementation deepmd

The second command needs the DeePMD-kit PyTorch and ``dpmodel`` modules.
It can also run as a standalone file in that environment without importing
Enerzyme. Use ``--implementation all`` to compare both in one environment.
The script targets the SeZM namespace at commit
`55ad04c <https://github.com/deepmodeling/deepmd-kit/blob/55ad04c71e172cdc7b6fe2997e26e6c500cdfc5b/deepmd/pt/model/descriptor/sezm_nn/so2.py#L2877-L2886>`_.
Both the PyTorch implementation and the
`dpmodel implementation <https://github.com/deepmodeling/deepmd-kit/blob/55ad04c71e172cdc7b6fe2997e26e6c500cdfc5b/deepmd/dpmodel/descriptor/dpa4_nn/so2.py#L2930-L2939>`_
build gains for the full global degree.

The source is a unit axial quadrupole in each of four channels.
Rotate both the source and the bond by a quarter turn about the
:math:`x` axis. The local frame changes from :math:`I` to :math:`D(Q)^\top`.
One residual layer with zero learned update keeps the rotation path
active. A zero-depth stack can bypass it entirely. All channel maps
average the four channels. Zeroing the live degree-two gain must remove
the rotated degree-two output. Frames are supplied directly, with no
sampling on a spherical grid.

For the receiver message :math:`y` the test computes
:math:`\|y'-D(Q)y\|_F/\|y\|_F`. In a CPU double-precision run with
:math:`\ell_{\max}=2, m_{\max}=1` the historical Enerzyme gain gave
:math:`0.195205`. Both upstream implementations and the new Enerzyme
preset gave less than :math:`3\times 10^{-15}`. At full order all
four paths passed the same tolerance. See :ref:`eq-rotation` for the
commutator. These are local messages. The result gives no error estimate
for a trained energy or force. Finite spherical sampling still requires
an independent argument.

.. _dpa4-grid-witness:

Isolate the DPA4 spherical activation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: console

   python -m scripts.audits.check_dpa4_grid
   python -m scripts.audits.check_dpa4_grid --implementation deepmd

Run the second command in the corresponding DeePMD-kit environment.
The test uses one degree-two channel, identical inputs to the two
halves and the rotation from :doc:`recipe_spherical_bounds`.
It measures :math:`\|f(D(Q)x)-D(Q)f(x)\|_F` in FP64 after constructing
the 26-point tables in FP32. The isolated
`upstream product <https://github.com/deepmodeling/deepmd-kit/blob/55ad04c71e172cdc7b6fe2997e26e6c500cdfc5b/deepmd/pt/model/descriptor/sezm_nn/grid_net.py#L181-L233>`_
uses the `norm projector <https://github.com/deepmodeling/deepmd-kit/blob/55ad04c71e172cdc7b6fe2997e26e6c500cdfc5b/deepmd/pt/model/descriptor/sezm_nn/projection.py#L326-L363>`_.

.. list-table:: Measured local rotation differences
   :header-rows: 1

   * - Harmonics
     - Sampled SwiGLU
     - Product
   * - Component
     - 1.89e-2
     - 4.75e-8
   * - Norm
     - 7.76e-4
     - 3.01e-9

The isolated upstream S² product gave 3.01e-9, falling to 4.60e-16
with FP64 tables. The historical Enerzyme grid path sampled SwiGLU.
The `original upstream activation <https://github.com/deepmodeling/deepmd-kit/blob/ccaa551a5b9596d9b8c93ead915bf034d97bf11f/deepmd/pt/model/descriptor/sezm_nn/activation.py#L626-L641>`_
uses SwiGLU on scalars. Upstream also has
`different grid dispatch <https://github.com/deepmodeling/deepmd-kit/blob/55ad04c71e172cdc7b6fe2997e26e6c500cdfc5b/deepmd/pt/model/descriptor/sezm_nn/ffn.py#L205-L234>`_
and scalar gates. This comparison is limited to the S² operator.
The opt-in product in :doc:`recipe_routing` changes the model and
leaves frame, parity and full force checks separate.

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
error to separate checks. A finite grid uses a
:ref:`composite quadrature rule <spherical-quadrature-proof>`. A
pointwise activation there cannot inherit the scalar rule. Use :doc:`recipe_inspection` to test the executed model
and its derivatives.

.. _model-symmetry:

Check a built model through energy and forces
---------------------------------------------

Use ``--model-symmetry`` on a Modelhub document to build the model and
inspect the active layer stack. The default checks training mode. Add
``--eval`` to inspect the inference path. Use ``--symmetry-output Fa``
with a symmetry requirement to check the source force transformation.
Add ``--require-gradient-consistency`` to check the coordinate derivative
of the final energy independently.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_painn.yaml \
       --model-symmetry --require-symmetry 'E(3)' --require-symmetry permutation
   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_schnet.yaml \
       --model-symmetry --eval --require-symmetry 'E(3)' --symmetry-output Fa \
       --require-gradient-consistency

For an ordinary named model, the same Python call takes an assembled
model. Inspection preserves the model's mode and parameters and requires
no forward pass.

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

Named presets and inline recipes have separate input contracts. Build
the named model with its usual options, including ``block_backend: recipe``
when desired. For presets with a registered adapter the checker uses the
actual binding or specializes it on an isolated copy of the native module
tree. It checks the schedule and records the adapter as a trusted premise.
The template may have multiple steps per block. For example, EFA can
run a local update and a nonlocal update in one native layer. Inspect
``binding`` and the list of ``modules`` on each step on these paths.
The checker follows the actual radial providers, including the separate
subgraphs in GemNet and the second radial basis in CHGNet.

SchNet, PaiNN and TUCIP have dedicated source checks. In PaiNN,
``module`` and ``filter_slice`` identify which
interaction and radial projection each invocation uses. Sharing one does
not imply sharing the other. The DimeNet and DimeNet++ inline examples
use a separate triplet radial provider and hierarchical readout. The two
NewtonNet recipes expose different state updates. The paper variant also
emits a latent vector field. The energy gradient supplies ``Fa`` in both.

How the model rules compose
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Inputs and readouts.** A sum of scalar embeddings
  :math:`x_i=\sum_a e_a(Z_i,q,S)` has one common action. An absent optional
  vector input initialized to zero satisfies :math:`Q0=0` for every
  orthogonal matrix :math:`Q`. A standalone Core still needs the contract
  of any external vector producer. For scalar taps :math:`x_i^t`,
  :math:`\sum_t h_t(x_i^t)` is invariant when every head is shared
  over atoms. Vector readouts use bias-free maps :math:`V_i W`, invariant
  norms and scalar gates. Packed readouts must select even scalars in
  the actual storage order.
* **Bonds and neighbors.** Reversing an image edge changes
  :math:`r_{ij}` to :math:`-r_{ij}`. A first-row representative is safe
  for :math:`b(\|r_{ij}\|)` if both orientations have the same length.
  The raw representative index retains its orientation requirement.
  A neighbor cap followed by mirroring can discard one-way edges in a
  label-dependent way. With positions 0, 1 and 2.5 on a line and one
  nearest neighbor per atom, reversing the numbering changes the
  mirrored edge count from four to two. Run
  ``python -m scripts.audits.gemnet_oc`` in the source checkout. Use
  ``--upstream`` in the corresponding
  `fairchem ocp2.0 environment <https://github.com/facebookresearch/fairchem/blob/d9ea77b63c95ed75975a34fcba9d6d71e30bf361/ocpmodels/models/gemnet_oc/gemnet_oc.py#L737-L839>`__
  to isolate the same selection. The :ref:`symmetric view <recipe-edge-views>`
  closes the selected shell under image reversal before any gathers.
  For a padded moment
  :math:`M_i=\sum_s a_{is} C(x_i,x_{j_s})`, the checker traces whether
  :math:`a_{is}=0` on every padded slot, including through radial gates.
* **Partitions.** Let :math:`P` put high and low atoms in contiguous
  groups. For an atom permutation :math:`\pi`, the new partition satisfies
  :math:`P'\pi=(\pi_H\oplus\pi_L)P`. Each routed update changes only
  its target bank. The scalar heads restore atom order with
  :math:`P^{-1}\operatorname{concat}(h_H(X_H^0),h_L(X_L^0))`. Supply a
  co-permuted ``hoh_o_mask`` when water is part of the partition.
  For fragment models the weighted center
  :math:`c_f=\sum_{i\in f}w_i r_i / \sum_{i\in f}w_i` transforms as
  a point for invariant weights and fixed membership. A fixed K-means
  seed can choose different physical atoms after relabeling. With
  ``fragments.mode: precomputed``, supply corresponding ``cluster_ids``
  and keep them fixed during differentiation. The alternative
  ``single_linkage`` rule uses a distance threshold shared by all tied
  pairs. Any relabeling maps each connected component onto one whole
  component. Run ``python -m scripts.audits.fragment_labels`` for a
  five-atom test of the K-means calls found in
  `LSR-MP <https://github.com/liyy2/LSR-MP/blob/31290f786e886d8879845dc44cd7575714d5b6fe/lightnp/LSRM/utils/build_label.py#L10-L28>`__
  and `E2Former-LSR <https://github.com/IQuestLab/UBio-MolFM/blob/E2Former-LSR/src/molfm/models/e2former/e2former.py#L4269-L4289>`__.
  Compare co-membership of each pair, since the cluster numbers themselves
  can change freely.
* **Open-boundary fields.** The derivatives of a radial Gaussian kernel
  obey :math:`\nabla^k G(Qr)=Q^{\otimes k}\nabla^k G(r)`. Contracting
  these tensors with matching moments preserves the action when the
  gains agree within each magnetic multiplet. MACE-Polar's analytic
  backend uses this rule. Fixed displacements along laboratory axes
  require a separate error analysis. In the molecular Drude iteration,
  :math:`d\mapsto d/\sqrt{1+\|d\|^2}` commutes with rotations. Residual
  inner products and the maximum squared residual determine mixing
  and stopping. The force check covers the implemented partial gradient
  with the solved displacements detached. It does not establish exact
  stationarity, an implicit Hessian or the periodic mesh case.

Limits of sampled and local operations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A scalar Euclidean attention score can isolate a single frequency
:math:`\omega` and contain the term

.. math::

   K(r)=\sum_j w_j \cos(\omega u_j^\top r),\qquad r=r_i-r_k.

At nonzero frequency the Fourier support is a finite set of nonzero
wave vectors. Full rotational invariance would require a whole sphere
of rotated copies. A short-distance numerical check can therefore
miss a local counterexample. Antipodal pairs with equal weights also
cancel the sine term for inversion. Setting ``max_frequency: 0``
removes the positional phase and changes the model.

Raw degree-one harmonics transform as polar vectors, so feeding their
individual components to scalar channels breaks that local contract.
The operation ``slot_attention`` contracts complete degrees via
:math:`q_\ell k_\ell\sum_m Y_{\ell m}(u)Y_{\ell m}(v)`. The addition
theorem makes this a function of :math:`u^\top v` for unit directions.
The example ``recipes/slot_invariants.yaml`` also takes norms before
passing higher degrees to scalar maps. Slot ordering, ties and padding
retain their separate permutation requirements.

A SpinConv frame co-rotates when its bond and weighted neighbor sum
define a nondegenerate plane. A parallel sum triggers a laboratory-axis
fallback. The resulting longitude shift can be a fraction of one sample,
while circular convolution and pooling handle whole bins. Reversing
longitude under reflection adds an independent kernel constraint. The
implemented force holds bilinear interpolation weights fixed. Even away
from the poles, let :math:`w(R)` collect the interpolation weights on a
fixed set of corners and :math:`E(R)=H(R,w(R))`. The missing response is

.. math::

   F_{\mathrm{AD}}+\nabla_R E = (D_R w)^{\mathsf T}\partial_w H.

To isolate this term in a finite difference, first hold the ambiguous
polar rows fixed, then hold every row fixed. The second comparison tests
the partial derivative computed by the force layer.

A smooth
quaternion normalization
:math:`q/\sqrt{\|q\|^2+\epsilon^2}` has norm below one for positive
:math:`\epsilon`, leaving exact frame orthogonality to be justified.
The spherical activation hypothesis covers none of these operations.
Training masks also require a joint action on samples and atoms.
Inspect the model in the intended training or evaluation mode.

For scalar ``dropout`` and the two masks of ``mps_phase`` the training
report records a ``mask_contract`` on the affected value. For a row
permutation :math:`P` and realized mask :math:`M` the pathwise law is

.. math::

   (PM)\odot(PX)=P(M\odot X).

Hold each mask fixed under a spatial rotation and reindex it with its
rows for a permutation. Replaying the seed after reordering can assign
the same draw to a different atom. A joint mask law invariant under
row permutations, such as independent Bernoulli draws with a common
probability, gives equality in distribution locally. Two independent
executions can still differ. The checker records ``conditional`` in
training. Evaluation with dropout disabled removes this premise.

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

What the reverse program computes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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

   from enerzyme.models.mp.recipe import require_gradient_consistency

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
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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

Trace a coordinate derivative
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Start with the energy operands. For example, the following query separates
the discrete assignment of atoms to fragments from the coordinates that
determine a fragment distance.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import analyze_symmetry

   report = analyze_symmetry(build_model("visnet_lsrm", verbose=0).eval())
   ad = report["derivatives"]
   for key, state in ad["coordinate_activity"].items():
       node = report["values"][key]
       if node["rule"] == "fragment" and node["operation"] in ("membership", "input"):
           print(key, state, node["inputs"])

``tracked`` means that a continuous input path from ``Ra`` exists in
the source graph. Its derivative can still vanish. ``fixed`` covers
external data held constant and quantities computed from those data alone.
``discrete`` marks derived indices and masks held fixed on the current
branch. ``unknown`` flags missing information. Every live operand still
needs its own derivative contract. The labels describe structural dependence
even when a reverse rule drops a term.

**Embedding and readout.** A species table and the totals :math:`Q_b,S_b`
are fixed under coordinate differentiation. With fixed keys and values,
an electronic embedding can still depend on an incoming feature :math:`h_i`.
For queries :math:`q_i=W_q h_i+b_q` and molecular keys :math:`k_b`, the
softplus variant uses

.. math::

   a_i=\operatorname{softplus}(q_i^\mathsf{T}k_b/\sqrt d),\qquad
   t_i=\frac{a_i}{\epsilon+\sum_{j\in b}a_j}\,v_b .

Both occurrences of :math:`a` contribute to the derivative. A molecule's
row is selected by its label, even when atoms from different molecules
are interleaved. In SO3LR the learned Hirshfeld volumes :math:`h` feed the
dispersion term. Its gradient includes
:math:`(D_R h)^\mathsf{T}\partial_h E_{\rm disp}` in addition to the
direct distance response.

**Fragments and neighbor caps.** For a fixed assignment :math:`g(i)`,
let :math:`w_i` be one or the atomic number. In uncentered coordinates

.. math::

   c_g=\frac{\sum_{i:g(i)=g} w_i R_i}{W_g},\qquad
   W_g=\sum_{i:g(i)=g}w_i,\qquad
   \frac{\partial c_g}{\partial R_i}=
      \mathbf{1}_{g(i)=g}\frac{w_i}{W_g}I_3 .

If the input is centered first, subtract the derivative of the molecular
mean. This cancels in :math:`c_g-R_j` when both points belong to the same
molecule. Cached membership and edge indices are safe to reuse on this
branch only if the centers and offsets are recomputed from live positions.
When the closest :math:`K` sources are kept, a strict gap
:math:`r_{(K)}<r_{(K+1)}` suffices for a unique retained subset. At a tie,
reordering can exchange two sources with different features. The checker
requires corresponding selected rows for atom permutation, even under the
exact spherical activation hypothesis.

For a fixed padding mask let :math:`p` be the softmax over logits with
invalid entries replaced by a constant. The reduction uses
:math:`y=\sum_{j\ {\rm valid}}p_j v_j`. For valid :math:`i`,
:math:`\partial y/\partial z_i=p_i(v_i-y)`. Invalid logits and values
have zero response, including on an entirely padded row.

**Screened repulsion.** A directed ZBL contribution with fixed species
and distance :math:`r` has a constant prefactor :math:`C`, a screened
sum :math:`\Phi(r)=\sum_k c_k\exp(-b_k r/a)`, a clamped denominator
:math:`s=\max(r,\delta)` and window :math:`w`. On a smooth branch,

.. math::

   U=C\frac{w\Phi}{s},\qquad
   U'=C\left(\frac{w'\Phi+w\Phi'}{s}-\frac{w\Phi s'}{s^2}\right).

The report records an upstream window, an internal radial window or a
covalent-radius envelope. With a second smooth switch the product rule
applies to both factors. Omitting a silent pair preserves the first
derivative where both its window and window derivative vanish.

**Axial charts and switching surfaces.** In E2Former-V2, rotate a
nonzero centered vector :math:`p` to the central axis, couple its order-zero
component and undo the rotation. Near either pole first apply the proper
rotation :math:`A(x,y,z)=(y,x,-z)`. If :math:`R` aligns :math:`Ap`, the
input action is :math:`D^\ell(R)D^\ell(A)`. Any residual roll cancels
through the order-preserving coupling. This avoids differentiating a
singular Euler angle at a nonzero pole.

At the origin differentiating the norm alone would give zero. For
canonical degree-one Clebsch–Gordan paths, the full product :math:`T(p,h)`
is bilinear in the position and the feature :math:`h`. The implementation
uses the identity

.. math::

   T(p,h)=T(p+e_y,h)-T(e_y,h),\qquad
   \mathrm{d} T(0,h)[u,v]=T(u,h).

The shifted frame stays regular. The second term is the unrotated sparse
order-zero coupling, with the same feature dependence as the first term
at zero. Both terms participate in AD. The checker compares the live path
indices, multiplicities and frozen coefficients with the canonical tables
before using this argument. As elsewhere, this proof treats the standard
tables as ideal mathematical coefficients. It gives no rounding error bound.

Check ``continuity.sites`` before interpreting a finite difference.
For example, ``vector_norm`` in ``max_min`` mode depends on the smallest
and largest channel norms. A change of extremal channel can change the
slope even when every neighbor and fragment stays fixed. Compare successively
smaller steps on the same branch before attributing a discrepancy to AD.

Differentiate angular products and polar fields
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Edge views.** In GemNet, ``topology.views.main`` records the selected
rows. GemNet-Q adds ``topology.views.bridge``. The strict subgraph cutoff
and the multiplicity of each spherical degree must match the radial
provider. For a fixed row map :math:`\sigma`,

.. math::

   b_{e n}=B_n(r_{\sigma(e)}),\qquad
   \mathrm d b_{e n}=B'_n(r_{\sigma(e)})\,\mathrm d r_{\sigma(e)}.

The index is discrete. The distances, angles and dihedrals remain live.
The reverse of a gather adds contributions at repeated indices. A
mirrored GemNet-OC view additionally needs reverse-complete edges and
identical radial values on the two orientations. A cap can discard just
one of them, even without a distance tie.

For ``basis_projection``, let :math:`B_{e\ell n}` denote the radial basis.
The shared case broadcasts :math:`B_{en}` over :math:`\ell`. Given an
angular row :math:`A_{t\ell}`, message :math:`X_{ts}` and destination
:math:`\tau(t)`, ``angular_bilinear`` computes

.. math::

   R_{ei\ell}=\sum_n B_{e\ell n}P_{\ell n i},\qquad
   S_{e\ell s}=\sum_{t:\tau(t)=e} A_{t\ell}X_{ts},\qquad
   Y_{eo}=\sum_{i,\ell,s}W_{sio}R_{ei\ell}S_{e\ell s}.

At fixed parameters the two product rules are
:math:`\mathrm dY=W[(\mathrm dR)S+R\,\mathrm dS]` and
:math:`\mathrm dS=\sum_t[(\mathrm dA_t)X_t+A_t\,\mathrm dX_t]`
on each destination. Packing the neighbor rows must preserve these
sums, including zero rows. ``variance_scale`` multiplies both value and
response by the same frozen scalar. ``channel_outer`` differentiates
:math:`u\otimes v` as :math:`\mathrm du\otimes v+u\otimes\mathrm dv`.

**Spherical Bessel factors.** Upward recurrence can magnify cancellation
when the argument is small compared with the degree. For
:math:`|z|<\max(1,\ell)` and :math:`\ell\leq 8` the implementation
truncates the regular series

.. math::

   j_\ell(z)=\frac{z^\ell}{(2\ell+1)!!}
     \sum_{k\geq0}t_k,\qquad t_0=1,\qquad
   t_k=\frac{-z^2t_{k-1}}{2k(2\ell+2k+1)} .

At higher degrees in the same region it uses downward recurrence for
:math:`F_\ell=(2\ell+1)!!\,j_\ell(z)/z^\ell` with its regular limit at
zero. The recurrence and normalization are

.. math::

   F_{\ell-1}=F_\ell-\frac{z^2 F_{\ell+1}}{(2\ell+1)(2\ell+3)},\qquad
   z^2 F_0^2+(F_0-z^2 F_1/3)^2=1.

The identity follows from :math:`zF_0=\sin z` and
:math:`F_0-z^2F_1/3=\cos z`. It avoids division at a zero of
:math:`j_0`. Both numerical branches receive safe arguments before
selection. This matters for force training because an unused division
by zero can still contaminate a backward pass. The checks at zero
include :math:`j'_1(0)=1/3`, :math:`j''_0(0)=-1/3` and
:math:`j''_2(0)=2/15`. These are checks of the radial factor alone.
Coincident atoms can still make the direction or envelope singular.
The source contract gives no bound on truncation or roundoff.

**Symmetric products.** In one feature channel, let :math:`U_{\nu p}`
be the fixed order-:math:`\nu` coupling on path :math:`p`. With
conditioning vector :math:`a` and trainable weights :math:`W`,

.. math::

   y=\sum_{\nu=1}^{K}\sum_p w_{\nu p}
       U_{\nu p}[x,\ldots,x],\qquad
   w_{\nu p}=\sum_e a_e W_{e\nu p}.

For each term the differential includes
:math:`(\mathrm d w_{\nu p}) U_{\nu p}[x,\ldots,x]` and one copy
with :math:`\mathrm dx` in each of the :math:`\nu` input positions.
An integer species lookup is equivalent for fixed one-hot attributes.
Continuous conditioning needs the weight response too. The built-model
check matches the channel reshape and the stored coupling tables at
every order against the canonical Clebsch–Gordan construction. The
MACE readout sums scalar projections of the ordered feature taps.

**Finite polar updates.** For each graph and spin separately, let
:math:`T_\pm=(Q\pm S)/2`, :math:`q_i` be the proposed monopole and
:math:`f_i` the predicted Fukui weight. The balance step leaves higher
moments unchanged. For :math:`s=\sum_i f_i\ne0` and fixed totals,

.. math::

   w_i=f_i/s,\qquad q'_i=q_i+w_i(T-\sum_j q_j),\qquad
   \mathrm d w_i=(\mathrm d f_i-w_i\sum_j\mathrm d f_j)/s,

   \mathrm d q'_i=\mathrm d q_i-w_i\sum_j\mathrm d q_j+
                (T-\sum_j q_j)\,\mathrm d w_i .

The implementation substitutes a denominator of one at zero. Conservation
and continuity at that switch need separate checks. Small nonzero sums
can amplify errors. With density :math:`p_k` and field :math:`V_k=G(R)p_k`,
every update uses
:math:`\mathrm dV_k=(\mathrm dG)p_k+G\,\mathrm dp_k`. A cached projection
must preserve both terms. ``PolarFieldLayer`` performs a fixed number of
updates, so the chain rule traverses each one without a stationarity
assumption. Coulomb energy uses the final density :math:`p_K`. The
nonlocal head normally consumes :math:`(p_K,V_K)`. With
``published_s_readout`` and :math:`K>0` it consumes
:math:`(p_0+p_K,V_{K-1})`.

Inspect the actual dependencies of one model with

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import analyze_symmetry, require_gradient_consistency

   model = build_model("mace_polar", verbose=0).eval()
   report = analyze_symmetry(model)
   require_gradient_consistency(report)
   ad = report["derivatives"]
   print(ad["force_equivariance"]["rotation"])
   for key, node in report["values"].items():
       if key in ad["coordinate_activity"] and node["operation"].startswith("polar_"):
           print(key, node["inputs"])

The new named preset selects the analytic kernel. The legacy displaced
kernel uses fixed laboratory axes and assumes a different component
order from the trainable Core. Its energy can have a consistent gradient
while the rotation check returns ``unknown``. The analytic kernel supports an isotropic proof with
matching multipoles and equal gains within each magnetic multiplet.
Changing the kernel can change checkpoint predictions.

Differentiate Cartesian densities and nonlocal fields
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The table used by a contraction matters as much as its tensor shape.
The model checker compares the live Cartesian powers, shell indices,
multiplicities and invariant contraction tables with their canonical
values. It checks the paths, channel widths and scalar readouts used by
the corresponding source program. These checks assume a faithful
lowering and fixed parameters for coordinate differentiation.

**Which inputs carry a derivative?** In REANN, write :math:`v_{ij}`
for the edge vector, :math:`r` for its length, :math:`f` for the edge
window and :math:`k` for a radial channel. The species of sender
:math:`j` selects the Gaussian center and exponent. On the first step,

.. math::

   P_{ij\ell k}=f(r)e^{a_{Z_jk}(r-b_{Z_jk})^2}v_{ij}^{\otimes\ell},
   \qquad \psi_{i\ell k}=\sum_j c_{jk}P_{ij\ell k},
   \qquad z_{i\ell t}=\sum_k W_{\ell kt}\psi_{i\ell k}.

The invariant density :math:`\rho_{it}=\sum_\ell\|z_{i\ell t}\|_F^2`
has differential :math:`2\sum_\ell\langle z_{i\ell t},\mathrm d z_{i\ell t}\rangle_F`.
EquiREANN updates :math:`P_{ij}\leftarrow P_{ij}+f(r)\psi_j`. Both
the window and the sender orbital contribute to the response. If a
power with axis counts :math:`(a,b,c)` occurs
:math:`m=\ell!/(a!b!c!)` times, retaining one copy scaled by
:math:`\sqrt m` preserves the norm and its derivative through shared
linear maps. The ordered implementation needs no multiplicity table.

``power_filter`` and ``shell_filter`` use a typed operand only to
construct a parameter bank. That edge appears under ``layout_inputs``.
The numerical density reaches the contraction separately. Inspect the
two paths with

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import analyze_symmetry

   report = analyze_symmetry(build_model("cace", verbose=0).eval())
   activity = report["derivatives"]["coordinate_activity"]
   for key, node in report["values"].items():
       if key in activity and node["operation"] in {"shell_filter", "shell_mix"}:
           print(key, activity[key], node["inputs"], node.get("layout_inputs", []))

**CACE and CAMP.** In CACE the shell map acts on radial indices.
For a Cartesian multi-index :math:`m` and channel :math:`c`,
:math:`B_{umc}=\sum_k W_{|m|kuc} A_{kmc}`.
Each invariant is a polynomial in the mixed density. Differentiate
every occurrence, including repeated factors. For example,

.. math::

   I=\sum_{abc} B^{(1)}_a B^{(2)}_{bc} B^{(3)}_{abc},
   \qquad
   \mathrm d I=\sum_{abc}\big[
   (\mathrm dB^{(1)}_a) B^{(2)}_{bc} B^{(3)}_{abc}
   +B^{(1)}_a(\mathrm dB^{(2)}_{bc}) B^{(3)}_{abc}
   +B^{(1)}_a B^{(2)}_{bc}(\mathrm dB^{(3)}_{abc})\big].

Likewise, a shell gate :math:`gA` contributes
:math:`g\,\mathrm dA+A\,\mathrm dg`, even for a distance-dependent
decay :math:`g=p f(r)e^{-sr}`. The separate ``density_normalize``
instruction divides by :math:`\alpha+\beta d` and replaces an exact
zero divisor by :math:`10^{-9}`. This gives no neighborhood bound.

.. _recipe-switch-controls:

CAMP contracts all indices of a lower-rank feature with the leading
indices of another tensor. For contracted indices :math:`a` and free
indices :math:`b`, a path sum has response

.. math::

   \mathrm dY_{bc}=\sum_{p,a}w_{pc}
       \left[(\mathrm dA_{pac})B_{pabc}+A_{pac}(\mathrm dB_{pabc})\right].

All uses of a shared partial contraction contribute to its adjoint.
The radial gate has the form
:math:`g_p(r)=h_p(\sum_n C_{Z_iZ_jn} f(r) T_n(r/r_c))`.
At the cutoff the input to the biased MLP :math:`h_p` vanishes.
Its output :math:`h_p(0)` can be nonzero. Dropping that edge can
therefore change the energy even when the one-sided forces vanish.
The `published CAMP projection <https://github.com/wengroup/camp/blob/0a21e98da73de98969868ff3379efaf0b49aee46/src/camp/model/atomic_moment.py#L164-L208>`_
also applies its MLP after the radial envelope. The local checkout
control below tests this ordering with independent initializations.

**TensorNet2.** For the :ref:`charge update <eq-field>`, let
:math:`D=Q-\sum_j q_j` and :math:`S=\sum_j w_j>0`. With fixed
:math:`Q` and :math:`\epsilon=10^{-6}`,

.. math::

   \mathrm dq'_i=\mathrm dq_i+
     \frac{D\,\mathrm dw_i-w_i\sum_j\mathrm dq_j}{S+\epsilon}
     -\frac{w_i D\sum_j\mathrm dw_j}{(S+\epsilon)^2},
   \qquad Q-\sum_i q'_i=\frac{\epsilon D}{S+\epsilon}.

For :math:`Q=1`, two zero input charges and weights :math:`(s,0)`,
the output sum is :math:`s/(s+\epsilon)` for :math:`s>0`. At zero
the legacy uniform fallback gives one. This branch is specific to
Enerzyme. ``charge_balance: damped`` follows TorchMD-Net even at zero.
``charge_balance: uniform_prior`` instead adds :math:`\epsilon/N` to each
numerator. For this mode replace :math:`w_i` by :math:`w_i+\epsilon/N` in
the differential, keeping :math:`S` unchanged. The charge deficit vanishes
in real arithmetic. The fixed-branch check alone does not certify
conservation or continuity across a switch.
``WeightedCoulombEnergy`` depends on both charge channels and distances.
The all-to-all path differentiates positions within each molecule.
The directed path reads the supplied long-range distances, including
image shifts.

**ViSNet-PiMA.** The discrete edge selection and the continuous
kernel are separate nodes in the report. For :math:`0<r<r_c`,
:math:`u=v/r`, the charge–dipole operator and field differential are

.. math::

   K(v)=\begin{pmatrix}
   1/r & u^\top/r^2\\
   -u/r^2 & (I-3uu^\top)/r^3
   \end{pmatrix},
   \qquad
   \mathrm dF_i=\sum_j[(\mathrm dK_{ij})M_j+K_{ij}\,\mathrm dM_j].

The dipole-only path keeps the lower right block. The kernel is zero
at a self pair and outside the open radial interval. Dense storage
sums repeated images into a block. Sparse storage sums their messages.
Both need the displacement response for every active image, even
when several iterations share one operator. Detaching the operator
preserves the field value and loses the first term in the differential.
The hard truncation permits a jump at the cutoff.

**Optional switching windows.** Set ``switch_width: 1.0`` on the
``CAMPRadial`` layer or the recipe's ``multipoles`` mapping.
The named ViSNet-PiMA Core accepts ``pima_switch_width: 1.0``.
Widths use the same length unit as the cutoff. Zero preserves the
original behavior. For :math:`0<w\le r_c` define

.. math::

   t=\mathrm{clip}((r_c-r)/w,0,1),\quad s=t^3(10-15t+6t^2),\qquad
   \frac{\mathrm ds}{\mathrm dr}=-30t^2(1-t)^2/w .

Use :math:`s g_p` after each biased path projection or :math:`sK` on the
whole interaction block (including induction). The derivative of the
latter is :math:`s\,\mathrm dK+K\,\mathrm ds`. The factor and its first
two derivatives vanish at the outer boundary. This gives a local
:math:`C^2` extension by zero for smooth bounded gates and kernels there.
It leaves other sites such as maximum-based normalization, coincident
atoms, earlier graph caps and separate short-range cutoffs to check.
This is a change to the potential. A narrow band can introduce large
forces because :math:`\max|s'|=15/(8w)`. Choose it before fitting or
revalidate energy and forces throughout the band.

**Reproduce the boundary controls.** From a source checkout run

.. code-block:: bash

   python -m scripts.audits.switches camp --seed 105
   python -m scripts.audits.switches charge
   python -m scripts.audits.switches field
   python -m scripts.audits.switches visnet_pima --backend recipe

Use ``--source PATH`` on the first three commands in the corresponding
publisher environment to run the pinned control. Supply a trusted local
repository. See ``scripts/audits/switches.py`` for exact revisions.
In the ViSNet-PiMA sources we check the
`dipole operator <https://github.com/WangGroup-AI/AI2BMD/blob/6ce79abfdf8747e674012822a0288966119bb8ff/code/ViSNet-PIMA_test_on_Chig_and_MD22/visnet/models/utils.py#L141-L203>`_
at 100 Å and the
`unmasked charge branch <https://github.com/WangGroup-AI/AI2BMD/blob/6ce79abfdf8747e674012822a0288966119bb8ff/code/AI2BMD-PIMA_train/visnet/models/visnet_block.py#L186-L210>`_
at 30 Å. On an axial pair, the largest matrix entries just inside
are :math:`2/r_c^3` and :math:`1/r_c` respectively. The packaged
15 Å example has a different radius. These are local kernel tests.
No inference about a trained publisher model follows from them.

The end-to-end control moves two dimers rigidly so one separation
crosses :math:`r_c\pm10^{-9}` Å. In six untrained CPU FP64 CAMP
examples (seeds 105, 318, 83, 117, 170 and 314), the Enerzyme energy
gap ranged from 0.0020 to 0.0099 model units. With a 1 Å taper the gap
rounded to zero in all six. Within the switching band the largest sampled
force change relative to the same untapered weights was 0.0262 in
Frobenius norm. The separate upstream CAMP runs had gaps between 0.00028
and 0.0024 in their own units. The two sets use different parameters.

Differentiate triplets, local orders and Cartesian moments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Selected rows.** In DPA3 the edge and angle windows depend on
distance. The receiver pairs also depend on distance through a strict
angle cutoff. Let :math:`G(R)` be a row selection matrix on a fixed
branch. Then

.. math::

   Y=G(R)X(R),\qquad \mathrm dY=G\,\mathrm dX,\qquad
   \bar X=G^\top\bar Y .

Repeated indices add their adjoints. A species-only input remains
fixed, whereas a gathered displacement carries a coordinate response.
The trace records the incidence as ``selection`` with rule ``triplets``.
The window values have separate paths. The switching surface remains
open even if a smooth window happens to vanish there. The
``layout_inputs`` entry lists inputs used only to choose a dtype.

**Signed radial frequencies.** DPA4 and DPA4C use a trainable
frequency :math:`w`. The Bessel branch before windowing satisfies

.. math::

   B(r,w)=w\,\operatorname{sinc}(wr/\pi)=\frac{\sin(wr)}{r},
   \qquad B(0,w)=w,\qquad \partial_w B=\cos(wr),\qquad
   \partial_{rr}B(0,w)=-w^3/3 .

Here sinc uses a normalized argument. Near zero the implementation
uses :math:`1-t^2/6+t^4/120-t^6/5040` for :math:`t=wr` with
:math:`|t|<10^{-2}`. The absolute truncation error in the sinc factor
is at most :math:`|t|^8/9!` before rounding. A positive floor on the
signed denominator would destroy the even symmetry of the sinc factor.
Checkpoints with negative frequencies can therefore give different
predictions after this fix. DPA4 windows the basis. DPA4C applies its
window after forming the radial and chemical amplitudes.

**Local orders.** For each retained order :math:`m` the DPA4 mixer
generates a kernel from the radial rows of order zero. In the
factorized channel case, with the edge index suppressed,

.. math::

   K_{mioc}=\sum_a [\operatorname{vec}(R_0)W]_{mioa} U_{ac},
   \qquad
   \mathrm dY_{\pm m,oc}=\sum_i
   \left(K_{mioc}\,\mathrm dX_{\pm m,ic}
        +X_{\pm m,ic}\,\mathrm dK_{mioc}\right).

Both signs share a kernel. Only one block is present at zero order.
The audit checks the live scatter indices, degree tables and focus
layouts. For ``degree_rms`` the scalar channels are centered before
forming the degree-balanced mean square :math:`\nu`. The response of
:math:`\max(\nu,\epsilon)^{-1/2}` vanishes below the floor and equals
:math:`-\mathrm d\nu/(2\nu^{3/2})` above it.

**Returning to global coordinates.** With truncated orders, the
historical quaternion ``rotate_inv`` gain violates the local rotation
contract even under the ideal spherical activation assumption.
See :ref:`eq-rotation` for an explicit counterexample.
The ``inverse_rescale: degree`` option removes this obstruction.
It changes the mathematical model. A local failure can be masked
by zero projections, so test with active weights.

**Attention with a null mass.** For a receiver, focus and head, let
:math:`f_e` denote the envelope, :math:`s_e` a score and
:math:`u_e` a positive source weight (one by default). On active rows,

.. math::

   a_e=e^{s_e} f_e^2 u_e,\qquad b_0=\operatorname{softplus}(b)+\epsilon,
   \qquad Z=b_0+\sum_j a_j,\qquad
   \mathrm d\alpha_e=\frac{\mathrm da_e-\alpha_e\,\mathrm dZ}{Z},
   \qquad \alpha_e=a_e/Z .

Masked rows have zero mass. The stabilizing shift multiplies all
masses including :math:`b_0` by the same factor. Its differential
cancels. The optional source factor uses
:math:`e^{\log \hat u_e}u_e/\hat u_e` with
:math:`\hat u_e=\operatorname{stopgrad}(u_e)>0`. The live ratio
restores the source derivative. DPA4 averages heads and multiplies by
the envelope once more, so the message also receives the outer
window derivative. A denominator epsilon added *after* shifting would
require a separate proof.

The ``derivatives.fp32_reductions`` list identifies live DPA4
attention and degree normalization sites which reduce in FP32 even
when the model uses double inputs. It covers these two operations
only. Sweep the finite-difference step and inspect the two reductions
independently. Agreement with an energy derivative leaves rotation
accuracy unresolved. The finite spherical activation and the smoothed
quaternion frame require separate symmetry premises.

**Cartesian moments.** The named DPA4C path reads the cached direction
:math:`v/\sqrt{v^\top v+\epsilon^2}` when available. Inline harmonics
compute it from their displacement input. For degree-one probes
:math:`v_i` and symmetric traceless matrices :math:`Q_k` the two
outputs of the specialized contraction before packing are

.. math::

   C_{ijk}=-v_i^\top Q_k v_j/\sqrt5,\qquad
   P_{kj}=\|Q_k v_j\|^2,\qquad
   \mathrm dP_{kj}=2(Q_k v_j)^\top[(\mathrm dQ_k)v_j+Q_k\,\mathrm dv_j].

Each occurrence of a repeated vector contributes to the derivative of
:math:`C`. The remaining cubic contractions check their live Gaunt
tables and packing offsets. A fixed calibration divides each response
by a finite nonzero channel scale. HyFF uses an orthonormal basis of
symmetric traceless matrices. The identities
:math:`\operatorname{tr}(Q^3)=3\det Q` and
:math:`\mathrm d\operatorname{tr}(Q^3)=3\operatorname{tr}(Q^2\,\mathrm dQ)`
hold even at singular matrices.

**Sparse couplings.** For a pair of input slots and a fixed coupling
tensor :math:`C`, write :math:`B_C(x,y)_k=\sum_{ij}C_{ijk}x_i y_j`.
The response of a weighted path is

.. math::

   \mathrm d(w B_C)=B_C(x,y)\,\mathrm dw
    + w B_C(\mathrm dx,y)+w B_C(x,\mathrm dy).

An input used twice contributes both terms. The source checker inspects
the live degree layouts, channel groups, coupling tables, path order and
channel roll. For grouped products, the cyclic permutation acts only on
channels. The pullback applies its inverse. A linear map conditioned on
species :math:`z` has coordinate response :math:`W_z\,\mathrm dx` at
fixed species. For directed edge energies the receiver reduction is

.. math::

   E_i = \frac{\sum_{e:\,i(e)=i} E_e}{\sqrt{a\,s}},
   \qquad s=\begin{cases}2 & \text{pair symmetry enabled},\\
                          1 & \text{otherwise}.\end{cases}

Here :math:`a` is the configured average neighbor count. Atomic numbers
supply the output length at this step. Each incoming edge receives the
same scaled adjoint for its center. See :doc:`recipe_preservation` for
the separate checks of optimized contractions.

**GRACE radial and density branches.** The optional spherical Bessel
basis uses :math:`a=\sqrt{2/r_c}` and :math:`k=n\pi/r_c`. Near zero,

.. math::

   a\frac{\sin kr}{r}
      =ak\left(1-\frac{(kr)^2}{6}+\frac{(kr)^4}{120}
                -\frac{(kr)^6}{5040}+O((kr)^8)\right),
   \qquad b_n''(0)=-ak^3/3.

Using the common sinc expansion avoids cancellation of the first
derivative and preserves curvature at zero. The optional Finnis–Sinclair
head uses :math:`h(x)=\operatorname{sign}(x)\max(|x|,\epsilon)^p`
for fractional powers. Its derivative is zero for
:math:`0<|x|<\epsilon` and :math:`p|x|^{p-1}` outside the floor.
The one-sided limits at zero are :math:`\pm\epsilon^p`. A nonzero
coefficient can therefore produce a jump. The gradient certificate
covers open branches and leaves continuity across these sites unresolved.

.. _residual-response:

Differentiate residuals, projections and dispersion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A block :math:`h'=h+g(h)` has pullback
:math:`\bar h=\bar h'+J_g(h)^\top\bar h'`, including the identity term.
A direct scalar head can consume several states. The two rules are

.. math::

   y_{\rm block}=\sum_t f_t(h_t),\qquad
   y_{\rm tap}=f\left(\sum_t m_t h_t\right).

Each tap contributes its own pullback in addition to the recurrent
path. A realized keep mask :math:`m_t` is fixed for a coordinate
derivative. The checker inspects the live stacks, skips, heads and
ordered inputs in named models and inline recipes.

For the exponential Gaussian basis let :math:`p=\exp(-ar)`, with
positive decay rate :math:`a`. For envelope :math:`c(r)` and optional
weighting :math:`s\in\{0,1\}` the basis and its radial response are

.. math::

   b_k=c(r)p^s\exp[-w_k(p-\mu_k)^2],\qquad
   \mathrm db_k=p^s\exp[-w_k(p-\mu_k)^2]\,
     \big[\mathrm dc+c(-sa+2aw_k p(p-\mu_k))\,\mathrm dr\big].

The Bernstein bank in stored channel order uses
:math:`B_v=\binom{n}{v}p^{n-v}(1-p)^v`. Here :math:`p=r/r_c`
inside the ordinary cutoff and :math:`p=\exp(-ar)` for the exponential
bank. Apply the cutoff and optional weight separately. Evaluating a
zero exponent through a logarithm can produce NaNs at zero distance.
A small positive input can also corrupt curvature. Enerzyme evaluates
powers 0, 1 and 2 directly and masks zeros before taking logarithms of
higher powers. Higher powers and their first two derivatives vanish
at zero. This argument covers two derivatives in the **distance**
variable. The Cartesian distance at coincident atoms has its own
singularity. A regression test with no envelope or weighting uses

.. math::

   \sum_{v=0}^{15}(v+1)B_v=16-15p.

The D4 contribution depends on distances **and** predicted charges.
With :math:`z_i` the charge-scaled weights of the reference environments,
:math:`T` the reference table, :math:`D_{ij}` the damping factor and
:math:`H` the energy unit conversion, the directed-pair expression is

.. math::

   E_i=-\frac{H}{2}\sum_j D_{ij} z_i^\top T_{Z_i Z_j}z_j,\qquad
   \mathrm dz_i=\partial_Q z_i\,\mathrm dQ_i+
       \partial_{\rm CN} z_i\sum_j\mathrm d\,{\rm CN}_{ij}.

The pullback includes both endpoints and the damping derivative.
Grouping by species reuses the projection on the first endpoint.
Coordination normalization and effective charge branches switch at
:math:`10^{-8}`. Matching across thresholds and cutoffs remains open.

In vector rejection the second input can be non-unit and channel
dependent. Each channel satisfies

.. math::

   y=x-(x^\top d)d,\qquad
   \delta y=\delta x-
       (d^\top\delta x+x^\top\delta d)d-(x^\top d)\delta d.

Both occurrences of :math:`d` contribute. The learned scalar sum
:math:`\sum_t w_t y_t` retains repeated inputs. Its pullback adds
:math:`w_t\bar y` for every occurrence.

.. _spookynet-isolation:

SpookyNet and molecule isolation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For exact attention define :math:`s_{ij}=q_i^\top k_j`, molecule
:math:`b(i)` and :math:`M_b=\max_{b(i)=b(j)=b}s_{ij}`. Batching must
preserve the single-molecule formula

.. math::

   a_{ij}=\mathbf 1_{b(i)=b(j)}\exp[(s_{ij}-M_{b(i)})/\sqrt d],
   \qquad y_i=\frac{\sum_j a_{ij}v_j}{\sum_j a_{ij}+\epsilon}.

An additive :math:`\epsilon` makes the shift observable. Mask foreign
pairs before the maximum and exponential. The default random-feature
path uses :math:`U=X\Omega/d^{1/4}` and

.. math::

   \phi_{ic}=\frac{\exp(U_{ic}-\|X_i\|^2/(2\sqrt d)-M_i)+10^{-4}}{\sqrt m}.

Queries use a row maximum. Keys use the maximum over all features
and atoms **of their own molecule**. Zero-filled foreign scores would
raise a negative maximum to zero. The shifts stay in the derivative
graph. At ties a selected subgradient does not imply differentiability.

To check a three-row example on CPU, run

.. code-block:: console

   python -m scripts.audits.check_spookynet_batch
   python scripts/audits/check_spookynet_batch.py --upstream /path/to/SpookyNet

The `reference attention <https://github.com/OUnke/SpookyNet/blob/d57b1fc02c4f1304a9445b2b9aa55a906818dd1b/spookynet/modules/attention.py#L70-L117>`_
and the historical Enerzyme implementation both changed the first
molecule's output in this example. The maximum absolute changes were
1.32 for exact attention and 0.134 for random features in FP64.
The exact path also produced a nonzero derivative with respect to the
second molecule. The fix preserves parameter names and the formula for a
single molecule. Batched predictions can change. The bundled reference
CH2 example, evaluated as a singlet alone and with a triplet, had positive
key maxima in all three blocks. Its energy change was below
:math:`4\times10^{-15}` even before the fix. This witness gives no
estimate of failure frequency in trained models.

.. _slot-phase-response:

Separate a correct gradient from a scalar rotation law
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

BiKNN defines a discrete ordering of neighbor slots. Hold the selected
indices, image choices and padding fixed on each smooth branch. Recompute
distances, soft ranks, envelopes and harmonics on that branch.
For a slot gather :math:`y_s=x_{i(s)}` the adjoint is
:math:`\bar x_i=\sum_{s:i(s)=i}\bar y_s`. Reverse ordering pulls back
through the inverse permutation. The bias of global node attention is

.. math::

   b_{ijh}=\log\left(\operatorname{softplus}
         \left(\sum_k w_{hk}\operatorname{sinc}(\omega_k r_{ij})\right)+10^{-6}\right),
   \qquad \operatorname{sinc}(x)=\sin(x)/x.

At zero use the continuous extension 1. A shared normalization inside
the logarithm adds a constant per head that cancels in softmax. On valid
entries, weights :math:`a` for logits :math:`s` have response
:math:`\mathrm da_i=a_i(\mathrm ds_i-\sum_j a_j\,\mathrm ds_j)`.
This retains the distance dependence of the bias and the directional
dependence of slot attention.

The raw AllScAIP input block can pass a degree-one component into a
scalar channel. Two reverse unit bonds and a ReLU give the scalar sum
:math:`\sqrt{3}\,|u_x|` for selected weights. A quarter turn in the
:math:`xy` plane changes it from :math:`\sqrt{3}` to zero. The degree-zero
control stays at 2. This local witness also runs against the
`fairchem input block <https://github.com/facebookresearch/fairchem/blob/10e9bdc272e13e5cf98d78fb188553f663d9cb12/packages/fairchem-core/src/fairchem/core/models/allscaip/modules/input_block.py#L126-L135>`_.
Use ``equivariant_mode: true`` for the invariant input path in Enerzyme.
Its degree-wise contractions and norms have a different parameter layout.
Slot order, ties and padding still require a permutation check.

AlphaNet uses real channels to carry complex scalar phases. In a chart
away from zero and the negative real branch cut, write :math:`z=x+iy`.
The phase, rotary update and normalized temporal contraction obey

.. math::

   \mathrm d\arg z=\frac{x\,\mathrm dy-y\,\mathrm dx}{x^2+y^2},
   \quad \mathrm d(ze^{i\theta})=e^{i\theta}(\mathrm dz+iz\,\mathrm d\theta),
   \quad u_k=\sum_{i,l}K_{ikl}h_i q_l,\quad q'_k=\frac{u_k}{\max(|u_k|,\epsilon)}.

Above the floor, differentiate the denominator using
:math:`\mathrm d|u|=\operatorname{Re}(\bar u\,\mathrm du)/|u|`.
Below the floor the denominator is constant. The real and imaginary
dropout masks in the phase block are fixed separately for the pullback.
The pathwise comparison must transport each of them to the corresponding
edge in the transformed graph.

The `reference FTE <https://github.com/zmyybc/AlphaNet/blob/621bc5f38e92e73f3c018f428841af43b778e3c8/alphanet/models/alphanet.py#L379-L405>`_ and the compatibility setting
``fte_scalarization: l1`` use :math:`\sum_a |v_a|`. A 45-degree rotation
of :math:`(1,0,0)` changes this scalar from 1 to :math:`\sqrt{2}`.
A one-channel transition with output :math:`\operatorname{SiLU}(s)/\sqrt{2}`
then changes by 55.6% relative to the original output. Enerzyme defaults
to ``l2``, which uses :math:`\sqrt{\sum_a v_a^2+\epsilon}`. Changing this
setting changes the function represented by existing weights.

Run the following pairs in the respective environments. Both reference
tests exercise isolated components with selected weights. Neither
measures a trained model's typical energy or force error.

.. code-block:: console

   python -m scripts.audits.check_allscaip_input
   python scripts/audits/check_allscaip_input.py --fairchem
   python -m scripts.audits.check_alphanet_transition
   python scripts/audits/check_alphanet_transition.py --upstream /path/to/AlphaNet

.. _recipe-planar-projections:

Planar molecules and axial projections
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The edge axis :math:`n` normal to a molecular plane can be perfectly
well defined while :math:`t=v^\mathsf T n=0` for an in-plane vector.
The absolute value in the
`LEFTNet <https://github.com/yuanqidu/LeftNet/blob/504bf78899c21e05c772b1acaa9316c377282731/model.py#L424-L446>`_
and `AlphaNet <https://github.com/zmyybc/AlphaNet/blob/621bc5f38e92e73f3c018f428841af43b778e3c8/alphanet/models/alphanet.py#L545-L555>`_
edge projections is reflection invariant. Its derivative at zero is
undefined. An exactly planar input and a rotated copy with tiny projections
of either sign can therefore give equal energies and very different
forces. Increasing arithmetic precision alone can leave this problem
intact. Check ``derivatives.continuity.axial_cusps`` for affected operations
in a structural report. A listed site is a potential problem. Whether
the composite energy has a cusp depends on its other factors.

For a new model try ``projection_smoothing: 1.e-4`` in the named Core,
or supply it in the optional mapping on each ``frame_pair`` and
``frame_reduce``. A positive width :math:`\delta` in projection units
replaces :math:`|t|` by an even :math:`C^2` function

.. math::

   \phi_\delta(t)=\begin{cases}
       \delta z (15-10z+3z^2)/8,\quad z=(t/\delta)^2 & |t|<\delta,\\
       |t| & |t|\ge\delta.
   \end{cases}

The value and slope vanish at the origin. The curvature there is
:math:`15/(4\delta)`, so very narrow widths can make the forces stiff.
The default width zero preserves existing checkpoints. Compare prediction
drift off the plane before adopting a positive width. Smoothing leaves
frame degeneracies, chart switches and any Cartesian L1 transition
unchanged.

From a source checkout, compare rotations and both sides of a small
displacement normal to the plane with the same initial weights.

.. code-block:: bash

   python -m scripts.audits.planar_frames leftnet --tilt
   python -m scripts.audits.planar_frames alphanet --backend recipe --tilt

Use ``--upstream PATH`` with a trusted checkout of the linked revision
in its own environment. Width zero runs that model unchanged. Positive
widths apply a hook only at the input of the projection MLP. For LEFTNet,
``centered`` uses the negative gradient in centered coordinates,
``gradient`` also differentiates the centering step, and ``md17`` combines
``centered`` with one thousandth of the direct force in the
`training script <https://github.com/yuanqidu/LeftNet/blob/504bf78899c21e05c772b1acaa9316c377282731/main_md17.py#L87-L96>`_
before dataset scaling. These controls use random weights.

Audit one instruction at a time
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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

For a structural negative control, ``test/recipes/test_recipe_contracts.py``
changes a literal in one checked program for every public spelling.
Additional tests exercise well-typed counterexamples including unequal
parities and a component shift before a norm.

Scope and assumptions
~~~~~~~~~~~~~~~~~~~~~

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

For a deterministic polar chart you can also run

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipes/polar_quadrature.yaml \
       --require-symmetry 'E(3)' --require-symmetry gauge

The chart uses the unit bond :math:`u` above the length clamp,
a least-aligned Cartesian axis :math:`h` and
:math:`x=(u\times h)/\|u\times h\|`. Its rows
:math:`(x,u,x\times u)` form a proper orthogonal frame.
Every choice at a tie differs by a transverse roll. The selected rows
are :math:`\ell(\ell+1)+m` followed at each positive order by
:math:`\ell(\ell+1)-m`, each in increasing degree. The radial map
shares a factor across both signs, and the real channel projections
act on both signs identically. The unscaled inverse is the adjoint.
These facts give the cancellation below with ideal coefficients.
The built-model check also inspects the actual row indices. Derivative
claims are restricted to smooth branches.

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
For ``so2_linear``, ``focus_so2_linear`` and ``so2_complex``, choose
:math:`A=0,B=1,z=1`. The two sides are :math:`-i` and :math:`i`.
The checker reports ``violated`` on nonzero orders. Restricting the map
to real weights would remove this obstruction. Additional scalar gates
retain their own premises. A proper rotation or a change of transverse
axes still commutes with the complex map.

Similarly a term of ``rotary_dot`` is
:math:`\operatorname{Re}(\bar q k e^{im\alpha})`. Reflection conjugates
both inputs while the invariant angle stays fixed. At :math:`m=1`,
:math:`q=1,k=i,\alpha=\pi/2` the score changes from :math:`-1` to
:math:`1` before scaling. A tied query and key give
:math:`|q|^2\cos(m\alpha)` and pass the local rule. A local violation
does not predict the size of a discrepancy after the readout.

Check the parity of a coupled path
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The global sphere uses parity :math:`(-1)^\ell` at degree :math:`\ell`.
For a degree-:math:`k` solid harmonic coupled to a degree-one input,
the :math:`1\otimes k\to k` path has parity :math:`(-1)^{k+1}`.
This path is allowed in ``wigner_sum``. Select one neighbor and a
vector perpendicular to the displacement. The coupling is proportional
to the infinitesimal rotation of the harmonic about that vector and is
nonzero. For ``path_mix`` at :math:`k=1` this is a cross product of
two polar vectors, which is axial. A linear map selecting the path gives
the wrong sign in a polar output. Keeping only natural-parity paths
removes this particular obstruction.

In ``spin_convolution`` inversion reverses longitude up to a cyclic
shift on an even grid. Cyclic pooling can still distinguish the two
orientations. Put :math:`(1,2,0,\ldots)` on one latitude and use
the same sequence as one kernel, with all other kernels and biases zero.
The nonzero convolution entries are :math:`(5,2,2)` in one orientation
and :math:`(4,4,1)` in the other. For :math:`s(t)=t/(1+e^{-t})`,

.. math::

   s(5)+2s(2)\simeq8.490 \ne 2s(4)+s(1)\simeq8.587 .

After averaging, a group of :math:`g>1` channels with a single
positive entry :math:`t` normalizes that entry to
:math:`(g-1)t/\sqrt{(g-1)t^2+g^2\epsilon}` at unit gain and zero
bias. This is strictly increasing for positive epsilon. A symmetric
kernel such as :math:`(1,1,0,\ldots)` gives a control. Each witness
concerns the local rule with unrestricted parameters. An eventual energy
can lose sensitivity to the affected component.

Bound the regularized Cartesian frame
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the two quaternion constructions the length entering the chart
matters. To bound the Cartesian part before lifting to Wigner matrices,
pass a verified positive lower bound for the norm of the vector
**entering the quaternion routine**. If the caller already normalized
it, include that caller's Jacobian separately.

.. code-block:: python

   from enerzyme.models.mp.recipe.spherical_bounds import quaternion_frame_bound

   print(quaternion_frame_bound(min_length=1.0))

Let :math:`r=\|v\|\ge d>0`, :math:`u=v/r` and :math:`a` be the target
unit axis. Work in the chart basis, including the signed permutation
on both sides for DPA4. The recipe constructors use the guard
:math:`e=10^{-7}` and :math:`\lambda=r/\sqrt{r^2+k e^2}` with
:math:`k=1` or :math:`2`. Thus :math:`1-\lambda\le\delta=
\min(1,e^2/d^2)`. Use a fixed roll, a fixed sign branch and a smooth
piece of the blend with clamp threshold at most :math:`2e`. Arbitrary
external lengths and independent random rolls need a separate argument.
For the Cartesian matrix :math:`Q` the helper bounds

.. math::

   \|Qu-a\| &\le \min(2,30\delta+20e^2), &
   \|Q^\top Q-I\| &\le 40e^2,\\
   \|D_v(Qu-a)\| &\le (4000\delta+1500e^2)/d, &
   \|D_v(Q^\top Q-I)\| &\le 10000e^2/d,\\
   \|D_v Q\| &\le 79/d.

Use Euclidean vector norms and spectral matrix norms. Each derivative
bound is for a unit input direction. These estimates leave the
degree matrices to :doc:`recipe_wigner_bounds`. Chart switches and
arithmetic roundoff remain separate. A numerical bound does not
upgrade the model's categorical checks.

**Derivation.** For a quaternion :math:`q` set
:math:`H(q)=q(0,u)-(0,a)q`. Both unnormalized chart quaternions
:math:`b_i` solve :math:`H(b_i)=0` at unit input by substitution.
Replacing :math:`u` by :math:`\lambda u` inside their affine formulas
perturbs each by at most :math:`\delta` and its derivative by at most
:math:`3\delta/r`. Consequently :math:`\|H(b_i)\|\le2\delta` and
:math:`r\|D H(b_i)\|\le7\delta`.

Let :math:`n_i=\sqrt{\|b_i\|^2+e^2}`. Write the aligned blend as
:math:`B=\sum_i \pm w_i b_i/n_i`. The major chart has
:math:`n_i\ge1` and weight at least one half. For the minor chart put
:math:`x=(1-|\lambda u\cdot a|)/2` and :math:`t` equal to the larger
of :math:`x` and the clamp threshold. Then
:math:`n_i\ge\max(2x,e)` and :math:`t/n_i\le2`.
The minor smooth-step weight is at most
:math:`\exp(2-1/t)\le4t^2`. Its absolute derivative with respect to
:math:`x` is at most :math:`2\exp(2-1/t)/t^2\le\min(8,20t)`.
These bounds give :math:`\sum w_i/n_i\le5`,
:math:`\sum w_i/n_i^2\le17` and :math:`r\|DB\|\le5+8=13`.
Applying the product rule to :math:`H(B)` gives

.. math::

   \|H(B)\|\le10\delta,\qquad
   r\|D H(B)\|\le(7\cdot5+2\cdot17+8+40)\delta=117\delta.

Sign alignment gives :math:`\|B\|\ge1/3`. After either one or two
normalizations, :math:`q=B/N` with :math:`N^2=\alpha\|B\|^2+\beta`,
where :math:`(\alpha,\beta)=(1,e^2)` or :math:`(1+e^2,e^4)`.
A fixed axial roll preserves all these norms. Thus
:math:`r\|DN\|\le26`, :math:`r\|Dq\|\le39`,
:math:`\|H(q)\|\le30\delta` and
:math:`r\|DH(q)\|\le(3\cdot117+9\cdot26\cdot10)\delta`.
For :math:`\eta=1-\|q\|^2` we get
:math:`0\le\eta\le10e^2` and
:math:`r\|D\eta\|\le 2\beta\cdot13/N^3\le702e^2`.
Writing :math:`b` for the vector part of :math:`q` and identifying
pure quaternions with vectors yields the claimed bounds by differentiation
of

.. math::

   Qu-a &= H(q)\bar q+\eta(u-a),\\
   Q^\top Q-I &= -4\eta(\|b\|^2 I-bb^\top).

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

.. _spherical-quadrature-proof:

Prove a sampled spherical product
---------------------------------

Start with the shipped EquiformerV3 recipe. Check its ideal source and
request separate bounds for its stored product tables.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_equiformer_v3.yaml \
       --model-symmetry --require-symmetry 'SE(3)' --require-symmetry gauge \
       --require-symmetry permutation --bound-spherical-products

The built source check includes the producer of the external radial
window, which the Core alone leaves conditional. It proves rotation,
translation, permutation and independent frame changes on both energy
and force paths. The unrestricted complex weights in ``so2_linear``
admit a local inversion counterexample. The usual force premises
include differentiability and fixed graph membership. At a frame switch,
a small difference between two sampled outputs still allows a jump in
energy or in its derivative.

Read the evidence for the force alone
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from enerzyme.models.mp.recipe import analyze_symmetry

   report = analyze_symmetry(model, bound_spherical_products=True)
   for key in report["outputs"]["Fa"].get("quadrature_sites", []):
       site = report["spherical_quadrature"][key]
       print(key, site["group"], site["integrand_band"], site["exact_through"])
       print(site["exact_actions"], site.get("product_bound"))

The two local sites have group ``SO(2)`` and the two world sites have
group ``SO(3)``. Each has integrand band 6 and a guaranteed order of 7.
``exact_actions`` describes the local projection under its input premises.
Inspect ``outputs`` for the result after combining all premises. This
distinction matters when a scalar gate has an unresolved producer.

How the checker derives the required order
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Trace each complete path from ``s2_grid`` to ``s2_project``. On a
world grid the input band is the largest spherical degree :math:`L`.
In an edge frame it is the largest absolute order :math:`M`. An
angularly constant gate has band zero. For grid expressions :math:`u,v`,
a shared channel matrix :math:`W` and constant bias :math:`b`, use

.. math::

   B(Wu+b) \le B(u),\quad B(u+v)\le\max(B(u),B(v)),\quad
   B(uv)\le B(u)+B(v).

Splitting channels preserves an upper bound. Concatenation takes the
maximum. A general pointwise SiLU on a nonconstant angular signal leaves
the band unknown. A SiLU acting only on scalar gates adds no angular
frequencies. For instance, the angular path of ``s2_swiglu`` multiplies
two sampled halves. Its gate and its separate scalar update consume
angularly constant inputs.

Include the output basis in the integrand. On the checked equiangular
grid with even latitude count :math:`n` and longitude count :math:`m`,
the sufficient conditions are

.. math::

   \begin{aligned}
   B_{\rm grid}+L_{\rm out} &< \min(n,m) &&\text{world sphere},\\
   B_{\rm grid}+M_{\rm out} &< m &&\text{edge frame}.
   \end{aligned}

The longitude sum annihilates nonzero Fourier modes with absolute
frequency below :math:`m`. In the world case the remaining azimuthal
average is a polynomial in the polar coordinate. The midpoint latitude
rule integrates all such polynomials of degree below :math:`n`.
In the local case exact longitude integration at each latitude suffices
for rotations and transverse reflections. An ideal Lebedev world rule
of precision :math:`p` instead accepts :math:`B_{\rm grid}+L_{\rm out}
\le p`. The packaged precision is selected from :math:`L`. This
polynomial criterion does not apply to finite-frequency plane waves in
Euclidean attention.

``lebedev_product`` computes the projection of :math:`a(b+s)` for two
fields of degree at most :math:`L` and a scalar shift :math:`s`.
Each output coefficient integrates a polynomial of degree at most
:math:`3L`. The checker records the selected precision and checks both
parity tables, the doubled pair weights and both column permutations
against the packaged rule. The optional bound covers the bilinear
product of the two fields with zero shift. It expands each stored
antipodal pair with opposite signs on the odd columns and half of the
weighted transpose on each point.

For :math:`L=M=2` a quadratic product needs order :math:`2+2+2=6`.
A :math:`6\times7` grid meets the local condition. Its latitude order
leaves the world case open. The :math:`8\times8` grid meets both.
When the band is unknown or too large, a world grid with equal-weight
antipodes can still prove inversion. Inversion permutes the samples,
shared pointwise functions commute with that permutation and the
projection recovers the sign :math:`(-1)^\ell`. Even longitude gives this
pairing on the ideal equiangular grid. The ideal packaged Lebedev rules
also have it. On a local grid the transverse reflection may involve an
arbitrary angle, so this shortcut only applies to world grids.

Interpret the optional numerical bound
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Source proofs use ideal harmonics and weights. For a built recipe the
checker compares the live tables to the declared constructors, including
the table precision and the local order layout. Modified tables or a
substituted grid dropout leave this model unsupported. For default
precision tables, inspect under the same PyTorch default dtype used at
construction. A conversion such as ``model.double()`` widens existing
entries and retains their original construction error.

The opt-in ``product_bound`` uses the stored entries as exact constants.
It covers the following **one-channel bilinear primitive**, before
learned maps, scalar gates or sums over atoms.

.. math::

   A(x,y)=P[(Sx)\odot(Sy)],\qquad
   A_{abc}=\sum_g P_{ag} S_{gb} S_{gc}.

Here :math:`S,P` are the synthesis and projection tables. Let :math:`J_i`
be the skew rotation generators in the coefficient basis. Take all three
world axes or just the bond axis. Let :math:`G_i` apply :math:`J_i`
to each of the three tensor indices and sum the results. Orthogonality
identifies dual and ordinary indices. The Casimir operator
:math:`K=-\sum_i G_i^2` vanishes precisely on invariant tensors. On
the other components it has eigenvalues :math:`\lambda_j=j(j+1)` for
the sphere or :math:`\lambda_j=j^2` for the circle. The largest angular
index is at most three times the coefficient band :math:`b`. Thus

.. math::

   \Pi A=\prod_{j=1}^{3b}(I-K/\lambda_j)A
        =\int_G D(g)^{\otimes 3} A\,d\mu(g).

Each factor removes one nontrivial component while keeping the invariant
part fixed. This evaluates the orthogonal projection onto equivariant
bilinear maps without sampling any group elements. Compare the original
and transformed products to the same reference :math:`\Pi A`. For
:math:`D=D(g)` this yields

.. math::

   C=2\|A-\Pi A\|_F,\qquad
   \|A(Dx,Dy)-D A(x,y)\|_2 \le C\|x\|_2\|y\|_2.

The derivative of this difference with respect to the pair :math:`(x,y)`
has operator norm at most :math:`C\sqrt{\|x\|_2^2+\|y\|_2^2}`. The
reported ``unit_value_bound`` and ``unit_jacobian_bound`` cover two
unit balls. World inversion uses the same argument with
:math:`C=2\|A_{\ell_a+\ell_b+\ell_c\ {\rm odd}}\|_F`, retaining only
entries of odd total degree. Its fields are ``unit_inversion_bound`` and
``unit_inversion_jacobian_bound``.

An edge frame also changes when the atoms move. In the local SO(2)
case write :math:`A_\theta=D_\theta^T A(D_\theta\cdot,D_\theta\cdot)`
for the product pulled back to a common transverse basis. The field
``unit_twist_bound`` bounds the extra derivative per radian, with both
arguments held fixed. Orthogonality makes the speed constant along
the orbit. With the three-leg circle generator :math:`G`,

.. math::

   \|\partial_\theta A_\theta\|_F=\|G A\|_F,\qquad
   \|(\partial_\theta A_\theta)(x,y)\,\nabla_R\theta\|_F
   \le \|GA\|_F\|x\|_2\|y\|_2\|\nabla_R\theta\|_2.

For a bond of length :math:`r>10^{-8}` the least-aligned Cartesian helper
has absolute axial component at most :math:`1/\sqrt{3}`. Its angular velocity
about the bond is bounded by :math:`1/(\sqrt{2}r)` per unit displacement.
The two endpoint derivatives give a factor :math:`\sqrt{2}`, and comparing
two poses yields :math:`\|\nabla_R\theta\|_2\le 2/r`. These statements
hold within each smooth branch. At a tie they apply to the derivatives
of the individual branches and give no guarantee of differentiability.

For a tighter bound pass two actual grid matrices to the Python helper.
Use ``mmax=None`` for a world basis or the retained maximum order for
a local order-major basis.

.. code-block:: python

   from enerzyme.models.mp.equivariant.s2.grid import SO3Grid
   from enerzyme.models.mp.recipe.spherical_bounds import product_bound

   grid = SO3Grid(2, 2, resolution=8, use_m_primary=True)
   bound = product_bound(grid.to_grid_mat, grid.from_grid_mat, 2, 2, by_band=True)
   print(bound["band_sizes"], bound["value_by_band"], bound["twist_by_band"])

The blocks group degrees in the world basis and absolute orders in the
local basis. Each block is invariant under its group action. If
:math:`C_{ijk}` is the entry of ``value_by_band`` with output block
:math:`i` and input blocks :math:`j,k`, the output defect satisfies

.. math::

   \|\Delta_i\|_2\le \sum_{j,k} C_{ijk}\|x_j\|_2\|y_k\|_2.

Combine the output blocks in quadrature. For a local product the same
inequality applies to the angular derivative using ``twist_by_band``.
See the :download:`rotation experiment <../../../scripts/rotation_orbit/README.md>`
for a worked example that propagates the errors to energy and forces
for two fixed geometries. It requires the optional ``python-flint`` package.

The calculation uses integers for the table products and outward
bounds on square roots and divisions during the projection. It takes
:math:`O((N_{\rm grid}+b)d^3)` arithmetic operations for :math:`d` coefficients and requires
a built model. These local coefficients exclude kernel rounding, the
conversion from radians to coordinates, learned weights and downstream amplification.
No model-level energy or force tolerance is inferred from these numbers.
A missing bound means the site is outside this calculation.

For SiLU, split gates and bias-free channel networks, use
:doc:`recipe_spherical_bounds`. It gives separate bounds for polynomial
aliasing, the nonlinear remainder and the stored matrices.

Compile a bound for a whole recipe
----------------------------------

For an executable example, open the
:download:`shared spherical block <../../../example/compiler/rotation_bounds.yaml>`.
It reads atom embeddings and distances, applies one spherical message
block twice with shared weights and sums scalar atomic energies.
Run this from the checkout with the optional Python package
``python-flint`` installed.

.. code-block:: bash

   python -m scripts.rotation_orbit --recipe example/compiler/rotation_bounds.yaml \
       --case molecule --rotations 64

Each output has a reference value :math:`x`, a coordinate response
:math:`J_x` and two radii :math:`r_x,g_x`. For an affine map with
weight :math:`W`, a certified gain :math:`L\geq\|W\|_2` gives

.. math::

   r_{Wx+b}=L r_x,\qquad g_{Wx+b}=L g_x .

For an elementwise smooth map with first and second derivative bounds
:math:`L,H` on the input ball, the chain rule gives

.. math::

   r_{f(x)}=Lr_x,\qquad
   g_{f(x)}=Lg_x+H r_x\|J_x\|_F .

Residual addition adds the two radii separately. A joint transfer
can retain cancellations across paths sharing a common input.
For example, the compiler follows the selected projection rows
through head normalization and scoring. It checks that every
intermediate it removes has no other consumer. A changed connection
can therefore invalidate a transfer even if all tensor shapes match.

Use the following Python code to inspect the static transfers.
This step only needs the standard model dependencies.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import compile_rotation_bounds, load_recipe

   config = load_recipe("example/compiler/rotation_bounds.yaml")
   entry = config["Modelhub"]["internal_FFs"]["FF01"]
   model = build_model("recipe", entry["layers"], entry["build_params"], verbose=0)
   plan = compile_rotation_bounds(model)
   for call, index in enumerate(plan.schedule):
       block = plan.blocks[index]
       for step in block.steps:
           print(call, block.name, step.rule, step.inputs, step.root.outputs)

The two calls use the same block index. The numeric interpreter
rechecks the current weights, layer stack and input graph.
For a fixed geometry and any two proper rotations :math:`Q_1,Q_2`,
the reported energy and force bounds are

.. math::

   |E(Q_1 R)-E(Q_2 R)| &\leq 2r_E, \\
   \|Q_1^\top F(Q_1 R)-Q_2^\top F(Q_2 R)\|_F &\leq 2g_E .

Read ``bounds.energy.value`` and ``bounds.energy.jacobian`` directly.
They already include the factor of two. The force uses the executed
reverse program with the same stopped operands. The
``probe`` section reports sampled floating-point differences.
These samples and the real-arithmetic bounds answer different questions.
Kernel rounding, force consistency with the total energy derivative,
switching surfaces and nearby geometries each need separate checks.

To compare the generated schedule with the handwritten EquiformerV3
schedule on two inputs and two sets of stored spherical tables, run

.. code-block:: bash

   python -m scripts.rotation_orbit --check-ir --case image molecule --table default fp64

The ``ir_check`` section lists the seed, four residuals and energy.
The two schedules share local bounds. The driver checks all Cartesian
reference entries for overlapping intervals and compares the reported
radii row by row. This example uses full degree-two frames, a Gaussian
basis, a polynomial window and an affine readout. The interpreter
requires single graphs with interior edges in CPU double precision.
See :doc:`recipe_nonpolynomial` for whole-network examples with
EquiformerV2 and EFA, including independent local and world grid
changes and a control for a zero-initialized nonlocal branch.
Unsupported operations raise an error.

Compare two force programs
~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a fixed pose, enable a second IR pass with the maximum's derivative
restored. This requires a supported recipe with positive windows.

.. code-block:: bash

   python -m scripts.rotation_orbit --case image --table default \
       --rotations 4 --max-response

For one receiver and head put :math:`m=\max_i z_i`,
:math:`a_i=w_i\exp(z_i-m)`, :math:`D=\epsilon+\sum_i a_i` and
:math:`y=\sum_i (a_i/D)w_i v_i`. Holding all other inputs fixed gives

.. math::

   \partial_m y=-\frac{\epsilon}{D}y,\qquad
   J_{\rm total}y=J_{\rm frozen}y-\frac{\epsilon}{D}y\,D_Rm .

Here the local frozen term takes the incoming total derivatives.
The second pass restores this term at every occurrence, so earlier
corrections also flow through later attention layers. Within
``max_response`` read three quantities separately.

* ``base_force_gap`` encloses the norm of the difference at the reference
  pose with the stored grid and ideal Cartesian Wigner action. With
  overlapping maximizer intervals, ``branch_envelope`` covers all possible
  winning branches. Differentiability at the tie remains open.
* ``uniform_force_gap`` bounds the same-pose force difference over all
  proper rotations with the stored JD constants. Both programs use the
  same primal values. For each operation propagate the incoming differences
  by its derivative norm, and at a maximum add at most
  :math:`(\epsilon/\min_i w_i)\|y\|_F\max_i\|D_R z_i\|_F`
  using bounds valid over the orbit. A maximizer may change.
* ``executed_rotation`` and ``total_rotation`` compare two poses
  within each program. They quantify equivariance on smooth branches.
  All these bounds use real arithmetic and exclude runtime roundoff.

.. _spherical-activation-hypothesis:

Check the rest of a network with ideal spherical activations
------------------------------------------------------------

To isolate the effect of finite sampling, ask whether the other
operations would satisfy the requested symmetries if every complete
spherical activation were exactly equivariant. For example, inspect the
assembled EquiformerV2 recipe with

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_equiformer_v2.yaml \
       --model-symmetry --assume-spherical-activation \
       --require-symmetry 'SE(3)' --require-symmetry permutation --require-symmetry gauge

In this assembled recipe both ``E`` and ``Fa`` have the following results.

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
     - ``violated``
     - ``violated``

Requiring ``E(3)`` still fails on unconstrained imaginary weights in
the order projections. The hypothesis only changes the proof. It leaves the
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

The hypothesis covers only unresolved actions on complete nonlinear
paths. For instance, the E2Former-V3 world grid needs the hypothesis
for rotation while antipodal pairing proves inversion. A bare sampling
round trip follows from the quadrature rule directly. A change of graph
domain inside the grid computation, unrelated unknown operators, input
coefficients and scalar gates keep their own obligations. A world grid
alone needs no edge-frame assumption.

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

Within a fixed list of integer modes the derivatives include

.. math::

   dV=V\,\mathrm{tr}(A^{-1}dA),\qquad
   dB=-B(dA)^\top A^{-\top},\qquad dk=n\,dB,

.. math::

   dS=\sum_j e^{i k r_j^\top}
      \left[dq_j + i q_j\left(dk\,r_j^\top+k\,dr_j^\top\right)\right],
   \qquad d|S|^2=2\operatorname{Re}(\overline S\,dS).

The conjugate partner contributes the same differential. Reusing a
half shell preserves the derivative provided that the integer selection
is fixed and the reciprocal vectors are recomputed from the live cell.
The report records these assumptions in ``derivatives``. The stress
entry tracks the position, cell and offset paths together. Changes
of real images and reciprocal membership remain continuity obligations.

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
