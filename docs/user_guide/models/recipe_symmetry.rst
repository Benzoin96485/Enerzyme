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

Read a preset audit
--------------------

Run ``enerzyme audit presets > audit.csv`` from the installed package.
Use the row for your backend and mode. The named preset audit excludes
external wrappers and the optional XequiNet model. For a custom configuration
run ``enerzyme certify`` on your YAML and inspect the active layers
and diagnostics. Changes to a single layer or its options can alter
the result.

Here is a snapshot for the 64 in-tree presets. Each backend gives
the same counts. The categories are disjoint. For each preset the
source column reports the strongest of the two indicated spatial
groups that passed for both outputs with atom permutations.
The spherical hypothesis asks what follows if supported sampled
activations satisfy their ideal contract.

.. list-table::
   :header-rows: 1

   * - Mode
     - Ideal activation assumed
     - E(3)
     - SE(3) only
     - Unproven
   * - Training
     - No
     - 44
     - 3
     - 17
   * - Evaluation
     - No
     - 46
     - 3
     - 15
   * - Training
     - Yes
     - 46
     - 5
     - 13
   * - Evaluation
     - Yes
     - 48
     - 5
     - 11

The last column includes counterexamples, outstanding conditions and
missing proofs. Read ``reason`` to distinguish them. For example, a
finite EFA direction set can violate the rotation law, while fragment
membership in ViSNet-LSRM needs a permutation contract. Inspect the
details in :doc:`recipe_derivative_paths` and :doc:`recipe_direction_bounds`.

All 64 default models connect the reported force to the final energy
and original coordinates. The separate gradient check succeeds on
smooth branches for 58. Equiformer, EquiformerV2, EquiformerV3,
TECE, SpinConv and PENNe retain conditions on the reverse calculation.
A rotation result alone cannot remove those conditions.
See :doc:`recipe_gradient` for the distinction and :doc:`recipe_numerics`
for a numerical measurement.

Follow the proof
-----------------

Use the first page for the main theorem about forces and the meaning
of each report field. The remaining pages cover particular tensor
representations, derivative paths and discrete decisions.

.. toctree::
   :maxdepth: 1

   recipe_gradient
   recipe_frame_rules
   recipe_grid_rules
   recipe_derivative_paths
   recipe_density_response
   recipe_residual_response
   recipe_cloud_rules
