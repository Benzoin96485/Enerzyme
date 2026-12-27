Graph construction, triplets and frames
=======================================

Choose which atoms can exchange information before choosing a filter.
Use :ref:`triplets <eq-incidence>` to resolve a bond angle, separate
edge lists for different radii, or a :ref:`local frame <eq-frame>`
for a vector projection. See :doc:`math/graph` and :doc:`math/geometry`
for the index and basis conventions.

Triplets and additional radial inputs
--------------------------------------

Schema 2 can choose the triplet topology and compute a joint radial and
angular basis once per forward pass. All blocks see the same read-only
``angular`` tensor of shape ``[triplets, degrees * num_rbf]``. Omitting
``triplets`` keeps the original line graph without this tensor.

.. code-block:: yaml

   triplets:
     kind: path
     basis: {kind: spherical_bessel, degrees: 7, exponent: 5}

For a path k → j → i, ``incoming`` reads k → j and ``outgoing`` reads
j → i. DimeNet and DimeNet++ exclude k = i by atom index, including
periodic images. Both compute the primary ``rbf`` and the spherical
Bessel factors ``triplet_rbf`` before the Core. Their shapes are
``[edges, num_rbf]`` and ``[edges, degrees, num_rbf]``. The Core gathers
the factors on the incoming bonds and multiplies by the angular functions
at j. In DimeNet, ``bilinear`` combines two scalar channel arrays with
a learned weight of shape ``[output, left, right]``. The offline algebra
search can move this projection after ``sum_triplets``. This alternative
materializes ``left * right`` entries per path and per destination bond.

For instance, combine the radial factor :math:`B` of the incoming bond
:math:`p_t` with a zonal angular factor :math:`Y_{\ell0}`, then reduce onto edge
:math:`q_t`. With projected triplet feature :math:`x_t`, one bilinear update is

.. math::

   A_{t\ell n}=B_{p_t,\ell n}Y_{\ell0}(\theta_t),\qquad
   y_{eo}=\sum_{t:q_t=e}\sum_{a,b}W_{oab}\,x_{ta}P(A_t)_b .

Here :math:`P` projects the flattened angular basis. The same weight :math:`W`
on every path is what allows moving the projection outside the sum.

For a directed line graph use the following options.

.. code-block:: yaml

   triplets:
     kind: line_graph
     backtracking: true
     basis: {kind: gaussian_cosine, width: 40}

ALIGNN retains reverse paths by default. Setting ``backtracking: false``
excludes immediate reversals, including the matching periodic image.
The ``angular`` channels expand the cosine between the two bonds.
``divide_offset`` divides by the second input plus a positive constant.

CHGNet uses ``bond_graph: {cutoff: 3.0}`` and two more state domains.
``bond`` stores a single feature for the two directions of a bond.
``bond_representative`` selects one directed edge per bond and
``edge_bond`` maps both directions back to that row. ``bond_angle``
stores ordered pairs at an atom. The first bond can lie at the cutoff
and the second must lie strictly inside. ``angle_left`` and ``angle_right``
index the bonds, ``angle_center`` indexes the atom and ``angle_radians``
feeds ``fourier_basis``. ``row_sum`` takes the result length from its
third input. ``row_residual`` preserves the old state when the index is
empty, so unused parameters keep absent gradients.

For a loss on magnetic moments alone, select the magnetic output before
compilation. This keeps gradients absent for the energy head and final
atom update, so AdamW skips these parameters. The callable uses the
original model and works with the standard CHGNet preset, either block
backend and the standalone CHGNet recipe.

.. code-block:: python

   from enerzyme.models.chgnet.compile import compile_magnetic_moments

   model.train()
   moments = compile_magnetic_moments(model)
   optimizer.zero_grad(set_to_none=True)
   loss = (moments(batch) - target_moments).square().mean()
   loss.backward()
   optimizer.step()

Use the full model for a combined energy, force and magnetic loss.

The following example uses two incoming edges at the same receiver.

.. code-block:: yaml

   triplets:
     kind: receiver
     cutoff: 4.0
     window_exponent: 3
     basis: {kind: zonal, degrees: 3}
   radial_inputs:
     - {name: gaussian, width: 16}

For a common receiver i, the supplying edge is k → i and the target is
j → i. Both bonds must be at or inside the triplet cutoff. Distinct edges
from different images of the same atom are allowed. The zonal basis
multiplies the supplying bond's radial channels by the corresponding
spherical harmonics of the angle at i. Use a primary ``SphericalBesselRBF``
with ``max_l`` equal to ``degrees``. Its width is ``degrees * num_rbf``.
To give pairs a different basis, use ``basis: {kind: zonal, degrees: 3, radial: zonal_rbf}``
and declare ``zonal_rbf`` under ``radial_inputs`` with that same width.
The corresponding secondary layer supplies the angular channels while
the primary layer supplies ``num_rbf`` pair channels. See
:doc:`recipe_public_variants` for an example with two different cutoffs.
The optional triplet ``window_exponent`` exposes ``triplet_window``, the
product of the two polynomial windows, with shape ``[triplets, 1]``.
Multiply by it explicitly where needed.

The receiver list excludes diagonal pairs by default. With
``include_self: true`` each edge also pairs with itself. This adds no
new bonds. Use ``strict: true`` to exclude the triplet cutoff itself.
DPA3 uses both options and computes the angle from the two bond vectors.
``cross_gram`` contracts moments of the same degree, keeping every ordered
channel pair. The banks can have different widths. ``clamp`` takes
finite ``min`` or ``max`` bounds. A fourth entry on ``channel_scale`` sets
the initial value of the learned per-channel gains. Pass ``{std: 0.1}``
for a zero-mean normal initialization.

The :download:`pair response example <../../../enerzyme/config/recipes/pair_response.yaml>`
uses ``abs`` to compare two chemical feature vectors.
``[y, where_lt, test, a, b, t]`` selects the row from ``a`` when its
single test value is strictly below ``t`` and the row from ``b``
otherwise. Both inputs must have matching scalar channels on the same
domain. The discrete choice has no derivative. In this example the
choice depends only on the initial atom features, so moving the atoms
cannot change it. The same score controls a sigmoid gate, which provides
a gradient for the scoring weights. ``[y, silut, x, 2.5]`` joins SiLU to
a tanh tail at 2.5 with a continuous first derivative.

List any additional radial expansions after the primary expansion and
before ``Core`` in ``layers``. Each ``radial_inputs`` entry names one in
that order. For example, ``gaussian`` above reads a 16-channel second
expansion. The CLI's ``--modelhub`` template uses Gaussian expansions for
these entries. You can substitute a layer that emits ``rbf`` with the
declared width. For example, ``FACTORadial`` with ``scalar_dim: 8``,
``tensor_channels: [4, 4]``, ``num_radial: 6`` and ``r_short: 1.0``
also produces 16 channels. Only its ``rbf`` output is renamed. Other
outputs such as ``edge_envelope_weight`` keep their field names.
The new geometry inputs are available on the full graph.
The planner groups direct projections by basis field and bias convention.
MatterSim has six projections of ``rbf`` and a separate pair of projections
of ``gaussian``, even if the bases have the same width.

The optional top-level ``window_cutoff`` controls the radius of the
internally computed ``window`` on the full graph. It defaults to the
graph cutoff. Smaller values keep distant edges in the receiver softmax.
For example, to reproduce MatterSim attention with a 3 Å mask on a 5 Å
graph, set ``cutoff: 5.0``, ``window_cutoff: 3.0`` and
``window_exponent: 3``. Apply the window after normalization.

.. code-block:: yaml

   - [prob, softmax_receiver, logits, {clamp_min: 1.0e-12, detach_max: false}]
   - [weight, mul, prob, window]

``clamp_min`` sets a lower bound on the softmax denominator. Use
``eps`` instead to add a constant to the denominator. Centrality uses
the same window before the affine map, so each edge still contributes
one bias. A block with its own ``cutoff`` selects a subgraph and uses
its own radius for the window.

Schema 2 also provides ``sigmoid``, ``gelu`` and channel-wise ``layer_norm``
on even scalars. ``[sampled, dropout, features, 0.15]`` applies dropout
to scalar features during training. The probability must be at least
zero and at most one. With ``{p: 0.15, skip_empty: true}``, dropout
returns its input without drawing a mask when the graph has no edges.
This preserves the random sequence in subsequent blocks.

``[branch, graph_drop_path, update, 0.2]`` applies stochastic depth
before a residual addition. It shares a mask across all atoms, channels
and angular components within each graph. Supply a node field and a
probability in ``[0, 1)``. In training, each surviving update is divided
by its survival probability. Evaluation keeps the whole update. Supply
per-structure atom counts in ``N`` to avoid inferring the number of
structures from ``batch_seg`` inside a compiled graph.

``[scaled, scale, score, 0.25]`` applies a finite scalar factor.
``[next_x, edge_residual, x, update]`` adds matching node fields
when the graph has edges. On an empty graph it returns ``x`` so the unused
branch keeps absent gradients.

.. code-block:: yaml

   - [delta, gated_mlp, features, {widths: [C, C], bias: true, activate_last: true}]

The value and gate branches each read ``features``. Both use SiLU on
hidden layers. The last width is the output width. The last gate uses a
sigmoid and multiplies the value, whose final SiLU is optional.
Set ``norm`` to ``layer`` or ``batch`` to normalize each branch before
its final activation. The optional ``dropout`` probability applies
before the final linear maps. The compiler can combine private
concatenations feeding the two branches while preserving any shared inputs.

Use ``feature_norm`` to normalize a scalar field and skip empty batches.
The optional second field controls whether the interaction ran. In
the second example, bonds retain their values and BatchNorm statistics
when no angles exist.

.. code-block:: yaml

   - [nodes, feature_norm, updated_atoms, layer]
   - [bonds, feature_norm, updated_bonds, angle, batch]

.. _recipe-edge-views:

Several edge sets on the same atoms
------------------------------------

Use ``edge_views`` when different interactions require different directed
edges. A view takes bonds strictly inside its cutoff from the original
short-range graph. An optional ``limit`` keeps the nearest incoming bonds
per receiver. Each view selects rows from an existing radial input.
The cutoff selects edges. To change the basis itself, configure the
corresponding pre-Core expansion and name it with ``radial``.

.. code-block:: yaml

   radial_inputs:
     - {name: central_radial, width: 18}
   edge_views:
     main: {cutoff: 5.0, reverse: true}
     bridge: {cutoff: 10.0, radial: central_radial}
   angle_views:
     triplet: {target: main, source: main, degrees: 3, images: false}
   torsion_views:
     quad: {edge: main, bridge: bridge, degrees: 3, images: false, basis: spherical_harmonics}

This excerpt assumes a 10 Å input graph. A block can keep state on
``edges:main``, ``angles:triplet`` and ``torsions:quad``. Each set has
its own row numbering. For instance, gather a sender feature with
``[source, row_gather, x, main_sender]`` and reduce it back to atoms
with ``[total, node_sum, source, main_receiver]``. A bridge row cannot
index a main-edge feature, even if both sets have the same length.

* ``reverse: true`` matches opposite edges in place. ``mirror: true``
  keeps the canonical half of the capped graph and appends its reverse.
  Both expose ``main_reverse``. Only a literal subset exposes
  ``main_rows`` for gathering other original-edge inputs.
* ``triplet_source`` and ``triplet_target`` select two edges with a
  common receiver. They can refer to different views. ``triplet_angular``
  holds one zonal harmonic per degree. For a single graph the compact
  ``triplets`` declaration also supports ``basis.kind: legendre``.
* For c → a – b ← d, ``quad_source`` selects d → b, ``quad_target``
  selects c → a and ``quad_center`` selects the bridge. ``quad_zonal``
  describes the angle at b. ``quad_angular`` has ``degrees²`` columns.
  The default ``legendre`` basis forms an outer product of zonal functions.
  ``spherical_harmonics`` uses the real harmonics of the angle at a and
  the dihedral. By default both views distinguish periodic images.
  ``images: false`` tests atom identity alone.

``basis_projection`` maps a flattened basis with L orders and R radial
channels to W × L filters. Set ``shared: true`` to apply all L filters
to one R-channel basis. ``order_contract`` contracts each row with its L
angular values. ``angular_bilinear`` aggregates source messages using
the angular rows, destination filters and destination indices.

.. _recipe-angle-example:

Build an angular update from two directed edges
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This complete network uses the ordinary embedding and readout. Run
``enerzyme assess example/compiler/angle_sum.yaml`` to check the graph
before training. The single block has no dependency on a named core.

.. literalinclude:: ../../../example/compiler/angle_sum.yaml
   :language: yaml

Write :math:`e=(j\to i)` for the target edge. The ordered sources
:math:`f=(k\to i)` have :math:`k\ne j` because ``images: false``
compares atom identities. The same two edges appear again with opposite
roles. Write :math:`u_e` for the cutoff window and :math:`b_{er}` for
the radial basis. For :math:`\ell=0,\ldots,3` the filter and the zonal
harmonic at the angle between the two bonds are

.. math::

   R_{ea\ell} = \sum_r B_{a\ell r} b_{er}, \qquad
   A_{ef\ell} = \sqrt{\frac{2\ell+1}{4\pi}}\,
                 P_\ell(\cos\theta_{ef}).

Here :math:`P_\ell` is a Legendre polynomial. ``shared: true`` reuses the
same input basis at every degree. Each of the eight output channels
:math:`a` has a learned map for each degree. The remaining steps are

.. math::

   m_{fc} &= u_f x_{kc}, &
   S_{e\ell c} &= \sum_{f} A_{ef\ell}\,m_{fc}, \\
   y_{eo} &= \sum_{\ell,a,c} W_{cao}\, R_{ea\ell}\,S_{e\ell c}, &
   x'_{io} &= x_{io} + \sum_{e\to i} u_e\,y_{eo}.

Both arms carry a window. Removing a source suppresses its contribution
to the first sum. Removing a target suppresses its entire contribution to
the update. The compiled ``angular_bmm`` variant can arrange the same
sum as :math:`S_i=A_i M_i` with the rows of :math:`A_i` indexed by
:math:`(e,\ell)` and its columns by :math:`f`. Padding and excluded
pairs have zero coefficients. This avoids a message table of shape
:math:`T\times L\times C` for :math:`T` angles, :math:`L` degrees
and :math:`C` channels. A single crowded atom can make padding expensive.
Inserting a gate that depends on both edges after ``per_angle`` also
changes the algebra. See :ref:`angle-calibration` for the dispatch checks.

Test both cutoff windows
~~~~~~~~~~~~~~~~~~~~~~~~

Removing either window above preserves rotation invariance. Does the
energy still follow the work done by the forces? Move one atom through
the cutoff at 5 Å. Keep the parameters fixed by constructing each
variant with the same seed and checking the resulting tensors.

.. code-block:: python

   from pathlib import Path
   from tempfile import TemporaryDirectory
   import numpy as np
   import torch
   import yaml
   from enerzyme import assess

   source = Path("example/compiler/angle_sum.yaml")
   positions = [[[0., 0., 0.], [d, 0., 0.], [.8, 1.1, 0.]]
                for d in (4.99, 5.01)]
   digests = set()
   with TemporaryDirectory() as folder:
       path = Path(folder) / "crossing.npz"
       np.savez(path, z=[6, 1, 8], R=positions)
       for drop in (None, "message", "bond"):
           spec = yaml.safe_load(source.read_text())
           ops = spec["blocks"]["angular_update"]["ops"]
           if drop:
               window = next(op for op in ops if op[0] == drop)
               ops.remove(window)
               reader = next(op for op in ops if op[2] == drop)
               reader[2] = window[2]
           report = assess(spec, init_seed=31, dtype=torch.float64,
                           dataset=path, all_frames=True, trajectory=path,
                           limits={"contact_work": 1.e-7, "symmetry_Fa": 1.e-10})
           digests.add(report["model"]["tensors_sha256"])
           print(drop, report["metrics"]["contact_work"], report["exceeded"])
   assert len(digests) == 1

With these FP64 CPU weights, force symmetry errors were below
:math:`10^{-14}` in all three runs. The
:doc:`work residual <recipe_measurements>` was below
:math:`10^{-14}` with both windows, 0.0313 with the source window
removed and 0.0172 with the target window removed. The first failure
traces to ``angles:wedge leg=source`` and the second to
``edges:local leg=row``. That distinction tells you where to restore
the window. These values use the untrained model's units.

Preserving symmetry under neighbor limits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The default ``limit_mode: strict`` breaks exact ties by input order.
For an incoming edge :math:`e` at receiver :math:`i`, let :math:`d_i^{(k)}`
be the :math:`k`-th smallest eligible distance, or infinity if fewer
than :math:`k` rows are present. With ``limit: 30`` we have :math:`k=30`.
Use ``include_ties`` for the whole boundary shell and ``symmetric``
to keep a bond whenever either endpoint selects it.

.. math::

   T=\{e:d_e<c,\ d_e\le d_{i(e)}^{(k)}\},\qquad
   S=T\cup\{\bar e:e\in T\}.

Here :math:`\bar e` swaps the endpoints and negates the image displacement.
Supply a complete parent graph with one unique opposite per image. The
following views expose the reverse map for the main graph and the actual
parent rows of each view.

.. code-block:: yaml

   edge_views:
     main: {cutoff: 5.0, limit: 30, limit_mode: symmetric, reverse: true}
     aux: {cutoff: 5.0, limit: 20, limit_mode: include_ties}

For the named ``gemnet-oc`` Core set ``symmetric_neighbors: true``
to use this main policy and include ties in the three auxiliary views.
This can raise the degree above the nominal limit and change both cost
and predictions. Retain the default for checkpoints trained with the
original selection. At a neighbor switch differentiability still needs
a separate check. Rounding can split a mathematical tie.

Local frames and phases
-----------------------

The standalone :download:`frame response example <../../../enerzyme/config/recipes/frame_response.yaml>`
projects the average of incoming vectors onto a node frame and sends a
weighted scalar response back to the contributing atoms. It shares the
same learned maps across two iterations.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipes/frame_response.yaml --modelhub

Set ``local_frame: {center: molecule, eps: 1.e-10}`` for per-molecule
centering or use ``center: neighbors`` for the centroid of the receiver's
neighbors. Both use ``Ra``, check that edges stay inside one molecule,
and check distances against the supplied displacements. The direction
includes periodic image offsets. Frame centers use the in-cell positions.
The read-only ``frame_direction`` is the displacement divided by its length
plus ``eps``. The read-only ``edge_frame`` stores three axes as columns.
Use both edge fields on the full short-range graph.

* ``[pair, frame_pair, environment, edge_frame, {order: sender_receiver, normalize: false}]``
  projects the polar vectors at both endpoints onto the edge axes. A
  shared three-input MLP mixes the projections and adds the longitudinal
  component. The result has twice the input width. Use ``receiver_sender``
  to reverse the two halves or ``normalize: true`` to divide the result by
  the square root of the input width.
* Molecule centering also supplies ``node_frame``. In the LEFTNet example,
  replacing the ``norm`` instruction with
  ``[length, frame_reduce, a, node_frame]`` learns a bias-free map from the
  three node projections to one scalar per channel. Both projections
  take the absolute value on the pseudovector axis. A collinear node
  position and neighbor centroid have no transverse axes. Isolated atoms
  and centroids coincident with the atom use an identity frame.
  In particular, if atom :math:`i` sees every other atom in a centered
  molecule exactly once, :math:`\bar r_{\mathcal N_i}=-r_i/(N-1)`.
  Hence :math:`r_i\times\bar r_{\mathcal N_i}=0` exactly. Both execution
  paths check the sender set before normalizing. A self edge or a repeated
  periodic image invalidates that argument even at degree :math:`N-1`.
  Both ``frame_pair`` and ``frame_reduce`` accept an optional
  ``projection_smoothing`` in their final mapping. See
  :ref:`recipe-planar-projections` for the formula and the effect on forces.
* ``[out, scale, values, inv_sqrt_C]`` divides by the square root of the
  embedding width. ``[out, layer_norm, values, {affine: false}]`` omits the
  affine parameters. The same mapping accepts a positive ``eps``.

The phase operations work on even scalar fields on the same domain.
Real and imaginary halves share one real-valued state port.

.. code-block:: yaml

   - [phase, mps_phase, scalar, gate, {heads: 16, hidden: 96, channels: 24, rank: 6, dropout: true}]
   - [rotated, rotary, x, angles]
   - [updated, complex_contract, rotated, packed, 1.e-10]

The first instruction computes ``channels`` angles from a matrix-product
state. The number of heads divides ``hidden`` and cannot exceed the scalar
input width. The gate input can have a different width. Dropout uses
probability 0.5 on each of the two projected components during training.
The second instruction rotates pairs of channels by one angle in radians
per pair. The third contracts a learned complex kernel with the first
input and the packed state, then divides each component by its magnitude
clamped below by the supplied epsilon. The AlphaNet example accumulates
edge phases and projects them to node angles for the following iteration.
Its ``output_features: {quantum_feature: quantum}`` exposes a final auxiliary
node state. Direct feature names must end in ``_feature`` and be distinct from
the standard feature outputs. This option requires a feature head.

FP32 temporal phase stacks use a calibrated policy for projection grouping.
On CPU, ordinary Inductor training with forces uses native derivatives for
the combination of matrix-product phases, rotary updates and complex state
contractions in FP32. Use FP64 for compiled training of this combination.
