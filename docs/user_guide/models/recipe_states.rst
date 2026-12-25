Vector, matrix and mobile-site state
====================================

Decide what each block must remember. A :ref:`vector <eq-transport>`
carries a direction. A :ref:`matrix <eq-matrix>` can also record anisotropy.
A :ref:`site offset <eq-site>` changes the geometry used in the next step.
See :doc:`math/tensors` and :doc:`math/cloud` for the corresponding projections.

Force and displacement states
-----------------------------

NewtonNet applies the polynomial window after the radial linear map so
that the window covers its bias too. In the paper variant each iteration
adds a directional pair force to a one-channel polar state. The displacement
is replaced with a weighted sum of sender displacements plus the local
force response. The scalar update uses their Cartesian dot product.

.. code-block:: yaml

   vectors: true
   window_exponent: 9
   state:
     displacement: {domain: node, irrep: 1o, width: C}
     latent: {domain: node, irrep: 1o, width: 1}
   output_features:
     latent_force: {state: latent, reduce: sum}

The feature head sums the last axis of a polar node field to obtain
``[atoms, 3]``. The repository variant uses ``{state: v, reduce: sum}``.
The optional ``latent_force_cosine`` loss supervises this direction.
The ``Force`` layer still computes ``Fa`` by differentiating energy.

Isolated references and Cartesian updates
-----------------------------------------

For a local message network with scalar layer outputs, use
``output_mode: layers`` and ``isolated_references: true``. The head emits
both ``atom_feature`` and ``isolated_atom_feature`` with shape
``[atoms, channels, steps]``. An isolated atom starts from the same
embedding and has no incident edges. In FACTO the compiler can prove that
the tensor states stay zero and the scalar increment is independent of
the species. It evaluates the increment on a single row at each step.
Other local programs can use disconnected copies of the atoms.

Geodite uses the disconnected copies to compute the isolated contribution
with the same weights. ``polynomial:2`` holds the three degree-one and five
degree-two components in a single field. Use ``split_degrees`` to apply
``rejection_inner`` with the corresponding bond axis in each degree.
``tensor_rms`` accepts the scalar and angular states together. The screened
repulsion still runs as a separate physical layer on the original graph.

In the three-block example, ``FACTOAtomEmbedding`` supplies the projected
element descriptors. ``coupled_rms`` normalizes the scalar and tensor banks
together, using the scalar mean square in each tensor denominator.
``repeat_channels`` repeats a bank as a group so several queries can share
one set of keys and values.

HyFF Presto stores each symmetric traceless rank-two tensor in five
components (``stf:2``). ``stf_outer`` takes the traceless symmetric part
of a pair of vectors, ``stf_apply`` applies the matrix to a vector and
``stf_trace_cube`` returns the trace of its cube. ``switch_window`` takes a
cutoff, transition width and order (2 or 3). ``rsqrt_offset`` adds a
positive offset before the inverse square root. ``tanh_channel_scale``
bounds a learned gain and ``species_mlp`` routes nodes to element-specific
networks. The recipe exposes the two Presto blocks separately.

The compact form ``{atomic_numbers: [8, 6, 1], hidden: 64, width: 32}``
uses a bank of two-layer SiLU networks. The first weight row belongs
to oxygen, the second to carbon and the third to hydrogen. The order
is part of the checkpoint layout. Use ``max_Za`` instead of
``atomic_numbers`` for consecutive rows starting at hydrogen.

For independently parameterized networks, give ``species_mlp`` a list
of ``atomic_numbers`` and a scalar program. The inner ``x`` contains
the rows selected from the input for one element. Each element gets
its own weights. The last instruction sets the output width.

.. code-block:: yaml

   - - delta
     - species_mlp
     - x
     - atomic_numbers: [1, 6, 8]
       ops:
         - [hidden, linear, x, C]
         - [active, mish, hidden]
         - [update, linear, active, C]
         - [result, add, x, update]

The rows retain their order within each element. Only elements present
in the batch run their networks. An unknown atomic number raises an
error. Use pointwise operations such as projections, activations,
normalization, dropout and residual additions here. Gather neighbors
and reduce messages in the surrounding graph.

Mixed matrices and molecular charges
------------------------------------

Declare a node state with ``irrep: matrix`` for a 3 × 3 channel whose
skew part represents a polar vector. Inversion transposes this matrix.
The type checker keeps it separate from an ordinary ``cartesian:2``
dyad. ``stf_matrix`` symmetrizes a dyad and removes its trace.
``matrix_pack`` combines an isotropic coefficient, a polar vector and
a symmetric traceless matrix of the same width.

.. code-block:: yaml

   - [product, anticommutator, node, message]
   - [norm2, dot, product, product]
   - [one, ones_like, norm2]
   - [denom, add, norm2, one]
   - [normalized, normalize_moment, product, denom]
   - [[iso, polar, traceless], matrix_split, normalized]

``anticommutator`` returns AB + BA and ``matrix_square`` returns A².
The internal row shape is ``[9, C]``. Exporting a matrix state through
``output_features`` restores ``[N, 3, 3, C]``. In the TensorNet pipelines
``RangeSeparation`` uses ``include_self: true`` to append missing on-site
pairs before the radial expansion. Periodic images with nonzero displacement
remain separate.

``total_charge`` broadcasts molecular ``Q`` to the atoms and defaults to zero.
``[q, equilibrate_charge, raw, weights, total_charge]`` redistributes the
charge residual within each molecule and channel. Supply nonnegative weights.
With sum :math:`S>0` the default leaves a :ref:`residual fraction <eq-field>`
of :math:`10^{-6}/(S+10^{-6})`. At zero it divides the deficit evenly.
For a continuous update use a final options mapping, for example
``[q, equilibrate_charge, raw, weights, total_charge, {mode: uniform_prior}]``.
Set ``charge_balance: uniform_prior`` on the named TensorNet2 Core for the
same treatment throughout. Use ``damped`` for the TorchMD-Net convention.
TensorNet2 squares the predicted weights and concatenates the charge states
from the embedding and both updates. The output mapping
``charge_channels: history`` feeds ``WeightedCoulombEnergy``. Supply one
weight per stage or per channel. The builder checks that the weight
count divides the total width of the charge history.

Moving sites and polarization
-----------------------------

The :download:`mobile-site example <../../../enerzyme/config/recipes/mobile_sites.yaml>`
builds an interaction on two moving points per atom. It uses the ordinary
schema 2 atom graph. Three steps share the same weights.

.. literalinclude:: ../../../enerzyme/config/recipes/mobile_sites.yaml
   :language: yaml

Each auxiliary polar state in ``site_bounds`` starts at zero. ``site_step``
adds the update to ``memory`` times the old offset, then squashes the
length of each vector to at most ``radius``. The offset stays relative
to the original nucleus at every step. ``memory`` ranges from zero to one.
The checker verifies the bound on every return, including shared blocks.

``site_neighbors`` crosses the two banks of offsets on each supplied
``receiver_i`` edge, including the image in ``bond_vector``. The sender
channel varies fastest. For each pair it returns the vector from the
sender site to the receiver site, its distance and a smooth C3 envelope
that vanishes at the site cutoff. Multiply the message by this envelope
before reducing. A biased projection after masking can reintroduce a
contribution from a distant pair.

Supply all desired owner edges. The operation cannot create missing
edges, including on-site edges. The checker requires a parent cutoff
of at least the site cutoff plus both motion bounds. Here a 4 Å
interaction needs a 5 Å graph because each site can move 0.5 Å.
For an explicit graph of independently evolving Gaussian centers with
persistent edge memory, see :doc:`tucip`.

PENNe selects edges by nuclear distance. ``site_vectors`` computes the
receiver sites relative to the sender nucleus directly on that graph
and needs no displacement bound. In PENNe the nuclear basis comes from ``PENNeRadial``. Five modes at each
of two distinct cutoffs give ``num_rbf: 10``. The moving sites depend on
the current vector state. To compute their distances, keep the following
instructions inside a block.

.. code-block:: yaml

   - [[rv, nv], site_vectors, v, bond_vector]
   - [vj, sender, v]
   - [modes, windowed_sine, nv, {cutoff: 4.0, modes: 5}]
   - [vv, pair_distance, rv, vj]
   - [shift, sub, vv, bond_length]

``pair_distance`` compares all pairs of channels on the same nodes or
edges, varying the second index fastest. A singleton scalar or vector
channel broadcasts in ``sub``. ``windowed_sine`` expands each distance
using integer sine modes with a sixth-power window. ``power_window``
evaluates the positive part of one minus distance divided by cutoff,
raised to the requested power. ``species_select`` chooses between two
scalar edge features using the atomic number at either endpoint.

``VirtualSiteEmbedding`` with ``pack_charges: true`` exposes initial total
and core charges in ``charge_embedding``. Opposite endpoint sums conserve
charge in each molecule. With algebra search enabled, ``incidence_sum``
can combine the sums when they read the same field and only their
difference is needed. This also works on one-way edges and repeated
periodic images. The feature head reduces a scalar state with
``charge_feature: {state: q, reduce: sum}`` to one value per atom.
Keep ``vector_channels`` in the recipe and ``VirtualSiteReadout`` aligned.

.. code-block:: yaml

   - name: DrudeEnergy
     params:
       polarization: true
       scf_depth: 8
       scf_steps: 64
       scf_tol: 0.0001
       adjoint: local_spring

For the equilibrium equation and the force-loss derivative see
:ref:`site polarization <eq-layer-drude>`. The solver mixes up to ``scf_depth`` Anderson iterates. Depth one gives
plain fixed-point iteration. The largest site displacement residual
must fall within ``scf_tol`` before the iteration budget runs out.
During force fitting, ``local_spring`` approximates the inverse response
using the spring Hessian of each site. It omits couplings between sites
in that inverse. For diagnostics, ``adjoint: frozen`` retains the relaxed
energy and forces and omits the response term in mixed derivatives.
It changes the parameter gradient of a force loss.
