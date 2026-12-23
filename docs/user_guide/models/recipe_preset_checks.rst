Investigate a named model
=========================

Start with the exact configuration and checkpoint that produced the
result. Use the same device and execution mode when measuring it.
The source checker can identify the first operation with an unresolved
condition even if its output happens to vanish on a small test.

As a first example, inspect EquiformerV3 in evaluation mode.

.. code-block:: bash

   enerzyme certify equiformer_v3 --gradient-consistency
   enerzyme certify equiformer_v3 --symmetry 'E(3)' --permutation

Proper rotations, inversion and the equality of the returned force
to the energy gradient are three different claims. In this example
the rotation rule can succeed while the treatment of the receiver
maximum leaves a condition on the gradient. See :doc:`recipe_gradient`
for a one-edge calculation. To examine the effect on a pose, try
``--method response`` with a dataset and checkpoint as in
:doc:`recipe_certification`.

The following controls isolate particular sources of discrepancy.
Keep the original configuration and compare the predicted energies and
forces on held-out geometries before switching any setting. A compatible
parameter layout alone does not guarantee the same potential.

The answer changes when atoms are reordered
--------------------------------------------

* **GemNet-OC.** Check capped edge views, including the auxiliary
  lists. A boundary shell can include equal distances or retain
  just one member of an image pair. The named Core option
  ``symmetric_neighbors: true`` keeps the boundary ties and makes the
  main view symmetric. It can increase the number of neighbors and
  change the prediction. See :doc:`recipe_graphs`.
* **ViSNet-LSRM and E2Former-LSR.** Compare fragment membership
  before inspecting the convolution. For fixed assignments, set
  ``fragment_mode: precomputed`` and carry ``cluster_ids`` along with
  the atoms. For a new model ``fragment_mode: single_linkage`` is a
  distance-based alternative with its own switching surfaces.
  See :doc:`recipe_attention`.
* **SpookyNet.** Compare a molecule alone and paired with another
  molecule. This tests isolation between graphs in a batch.
  The attention fix keeps the parameter layout. The three-row
  example in :ref:`spookynet-isolation` reproduces the old interaction
  between graphs. A single-graph rotation test cannot detect it.

The answer changes under a rotation
-------------------------------------

First run ``--method sampled`` in both FP32 and FP64. If the difference
persists at higher precision, check any stored tables, the local frame
and the mathematical operation. Promotion alone cannot recover
coefficients that were rounded when the model was initialized.

* **EquiformerV2, E2Former and eSCN.** Use
  ``--assume-spherical-activation`` on a separate static check to
  locate which conditions depend on sampled nonlinearities.
  :doc:`recipe_grid_rules` describes the scope of this assumption.
  It leaves unrelated frame, permutation and readout issues open.
  For the optional eSCN ``SphereSampleReadout``,
  :doc:`layer_stack` gives a weighted Lebedev alternative.
* **DPA4.** Check ``inverse_rescale`` when ``mmax < lmax``. The
  current preset chooses ``degree``. For legacy configurations and
  the distinct product and activation modes see
  :ref:`dpa4-gain-witness` and :ref:`dpa4-grid-witness`.
* **EFA and SO3LR-EFA.** Finite directions can resolve the same
  distance differently after a rotation. A zero residual exit can
  hide this effect. For scalar rotary attention compare the isotropic
  integral with ``era_integration: isotropic`` on a small graph.
  The pairwise calculation has quadratic cost. See
  :doc:`recipe_spherical` and :doc:`recipe_direction_bounds`.
* **MACE-POLAR.** Check the magnetic component order and the
  electrostatics backend. The trainable preset and published
  checkpoints have different conventions. For ``PolarField`` the
  example uses ``electrostatics_backend: auto``. See
  :doc:`architecture_catalog` for the handling of unmarked checkpoints
  and :doc:`../../getting_started/pretrained_md` for the published
  models.
* **AllScAIP.** A degree-one component can reach a scalar channel
  in the raw input block. The option ``equivariant_mode: true``
  changes the parameter layout. See the two-bond example in
  :ref:`slot-phase-response`.

The energy is stable but the force changes
-------------------------------------------

Test nearly symmetric and nearly planar inputs, small positive and
negative displacements around a cutoff, and a range of finite-difference
steps. Compare the gradient of a fixed smooth branch separately from
the difference between two branches.

* **XPaiNN.** A historical length calculation adds a small shift
  to each component. Opposing messages can amplify the directional
  effect on a derivative. See :ref:`xpainn-shift` for the optional
  installation, a three-atom test and ``norm_smoothing``.
* **LEFTNet and AlphaNet.** Check the magnitude of the axial
  projection in the planar limit. See :ref:`recipe-planar-projections`
  for the smooth approximation selected by ``projection_smoothing``.
* **SpinConv.** Check frozen angular interpolation weights and the
  pole of the angular chart. The opt-in ``angular_smoothing`` changes
  the forward interpolation and its derivative. See
  :ref:`the SpinConv projection example <spin-projection-response>`.
* **CAMP and ViSNet-PiMA.** Try a small scan across the cutoff.
  A smooth input basis can be followed by a biased projection or a
  truncated interaction matrix. See :ref:`the cutoff controls
  <recipe-switch-controls>` for ``switch_width`` on ``CAMPRadial``
  and ``pima_switch_width`` on the ViSNet-PiMA Core.
* **TensorNet2.** Inspect the zero-weight limit of charge
  redistribution. The original fallback, ``charge_balance: damped``
  and ``charge_balance: uniform_prior`` differ there. See
  :doc:`recipe_density_response`.
* **PENNe.** Check the residual of the Drude relaxation and repeat at a
  tighter convergence tolerance. To isolate rounding of the pair
  energy, compare ``accumulation_precision: float64`` on ``DrudeEnergy``.
  This widens the pair kernels and their accumulation. The SCF field
  and convergence settings remain unchanged. See
  :doc:`recipe_numerics` and :doc:`../../developer_precision`.

Save evidence for a regression
-------------------------------

Record the configuration, weights, model and graph digests, device,
dtype, software versions, and the exact two inputs that exposed the
problem. State which parameters are trained and which were deliberately
chosen to activate a path. For a suspected port discrepancy, repeat
the smallest affected operation in the original package with its own
tensor and coordinate conventions. The checkout's ``scripts/audits``
directory contains these focused tests. Their examples establish
specific behavior. They do not estimate its frequency in a population
of trained models.
