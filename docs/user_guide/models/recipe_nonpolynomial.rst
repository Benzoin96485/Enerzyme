Bound a sampled nonlinearity or a directional sum
===================================================

Two sources of rotation error survive exact arithmetic. A finite
spherical transform can alias a nonlinear activation. A finite sum
of plane waves can resolve a displacement differently after rotation.
The following experiments keep the actual tables in the network.
They use ``compile_rotation_bounds`` and the packaged Arb interpreter.
Follow :doc:`recipe_certification` for installation and a first
``enerzyme certify --method rigorous`` run. The experiment drivers
on this page require a source checkout.

For a one-channel reproduction with the upstream implementation and a
trained control that varies the local and global grids independently,
see :ref:`v2-sampling-control`.

Read a result
-------------

Start with one complete recipe and an interior four-atom graph.

.. code-block:: bash

   python -m scripts.rotation_orbit --recipe enerzyme/config/recipe_equiformer_v2.yaml --case molecule
   python -m scripts.rotation_orbit --recipe enerzyme/config/recipe_efa.yaml --case molecule

In the output, ``bounds.energy.value`` and ``bounds.energy.jacobian``
already include both sides of the comparison. For any two proper
rotations, with positions written as columns, they bound

.. math::

   B_E &\ge |E(Q_1 R)-E(Q_2 R)|,\\
   B_F &\ge \|Q_1^\top F(Q_1 R)-Q_2^\top F(Q_2 R)\|_F .

Each row carries a reference value, all Cartesian derivatives and
separate error radii. The final energy is a sum of scalar readouts.
The force follows the executed derivative on the selected smooth
branches. The comparison concerns the real program with the stored
constants. The driver also checks the reference against CPU PyTorch
in FP64, then records a finite sample of orientations in ``probe``.
A sample near machine precision may be dominated by rounding.

Use a single graph with fixed nonempty neighborhoods, interior edges
and no external overrides. The ``image`` case rotates supplied image
offsets with the positions. The nonlocal term still uses absolute
atom positions. These experiments exclude stress, changes of
neighbor list, switching surfaces, training and device rounding.
See :doc:`recipe_numerics` for the separate arithmetic model.
Use :doc:`recipe_precision_report` to compare with an execution policy.

Can a rare rotation explain a large bound?
-------------------------------------------

Let :math:`D_F` be the supremum of the pairwise force difference
above. One verified pair gives a lower bound :math:`L_F`. A second,
tighter proof for **the same network** gives an upper bound
:math:`U_F`. If :math:`B_F` was the previous bound, then

.. math::

   L_F\le D_F\le U_F,\qquad B_F-D_F\ge B_F-U_F .

The last inequality identifies slack even if the worst pose was
never sampled. The remaining interval still allows more extreme poses.

.. code-block:: python

   from enerzyme import certify
   from scripts.rotation_orbit.__main__ import build_recipe_model, example
   from scripts.rotation_orbit.resolution import V2

   model = build_recipe_model(V2)
   result = certify(model, example("molecule"), method="rigorous",
                    search_rotations=2048, witness_only=True, bits=192)
   print(result.evidence.get("witness", result.status))

See :doc:`recipe_direction_bounds` for the corresponding EFA comparison.
The search starts at the identity and 2048 seeded proper rotations.
It compares all pairs after pulling forces back and refines energy and
force separately for 14 steps. Each step tries positive and negative
rotations about three axes at both endpoints. It evaluates the selected
endpoints individually. These FP64 values are search diagnostics.

For the proof, the first two rows :math:`a,b` of each selected matrix
specify an exact rotation. Normalize :math:`u=a/\|a\|` and
:math:`w=(u\times b)/\|u\times b\|` and stack :math:`u,w\times u,w`.
The interval interpreter rotates positions and image offsets together
and replays the actual tables at each pose. It checks the frame choice
and evaluates integer Wigner harmonics from sines and cosines with the
stored :math:`J` factors. The interval of each difference belongs to
that pair. Only its lower endpoint bounds the orbit from below.

.. list-table:: Force brackets on the same four atoms, seed 105, model units
   :header-rows: 1

   * - Model
     - Verified lower
     - Uniform upper
     - Earlier reverse upper
   * - V2, stored tables
     - 1.7800e-5
     - 0.05854
     - 5.803
   * - EFA, 6 directions
     - 2.0363e-2
     - 20.63
     - 2.933e3
   * - EFA, 26 directions
     - 3.6741e-6
     - 1.083e-5
     - 1.152e-5
   * - EFA, 146 directions
     - 3.3172e-17
     - 4.835e-16
     - 4.835e-16

The EFA exits are :math:`0.01I`. The six-direction lower bound is over
1,870 times the 26-direction upper bound. Thus even a perfect search
on the finer rule cannot reproduce the coarse rule's largest known
discrepancy on this input. This comparison says nothing about accuracy
against labels or the effect of changing a trained model.

On 26 directions the initial independent estimate of 1,058 exceeds
the current upper bound by over 97 million times. Keeping angular
moments and signed channel sums reduces the upper bound to 13.3.
Preserving the identity of each score through the network gives
0.00144. Charging nonlinear remainders by channel gives 0.000151.
Using a common rotation gives 0.000101. Weighting remainders by
the output adjoint then gives 0.00001152. Evaluating the known pose
and retaining individual frequency errors gives 0.00001083. The
unrounded upper and lower bounds differ by a factor of 2.95.
On six directions the nonlinear remainder still accounts for over
99% of the upper bound. For 146 directions the
selected pair's FP64 force difference was :math:`3.59\,10^{-15}`,
over a hundred times its verified real-arithmetic value. A floating
point sample alone would give a misleading lower bound in that case.

Separate edge and world grids
-----------------------------

The EquiformerV2 recipe uses a Gaussian basis, radial modulation of
signed order pairs, receiver attention and two kinds of spherical
SiLU. Rebuild either transform pair with the same learned tensors.

.. code-block:: bash

   python -m scripts.rotation_orbit.resolution --max-response
   python -m scripts.rotation_orbit.resolution --fp64-tables --world 16
   python -m scripts.rotation_orbit.resolution --fp64-tables --local 16
   python -m scripts.rotation_orbit.resolution --fp64-tables --local 24 --world 24 --max-response

Each size :math:`n` means :math:`n` latitudes and :math:`n+1`
longitudes. The default is :math:`6\times7`. Each run starts with seed
105 and checks 64 rotations. ``change.Fa`` is the force change from
replacing the tables at the original pose. A small rotation defect
alone places no limit on this quantity.

.. list-table:: Four atoms, 64 channels, fixed initialization, model units
   :header-rows: 1

   * - Local / world
     - Tables
     - :math:`B_F`
     - Sample maximum
     - ``change.Fa``
   * - 6 / 6
     - Stored
     - 0.05854
     - 1.04e-5
     - 0
   * - 6 / 16
     - FP64
     - 7.433e-3
     - 1.70e-9
     - 4.86e-6
   * - 16 / 6
     - FP64
     - 0.03787
     - 1.05e-5
     - 3.67e-4
   * - 24 / 24
     - FP64
     - 3.956e-12
     - 5.95e-15
     - 3.68e-4
   * - 32 / 32
     - FP64
     - 3.792e-12
     - 5.77e-15
     - 3.68e-4

The default upper bound is too wide for a useful tolerance here.
In this example refining the world grid has the largest effect on
the sample maximum. Refining the local grid changes the predicted
force more. The extra ``max_response`` pass also bounds the effect of
differentiating the receiver maximum instead of holding it fixed.

The default forward force bound is 12.13. Weighting the local errors
by their effect on the scalar output gives 0.05854. The contributions
from normalization, receiver attention and local SiLU are about
0.01545, 0.01565 and 0.01131 respectively, with the local SiLU
remainder adding another 0.00105. Raising the interval precision from
192 to 320 bits leaves the displayed upper bound unchanged.
The dominant expense here comes from enclosing all orientations
and losing information about the directions of perturbations.

On the same explicit recipe a previous calculation gave 0.1525 on
the molecule and 0.03042 on the two-atom image. Keeping signed
Jacobians through the grid and normalizations lowered those bounds
to 0.06800 and 0.01942. Sharing one Cartesian displacement across
channels and enclosing the radial and perpendicular terms together
gives 0.05855 and 0.01661. Adding the interpolation remainder from
:doc:`recipe_grid_bounds` tightens the first result by just 0.0016%.
The gap to the verified witness remains large.

For the 24 / 24 grids this same proof change reduces the forward bound
from :math:`1.296\,10^{-7}` to :math:`2.040\,10^{-9}` and the final
bound from :math:`2.045\,10^{-11}` to :math:`3.956\,10^{-12}`.
Both calculations use identical network outputs. Changing the grids
themselves moves the prediction by much more. Specify both tolerances
before choosing a table.

These are controlled changes to the checkout's **explicit recipe**.
A named preset can have different weights or options. To search
for a finer grid with a budget on the actual model, follow
:doc:`recipe_rotation_selection`.

Follow the error through a model
---------------------------------

* Start with :doc:`recipe_grid_bounds` to see where a rotation
  defect enters a grid and how the force depends on two inputs
  of a gate.
* :doc:`recipe_normalization_bounds` follows the same perturbation
  through normalization, a residual connection and receiver attention.
* :doc:`recipe_direction_bounds` treats the independent example
  of a finite set of directions in a nonlocal layer.
* :doc:`recipe_checkpoint_audit` applies these tools to a trained
  model and expresses the results in physical units.

.. toctree::
   :maxdepth: 1
   :hidden:

   recipe_grid_bounds
   recipe_normalization_bounds
   recipe_direction_bounds
