Bound a sampled nonlinearity or a directional sum
===================================================

Two sources of rotation error survive exact arithmetic. A finite
spherical transform can alias a nonlinear activation. A finite sum
of plane waves can resolve a displacement differently after rotation.
The following experiments keep the actual tables in the network.
They use ``compile_rotation_bounds``
and the optional Arb interpreter from the checkout. Install
``python-flint`` before running them.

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
     - 6.17e3
     - 1.04e-5
     - 0
   * - 6 / 16
     - FP64
     - 9.25e2
     - 1.70e-9
     - 4.86e-6
   * - 16 / 6
     - FP64
     - 3.43e3
     - 1.05e-5
     - 3.67e-4
   * - 24 / 24
     - FP64
     - 2.17e-6
     - 5.95e-15
     - 3.68e-4
   * - 32 / 32
     - FP64
     - 2.32e-7
     - 5.77e-15
     - 3.68e-4

The default upper bound is too wide for a useful tolerance here.
In this example refining the world grid has the largest effect on
the sample maximum. Refining the local grid changes the predicted
force more. The extra ``max_response`` pass also bounds the effect of
differentiating the receiver maximum instead of holding it fixed.

How the SiLU transfer works
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The compiler follows a closed synthesis, SiLU and analysis path with
matching transforms. Let :math:`S,P` denote ideal sampling and
projection and write the sampled field as :math:`Sx=c+h`. In the
world frame :math:`c` is the scalar mode. In the edge frame it contains
all order-zero modes and is constant on each latitude. Both choices
are invariant under the relevant action. Fix this same center for
both poses and for the linearization on an arbitrary tangent.

Write :math:`M\ge\|h\|_\infty`, :math:`H\ge\|h\|_{L^2}` with unit
quadrature mass. In component normalization, for degrees one and two
let :math:`u,v` be the coefficient norms after removing the invariant
modes. The addition theorem and the diagonal Gram matrix give

.. math::

   M=(u+v)/\sqrt{3},\qquad H=\sqrt{u^2/9+v^2/15}.

The moving part of degree two has angular bandwidth two. For
polynomial degree :math:`d` the output projection needs bandwidth
:math:`2d+2`. Use exactness through :math:`n_{\rm lon}-1` for the
circle, or :math:`\min(n_{\rm lat},n_{\rm lon})-1` for the sphere.
On six latitudes and at least seven longitudes the quadratic
comparison additionally pays the degree-two triple-product error
from :doc:`recipe_spherical_bounds`.

For :math:`f(z)=z/(1+e^{-z})` and :math:`k\ge2` the partial fractions
of :math:`f(z)-z/2` have poles at :math:`\pm i a_j`,
:math:`a_j=(2j+1)\pi`. Differentiating the paired terms
:math:`2z^2/(a_j^2+z^2)` gives, for real centers,

.. math::

   \frac{|f^{(k)}(c)|}{k!}
      \le 2\sum_{j\ge0}a_j^{-k}\le\frac{\pi^{2-k}}{4}.

With weighted norms :math:`p=\|P\|` and :math:`a=\|S\|`,
Taylor remainders at two poses therefore contribute at most

.. math::

   C=\frac{pM}{2}(M/\pi)^{d-1},\qquad
   b_0=CH,\qquad b_1=(d+1)Ca

to the value and Jacobian defects. The interpreter takes the smaller
valid comparator for each and adds the errors of the stored tables.
For the moving frame, subtract the Haar average of the channel map.
The average commutes with the action. At radius :math:`R` the
remaining value and derivative have norms bounded by the uniform
defects :math:`\delta_0,\delta_1`. The order generator has norm two,
so the angular derivative costs at most
:math:`2(\delta_0+R\delta_1)` times the relative frame speed.
The interpreter combines channels in quadrature and propagates
incoming perturbations through the live weights and normalizations.

Exercise both nonlocal residual paths
-------------------------------------

In EFA both residual exit matrices start at zero. As a result a
direction-dependent intermediate may have no effect on the energy.
Keep this control, then set both exits to :math:`sI` and repeat with
the same frequencies, weights and coordinates. This is a sensitivity
experiment with synthetic weights.

.. code-block:: bash

   python -m scripts.rotation_orbit.directions
   python -m scripts.rotation_orbit.directions --residual 0.01
   python -m scripts.rotation_orbit.directions --residual 0.01 --directions 26
   python -m scripts.rotation_orbit.directions --residual 0.01 --directions 6

Check ``1.nonlocal0.nl`` against ``1.nonlocal0.delta`` under
``bounds``. Repeat for ``3.nonlocal1``. The residual branch defects
at ``delta`` vanish at initialization. For :math:`s=0.01` on the
four-atom example the 146-direction rule gives :math:`B_F<4.80\,10^{-9}`.
With 26 directions the sampled force discrepancy reaches
:math:`2.52\,10^{-6}` and the upper bound exceeds :math:`10^3`.
Here ``change`` compares to 146 directions at the **same** residual scale.
The 302-direction upper bound is slightly wider than the 146-direction
one. The analysis uses actual moment errors, including stored constants.

From a direction table to a force bound
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For displacement :math:`d=R_j-R_i`, frequency :math:`\omega` and
stored directions and weights :math:`u_s,w_s`, the two rotary
encodings combine into a complex multiplier

.. math::

   A_\omega(d)=\sum_s w_s e^{i\omega u_s^\top d},\qquad
   \nabla_d A_\omega=i\omega\sum_s w_s u_s e^{i\omega u_s^\top d}.

Each real channel pair sees the matrix
:math:`T(a)=\left(\begin{smallmatrix}\Re a&-\Im a\\\Im a&\Re a\end{smallmatrix}\right)`.
Thus the single-graph attention output for query width :math:`D` is

.. math::

   y_i=\frac{1}{\sqrt D}\sum_j v_j
          \sum_h q_{ih}^{\top}T(A_{\omega_h}(R_j-R_i)) k_{jh} .

The computation retains the imaginary part, even for a table that
appears antipodal. To bound the change over all rotations, compare
each moment to the normalized uniform sphere. Its squared Frobenius
distance has an exact integer computation on dyadic inputs,

.. math::

   \delta_k^2=\sum_{s,t}w_s w_t (u_s^\top u_t)^k
      +{\bf 1}_{2\mid k}\frac{1-2\sum_s w_s\|u_s\|^k}{k+1}.

Let :math:`z=|\omega|\|d\|`, :math:`W=\sum_s|w_s|` and
:math:`\rho=\max_s\|u_s\|`. Uniform moments cancel between poses.
The constant term also cancels for any total mass. Taylor expansion
through :math:`K=26` and the unit modulus of the exponential give

.. math::

   b_A &\le 2\sum_{k=1}^K\delta_k z^k/k!
            +2W(\rho z)^{K+1}/(K+1)!,\\
   b_{\nabla A} &\le 2|\omega|\left(
        \sum_{k=1}^K\delta_k z^{k-1}/(k-1)!
        + W\rho(\rho z)^K/K!\right).

The trivial bounds :math:`2W` and :math:`2W\rho|\omega|` also apply.
Both coordinate endpoints together cost a factor :math:`\sqrt2`
for distinct atoms. A self pair has constant phase. The compiler
propagates the result through queries, keys and values, including
their dependence on earlier layers.

The local EFA path uses a cosine envelope, a Bernstein basis and
zero-initialized spherical coordinates in degrees one through three.
Each scalar contraction must be :math:`c_\ell\|x_\ell\|^2` with the
same coefficient on every order. The interpreter checks the stored
partition and coefficients. It also charges componentwise rounding of
the tesseral polynomial constants. For a unit-norm ideal degree block
the squared angular gradient norm is :math:`\ell(\ell+1)`. A relative
diagonal coefficient error :math:`\epsilon_\ell` and common scale
:math:`s_\ell` therefore cost at most :math:`2s_\ell\epsilon_\ell` in
value and :math:`2s_\ell\epsilon_\ell\sqrt{2\ell(\ell+1)}/\|d\|`
in the full edge Jacobian.
