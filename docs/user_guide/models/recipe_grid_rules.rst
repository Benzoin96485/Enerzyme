Check spherical integration and activation assumptions
======================================================

First check whether the finite rule integrates the required products
exactly. If it cannot, a quantitative enclosure can sometimes still
give a useful guarantee. The final section describes how to check
the rest of a model under an explicit ideal-activation hypothesis.
For the command-line workflow see :doc:`recipe_certification`.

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
-------------------------------------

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
-------------------------------------------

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
angularly constant inputs. Quadrature exactness alone places no
condition on the message at a radial cutoff. The order-zero bias in
this example illustrates the distinction. See :doc:`recipe_continuity_sources`.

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
---------------------------------------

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

The transfer also checks its external inputs. In particular, a spherical
attention sum may use ``[out, index_add_receiver, world, s]``. Here
:math:`s_i` is a live initial node value. Write :math:`p_i` for the sum
after undoing the edge rotations. A valid transfer in real arithmetic is

.. math::

   y_i=s_i+p_i,\qquad J_{y_i}=J_{s_i}+J_{p_i},\qquad
   r_{y_i}=r_{s_i}+r_{p_i},\qquad g_{y_i}=g_{s_i}+g_{p_i}.

Dropping :math:`s_i` can leave the output shape unchanged while bounding
a different function. The compiler compares the inputs of the transfer
with the values entering the source operations, including any recomputed
projection. A missing input stops compilation of the bound. The separate
:doc:`../operations/receiver_execution` checks explain why the order of
floating-point accumulation still matters.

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

The same interpreter runs a custom recipe and the default EquiformerV3
example. To change the grid coefficients while keeping all learned
parameters fixed, run

.. code-block:: bash

   python -m scripts.rotation_orbit --case image molecule --table default fp64

The driver compares the compiled center with the actual model energy
and each force component. It reads the local and world grids from the
operator specifications. Use the recipe's stored coefficients for the
first run. Rebuilding a table changes the evaluated function. Compare
the label errors as well as the bounds before selecting the new table.
The interpreter requires single graphs with interior edges in CPU
double precision.
See :doc:`recipe_nonpolynomial` for whole-network examples with
EquiformerV2 and EFA, including independent local and world grid
changes and a control for a zero-initialized nonlocal branch.
Unsupported operations raise an error.

An example with a shared interaction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   python -m scripts.rotation_orbit --recipe example/compiler/rotation_bounds.yaml \
       --case molecule --table default fp64 --rotations 2

The same interaction runs twice. At seed 105 the upper bound for the
pairwise force error fell from :math:`3.04\times10^{-8}` to
:math:`2.88\times10^{-13}` when rebuilding the spherical transforms.
The observed maxima in this two-rotation check were
:math:`1.23\times10^{-9}` and :math:`1.67\times10^{-16}` in model units.
A limit of :math:`10^{-10}` would reject the first set of coefficients
on a measured pose. The second upper bound passes that limit only in
the stated arithmetic model. Neither comparison uses reference labels.

Compare two force programs
---------------------------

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
