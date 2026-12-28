Inspect rewrites and test derivatives
=====================================

This walkthrough uses the five programs from :doc:`recipe_design`.
Check the plan first, compare outputs and derivatives next, then measure
performance on your workload. Run the commands in the repository root.
To check how each Core output transforms before allocating weights, see
:doc:`recipe_symmetry`. To check that a static plan or search candidate
computes the same function as the source, see :doc:`recipe_preservation`.

.. code-block:: bash

   recipes=enerzyme/config/recipes

1. Find out why a rewrite fired
--------------------------------

The compiler checks every name and port, finds dependencies, replaces
eligible subgraphs, and lowers the plan to PyTorch FX modules. Inspect
the intermediate results directly.

.. code-block:: python

   from enerzyme.models.mp.recipe import build_recipe, check_recipe, load_recipe

   spec = load_recipe("enerzyme/config/recipes/scalar.yaml")
   state, blocks = check_recipe(spec)
   print(blocks["filter"].ports["m"])
   core = build_recipe(spec)
   block = core.recipe_plan["blocks"]["filter"]
   print(block["rewrites"])         # ['gather_weighted_sum s']
   print(block["parameters"])       # Original operation names and module paths
   print(core.recipe_plan["schedule"])  # [0]

Here ``h_j`` and ``m`` are each used once. The compiler can combine
gathering, weighting and summing into one operation rooted at ``s``. It can
discard intermediate values that no longer have consumers. The plan names
the replacement. Continue writing the public instructions in the YAML.

**Test the boundary.** Replace only ``[s, sum_receiver, m]`` with these
three rows. This deliberately doubles the aggregate to demonstrate how a
second consumer changes the plan.

.. code-block:: yaml

   - [s1a, sum_receiver, m]
   - [s1b, sum_receiver, m]
   - [s, add, s1a, s1b]

The new graph is valid. Both sums read ``m``, so the private-message
rule no longer matches. Now change the first sum to
``[s1a, sum_receiver, x]``. The checker reports ``sum_receiver needs edge``
and identifies the instruction. Both tensors have 12 channels, but ``x``
belongs to atoms. Insert a gather when the intended input is a neighbor.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Diagnostic
     - What to check
   * - ``undefined input`` or ``duplicate name``
     - Define each local value once, before its first use. Use a fresh name for an update.
   * - ``unused results``
     - Connect the result to another operation or return it. Remove abandoned experiments.
   * - ``cannot combine node and edge``
     - Use ``sender`` or ``receiver`` to gather, and ``sum_receiver`` to aggregate.
   * - ``return … requires …``
     - Match the state's domain, representation and width. A vector norm returns a scalar.
   * - Empty ``rewrites``
     - Check the operation pattern, multiple consumers and enabled flags. Search-only alternatives appear under ``--variants``.

2. Check outputs, gradients and cost
-------------------------------------

A strict checkpoint load gives two implementations the same parameter
values. The following CPU check builds both **full pipelines** with the
same default energy stack, uses a fresh differentiable coordinate tensor
for each run, and repeats the dropout seed.

.. code-block:: bash

   python example/compiler/verify.py "$recipes/scalar.yaml" "$recipes/hybrid.yaml" \
     "$recipes/windowed_attention.yaml" "$recipes/so2_bottleneck.yaml" \
     example/compiler/attention_so2.yaml

.. literalinclude:: ../../../example/compiler/verify.py
   :language: python
   :start-at: def verify(
   :end-before: if __name__

The :download:`complete script <../../../example/compiler/verify.py>`
checks energy, force, the set of participating parameters and their
gradients under an energy-plus-force loss and a force-only loss. The
second check requires a nonzero mixed derivative signal. If it is missing,
check the force path and choose coordinates inside your interaction range.
Its three-atom FP64 example is a smoke test. Add rotated and translated
structures, disconnected atoms, boundary distances, periodic images where
applicable, deployment precision and representative training batches before
adopting a new implementation.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Tool
     - Question it answers
   * - ``check_recipe(spec)``
     - Do the operations, state transitions and layouts type-check?
   * - ``build_recipe(spec)``
     - What does the optimized Core look like? It has no surrounding Modelhub stack.
   * - ``--reference`` or ``optimize=False``
     - What does the explicit graph look like with rewrites and radial caching disabled?
   * - ``--no-edge-fusion``
     - Which transformations survive disabling edge fusion? Other rewrites may still apply.
   * - ``--variants --algebra``
     - Which equivalent graphs can the bounded search enumerate? Check ``sites`` and ``truncated``.
   * - ``calibrate_layers`` and ``trace_fusions``
     - Which variants pass numerical checks, and which ones does the policy actually select?

To time a standalone program, run the following in the checkout. Use
``--config`` with a Modelhub file for :doc:`named_models`.

.. code-block:: bash

   enerzyme calibrate --recipe "$recipes/so2_bottleneck.yaml" \
     --mode train --atoms 12 --dtype float64 --repeats 5 --algebra \
     --max-variants 8 --expected-calls 1000 --replay --out so2-profile.json

Use :doc:`../operations/performance` for measurements on trained weights.
A search result describes graph legality. A profile records measurements
under specific conditions. Keep both with the model definition when
reporting performance.

3. Check what happens when neighbors change
-------------------------------------------

A derivative check on one list of neighbors can miss a jump in energy
when the next step changes the list. Inspect the **source** program before
fusion. The same command accepts a standalone recipe, an inline Modelhub
pipeline, or a named model with a recipe adapter.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe example/compiler/first_network.yaml --continuity
   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_esen.yaml --continuity --continuity-order 2
   python -m enerzyme.models.mp.recipe enerzyme/config/train.yaml --ff FF10 --continuity --max-neighbors 20

Use the last flag only when an upstream graph builder imposes that limit.
The compiler already checks caps declared in the pipeline or recipe.
A named native model is inspected through its adapter on an isolated
copy. The report calls this source ``native_template``. When an optional
layer cannot be imported for an inline recipe, ``recipe_only`` identifies
the partial result and ``unavailable_pipeline`` explains the missing layer.

.. code-block:: python

   from enerzyme.models.mp.recipe import explain_continuity, load_recipe

   spec = load_recipe("example/compiler/first_network.yaml")
   report = explain_continuity(spec, order=2)
   for row in report["checks"]:
       if row["status"] != "guarded":
           print(row["graph"], row["reason"], " -> ".join(row["path"]))
   # short insufficient_order window -> weight -> message -> total

Pass a built model in place of ``spec`` to include recognized radial bases
and the actual range and envelope layers. Supply ``max_neighbors=K`` if
the cap is imposed outside the model. No weights or execution settings change.

What the reported power means
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let :math:`t=r_c-r_{ij}` and write an edge contribution inside the cutoff as
:math:`m_{ij}=t^p g_{ij}`. Outside, the edge is absent and its contribution
is zero. If the remaining factors are smooth with bounded derivatives on
the fixed graph, the derivatives through order :math:`k` tend to zero
when :math:`p>k`. Choose 0 for energy, 1 for forces (the default) or 2
for the Hessian. The reported ``power`` is a lower bound for this local test.

.. math::

   p(xy) \ge p(x)+p(y),\qquad
   p(x+y) \ge \min\{p(x),p(y)\},\qquad
   p(Wx+b) \ge 0.

A bias-free linear map preserves a known factor. A free bias can erase it.
For example, ``linear(rbf) * window`` retains the window. In
``linear(rbf * window)`` a trained offset can remain when the edge
disappears. Rotations preserve a common scalar factor. The cosine window
has a double zero, which explains the Hessian warning above. The seventh-degree
polynomial used in the eSEN example has a triple zero.

.. math::

   w_{\cos}(x)=\frac{1+\cos(\pi x)}{2},\qquad
   w_5(x)=1-21x^5+35x^6-15x^7,\qquad x=r/r_c.

For a degree-wise tensor product with external weights,

.. math::

   m_{ij} = \sum_\alpha W_{ij,\alpha}
           \mathcal C_\alpha(x_j,Y(\hat r_{ij})),\qquad
   p(m) \ge p(W)+p(x)+p(Y),

each path is linear in the weights and bilinear in the two features.
In EquFlashV2 the radial network maps zero to zero. Adding a bias to
its output would allow :math:`g(0)\ne 0` even with a window on the
radial input. The compiler traces the resulting ``affine_bias``
through ``weights``, ``message`` and ``pooled``.
A developer building a new network can multiply the projected weights
by the window before the product. This changes the learned function.

.. code-block:: yaml

   # With window_input set to cutoff_values_sr in the recipe
   - [tapered, mul, weights, window]
   - [message, irreps_channelwise, src, sh, tapered, {out: "Cx0e + Cx1o + Cx2e", mode: uvu}]
   - [pooled, sum_receiver, message]

The distinction also matters for ``GRACERadial``. Its window multiplies
the projected channels and takes the form
:math:`w(x)=(1+\cos(\pi x^q))/2`. For :math:`q>0` the expansion at
:math:`x=1` starts with :math:`(\pi q)^2(1-x)^2/4`. Increasing the
exponent changes the prefactor while the order stays two.

The argument of the radial function matters. If ``exp_normal`` uses
a window at :math:`R` but receives :math:`d/2`, the function sees
:math:`R/2` at the graph boundary. Its zero at :math:`R` does not
protect that graph. The compiler follows the actual distance input.
Giving another scalar the name ``bond_length`` provides no guarantee.
An explicit geometric gate can still protect the final message.

A window can close before the list changes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A feature that is zero near the list radius can still jump at a smaller
radius. For example, keep the list at 5 Å and supply the recipe's
``window`` from an ``EdgeEnvelope`` using ``kind: exponential``,
``cuton: 2.9`` and ``cutoff_sr: 3.0``. With :math:`a=2.9` Å and
:math:`R=3` Å the gate is

.. math::

   w(r) = \begin{cases}
      \exp\!\left[-\exp\!\left(20(r-a)/a\right)\right], & r<R,\\
      0, & r\ge R.
   \end{cases}

Its left limit at :math:`R` is about 0.136. Both sides are zero near
5 Å. In a model using the update from ``first_network.yaml``, an FP64
probe of the inner boundary gave a jump of 0.02453 in energy and
0.30559 in the largest force component. At 5 Å neither jump exceeded
:math:`10^{-12}`. These values describe one initialization. Changing a
trained gate changes the potential.

For a witness with ``role: inner_window``, run
``enerzyme assess model.yaml --trajectory path.npz --cutoff 3``
on frames crossing that radius. Keep the outer neighbor list intact.
A second run with ``--cutoff 5`` checks deletion. A small
``cutoff_flips`` count at the outer boundary cannot replace the first
check.

The analysis follows the consumers of the clipped feature. Two factors
of :math:`(1-r/R)_+` give order two at :math:`R`. The value and first
derivative then match zero, while the second derivative has unequal
one-sided limits. An unused input window has no effect. This check covers
recognized clipped windows on the reported paths. Smoothness of other
fixed-graph operations remains an assumption.

Normalization needs a separate check
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Removing a neighbor can change *all* the other weights. For the
``softmax`` option, let :math:`u_{ij}=w_{ij}\exp(s_{ij})` on active
rows and zero on inactive rows. The null mass is :math:`c` and the
numerical regularizer is :math:`\epsilon`. Undoing the implementation's
maximum subtraction gives, for a nonempty active set,

.. math::

   a_{ij}=\frac{u_{ij}}
      {c+\sum_{k\in\mathcal N_i}u_{ik}
         +\epsilon\max(c,\max_{k\in\mathcal N_i}u_{ik})}.

A positive null mass bounds the denominator below by :math:`c`. With
:math:`c=0`, the last active neighbor has weight
:math:`1/(1+\epsilon)` until it disappears. A small epsilon cannot
replace the null mass. In ``example/compiler/attention_so2.yaml`` a
second window on the normalized weight protects this case. With plain
``softmax_receiver``, a window applied only after normalization leaves
the denominator exposed. Likewise, ``mean_receiver`` divides by the
changing integer degree.

Check the radius at which a row first becomes inactive. A softmax
gate at 3 Å can lose its last neighbor while the graph still contains
the edge up to 5 Å. In a two-atom FP64 control with a 5 Å output gate,
the work residual near 3 Å was 0.122 in model units. Moving the output
gate to 3 Å or setting ``null_mass=1`` reduced it below
:math:`10^{-12}`. When another neighbor survives, a first-order zero
in the denominator can still cause a force jump. A quadratic output
window on the departing row alone cannot correct the surviving row.

Several neighbors can approach the cutoff together. With no null mass,
two equal logits, window values :math:`t_1^p,t_2^p` and fixed scalar
values :math:`v_1,v_2`, the limiting behavior follows from

.. math::

   y=\frac{v_1 t_1^p+v_2 t_2^p}{t_1^p+t_2^p},\qquad
   \partial_{t_1} y =
   \frac{p(v_1-v_2)t_1^{p-1}t_2^p}{(t_1^p+t_2^p)^2}.

At :math:`(t_1,t_2)=(\delta,2\delta)` the value stays constant along the
ray while the partial derivative grows as :math:`1/\delta` for distinct
values. Measure the individual force components even if the energy looks
flat along a particular path. The ``dpa4`` normalization uses
:math:`w^2 \exp(s)` and a positive null mass
:math:`\mathrm{softplus}(z)+\epsilon`. The reported power for its
denominator contributions is twice the window power.

For ``graph_softmax``, the maximum :math:`M=\max_k s_{ik}` is computed
before applying the window. With dropout disabled, the effective weight is

.. math::

   a_{ij}=\frac{w_{ij}^2 \exp(s_{ij})}
                  {\sum_k w_{ik}\exp(s_{ik})+\epsilon\exp(M)}.

If the departing edge supplied the maximum, the extra term can change
abruptly. The ``max_rescale_epsilon`` finding identifies this dependence.
Its size depends on the logit gap and can be negligible. The report
uses ``role`` to separate the segment maximum from the windowed denominator.

To estimate its size for a contact in an MD trajectory, let :math:`S`
contain the surviving edges of one receiver and head. Hold their scores
fixed and take the departing window to zero. Define

.. math::

   m=\max_{k\in S} s_k, \quad g=\max(0,s_{\rm exit}-m), \quad
   D=\sum_{k\in S} w_k\exp(s_k-m)+\epsilon .

The absolute change of a surviving weight is

.. math::

   |\Delta a_j|=\frac{w_j^2\exp(s_j-m)}{D}
   \frac{\epsilon(\exp(g)-1)}{D+\epsilon(\exp(g)-1)} .

This comparison requires a surviving neighbor and a positive denominator.
It isolates the effect of maximum subtraction. A second forward pass at
the same coordinates with both directed edges removed measures the net
effect through subsequent layers. In periodic systems, identify each
contact by its atom indices and lattice shift. The example in
``scripts/audits/contacts/audit_real_contacts.py`` records both quantities. Inspect the
unmodified checkpoint before testing a different window. A new window
can change predictions throughout the transition region.

Triplet messages and pair energies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a sum into a target edge :math:`b`, let :math:`a` denote an incoming
edge and :math:`\mathcal T` the set of triplets. A common construction is

.. math::

   h_b = \sum_{a:(a,b)\in\mathcal T}
         w_3(r_a) w_3(r_b) f_{ab},\qquad
   m_b=w_2(r_b)h_b.

When :math:`a` disappears, :math:`b` may remain. A gate on :math:`b`
alone cannot prevent a jump in :math:`h_b`. Look for ``graph=triplet``
and ``leg=incoming``. At a shared cutoff a later gate on :math:`m_b`
can protect the target. If the triplet cutoff is smaller, the target can
lose all its triplets inside the pair graph. The compiler also checks
``leg=outgoing`` at that inner radius. The ``triplet_window`` input
supplies a polynomial factor on each leg.

.. code-block:: console

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_m3gnet.yaml --continuity
   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_allegro.yaml --continuity

The first example has a triple zero on each leg at 4 Å. Its outer radial
basis :math:`j_\ell(z_{\ell n}r/r_c)` has a simple zero at 5 Å. A simple
zero suffices for the energy and leaves the force unprotected. The power
uses analytic Bessel roots. Finite tables and floating point arithmetic
can leave small residuals.

The second example exposes ``edge_feature`` to ``EdgeReadout`` and
``EdgeEnergyReduce``. For :math:`E_i=C\sum_j H(x_{ij})` with fixed
:math:`C`, a smooth head with :math:`H(0)=0` preserves the order of a
vanishing feature. A trainable bias can violate that condition even when
initialized to zero. Inspect the built pipeline to include this path.
A standalone recipe cannot establish the behavior of an external head.

A window can lose its protection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Consider the same scalar window :math:`w(r_c)=w'(r_c)=0` in two messages,

.. math::

   m_{ij}=A(w(r_{ij})x_j)+b,\qquad
   \tilde m_{ij}=w(r_{ij})(Ax_j+b).

The first message approaches :math:`b` at the boundary. The second
approaches zero with zero first derivative. In ``irreps_linear`` a learned
offset is possible only for even scalar outputs (``0e``). The check follows
the option ``bias: true`` even if that parameter is currently zero.
After a projection with both scalar and tensor outputs the bound on
the packed feature applies to the whole group.

A different failure occurs when an operator skips the last empty
graph. For ``divide`` with ``skip_empty: true`` the result is

.. math::

   y_i = \begin{cases}
       x_i/d & |\mathcal E|>0,\\
       x_i & |\mathcal E|=0 .
   \end{cases}

For nonzero :math:`d` the difference of the two formulas is
:math:`(1/d-1)x_i`. A windowed sum approaching zero can protect the
transition. An earlier residual addition can leave a finite node state
and reopen it. Probe the last pair separately. An ordinary cutoff
crossing with another pair present never takes the empty branch.

When testing an edited recipe, build the proposed stack before loading
compatible weights. An installed block from a wider cutoff can have
identical parameter shapes. ``live_recipe_mismatch`` means the schedule,
program or window on the live block disagrees with the source. Compare
the installed block with the proposed one. Where the pipeline still
identifies a cutoff, :doc:`probe it numerically <recipe_measurements>`.
Such a probe tests that configuration at those coordinates.

Following a row across several graphs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A radial expansion can publish several gates in one tensor. For example,
the DPA3 embedding concatenates

.. math::

   [r,\ w_e(r),\ w_a(r),\ (r+\epsilon)^2,\ h_e(r)].

A direct split recovers each column's boundary condition. The default
polynomial switches have triple zeros at 6 Å and 4 Å, respectively.
When an angle uses :math:`w_a(r_1)w_a(r_2)`, each leg is protected at
4 Å. Substituting :math:`w_e(r_1)` leaves a nonzero factor on leg one
at that radius. The exponential switch has a finite left limit
:math:`\exp[-\exp(C(r_c-r_s)/r_s)]`. Its value can round to zero.

Use the same test for gathers on named edge sets. A directed edge and
its reverse have equal length. A gather onto one end of an angle does
not give a vanishing factor at the opposite end. For a torsion update

.. math::

   m_t=R_t\sum_{s,b}Y_{tsb}\,g_s(r_s)\,g_b(r_b)\,v_s,

the surviving target :math:`t` loses a summand when either source
:math:`s` or bridge :math:`b` disappears. Inspect
``torsions:quad`` in GemNet-Q. The source and center checks use
5 Å and 10 Å. A window on :math:`R_t` cannot protect either event.
In CHGNet the two bonds in the angle live on a 3 Å subset of a 5 Å
directed list. Both factors in the product of the two bond filters
must vanish at the smaller boundary. The atom update uses 5 Å.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_gemnet_q.yaml --continuity
   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_chgnet.yaml --continuity

For bounded mobile sites let :math:`\|u_i\|\le b_i` and let :math:`r_s`
be the site cutoff. The nuclear list is sufficient when

.. math::

   \|R_i+u_i-R_j-u_j\|\ge \|R_i-R_j\|-b_i-b_j,\qquad
   r_{\mathrm{parent}}\ge r_s+b_i+b_j.

The C3 support returned by ``site_neighbors`` therefore protects a
parent-edge reduction if the message retains this factor. In the
cloud program the reference positions are the initial centers. Each
step bounds the motion relative to those references. The compiler
checks the memory increments :math:`w\,\Delta m`, the three weighted
message banks, and the attention denominator independently. With
:math:`A_i=\exp(4\tanh(a_i/4))>0` the anchored weights are

.. math::

   \alpha_{ij}=\frac{w_{ij}\exp(\ell_{ij})}
                      {A_i+\sum_k w_{ik}\exp(\ell_{ik})}.

A removed pair then contributes zero mass in the limit even if it was
the only neighbor. The nuclear lift and moving pairs have distinct
``short`` and ``cloud`` entries. A nuclear crossing alone does not
measure every moving-center event.

Reading the result
^^^^^^^^^^^^^^^^^^

* ``guarded`` means the checked live paths meet the requested local
  conditions. This assumes smooth fixed-branch operations, the specified
  graph builder, and fixed fragment labels when supplied. Order 0 checks
  energy, order 1 includes forces, and order 2 includes the Hessian.
* ``risk`` identifies a structural way to lose the guarantee. A trained
  parameter, an unreachable threshold or a cancellation can still make
  the measured jump zero.
* ``unknown`` identifies a missing bound, an unresolved switch or an
  unsupported map. A report containing both risks and unknowns retains
  both in ``checks`` and reports ``risk`` overall.

Check ``boundary_scope`` first. A built energy model can follow the
calculation to ``E``, including the readout. A bare recipe ends at its
exposed features. Read ``step``, ``block``, ``operation`` and ``path`` for
the local calculation and ``trace`` for the route to the selected
output. Tied blocks are visited on every scheduled use. ``domains``
records the operands and bounds used for divisions and roots.
In ``domains``, ``result`` now uses ``separated`` where earlier reports
used ``bounded`` for a shifted operand that stays away from zero near
the contact. For an edge factor, inspect ``growth`` for the result's
signed order, boundedness and derivative estimates.
``two_sided`` indicates matching upper and lower magnitude bounds.
Negative derivative orders are upper estimates and allow divergence.
An unavailable estimate is reported as ``null``.

For a conditional, follow ``row_gates`` in the check. Each entry
records the product, the changed row, the rows where the factor
vanishes and the order credited. A jump in a sender feature can
survive multiplication by a receiver gate. A ``mixed`` row means
an aggregation has combined possible origins. An ``unknown`` row
means the map lacks an incidence proof. Neither earns gate credit.

For example, a clipped spherical Bessel feature at 3 Å inside a
5 Å graph can have a nonzero inner slope and a zero outer slope.
Choose ``cutoff=3.0`` to probe that feature while retaining neighbors
out to 5 Å. A ``scalar`` condition has no atomic cutoff. To investigate
such a threshold, vary the actual operand, such as the sum of neighbor
weights, and record the selected branch.

Before assigning a finding to a published model, check
:doc:`recipe_continuity_sources`. It compares each flagged YAML with the
reference path. The historical MD17 measurements used an earlier
Enerzyme port. Both the current recipe in the example below and the
public OAM weights use bias-free radial maps. See :doc:`recipe_public_variants`.

The ``neighbor_cap`` finding is independent of the radial window. Two edges
can exchange rank :math:`K` strictly inside the cutoff, where both weights
are finite. The original `eSCN setup <https://proceedings.mlr.press/v202/passaro23a/passaro23a.pdf#page=5>`_
used a cap of 20. `eSEN section 5.3 <https://arxiv.org/pdf/2502.12147#page=5>`_
studies this switch and the cutoff envelope separately. A paper's cap is
never inferred from a model name.
For a directed nearest-neighbor cap, the
:ref:`equal-distance test <neighbor-swap-probes>` keeps the pose and
all remaining edges fixed.

This audit covers local topology changes visible in the recipe. It cannot
certify the entire potential, arbitrary preprocessing or readouts, the
smoothness of a local frame, or stability of a trajectory. Validate flagged
contacts by rebuilding both graphs in double precision. Changing a gate or
removing a bias changes the model and requires a fresh accuracy check.

Measure a trained model
^^^^^^^^^^^^^^^^^^^^^^^

A static report identifies a vulnerable path. To estimate its impact, run
the same pipeline and weights on both sides of actual contacts. For example,
after running the MD17 aspirin experiment in ``scripts/uno_real_contacts.md``,
set ``A`` to its output directory and run

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_equflashv2.yaml \
       --continuity --suggest --checkpoint "$A/equflashv2.pt" \
       --trajectory "$A/aspirin-equflashv2-0.5fs.npz" --energy-scale std \
       --energy-balance --energy-tolerance 1e-5 > contacts.json

Expect ``guarded`` and no suggested edit for this recipe at first order.
The measured contact residuals depend on the checkpoint and trajectory.

Use a trusted PyTorch state dictionary, either directly or under
``state_dict`` or ``model``. Keys must match the selected Modelhub pipeline.
The CLI loads tensor weights on CPU and performs the probes in double
precision. The NPZ contains unwrapped ``R[frame, atom, 3]`` and integer
``z[atom]``. For a water-dependent role graph also supply a fixed binary
``hoh_o_mask[atom]`` marking the water oxygens. For a fully periodic trajectory
supply ``cell[3, 3]`` or ``cell[frames, 3, 3]`` with lattice vectors as rows.
See :doc:`recipe_measurements` for work and stress on changing cells.
Use the same length unit for coordinates, lattice and cutoffs.

The evaluator rebuilds the candidate list on overlapping intervals.
To see why a positional skin alone is insufficient, let
:math:`H=H_0(I+A)` and :math:`R=R_0(I+A)+q` relative to the first
frame of an interval. An image displacement obeys

.. math::

   d=d_0(I+A)+q_j-q_i,\qquad
   \|d\| \ge (1-\|A\|_2)\|d_0\|-2\max_i\|q_i\|.

For a list of radius :math:`r+s`, guarantee that omitted images stay
outside :math:`r` by keeping
:math:`(r+s)\|A\|_2+2\max_i\|q_i\|<s`. Both changes interpolate
linearly. The implementation inflates endpoint bounds by
:math:`1+2\epsilon_{\max}` to cover probes beyond the endpoints.
If even a single step gives a deformation bound of one or more, use
more closely spaced frames.

Predictions use model units by default. ``--energy-scale std`` multiplies
energy and forces by the checkpoint's training standard deviation. A numeric
factor also works. Energy offsets cancel. Use ``--energy-balance`` only if
``U`` and ``K`` are synchronized potential and kinetic energies from this
same model in the scaled units. Set ``--probe-cutoff`` when the report lists
multiple atomic radii. For instance, the ViSNet-PiMA recipe uses
5 Å for local messages and 15 Å for its dipole field. The evaluator
retains the larger list when probing either boundary. Otherwise a disappearing
local contact would incorrectly remove the field interaction as well.
The inverse powers in the multipole kernel still have a finite limit at
15 Å, which is reported separately as ``hard_multipole_cutoff``.

Between frames, solve :math:`|v_0+t(v_1-v_0)|^2=r_c^2` for each pair
and lattice shift. A passage counts once for both directed edges. For an
isolated crossing at :math:`R_*`, define :math:`d=R_{n+1}-R_n` and
:math:`R_\pm=R_*\pm h d`. Remove the smooth work estimated from the forces,

.. math::

   J_h = E(R_+)-E(R_-)+h\,(F(R_+)+F(R_-))\cdot d,
   \qquad h \in \{10^{-3},10^{-6}\}.

Inspect ``calibration.summary`` at both scales. A persistent residual can
indicate a step. The force difference also includes ordinary smooth
variation. The optional absolute energy and force tolerances count fine
probes exceeding either requested threshold. Choose them for the target
units and application. Dynamic probes measure energy and forces only,
including when the static order is two.

.. code-block:: python

   from enerzyme.models.mp.recipe import calibrate_continuity

   result = calibrate_continuity(
       model, positions, atomic_numbers=z, energy_scale=scale,
       energy_tolerance=1e-5, suggest=True,
   )
   observed = result["calibration"]
   print(result["status"], observed["coverage"], observed["above_tolerance"])

A ``complete`` measurement covers all detected crossings at this radius.
``no_events``, ``unresolved`` and ``partial`` distinguish absent, coincident
and partially isolated events. Cumulative jumps are withheld for incomplete
coverage. The measured effect belongs to the whole model at that radius.
``calibration.checks`` indexes the corresponding static paths. The static
verdict stays unchanged. The default evaluator uses a private copy of
an atomic pipeline. It retains the parent list and rebuilds uncapped
triplet, bond-angle and named views for each displacement. Several paths
can therefore refer to one event. For a custom graph pass
``evaluate(batch)`` in Python to rebuild the actual inputs at each
radius probe. Return energies of shape ``[B]`` and forces of shape
``[B, N, 3]``. This callback still probes atomic radius crossings.
Use the built-in evaluator with ``max_neighbors`` and ``cutoff`` for
directed substitutions. Changes of fragment membership require
separate tests.

When a standalone recipe lacks an input condition
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipes/weighted_paths.yaml --continuity --suggest
   python -m scripts.audits.contacts.audit_topology_catalog results/contacts --suggest

Read ``design.input_contract`` when the upstream layer is unspecified.
For one missing input, the compiler retries the same analysis with
vanishing powers 1, 2 and 3 and reports the smallest sufficient power it
finds. For the force check above, the RBF must provide at least a double
zero at 5 Å. If two copies of the same RBF are multiplied, their powers
add. If another path is already unsafe, improving this input alone may
not suffice. Then no contract is returned.

The original report stays ``unknown`` and the suggested contract has
``verified=false``. The catalog also evaluates the default layer stack
separately under ``default_pipeline``. A raw Gaussian feature
:math:`\exp[-\beta(r-\mu)^2]` is generally nonzero at the cutoff.
A cosine window on that feature gives a double zero. For an external
neighbor list, ``requires_external_radius_graph`` also requires complete
uncapped pairs through the specified radius. Inspect the real embedding
and list builder before relying on that conditional result.

Find the branch that changes the energy
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In ``weighted_paths.yaml`` the final tensor product already has a
window. Trace the inputs of the earlier sum. With sender states
:math:`x_j`, spherical harmonics :math:`Y_{\ell m}` and radial
features :math:`b_{c\ell}`, the first environment is

.. math::

   h_{ic\ell m} = \sum_{j \in N(i)}
   b_{c\ell}(r_{ij})\,x_{jc}\,Y_{\ell m}(\hat r_{ij}).

Deleting an edge changes :math:`h_i`, which other edges can still read.
The final gate suppresses only the disappearing edge's own message.

To localize the effect, keep the positions on the inside of a crossing
fixed. Delete both directed edges in one evaluation. In the other,
leave the graph intact and zero the contribution of those two rows at
one of the sums, including its derivative. Compare the force components.
For each of three MD17 aspirin fits, take the maximum over 80 crossings
at 5 Å, then the median over fits. In FP64 the difference was
5.604 kcal/(mol Å) for the original network and also 5.604 when masking
only the final message. Masking the first sum instead reduced it to
:math:`1.48\times10^{-5}`. Masking both gave zero. This comparison uses
finite offsets from the crossing. It isolates an observed mechanism.

The following fixed intervention makes the earlier sum vanish smoothly.

.. code-block:: yaml

   - [inner, mul, rbf, window]
   - [seed, degree_modulate, inner, atoms, angular]
   - [environment, sum_receiver, seed]

Keep the final gate. With the same weights and this change on every
edge, the median maximum work residual fell from 1.447 to
:math:`1.33\times10^{-13}` kcal/mol. Force MAE on 256 withheld frames
increased from 7.25 to 12.97 kcal/(mol Å). That number measures how
dependent the stored weights were on the removed signal.

We then refit both 1,781-parameter programs for 3,000 AdamW updates
per seed (2026, 2027, 2028), matching the initial tensors and minibatch
order within each pair. The 256 evaluation structures had no training
or validation IDs in common with the fits. We used the same 80 contact
events and FP64 evaluation for both programs.

.. list-table:: Effect of the inner window after refitting
   :header-rows: 1

   * - Measure
     - Original median
     - Windowed median
     - Pairs improved
   * - Maximum absolute work residual (kcal/mol)
     - 1.581
     - :math:`2.28\times10^{-13}`
     - 3/3
   * - Energy MAE per atom (kcal/mol)
     - 0.174
     - 0.130
     - 2/3
   * - Force MAE (kcal/(mol Å))
     - 7.234
     - 7.333
     - 1/3

The windowed networks passed a :math:`10^{-5}` kcal/mol work limit on
these crossings. The three paired force MAE changes were −0.679, +0.032
and +0.128 kcal/(mol Å). Their median differs from the difference of
the two medians. Use :doc:`paired comparison <recipe_paired>` to
keep the seeds together. Three pairs on one molecule do not determine
a ranking on new systems.

Declaring the external list radius
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For ``edge_set: lr`` the input list itself selects the rows. Supply
``--external-cutoff`` only when the list builder is known. The optional
XequiNet cosine implementation returns

.. math::

   w(r)=\tfrac12[1+\cos(\pi r/R)].

It has a double zero at :math:`R` and increases again just beyond
:math:`R`. If the input builder emits all pairs through a different radius,
removing a row can leave a finite step. This affects both smaller and
larger radii. With the optional embedding available, compare

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_xpainn.yaml --continuity --external-cutoff 5
   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_xpainn.yaml --continuity --external-cutoff 5.5

The Python keyword is ``external_cutoff`` on both analysis and calibration.
For trajectory replay this value controls the actual parent list rebuilt
for each probe. ``--probe-cutoff`` selects a reported boundary to inspect.
Without a declared input radius the topology stays unresolved. If an
optional layer is unavailable, the recipe-only result remains partial.

A multipole field can read the original list even when local messages
use a shorter cutoff. At field radius :math:`R` with positive switch
width :math:`h`, the dense and sparse PiMA kernels multiply the charge,
charge–dipole and dipole–dipole terms by

.. math::

   x=\operatorname{clip}((R-r)/h,0,1),\qquad
   w=x^3(10-15x+6x^2).

The triple zero protects the first two derivatives at :math:`R`.
This conclusion requires a matching live kernel and a list reaching
the field radius. A shorter list truncates the interaction early.
A zero switch width leaves a hard cutoff. Local message paths have
their own checks. A smooth long-range field cannot fix a short-range
jump. The numerical examples and counterexamples are in
:file:`test/recipes/test_continuity_provenance.py`.

Consider an alternative design
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Pass ``suggest=True`` to ``explain_continuity`` or use
``--continuity --suggest`` without a trajectory. Read ``design.actions``
alongside the indexed checks. For a supported sum, the compiler tries a
window after a biased projection or immediately before aggregation.
It checks the edited source against the same stack and requested order.
Only a locally guarded result produces ``design.candidate``. Native templates,
unresolved topologies and unsupported edits retain advice alone.

.. code-block:: python

   from copy import deepcopy
   from enerzyme.models.mp.recipe import explain_continuity

   report = explain_continuity(model, suggest=True)
   candidate = report["design"]["candidate"]
   if candidate is not None:
       trial = deepcopy(build_params)
       trial["recipe"] = candidate["recipe"]
       print(candidate["edits"])

Use ``trial`` with the original recipe layer stack for a separate training
run. For a standalone recipe, use the returned recipe directly. A
post-projection window changes predictions in the switching region.
The compiler never installs the candidate or migrates weights. Compare
accuracy on identical held-out frames and energy conservation on paired
initial conditions before choosing a design.

4. Extend the compiler
-----------------------

YAML composes a fixed vocabulary. Arbitrary Python, new geometric layouts
and new kernels require implementation work. Start by deciding whether
your change introduces new model semantics or another implementation of
existing semantics.

* **A new model operation** needs public syntax, input and output types,
  shape checks and a differentiable implementation. Start in
  ``enerzyme/models/mp/recipe/ir.py`` and ``v2.py``, follow the relevant
  operation into ``lower.py`` or ``lower_v2.py``, and update
  :download:`the editor schema <../../../enerzyme/config/recipes/recipe.schema.json>`.
  Add graph requirements for new geometry, invalid-input tests and an
  executable model. Keep reusable physical layers and embeddings in the
  regular stack when they supply independent inputs or consume predictions.
* **A new equivalent implementation** can remain private. Follow
  ``_gated_reduction`` in ``rules.py``. Check the root, all consumers,
  representations and widths before returning an edit. Use the search-only
  rules for an alternative with an uncertain performance or numerical
  trade-off. Compare the original and rewritten graphs on identical weights.
  Add a counterexample where an extra consumer or a different domain blocks
  the rule.
* **A named binding** must read the original live parameters. Follow
  ``bind.py`` and the matching ``bind_*.py`` adapter. Verify strict loading
  in both directions, optimizer order, shared parameters and force training.
  For multi-layer changes across the Core boundary, inspect ``mp/fusion.py``
  and its field, hook and runtime guards.

Start with ``test/compiler/test_compiler_guides.py`` for the examples,
``test/compiler/test_recipe_search.py`` for graph selection and
``test/bindings/test_recipe_binding.py`` for named checkpoints. Use
:ref:`recipe-so2-bindings` for larger spherical networks and
:doc:`recipe_operators` for individual rows. See :doc:`recipe_examples`
to choose a complete architecture.
