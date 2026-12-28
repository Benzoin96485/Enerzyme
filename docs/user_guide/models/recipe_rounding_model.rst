Conditional rounding and reverse arithmetic
============================================

The CPU replay in :doc:`recipe_numerics` encloses the difference
between one measured execution and a real calculation. An extra
question is how large a difference **any** execution could have on
the fixed trace under an arithmetic model. This page lists the
assumptions and the information retained during propagation.
For a first run and an example report see :doc:`recipe_trace`.

Arithmetic assumptions
-----------------------

Pass a positive integer ``elementary_units`` to request an additional
propagation. The CLI value four illustrates a hypothesis about elementary
functions. It has no status as a measured library guarantee.
Let :math:`u=2^{-24}` or :math:`2^{-53}` and let :math:`\eta` be
:math:`u` times the smallest positive normal number. Assume round to
nearest with gradual underflow and no overflow. For a sum of exact terms
with absolute sum :math:`S`, maximum arithmetic path length :math:`d` and
:math:`m` rounded operations, expand the rounding factors along each
path. For :math:`du<1` a sufficient local radius is

.. math::

   \rho(S,d,m)=\frac{duS+m\eta}{1-du} .

Each term accumulates at most :math:`du/(1-du)` relative error, and
each additive underflow contribution is amplified by at most
:math:`1/(1-du)`. Evaluate :math:`S` over input intervals. Add this
radius to the interval image of each operation before visiting its
consumers, including the operations of the VJP. If the scale is
identically zero the model assumes an exact zero result.

* An elementary arithmetic step uses :math:`d=m=1`. A reduction of
  :math:`n` terms permits any binary tree with :math:`d=m=n-1`.
  A scatter sum includes the initial value of its destination.
* For :math:`b+\sum_i w_i x_i` use
  :math:`S=|b|+\sum_i|w_i x_i|`, :math:`d=n+1` and :math:`m=2n`.
  Without bias subtract one from each count. These cover optional
  multiply-add contraction within the dot product. Other pointwise
  products and sums use the stated graph order.
* Division, reciprocal and square root assume a rounded result.
  Exponentials, trigonometric functions, reciprocal square root,
  softplus on its nonlinear branch and sigmoid use
  :math:`d=m=k` for the supplied budget :math:`k` with the absolute
  function value as :math:`S`. Small integer powers use repeated multiplication.
* Softmax uses shifted exponentials, a sum and a reciprocal. With output
  :math:`p` and incoming derivative :math:`g` its reverse expression is
  :math:`p\odot(g-\langle g,p\rangle)`. One-axis layer normalization
  uses centered squares, mean, and reciprocal square root. For normalized
  values :math:`z`, inverse deviation :math:`s` and incoming derivative
  :math:`g` after the affine gain, its input derivative uses
  :math:`s(g-\bar g-z\,\overline{gz})`.

**Cancellation in any reduction tree.** A tighter local radius applies
to sums, dot products and each scatter destination. Let :math:`S` bound
the sum of the absolute terms (including any bias) and :math:`T` bound
the absolute value of the exact total on the input intervals. Take
:math:`T\le S`. If the positive and negative masses are :math:`P,N`,
every subtree sums a subset and its exact magnitude is at most

.. math::

   \max(P,N)=\frac{P+N+|P-N|}{2}\le\frac{S+T}{2}.

The root costs only :math:`T`. With :math:`a` additions,
:math:`p` multiplications, :math:`d=a+\mathbf 1_{p>0}`, put

.. math::

   C=\mathbf 1_{p>0} S
     +\mathbf 1_{a>0}\left(T+(a-1)\frac{S+T}{2}\right),\qquad
   \rho_{\rm tree}=\frac{uC+(a+p)\eta}{1-du}.

For a node with exact subtree total :math:`s` the propagated error is
:math:`(1+\delta)(e_L+e_R)+\delta s+\xi`, where
:math:`|\delta|\le u` and :math:`|\xi|\le\eta`. Sum the local terms
:math:`\delta s+\xi`, allowing amplification by at most
:math:`1/(1-du)` on each path. Multiplication leaves together cost at
most :math:`S` before this amplification. A fused multiply-add removes
one multiplication charge. This argument allows an unbalanced tree,
retains the intermediate overflow check :math:`S+\rho_{\rm tree}` and
applies to the forward and reverse replays. In the four-term check
``(7, -5, -4, 2)`` the relative-error part falls to one third of the
original sum bound and half of the dot-product bound. Run
``python -m pytest test/certification/test_roundoff_reductions.py``
to enumerate the trees, permutations and local rounding signs.

**A second bound from the same leaves.** The preceding estimate can
charge almost the entire sum at many different internal nodes. Those
subtrees all come from a single binary tree. For :math:`n=a+1\ge3`
leaves :math:`y_i`, put :math:`t=\sum_i y_i` and
:math:`q=\sum_i y_i^2`. The implementation takes the smaller of the
addition charge above and

.. math::

   \frac{A_n}{n}|t|+\sqrt{\frac{U_n}{n}\left(q-\frac{t^2}{n}\right)},
   \qquad A_n=\frac{(n-1)(n+2)}{2},\quad
   U_n=\frac{(n-1)(n-2)(n^2+7n-12)}{12}.

All endpoints are rounded outwards. For a matrix product the second
moment is a contraction of elementwise squares. An additive bias or a
scatter destination's initial value contributes one more leaf.
Product, underflow and overflow checks stay in force.

To see why this covers any order, write :math:`s_v` for the sign of
the exact sum at an internal node. Let :math:`d_i` be the sum of those
signs on the path from the root to the parent of leaf :math:`i`,
including both endpoints. The sum of the absolute internal totals is
:math:`\sum_i y_i d_i`. The sum of leaf depths bounds
:math:`\sum_i |d_i|`. Common ancestors cancel in :math:`d_i-d_j`, so
its magnitude is at most the distance between the two parents.

Write :math:`B_n=(n-1)n(2n-1)/6+(n-1)^2`. The sum of leaf depths
is at most :math:`A_n` and the sum of their squares at most
:math:`B_n`. Both follow by induction from zero at one leaf. Split
at the root into trees with :math:`k,m` leaves, where :math:`k+m=n`.
The differences

.. math::

   A_n-A_k-A_m-n &=(k-1)(m-1),\\
   B_n-B_k-B_m-2(A_k+A_m)-n &=(n+3)(k-1)(m-1)

are nonnegative. The sum of **squared parent distances** over
unordered pairs is at most :math:`U_n`. Within each child use the
induction hypothesis. For a pair crossing the split, the distance
is the sum of the two leaf depths in their respective child trees.
The resulting bound is

.. math::

   U_k+U_m+m B_k+k B_m+2A_k A_m=U_n-(k-m)^2\le U_n.

Finally :math:`\sum_i(d_i-\bar d)^2=\sum_{i<j}(d_i-d_j)^2/n`.
Separate the means and apply Cauchy–Schwarz to the centred vectors
:math:`y,d`. This gives the stated charge without a depth assumption
on the execution kernel. For eight equal unit leaves it falls from
56 to 35. The extreme comb order attains 35.

For a nonnegative second moment :math:`v` and positive representable
:math:`\epsilon`, the correctly rounded sum is at least :math:`\epsilon`.
The interpreter tracks squares through reshapes, means and contractions
with nonnegative weights. It evaluates the inverse square root at the
monotone endpoints before forming an interval. This retains the floor
even when the radius of a very wide symmetric ball would swallow it.
The sigmoid likewise uses monotone endpoints with nonpositive exponents.

For a receiver maximum computed by scatter and gathered using the
same indices, the compiler checks that every score participates in the
maximum subtracted from its row. It can then impose
:math:`z_{ih}-\max_{j:r_j=r_i}z_{jh}\le 0` before bounding the exponential.
An initial value in the maximum reduction also preserves this inequality.
The bound retains the elementary-function rounding term. A shorter
scatter index, different gather or mutable score prevents this step.

For the denominator of a grouped softmax, a stronger check requires
matching scatter and gather indices, complete coverage, a fresh zero
accumulator and a maximum that excludes the initial value. Each occupied
group then contains at least one zero shifted score. In real arithmetic

.. math::

   \epsilon+\sum_{i:r_i=j} w_i\exp(z_i-\max_{k:r_k=j}z_k)
     \ge \epsilon+\min_{i:r_i=j}w_i .

Use :math:`w_i=1` in the unwindowed case.
The rounded ``winner_floors`` use a positive window lower bound, the
elementary allowance at zero and reduction errors, including possible
negative tails from the absolute underflow allowance on the other terms.
Let :math:`D\ge F>0` be the gathered denominator with its verified floor.
If the numerator :math:`a` is the exact same trace value accumulated
into this group, the reduction proof supplies
:math:`D\ge(1-\gamma_d)a-b` for :math:`a\ge0`. Here :math:`b` covers
the sum of negative tails and absolute rounding errors. With
:math:`a\ge-\ell` this also bounds the ratio before the division rounds,

.. math::

   |a/D|\le\max\left(\frac{1+b/F}{1-\gamma_d},\frac{\ell}{F}\right).

Another numerator divided by the same denominator can use the floor
alone. Even a scaled copy needs its own numerator bound.

For ``weighted_norms`` the interpreter checks the index permutation
between a feature and its contribution to the second moment. Before
rounding, for channel width :math:`n` and positive degree weights,

.. math::

   m=\epsilon+\sum_\ell w_\ell\,\frac1n\sum_i x_{\ell i}^2
       \ge \epsilon+\frac{\min_\ell w_\ell}{n}x_{\ell i}^2 .

Carry a lower bound :math:`c x_{\ell i}^2-a` through the square,
reduction, division, weighted contraction and addition of epsilon.
At each rounded step with depth :math:`d` and count :math:`b`, apply
:math:`c\gets(1-\gamma_d)c` and
:math:`a\gets(1-\gamma_d)a+b\eta/(1-du)` after the exact step, where
:math:`\gamma_d=du/(1-du)`. When :math:`c>0, a\le0`, use
:math:`|x_{\ell i}|/\sqrt m\le 1/\sqrt c` before charging reciprocal
square root, gain and final product errors.

Keep the row correlation through the reverse pass
-------------------------------------------------

The derivative of reciprocal square root contains the cube of the
saved inverse. Treating that cube and the feature that generated it
as independent permits both to be large simultaneously. Let :math:`X_j`
be the largest absolute feature in row :math:`j`, :math:`s_j` its
rounded inverse deviation, :math:`M` an upper bound on all :math:`|s_j|`
and :math:`X_j|s_j|\le C` the preceding normalization estimate. For
positive :math:`C,M` introduce an auxiliary row variable

.. math::

   a=C/M,\qquad t_j=\max(1,X_j/a),\qquad
   X_j\le a t_j,\qquad |s_j|\le M/t_j .

The interpreter stores inequalities :math:`|v_i|\le c_i t_{j(i)}^p`.
Propagate the exact row indices through views and broadcasts. Products
of matching rows add powers. Sums require one row per result. For a
sum of depth :math:`d` with :math:`1\le t_j\le L`, charge

.. math::

   c_{\rm rounded}\le
     \frac{\sum_i c_i+d\eta L^{\max(0,-p)}}{1-du}.

For a product use the product of coefficients and :math:`d=1`.
The power of :math:`L` covers gradual underflow even on an inverse
power. If the combined power is nonpositive, the coefficient alone
bounds the magnitude. ``correlated_products`` records intersections
before the operation's overflow check. ``row_scale_refinements`` records
tightening after rounding. A different source or row, a write through
an alias, or a cut at externally saved operands precludes this
cancellation. Intermediate overflow checks remain active.

For native layer normalization, ``recomputed_norms`` requires a common
input, shape and both saved statistics from the same forward operation.
Forward and backward can round :math:`x-\mu` separately. If their
results are :math:`c_f,c_b`, then
:math:`|c_b|\le(|c_f|+2\eta)/(1-2u)`. Apply the forward product cap to
the first term and charge the remaining inverse-scaled absolute error
and final multiplication separately.

Softplus at positive :math:`\beta` uses the scaled input :math:`t=\beta x`,
tests :math:`t` against its threshold :math:`T` and divides the forward
value by :math:`\beta`. For :math:`\beta=1`, if a rounded input interval
:math:`[a,b]` crosses it, enclose both one-sided branches. Take the hull
of the rounded :math:`\log(1+\exp x)` on :math:`[a,T]` and the identity
on :math:`[T,b]`. In the executed backward pass use the corresponding
sigmoid and one, then multiply by the incoming derivative.
``softplus_hulls`` counts these cases. The real reference must still
resolve its branch.

**Reduced comparisons.** A test such as ``(x == 0).all(dim=1)``
can be false even when a single component's interval contains zero.
For each entry of a scalar comparison form a lower mask :math:`l`
of certain truths and an upper mask :math:`h` of possible truths.
For any admissible mask :math:`b`, monotonicity gives

.. math::

   R(l)\le R(b)\le R(h),\qquad R\in\{\mathrm{all},\mathrm{any}\}.

The interpreter requires equal results at both endpoints for **every**
consumer, including the specified reduction axes. The comparison must
have only these direct read-only uses. ``reduced_guards`` lists the
comparisons resolved this way. Returning a component of the mask,
selecting an ambiguous minimum index, or using an unresolved reduced
result still requires a separate proof.

**Private selections.** The joint pass also handles an ambiguous
comparison when every use is a real ``where`` and both inputs have
already been evaluated. For ``where(mask, a, b)`` with branch intervals
:math:`A,B`, the output interval is

.. math::

   Y_i=\begin{cases}
   A_i & l_i=1,\\
   B_i & h_i=0,\\
   \operatorname{hull}(A_i\cup B_i)& l_i=0,\ h_i=1.
   \end{cases}

The first two cases keep the signed dependence of the selected value.
For an ambiguous entry the pass discards that dependence and charges
the full diameter of :math:`Y_i` for the difference of two executions.
For the backward pass of ``clamp``, a private in-place intersection of
two fresh comparisons has bounds :math:`l_1\land l_2` and
:math:`h_1\land h_2`. A derivative jump from zero to one can therefore
cost one even for an arbitrarily small rounding perturbation.

``selection_hulls`` lists the selections that required this enclosure.
Both possible values must be finite. A mask that escapes through an
alias, an index or a separate output still needs a definite result.
The real reference must resolve its own branches, and this rule
does not cover Python control flow.

The norm pullback may divide by a saved zero norm and immediately
overwrite the entire affected row. The interpreter checks that the
quotient has a single reader and that the mask tests this same unmodified
denominator for equality to zero. It must establish each mask entry.
Only then can it supply a dummy quotient on overwritten rows. The
``real_reference.masked_ratios`` list records the matched sites.

These formulas assume working-format accumulation and reassociation only
within reductions. A fused library routine with a different evaluation
scheme requires independent validation. An unhandled guard, possible
overflow, invalid denominator or observed output outside the predicted
interval yields ``unknown`` in ``propagated``. A successful check remains
conditional on the listed arithmetic assumptions. GPU dispatch, reduced
precision accumulation, flush-to-zero and training derivatives are
outside this CPU diagnostic.

Split the forward and reverse contributions
-------------------------------------------

With ``split_vjp=True`` the analysis locates the unit seed on the summed
energy and saves the live forward operands. Let :math:`V` include the
negative sign of the force, :math:`s` denote real saved values,
:math:`\widehat s` their measured counterparts and :math:`\widehat V`
the executed reverse implementation. Then

.. math::

   \widehat V(\widehat s)-V(s)
   =\underbrace{V(\widehat s)-V(s)}_{\text{saved forward values}}
   +\underbrace{\widehat V(\widehat s)-V(\widehat s)}_{\text{reverse arithmetic}}.

The two norms can cancel in the vector sum. A simple FP64 example is
:math:`E(x)=((x+2^{54})-2^{54})^2` at :math:`x=1`. Rounding the inner
sum removes the unit increment. The force changes by two entirely
through the saved value. The reverse arithmetic contributes zero.
Read ``frobenius_lower`` and ``frobenius`` for both split terms. The
uncertainty of the first term includes the radii of both real VJPs.
The second term has just one real reference. The split uses the
precision reached by the full calculation. If either term remains
unresolved, raise ``--bits`` or run the reverse calculation separately.

To isolate just the second term, use ``enerzyme certify --method vjp``
or ``certify(model, graph, method="vjp")``. This executes the forward
pass and checks exact replay of its measured outputs. It starts the
real calculation at the unique unit seed using the live saved tensors
as exact operands. This can work even if a forward choice such as an
angular bin cannot be resolved in real arithmetic. The only check is
``reverse_Fa``. With ``--elementary-units`` its conditional bound is the
smaller available endpoint from direct propagation and optional signed
transfer, separately for each norm. No energy, total force or GPU bound
follows from this calculation.

``conditional_on_saved_forward`` uses the actual saved tensors as
boundary conditions. It cannot certify a future forward evaluation.
Dependency loss can make either bound too loose for a precision
decision. A possible interval overflow leaves the question open.
For worked examples see :ref:`roundoff-coverage`.

Track shared errors through the backward pass
----------------------------------------------

With ``--elementary-units`` set, add ``--adjoint-transfer``. A
coordinate VJP is linear in its incoming adjoints when the saved values
are fixed. Write the difference between two evaluations at site :math:`i` as

.. math::

   e_i=\sum_{j<i} A_{ij} e_j + d_i,\qquad |d_i|\le r_i.

Here :math:`A_{ij}` uses the midpoint of each coefficient enclosure.
For a scalar coefficient :math:`a\in[m-h,m+h]` and adjoints of magnitude
at most :math:`M` in both runs, include :math:`2hM` in the local budget
along with rounding. Pull a unit vector for one force component back
through these signed maps. At each input accumulate all uses, including
broadcasts, repeated gathers and overlapping scatters, before taking
absolute values. For the resulting duals :math:`\lambda_i` the bound on
that component is :math:`\sum_i|\lambda_i|^\mathsf T r_i`. The report
lists the largest contributions summed across all output components.

The interval calculation of the dual can itself lose a cancellation.
At each visited site let :math:`m_i` be the midpoint of the combined
dual and :math:`h_i` a componentwise radius. If the execution intervals
have maximum diameter :math:`D_i`, then :math:`\|e_i\|_\infty\le D_i`.
Use

.. math::

   \lambda_i^\mathsf T e_i
      &=\sum_{j<i} (A_{ij}^\mathsf T m_i)^\mathsf T e_j
           + m_i^\mathsf T d_i+(\lambda_i-m_i)^\mathsf T e_i,\\
   |m_i^\mathsf T d_i+(\lambda_i-m_i)^\mathsf T e_i|
      &\le |m_i|^\mathsf T r_i+D_i\|h_i\|_1 .

Only the midpoint continues through the signed maps. The last
term already contributes to the bound. ``dual_remainder_l1``
reports its sum across sites and output components. This uses the
same arithmetic hypotheses as the forward intervals. It also applies
to the combined forward and reverse transfer below.

For example, if :math:`A^2=0` and
:math:`e_i=A e_{i-1}+d_i`, only the last two local errors reach
the output in exact arithmetic. Repeated interval matrix products
can still grow. An 80-step example in
``test/certification/test_roundoff_joint.py`` checks the result
against the exact worst case.

To tighten the intermediate magnitude :math:`M`, the transfer also
propagates a Euclidean radius around a common binary centre. An operator
norm bounds the inherited part, with repeated indices counted at their
combined squared gain. Add the joint norm of the local radii including
the cost of recentering. Intersect the result with the coordinate
intervals.

``--adjoint-block-size 32`` enables transfer and stores directional
information in groups of up to 32 adjacent components. Valid sizes
range from 1 to 256. Smaller blocks use less memory. A channel split
across multiple axes can carry a shared perturbation. Starting at the
last axis, the pass includes preceding axes until a full group fits.
It preserves the first axis of tensors with at least two axes.
For example, a tensor of shape :math:`(6,8,5,1)` gives six groups
of 32 and six of eight. Destinations use the same order for dense
products, broadcasting and scatter operations. Changing the group
size can change the tightness in either direction.

For either evaluation, the deviation :math:`z` from its common centre
obeys :math:`(u^\mathsf T z)^2\le u^\mathsf T Q u` for **every**
direction :math:`u`. Sum all maps from a shared source row :math:`j`
to obtain :math:`A_j`, then form :math:`H_j=A_j Q_j A_j^\mathsf T`.
Let :math:`b_i` bound the fresh component deviations including recentering.
Cauchy–Schwarz gives the following valid output matrix for any positive
:math:`p_j`

.. math::

   Q_\mathrm{out} =
   \left(\sum_i b_i + \sum_j p_j\right)
   \left(\operatorname{diag}(b) + \sum_j H_j / p_j\right).

The implementation uses upper endpoints for
:math:`p_j=\sqrt{\operatorname{tr} H_j}` and omits proved zero images.
This handles correlated terms. Each diagonal supplies a new component
radius :math:`\sqrt{Q_{ii}}`. If the intersected box of radii :math:`c`
has a smaller sum than the first factor, start the next step with
:math:`(\sum_i c_i)\operatorname{diag}(c)`. Inspect
``saved_forward.transfer.ellipsoids`` for the counts.

**Repeated paths.** An addition can combine a residual with the output of
several layers acting on that same residual. The transfer keeps a bounded
history of the signed maps. If :math:`x=Bz+d_x` and
:math:`y=Cz+d_y` contribute :math:`Ax+Dy`, expanding both paths gives

.. math::

   (AB+DC)z+A d_x + D d_y.

Use the sum :math:`AB+DC` in the matrix update. Include
:math:`|A|b_x+|D|b_y` in the fresh box. Expand descendants first so
each local perturbation is charged once with its combined map. The
report counts attempted ``joins`` and those ``selected`` by the first
factor in the equation for :math:`Q_\mathrm{out}`. Unexpanded rows keep
their prior enclosures. No cancellation is required for validity.

**Rounding the enclosure itself.** Carrying interval matrices through
many signed products can amplify small uncertainties in their entries.
Write :math:`Q=M+E` where :math:`M` is the entrywise midpoint and
:math:`|E_{ij}|\le R_{ij}`. Since
:math:`2|u_i u_j|\le u_i^2+u_j^2`, the following upper bound holds
even for asymmetric entry radii

.. math::

   u^\mathsf T Q u \le
   u^\mathsf T \bigl(M+\operatorname{diag}(d)\bigr)u,
   \qquad d_i=\tfrac12\sum_j (R_{ij}+R_{ji}).

The implementation obtains row and column sums by multiplying each
error matrix and its transpose by the unit box. It rounds each corrected
diagonal entry upwards. This new matrix bounds the quadratic form in
every direction. It need not contain the old entries individually.
``recentered`` counts these replacements. This step changes only the
bound computation. The simulated format and rounding charges stay fixed.

``saved_forward.transfer.reverse`` bounds the backward part alone.
``saved_forward.transfer.Fa`` adds the measured forward contribution
by the triangle inequality. A tighter bound on a fixed backward pass
leaves any unresolved joint forward/backward check open.

**Older reports.** Rerun commands that used ``--adjoint-caps``
with ``--adjoint-transfer``. The old ``capped_transfer`` field assumed
that intermediate adjoints stay below peaks inferred from that same
execution. This extra hypothesis never contributed to a verdict.
On a four-atom control with four fixed models (a tutorial recipe and
three fitted exchange networks), removing the extra pass left all
16 decisions and every retained field unchanged across the two
precisions and the two methods. The largest relative reduction in
the reverse Frobenius bound from the extra assumption was
:math:`6.19\times10^{-6}` on this example.
For a new model, use the conditional error at the saved inputs and
compare independent executions at the precision of interest.

Names such as ``mul_101`` refer to one captured program. Before comparing
entries under ``largest_l1_contributions``, check
``evidence.aten_code_sha256``. It fingerprints the generated forward and
coordinate backward code, including for a backward-only report. Two
different programs can assign the same name to unrelated operations.
Check the model and graph fingerprints in ``metadata`` separately.
Changing a weight or a coordinate can leave the code identical.


.. _geometry-cast-roundoff:

An explicit geometry boundary
-----------------------------

After the SchNet example in :doc:`recipe_rotation_selection`, reuse the
source, seed and runtime settings from selection. The command replays
the chosen CPU plan. Read ``selected`` in ``input-policy.json`` before
interpreting the result. Timing can favor a local reduction, a Core
region, a different input format or the original model.

.. code-block:: bash

   enerzyme certify schnet --init-seed 105 --dtype float32 \
     --dataset water.extxyz --frames 0 --precision-policy input-policy.json \
     --method roundoff --split-vjp --elementary-units 4 --json

When ``fp32_fp64_geometry`` wins, the input positions :math:`x` and
first geometry layer :math:`g` use
binary64. Write :math:`C` for narrowing the floating fields of the
resulting graph to binary32, and :math:`h` for the remaining energy
calculation. The nominal program and its coordinate pullback have the form

.. math::

   y = (x,g(x)),\qquad E=h(Cy),\qquad
   F=-\bigl(I,\ J_g(x)^\mathsf T\bigr)\,C^*\,\nabla h(Cy).

In the executed backward program :math:`C^*` widens the incoming
binary32 adjoint to binary64. This is the AD
rule used by PyTorch. Literal rounding as a real step function would
have a different derivative. The real replay uses identity casts and
keeps the stored operands. The conditional calculation charges a fresh
binary32 radius :math:`\rho(|z|,1,1)` for each live narrowed component
:math:`z`, including a fixed graph input such as molecular charge. A
binary32 value widens exactly. The final force includes both coordinate
paths. The label ``output_dtypes`` records binary32 energy and binary64
forces. The latter can still contain substantial binary32 error.

The replay reads the type and shape of stored parameters and constants
even if the FX trace left them out. An unsupported implicit narrowing
prevents a conditional bound. For example, multiplying a binary32 vector
of ones by a zero-dimensional binary64 tensor with value
:math:`1+2^{-30}` can return binary32 ones. The exact product differs
by :math:`2^{-30}` per entry. Treating the scalar as an ordinary
binary32 operand would hide the conversion. A fixed table explicitly
converted to the working precision before its only uses follows the
separate stored-table rule.

As a check, take two atoms on an axis, at :math:`x_0=0` and
:math:`x_1=1+2^{-25}`, and an independent scalar input :math:`Q=x_1`.
Use :math:`E=2((x_1-x_0)^2+3\cdot10^{-30})+Qx_1`. There is one
squared distance per directed edge. The final term reads the absolute
position, so the two force components are :math:`4(x_1-x_0)` and
:math:`-4(x_1-x_0)-Q`. Both distances, the second position and the
charge round to one. Writing :math:`e=2^{-25}`,
the energy gap is :math:`6e+3e^2+6\cdot10^{-30}` and the force gap
in Frobenius norm is :math:`\sqrt{41}\,e`. Treating the converted
charge as an exact input would miss part of both gaps.

The analysis checks the explicit boundary and registered tensor
formats. Implicit promotions between live operands, an unsupported
operation or possible overflow can prevent a conditional bound.
As with uniform storage, a bound at a single CPU pose has no implication
for the entire rotation orbit or the execution on a GPU.


Exact widening in local reductions and wide inputs
--------------------------------------------------

With binary32 graph inputs, the compiler can choose a local binary64
accumulator. For example, the charge correction subtracts the sum of
the atomic charges from the target molecular charge. When the result
is binary64 the local model is

.. math::

   \widehat r=\operatorname{round}_{64}
   \left(\operatorname{widen}(Q_{32})-\widehat{\sum}_i q_i\right).

The reduction carries its own error. Widening the target charge
adds none. This rule also handles binary32 contributions to a local
binary64 sum of energy terms. Returning to binary32 costs a rounding
step, including when a backward operation returns an adjoint to an
input in the narrower format.

The same command also accepts a CPU ``fp32_fp64_inputs`` policy.
In that case the graph inputs are binary64 and the stored model tensors are
binary32. Energy may have either format. Coordinate forces must return
in binary64. Read ``output_dtypes`` and ``arithmetic.input_policy``
in the evidence.

In either case a binary32 operand :math:`a` can meet a binary64
operand :math:`b` in the same operation. For example, for a binary64
product the local model is

.. math::

   \widehat p = \operatorname{round}_{64}(\operatorname{widen}(a)b),
   \qquad |\widehat p-ab| \leq \rho_{64}(|ab|,1,1).

Every finite binary32 number has an exact binary64 representation,
so widening costs zero. The input interval for :math:`a` still carries
any previous errors. This rule applies when the recorded result is
binary64 for real tensor addition, subtraction, multiplication, division,
positive-base tensor powers and branch selection (``where``). The usual
power budget or branch check applies after widening. The report lists
the sites under ``real_reference.fp64_promotions``. Reductions with an
explicit binary64 target have a separate list, ``fp64_reductions``.

For instance, a length-one binary32 tensor multiplied by a
zero-dimensional binary64 tensor can yield binary32. An implicit
narrowing of this kind stops the check. A recorded conversion to
binary32 is charged explicitly, including in the backward pass.
The unit test uses :math:`E=(C(xa))^2` at :math:`a=1` and
:math:`x=1+2^{-25}`. The observed energy and force gaps are
:math:`2^{-24}+2^{-50}` and :math:`2^{-24}` even if the result of
:math:`C` is widened again before squaring.


Track directions through both passes
-------------------------------------

Use ``--joint-block-size`` to apply the directional enclosure and signed
pullback across the whole graph, including the stored values produced
by forward arithmetic. This option can cost substantially more CPU time
and memory. Start with a small case.

.. code-block:: bash

   enerzyme audit roundoff schnet --atoms 3 --elementary-units 4 \
     --joint-block-size 64 > joint.jsonl

Read ``report.evidence.propagated``. A successful run reports the smaller
of the two upper bounds for each metric. ``joint_transfer.interval`` uses
the final component intervals. ``joint_transfer.signed`` pulls the error
terms back to individual energy and force components. These statements
share the arithmetic assumptions above. They have no hypothesis about
the observed forward values. Add ``--adjoint-block-size`` separately to
compare with the saved-operand experiment.

The joint pass ignores trailing singleton dimensions used to broadcast
a gate. At width 32, both :math:`(6,64)` and
:math:`(6,64,1)` give twelve blocks of 32. A view inserted to
broadcast a gate therefore preserves the same directional information.
The pass folds further axes only when they fit in full within the
block. Shape :math:`(6,8,5,1)` at width 32 gives 48 blocks of five.

A batched dot product can also end in a singleton dimension. Consider
:math:`y_{hi}=\sum_c x_{hic}w_{hc}` with fixed :math:`w`. When adjacent
rows of :math:`x` draw from disjoint input blocks, the contraction
has already consumed the channels. The pass keeps these rows separate
if they do not fit together in one block. For example, a projection
from :math:`(4,72,8)` to :math:`(4,72,1)` can give 288 scalar blocks
at width 32. If a transpose has placed channels from a shared input
block on adjacent rows, the pass can still group them. This decision
uses the recorded sources, including through copies and transposes.
It changes the enclosure and its cost. It leaves the computed forces
unchanged.

The two passes record their partitions as
``whole_axes`` and ``contiguous`` under ``ellipsoids.partition``.
Neither grouping assumes independence between blocks.

Let :math:`c` be a binary centre, :math:`h` the deviation from it in
either execution, and :math:`|h|\le M`. At each primitive find a linear
map :math:`A` and componentwise residual bound :math:`b` such that

.. math::

   f(c+h)=f(c)+Ah+r,\qquad |r|\le b.

The ellipsoid tracks deviations in either run. With local rounding
budget :math:`\rho` it charges :math:`b+\rho` and the cost of recentering
:math:`f(c)`. Subtract the two expansions for the signed pullback.
The common constant cancels. The local difference then costs at most
:math:`2b+\rho`. If an operand has only a scalar enclosure of radius
:math:`r_i`, include its linear contribution
:math:`|A_{\cdot i}|r_i` in :math:`b`. An output with only a scalar
enclosure uses its full diameter. This also accounts for uncertainty
lost when a primitive has no signed rule.

Sometimes the remainder alone costs more than the diameter
:math:`D_k` of the interval enclosing both executions of a component.
In that case replace the entire expansion of its difference :math:`e_k`
by :math:`|e_k|\le D_k`. Charge :math:`|m_k|D_k` for the combined
midpoint dual, then set that component of the dual to zero before
propagating to the inputs. The dual uncertainty is still charged as
above. Keeping the linear map after this substitution could produce
a false cancellation. Other components of the same tensor keep their
signed maps. See ``joint_transfer.diameter_slots`` for the count of
replacements. This decision is local and can lose useful cancellations
elsewhere in the graph.

* For :math:`(X+H)(Y+K)` use :math:`HY+XK` with residual :math:`HK`.
  Its absolute bound is :math:`|H||K|` with the same pointwise or
  matrix product.
* For a repeated real operand :math:`x=c+h`, use
  :math:`x^2=c^2+2ch+h^2`. The range of the square before rounding is
  :math:`[\inf |x|^2,\sup |x|^2]`. Both nonlinear residuals belong to
  :math:`[0,M^2]`, so their difference costs at most :math:`M^2`.
  A multiplication of two different inputs can have the same centre
  and radii and still attain a negative product.
* For :math:`(a+h)/(b+k)` the linear part is
  :math:`L=(h-(a/b)k)/b`. The exact residual is :math:`-kL/(b+k)`.
  Use this rule when the centre denominator is nonzero and its
  interval excludes zero. In a grouped softmax with :math:`b>0`,
  the verified floor :math:`F>0` above also gives
  :math:`|k/(b+k)|\le |k|/\max(F,\inf(b+k))`. This retains the
  signed numerator and denominator even if the original interval
  contains zero. The numerator cap still needs the same trace value.
* A strict winner in a scatter maximum keeps its signed source. If
  candidates overlap, enclose their maximum without choosing a winner.
  For a verified shifted score :math:`x=c+h\le0` use
  :math:`p=\min(c,0)`. The tangent and remainder satisfy

  .. math::

     e^x=e^p(1+c-p)+e^p h+r,\qquad
     0\le r\le\tfrac12\max(e^p,\sup e^x) M^2 .

  This follows from :math:`|x-p|\le |h|` and convexity. The same
  constant term cancels between the two executions, and the
  elementary-function rounding budget still applies.
* For sigmoid and unit-beta softplus, bound the derivative on the full
  segment connecting the centre to the input interval. A slope
  :math:`[m-r,m+r]` gives the signed coefficient :math:`m` and residual
  :math:`rM`. Where the segment crosses the softplus threshold, charge
  up to :math:`\log(1+\exp(-T))` for deviation from the smooth extension.
  For its backward multiplier charge :math:`1/(1+\exp(T))`.

Regularized lengths and their pullbacks
---------------------------------------

A vector can occur both in a denominator and in the numerator of its
derivative. The joint pass records matching sites in
``regularized_lengths``. For a positive stored scalar :math:`\epsilon`,
write :math:`L(x)=\sqrt{\sum_{i=1}^m x_i^2+\epsilon}`. Treating
:math:`\sqrt{\epsilon}` as one extra constant coordinate gives
:math:`|\Delta L|\le\|h\|_2` for :math:`\Delta L=L(c+h)-L(c)`.
Squaring both sides of :math:`L(c+h)=L(c)+\Delta L` gives

.. math::

   \Delta L=\frac{c^\top h}{L(c)}
      +\frac{\|h\|_2^2-(\Delta L)^2}{2L(c)}.

The second term lies in :math:`[0,\|h\|_2^2/(2L(c))]`. Its contribution
to the difference between executions costs the width of this interval.
For the same
input, the sum of squares with its offset has path length at most
:math:`m+1`, operation count :math:`2m` and exact value at least
:math:`\epsilon`. Put :math:`\gamma=u/(1-u)`, :math:`e=\eta/(1-u)`
and :math:`a=\rho(\epsilon,m+1,2m)/\epsilon`. Including rounding of
the square root gives the ratio bounds

.. math::

   \ell=\sqrt{1-a}(1-\gamma)-e/\sqrt{\epsilon}
   \le\frac{\widehat L(x)}{L(x)}
   \le \sqrt{1+a}(1+\gamma)+e/\sqrt{\epsilon}=U.

Use this step only if :math:`a<1` and :math:`\ell>0`. Charge
:math:`\max(1-\ell,U-1)(L(c)+\|h\|_2)` for root rounding including
its inputs' arithmetic from the squares onward.

In the backward pass let :math:`r` be the tracked root (exact or
rounded) and :math:`g` the incoming adjoint. A common expanded product
is :math:`g x_i/(2r)`. For :math:`p=x_i/r` we have
:math:`|p|\le1/\ell`. With subscript zero for expansion centres,

.. math::

   \Delta p=\frac{\Delta x_i-p_0\Delta r}{r_0}
              -\frac{\Delta p\,\Delta r}{r_0},\qquad
   |\Delta p|\le\min\left\{|p_0|+1/\ell,
         \frac{|\Delta x_i|+|\Delta r|/\ell}{r_0}\right\}.

Tighten :math:`1/\ell` further with the component interval and a
positive lower bound on :math:`r`. An independent bound on the
direction change uses the augmented unit vector
:math:`v(x)=(x,\sqrt\epsilon)/L(x)`. Its change satisfies

.. math::

   \|v(c+h)-v(c)\|_2^2
      =\frac{\|h\|_2^2-(\Delta L)^2}{L(c+h)L(c)}.

Drop the negative square and lower-bound :math:`L(c+h)` by
:math:`\max(\sqrt\epsilon,L(c)-\|h\|_2)`. To bound :math:`|\Delta p|`,
add :math:`\max(1-\ell,U-1)/\ell` for root rounding and
:math:`|L(c)-r_0|/r_0` for the binary choice of centre.

The nonlinear residual in :math:`gp/2` costs at most
:math:`(|\Delta g|+|g_0||\Delta r|/r_0)|\Delta p|/2`.
For the actual order of multiplying the root by two, dividing the
adjoint and multiplying by :math:`x_i`, put
:math:`q=1-\gamma-e/(2\ell\sqrt{\epsilon})`. If :math:`q>0` charge

.. math::

   \left(\frac{(1+\gamma)^2}{q}-1\right)\frac{|g|}{2\ell}
   +\big((1+\gamma)|x_i|+1\big)e.

The rule needs the same read-only input, matching reduction and
broadcast axes, and unchanged precision. It retains the individual
overflow checks. A different pullback expression may use only the
forward refinement.

To reproduce the local sign checks in a checkout, run
``python -m pytest test/certification/test_roundoff_joint.py``.
The small rational example visits every choice of positive or negative
unit roundoff at eight sites. The length example does the same at
eleven sites. The analytic residual inequalities also cover intermediate
perturbations.

.. _roundoff-coverage:

How much does a finite bound tell us?
--------------------------------------

For a small example, install ``enerzyme[certification]`` and compare
the following calculations on the same synthetic three-atom graph.
The first fixes the saved operands. The second lets both passes vary.

.. code-block:: bash

   enerzyme audit roundoff schnet --atoms 3 --seed 42 --activation .02 \
     --bits 192 --max-reference-bits 768 --elementary-units 4 \
     --reverse-only --adjoint-block-size 64 > reverse.jsonl
   enerzyme audit roundoff schnet --atoms 3 --seed 42 --activation .02 \
     --bits 192 --max-reference-bits 768 --elementary-units 4 \
     --joint-block-size 32 > joint.jsonl

Each output line wraps a report with audit metadata. For example,

.. code-block:: python

   import json

   with open("reverse.jsonl") as file:
       row = json.loads(next(file))
   check = row["report"]["checks"]["reverse_Fa"]
   print("Observed upper endpoint", check["observed"]["frobenius"])
   print("Conditional bound", check.get("conditional", {}).get("frobenius"))

The following CPU results use PyTorch 2.13, FP32, native presets and
the untrained weights and geometry seeds above. Each entry is a
Frobenius norm in model units, rounded for display. The last column
includes errors from the forward pass, so compare the **two reverse
columns** to measure tightness.

.. list-table::
   :header-rows: 1

   * - Preset
     - Observed reverse gap
     - Reverse bound, saved operands
     - Total force bound, both passes
   * - SchNet
     - 1.65e-7
     - 6.39e-3
     - 9.66e-3
   * - PaiNN
     - 7.04e-7
     - 6.30e-3
     - 4.84e-1
   * - EquiformerV2
     - 7.13e-7
     - 6.93e-3
     - Unknown
   * - EquiformerV3
     - 1.61e-7
     - 4.16e-3
     - 4.64e14

Across 64 presets, plain reverse propagation at fixed saved values
gave 59 finite bounds. Signed transfer with width 64 gave 64, with
a median ratio of about 4,114 between the bound and the observed
reverse gap. Allowing both passes to vary gave 21 finite bounds with
plain propagation and 41 with joint blocks of width 32. All 21 stayed
finite. The native and recipe backends gave the same counts on one
specific input per preset. Replacing ``schnet`` by ``--all`` is a long
CPU experiment.

Of the 22 unknown cases, 15 reached an interval too wide to rule out
overflow, three had an unbounded operand or a possible singularity,
two could select different helper axes, one crossed a complex phase
boundary and one had an ambiguous sort. These describe gaps in the
analysis. Use the observed column to check the actual execution.
The remaining preset, SpinConv, was refused during forward capture
at an ambiguous angular bin.

As a trained example, consider EquiformerV3 on the first validation
pose of the ethanol experiment, with block widths 32 in both modes.
For FP32 the observed reverse gap was about 9.25e-7. Using signed
transfer reduced the saved-operand bound from 1.27e8 to 2.85e-3.
The observed total gap was about 3.09e-6 and the joint bound was
1.29e3. The large gap between these quantities limits the usefulness
of the conditional bound for choosing a precision. In the four poses
at validation offsets 0, 17, 31 and 37, retaining FP64 inputs with
FP32 weights reduced the observed total on all four. The observed
reverse gap increased at offsets 17 and 31. Each policy is compared
to its own real trace. Comparing the predictions of two policies
also requires a common reference model.

For a practical decision, check the execution on representative
frames with :doc:`recipe_trace` and evaluate candidate policies on
fresh inputs with :doc:`recipe_rotation_selection`. To compare
several tolerances on saved ``certify`` results, see
:ref:`saved-error-budget`.
