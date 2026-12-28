# Compiling rotation bounds for a fixed geometry

Use [design assessment](../../docs/user_guide/models/recipe_assessment.rst)
for a new interaction or a deployment budget. This directory contains
developer experiments for a specific question about fixed geometry.
The interpreter reads a checked recipe and its live tensors. Run from
the checkout in the development environment with the optional
[python-flint](https://pypi.org/project/python-flint/) package (tested with 0.9.0).

For a reproducible trained checkpoint, see the
[rMD17 walkthrough](../../docs/user_guide/models/recipe_checkpoint_audit.rst).
It covers data checks, fitting, rotation certificates, table precision,
CPU rounding, coupled dropout masks and CPU or CUDA mixed derivatives.
The dataset and checkpoint stay outside the source distribution.

For a fitted model, export the matching config and the 50 validation
frames, then use the standard commands. Use `--recipe v2` with a V2 fit.
The public commands print normalized differences. Multiply them by
`scale` from `metadata.json` for this experiment's physical units.

```bash
python -m scripts.rotation_orbit.ethanol export ethanol.pt audit --recipe v3 --checkpoint model.pt
enerzyme certify audit/model.yaml --checkpoint model.pt --dataset audit/validation.jsonl --method sampled --pairs 4
```

For a checkpoint from the earlier V3 ethanol experiment, also pass
`--config ethanol-v3.yaml` to `train` and `export`. Recover this file with
`git show a4045457ebbfb82ae865e6639f7986ec3255bcd3:enerzyme/config/recipe_equiformer_v3.yaml > ethanol-v3.yaml`.
Its local frames used `edge_sign: -1`. The current V3 recipe uses `+1`.
The original config digest must match the checkpoint.

For [EquiformerV2 and EFA](../../docs/user_guide/models/recipe_nonpolynomial.rst)
the same interpreter reads the explicit grid activation or plane-wave rule.
The following controls vary the local and world resolutions together
or activate the two initially zero residual exits with a scaled identity.

```bash
python -m scripts.rotation_orbit.resolution --fp64-tables --local 24 --world 24 --max-response
python -m scripts.rotation_orbit.directions --directions 146 --residual 0.01
```

### Verify a measured rotation

The [assessment example](../../docs/user_guide/models/recipe_numerical_controls.rst#verify-one-measured-rotation)
records the worst measured pair for each field and replays the corresponding
graph. A verified difference above the limit disproves that budget on the
graph. If the pair is inconclusive, omit `--witness-only` for a uniform
upper bound. The full study uses the same source, output units and stored
constants. Device execution needs a separate measurement.

```bash
enerzyme certify audit/model.yaml --checkpoint model.pt --dataset audit/validation.jsonl \
    --method rigorous --search-rotations 64 --witness-only --observables Fa --tolerance Fa=1e-6
enerzyme certify audit/model.yaml --checkpoint model.pt --dataset audit/validation.jsonl \
    --method sampled --pairs 128 --observables Fa --tolerance Fa=1e-6
```

Use [the EFA intervention](../../docs/user_guide/models/recipe_direction_bounds.rst)
to reproduce the fixed directional examples. For a trained model see
[the reference comparison](../../docs/user_guide/models/recipe_precision_report.rst).
The [original checkout](https://github.com/Benzoin96485/Enerzyme/tree/a4045457ebbfb82ae865e6639f7986ec3255bcd3/scripts/rotation_orbit)
preserves the exact drivers for the historical tables.

For a new design, compare parameter gradients across devices with
`enerzyme assess MODEL --dataset DATA --mode train --device cuda --reference-device cpu`.
On one device, `--dtype float32 --compare-fp64` compares arithmetic at the
original coordinates. Choosing the same device twice measures repeatability.
The [original checkpoint study](https://github.com/Benzoin96485/Enerzyme/blob/a4045457ebbfb82ae865e6639f7986ec3255bcd3/docs/user_guide/models/recipe_checkpoint_audit.rst#locate-autocast-sensitivity)
records the exhaustive two-block autocast and affine readout experiments.

## Check the compiled program

Choose a supported recipe and a geometry. The first example has one
block called twice with shared weights, four channels and a fourth-power
window. The second uses the default EquiformerV3 example.

```bash
python -m scripts.rotation_orbit --recipe example/compiler/rotation_bounds.yaml --case molecule --rotations 64
python -m scripts.rotation_orbit --case image molecule --table default fp64 --rotations 64
```

Both commands compile the live program. Each JSON line covers one set of
weights and constants on a fixed graph. The four-atom case exercises
competition between incoming edges. The two-atom case rotates image
offsets with the coordinates. The interpreter uses 160-bit Arb arithmetic.
The driver checks the energy and every force component against PyTorch
before probing rotations. The `bounds` entries use the call index, block
and output name. See the [spherical output enclosure](../../docs/user_guide/models/recipe_nonpolynomial.rst).

With `--recipe` the supplied coefficients are used by default. Specify
`--table default fp64` to compare the same weights with S² transforms
generated in single and double precision. This requires recognized
coefficients. The setup reads each operator's grid specification and
leaves other tensors alone. The old `--check-ir` path and the parallel
handwritten EquiformerV3 implementation have been removed. The regression
test now compares every Cartesian derivative of the seed and four
residuals with the actual model. See
[test_rotation_program.py](../../test/certification/test_rotation_program.py).

Use `enerzyme certify --method rigorous --help` for a trained checkpoint,
a user graph or an individual witness.

The compiler traces producers from each typed output, including the
specific zero-order projection slice that feeds each head. It combines
the score path, receiver attention sum and gated grid product whenever
their internal values have no additional readers. The remaining
instructions propagate separately. Compilation checks the saved IR and
live FX wiring. Interpretation checks owners, layouts, field routing and
the graph domain.

The current interpreter requires an uninstrumented CPU double model in
evaluation mode, a single graph with nonempty receiver neighborhoods,
distinct endpoints and interior distances outside the frame clamp.
The frame path uses swapped edges with the declared sign (−1 or +1), full degree-two JD frames,
a SchNet Gaussian basis and an optional polynomial window. The spherical
coordinate path uses receiver-first edges, degrees one through three,
a cosine window and a Bernstein basis. Both use random atom embeddings,
one affine scalar readout, atom sum and coordinate forces. An unsupported
operation, extra consumer within a joint transfer or incompatible
argument stops the check. External windows and frame overrides are excluded.

## Reading the result

For any two proper rotations $Q_1,Q_2$, express both outputs in the original
coordinate system. With column-vector notation the final entries give

$$
|E(Q_1 R)-E(Q_2 R)|\le B_E,\qquad
\|Q_1^\top F(Q_1 R)-Q_2^\top F(Q_2 R)\|_F\le B_F .
$$

Use `bounds.energy.value` for $B_E$ and `bounds.energy.jacobian` for $B_F$.
Earlier rows are maxima over atoms or edges, with the hidden irreps pulled back by the
corresponding Wigner rotation. The Jacobian includes **all** Cartesian inputs.
The `probe` fields report finite samples from PyTorch in FP64. Sampling
only provides witnesses. The bounds use real arithmetic with stored dyadic
constants, including the grid and JD tables, and exclude kernel roundoff.
They concern rotation defects, independent of prediction error against labels.
At a change of helper axis or Euler chart the force bound compares derivatives
of the selected smooth branches. Differentiability at the switch remains open.
The energy reduction and its force program include the implementation's
stop-gradient on the maximum logit.

The conclusions depend on the interpreted rules matching the primitive
implementations. Each result covers its own parameters and input graph.
The force bound concerns the executed reverse program on a smooth branch.
Testing a few rotations cannot establish a rounding bound or certify
continuity at graph changes.

### Compare a sample with an orbit

These are the two commands above with PyTorch 2.13.0, e3nn 0.5.6 and
python-flint 0.9.0. The second command uses the current V3 direction
(`+1`). Numbers in the table are rounded for display. Use the JSON
values to check a budget.

| Input | S² constants | Sampled energy | $B_E$ | Sampled force norm | $B_F$ |
| --- | --- | ---: | ---: | ---: | ---: |
| Four-channel recipe, molecule | stored | 1.43e-9 | 6.43e-9 | 2.55e-9 | 3.04e-8 |
| V3, image | default | 1.03e-9 | 1.88e-9 | 8.94e-9 | 2.27e-8 |
| V3, image | FP64 | 2.22e-15 | 5.59e-15 | 5.45e-15 | 2.61e-13 |
| V3, molecule | default | 2.53e-9 | 6.70e-9 | 3.58e-9 | 1.64e-8 |
| V3, molecule | FP64 | 5.33e-15 | 1.44e-14 | 6.33e-15 | 5.75e-13 |

For a force budget of $10^{-8}$ the 64 samples on each default V3
graph look acceptable, yet neither upper bound settles the question.
With rebuilt tables, the uniform bounds settle it for both graphs in
real arithmetic. Rebuilding changes the function. For a fitted model
recheck accuracy before adopting the new tables.

## Measuring the effect of a detached maximum

Add `--max-response` to either command to run the IR a second time.
The original `bounds` and `probe` still describe the executed pullback.
For each head write $a_i=w_i\exp(z_i-m)$, $m=\max_i z_i$,
$D=\epsilon+\sum_i a_i$, and $y=\sum_i a_i w_i v_i/D$. The added term
in the coordinate derivative is

$$
-y\,\frac{\epsilon}{D} D_Rm .
$$

The interpreter evaluates the fraction directly even when subtracting
the sum of the probabilities from one would lose it. It carries the
restored derivatives into later layers. The intervals for competing
maximizers are compared per receiver and head. If they overlap, the
response covers every possible winning derivative. `branch_envelope`
does not assert a derivative at a tie.

The fields of `max_response` have different scopes.

* `base_force_gap` is an outward interval for the norm of the difference
  at the reference pose using ideal Cartesian Wigner actions and the
  stored sampling and projection tables.
* `uniform_force_gap` bounds the difference between the two derivatives
  at the **same** orientation, uniformly over rotations with stored JD
  constants. For an ordinary operation the primal values coincide, so
  the incoming gap is multiplied by an upper bound on the derivative
  over the orbit. A moving frame multiplies the gap by at most one plus
  its JD residual. The derivative of the frame itself cancels.
* `executed_rotation` and `total_rotation` each compare **two**
  orientations for one of the derivative programs. They include the
  frame error. The second allows different winners at the two poses.

For one receiver let $d_z,d_u$ be the root sums of squared incoming
logit and message gaps, with $u_i=w_i v_i$. For multiple edges a
bound on the outgoing gap is

$$
d_u + \tfrac12\max_h\|u_h\|_F d_z
+ \frac{\epsilon}{\min_i w_i}\|y\|_F\max_{ih}\|D_R z_{ih}\|_2.
$$

The first term uses the norm of each probability vector, at most one.
The second uses the softmax Jacobian bound. The last uses the restored
logit response. Bound all norms over the orbit by the reference norms
plus their radii. To bound the change in this last term between poses,
add the norm of the reference correction and its uniform upper bound.
The regularity assumptions of the force calculation still apply.

## Propagation

A reference jet stores $x$ and $J_x=\partial_R x$. Two nonnegative numbers
$r_x,g_x$ bound the Frobenius norms of a pulled-back value perturbation and
its Cartesian Jacobian perturbation. The reference uses the actual stored grid
at the input pose and ideal Wigner matrices. Every rotated branch, including
the identity with stored JD constants, lies in the same enclosure. The reported
pairwise bounds double the radii by the triangle inequality.

* A constant affine map multiplies both radii by an upper bound on its operator
  norm. We use $\operatorname{tr}[(W^\top W)^8]^{1/16}$. Degree and order maps
  use the largest block gain, representing a complex weight $U+iV$ by
  $\left(\begin{smallmatrix}U&-V\\V&U\end{smallmatrix}\right)$. Concatenations
  combine the squared radii. Residual additions sum the radii.
* For a smooth function on the input ball with bounds $L,H$ on its first
  and second derivative, the output radii are bounded by $Lr$ and
  $Lg+Hr\|J\|_F$. For normalization let $P$ center the scalar channels,
  $W$ contain the positive moment weights and
  $s=\sqrt{\|W^{1/2}Px\|^2+\epsilon}$. A denominator floor is
  $d=\max(\sqrt\epsilon,s-\sqrt{w_{\max}}r)$. In whitened coordinates
  the derivative of $y=z/s$ is $(I-yy^\top)/s$. Differentiating that
  formula bounds its derivative by $3/d^2$. Writing $b=\sqrt{w_{\max}/w_{\min}}$ and
  $a=\|\gamma\|_\infty$, undoing the scaling gives
  $H=3ab\sqrt{w_{\max}}/d^2$. For the first derivative a sharper bound
  is $L=a(b+1/b)/(2d)$. Indeed, the conjugated projector
  $W^{-1/2}(I-uu^\top)W^{1/2}$ for a unit vector $u$ has norm bounded by
  $\|W^{-1/2}u\|\|W^{1/2}u\|\le(b+1/b)/2$ by the Kantorovich inequality.
  The actual matrix interpolates between that projector and the identity
  because $\|y\|\le1$.
  For $v=Px$ an additional squared floor is the minimum of
  $s^2-2\|Wv\|t+w_{\min}t^2$ over $0\le t\le r$. Keep the larger floor.
  Using $d$ for this improved denominator floor, a second estimate on
  the first derivative comes from the same convex combination,
  $L\le a[\epsilon+(\|v\|+r)(\|Wv\|+w_{\max}r)]/d^3$.
  The $\epsilon$ term bounds the identity component. For the Jacobian
  difference, compare $J/s-v(v^\top WJ)/s^3$ at the two values with
  the same centered reference tangent $J$. Bound differences of
  $1/s$ and $1/s^3$ using the denominator floor, keeping the norm of
  $v^\top WJ$ where it occurs. Add $Lg$ for the tangent change.
* For a bilinear map $B$ with gain $M$ the input contribution is bounded by
  $M(\|x\|r_y+\|y\|r_x+r_xr_y)$. The derivative uses this expansion for
  $(J_x,y)$ and $(x,J_y)$. Shared gates permit maxima of the appropriate
  channel-group norms in place of full feature norms. The spherical tensor
  has gain bounded by the spectral norm of its output unfolding. For its
  variation under rotation we add
  $C(\sum_c\|x_c\|^2\|y_c\|^2)^{1/2}$, with $C=2\|A-\Pi A\|_F$ from the
  recipe analyzer. Apply the same rule to both differentiated products.
  Locally the varying relative frame contributes the extra term
  $\|G A\|_F\|\nabla_R\theta\|$ times the channel-product bound on the
  perturbed arguments.
* Receiver softmax uses $z_i=\ell_i+\log w_i$ and one extra logit
  $\log\epsilon+\max_i\ell_i$. The maximum is 1-Lipschitz, so the augmented
  perturbation is at most $\sqrt2\,r_\ell$. Softmax has spectral gain at most
  $1/2$ by the absolute row sums of its Jacobian. With the maximum detached
  the derivative on the real edges uses $J(p)=\mathrm{diag}(p)-pp^\top$.
  Include the known window derivatives in $J_z$ and multiply by $w_i$ again
  after normalization. The joint bounds below retain the centered derivatives.

## Moving frames

For a unit bond $n$, the helper axis $h$ has $|n\cdot h|\le1/\sqrt3$.
Differentiating the normalized cross product gives a spin covector on the
unit sphere of norm $|n\cdot h|/\sqrt{1-(n\cdot h)^2}\le1/\sqrt2$. For a
bond of length $r$ the two-endpoint spin gradient is at most $1/r$. Aligning
the physical bonds cancels the transverse angular velocity, leaving only the
difference of two spins. Hence $\|\nabla_R\theta\|\le 2/r$. The full angular
velocity has Cartesian Frobenius norm at most $\sqrt{4+1}/r$ from the two
tangent directions at each endpoint and the spin. On degree at most two the
Wigner derivative therefore has gain $S=2\sqrt5/r$.

The degree-one chart transform is exact. For degree two we form the ideal
reference by acting on orthonormal traceless symmetric tensors. If the
stored chart matrix has Frobenius residual $\delta$, at most three occurrences
in the Euler product give $e=3\delta(1+\delta)^2$ by telescoping. After the
chart switch, $1/|\sin\beta|\le4$. The outer angle speeds are at most four
times the frame speed each and the middle angle speed at most once that
speed. Differentiating the telescoping sum and the relative frame pullback
therefore adds at most $e(9S+4/r)$. The transpose obeys the same estimates.


## Keeping the angular and channel structure

For the local product set $T_\theta(x,y)=D_\theta^\top A(D_\theta x,D_\theta y)$.
Each of the three legs has maximum order two. Thus 13 equispaced angles
resolve every Fourier mode from $-6$ to $6$. For fixed arguments, write
the nonconstant part as $\sum_{k=1}^6(c_k\cos k\theta+s_k\sin k\theta)$ and
let $a_k=(\|c_k\|^2+\|s_k\|^2)^{1/2}$. The bounds are

$$
\|T_\theta-T_0\|\le\|\textstyle\sum_k c_k\|+\sum_k a_k,\qquad
\|\partial_\theta T_\theta\|\le\sum_k k a_k.
$$

We use the first expression again on the reference Cartesian tangent.
The second expression multiplies the spin bound. The analyzer's full
angular speed covers products containing perturbed arguments.

The world action preserves the three degree blocks. Apply the analyzer's
per-block defect $C_{ijk}$ to the actual inputs of degrees $j,k$. Write
$u,v$ for the two expanded feature arrays, $h$ for the sigmoid gate,
$D_i$ for the composed channel contraction on output degree $i$ and
$Z$ for a matrix indexed by the two coefficient slots $b,c$ and output
channel $o$. With internal channels $t$,

$$
Z^{i,j,k}_{bco}=\sum_t (D_i)_{ot} h_t u_{bt}v_{ct},
\qquad
\|\Delta_i\|\le\sum_{j,k} C_{ijk}\|Z^{i,j,k}\|_F.
$$

This keeps cancellation across channels because they all use the same
angular tensor. Replace $Z$ by its Cartesian derivative for the direct
force contribution.

The first variation uses the same channel mixing. For coefficient slots
$a,b$, let $i=\ell(a)$, $j=\ell(b)$, $U_j,V_j$ be the two expansion maps,
$W$ the scalar gate matrix and $p=A(u,v)$. Writing $A_{ab}v=\sum_c A_{abc}v_c$,
the full linearization before a change of orientation is

$$
K_{ab}=D_i\left[
\mathrm{diag}(h\odot A_{ab}v)U_j+
\mathrm{diag}(h\odot A_{ab}u)V_j+
\mathbf 1_{b=0}\mathrm{diag}(p_a\odot h\odot(1-h))W
\right].
$$

The matrix of block norm bounds controls $\|K\|$. Its gain acts on both
input radii. For the first two terms add the change due to the rotated
tensor using the uniform defect $C$. For the last term the change of $p$
is already included in the cross term $\Delta h\,\Delta p$.

To see how the higher orders are included, write
$\Delta(hp)=h\Delta p+p\Delta h+\Delta h\Delta p$. The remainder of the
bilinear expansion has norm at most $M U^2 r^2$ for expansion gain $U$.
After separating the input Jacobian term, its mixed derivative contribution
is bounded by $M U r(2 U g + \|J_u\|_* + \|J_v\|_*)$, where the star
takes the maximum over channels. For the sigmoid, the corresponding
bounds are $(\|W\|r)^2/8$ and
$\|W\|r(\|W\|g+\|J_{Wx}\|_*)/4$. The product rule bounds every cross term
in the value and Jacobian. The scalar SwiGLU branch likewise composes the
full first variation with its output matrix and bounds the remainder using
$|\mathrm{SiLU}''|\le 1$.

## Joint bounds for attention

The $m=0$ projection packs scores, scalar gates and spherical values. Bound
each output slice with its own rows. The radial gate $d$ is constant across
orders within each degree and channel, so it commutes with the ideal and
stored Wigner blocks. On the value and scalar-gate paths we apply it before
rotation to evaluate the frame error on the modulated features. For scores
we move it after rotation, keeping its factors in the score derivative.

Let $x$ be the local $m=0$ inputs, $D=\mathrm{diag}(d)$ and $a=WDx+b_0$
the projection for all heads. On one head of width $n$, suppress the head
index and write $P=I-\mathbf 1\mathbf 1^\top/n$. The head computes

$$
s=\sqrt{\|Pa\|^2/n+\epsilon},\qquad z=Pa/s,\qquad
v=\gamma\odot z+\beta,\qquad f=w^\top\phi(v).
$$

Here $\phi(t)=\lambda t+c\,t\sigma(t)$ uses the stored coefficient
$c=\mathrm{fl}(1-\lambda)$ and satisfies $|\phi''|\le c$. With
$b=w\odot\gamma\odot\phi'(v)$, the gradient with respect to $a$ is
$(Pb-z(z^\top b)/n)/s$. Stack the transposed gradients in a block diagonal
matrix $B$. This preserves the cancellation inside $BWD$.

Write $q=\max_i\|\nabla_R d_i\|$, $u=\|WD\|$, $k=\|BWD\|$ and
$k_d=\|BW\|q$ using operator norms. Rotation invariance of $d$ gives
$r_a=u r_x$ and $g_a=u g_x+\|W\|q r_x$ as valid radii. Even a zero gate
can have a nonzero Cartesian derivative. On each head use

$$
L=\max(\sqrt\epsilon,s-r_a/\sqrt n),\qquad
h=c\max_i|w_i\gamma_i^2|,\qquad
H_{\rm head}=\frac{h+3(\|b\|+h r_a/L)/\sqrt n}{L^2}.
$$

The normalization has derivative norm at most $1/L$ and second derivative
norm at most $3/(\sqrt n L^2)$. The score gradient with respect to $z$
varies by at most $h r_a/L$. Combining these estimates bounds the Hessian
with respect to $a$ by $H_{\rm head}$. With $H=\max_{\rm heads}H_{\rm head}$,
Taylor expansion and the chain rule give the following valid radii across
the disjoint head slices.

$$
r_f=k r_x+\tfrac12 H r_a^2,\qquad
g_f=k g_x+k_d r_x+H r_a\bigl(g_a+\max_{\rm heads}\|J_a\|_F\bigr).
$$

### Receiver normalization

For real-edge probabilities $p$, let $\nu=\epsilon/\min_i w_i$ bound
the null probability, where $w_i$ now denotes the positive edge window.
The maximum of the scores shifts only the null logit. Its softmax column
restricted to the real edges has norm at most $\nu$ along the entire line
between score vectors, including a change of maximizer. Together with
the augmented-logit estimate this gives
$r_p=\min(1/\sqrt2,1/2+\nu)r_\ell$.

For $\delta=p'-p$ the exact change in the detached-shift Jacobian is
$\Delta J=\mathrm{diag}(\delta)-\delta p^\top-(p+\delta)\delta^\top$.
Applying this difference to $T=J_z$ for $z_i=\ell_i+\log w_i$ gives

$$
g_p=\tfrac12 g_\ell+r_p\left[
\max_i\|T_i-p^\top T\|+\min(1,\|p\|+r_p)\|T\|_F\right].
$$

Use separate maxima over heads for the row, probability and tangent norms.
Finally, inside one receiver group let $p_i$ be the edge probabilities and
$u_i$ the messages with the second window already applied. For their reference
mean $\bar u$ and the additional null probability $p_0$,

$$
\sum_i\Delta p_i u_i=\sum_i\Delta p_i(u_i-\bar u)-\Delta p_0\,\bar u .
$$

The null mass is at most $\epsilon/\min_i w_i$. Its value variation is at most
twice that factor times the logit radius. Differentiating
$J_{p_0}=-p_0\sum_i p_i J_{z_i}$ bounds its tangent variation. With one
incoming edge the primal depends only on its window and the backward
program still includes $p(1-p)J_z$.
