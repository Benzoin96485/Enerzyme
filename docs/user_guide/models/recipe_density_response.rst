Check density, triplet and moment derivatives
=============================================

This reference continues :doc:`recipe_derivative_paths`. Look up the
operator that the report identifies and check where graph choices
and normalization floors are held fixed. A dot or :math:`\mathrm d`
indicates a variation of the coordinates on the same branch.

Differentiate Cartesian densities and nonlocal fields
-----------------------------------------------------

The table used by a contraction matters as much as its tensor shape.
The model checker compares the live Cartesian powers, shell indices,
multiplicities and invariant contraction tables with their canonical
values. It checks the paths, channel widths and scalar readouts used by
the corresponding source program. These checks assume a faithful
lowering and fixed parameters for coordinate differentiation.

**Which inputs carry a derivative?** In REANN, write :math:`v_{ij}`
for the edge vector, :math:`r` for its length, :math:`f` for the edge
window and :math:`k` for a radial channel. The species of sender
:math:`j` selects the Gaussian center and exponent. On the first step,

.. math::

   P_{ij\ell k}=f(r)e^{a_{Z_jk}(r-b_{Z_jk})^2}v_{ij}^{\otimes\ell},
   \qquad \psi_{i\ell k}=\sum_j c_{jk}P_{ij\ell k},
   \qquad z_{i\ell t}=\sum_k W_{\ell kt}\psi_{i\ell k}.

The invariant density :math:`\rho_{it}=\sum_\ell\|z_{i\ell t}\|_F^2`
has differential :math:`2\sum_\ell\langle z_{i\ell t},\mathrm d z_{i\ell t}\rangle_F`.
EquiREANN updates :math:`P_{ij}\leftarrow P_{ij}+f(r)\psi_j`. Both
the window and the sender orbital contribute to the response. If a
power with axis counts :math:`(a,b,c)` occurs
:math:`m=\ell!/(a!b!c!)` times, retaining one copy scaled by
:math:`\sqrt m` preserves the norm and its derivative through shared
linear maps. The ordered implementation needs no multiplicity table.

``power_filter`` and ``shell_filter`` use a typed operand only to
construct a parameter bank. That edge appears under ``layout_inputs``.
The numerical density reaches the contraction separately. Inspect the
two paths with

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import analyze_symmetry

   report = analyze_symmetry(build_model("cace", verbose=0).eval())
   activity = report["derivatives"]["coordinate_activity"]
   for key, node in report["values"].items():
       if key in activity and node["operation"] in {"shell_filter", "shell_mix"}:
           print(key, activity[key], node["inputs"], node.get("layout_inputs", []))

**CACE and CAMP.** In CACE the shell map acts on radial indices.
For a Cartesian multi-index :math:`m` and channel :math:`c`,
:math:`B_{umc}=\sum_k W_{|m|kuc} A_{kmc}`.
Each invariant is a polynomial in the mixed density. Differentiate
every occurrence, including repeated factors. For example,

.. math::

   I=\sum_{abc} B^{(1)}_a B^{(2)}_{bc} B^{(3)}_{abc},
   \qquad
   \mathrm d I=\sum_{abc}\big[
   (\mathrm dB^{(1)}_a) B^{(2)}_{bc} B^{(3)}_{abc}
   +B^{(1)}_a(\mathrm dB^{(2)}_{bc}) B^{(3)}_{abc}
   +B^{(1)}_a B^{(2)}_{bc}(\mathrm dB^{(3)}_{abc})\big].

Likewise, a shell gate :math:`gA` contributes
:math:`g\,\mathrm dA+A\,\mathrm dg`, even for a distance-dependent
decay :math:`g=p f(r)e^{-sr}`. The separate ``density_normalize``
instruction divides by :math:`\alpha+\beta d` and replaces an exact
zero divisor by :math:`10^{-9}`. This gives no neighborhood bound.

.. _recipe-switch-controls:

CAMP contracts all indices of a lower-rank feature with the leading
indices of another tensor. For contracted indices :math:`a` and free
indices :math:`b`, a path sum has response

.. math::

   \mathrm dY_{bc}=\sum_{p,a}w_{pc}
       \left[(\mathrm dA_{pac})B_{pabc}+A_{pac}(\mathrm dB_{pabc})\right].

All uses of a shared partial contraction contribute to its adjoint.
The radial gate has the form
:math:`g_p(r)=h_p(\sum_n C_{Z_iZ_jn} f(r) T_n(r/r_c))`.
At the cutoff the input to the biased MLP :math:`h_p` vanishes.
Its output :math:`h_p(0)` can be nonzero. Dropping that edge can
therefore change the energy even when the one-sided forces vanish.
The `published CAMP projection <https://github.com/wengroup/camp/blob/0a21e98da73de98969868ff3379efaf0b49aee46/src/camp/model/atomic_moment.py#L164-L208>`_
also applies its MLP after the radial envelope. The local checkout
control below tests this ordering with independent initializations.

**TensorNet2.** For the :ref:`charge update <eq-field>`, let
:math:`D=Q-\sum_j q_j` and :math:`S=\sum_j w_j>0`. With fixed
:math:`Q` and :math:`\epsilon=10^{-6}`,

.. math::

   \mathrm dq'_i=\mathrm dq_i+
     \frac{D\,\mathrm dw_i-w_i\sum_j\mathrm dq_j}{S+\epsilon}
     -\frac{w_i D\sum_j\mathrm dw_j}{(S+\epsilon)^2},
   \qquad Q-\sum_i q'_i=\frac{\epsilon D}{S+\epsilon}.

For :math:`Q=1`, two zero input charges and weights :math:`(s,0)`,
the output sum is :math:`s/(s+\epsilon)` for :math:`s>0`. At zero
the legacy uniform fallback gives one. This branch is specific to
Enerzyme. ``charge_balance: damped`` follows TorchMD-Net even at zero.
``charge_balance: uniform_prior`` instead adds :math:`\epsilon/N` to each
numerator. For this mode replace :math:`w_i` by :math:`w_i+\epsilon/N` in
the differential, keeping :math:`S` unchanged. The charge deficit vanishes
in real arithmetic. The fixed-branch check alone does not certify
conservation or continuity across a switch.
``WeightedCoulombEnergy`` depends on both charge channels and distances.
The all-to-all path differentiates positions within each molecule.
The directed path reads the supplied long-range distances, including
image shifts.

**ViSNet-PiMA.** The discrete edge selection and the continuous
kernel are separate nodes in the report. For :math:`0<r<r_c`,
:math:`u=v/r`, the charge–dipole operator and field differential are

.. math::

   K(v)=\begin{pmatrix}
   1/r & u^\top/r^2\\
   -u/r^2 & (I-3uu^\top)/r^3
   \end{pmatrix},
   \qquad
   \mathrm dF_i=\sum_j[(\mathrm dK_{ij})M_j+K_{ij}\,\mathrm dM_j].

The dipole-only path keeps the lower right block. The kernel is zero
at a self pair and outside the open radial interval. Dense storage
sums repeated images into a block. Sparse storage sums their messages.
Both need the displacement response for every active image, even
when several iterations share one operator. Detaching the operator
preserves the field value and loses the first term in the differential.
The hard truncation permits a jump at the cutoff.

**Optional switching windows.** Set ``switch_width: 1.0`` on the
``CAMPRadial`` layer or the recipe's ``multipoles`` mapping.
The named ViSNet-PiMA Core accepts ``pima_switch_width: 1.0``.
Widths use the same length unit as the cutoff. Zero preserves the
original behavior. For :math:`0<w\le r_c` define

.. math::

   t=\mathrm{clip}((r_c-r)/w,0,1),\quad s=t^3(10-15t+6t^2),\qquad
   \frac{\mathrm ds}{\mathrm dr}=-30t^2(1-t)^2/w .

Use :math:`s g_p` after each biased path projection or :math:`sK` on the
whole interaction block (including induction). The derivative of the
latter is :math:`s\,\mathrm dK+K\,\mathrm ds`. The factor and its first
two derivatives vanish at the outer boundary. This gives a local
:math:`C^2` extension by zero for smooth bounded gates and kernels there.
It leaves other sites such as maximum-based normalization, coincident
atoms, earlier graph caps and separate short-range cutoffs to check.
This is a change to the potential. A narrow band can introduce large
forces because :math:`\max|s'|=15/(8w)`. Choose it before fitting or
revalidate energy and forces throughout the band.

**Reproduce the boundary controls.** From a source checkout run

.. code-block:: bash

   python -m scripts.audits.switches camp --seed 105
   python -m scripts.audits.switches charge
   python -m scripts.audits.switches field
   python -m scripts.audits.switches visnet_pima --backend recipe

Use ``--source PATH`` on the first three commands in the corresponding
publisher environment to run the pinned control. Supply a trusted local
repository. See ``scripts/audits/switches.py`` for exact revisions.
In the ViSNet-PiMA sources we check the
`dipole operator <https://github.com/WangGroup-AI/AI2BMD/blob/6ce79abfdf8747e674012822a0288966119bb8ff/code/ViSNet-PIMA_test_on_Chig_and_MD22/visnet/models/utils.py#L141-L203>`_
at 100 Å and the
`unmasked charge branch <https://github.com/WangGroup-AI/AI2BMD/blob/6ce79abfdf8747e674012822a0288966119bb8ff/code/AI2BMD-PIMA_train/visnet/models/visnet_block.py#L186-L210>`_
at 30 Å. On an axial pair, the largest matrix entries just inside
are :math:`2/r_c^3` and :math:`1/r_c` respectively. The packaged
15 Å example has a different radius. These are local kernel tests.
No inference about a trained publisher model follows from them.

The end-to-end control moves two dimers rigidly so one separation
crosses :math:`r_c\pm10^{-9}` Å. In six untrained CPU FP64 CAMP
examples (seeds 105, 318, 83, 117, 170 and 314), the Enerzyme energy
gap ranged from 0.0020 to 0.0099 model units. With a 1 Å taper the gap
rounded to zero in all six. Within the switching band the largest sampled
force change relative to the same untapered weights was 0.0262 in
Frobenius norm. The separate upstream CAMP runs had gaps between 0.00028
and 0.0024 in their own units. The two sets use different parameters.

Differentiate triplets, local orders and Cartesian moments
----------------------------------------------------------

**Selected rows.** In DPA3 the edge and angle windows depend on
distance. The receiver pairs also depend on distance through a strict
angle cutoff. Let :math:`G(R)` be a row selection matrix on a fixed
branch. Then

.. math::

   Y=G(R)X(R),\qquad \mathrm dY=G\,\mathrm dX,\qquad
   \bar X=G^\top\bar Y .

Repeated indices add their adjoints. A species-only input remains
fixed, whereas a gathered displacement carries a coordinate response.
The trace records the incidence as ``selection`` with rule ``triplets``.
The window values have separate paths. The switching surface remains
open even if a smooth window happens to vanish there. The
``layout_inputs`` entry lists inputs used only to choose a dtype.

**Signed radial frequencies.** DPA4 and DPA4C use a trainable
frequency :math:`w`. The Bessel branch before windowing satisfies

.. math::

   B(r,w)=w\,\operatorname{sinc}(wr/\pi)=\frac{\sin(wr)}{r},
   \qquad B(0,w)=w,\qquad \partial_w B=\cos(wr),\qquad
   \partial_{rr}B(0,w)=-w^3/3 .

Here sinc uses a normalized argument. Near zero the implementation
uses :math:`1-t^2/6+t^4/120-t^6/5040` for :math:`t=wr` with
:math:`|t|<10^{-2}`. The absolute truncation error in the sinc factor
is at most :math:`|t|^8/9!` before rounding. A positive floor on the
signed denominator would destroy the even symmetry of the sinc factor.
Checkpoints with negative frequencies can therefore give different
predictions after this fix. DPA4 windows the basis. DPA4C applies its
window after forming the radial and chemical amplitudes.

**Local orders.** For each retained order :math:`m` the DPA4 mixer
generates a kernel from the radial rows of order zero. In the
factorized channel case, with the edge index suppressed,

.. math::

   K_{mioc}=\sum_a [\operatorname{vec}(R_0)W]_{mioa} U_{ac},
   \qquad
   \mathrm dY_{\pm m,oc}=\sum_i
   \left(K_{mioc}\,\mathrm dX_{\pm m,ic}
        +X_{\pm m,ic}\,\mathrm dK_{mioc}\right).

Both signs share a kernel. Only one block is present at zero order.
The audit checks the live scatter indices, degree tables and focus
layouts. For ``degree_rms`` the scalar channels are centered before
forming the degree-balanced mean square :math:`\nu`. The response of
:math:`\max(\nu,\epsilon)^{-1/2}` vanishes below the floor and equals
:math:`-\mathrm d\nu/(2\nu^{3/2})` above it.

**Returning to global coordinates.** With truncated orders, the
historical quaternion ``rotate_inv`` gain violates the local rotation
contract even under the ideal spherical activation assumption.
See :ref:`eq-rotation` for an explicit counterexample.
The ``inverse_rescale: degree`` option removes this obstruction.
It changes the mathematical model. A local failure can be masked
by zero projections, so test with active weights.

**Attention with a null mass.** For a receiver, focus and head, let
:math:`f_e` denote the envelope, :math:`s_e` a score and
:math:`u_e` a positive source weight (one by default). On active rows,

.. math::

   a_e=e^{s_e} f_e^2 u_e,\qquad b_0=\operatorname{softplus}(b)+\epsilon,
   \qquad Z=b_0+\sum_j a_j,\qquad
   \mathrm d\alpha_e=\frac{\mathrm da_e-\alpha_e\,\mathrm dZ}{Z},
   \qquad \alpha_e=a_e/Z .

Masked rows have zero mass. The stabilizing shift multiplies all
masses including :math:`b_0` by the same factor. Its differential
cancels. The optional source factor uses
:math:`e^{\log \hat u_e}u_e/\hat u_e` with
:math:`\hat u_e=\operatorname{stopgrad}(u_e)>0`. The live ratio
restores the source derivative. DPA4 averages heads and multiplies by
the envelope once more, so the message also receives the outer
window derivative. A denominator epsilon added *after* shifting would
require a separate proof.

The ``derivatives.fp32_reductions`` list identifies live DPA4
attention and degree normalization sites which reduce in FP32 even
when the model uses double inputs. It covers these two operations
only. Sweep the finite-difference step and inspect the two reductions
independently. Agreement with an energy derivative leaves rotation
accuracy unresolved. The finite spherical activation and the smoothed
quaternion frame require separate symmetry premises.

**Cartesian moments.** The named DPA4C path reads the cached direction
:math:`v/\sqrt{v^\top v+\epsilon^2}` when available. Inline harmonics
compute it from their displacement input. For degree-one probes
:math:`v_i` and symmetric traceless matrices :math:`Q_k` the two
outputs of the specialized contraction before packing are

.. math::

   C_{ijk}=-v_i^\top Q_k v_j/\sqrt5,\qquad
   P_{kj}=\|Q_k v_j\|^2,\qquad
   \mathrm dP_{kj}=2(Q_k v_j)^\top[(\mathrm dQ_k)v_j+Q_k\,\mathrm dv_j].

Each occurrence of a repeated vector contributes to the derivative of
:math:`C`. The remaining cubic contractions check their live Gaunt
tables and packing offsets. A fixed calibration divides each response
by a finite nonzero channel scale. HyFF uses an orthonormal basis of
symmetric traceless matrices. The identities
:math:`\operatorname{tr}(Q^3)=3\det Q` and
:math:`\mathrm d\operatorname{tr}(Q^3)=3\operatorname{tr}(Q^2\,\mathrm dQ)`
hold even at singular matrices.

**Sparse couplings.** For a pair of input slots and a fixed coupling
tensor :math:`C`, write :math:`B_C(x,y)_k=\sum_{ij}C_{ijk}x_i y_j`.
The response of a weighted path is

.. math::

   \mathrm d(w B_C)=B_C(x,y)\,\mathrm dw
    + w B_C(\mathrm dx,y)+w B_C(x,\mathrm dy).

An input used twice contributes both terms. The source checker inspects
the live degree layouts, channel groups, coupling tables, path order and
channel roll. For grouped products, the cyclic permutation acts only on
channels. The pullback applies its inverse. A linear map conditioned on
species :math:`z` has coordinate response :math:`W_z\,\mathrm dx` at
fixed species. For directed edge energies the receiver reduction is

.. math::

   E_i = \frac{\sum_{e:\,i(e)=i} E_e}{\sqrt{a\,s}},
   \qquad s=\begin{cases}2 & \text{pair symmetry enabled},\\
                          1 & \text{otherwise}.\end{cases}

Here :math:`a` is the configured average neighbor count. Atomic numbers
supply the output length at this step. Each incoming edge receives the
same scaled adjoint for its center. See :doc:`recipe_preservation` for
the separate checks of optimized contractions.

**GRACE radial and density branches.** The optional spherical Bessel
basis uses :math:`a=\sqrt{2/r_c}` and :math:`k=n\pi/r_c`. Near zero,

.. math::

   a\frac{\sin kr}{r}
      =ak\left(1-\frac{(kr)^2}{6}+\frac{(kr)^4}{120}
                -\frac{(kr)^6}{5040}+O((kr)^8)\right),
   \qquad b_n''(0)=-ak^3/3.

Using the common sinc expansion avoids cancellation of the first
derivative and preserves curvature at zero. The optional Finnis–Sinclair
head uses :math:`h(x)=\operatorname{sign}(x)\max(|x|,\epsilon)^p`
for fractional powers. Its derivative is zero for
:math:`0<|x|<\epsilon` and :math:`p|x|^{p-1}` outside the floor.
The one-sided limits at zero are :math:`\pm\epsilon^p`. A nonzero
coefficient can therefore produce a jump. The gradient certificate
covers open branches and leaves continuity across these sites unresolved.
