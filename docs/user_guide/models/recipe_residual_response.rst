Trace residuals, readouts and planar limits
===========================================

The same feature can affect a scalar through several paths. Follow
the contributions into the readout and check the scalar contract
independently of the derivative. See :doc:`recipe_gradient` for
the general rule.

.. _residual-response:

Differentiate residuals, projections and dispersion
-------------------------------------------------------

A block :math:`h'=h+g(h)` has pullback
:math:`\bar h=\bar h'+J_g(h)^\top\bar h'`, including the identity term.
A direct scalar head can consume several states. The two rules are

.. math::

   y_{\rm block}=\sum_t f_t(h_t),\qquad
   y_{\rm tap}=f\left(\sum_t m_t h_t\right).

Each tap contributes its own pullback in addition to the recurrent
path. A realized keep mask :math:`m_t` is fixed for a coordinate
derivative. The checker inspects the live stacks, skips, heads and
ordered inputs in named models and inline recipes.

For the exponential Gaussian basis let :math:`p=\exp(-ar)`, with
positive decay rate :math:`a`. For envelope :math:`c(r)` and optional
weighting :math:`s\in\{0,1\}` the basis and its radial response are

.. math::

   b_k=c(r)p^s\exp[-w_k(p-\mu_k)^2],\qquad
   \mathrm db_k=p^s\exp[-w_k(p-\mu_k)^2]\,
     \big[\mathrm dc+c(-sa+2aw_k p(p-\mu_k))\,\mathrm dr\big].

The Bernstein bank in stored channel order uses
:math:`B_v=\binom{n}{v}p^{n-v}(1-p)^v`. Here :math:`p=r/r_c`
inside the ordinary cutoff and :math:`p=\exp(-ar)` for the exponential
bank. Apply the cutoff and optional weight separately. Evaluating a
zero exponent through a logarithm can produce NaNs at zero distance.
A small positive input can also corrupt curvature. Enerzyme evaluates
powers 0, 1 and 2 directly and masks zeros before taking logarithms of
higher powers. Higher powers and their first two derivatives vanish
at zero. This argument covers two derivatives in the **distance**
variable. The Cartesian distance at coincident atoms has its own
singularity. A regression test with no envelope or weighting uses

.. math::

   \sum_{v=0}^{15}(v+1)B_v=16-15p.

The D4 contribution depends on distances **and** predicted charges.
With :math:`z_i` the charge-scaled weights of the reference environments,
:math:`T` the reference table, :math:`D_{ij}` the damping factor and
:math:`H` the energy unit conversion, the directed-pair expression is

.. math::

   E_i=-\frac{H}{2}\sum_j D_{ij} z_i^\top T_{Z_i Z_j}z_j,\qquad
   \mathrm dz_i=\partial_Q z_i\,\mathrm dQ_i+
       \partial_{\rm CN} z_i\sum_j\mathrm d\,{\rm CN}_{ij}.

The pullback includes both endpoints and the damping derivative.
Grouping by species reuses the projection on the first endpoint.
Coordination normalization and effective charge branches switch at
:math:`10^{-8}`. Matching across thresholds and cutoffs remains open.

In vector rejection the second input can be non-unit and channel
dependent. Each channel satisfies

.. math::

   y=x-(x^\top d)d,\qquad
   \delta y=\delta x-
       (d^\top\delta x+x^\top\delta d)d-(x^\top d)\delta d.

Both occurrences of :math:`d` contribute. The learned scalar sum
:math:`\sum_t w_t y_t` retains repeated inputs. Its pullback adds
:math:`w_t\bar y` for every occurrence.

.. _spookynet-isolation:

SpookyNet and molecule isolation
--------------------------------

For exact attention define :math:`s_{ij}=q_i^\top k_j`, molecule
:math:`b(i)` and :math:`M_b=\max_{b(i)=b(j)=b}s_{ij}`. Batching must
preserve the single-molecule formula

.. math::

   a_{ij}=\mathbf 1_{b(i)=b(j)}\exp[(s_{ij}-M_{b(i)})/\sqrt d],
   \qquad y_i=\frac{\sum_j a_{ij}v_j}{\sum_j a_{ij}+\epsilon}.

An additive :math:`\epsilon` makes the shift observable. Mask foreign
pairs before the maximum and exponential. The default random-feature
path uses :math:`U=X\Omega/d^{1/4}` and

.. math::

   \phi_{ic}=\frac{\exp(U_{ic}-\|X_i\|^2/(2\sqrt d)-M_i)+10^{-4}}{\sqrt m}.

Queries use a row maximum. Keys use the maximum over all features
and atoms **of their own molecule**. Zero-filled foreign scores would
raise a negative maximum to zero. The shifts stay in the derivative
graph. At ties a selected subgradient does not imply differentiability.

To check a three-row example on CPU, run

.. code-block:: console

   python -m scripts.audits.check_spookynet_batch
   python scripts/audits/check_spookynet_batch.py --upstream /path/to/SpookyNet

The `reference attention <https://github.com/OUnke/SpookyNet/blob/d57b1fc02c4f1304a9445b2b9aa55a906818dd1b/spookynet/modules/attention.py#L70-L117>`_
and the historical Enerzyme implementation both changed the first
molecule's output in this example. The maximum absolute changes were
1.32 for exact attention and 0.134 for random features in FP64.
The exact path also produced a nonzero derivative with respect to the
second molecule. The fix preserves parameter names and the formula for a
single molecule. Batched predictions can change. The bundled reference
CH2 example, evaluated as a singlet alone and with a triplet, had positive
key maxima in all three blocks. Its energy change was below
:math:`4\times10^{-15}` even before the fix. This witness gives no
estimate of failure frequency in trained models.

.. _slot-phase-response:

Separate a correct gradient from a scalar rotation law
------------------------------------------------------

BiKNN defines a discrete ordering of neighbor slots. Hold the selected
indices, image choices and padding fixed on each smooth branch. Recompute
distances, soft ranks, envelopes and harmonics on that branch.
For a slot gather :math:`y_s=x_{i(s)}` the adjoint is
:math:`\bar x_i=\sum_{s:i(s)=i}\bar y_s`. Reverse ordering pulls back
through the inverse permutation. The bias of global node attention is

.. math::

   b_{ijh}=\log\left(\operatorname{softplus}
         \left(\sum_k w_{hk}\operatorname{sinc}(\omega_k r_{ij})\right)+10^{-6}\right),
   \qquad \operatorname{sinc}(x)=\sin(x)/x.

At zero use the continuous extension 1. A shared normalization inside
the logarithm adds a constant per head that cancels in softmax. On valid
entries, weights :math:`a` for logits :math:`s` have response
:math:`\mathrm da_i=a_i(\mathrm ds_i-\sum_j a_j\,\mathrm ds_j)`.
This retains the distance dependence of the bias and the directional
dependence of slot attention.

The raw AllScAIP input block can pass a degree-one component into a
scalar channel. Two reverse unit bonds and a ReLU give the scalar sum
:math:`\sqrt{3}\,|u_x|` for selected weights. A quarter turn in the
:math:`xy` plane changes it from :math:`\sqrt{3}` to zero. The degree-zero
control stays at 2. This local witness also runs against the
`fairchem input block <https://github.com/facebookresearch/fairchem/blob/10e9bdc272e13e5cf98d78fb188553f663d9cb12/packages/fairchem-core/src/fairchem/core/models/allscaip/modules/input_block.py#L126-L135>`_.
Use ``equivariant_mode: true`` for the invariant input path in Enerzyme.
Its degree-wise contractions and norms have a different parameter layout.
Slot order, ties and padding still require a permutation check.

AlphaNet uses real channels to carry complex scalar phases. In a chart
away from zero and the negative real branch cut, write :math:`z=x+iy`.
The phase, rotary update and normalized temporal contraction obey

.. math::

   \mathrm d\arg z=\frac{x\,\mathrm dy-y\,\mathrm dx}{x^2+y^2},
   \quad \mathrm d(ze^{i\theta})=e^{i\theta}(\mathrm dz+iz\,\mathrm d\theta),
   \quad u_k=\sum_{i,l}K_{ikl}h_i q_l,\quad q'_k=\frac{u_k}{\max(|u_k|,\epsilon)}.

Above the floor, differentiate the denominator using
:math:`\mathrm d|u|=\operatorname{Re}(\bar u\,\mathrm du)/|u|`.
Below the floor the denominator is constant. The real and imaginary
dropout masks in the phase block are fixed separately for the pullback.
The pathwise comparison must transport each of them to the corresponding
edge in the transformed graph.

The `reference FTE <https://github.com/zmyybc/AlphaNet/blob/621bc5f38e92e73f3c018f428841af43b778e3c8/alphanet/models/alphanet.py#L379-L405>`_ and the compatibility setting
``fte_scalarization: l1`` use :math:`\sum_a |v_a|`. A 45-degree rotation
of :math:`(1,0,0)` changes this scalar from 1 to :math:`\sqrt{2}`.
A one-channel transition with output :math:`\operatorname{SiLU}(s)/\sqrt{2}`
then changes by 55.6% relative to the original output. Enerzyme defaults
to ``l2``, which uses :math:`\sqrt{\sum_a v_a^2+\epsilon}`. Changing this
setting changes the function represented by existing weights.

Run the following pairs in the respective environments. Both reference
tests exercise isolated components with selected weights. Neither
measures a trained model's typical energy or force error.

.. code-block:: console

   python -m scripts.audits.check_allscaip_input
   python scripts/audits/check_allscaip_input.py --fairchem
   python -m scripts.audits.check_alphanet_transition
   python scripts/audits/check_alphanet_transition.py --upstream /path/to/AlphaNet

.. _recipe-planar-projections:

Planar molecules and axial projections
---------------------------------------

The edge axis :math:`n` normal to a molecular plane can be perfectly
well defined while :math:`t=v^\mathsf T n=0` for an in-plane vector.
The absolute value in the
`LEFTNet <https://github.com/yuanqidu/LeftNet/blob/504bf78899c21e05c772b1acaa9316c377282731/model.py#L424-L446>`_
and `AlphaNet <https://github.com/zmyybc/AlphaNet/blob/621bc5f38e92e73f3c018f428841af43b778e3c8/alphanet/models/alphanet.py#L545-L555>`_
edge projections is reflection invariant. Its derivative at zero is
undefined. An exactly planar input and a rotated copy with tiny projections
of either sign can therefore give equal energies and very different
forces. Increasing arithmetic precision alone can leave this problem
intact. Check ``derivatives.continuity.axial_cusps`` for affected operations
in a structural report. A listed site is a potential problem. Whether
the composite energy has a cusp depends on its other factors.

For a new model try ``projection_smoothing: 1.e-4`` in the named Core,
or supply it in the optional mapping on each ``frame_pair`` and
``frame_reduce``. A positive width :math:`\delta` in projection units
replaces :math:`|t|` by an even :math:`C^2` function

.. math::

   \phi_\delta(t)=\begin{cases}
       \delta z (15-10z+3z^2)/8,\quad z=(t/\delta)^2 & |t|<\delta,\\
       |t| & |t|\ge\delta.
   \end{cases}

The value and slope vanish at the origin. The curvature there is
:math:`15/(4\delta)`, so very narrow widths can make the forces stiff.
The default width zero preserves existing checkpoints. Compare prediction
drift off the plane before adopting a positive width. Smoothing leaves
frame degeneracies, chart switches and any Cartesian L1 transition
unchanged.

From a source checkout, compare rotations and both sides of a small
displacement normal to the plane with the same initial weights.

.. code-block:: bash

   python -m scripts.audits.planar_frames leftnet --tilt
   python -m scripts.audits.planar_frames alphanet --backend recipe --tilt

Use ``--upstream PATH`` with a trusted checkout of the linked revision
in its own environment. Width zero runs that model unchanged. Positive
widths apply a hook only at the input of the projection MLP. For LEFTNet,
``centered`` uses the negative gradient in centered coordinates,
``gradient`` also differentiates the centering step, and ``md17`` combines
``centered`` with one thousandth of the direct force in the
`training script <https://github.com/yuanqidu/LeftNet/blob/504bf78899c21e05c772b1acaa9316c377282731/main_md17.py#L87-L96>`_
before dataset scaling. These controls use random weights.
