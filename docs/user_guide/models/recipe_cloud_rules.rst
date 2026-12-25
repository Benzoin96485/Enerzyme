Check mobile sites and periodic outputs
=======================================

These examples extend :doc:`recipe_symmetry` to point clouds and
periodic graphs. Keep the parent atom, image offsets and cell
transformation explicit. Rebuilding an edge list or changing a
discrete choice adds a separate obligation.

Mobile sites and cloud states
-----------------------------

For a parent atom :math:`i` and a fixed role :math:`a`, the lifted row
:math:`(i,a)` moves to :math:`(\pi(i),a)`. A relabeling also reindexes
the graph of candidate pairs, including pairs that are currently
inactive. The source trace for ``enerzyme/config/recipe_tucip.yaml``
follows seven simultaneous returns through the actual block schedule.

.. list-table::
   :header-rows: 1

   * - States
     - Action under :math:`(Q,t)` with :math:`Q\in O(3)`
   * - Scalar channels ``x`` and scalar pair memory ``w``
     - Reindex rows
   * - Polar vectors ``v`` and vector pair memory ``b``
     - :math:`v\mapsto Qv`
   * - Traceless quadrupoles ``q`` and covariance ``sigma``
     - :math:`M\mapsto Q M Q^\top`
   * - Centers ``mu``
     - :math:`\mu\mapsto Q\mu+t`

For example, with scalar memory coefficient :math:`\eta`, polar update
:math:`u`, movable mask :math:`m` and radius :math:`R`, write

.. math::

   z=u+\eta(\mu-\mu_0),\qquad
   \mu^+=\mu_0+m R\, f(z^\top z)z.

Here :math:`f` is the radial scale of ``radial_tanh``, including its
small-argument branch. Only the initial point :math:`\mu_0` contributes
a translation. The standalone ``mobile_sites.yaml`` example carries the
corresponding polar offsets, with pair distances measured from the
parent bond and the two site offsets.

The cloud shape factor :math:`A` adds scalar multiples of the identity,
vector dyads and quadrupoles. Its covariance
:math:`\Sigma=A A^\top` transforms by conjugation. A scalar triple product
:math:`(v_1\times v_2)\cdot u` gains a factor :math:`\det Q`. The paired
product used in the cloud features gains :math:`(\det Q)^2=1`. This
distinction matters when checking reflections.

For a built model the trace includes the lift, initial features,
intermediate readout taps, relative center geometry and active energy
terms. Use nonperiodic molecules and the ordinary internal candidate
graph. Derivatives assume locally fixed membership. With training
dropout, a pathwise permutation comparison requires co-permuted masks.
The direct force head lies outside the conservative force check.
See :doc:`recipe_preservation` for the additional conditions needed to
compact a cloud graph without changing its memory.

Periodic energy and stress
--------------------------

For the three-dimensional Ewald layer let :math:`A` store the lattice
vectors as rows, :math:`V=|\det A|` and :math:`B=2\pi A^{-\top}`.
The reciprocal row :math:`k=nB` for integer row :math:`n` transforms as
:math:`k'=kQ^\top` when :math:`A'=AQ^\top`. For real charges define

.. math::

   S(k) = \sum_j q_j \exp(i k r_j^\top),\qquad
   E_{\rm rec}=\frac{2\pi}{V}\sum_{0<\|k\|\le k_c}
       \frac{\exp(-\|k\|^2/(4\alpha^2))}{\|k\|^2}|S(k)|^2 .

These expressions omit the common electrostatic conversion factor.
Translation contributes a common phase. The magnitude is unchanged,
and :math:`S(-k)=\overline{S(k)}` permits a half shell with multiplicity
two. The real sum depends on co-transformed image distances. The self
and uniform background terms are scalars,

.. math::

   E_{\rm self}=-\frac{\alpha}{\sqrt{\pi}}\sum_j q_j^2,\qquad
   E_{\rm bg}=-\frac{\pi}{2 V \alpha^2}\left(\sum_j q_j\right)^2 .

Within a fixed list of integer modes the derivatives include

.. math::

   dV=V\,\mathrm{tr}(A^{-1}dA),\qquad
   dB=-B(dA)^\top A^{-\top},\qquad dk=n\,dB,

.. math::

   dS=\sum_j e^{i k r_j^\top}
      \left[dq_j + i q_j\left(dk\,r_j^\top+k\,dr_j^\top\right)\right],
   \qquad d|S|^2=2\operatorname{Re}(\overline S\,dS).

The conjugate partner contributes the same differential. Reusing a
half shell preserves the derivative provided that the integer selection
is fixed and the reciprocal vectors are recomputed from the live cell.
The report records these assumptions in ``derivatives``. The stress
entry tracks the position, cell and offset paths together. Changes
of real images and reciprocal membership remain continuity obligations.

To check the stress used by calibration, call
``analyze_symmetry(model, stress=True)`` and then
``require_symmetry(report, "E(3)", "permutation", output="stress")``.
The CLI accepts ``--model-symmetry --stress``. This adds a derived field
to the report and leaves the forward outputs unchanged.

For a single scalar energy in one fully periodic cell, take Cartesian
positions :math:`X`, cell :math:`A` and Cartesian image offsets :math:`O`
as independent gradient leaves. Deform them together on the right and
let :math:`F=-\nabla_X E`. The sign convention of ``calibration._stress``
is

.. math::

   T=\left.\frac{1}{V}\frac{\partial E(XD,AD,OD)}{\partial D}\right|_{D=I}
     =\frac{-X^\top F+A^\top\nabla_A E+O^\top\nabla_O E}{V}.

Omit the last term if there are no image offsets. Building the offsets
from a differentiable cell and then adding their derivative again would
count the same contribution twice. Translation invariance gives zero
net force. Each matrix contribution then transforms by conjugation,
so :math:`T'=Q T Q^\top`.

Use a nonsingular cell and a complete directed real-space image list.
Keep the real and reciprocal sets fixed locally, away from shell and
cutoff transitions. The following example checks all nine entries by
central differences on a charged triclinic cell, using the same SchNet
weights for the full shell and conjugate pairs.

.. code-block:: bash

   PYTHONPATH=. python example/compiler/verify_periodic.py

Download :download:`verify_periodic.py <../../../example/compiler/verify_periodic.py>`
to inspect the independent deformation and the force-field configuration.
