Choose a published material model
==================================

Pick the **named** file to use the layer stack. Set
``block_backend: recipe`` in its ``build_params`` to bind the same weights
to the compiler. Use the **recipe** to change the operations themselves.
These files specify architectures. They initialize new weights, including
identity energy scales and zero offsets. The checkpoint audit below loads
fitted parameters separately.

.. list-table::
   :header-rows: 1

   * - Release
     - Named layers
     - Recipe
     - Hidden width and depth
   * - `M3GNet MP-2021.2.8-EFS <https://github.com/materialyzeai/m3gnet/tree/c00c1be927ea60ab9708ac55c99953a7651d6f27/pretrained/MP-2021.2.8-EFS>`__
     - :download:`m3gnet_mp <../../../enerzyme/config/m3gnet_mp_layers_example.yaml>`
     - :download:`MP <../../../enerzyme/config/recipe_m3gnet_mp.yaml>`
     - 64, 3 blocks
   * - `MatterSim v1.0.0 1M <https://github.com/microsoft/mattersim/tree/65aab86a76f60bce5802f749ca99d5b0dab81a0c/pretrained_models>`__
     - :download:`mattersim_v1_1m <../../../enerzyme/config/mattersim_v1_1m_layers_example.yaml>`
     - :download:`1M <../../../enerzyme/config/recipe_mattersim_v1_1m.yaml>`
     - 128, 3 blocks
   * - MatterSim v1.0.0 5M
     - :download:`mattersim_v1_5m <../../../enerzyme/config/mattersim_v1_5m_layers_example.yaml>`
     - :download:`5M <../../../enerzyme/config/recipe_mattersim_v1_5m.yaml>`
     - 256, 4 blocks
   * - `GGNN EquFlashV2 OAM <https://github.com/SamsungDS/GGNN/blob/a25dfa4735582ade72b3e3a2dd33074c43d9fe73/configs/equflash/equflash_v2.yml>`__
     - :download:`equflashv2_ggnn <../../../enerzyme/config/equflashv2_ggnn_layers_example.yaml>`
     - Bind the named model for all ten layers
     - 128, 10 blocks, :math:`\ell_{\max}=4`
   * - `Allegro-OAM-S 0.2 <https://zenodo.org/records/23472045>`__
     - :download:`allegro_oam_s <../../../enerzyme/config/allegro_oam_s_layers_example.yaml>`
     - Bind all three pair updates
     - 128 scalar, 64 tensor, :math:`\ell_{\max}=2`
   * - `Allegro-OAM-L 0.1 <https://zenodo.org/records/16980200>`__
     - :download:`allegro_oam_l <../../../enerzyme/config/allegro_oam_l_layers_example.yaml>`
     - Bind all four pair updates
     - 256 scalar, 64 tensor, :math:`\ell_{\max}=3`

The :download:`compact EquFlashV2 recipe <../../../enerzyme/config/recipe_equflashv2.yaml>`
uses the same operations with two blocks and 32 channels. The full model
has nine hidden stages of natural parity, radial widths 64 and 64, and
a fixed convolution denominator of 72.481.

Run published Allegro weights
-------------------------------

Use the specific MIR Group archive linked above. A later L archive has
the same filename and different contents. From a source checkout, save
the original archive in the working directory. The following example
loads fitted OAM-S weights and computes an isolated silicon pair in eV
and eV/Å. It needs neither a NequIP installation nor a network connection.

.. code-block:: python

   import torch
   from scripts.benchmarks.architectures.allegro_release import AllegroRelease

   release = AllegroRelease("Allegro-OAM-S-0.2.nequip.zip")
   z = torch.tensor([14, 14])
   model = release.model(z, backend="recipe")  # "native" uses the named Core
   xyz = torch.tensor([[0., 0., 0.], [2.35, 0., 0.]],
                      dtype=torch.float64, requires_grad=True)
   out = model(dict(Za=z, Ra=xyz, N=[2], batch_seg=torch.zeros_like(z),
                    idx_i=torch.tensor([0, 1]), idx_j=torch.tensor([1, 0])))
   print(out["E"].item(), out["Fa"][0, 0].item())  # about -5.40865 and 1.58729

Keep autograd enabled to differentiate the energy. On an accelerator,
move the model and input tensors to its device without changing their
dtypes. Keep all floating inputs, including periodic offsets, in FP64.
The learned projections run in FP32. Converting the entire model to
FP32 also rounds the Bessel frequencies and the species scales and offsets.

Use both directed edges for each neighbor within 5 Å (S) or 7 Å (L),
including all periodic images. Rebuild the list and offsets when the
geometry changes. The reader verifies the archive digest, reads indexed
tensor storage only, and checks the named configuration. The embedding
accepts atomic numbers 1–83 and 89–94, including on later calls.
The S release adds screened ZBL after the atomic scale and shift.
See :doc:`math/layers` for the formula and
:doc:`../operations/receiver_execution` for the local training schedule.
An isolated atom can have no active parameter paths. In that case unused
parameters keep ``grad=None`` in Enerzyme, which some optimizers treat
differently from a zero gradient.

Two radial inputs for material graphs
--------------------------------------

The original ``m3gnet`` example follows MatGL's ordinary spherical
Bessel option. The original ``mattersim`` example adds Graphormer
attention. Keep these for existing experiments. The releases above
use a smooth pair expansion up to 5 Å and a different angular expansion
on triples up to 4 Å. The two bases run before the Core. For example,
the MP recipe uses the following fields.

.. code-block:: yaml

   triplets:
     kind: receiver
     cutoff: 4.0
     window_exponent: 3
     basis: {kind: zonal, degrees: 3, radial: zonal_rbf}
   radial_inputs: [{name: zonal_rbf, width: 9}]

For ``SmoothBesselRBF`` let :math:`x=r/c`, :math:`a=n+1`,
:math:`b=n+2` and :math:`s(t)=\sin(t)/t` with :math:`s(0)=1`.
The pair channels start at :math:`n=0` and obey

.. math::

   f_n &= (-1)^n\sqrt{2/c^3}\,\frac{\pi ab}{\sqrt{a^2+b^2}}
           [s(\pi ax)+s(\pi bx)],\\
   d_0 &= 1,\quad g_0=f_0,\qquad
   q_n=\frac{n^2b^2}{(4a^4+1)d_{n-1}},\\
   d_n &= 1-q_n,\quad
   g_n=(f_n+\sqrt{q_n}g_{n-1})/\sqrt{d_n}\quad(n>0).

Near the cutoff the signed sum is evaluated as
:math:`(1-x)[s(\pi a(1-x))-s(\pi b(1-x))]/x`. The constant terms
cancel, leaving a cubic zero. The first two derivatives vanish too.
The pair projection has no bias. Node messages use :math:`\mathrm{SiLU}(Wg)`.

For a target bond :math:`j\to i` and supplying bond :math:`k\to i`,
the angular input is proportional to

.. math::

   j_\ell(z_{\ell n} r_{ik}/c)\,Y_{\ell 0}(\theta_{jik})\,
   u(r_{ij})u(r_{ik})\,\sigma(W h_t+b),

where :math:`u` is the three-body window and :math:`z_{\ell n}`
a root of the spherical Bessel function. In the MP release :math:`t=k`
(``triplet_atom: sender``). In the
`MatterSim implementation <https://github.com/microsoft/mattersim/blob/65aab86a76f60bce5802f749ca99d5b0dab81a0c/src/mattersim/forcefield/m3gnet/modules/message_passing.py>`__
:math:`t=i` (``receiver``). MP uses three radial channels and three
degrees, MatterSim four of each. Both MatterSim layouts disable
centrality and attention. The named Core option ``smooth_pair: true``
selects the separate pair input, bias-free bond embedding and activated
node projection together.

EquFlashV2 checkpoint compatibility
------------------------------------

The default named model and compact recipe apply the XPLOR window from
5.5 to 6 Å before a bias-free e3nn radial network. Since every layer maps
zero to zero, the radial weight vanishes at the boundary. The
:doc:`channelwise products <recipe_irreps>` retain independent paths
through the next linear map. Scalar product paths survive the gate. GGNN groups both copies by
degree. Enerzyme keeps two complete copies (``copy_major: true``).
The importer splits the corresponding linear weight columns in half
for each non-scalar degree and packs them in the destination order.
This is an exact change of coordinates.

The earlier Enerzyme port used biased projections and merged coupling
paths. Its checkpoints have different parameter shapes and path order.
Use the matching historical revision to reproduce those results. Partial
loading changes the predictions. Current named and recipe checkpoints
retain their respective layouts introduced in ``b2accde``.

Reproduce the checks
---------------------

Run ``python -m scripts.audits.contacts.audit_public_variants`` from the repository root
with one or more local releases. For MP, export the original TensorFlow
variables once in an environment that reads the bundle. The audit itself
uses NumPy and PyTorch.

.. code-block:: python

   import numpy as np
   import tensorflow as tf

   reader = tf.train.load_checkpoint("MP-2021.2.8-EFS/m3gnet")
   np.savez("mp.npz", **{
       k: reader.get_tensor(k) for k in reader.get_variable_to_shape_map()
       if k.endswith("/.ATTRIBUTES/VARIABLE_VALUE")
   })

.. code-block:: bash

   python -m scripts.audits.contacts.audit_public_variants results.json \\
       --mp mp.npz --mp-config MP-2021.2.8-EFS/m3gnet.json \\
       --matter-1m mattersim-v1.0.0-1M.pth --matter-5m mattersim-v1.0.0-5M.pth \\
       --flash equflashv2-oam.pt

The mapping uses raw model tensors and fitted element tables. For
`OAM <https://ndownloader.figshare.com/files/65435007>`__ it folds the
element map and the two scalar linear normalizations into the embedding
and readout. Optional repeated ``--trajectory`` arguments accept fixed-cell
NPZ files with Cartesian coordinates ``R``, atomic numbers ``z`` and a
nonsingular ``cell``. Both crystal checks assume full periodicity and reject
any explicit ``pbc`` that disables an axis. The script rebuilds periodic
images on the first, middle and last frames and compares the bound
and native predictions.

The MP weights reproduce the
`upstream BCC Mo regression <https://github.com/materialyzeai/m3gnet/blob/c00c1be927ea60ab9708ac55c99953a7651d6f27/m3gnet/models/tests/test_model.py>`__
at 3.30 Å. The two-atom energy is −21.330707 eV (reference −21.3307 eV)
and the maximum absolute force component is below :math:`10^{-14}` eV/Å.
This checks one regression value without running TensorFlow inference.

For MatterSim we also evaluated the upstream PyTorch forward pass on
the same 12 contact geometries per model. The raw weights were loaded
on CPU. We retained the source's analytic ``sbf.coef``, which is absent
from these checkpoints. Training-only imports and the JIT decorator
were omitted. The largest differences were :math:`5.64\times10^{-7}` eV
and :math:`3.02\times10^{-7}` eV/Å. The upstream radial constants are
stored in single precision and the two evaluations use different
numerical forms near the boundary.

For periodic checks we reused the 1 fs OAM trajectories for Si and LiF
from ``scripts/uno_real_contacts.md``. Each model was evaluated at frames
0, 50 and 100 of both trajectories. Bound and native predictions agreed
at absolute and relative tolerances of :math:`10^{-9}`. For OAM the script
also evaluates the checkpoint via independent dense Clebsch–Gordan
contractions. Across contacts and periodic frames the maximum absolute
differences were :math:`1.09\times10^{-8}` eV and
:math:`1.52\times10^{-8}` eV/Å. The direct CUDA comparison below uses FP32.

Independent calculator check
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The `MatterSim 1.1.0 ASE calculator <https://github.com/microsoft/mattersim/blob/v1.1.0/src/mattersim/forcefield/potential.py>`__
loads each published v1.0.0 checkpoint directly. Run the first command in
the publisher's environment and the second in Enerzyme. Use the same
unwrapped, fixed-cell input files in the same order. File hashes, frame
indices and release hashes must agree. Both processes construct their
own graph, including periodic images. Append ``--native`` to the second
command to check the named blocks. Repeat for the 5M file.

.. code-block:: bash

   python -m scripts.audits.contacts.check_crystal_releases mattersim-v1.0.0-1M.pth \
       flash-{Si,MgO,LiF}-1fs.npz --export upstream-1m.jsonl
   python -m scripts.audits.contacts.check_crystal_releases mattersim-v1.0.0-1M.pth \
       flash-{Si,MgO,LiF}-1fs.npz --reference upstream-1m.jsonl > errors-1m.jsonl

For a homogeneous right deformation :math:`I+\epsilon` of row coordinates,
cell and Cartesian image offsets, the stress comparison uses

.. math::

   \sigma = \left.\frac{1}{|\det A|}
   \frac{\partial E(R(I+\epsilon), A(I+\epsilon), O(I+\epsilon))}
        {\partial\epsilon}\right|_{\epsilon=0}.

ASE reports the symmetric stress tensor in eV/Å³. The table gives the
largest absolute difference for total energy, any force component and any
stress component over 101 frames of each of the three crystal trajectories.

.. list-table::
   :header-rows: 1

   * - Release and blocks
     - Energy (eV)
     - Force (eV/Å)
     - Stress (eV/Å³)
   * - 1M, named
     - 1.53e−5
     - 1.16e−5
     - 2.04e−7
   * - 1M, bound recipe
     - 1.53e−5
     - 1.18e−5
     - 1.92e−7
   * - 5M, named
     - 1.14e−5
     - 1.61e−5
     - 1.96e−7
   * - 5M, bound recipe
     - 1.14e−5
     - 1.62e−5
     - 1.92e−7

The CPU runs used FP32 with PyTorch 2.4.1 upstream and 2.13.0 in
Enerzyme. They check agreement across implementations. The different
runtimes preclude a controlled speed comparison. These inputs were
generated by OAM, so the test also provides no accuracy labels.

Compare with the original MP and GGNN executors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the same two-stage protocol for the other releases. The first MP
command also writes ``tf.npz`` beside the JSON Lines file. Keep the two
files together. The importer checks the tensor file's digest.

.. code-block:: bash

   python -m scripts.audits.contacts.check_crystal_releases MP-2021.2.8-EFS \
       flash-{Si,MgO,LiF}-1fs.npz --export tf.jsonl
   python -m scripts.audits.contacts.check_crystal_releases MP-2021.2.8-EFS \
       flash-{Si,MgO,LiF}-1fs.npz --reference tf.jsonl
   python -m scripts.audits.contacts.check_crystal_releases equflashv2-oam.pt \
       flash-{Si,MgO,LiF}-1fs.npz --frames 0 50 100 --device cuda \
       --ggnn /path/to/GGNN --export ggnn.jsonl
   python -m scripts.audits.contacts.check_crystal_releases equflashv2-oam.pt \
       flash-{Si,MgO,LiF}-1fs.npz --frames 0 50 100 --device cuda --reference ggnn.jsonl

The MP reference used M3GNet 0.2.4 and TensorFlow 2.16.2 on CPU. The
``get_efs_tensor`` results include the original graph converter. Divide
the published stress in GPa by 160.21766208 for eV/Å³. The OAM check
loaded the raw published weights into the
`GGNN model <https://github.com/SamsungDS/GGNN/blob/a25dfa4735582ade72b3e3a2dd33074c43d9fe73/GGNN/model/EquFlashV2/equflash_v2.py>`__
with cuEquivariance 0.6.0. It bypassed trainer registration and the
outer compile wrapper. Both programs used the same ASE 6 Å graph with
a hash of endpoints and image indices. This isolates model differences
and leaves neighbor construction outside the comparison. The CPU version
uses the reference polynomial implementation. The V100 version verifies
that every upstream polynomial uses ``uniform_1d``. Both compare the
symmetric part of the OAM stress as reported by GGNN.

The following FP32 maxima combine named and bound execution on the
specified device. Each MP run covers all 303 frames. OAM uses nine
snapshots, three from each trajectory.

.. list-table::
   :header-rows: 1

   * - Release and target
     - Energy (eV)
     - Force (eV/Å)
     - Stress (eV/Å³)
   * - MP, CPU
     - 1.14e−5
     - 3.81e−6
     - 1.71e−7
   * - MP, V100 vs CPU TensorFlow
     - 1.14e−5
     - 3.76e−6
     - 1.82e−7
   * - OAM, CPU
     - 3.81e−6
     - 2.15e−6
     - 4.10e−8
   * - OAM, V100
     - 3.81e−6
     - 4.77e−7
     - 3.73e−8

For a deployment decision use :doc:`recipe_assessment` with
``--stress``. On the same 303 frames, testing MP and both MatterSim
variants against their upstream labels gave a worst stress MAE of
:math:`3.26\times10^{-8}` eV/Å³ across both execution paths and devices.
On the nine control snapshots, a fixed graph and identical weights gave
a maximum CPU to V100 stress difference of :math:`2.41\times10^{-7}`
eV/Å³ in Frobenius norm. A V100 repeat alone reached
:math:`7.95\times10^{-8}`. Preserve the distinction between a component
maximum, an average label error and a device difference.

Cutoff measurements
--------------------

The CPU FP64 probe moves one atom along :math:`v=(-0.8,-0.6,0)` in a
four-atom graph. It rebuilds the directed list at :math:`r_c\pm h`.
The table shows the maximum component of :math:`|F_+-F_-|` in eV/Å.
The local force audit returned ``guarded`` at all seven boundaries.

.. list-table::
   :header-rows: 1

   * - Release
     - Boundary (Å)
     - :math:`h=10^{-3}` Å
     - :math:`h=10^{-6}` Å
   * - MP
     - 4
     - 1.81e−4
     - 1.80e−7
   * - MP
     - 5
     - 3.82e−8
     - 3.91e−14
   * - 1M
     - 4
     - 3.61e−4
     - 3.61e−7
   * - 1M
     - 5
     - 2.99e−7
     - 2.99e−13
   * - 5M
     - 4
     - 8.19e−4
     - 8.20e−7
   * - 5M
     - 5
     - 2.85e−6
     - 2.85e−12
   * - OAM
     - 6
     - 1.51e−6
     - 3.06e−13

At 4 Å the pair is still present, so a smooth pair force can change
linearly with displacement. The work residual
:math:`|E_+-E_-+h(F_++F_-)\cdot v|` for the moving atom was below
:math:`4\times10^{-15}` eV at the smallest step. These are local
observations with complete neighbor lists. They do not certify other
topology changes, an active neighbor cap or long-run MD stability.


A changing lattice
~~~~~~~~~~~~~~~~~~~~

We also applied a homogeneous deformation to frame 50 of each crystal.
Right-multiply both the lattice and all unwrapped positions by

.. math::

   I+s\begin{pmatrix}
       1&0.31&-0.17\\ 0.23&-0.39&0.11\\ 0.21&0.08&0.55
   \end{pmatrix},\qquad s\in\{-0.08,0.08\}.

Use these endpoints as a two-frame trajectory. We ran the
:doc:`cell work check <recipe_measurements>` at 4 and 5 Å in CPU FP64
with all crossings enabled. Each of the three fitted models above
(MP and both MatterSim sizes) and each of the two execution paths
saw the same 216 image crossings. Of these, 176 could be measured
separately. Five groups of eight self-images changed at the same
instant. Each group contributes one combined measurement.

Reducing the interpolation half-step from :math:`10^{-3}` to
:math:`10^{-6}` reduced both the maximum force and stress differences
by a factor of about 1,000 in all 36 reports. The largest fine-step
values were :math:`6.93\times10^{-6}` eV/Å and
:math:`1.82\times10^{-6}` eV/Å³. The largest absolute work residual
was :math:`2.47\times10^{-14}` eV. Half the reports remained in
``review`` because a group can hide cancellation between images.
An independent displacement or a less symmetric supercell can help
distinguish different pairs. Identical self-image translations remain
tied under homogeneous deformation.

A numerical control with trained weights
-----------------------------------------

The original EquFlashV2 migration put biases in the radial network.
The released implementation uses the bias-free e3nn network. After
alignment we trained the small two-block recipe on 950 MD17 aspirin
frames and selected a checkpoint on 50 other frames. At 3,000 steps
the force component MAE on 256 held-out frames was 2.566 kcal/(mol Å).
The old migration gave 4.162 under the same budget. This is a single-seed
comparison. The published OAM checkpoint above is a separate experiment.

On those 256 frames :doc:`recipe_assessment` reported a maximum rotation
force difference of :math:`1.87\times10^{-6}` kcal/(mol Å) after
casting the checkpoint to FP64. Rebuilding six Wigner tables reduced it
to :math:`2.74\times10^{-12}`. The force MAE changed by just
:math:`3.4\times10^{-8}` kcal/(mol Å). The same test inputs and
rotation seeds were used on both copies. A stored table can therefore
explain a failed rotation budget even with accurate source symmetry
rules. See ``scripts/uno_real_contacts.md`` in the repository for
training, contact replay and NVE measurements.
