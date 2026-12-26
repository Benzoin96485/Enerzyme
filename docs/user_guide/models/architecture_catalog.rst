Architecture Catalog
====================

Enerzyme supports several internal architectures and external wrappers. Choose based on targets (energy/forces only vs charge/dipole), system size, equivariance needs, and optional dependencies.

The public YAML name selects a factory in :code:`enerzyme.models.presets`.
Use :code:`available_architectures()` to list canonical names and
:code:`get_architecture(name)` to resolve an alias. The factory combines
an embedding, message-passing blocks, and a head. Architecture packages
contain their default pipeline parameters and specialized operations.
See :doc:`/developer_architecture` for a complete preset construction example.

See :doc:`tucip` for the molecular Gaussian cloud model and its two YAML entry points.

See :doc:`named_models` to inspect the resolved model, enable compiler
optimizations and keep using the same layer list and checkpoints.

For differences between published and local cutoff behavior, see
:doc:`recipe_continuity_sources`. It distinguishes reference mechanisms
from implementation choices in EquFlashV2, M3GNet and MatterSim.

The :doc:`recipe` preset exposes the operations inside the Core to YAML.
It supports named state, repeated blocks, several interaction radii and
scalar or equivariant features with a checked execution plan.
All 65 named presets support :code:`block_backend: recipe` with
their default configurations. The checked program reads the preset's
parameters and accepts its original checkpoints. For custom options
and independent exports see :ref:`recipe-checkpoints`.

Under the standard e3nn settings, NequIP, Allegro, BOTNet, EQNorm, MACE,
MACE-POLAR-1, EquFlashV2 and Nequix use scripted tensor products and linear
maps in eager execution. When you call :code:`torch.compile(model)`, they
expose the same operations as FX graphs so the compiler can trace derivatives
with respect to both coordinates and weights. The two representations share
constants and checkpoint keys throughout the Core and configured readouts.

For other e3nn presets, set :code:`e3nn_codegen: dual` in :code:`build_params`
to opt into this dispatch. To use FX graphs even in eager execution, set
:code:`e3nn_codegen: fx`. The CPU comparisons in
:code:`test/fixtures/validation/e3nn_dispatch.json` include the optional
dual mode for E2Former, E2Former-LSR, TACE, TECE, EquFlash and Equiformer.
They check graph capture and gradients using a recording backend. Run
:code:`enerzyme audit e3nn --out e3nn_dispatch.json`
from the checkout to reproduce them.

On PyTorch 2.13, ordinary CPU Inductor uses scalar C++ kernels for force
training with CACE, CAMP, GRACE, EquiformerV3, EquFlashV2 and Nequix.
EquFlash in dual mode uses the same setting for float32 force training.
The setting applies to each model call. Equiformer in FX or dual mode
and DPA4 in float64 use native derivatives for CPU force training to
preserve energies, forces and weight gradients.
The PolarField readout uses native FP32 force-loss derivatives on CPU and
CUDA. CPU FP32 inference through this readout uses :code:`aot_eager`.
The native DPA3 preset limits kernel fusion for CPU force training.
The Drude layer in PENNe applies the same limits for CPU force training
and inference, including in custom recipes. These settings leave CUDA
kernel selection unchanged.
See :doc:`/developer_binding` for per-preset validation results.

Internal architectures
----------------------

+----------------+----------+--------+--------+-------------+------------------+
| Architecture   | Charge   | Dipole | Modular| Shallow ens.| Notes            |
+================+==========+========+========+=============+==================+
| HyFF           | via      | via    | yes    | via         | Cartesian V1 and |
|                | readout  | charges|        | readout     | Flash, SO(3) Pro |
+----------------+----------+--------+--------+-------------+------------------+
| SchNet         | yes      | yes    | partial| yes         | Good baseline    |
+----------------+----------+--------+--------+-------------+------------------+
| PaiNN          | via      | tensor | yes    | via         | Cartesian        |
|                | readout  | head   |        | readout     | scalar + vector  |
+----------------+----------+--------+--------+-------------+------------------+
| ET             | via      | tensor | yes    | via         | TorchMD-Net      |
|                | readout  | head   |        | readout     | attention        |
+----------------+----------+--------+--------+-------------+------------------+
| ViSNet         | via      | tensor | yes    | via         | runtime geometry |
|                | readout  | head   |        | readout     | on scalar+vector |
+----------------+----------+--------+--------+-------------+------------------+
| TUCIP          | latent   | no     | yes    | no          | Moving Gaussian  |
|                |          |        |        |             | clouds           |
+----------------+----------+--------+--------+-------------+------------------+
| PENNe          | yes      | sites  | yes    | no          | Drude response   |
+----------------+----------+--------+--------+-------------+------------------+
| ViSNet-PIMA    | via      | tensor | yes    | via         | polarizable      |
|                | readout  | head   |        | readout     | multipoles       |
+----------------+----------+--------+--------+-------------+------------------+
| FreeCG         | via      | tensor | yes    | via         | grouped sparse   |
|                | readout  | head   |        | readout     | CG on ViSNet     |
+----------------+----------+--------+--------+-------------+------------------+
| QuinNet        | via      | tensor | yes    | via         | quintuple terms  |
|                | readout  | head   |        | readout     | on l = 1 and 2   |
+----------------+----------+--------+--------+-------------+------------------+
| NewtonNet      | via      | tensor | yes    | via         | latent force,    |
|                | readout  | head   |        | readout     | displacement     |
+----------------+----------+--------+--------+-------------+------------------+
| REANN          | via      | charge | yes    | via         | Embedded-atom    |
|                | readout  | dipole |        | readout     | densities        |
+----------------+----------+--------+--------+-------------+------------------+
| EquiREANN      | via      | charge | yes    | via         | REANN plus an    |
|                | readout  | dipole |        | readout     | orbital message  |
+----------------+----------+--------+--------+-------------+------------------+
| TensorNet      | no       | via    | yes    | via         | Cartesian 3×3    |
|                |          | skew   |        | readout     | tensor messages  |
+----------------+----------+--------+--------+-------------+------------------+
| TensorNet2     | NQE +    | via    | yes    | via         | charge-gated     |
|                | Coulomb  | skew   |        | readout     | TensorNet        |
+----------------+----------+--------+--------+-------------+------------------+
| EquFlash       | via      | via    | yes    | via         | uvu tensor       |
|                | readout  | readout|        | readout     | product + gate   |
+----------------+----------+--------+--------+-------------+------------------+
| NequIP         | via      | via    | yes    | via         | E(3) tensor      |
|                | readout  | readout|        | readout     | product conv     |
+----------------+----------+--------+--------+-------------+------------------+
| Allegro        | via      | via    | yes    | via         | Strictly local   |
|                | readout  | readout|        | readout     | many-body pairs  |
+----------------+----------+--------+--------+-------------+------------------+
| FACTO          | via      | via    | yes    | via         | Atom-centered    |
|                | readout  | readout|        | readout     | tensor operator  |
+----------------+----------+--------+--------+-------------+------------------+
| GRACE          | via      | via    | yes    | via         | Recursive ACE    |
|                | readout  | readout|        | readout     | densities; 1L/2L |
+----------------+----------+--------+--------+-------------+------------------+
| Geodite        | via      | via    | yes    | via         | SiLU attention,  |
|                | readout  | readout|        | readout     | no tensor product|
+----------------+----------+--------+--------+-------------+------------------+
| DimeNet        | via      | via    | yes    | via         | Directional      |
|                | readout  | readout|        | readout     | messages + SBF;  |
|                |          |        |        |             | bilinear, not ++ |
+----------------+----------+--------+--------+-------------+------------------+
| DimeNet++      | via      | via    | yes    | via         | Hadamard         |
|                | readout  | readout|        | readout     | down-projection  |
+----------------+----------+--------+--------+-------------+------------------+
| GemNet-T/Q     | via      | via    | yes    | via         | Directional      |
|                | readout  | readout|        | readout     | triplets, or     |
|                |          |        |        |             | dihedrals in Q   |
+----------------+----------+--------+--------+-------------+------------------+
| M3GNet         | via      | via    | yes    | via         | Three-body bonds |
|                | readout  | readout|        | readout     | + gated graph    |
|                |          |        |        |             | convolution      |
+----------------+----------+--------+--------+-------------+------------------+
| MatterSim      | via      | via    | yes    | via         | M3GNet +         |
|                | readout  | readout|        | readout     | Graphormer       |
|                |          |        |        |             | centrality / bias|
+----------------+----------+--------+--------+-------------+------------------+
| CHGNet         | no       | no     | yes    | via         | Line graph;      |
|                |          |        |        | readout     | magmom before    |
|                |          |        |        |             | the last conv    |
+----------------+----------+--------+--------+-------------+------------------+
| ALIGNN         | via      | via    | yes    | via         | Bond graph and   |
|                | readout  | readout|        | readout     | its directed     |
|                |          |        |        |             | line graph       |
+----------------+----------+--------+--------+-------------+------------------+
| SpinConv       | via      | via    | yes    | via         | Spin-pooled      |
|                | readout  | readout|        | readout     | edge spheres     |
+----------------+----------+--------+--------+-------------+------------------+
| PhysNet        | yes      | yes    | yes    | yes         | Electrostatics,  |
|                |          |        |        |             | D3/D4 optional   |
+----------------+----------+--------+--------+-------------+------------------+
| SpookyNet      | yes      | yes    | yes    | yes         | Enzyme-scale     |
|                |          |        |        |             | clusters         |
+----------------+----------+--------+--------+-------------+------------------+
| MACE           | via      | via    | yes    | via         | Equivariant ACE; |
|                | readout  | readout|        | readout     | per-layer irreps |
+----------------+----------+--------+--------+-------------+------------------+
| BOTNet         | via      | via    | yes    | via         | Body-ordered     |
|                | readout  | readout|        | readout     | two-body MP; the |
|                |          |        |        |             | MACE product is  |
|                |          |        |        |             | not applied      |
+----------------+----------+--------+--------+-------------+------------------+
| MACE-POLAR-1   | spin     | yes    | yes    | no          | Open-boundary    |
|                | charge   |        |        |             | GTO electrostatic|
+----------------+----------+--------+--------+-------------+------------------+
| LEFTNet        | via      | tensor | yes    | via         | local frames,    |
|                | readout  | head   |        | readout     | LSE and FTE      |
+----------------+----------+--------+--------+-------------+------------------+
| AlphaNet       | via      | tensor | yes    | via         | LEFTNet frames,  |
|                | readout  | head   |        | readout     | RoPE and MPS     |
+----------------+----------+--------+--------+-------------+------------------+
| AllScAIP       | yes      | yes    | yes    | yes         | **Experimental** |
|                |          |        |        |             | (魔改 / not      |
|                |          |        |        |             | recommended)     |
+----------------+----------+--------+--------+-------------+------------------+
| eSCN           | via      | via    | yes    | via         | Native paper     |
|                | readout  | readout|        | readout     | SO(2) GNN; no    |
|                |          |        |        |             | fairchem needed  |
+----------------+----------+--------+--------+-------------+------------------+
| eSEN           | via      | via    | yes    | via         | Smooth SO(2)     |
|                | readout  | readout|        | readout     | energy network;  |
|                |          |        |        |             | not ``uma_qs``   |
+----------------+----------+--------+--------+-------------+------------------+
| Equiformer     | yes      | yes    | yes    | via         | Equivariant      |
|                |          |        |        | readout     | graph attention; |
|                |          |        |        |             | higher cost;     |
|                |          |        |        |             | see parity tests |
+----------------+----------+--------+--------+-------------+------------------+
| EquiformerV2   | via      | via    | yes    | via         | SO(2) attention  |
|                | readout  | readout|        | readout     | + S2/gate FFN;   |
|                |          |        |        |             | higher ``lmax``  |
|                |          |        |        |             | with ``mmax``    |
+----------------+----------+--------+--------+-------------+------------------+
| EquFlashV2     | via      | via    | yes    | via         | Channelwise CG   |
|                | readout  | readout|        | readout     | conv + bilinear  |
|                |          |        |        |             | gate; scalar out |
+----------------+----------+--------+--------+-------------+------------------+
| Nequix         | via      | via    | yes    | via         | Separable NequIP |
|                | readout  | readout|        | readout     | + RMSNorm;       |
|                |          |        |        |             | scalar final     |
|                |          |        |        |             | layer            |
+----------------+----------+--------+--------+-------------+------------------+
| EQNorm         | via      | via    | yes    | via         | Dual-branch E(3) |
|                | readout  | readout|        | readout     | tensor branch +  |
|                |          |        |        |             | scalar latent    |
+----------------+----------+--------+--------+-------------+------------------+
| EquiformerV3   | via      | via    | yes    | via         | Merged LN +      |
|                | readout  | readout|        | readout     | SwiGLU-S² +      |
|                |          |        |        |             | smooth-cutoff    |
|                |          |        |        |             | attention        |
+----------------+----------+--------+--------+-------------+------------------+
| E2Former       | via      | via    | yes    | via         | Wigner-6j        |
|                | readout  | readout|        | readout     | equivariant      |
|                |          |        |        |             | attention (TP)   |
+----------------+----------+--------+--------+-------------+------------------+
| E2Former-V2    | via      | via    | yes    | via         | SO2/EAAS +       |
|                | readout  | readout|        | readout     | sparse Triton    |
|                |          |        |        |             | attention        |
+----------------+----------+--------+--------+-------------+------------------+
| E2Former-V3    | via      | via    | yes    | via         | Static roles,    |
| Standard/Flash | readout  | readout|        | readout     | sparse attention |
+----------------+----------+--------+--------+-------------+------------------+
| E2Former-LSR   | via      | via    | yes    | via         | Fragment         |
|                | readout  | readout|        | readout     | bipartite        |
|                |          |        |        |             | long-range MP    |
+----------------+----------+--------+--------+-------------+------------------+
| So3krates      | via      | via    | yes    | via         | Dual-stream      |
|                | readout  | readout|        | readout     | Euclidean        |
|                |          |        |        |             | transformer;     |
|                |          |        |        |             | SPHC ``χ``       |
+----------------+----------+--------+--------+-------------+------------------+
| TACE           | via      | via    | yes    | via         | ACE via CGTP /   |
|                | readout  | readout|        | readout     | Cartesian-3j     |
+----------------+----------+--------+--------+-------------+------------------+
| TECE           | via      | via    | yes    | via         | Edge Cluster     |
|                | readout  | readout|        | readout     | Expansion + RRA  |
+----------------+----------+--------+--------+-------------+------------------+
| DPA3           | via      | via    | yes    | via         | LiGS repflow:    |
|                | readout  | readout|        | readout     | node, edge, angle|
+----------------+----------+--------+--------+-------------+------------------+
| EFA            | via      | via    | yes    | via         | So3krates +      |
|                | readout  | readout|        | readout     | Euclidean Fast   |
|                |          |        |        |             | Attention        |
+----------------+----------+--------+--------+-------------+------------------+
| SO3LR+EFA      | via      | via    | yes    | via         | SO3LR stack +    |
|                | readout  | readout|        | readout     | EFA nonlocal     |
+----------------+----------+--------+--------+-------------+------------------+

HyFF
~~~~

Use :code:`architecture: hyff` for the short-range graph networks in
`Wang (2026), sections 2.3–2.4 <https://arxiv.org/abs/2612.07616>`_.
The default is Presto. The
`reference implementation <https://github.com/Tencent-Hunyuan/Hyra-results/tree/c418ac717723e5d85bbfc80aa9e24d126dfe947a/AI4Science/hyff>`_
supplies the block layouts and widths. Training and inference use Enerzyme and
PyTorch throughout. The :code:`HyFFRadial` layer shares a Gaussian grid
across blocks. Its grid ends at the largest layer cutoff. Flash and Pro
retain the short-distance smoothing, and Pro leaves the cosine window off.
The editable :download:`Presto pipeline <../../../enerzyme/config/recipe_hyff.yaml>`
exposes both interaction radii, tensor products and element experts.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.hyff import build_params

   params = build_params("mol-flash")
   params["atomic_numbers"] = [1, 6, 7, 8]
   model = build_model("hyff", build_params=params)

.. list-table:: Published network sizes. H is the scalar width, T the width per higher order and C the edge width.
   :header-rows: 1

   * - Preset
     - H / T / C
     - Layer radii (Å)
   * - presto
     - 32 / 16 / 8
     - 3.5, 4.5
   * - vivace
     - 64 / 32 / 8
     - 3.5, 3.5, 4.5
   * - moderato
     - 128 / 64 / 16
     - 3.5, 3.5, 6, 8
   * - andante
     - 256 / 128 / 32
     - 3.5, 3.5, 4.5, 6, 8
   * - largo
     - 672 / 336 / 84
     - 3.5, 3.5, 4.5, 6, 8
   * - mol-flash
     - 32 / 8 / 8
     - 2.6, 3, 3.2, 5
   * - mat-flash
     - 32 / 8 / 8
     - 3.5, 4, 4.5, 6
   * - mol-pro, mat-pro
     - 384 / 160 / 32
     - 6 in all six layers

For YAML, use :file:`enerzyme/config/hyff_layers_example.yaml` or serialize
the entire mapping returned by :code:`build_params(preset)`. The outer
:code:`cutoff_sr` must cover every layer. The example limits the expert bank
to four elements. Set :code:`atomic_numbers` to the training species to reduce
memory, especially for Largo. Preserve those species and their ordering when
reloading a checkpoint. Pro uses shared dense weights and takes no expert list.
Enerzymette reads the active entry under :code:`Modelhub.internal_FFs` from
the run's resolved :file:`config.yaml`. Keep the architecture, build parameters
and layer stack with the checkpoint.

:code:`AtomicStateEmbedding` supplies a trainable element table and graph
conditioning using total charge :code:`Q` and spin excess :code:`S`
(multiplicity minus one). Missing values default to zero. V1 uses the two
per-atom densities. Pro additionally uses the undivided totals scaled by 0.25.
Use both directed edges for each pair and supply Cartesian :code:`offsets`
for periodic images.

* V1 transports scalar, vector and symmetric traceless tensor channels.
  Andante and Largo add projector-based edge-frame mixing inside 3.5 Å.
  Largo allocates charge and spin by separate graph softmaxes after each block.
* Flash uses symmetric pair-conditioned radial filters, low-rank element
  experts and electronic attention. Its last two blocks reduce to scalar
  transport with a four-channel outer shell.
* Pro keeps orders up to :math:`\ell=5` and :math:`|m|\leq 2` in the bond
  frame. A shared Wigner rotation serves every block. The grid FFN evaluates
  both parities on 43 representatives of the 86-point Lebedev rule.
  Both material presets use a seventh-degree switch with three continuous
  derivatives.

The Core emits :code:`atom_feature` with shape :code:`(atoms, H, layers)`
for V1 and Pro. Flash exposes one final tap of shape :code:`(atoms, H + 50, 1)`
at the published chemical width, including chemistry and the last charge/spin
allocation. :code:`NormalizedEnergyReadout` normalizes the H scalar channels,
applies a separate two-layer SiLU network to each tap, and scales the sum by
the inverse square root of the tap count. :code:`EnergyReduce` and
:code:`Force` provide the total energy and its negative coordinate gradient.

The default stack starts from random weights. It uses a learned lookup in
place of the reference V1.5 factorized periodic-table embedding. Published
checkpoints, elemental references, separate pair energies, ZBL and long-range
charge, dipole and dispersion terms are outside this implementation. Configure
additional physics separately, for example :code:`AtomicAffine` and
:code:`StandardZBLRepulsionEnergy` before :code:`EnergyReduce`, in the units
of the training labels. See :ref:`hyff-performance` for inference and checks.

.. _xpainn-shift:

XPaiNN with optional XequiNet components
-----------------------------------------

The Enerzyme preset assembles the embedding, individual message and
update pairs, a scalar readout and the common force layer. See
:ref:`xpainn-install` for the required revision. To check a new model,
copy the :download:`named configuration <../../../enerzyme/config/xpainn_layers_example.yaml>`
and inspect its source and bound recipe.

.. code-block:: bash

   enerzyme examples xpainn_layers_example.yaml --output xpainn.yaml
   enerzyme certify xpainn.yaml --symmetry 'E(3)' --permutation --gradient-consistency --require-pass
   enerzyme certify xpainn.yaml --symmetry 'E(3)' --block-backend recipe --verify-rewrites --require-pass

**Existing checkpoints.** Omitting ``norm_smoothing`` preserves the historical
`XequiNet implementation <https://github.com/X1X1010/XequiNet/blob/23b902debc1d21b3443056d387df6b0674b26383/xequinet/nn/o3layer.py#L13-L39>`_.
It adds :math:`10^{-12}` to each magnetic component before taking its
length. That shift selects a direction. A small energy difference can
coexist with a large error in forces near a cancellation of two messages.
Run ``enerzyme certify xpainn`` to locate the first such length.

**New configurations.** The example sets ``norm_smoothing: 1.0e-5`` in
``Core.params``. This uses :math:`\sqrt{\|x\|^2+s^2}-s` for the gates
with :math:`s=10^{-5}`. With ``norm_type: layer`` the angular RMS also
uses squared lengths directly and adds :math:`10^{-5}` to their mean.
These two formulas follow the
`revised upstream normalization <https://github.com/X1X1010/XequiNet/blob/11959d61ae128fb51a3ccacb20271849aed34313/xequinet/nn/o3layer.py#L12-L44>`_.
The rest of the stack retains its historical API. The same parameter
keys load in either mode. Predictions can change substantially. Test
drift on representative structures before switching a trained model.

**Reproduce a cancellation.** From the source checkout, compare three
atoms H–O–H at :math:`(-1,0,0),(0,0,0),(1,0,0)` with their inversions.
The first command runs the historical upstream implementation directly.

.. code-block:: bash

   python scripts/audits/xpainn.py --norm-type layer --offsets 0
   python -m scripts.audits.xpainn --source native --norm-type layer --smoothing 1e-5 --offsets 0

With one untrained CPU float64 initialization (seed 71), the historical
inversion energy difference was :math:`5.55\times10^{-17}` and the largest
component of :math:`F(X)+F(-X)` was 1.128 in model units. With the smooth
lengths both differences vanished in that run. An oblique rotation gave
maximum component errors 0.220 and :math:`6.2\times10^{-13}` respectively.
These measurements describe one configuration. A real-arithmetic symmetry
derivation leaves numerical sensitivity near zero to be checked separately.
For the equations see :ref:`eq-ir-norm`.

Additional native architectures
---------------------------------

**DimeNet** (:code:`architecture: dimenet`) is a native port of Gasteiger et al. (ICLR 2020, arXiv:2003.03123) under :code:`enerzyme/models/dimenet/`, following `gasteigerjo/dimenet <https://github.com/gasteigerjo/dimenet>`_ (MIT) **original DimeNet** (bilinear spherical Fourier–Bessel interaction — **not** DimeNet++). Shared pieces: :code:`DimeNetEnvelope` in :code:`enerzyme/models/mp/basis/envelope.py`, :code:`BesselRBF` with :code:`flavor: dimenet` (trainable frequencies × ``u(x)/x``), and :code:`HierachicalReadout` with :code:`head_type: mlp` for the paper output MLPs. The Core owns embedding-block messages, directional MP, SBF, and RBF-gated atom scatter; it emits hierarchical :code:`atom_feature` ``(N, F, num_blocks+1)``. Default stacks use :code:`HierachicalReadout` + :code:`EnergyReduce` + :code:`Force`. Angles use the paper / DimeNet++ convention at atom ``j`` (not the official TF pretrained bug at atom ``i``). Example: :code:`enerzyme/config/dimenet_layers_example.yaml`. Tests: :code:`test/model_ops/test_dimenet_ops.py`, :code:`test/models/test_dimenet_core.py`, :code:`test/parity/test_dimenet_parity_ops.py` (PyG original DimeNet). Enerzymette only needs :code:`architecture: dimenet` plus a resolved :code:`config.yaml`.

**DimeNet++** (:code:`architecture: dimenet++` or :code:`dimenetpp`) is the fast variant from the same repository (arXiv:2011.14115). It reuses the DimeNet triplets, spherical basis, embedding block, residual layers, Bessel flavor, and :code:`HierachicalReadout`. The Core replaces the bilinear tensor with Hadamard products plus a down/up bottleneck (:code:`int_emb_size`, :code:`basis_emb_size`) and a bias-free projection to :code:`out_emb_size`, so :code:`atom_feature` is ``(N, out_emb_size, num_blocks+1)`` and the readout MLP runs at that width (:code:`num_hidden_layers: 3` matches the paper output block after the projection). Defaults follow ``config_pp.yaml`` (4 blocks, emb 128, out 256, int 64, basis 8, 7 spherical, 6 radial, cutoff 5). The radial filter and Swish down-projection run on every edge (so the gathered source message still sees ``d_kj``); the spherical basis is applied after the triplet gather. Example: :code:`enerzyme/config/dimenetpp_layers_example.yaml`. Tests: :code:`test/models/test_dimenetpp_core.py`, :code:`test/parity/test_dimenetpp_parity_ops.py`. Enerzymette only needs :code:`architecture: dimenet++` in the resolved :code:`config.yaml`.

**M3GNet** (:code:`architecture: m3gnet`) is an implementation of Chen and Ong (Nat. Comput. Sci. 2022, `doi:10.1038/s43588-022-00349-3 <https://doi.org/10.1038/s43588-022-00349-3>`_) under :code:`enerzyme/models/m3gnet/`, following the update rules in `materialyzeai/matgl <https://github.com/materialyzeai/matgl>`_ (BSD). matgl is not imported, and its checkpoints do not load. The Core is the three-body bond update plus the gated graph convolution. It reads :code:`RandomAtomEmbedding` and :code:`SphericalBesselRBF` (``j_l(z_{ln} r / c)`` with the ``c^{-3/2}`` normalizer, no envelope on the basis; ``l = 0`` is the usual ``sqrt(2/c) sin(nπr/c) / r``). Triplets are two edges that share the receiver, including distinct periodic images of one neighbor. :code:`threebody_cutoff` (default 4 Å) is a polynomial envelope of order 3 inside the Core. The neighbor list stays at :code:`cutoff_sr` (default 5 Å) and must be at least that long. Each block adds a bias-free gated map of ``Y_l^0`` onto the bond, then a gated MLP of ``(v_i, v_j, e_ij)`` weighted by a bias-free linear map of the radial basis. Messages accumulate on the receiver. The latent is the final :code:`atom_feature` ``(N, F)`` with ``feature_irreps = "{F}x0e"``. The potential head is :code:`SimpleReadout` with :code:`head_type: gated` (sigmoid gate, no activation on the last value; hidden width follows Core :code:`units`). Then :code:`EnergyReduce` and :code:`Force`. An isolated atom keeps its species embedding, so that head is a learned elemental baseline. :code:`AtomicAffine` can add another reference. Global state, the azimuthal angle ``φ``, and the smooth Bessel option are not part of this potential. :class:`~enerzyme.models.mp.nn.mlp.GatedMLP` is shared. Example: :code:`enerzyme/config/m3gnet_layers_example.yaml`. Tests: :code:`test/model_ops/test_m3gnet_ops.py`, :code:`test/models/test_m3gnet_core.py`. Enerzymette only needs :code:`architecture: m3gnet` plus a resolved :code:`config.yaml`.

**MatterSim** (:code:`architecture: mattersim`, also :code:`m3gnet-graphormer` and :code:`m3gnet_graphormer`) is Yang et al. (arXiv:2405.04967) under :code:`enerzyme/models/mattersim/`. The public `microsoft/mattersim <https://github.com/microsoft/mattersim>`_ package releases the M3GNet potential used for zero-shot simulation. Its Graphormer branches raise ``NotImplementedError``, and the v1 checkpoints do not load here. This preset shares the M3GNet triplet updates and adds the structural encoder from supplementary section S1.3. Pre-core layers are :code:`SphericalBesselRBF`, :code:`GaussianRBF` (``flavor: SchNet``, ``apply_cutoff_fn: false``), and :code:`RandomAtomEmbedding`. The Core renames the Gaussian field to ``graphormer_rbf``. Centrality adds :code:`Σ_j Linear(m_ij Φ_ij)` to the receiver. Each attention block adds :code:`Linear(Φ_ij)` to the logits and multiplies the softmax weights by the order-3 polynomial mask. ``idx_j`` is the in-cell atom, so a periodic image reuses that atom's key and value. ``attention_cutoff`` cannot exceed ``cutoff_sr``. ``num_attn_layers: 0`` and ``use_centrality: false`` reproduces M3GNet. The latent is flat :code:`atom_feature`. Energy uses :code:`SimpleReadout` (``head_type: gated``) → :code:`EnergyReduce` → :code:`Force`. The paper's GeoMFormer direct-force decoder and lattice stress head are separate from this conservative potential. The checked-in widths are a small stack (2 attention layers, 4 heads, 16 Gaussians). The published encoder (24 layers, 32 heads, hidden 768, 128 Gaussians, 20 Å neighbor list, 5 Å mask) is the same Core. Example: :code:`enerzyme/config/mattersim_layers_example.yaml`. Tests: :code:`test/model_ops/test_mattersim_ops.py`, :code:`test/models/test_mattersim_core.py`. Enerzymette only needs :code:`architecture: mattersim` plus a resolved :code:`config.yaml`.

For the released M3GNet MP and MatterSim v1.0.0 1M and 5M layouts, use
the :doc:`release configurations <recipe_public_variants>`. They keep the
smooth pair and spherical three-body expansions in separate layers. The
same guide describes the EquFlashV2 OAM configuration and conversion of
the public GGNN weights.

**CHGNet** (:code:`architecture: chgnet`) is Deng et al. (Nat. Mach. Intell. 2023, `doi:10.1038/s42256-023-00716-3 <https://doi.org/10.1038/s42256-023-00716-3>`_) under :code:`enerzyme/models/chgnet/`. The message passing follows `CederGroupHub/chgnet <https://github.com/CederGroupHub/chgnet>`_. That package is not imported, and its checkpoints do not load. The Core reads :code:`RandomAtomEmbedding` and two :code:`BesselRBF` layers with ``flavor: gemnet`` (``u_p(r) · √(2/c) · sin(nπr/c) / r``). One basis uses the atom-graph cutoff (default 5 Å). The other uses ``bond_cutoff`` (default 3 Å); the Core renames its field to ``rbf_bg``. Directed edges must come in reverse pairs, including the opposite periodic image. They share one bond state. Angles are the M3GNet receiver triplets inside ``bond_cutoff``, with the reference rule that an edge exactly at the cutoff can be updated and cannot be the other leg. The Fourier expansion of the angle (sine channels, then cosine) is inside the Core. Each block is a gated message on atoms, then bonds, then angles. The gated MLP is the shared :class:`~enerzyme.models.mp.nn.mlp.GatedMLP` with ``norm: layer`` before the final SiLU and sigmoid. The last block updates atoms only. ``atom_feature_charge`` is the state before that update. ``atom_feature`` is the state after it and after the readout layer norm. Both are ``(N, F)`` with ``feature_irreps = "{F}x0e"``. :code:`AbsoluteLinearReadout` maps the charge latent to the nonnegative magnitude :code:`Ma`. :code:`SimpleReadout` (``head_type: mlp``, two SiLU hidden layers) maps the final latent to site energies. Then :code:`EnergyReduce` and :code:`Force`. The energy is extensive. The paper's per-atom energy target is a data normalization, applied after the force derivative in the reference code. Stress with respect to lattice strain is not a layer here. Elemental references belong in the atomic-energy transform or :code:`AtomicAffine`. The checked-in widths are the paper's (9 radial, 9 angular, envelope order 5). CHGNet 0.3.0 is the same Core with a 6 Å atom graph, 31 radial functions, 31 angular functions, and envelope order 8. Set ``gmlp_norm: null`` and ``readout_norm: null`` to drop the reference layer norms. Example: :code:`enerzyme/config/chgnet_layers_example.yaml`. Tests: :code:`test/model_ops/test_chgnet_ops.py`, :code:`test/models/test_chgnet_core.py`. Enerzymette only needs :code:`architecture: chgnet` plus a resolved :code:`config.yaml`.

**ALIGNN** (:code:`architecture: alignn`) is Choudhary and DeCost (npj Comput. Mater. 2021, `doi:10.1038/s41524-021-00650-1 <https://doi.org/10.1038/s41524-021-00650-1>`_) under :code:`enerzyme/models/alignn/`. The update follows `usnistgov/alignn <https://github.com/usnistgov/alignn>`_, including the atomwise force field. That package is not imported, and its checkpoints do not load. The distance expansion is :code:`GaussianRBF` with ``flavor: alignn``: ``exp(-(r-μ)² / Δ)``, ``Δ = cutoff / (num_rbf - 1)``, no envelope. That is not the SchNet width ``1/(2Δ²)``. The angle expansion uses the same Gaussian on the cosine in ``[-1, 1]`` and stays inside the Core, because the angles are edges of the directed line graph. That line graph is a head-to-tail path ``a -> b -> c``. It is not the receiver-triplet graph used by M3GNet, CHGNet, and DPA3. ``idx_i`` is the destination and ``idx_j`` is the source. ``backtracking`` keeps a bond paired with its reverse, which is the released default; the cosine of that pair is ``+1``. The convolution is the released edge-gated layer: the gate is a sigmoid of the edge message, normalized per feature channel. A destination with one incoming edge drops that edge feature, because the gate cancels. ``update_order: code`` runs the atom graph before the line graph inside each ALIGNN layer, so that layer's atom state does not yet contain the angle. A following gated convolution reads the updated bond when it is one of several incoming edges. ``update_order: paper`` follows equations (7) and (8) and runs the line graph first. Equal initial bond features make that first line-graph update independent of the angle; the next layer carries it after the atom graph has split the bonds. The default stack is ALIGNN-FF: 2 ALIGNN layers, 2 gated convolutions, width 64, 80 bond Gaussians, 40 angle Gaussians, LayerNorm, cutoff 8 Å. ``PUBLISHED_PROPERTY_CORE_PARAMS`` is the 2021 property model (4 + 4 layers, hidden 256, batch norm). The species table is :code:`RandomAtomEmbedding`, not the CGCNN elemental vector and not the raw atomic number. The Core still applies the released Linear-Norm-SiLU on that vector and on the bond and angle bases. :code:`SimpleReadout` with ``head_type: dense`` is one linear map. Summing it is the released average-pool times the atom count, including the bias. Then :code:`EnergyReduce` and :code:`Force`. ``multiply_envelope`` multiplies only the initial bond embedding by :func:`enerzyme.models.cutoff.polynomial_envelope`. Later messages are not forced to zero at the cutoff. The reference short-bond hinge is not in the stack; a pair wall is :code:`ZBLRepulsionEnergy` or :code:`ScreenedZBLRepulsionEnergy`. The latent is ``atom_feature`` ``(N, F)`` with ``feature_irreps = "{F}x0e"``. Example: :code:`enerzyme/config/alignn_layers_example.yaml`. Tests: :code:`test/model_ops/test_alignn_ops.py`, :code:`test/models/test_alignn_core.py`. Enerzymette only needs :code:`architecture: alignn` plus a resolved :code:`config.yaml`.

**SpinConv** (:code:`architecture: spinconv`) is Shuaibi et al. (arXiv:2106.09575) under :code:`enerzyme/models/spinconv/`. The grid convolution follows `facebookresearch/fairchem <https://github.com/facebookresearch/fairchem/blob/ocp2.0/ocpmodels/models/spinconv.py>`__ on branch ``ocp2.0``. That file is not imported, and its checkpoints do not load. The distance expansion is :code:`GaussianRBF` with ``flavor: spinconv``: ``exp(-½ (r-μ)² / σ²)``, ``σ = basis_width_scalar · Δ``, ``Δ = cutoff / (num_rbf - 1)``, no envelope. The OC20 config sets ``basis_width_scalar`` to 3. With distance scaling enabled, :code:`PairGaussianRBF` applies the ordered species-pair transform before the expansion in the embedding stack. The species table is one :code:`RandomAtomEmbedding`. Each mixture block learns its own source and target maps of that vector. The released model stores a separate table in every block. ``idx_i`` is the destination and ``idx_j`` is the source. The sphere is centered on the source. Local ``+x`` is the unit ``vij``, from the destination toward the source. Incoming messages at the source are bilinearly splatted onto a latitude–longitude grid. A circular convolution whose kernel spans the longitude axis, SiLU, and average pooling remove the roll around the bond. GroupNorm uses ``hidden_channels / group_channels`` groups. The first update replaces the distance initialization; later updates add. ``residual_first: true`` adds the first update as well. ``scale_distances`` applies a learned gain and offset for each species pair and evaluates the same Gaussian again. The gain starts at 1. Scattered messages are divided by ``max_num_neighbors / 2 + 1``. A pair is kept when either direction is among the closest ``max_num_neighbors`` at its destination. The latent is ``atom_feature`` ``(N, mid_hidden_channels)`` with ``feature_irreps = "{D}x0e"``, the mixed node state before the energy block's last linear. :code:`SimpleReadout` (``head_type: dense``) is that linear. Then :code:`EnergyReduce` and :code:`Force`. By default, bilinear weights are constants in the backward pass. The bond partner lies on the pole, where ``asin`` and ``atan2`` have no finite derivative, and the released code drops that Jacobian when ``force_estimator`` is ``grad``. Positions still enter the force through the distances and the message values. The force-centric head, which paints three axis-aligned spheres and averages random rotations, is not in this stack. An isolated atom keeps a species-dependent latent and has zero force. The checked-in widths are the OC20 config: 3 updates, hidden 32, mid 256, 512 Gaussians, a 16×12 grid, 40 neighbors, 6 Å. The energy-centric paper grid is 12×8. A degree-1 destination, or a destination whose edges all sit at the cutoff, has no second axis. The normal is then the cross product of the bond with a lab axis, and the frame stays a rotation. A non-degenerate second axis still rotates with the molecule; the released lab-frame ``1e-4`` nudge is not added. Example: :code:`enerzyme/config/spinconv_layers_example.yaml`. Tests: :code:`test/model_ops/test_spinconv_ops.py`, :code:`test/models/test_spinconv_core.py`. Enerzymette only needs :code:`architecture: spinconv` plus a resolved :code:`config.yaml`.

**GemNet** (:code:`architecture: gemnet`, :code:`gemnet-t`, or :code:`gemnett` for GemNet-T; :code:`gemnet-q` or :code:`gemnetq` for GemNet-Q) is an original implementation of Gasteiger, Becker, and Günnemann (NeurIPS 2021, arXiv:2106.08903) under :code:`enerzyme/models/gemnet/`. `TUM-DAML/gemnet_pytorch <https://github.com/TUM-DAML/gemnet_pytorch>`_ is Hippocratic License 2.0 and is not vendored; its checkpoints do not load. The Core is the directional interaction stack. It reads :code:`RandomAtomEmbedding` and :code:`BesselRBF` with :code:`flavor: gemnet` (``u_p(r) · √(2/c) · sin(nπr/c) / r``, envelope order ``envelope_exponent``, default 5). That basis is separate from the DimeNet flavor, which uses ``p = exponent + 1`` and ``u(x)/x``. ``basis_cutoff`` is the envelope cutoff and must equal Core :code:`emb_cutoff`. The neighbor list may be longer than that cutoff. Spherical Bessel zeros and the zonal harmonic :math:`Y_l^0` are shared with DimeNet; the triplet graph is not, because a GemNet triplet is two edges that meet at the receiver. GemNet-T (:code:`triplets_only: true`, the default for bare :code:`gemnet`) uses one cutoff. Messages live on edges shorter than :code:`emb_cutoff`. Each block updates an edge from those triplets, adds the symmetric reverse-edge message, and scatters an RBF-gated residual onto the receiver. The atom state inside the block is not the energy latent. The latent is the per-block message scatter, hierarchical :code:`atom_feature` ``(N, F, num_blocks+1)``. GemNet-Q (:code:`triplets_only: false`) adds dihedral quadruplets. :code:`cutoff_sr` and :code:`int_cutoff` cover the central bond (paper default 10 Å). :code:`emb_cutoff` and :code:`basis_cutoff` stay at 5 Å. :code:`int_cutoff` must sit between :code:`emb_cutoff` and :code:`cutoff_sr`. A quadruplet uses four distinct atoms. Angles, including the dihedral, are unsigned and lie in :math:`[0, π]`. Forces are conservative :code:`Fa = -∇E` from the shared :code:`Force` layer. Direct-force GemNet-dT and GemNet-dQ are not implemented. The default head is bias-free :code:`HierachicalReadout` (:code:`head_type: dense`). An isolated atom has zero network energy; elemental references belong in :code:`AtomicAffine`. Variance scales stay at 1. Real spherical harmonics use the standard :math:`l^2 + (m + l)` channel order, which is not the upstream order. Examples: :code:`enerzyme/config/gemnet_layers_example.yaml`, :code:`gemnetq_layers_example.yaml`. Tests: :code:`test/model_ops/test_gemnet_ops.py`, :code:`test/models/test_gemnet_core.py`. Enerzymette only needs :code:`architecture: gemnet-t` or :code:`architecture: gemnet-q` in the resolved :code:`config.yaml`.

**GemNet-OC** (:code:`architecture: gemnet-oc`, :code:`gemnetoc`, or :code:`gemnet_oc`) is Gasteiger et al. (TMLR 2022, arXiv:2204.02782) under the same :code:`enerzyme/models/gemnet/` package (:code:`stages_oc.py`, :code:`oc.py`). The interaction rules follow `facebookresearch/fairchem <https://github.com/facebookresearch/fairchem/tree/ocp2.0/ocpmodels/models>`__ on branch ``ocp2.0``. That package is not imported, and its checkpoints do not load. The Core reuses GemNet's dense maps, residuals, triplet and quadruplet blocks, and scatter bilinear. The radial basis is :code:`GaussianRBF` with ``flavor: gemnet-oc``: centers on the scaled distance ``r / cutoff``, SchNet width on ``[0, 1]``, and :func:`enerzyme.models.cutoff.polynomial_envelope` of order ``envelope_exponent`` (default 5) inside the expansion. ``apply_cutoff_fn`` is false. Capped graphs reuse rows of the expansion at ``cutoff_sr``. A shorter cutoff rescales the distance through :meth:`~enerzyme.models.layers.rbf.GaussianRBFLayer.expansion`. The species table is one :code:`RandomAtomEmbedding`. ``idx_i`` is the receiver and ``idx_j`` is the sender. The neighbor list is ``cutoff_sr``. Inside it, four graphs are capped by a strict cutoff and a closest-neighbor limit: embedding edges (``cutoff``, ``max_neighbors``), quadruplet central bonds (``cutoff_qint``, ``max_neighbors_qint``), atom–edge edges (``cutoff_aeaint``, ``max_neighbors_aeaint``), and atom–atom edges (``cutoff_aint``, ``max_neighbors_aint``). ``cutoff_aint`` cannot exceed ``cutoff_sr``. The other three cannot exceed ``cutoff_aint``. Only the embedding edges are symmetrized, and only after the cap: the canonical half has the smaller sender index, a periodic self-image is canonical when the first nonzero component of ``vij`` is negative, and a one-way edge in the other half is dropped. Edge–edge triplets keep a second periodic image of the same neighbor. Quadruplets do too (``images=True``). GemNet-Q still drops a repeated atom index. The quadruplet spherical basis is the outer product of two zonal harmonics, channel ``l_cab * L + l_dihedral``, not GemNet-Q's real ``Y_l^m``. Dihedrals stay in :math:`[0, π]`. Edge messages are scaled by ``1/√(2 + quad + atom_edge)`` and atom messages by ``1/√(1 + edge_atom + atom_interaction)``, then each residual and skip by ``1/√2``. The latent is hierarchical :code:`atom_feature` ``(N, F, num_blocks+1)`` with ``feature_irreps = "{F}x0e"``. With ``num_output_afteratom >= 1`` the output block residual-adds the atom state, so an isolated atom is species-dependent and still has zero force. The default head is bias-free :code:`HierachicalReadout` (``head_type: dense``) → :code:`EnergyReduce` → :code:`Force` (``Fa = -∇E``). The published direct-force head and the OC20 tag filter ``qint_tags: [1, 2]`` are not in this stack: every atom can enter a quadruplet. Variance scales stay at 1. The edge embedding concatenates receiver, then sender, then the raw Gaussian. The checked-in widths are the OC20 base config (4 blocks, edge width 512, 128 Gaussians, 12 Å, 30 / 8 / 20 / 1000 neighbors). Example: :code:`enerzyme/config/gemnet_oc_layers_example.yaml`. Tests: :code:`test/model_ops/test_gemnet_oc_ops.py`, :code:`test/models/test_gemnet_oc_core.py`. Enerzymette only needs :code:`architecture: gemnet-oc` in the resolved :code:`config.yaml`.

**PaiNN** (:code:`architecture: painn`) is a native port of Schütt, Unke, and Gastegger (ICML 2021, arXiv:2102.03150) under :code:`enerzyme/models/painn/`, adapted from `atomistic-machine-learning/schnetpack <https://github.com/atomistic-machine-learning/schnetpack>`_ 2.0.4 (MIT). The Core is the equivariant message/update stack only. It reads :code:`RandomAtomEmbedding` and :code:`BesselRBF` with :code:`flavor: painn` (``sin(nπr/c) / r``, cutoff left on the filter) and emits :code:`atom_feature` ``[N, F]`` plus channel-last Cartesian :code:`atom_vector_feature` ``[N, 3, F]``. This vector layout is separate from :code:`atom_sphere_feature`. The scalar energy head is the shared :code:`SimpleReadout` (:code:`head_type: two_layer`, :code:`pyramidal: true`, exact SiLU). Dipoles and polarizabilities use the shared Cartesian heads :code:`EquivariantDipole` and :code:`EquivariantPolarizability` in :code:`enerzyme/models/layers/tensorial.py` (gated blocks in :code:`enerzyme/models/mp/nn/gate.py`). Those heads are reusable by any later Core with the same latent pair. The optional :code:`xpainn` preset runs :code:`XPaiNNEmbedding` on XequiNet's original directed edge list, with the supplied periodic shifts. The gradient stack uses the common :code:`Force` layer so differentiation includes this embedding. Examples: :code:`enerzyme/config/painn_layers_example.yaml`, :code:`painn_spectra_layers_example.yaml`. Tests: :code:`test/models/test_painn_core.py`, :code:`test/parity/test_painn_parity_ops.py`. Enerzymette only needs :code:`architecture: painn` plus a resolved :code:`config.yaml`.

**ET** (:code:`architecture: et`, also :code:`torchmd-et`, :code:`torchmd_et`, and :code:`equivariant-transformer`) is Thölke and De Fabritiis (ICLR 2022, arXiv:2202.02541) under :code:`enerzyme/models/et/`. The attention rules follow the pure PyTorch path in `torchmd/torchmd-net <https://github.com/torchmd/torchmd-net>`_ (MIT), ``torchmdnet.models.torchmd_et``. That package is not imported, Warp neighbor kernels are not used, and its checkpoints do not load. The Core reads :code:`RandomAtomEmbedding` and :code:`ExpNormalSmearing` (cosine window included, ``α = 5 / cutoff``). It does not own that species table or the energy MLP. A second species table lives in the neighbor embedding because the paper assigns every element two vectors; that table reuses :class:`~enerzyme.models.layers.atom_embedding.RandomAtomEmbedding`. Self pairs are dropped there and kept in the attention. The default range layer adds missing on-site pairs at ``r = 0`` before the radial expansion. ``idx_i`` is the receiver and ``vij = R_j - R_i``. The neighbor list must contain both directions; TorchMD-Net's ``max_num_neighbors`` cap is not applied. Attention is SiLU of the distance-filtered query-key product, summed onto the receiver. It is not a softmax and it is not divided by ``sqrt(head_dim)``. ``distance_influence: both`` filters keys and values. ``keys``, ``values``, and ``none`` drop one or both filters. ``vector_cutoff: true`` multiplies the value tensor by the cosine window, which is what ``examples/ET-MD17.yaml`` and ``ET-QM9.yaml`` train. ``vector_cutoff: false`` is the 2022 paper: only the attention score is windowed, and the value bias stays active at the cutoff. The basis already contains a cosine window, and :code:`cutoff_values_sr` is that second window. ``cutoff_fn: cosine`` with the same ``cutoff_sr`` matches it. Each block is a pre-norm residual. The final LayerNorm is on the scalar state only. The Core emits ``atom_feature`` ``[N, F]`` (``feature_irreps = "{F}x0e"``) and Cartesian ``atom_vector_feature`` ``[N, 3, F]``, the same pair PaiNN emits, so :code:`EquivariantDipole` and :code:`EquivariantPolarizability` apply. Energy uses :code:`SimpleReadout` (``head_type: two_layer``, ``pyramidal: true``, exact SiLU) → :code:`EnergyReduce` → :code:`Force`. That head is TorchMD-Net's scalar MLP ``F → F/2 → 1``. The checked-in widths are the MD17 example (6 layers, 8 heads, 128 channels, 32 basis functions, 5 Å, ``trainable: false``). QM9 is :code:`PUBLISHED_QM9_CORE_PARAMS` (8 layers, 256 channels, 64 basis functions, 5 Å). An isolated atom keeps a species-dependent scalar and a zero vector. Example: :code:`enerzyme/config/et_layers_example.yaml`. Tests: :code:`test/model_ops/test_et_ops.py`, :code:`test/models/test_et_core.py`. Enerzymette only needs :code:`architecture: et` plus a resolved :code:`config.yaml`.

**ViSNet** (:code:`architecture: visnet`, also :code:`vis-net` and :code:`vis_net`) is Wang et al. (Nat. Commun. 2024, `doi:10.1038/s41467-023-43720-2 <https://doi.org/10.1038/s41467-023-43720-2>`_) under :code:`enerzyme/models/visnet/`. The message passing follows `microsoft/AI2BMD <https://github.com/microsoft/AI2BMD/tree/ViSNet>`_ branch ``ViSNet``, ``visnet/models/visnet_block.py`` (MIT). That package is not imported, and its checkpoints do not load. The Core extends the Equivariant Transformer. It reads :code:`RandomAtomEmbedding` and :code:`ExpNormalSmearing` (cosine window included, ``α = 5 / cutoff``). The second species table is :class:`~enerzyme.models.et.interaction.ETNeighborEmbedding`. Self pairs are dropped there and kept in the edge embedding and the attention. The default range layer adds missing on-site pairs at ``r = 0`` before the radial expansion. ``idx_i`` is the receiver and ``vij = R_j - R_i``. The reference ``max_num_neighbors: 32`` cap is not applied. Attention is SiLU of the query-key product filtered by the edge state, times the cosine window on the score. It is not a softmax and it is not divided by ``sqrt(head_dim)``. The edge state starts as ``(h_i + h_j) Linear(rbf)``. Every layer except the last adds a residual from the inner product of vector rejections at the two endpoints. ``vertex_type: edge`` adds a second rejection inner product of the receiver only; that is the reference bond-angle term, and both maps are of the receiver. ``vertex_type: node`` scatters that receiver term into the scalar update. The published configs write ``vertex_type: None``, which selects ``none``. ``lmax: 2`` expands the unit ``vij`` with :func:`enerzyme.models.mp.basis.angular.polynomial_spherical_harmonics`, the same prefix as ViSNet's ``Sphere``. Inside the block the vector has 8 channels. The Core emits Cartesian ``atom_vector_feature`` ``[N, 3, F]`` (the ``l = 1`` slice, ``vector_feature_layout = cartesian_n3f``) and ``atom_l2_feature`` ``[N, 5, F]``. :code:`EquivariantDipole` and :code:`EquivariantPolarizability` therefore apply at ``lmax: 2``. ``lmax: 1`` keeps only the Cartesian vector. :func:`enerzyme.models.mp.ops.rejection.vector_rejection` is the projection Geodite already used. The scalar energy head is :code:`SimpleReadout` (``head_type: two_layer``, ``pyramidal: true``, exact SiLU), matching the reference ``Scalar`` output rather than the gated equivariant scalar. Then :code:`EnergyReduce` and :code:`Force`. The checked-in widths are the MD17 config (9 layers, 8 heads, 256 channels, 32 basis functions, 5 Å, ``lmax: 2``, ``vecnorm_type: none``). QM9 is :code:`PUBLISHED_QM9_CORE_PARAMS` (512 channels, 64 basis functions, ``vecnorm_type: max_min``). An isolated atom keeps a species-dependent scalar and a zero vector. Example: :code:`enerzyme/config/visnet_layers_example.yaml`. Tests: :code:`test/model_ops/test_visnet_ops.py`, :code:`test/models/test_visnet_core.py`. Enerzymette only needs :code:`architecture: visnet` plus a resolved :code:`config.yaml`.

**PENNe** (:code:`penne`) implements the Physics-Enhanced Neural Network in
`Dick et al. (2026) <https://arxiv.org/abs/2612.04288>`_, Table S1.
The model uses 64 scalar features, eight vector channels and separate H and
heavy-atom message networks. Three 6 Å passes and a final 4 Å pass update
the atom features and transfer charge. :code:`PENNeRadial` expands nuclear
distances once per distinct cutoff. The virtual-site separations depend on
the current vector state, so the interactions recompute them. For large
graphs the nuclear expansion can also run in tiles to respect the edge
memory limit. Four virtual sites per atom represent
the resulting charge distribution. The default energy includes local and
learned many-body dispersion terms, diffuse Coulomb, self-consistent Drude
polarization and softened pair dispersion. Set :code:`polarization: false`
on :code:`DrudeEnergy` for PENNe-nonpol. Train each variant separately.
The :download:`two-step example <../../../enerzyme/config/recipe_penne.yaml>`
illustrates a smaller network with the same physical layers. See
:doc:`recipe` for the controls on virtual-site updates and force fitting.

Start with :code:`enerzyme/config/penne_layers_example.yaml` or
:code:`build_model("penne")`. The model starts with random weights. Published
accuracy, throughput and pretrained parameters are outside this preset.
Use Å, kcal/mol and elementary charges. See :ref:`penne-stack` for resonant
charge inputs, neighbor coverage and the periodic mesh.

**ViSNet-PIMA** (:code:`visnet_pima`, alias :code:`visnet-pima`) implements
`Cui et al. (2026) <https://doi.org/10.1038/s42256-026-01367-w>`_ using the
`AI2BMD reference code <https://github.com/WangGroup-AI/AI2BMD/tree/6ce79abfdf8747e674012822a0288966119bb8ff/code>`_.
Six local ViSNet layers build atomic scalars and Cartesian vectors. Three
polarization steps update dipoles, and a final pair contraction updates the
scalars. The default follows AIMD-Chig for the local network (128 channels,
8 heads, 32 exponential-normal functions, 5 Å) and uses the paper's example
15 Å field radius. The released Chignolin and MD22 code uses 100 Å.
Set :code:`pima_charge_charge: true` for the AI²BMD training variant, which
uses 30 Å upstream. This variant adds fixed latent charges to the field and
uses the relaxed dipoles in the scalar contraction. Its vector output keeps
the initial projected dipoles. The dipole-only variant returns relaxed
dipoles. Latent charges are internal features and do not produce :code:`Qa`.

The nonlocal graph includes local pairs. Supply both directions up to the
larger cutoff, with Cartesian image offsets for periodic systems. Enerzyme
uses all supplied neighbors within each radius without upstream neighbor
caps. PIMA uses a hard radius, so a pair crossing it can cause an energy
jump. For isolated molecules a radius beyond the molecular diameter avoids
this issue. Periodic sums are finite and depend on the supplied images.
The preset uses native Enerzyme checkpoints. Protein fragmentation,
pretraining and the AI²BMD simulation pipeline are separate workflows.
See :code:`enerzyme/config/visnet_pima_layers_example.yaml`.

**FreeCG** (:code:`architecture: freecg`, also :code:`free-cg` and :code:`free_cg`) is Shao, Geng, Wang, and Cui (arXiv:2407.02263) under :code:`enerzyme/models/freecg/`. The :func:`~enerzyme.models.presets.cartesian_vector.freecg` and :func:`~enerzyme.models.presets.cartesian_vector.visnet` presets share the short-range embedding. The message passing follows `ShihaoShao-GH/FreeCG <https://github.com/ShihaoShao-GH/FreeCG>`_ ``freecg/models/freecg_block.py`` (MIT) where it matches the paper, and the paper where the repository disagrees. That package is not imported, and its checkpoints do not load. The species embedding, the exponential-normal basis, the cosine window, and the scalar head stay outside the Core. The neighbor embedding and the edge state are ViSNet's. ``lmax`` is 2. Attention still uses SiLU of the edge-filtered query-key product, times the cosine window. ``attention_enhancer: linear`` adds the released projection of the sender–bond contraction. ``max`` is Eq. 8, the maximum over channels. ``none`` is ViSNet's score. The vector residual is :class:`~enerzyme.models.freecg.cg.GroupSparseCG`: the aggregated abstract edge and ``o1 · Linear(E)`` are split into ``num_groups`` contiguous groups, each group runs the four parity-allowed paths ``1o ⊗ 1o → 2e``, ``1o ⊗ 2e → 1o``, ``2e ⊗ 1o → 1o``, and ``2e ⊗ 2e → 2e`` with its own weights, and the channels roll forward by ``shuffle_scale * F / G``. ``shuffle_scale: 1.5`` is Table 5's 1.5-group shuffle. The released file rolls the other way by ``1.5 * num_groups`` channels; this stack follows the paper. Table 7 uses 8 groups. The repository yaml uses 32. :class:`~enerzyme.models.freecg.cg.GroupSparseCG` is the piece another attention model can call on a permutation-invariant ``[N, 8, F]`` pair. QuinNet is not modified. The Core emits the same ``atom_feature``, Cartesian ``atom_vector_feature``, and ``atom_l2_feature`` as ViSNet at ``lmax`` 2, so :code:`EquivariantDipole` and :code:`EquivariantPolarizability` apply. Energy uses :code:`SimpleReadout` (``head_type: two_layer``, ``pyramidal: true``, exact SiLU) → :code:`EnergyReduce` → :code:`Force`. The reference equivariant scalar head stays out of the Core. Widths are :code:`PUBLISHED_MD17_CORE_PARAMS` (9 layers, 8 heads, 256 channels, 8 groups, 5 Å). QM9 is :code:`PUBLISHED_QM9_CORE_PARAMS` (512 channels, 64 radial functions, ``vecnorm_type: max_min``). Example: :code:`enerzyme/config/freecg_layers_example.yaml`. Tests: :code:`test/model_ops/test_freecg_ops.py`, :code:`test/models/test_freecg_core.py`. Enerzymette only needs :code:`architecture: freecg` plus a resolved :code:`config.yaml`.

**QuinNet** (:code:`architecture: quinnet`, also :code:`quin-net` and :code:`quin_net`) is Wang et al. (NeurIPS 2023) under :code:`enerzyme/models/quinnet/`. The interaction follows `Zun-Wang/QuinNet <https://github.com/Zun-Wang/QuinNet>`_, ``src/models/quinnet.py`` (MIT). That package is not imported, and its checkpoints do not load. The Core extends the Equivariant Transformer with the same edge state ViSNet uses. It reads :code:`RandomAtomEmbedding` and :code:`ExpNormalSmearing` (cosine window included, ``α = 5 / cutoff``, ``trainable: false``). The second species table is :class:`~enerzyme.models.et.interaction.ETNeighborEmbedding`. The edge map is :class:`~enerzyme.models.visnet.interaction.EdgeEmbedding`, ``(h_i + h_j) Linear(rbf)``. Self pairs are dropped in the neighbor embedding and kept in the edge state and the attention. The default range layer adds missing on-site pairs at ``r = 0`` before the radial expansion. ``idx_i`` is the receiver and ``vij = R_j - R_i``. The reference ``max_num_neighbors: 32`` cap is not applied. The neighbor list must contain both directions. Attention is SiLU of the query-key product, optionally filtered by the edge state, times the cosine window on the score. It is not a softmax and it is not divided by ``sqrt(head_dim)``. ``distance_influence: both`` filters keys and values from the edge state. ``keys``, ``values``, and ``none`` drop one or both filters. There is no vector LayerNorm. The angular state starts at zero, so the six geometric channels are zero in the first block and enter on the next one. The unit ``vij`` is expanded by :func:`enerzyme.models.mp.basis.angular.polynomial_spherical_harmonics` at ``lmax`` 2, which is QuinNet's ``Sphere``. Inside the block the angular state has 8 channels. Six invariants are mixed by a learned ratio: the three-body inner product (Eq. 4), the squared rejection (five-body I, Eq. 7), the endpoint inner product (five-body III, Eq. 9), the receiver's squared rejection written on the edge (five-body II, Eq. 8), the bond rejection inner product (four-body torsion, Eq. 5), and the improper dot product (Eq. 6). The three edge channels are scattered onto the sender, TorchMD-Net's ``edge_index[0]``, and added back to the edge state on every layer except the last. :func:`enerzyme.models.mp.ops.rejection.vector_rejection` accepts the channel-matched direction those node terms use. The Core emits Cartesian ``atom_vector_feature`` ``[N, 3, F]`` (the ``l = 1`` slice) and ``atom_l2_feature`` ``[N, 5, F]``. :code:`EquivariantDipole` and :code:`EquivariantPolarizability` apply. The scalar head is :code:`SimpleReadout` (``head_type: two_layer``, ``pyramidal: true``, exact SiLU), matching the reference ``Scalar`` output. Then :code:`EnergyReduce` and :code:`Force`. The checked-in widths are ``example/hparams_aspirin.yaml`` (5 layers, 8 heads, 256 channels, 32 basis functions, 5 Å). An isolated atom keeps a species-dependent scalar and a zero angular state. Example: :code:`enerzyme/config/quinnet_layers_example.yaml`. Tests: :code:`test/model_ops/test_quinnet_ops.py`, :code:`test/models/test_quinnet_core.py`. Enerzymette only needs :code:`architecture: quinnet` plus a resolved :code:`config.yaml`.

**ViSNet-LSRM** (:code:`architecture: visnet_lsrm`, also :code:`visnet-lsrm`, :code:`visnet_lsr`, and :code:`visnet-lsr`) is Li et al. (ICLR 2024) under :code:`enerzyme/models/visnet/lsr.py`. The long-range rules follow `liyy2/LSR-MP <https://github.com/liyy2/LSR-MP>`_ class ``Visnorm_shared_LSRMNorm2_2branchSerial``. That package is not imported, and its checkpoints do not load. The :func:`~enerzyme.models.presets.cartesian_vector.visnet_lsrm` preset reuses the ViSNet short-range blocks, including the edge state ``(h_i + h_j) Linear(rbf)``. The released training script removes self pairs, so ``include_self`` defaults to false; set it true to restore ViSNet's ``r = 0`` pair. After the short stack, and before the final norms, the long-range branch copies that state. Each long layer mean-pools scalars and Cartesian vectors onto fragments, then runs one pre-norm fragment-to-atom block. Fragment assignment is shared with E2Former-LSR in :mod:`enerzyme.models.layers.fragments`. ``fragment_mode: kmeans`` is the online default. ``spectral`` is the released spectral builder. ``precomputed`` reads Datahub field :code:`cluster_ids` (the BRICS labels used for MD22 and Chignolin). Centers are recomputed from the current :code:`Ra`. ``center: atomic_number`` is the released ``center_of_mass`` path: weights are atomic numbers, not isotopic masses. ``geometric`` is the uniform mean. The bipartite graph keeps every fragment in the same molecule inside ``cutoff_lr``, including the atom's own fragment. It is not a top-K graph and it does not apply a periodic minimum image. Attention is SiLU of the query-key-filter product divided by ``sqrt(head_dim)``. The vector message points along ``(P_j - p_i) / r``. The paper's size-dependent distance is not in the released class and is not applied. Short and long states are normalized separately and concatenated, so :code:`atom_feature` is ``[N, 2F]`` and :code:`atom_vector_feature` is ``[N, 3, 2F]``. :code:`SimpleReadout` is the late-fusion map. :code:`EquivariantDipole` and :code:`EquivariantPolarizability` read that pair. ``lmax: 2`` leaves :code:`atom_l2_feature` at the short-range width ``F``; the long-range block has no ``l = 2`` state. The checked-in widths are the MD22 script (6 short layers, 2 long layers, 8 heads, 128 channels, 50 basis functions, 4 Å / 9 Å, ``vecnorm_type: max_min``). ``dropout`` defaults to 0. The released script used 0.1, which drops Cartesian components of the fragment vector while training. The paper's loss weight is 1 on energy and 80 on force. Example: :code:`enerzyme/config/visnet_lsrm_layers_example.yaml`. Tests: :code:`test/model_ops/test_visnet_lsrm_ops.py`, :code:`test/models/test_visnet_lsrm_core.py`. Enerzymette only needs :code:`architecture: visnet_lsrm` plus a resolved :code:`config.yaml`. BRICS ids, when used, are the existing :code:`cluster_ids` field.

**LEFTNet** (:code:`architecture: leftnet`) is Du et al. (NeurIPS 2023, arXiv:2304.04757) under :code:`enerzyme/models/leftnet/`. The message passing follows `yuanqidu/LeftNet <https://github.com/yuanqidu/LeftNet>`_. That package is not imported, and its checkpoints do not load. Shared geometry lives in :code:`enerzyme/models/mp/message/frame/`: the edge frame, local substructure encoding, the Cartesian message, and the frame transition. The Core reads :code:`RandomAtomEmbedding` and :code:`ExpNormalSmearing` with ``alpha: 1`` (the released ``exp(-r)`` Gaussian). At a 5 Å cutoff and ``cuton: 0`` that basis equals the TorchMD default ``alpha = 5/cutoff``. The cosine window is inside the basis and is applied again to the radial filter. ``cutoff_fn: cosine`` on :code:`RangeSeparation` supplies that second window. Positions are centered per graph before the edge cross product, which is how the reference uses ``posc``. ``fte_scalarization: l2`` is the released transition (Euclidean norm of one vector stream). The node-frame projection in that file is computed and discarded. ``fte_scalarization: frame`` is the paper update on the neighbor-centroid frame. An atom with no neighbors, and an atom whose neighbor centroid sits on the atom, receives the identity frame. The Core emits :code:`atom_feature` ``[N, F]`` and Cartesian :code:`atom_vector_feature` ``[N, 3, F]``. :code:`SimpleReadout`, :code:`EnergyReduce`, and :code:`Force` give conservative forces. :code:`EquivariantDipole` and :code:`EquivariantPolarizability` read the same pair. The checked-in widths are the QM9/MD17 stack (4 layers, 128 channels, 32 radial functions, 5 Å). Example: :code:`enerzyme/config/leftnet_layers_example.yaml`. Tests: :code:`test/model_ops/test_local_frame_ops.py`, :code:`test/models/test_leftnet_core.py`. Enerzymette only needs :code:`architecture: leftnet` plus a resolved :code:`config.yaml`.

**AlphaNet** (:code:`architecture: alphanet`) is Yin et al. (npj Comput. Mater. 2025, arXiv:2501.07155) under :code:`enerzyme/models/alphanet/`. It reuses the local-frame package and adds a rotary phase and a temporal matrix-product state. The reference is `zmyybc/AlphaNet <https://github.com/zmyybc/AlphaNet/tree/jax_and_zbl>`_ (branch ``jax_and_zbl``). That package is not imported, and its checkpoints do not load. The Core reads one :code:`RandomAtomEmbedding` (LayerNorm, no affine) and :code:`BesselRBF` with :code:`flavor: equflash` (``(2/c) sin(nπr/c) / r``, ``apply_cutoff_fn: false``). The cosine window multiplies the radial filter inside the Core, not the basis. The edge frame is the released unnormalized centroid cross product; the paper writes unit axes. The receiver/sender order in the local substructure is the opposite of LEFTNet, and the endpoint scalar is divided by ``sqrt(F)``. The temporal state starts from the species embedding and is contracted beside the scalar stream. A linear map divided by ``main_chi1`` mixes it back into :code:`atom_feature`, so the latent stays width ``F`` and the Cartesian dipole heads still apply. :code:`quantum_feature` is the packed real and imaginary parts divided by ``main_chi1``. The bond axis is the unit ``vij``, and ``Dij_sr`` must be that length. Edges must stay inside one molecule. The default ``fte_scalarization`` is ``l2``, the Euclidean norm, so the scalar state and the Cartesian vectors stay rotationally equivariant. ``l1`` is the released sum of absolute Cartesian components and is opt-in. The released ZBL term is left out of the energy; add :code:`ZBLRepulsionEnergy` or :code:`ScreenedZBLRepulsionEnergy` after the readout. Species scale and shift are :code:`AtomicAffine`. The reference shift is 1; this stack uses 0, so the energy is not offset by the atom count. The checked-in widths match the reference config (3 layers, 128 channels, 96 Bessel functions, 16 heads, chi1 24, cutoff 5 Å). OC2M uses 4 layers and hidden 256. MPTraj uses 6 layers, 24 heads, 256 Bessel functions, and a 6 Å cutoff. One species table is shared by the initial state and the neighbor message; the reference uses two. Example: :code:`enerzyme/config/alphanet_layers_example.yaml`. :code:`train.yaml` FF03 keeps charge, dipole, and electrostatics on this Core. Tests: :code:`test/models/test_alphanet_core.py`. Enerzymette only needs :code:`architecture: alphanet` plus a resolved :code:`config.yaml`.

**EquiREANN** (:code:`architecture: equireann`, also :code:`equi-reann` and :code:`equi_reann`) is Wu, Xia, Zhang, and Jiang (J. Phys. Chem. A 2024, 128, 11061, `doi:10.1021/acs.jpca.4c06669 <https://doi.org/10.1021/acs.jpca.4c06669>`_) under :code:`enerzyme/models/equireann/`. The orbital contraction follows `bjiangch/EquiREANN <https://github.com/bjiangch/EquiREANN>`_ ``reann/src/density.py``. That package is not imported, and its checkpoints do not load. The :func:`~enerzyme.models.presets.cartesian_tensor.equireann` preset shares its orbital-density components with :func:`~enerzyme.models.presets.cartesian_tensor.reann`. Gaussian orbitals, the squared-cosine window, the Cartesian channel order, the coefficient networks, and the invariant square stay in :mod:`enerzyme.models.reann.density`. Each iteration still adds a residual map of the invariant density onto the orbital coefficients. It then adds the neighbor's aggregated orbital, times that same window, onto the edge before the next square (Eq. 5). ``num_iterations: 0`` does not pass that orbital, so the density matches REANN when the contraction weights match. The latent is still invariant ``atom_feature`` ``[N, n_orbit]``. One contraction matrix is stored per iteration, shape ``[T + 1, lmax + 1, nwave, n_orbit]``, so a REANN checkpoint does not load. The initial coefficient remains a zero-weight map of :code:`RandomAtomEmbedding` plus ``coeff_init``. The repository training table is ``1 / neigh_atoms`` and its inference table is 1. ``idx_i`` is the receiver and ``vij = R_j - R_i``. The paper writes ``R_i - R_j``; both odd-rank channels flip together, and the squared density agrees. ``elemental: true`` needs ``atomic_numbers``. The coefficient activation in the released input is ``tanh_like`` without LayerNorm. The energy network stays :code:`SimpleReadout` (``relu_like`` in that input) → :code:`EnergyReduce` → :code:`Force`. Dipoles and polarizabilities reuse the REANN heads. The checked-in stack is the repository input (``nwave`` 20, ``lmax`` 2, two iterations, hidden 32, cutoff 6 Å). :code:`PUBLISHED_CUMULENE_CORE_PARAMS` is the cumulene experiment (``n_orbit`` 8, ``lmax`` 2, ``T`` 2, hidden 16, cutoff 6 Å). ``nwave`` is also 8 there because the timing paragraph calls 8 the basis count; ``para/input_density`` uses 20. Example: :code:`enerzyme/config/equireann_layers_example.yaml`. Tests: :code:`test/model_ops/test_equireann_ops.py`, :code:`test/models/test_equireann_core.py`. Enerzymette only needs :code:`architecture: equireann` plus a resolved :code:`config.yaml`.

**REANN** (:code:`architecture: reann`) is Zhang, Xia, and Jiang (J. Chem. Phys. 2022, `doi:10.1063/5.0080766 <https://doi.org/10.1063/5.0080766>`_; theory in Phys. Rev. Lett. 127, 156002) under :code:`enerzyme/models/reann/`. The contraction follows `zhangylch/REANN <https://github.com/zhangylch/REANN>`_. That package is not imported, and its checkpoints do not load. The Core is the recursive embedded-atom density. It reads :code:`RandomAtomEmbedding` and the short-range vectors from :code:`RangeSeparation`. There is no separate radial-basis layer: Gaussian centers and exponents are per-element parameters inside the Core, initialized as in the repository (centers uniform on ``[0, cutoff]``, exponents in ``[-1.2, -0.2]``). The initial orbital coefficient is a zero-weight map of the species embedding plus ``coeff_init`` (0.1; the repository uses ``1 / n_neighbors``). Each iteration adds a residual network of that coefficient and rebuilds the density. ``num_iterations: 0`` is the embedded-atom network without message passing. The latent is ``atom_feature`` ``[N, n_orbit]`` with ``feature_irreps = "{n_orbit}x0e"``. ``n_orbit`` defaults to ``nwave (nwave + 1) / 2 * (lmax + 1)``. The cutoff is :func:`enerzyme.models.cutoff.cosine_transition` squared, which is the released window and one quarter of the printed ``[cos + 1]^2``. Angular channels are ordered Cartesian products, not the multinomial monomials in Eq. 3. ``idx_i`` is the receiver and ``vij = R_j - R_i``. Self pairs should stay out of the neighbor list. ``elemental: true`` needs ``atomic_numbers`` and builds one coefficient network per species; the default is one shared network. Activations ``relu_like`` and ``tanh_like`` are the repository SiLU-style and hyperbolic maps; ``swish`` is Eq. 7 as written. Energy uses :code:`SimpleReadout` → :code:`EnergyReduce` → :code:`Force`. The repository instead trains one residual LayerNorm energy network per element. That elemental energy network is not copied into the Core; the shared readout is the energy head. Dipoles are :code:`SimpleReadout(Qa)` + :code:`AtomicCharge2Dipole` (Eq. 8). :code:`DerivativePolarizability` (``variant: paper`` or ``repo``) is the scalar-latent polarizability and is shared with any later invariant Core. It needs ``Ra.requires_grad_(True)`` at inference. The checked-in stack is the repository default (``nwave`` 8, ``lmax`` 2, one iteration, hidden 128, cutoff 5 Å). :code:`PUBLISHED_MD17_CORE_PARAMS` is Table I (``nwave`` 20, cutoff 8 Å). Examples: :code:`enerzyme/config/reann_layers_example.yaml`, :code:`reann_response_layers_example.yaml`. Tests: :code:`test/model_ops/test_reann_ops.py`, :code:`test/models/test_reann_core.py`. Enerzymette only needs :code:`architecture: reann` plus a resolved :code:`config.yaml`.

**NewtonNet** (:code:`architecture: newtonnet`) is Haghighatlari et al. (Digital Discovery 2022, `doi:10.1039/D2DD00008C <https://doi.org/10.1039/D2DD00008C>`_, arXiv:2108.02913) under :code:`enerzyme/models/newtonnet/`. The message passing follows the paper and `THGLab/NewtonNet <https://github.com/THGLab/NewtonNet>`_. That package is not imported, and its checkpoints do not load. The Core reads :code:`RandomAtomEmbedding` and :code:`BesselRBF` with the default flavor (``sqrt(2/c) sin(nπr/c) / r``, ``apply_cutoff_fn: false``). Each layer owns a linear map of that basis. The Core then multiplies :func:`enerzyme.models.cutoff.polynomial_envelope`. The default ``envelope_p`` is 9, the order in both THGLab versions. The paper writes order 7; pass ``envelope_p: 7`` for that polynomial. Leave ``cutoff_fn`` unset on :code:`RangeSeparation`; the hard neighbor cutoff is ``cutoff_sr`` (5 Å). ``variant: paper`` is the published stack. A symmetric product of the two atom features and the radial filter updates the invariant state. A bias-free map of that message scales the unit vector ``(R_j - R_i) / r`` into a latent force ``[N, 3]``. A second bias-free map spreads that pair force into ``atom_vector_feature`` ``[N, 3, F]``. The displacement of each atom is ``φ_r(a) f`` plus a bias-free mix of the neighbors' previous displacements. The scalar state then adds ``-φ_u(a) (f · dr)``. On a bidirectional neighbor list the latent force and the force features sum to zero over the atoms. ``variant: repo`` is ``InteractionNet`` on the current ``main`` branch: one force feature, a bias-free mix of the sender force, and the contraction ``f · W f``. There ``latent_force`` is the sum of ``atom_vector_feature`` over channels. ``layer_norm: true`` is the ANI setting and normalizes only the invariant features, which is what both THGLab versions do. The default is off. ``displacement_init_gain`` (paper only, default ``1e-3``) is the reference scale on the first displacement linear. The default energy head is the shared :code:`SimpleReadout` (``head_type: mlp``, ``hidden_dims: [128, 64]``), matching v1 ``F → 128 → 64 → 1``. Current ``main`` uses two hidden layers of width ``F``; drop ``hidden_dims`` and set ``num_hidden_layers: 2`` with ``variant: repo``. :code:`EnergyReduce` and :code:`Force` give conservative ``Fa = -∇E``. The latent force is an auxiliary output. The loss key ``latent_force_cosine`` (weight ``λ_D``) is the paper's mean ``1 - cos(latent_force, Fa)``. It is installed while NewtonNet is loaded and removed when another architecture is loaded. :code:`EquivariantDipole` and :code:`EquivariantPolarizability` read the same Cartesian pair as PaiNN. Example: :code:`enerzyme/config/newtonnet_layers_example.yaml`. Tests: :code:`test/model_ops/test_newtonnet_ops.py`, :code:`test/models/test_newtonnet_core.py`. Enerzymette only needs :code:`architecture: newtonnet` plus a resolved :code:`config.yaml`.

**TensorNet2** (:code:`architecture: tensornet2` or :code:`tensornet-2`) is Farr et al. (arXiv:2601.00581) under :code:`enerzyme/models/tensornet/`. It reuses the TensorNet embedding, the Cartesian decomposition, and :func:`enerzyme.models.tensornet.interaction.tensor_message_update`. After the embedding and after each interaction, a charge head reads ``(I, ||A||², ||S||²)``, and neutral charge equilibration moves each channel toward the molecular total charge ``Q``. With the default Core option ``charge_balance: legacy`` and a positive weight sum :math:`S`, the :ref:`charge update <eq-field>` leaves :math:`10^{-6}/(S+10^{-6})` of the initial deficit. A length-``N`` ``Q`` must repeat that total inside each molecule. An all-zero weight channel is shifted uniformly by default. Choose ``charge_balance: damped`` to follow TorchMD-Net at zero as well or ``charge_balance: uniform_prior`` to redistribute the entire deficit continuously. ``layer_weights`` must divide ``(L+1) q``, and the model rejects a mismatch when it is built. The next interaction concatenates ``q_i`` and ``q_j`` onto the radial basis. There is no TensorNet ``charge_scale``. The Core still emits ``atom_feature``, ``atom_vector_feature``, and ``atom_tensor_feature``, and adds ``charge_channels`` ``[N, (L+1) q]``. :code:`SimpleReadout` maps the norm embedding to site energies. :code:`WeightedCoulombEnergy` is the long-range term: an AIMNet short-range damping (zero at contact, about one beyond 4.6 Å) times a weighted mean of per-channel Coulomb energies. ``layer_weights: [1, 2, 3]`` gives the last block half of that mean. AceFF says the last layer dominates and does not publish the numbers. ``pairs: all_to_all`` is the vacuum path and does not see periodic images. ``pairs: directed`` with ``cutoff`` and ``reaction_field: true`` is the periodic reaction-field path; the neighbor list must contain both directions. AceFF-2-OMOL adds :code:`StandardZBLRepulsionEnergy`, the fixed ZBL wall (screening ``0.4543 a0 / (Z^{0.3}+Z^{0.3})``, envelope order 6 at the covalent-radius sum). That is not :code:`ScreenedZBLRepulsionEnergy`. Set ``Hartree_in_E: 27.211386245988`` on the Coulomb and ZBL layers when the dataset energy is eV. The checked-in widths are the AceFF-2 widths in TorchMD-Net (2 layers, 128 channels, 32 basis functions, charge width 16, 4.5 Å). Warp kernels are not used, and checkpoints do not load. Example: :code:`enerzyme/config/tensornet2_layers_example.yaml`. Tests: :code:`test/model_ops/test_tensornet2_ops.py`, :code:`test/models/test_tensornet2_core.py`. Enerzymette only needs :code:`architecture: tensornet2` plus a resolved :code:`config.yaml`.

**TensorNet** (:code:`architecture: tensornet`) is Simeon and De Fabritiis (NeurIPS 2023, arXiv:2306.06482) under :code:`enerzyme/models/tensornet/`. The update rules follow the pure PyTorch path in `torchmd/torchmd-net <https://github.com/torchmd/torchmd-net>`_ (MIT). That package is not imported, Warp kernels are not used, and its checkpoints do not load. The Core reads :code:`RandomAtomEmbedding` and :code:`ExpNormalSmearing` (the TorchMD-Net exponential normal basis, cosine window included, ``α = 5 / cutoff``). It does not own the species table or the energy MLP. Each atom carries a full Cartesian tensor ``[3, 3, F]``, decomposed into an isotropic scalar ``I``, a skew matrix ``A`` (a vector under parity), and a symmetric traceless matrix ``S``. Messages are radial gates on those components. The O(3) interaction is the anticommutator ``YM + MY``; ``equivariance_group: SO(3)`` uses ``2 YM`` instead. A residual adds ``Δ + (Δ)²`` on the normalized tensor. TorchMD-Net scales the O(3) product and the square by ``1 + charge_scale Q`` (default ``charge_scale`` 0.1). ``Q`` is the molecular total charge. Omit ``Q``, or set ``charge_scale: 0``, and the factor is 1, which is the paper residual. Range separation adds missing ``r = 0`` self pairs before the radial basis, matching ``loop=True``. A nonzero periodic image of the same atom remains a separate neighbor. ``ExpNormalSmearing`` already multiplies the cosine window, and the Core multiplies :code:`cutoff_values_sr` again. ``cutoff_fn: cosine`` with the same ``cutoff_sr`` is that product. The invariant head inside the Core is LayerNorm and SiLU of a linear map on ``[3 I², ||A||², ||S||²]``, and the Core emits that vector as ``atom_feature`` ``[N, F]`` (``feature_irreps = "{F}x0e"``). ``atom_vector_feature`` ``[N, 3, F]`` is the final skew part (paper Eq. 3). ``atom_tensor_feature`` is the full tensor ``[N, 3, 3, F]``. The scalar channel is this norm embedding, not PaiNN's scalar latent. :code:`EquivariantDipole` can still read the pair. The paper's pseudovector construction for rank-2 tensors is not a separate layer. Energy uses :code:`SimpleReadout` (``head_type: two_layer``, ``pyramidal: true``, exact SiLU) → :code:`EnergyReduce` → :code:`Force`. That head is the remaining ``F → F/2 → 1`` of the TorchMD-Net scalar MLP. The checked-in widths are the repository rMD17 defaults (2 layers, 128 channels, 32 basis functions, 4.5 Å). The paper's QM9 model is the same Core with 3 layers, 256 channels, 64 basis functions, and 5 Å. There is no neighbor cap. Example: :code:`enerzyme/config/tensornet_layers_example.yaml`. Tests: :code:`test/model_ops/test_tensornet_ops.py`, :code:`test/models/test_tensornet_core.py`. Enerzymette only needs :code:`architecture: tensornet` plus a resolved :code:`config.yaml`.

**EquFlash** (:code:`architecture: equflash`) is a native reimplementation of the EquFlash MLFF from `SamsungDS/GGNN <https://github.com/SamsungDS/GGNN>`_ (CC BY-NC-SA 4.0; the Enerzyme module does not vendor that source). The Core is the convolution stack only: a radial MLP weights a uvu Clebsch–Gordan product of node features with spherical harmonics, messages are summed on the receiver, and an :code:`e3nn` gate mixes the residual. It reads :code:`RandomAtomEmbedding` and :code:`BesselRBF` with :code:`flavor: equflash` (``(2/c) sin(nπr/c) / r``). The published radial window is :code:`cutoff_fn: xplor` with :code:`cuton` below :code:`cutoff_sr` (6 Å / 5.5 Å). The generated irrep schedule matches the released config: scalar input, natural-parity hidden irreps up to :code:`lmax`, scalar output. The Core emits flat :code:`atom_feature` plus :code:`feature_irreps`, so :code:`SimpleReadout` extracts the even scalars. Energy and forces use :code:`EnergyReduce` and :code:`Force`. :code:`conv_denominator` scales aggregated messages; the GGNN OMat config uses a dataset neighbor count, and the Enerzyme default is 1. Cuequivariance and FlashTP are not required. The uvu instruction list is the shared :func:`enerzyme.models.mp.equivariant.e3nn.tp_out_irreps_with_instructions`, also used by NequIP. Example: :code:`enerzyme/config/equflash_layers_example.yaml`. Tests: :code:`test/models/test_equflash_core.py`. Enerzymette only needs :code:`architecture: equflash` plus a resolved :code:`config.yaml`.

**BOTNet** (:code:`architecture: botnet`, also :code:`body_ordered` and :code:`body-ordered`) is Batatia et al. (Nat. Mach. Intell., `doi:10.1038/s42256-024-00956-x <https://doi.org/10.1038/s42256-024-00956-x>`_, arXiv:2205.06643) under :code:`enerzyme/models/botnet/`. The convolutions are the design-space blocks already in :mod:`enerzyme.models.mace.interaction`, taken from `gncs/botnet <https://github.com/gncs/botnet>`_. That package is not imported, and its checkpoints do not load. MACE keeps those blocks and adds a symmetric product after each one. BOTNet does not: one layer is one two-body tensor product with real spherical harmonics, and another layer raises the body order by one. The Core reads :code:`RandomAtomEmbedding` and :code:`BesselRBF` with :code:`flavor: mace` and ``polynomial_p: 6`` (the BOTNet envelope; published MACE uses 5). Leave ``cutoff_fn`` unset. ``idx_i`` is the ASE sender and ``idx_j`` is the receiver. The spherical harmonic is :math:`Y(R_j - R_i)`, and the sum is written onto ``idx_j``. The neighbor list has to contain both directions. NequIP and PaiNN gather ``idx_j`` onto ``idx_i``. ``variant: agnostic`` is the scale-shifted model in the README (species-agnostic radial MLP, residual skip after the first layer). ``element`` uses element-dependent radial weights after that first layer. ``residual_element`` uses that residual block on every layer, so an isolated atom keeps a species-dependent state. The other two variants leave an isolated atom at zero; its reference energy belongs in :code:`AtomicAffine`. ``output_mode: layers`` stacks every interaction as ``atom_feature`` ``[N, irreps, T]``. When ``hidden_irreps`` contains a parity the first layer cannot build, later layers are wider and the stack zero-fills the missing channels. The state passed into the next convolution is still only what that layer produced. :code:`BOTNetEnergyReadout` is a linear map on every layer except the last, which is a scalar MLP when there are two or more interactions. One interaction keeps the linear head. That is not :code:`MACEEnergyReadout`. Then :code:`AtomicAffine`, :code:`EnergyReduce`, and :code:`Force`. Optional charge and spin embeddings are added to the scalar state and are zero when omitted. Set :code:`avg_num_neighbors` to the dataset mean. The checked-in widths are a small stack (2 interactions, 16 channels, :math:`\ell_{\max}=2`, 8 Bessel functions, 4 Å). :code:`PUBLISHED_CORE_PARAMS` is the CLI default (5 interactions, 32 channels, :math:`\ell_{\max}=3`). :code:`PUBLISHED_3BPA_HIDDEN_IRREPS` is the 80-channel both-parity string from the 3BPA command. Example: :code:`enerzyme/config/botnet_layers_example.yaml`. Tests: :code:`test/model_ops/test_botnet_ops.py`, :code:`test/models/test_botnet_core.py`. Enerzymette only needs :code:`architecture: botnet` plus a resolved :code:`config.yaml`.

**MACE** (:code:`architecture: mace`) is a native port of Batatia et al. (NeurIPS 2022, arXiv:2206.07697) under :code:`enerzyme/models/mace/`. The Core is the interaction and the symmetric product. It reads :code:`RandomAtomEmbedding` and :code:`BesselRBF` with :code:`flavor: mace` (``√(2/c) sin(nπr/c) / r`` times the polynomial envelope; published models use ``polynomial_p: 5``). Leave ``cutoff_fn`` unset on :code:`RangeSeparation`. ``output_mode: direct`` keeps the historical in-core energy and charge head, so older callers stay valid. ``output_mode: layers`` (the default stack) keeps the full irreps on every interaction, including the last, and emits ``atom_feature`` ``[N, irreps, T]``. :code:`MACEEnergyReadout` sums a gated head on each layer. :code:`AtomicAffine`, :code:`EnergyReduce`, and :code:`Force` are unchanged. Set :code:`avg_num_neighbors` to the dataset mean. The checked-in widths are a small stack (2 interactions, 32 channels, :math:`\ell_{\max}=2`, correlation 2, 5 Å). Published MACE-MP widths are the same Core with 512 channels, correlation 3, :math:`\ell_{\max}=3`, and 6 Å. Checkpoints from `ACEsuit/mace <https://github.com/ACEsuit/mace>`_ do not load. Example: :code:`enerzyme/config/mace_layers_example.yaml`. Tests: :code:`test/models/test_mace_polar.py`. Enerzymette only needs :code:`architecture: mace` in the resolved :code:`config.yaml`.

MACE supports :code:`torch.compile(model, fullgraph=True)` with the default
settings. Only the traced tensor product pads the edge dimension to support
zero or one surviving edge. With a full graph, a cutoff that removes every
candidate edge can yield zero gradients for unused message weights. Optimizers
with weight decay can then update those weights. Ordinary compilation runs the
native force calculation for an empty short-range graph, preserving unused
weight and coordinate gradients.

**MACE-POLAR-1** (:code:`architecture: mace_polar`, also :code:`mace-polar` and :code:`mace-polar-1`) adds the polarizable electrostatics of Batatia et al. (2026) on that same Core. :code:`PolarField` is architecture-independent: any Core that emits the same stacked irreps can feed it. Spin-resolved Gaussian multipoles are linear maps of the layer features. Fukui weights from the last layer equilibrate only the monopoles to ``(Q ± S) / 2``. ``Q`` is the molecular charge and ``S`` is the multiplicity minus one. Two updates then project the Coulomb potential of each spin density onto atom-centered Gaussians and add an equivariant correction. The Coulomb energy and the nonlocal MLP both use the final density. The pair kernel is ``K q_i q_j erf(r / (2σ)) / r`` with ``K ≈ 14.3996`` eV·Å, including the on-site self energy. Feature self-interaction is off. There is no external-field input. Real space supports :math:`\ell \le 1` and open boundaries. The optional reference stencil uses laboratory-frame finite differences (0.02 Å on the energy, 0.1 Å on the potential). Monopole electrostatics depend only on distance. A ``pbc`` tensor with any true entry raises ``NotImplementedError``; periodic k-space needs `graph_electrostatics <https://github.com/WillBaldwin0/graph_electrostatics>`_ and is not implemented. Molecules do not need that package. A Hartree dataset sets ``energy_scale: 1/27.211386245988`` on :code:`PolarField`. The checked-in stack is the small MACE stack plus ``σ = 1.5`` Å, field widths 1.5 and 2.0 Å, and ``num_update: 2``. Published M uses 2 local interactions and L uses 3, both at 512 channels. Shallow ensembles stay at 1. Example: :code:`enerzyme/config/mace_polar_layers_example.yaml`. Tests: :code:`test/physics/test_gto_electrostatics.py`, :code:`test/models/test_mace_polar.py`. Enerzymette only needs :code:`architecture: mace_polar` in the resolved :code:`config.yaml`.

The named preset and the example recipes set ``electrostatics_backend: auto``
on ``PolarField``. New models use the gradient and Hessian of the smooth
Gaussian Coulomb kernel in the Core's Cartesian basis. Saved tensor checkpoints
record this choice. Loading an unmarked historical checkpoint under ``auto``
warns and restores the old ``displaced`` result. If an older checkpoint was
trained analytically, set ``electrostatics_backend: analytic`` explicitly.

For custom stacks specify the backend on ``PolarField``. Omitting it on the
standalone layer keeps the legacy ``displaced`` implementation. Its magnetic
components follow the publisher's :math:`(y,z,x)` order, whereas the
trainable MACE Core emits :math:`(x,y,z)`. Decreasing the displacement does
not correct a basis mismatch. Use ``analytic`` for that Core and revalidate
predictions before changing a trained model.

For published MACE-POLAR-1 weights, use the separate molecular calculator.
See :ref:`pretrained-rotation-check` for a comparison with the publisher
and :ref:`polar-rotation-control` for the field choices in M and L.

**Allegro** (:code:`architecture: allegro`) is a native port of Musaelian et al. (Nat. Commun. 2023, 14, 579) under :code:`enerzyme/models/allegro/`, following `mir-group/allegro <https://github.com/mir-group/allegro>`_ (MIT). The Core is the two-track tensor product only. It reads ``edge_embedding`` from :code:`PairChemicalRadial` (separate center and neighbor species tables, multiplied by a linear map of the radial basis) and :code:`BesselRBF` with :code:`flavor: nequip`. Each layer contracts the directed pair's equivariant features with the sum of weighted spherical harmonics on the center atom, then appends the new scalars to a dense scalar track. :code:`num_layers` raises the body order; the receptive field stays inside :code:`cutoff_sr`. The latent is per-edge ``edge_feature`` (``feature_irreps = "{F}x0e"``). :code:`EdgeReadout` (``head_type: variance_preserving``) maps it to ``Eij``. :code:`EdgeEnergyReduce` sums those pair energies onto the center, dividing by ``sqrt(avg_num_neighbors)`` and, when ``pair_symmetry`` is true, by ``sqrt(2)`` because the neighbor list stores both directions. :code:`AtomicAffine`, :code:`EnergyReduce`, and :code:`Force` are unchanged. Set :code:`avg_num_neighbors` to the mean neighbor count inside the cutoff. The checked-in widths match the upstream tutorial (2 layers, :math:`\ell_{\max}=1`, 64 scalar channels, 32 tensor channels, both parities). ``preset: tutorial`` selects that stack. The recipe backend supports :ref:`polynomial channel products <polynomial-channels>` and :ref:`local energy tiles <local-energy-tiles>`. The default stack has no upstream runtime dependency. Optional :code:`ZBLRepulsionEnergy` remains a separate pair prior. Example: :code:`enerzyme/config/allegro_layers_example.yaml`. Tests: :code:`test/models/test_allegro_core.py`. Enerzymette only needs :code:`architecture: allegro` plus a resolved :code:`config.yaml`.

**NequIP** (:code:`architecture: nequip`) is a native port of Batzner et al. (Nat. Commun. 2022) under :code:`enerzyme/models/nequip/`, following the convolutions in `mir-group/nequip <https://github.com/mir-group/nequip>`_ (MIT). The Core reads :code:`RandomAtomEmbedding` and :code:`BesselRBF` with :code:`flavor: nequip` (normalized sinc Bessel × polynomial envelope of order :code:`polynomial_p`, times :math:`2\pi/c^2`). It does not own the embedding table, the energy head, or pair priors. Each layer is a Clebsch–Gordan tensor product of neighbor features with real spherical harmonics, weighted by a radial MLP, plus an optional self-connection against the fixed species embedding and a gate (even scalars SiLU, odd scalars tanh). The first layer skips the self-connection unless :code:`sc_first: true`, so an isolated atom stays at zero and its reference energy belongs in :code:`AtomicAffine`. The latent is scalar :code:`atom_feature` (``feature_irreps = "{F}x0e"``) because the last convolution emits :math:`\ell=0` only. Default stacks use :code:`SimpleReadout` (:code:`head_type: dense`, :code:`use_bias: false`) + :code:`AtomicAffine` + :code:`EnergyReduce` + :code:`Force`. Set :code:`avg_num_neighbors` to the mean neighbor count inside the cutoff. Presets ``S`` / ``M`` / ``L`` / ``XL`` match the current foundation widths (natural parity); ``paper`` uses both parities and a depth-2 radial MLP of width 64. Checkpoints from the ``nequip`` package are not loaded. Example: :code:`enerzyme/config/nequip_layers_example.yaml`. Tests: :code:`test/models/test_nequip_core.py`. Enerzymette only needs :code:`architecture: nequip` plus a resolved :code:`config.yaml`.

**FACTO** (:code:`architecture: facto`) is an FP32 implementation of Liu et al. (arXiv:2611.03276) under :code:`enerzyme/models/facto/`. No reference code is published. The Core keeps learned state on atoms: a scalar stream and per-degree tensor streams, coupled by factorized scalar attention, tensor-to-scalar feedback, geometric tensor injection, and (for presets ``L`` and ``XL``) tensor transport. The :code:`FACTORadial` layer constructs the degree-9 pair window and projects the windowed Gaussians into scalar and tensor filters. The Core shares the integral real spherical harmonics across blocks. The Core emits hierarchical :code:`atom_feature` ``(N, D, K)`` and :code:`isolated_atom_feature`. :code:`FACTOEnergyReadout` applies the paper head (bias-free map of the isolated-atom residual, elemental scale and shift). :code:`ZBLRepulsionEnergy` is the short-range pair term and is added by :code:`EnergyReduce`. Preset ``S`` matches the smallest published backbone (``D=384``, 5 blocks, no transport). Fixed DFT elemental references belong in the datahub atomic-energy transform; the readout reference buffer defaults to zero. The paper's CUDA aggregation kernels, BF16×3 matmul emulation, and Muon optimizer are not part of this port. Example: :code:`enerzyme/config/facto_layers_example.yaml`. Tests: :code:`test/model_ops/test_facto_ops.py`, :code:`test/models/test_facto_core.py`. Enerzymette only needs :code:`architecture: facto` plus a resolved :code:`config.yaml`.

**CAMP** (:code:`architecture: camp`) is an original PyTorch implementation of the Cartesian atomic moment potential (Wen, Huang, Dai, and Adhikari, npj Comput. Mater. 2025, `doi:10.1038/s41524-025-01623-4 <https://doi.org/10.1038/s41524-025-01623-4>`_, arXiv:2411.12096) under :code:`enerzyme/models/camp/`. The reference package `wengroup/camp <https://github.com/wengroup/camp>`_ is not imported, and its checkpoints are not weight-compatible. The Core reads :code:`RandomAtomEmbedding` and the short-range graph from :code:`RangeSeparation`. The :code:`CAMPRadial` layer computes one Chebyshev expansion of ``r / cutoff``, multiplied by :func:`enerzyme.models.cutoff.polynomial_envelope` (degree 6 in the published fits). It keeps independent species-pair weights for every step and an independent MLP for each contraction path. Atomic moments contract neighbor features into the polyadic product of the unit displacement. Hyper moments contract those moments so that every factor but one copy of the highest rank is fully contracted, which is the supplement's information flow onto scalars. The first layer sees scalar features only and has no residual. The last layer emits scalars only. Earlier layers keep a residual after a second channel mix. Neighbor sums divide by ``sqrt(avg_num_neighbors)``.

The Core emits ``atom_feature`` ``[N, C, T]`` with ``feature_irreps = "{C}x0e"`` and ``num_output_blocks = T``. ``C`` is ``dim_embedding``. :code:`CAMPEnergyReadout` applies a linear map to every layer but the last and a SiLU MLP to the last layer, then sums them (Eq. 10). :code:`SimpleReadout` reads only the last layer. :code:`HierachicalReadout` sums one shared head across layers. :code:`EnergyReduce` and :code:`Force` are unchanged, so forces stay ``Fa = -∇E``. An isolated atom has a zero feature; elemental references belong in :code:`AtomicAffine` or the dataset atomic-energy transform. The reference ``max_u`` is the highest channel index, so the embedding width is ``max_u + 1``. Table S5's water fit is preset ``water`` (``dim_embedding: 33``, ``max_v: 2``, 3 layers, 5 Å). Other presets are ``lips-10``, ``lips-100``, ``lips-1000``, ``lips-2500``, ``lips-19000``, ``aspirin``, ``ethanol``, ``malonaldehyde``, ``naphthalene``, ``salicylic``, ``toluene``, ``uracil``, and ``graphene``. Set ``cutoff_sr`` and ``dim_embedding`` from that preset yourself; the Core does not overwrite the stack cutoff. Pass ``atomic_numbers`` so the pair table is ``n_species × n_species`` instead of ``(max_Za + 1)²``. Set ``avg_num_neighbors`` to the training-set mean inside the cutoff. Chebyshev degree 8 is the published default. ``preset: custom`` is a small stack. Example: :code:`enerzyme/config/camp_layers_example.yaml`. Tests: :code:`test/model_ops/test_camp_ops.py`, :code:`test/models/test_camp_core.py`. Enerzymette only needs :code:`architecture: camp` plus a resolved :code:`config.yaml`.

**CACE** (:code:`architecture: cace`) is an original PyTorch implementation of the Cartesian atomic cluster expansion (Cheng, npj Comput. Mater. 2024, `doi:10.1038/s41524-024-01332-4 <https://doi.org/10.1038/s41524-024-01332-4>`_, arXiv:2402.07472) under :code:`enerzyme/models/cace/`. The reference package `BingqingCheng/cace <https://github.com/BingqingCheng/cace>`_ is CC BY-NC 4.0, so it is not imported and its checkpoints are not weight-compatible. The Core reads :code:`RandomAtomEmbedding` and :code:`BesselRBF` with the default flavor (``sqrt(2/c) sin(nπr/c)/r``, ``apply_cutoff_fn: false``). It builds Cartesian monomials of the unit displacement, an edge channel from the tensor product of the receiver and sender embeddings, and the published contractions through body order 4. Radial channels are mixed after the neighbor sum, with one map per angular shell. Optional message passing is ``b`` (invariants gate the raw edge), ``a`` (an exponential filter on the sender density), ``memory`` (a per-shell scale of the current density), or ``full``. The Core emits invariant ``atom_feature`` ``[N, F]`` (``feature_irreps = "{F}x0e"``), concatenating the invariant block from the initial density and from each message step. :code:`CACEEnergyReadout` is the linear map plus a SiLU MLP. :code:`SimpleReadout` reads the same vector. The polynomial envelope of order :code:`envelope_p` is applied inside the Core; leave ``cutoff_fn`` unset on :code:`RangeSeparation`. An isolated atom has a zero descriptor, so elemental reference energies belong in :code:`AtomicAffine` or the dataset atomic-energy transform. Presets ``water``, ``water-local``, ``ethanol``, ``bpa``, and ``hea`` follow the public cacefit training scripts. ``custom`` is a small stack. Example: :code:`enerzyme/config/cace_layers_example.yaml`. Tests: :code:`test/model_ops/test_cace_ops.py`, :code:`test/models/test_cace_core.py`. Enerzymette only needs :code:`architecture: cace` plus a resolved :code:`config.yaml`.

**GRACE** (:code:`architecture: grace`) is an original PyTorch implementation of the graph atomic cluster expansion (Bochkarev, Lysogorskiy, Drautz, Phys. Rev. X 2024; Lysogorskiy, Bochkarev, Drautz, arXiv:2508.17936) under :code:`enerzyme/models/grace/`. The reference package `grace-tensorpotential <https://github.com/ICAMS/grace-tensorpotential>`_ is Academic Software License, so it is not imported and its checkpoints are not weight-compatible. The Core reads :code:`RandomAtomEmbedding` and the short-range graph from :code:`RangeSeparation`. It builds a Chebyshev (or spherical-Bessel) radial embedding, a one-particle basis, and the published recursive products through order 4, then a species-dependent map to invariant densities ``atom_feature`` ``[N, n_densities]`` (``feature_irreps = "{n}x0e"``). A second layer passes an equivariant indicator to the neighbors. :code:`GRACEEnergyReadout` is the foundation head (first density plus an MLP of the rest) or the Finnis–Sinclair powers when ``preset: FS``. :code:`SimpleReadout` also accepts the densities. ZBL and other pair terms stay outside the Core. Presets ``1L``, ``1L-M``, ``1L-L``, ``2L``, ``2L-M``, and ``2L-L`` follow Supplementary Table S1 (6 Å, embedding 128). ``1L-latest`` / ``2L-latest`` follow the current public preset defaults. ``FS`` recommends embedding 64 and a 7 Å cutoff. The powered cosine window is :func:`enerzyme.models.cutoff.powered_cosine_window`. Example: :code:`enerzyme/config/grace_layers_example.yaml`. Tests: :code:`test/model_ops/test_grace_ops.py`, :code:`test/models/test_grace_core.py`. Enerzymette only needs :code:`architecture: grace` plus a resolved :code:`config.yaml`.

**Geodite** (:code:`architecture: geodite`) is a reimplementation of Reschützegger et al. (J. Chem. Theory Comput. 2026, `doi:10.1021/acs.jctc.6c00712 <https://doi.org/10.1021/acs.jctc.6c00712>`_, arXiv:2601.15492) under :code:`enerzyme/models/geodite/`, following `IBM/materials <https://github.com/IBM/materials/tree/main/models/pos_egnn/mlip>`_ (Apache-2.0). IBM checkpoints do not load: module paths, state-dict keys, and the species table differ. The Core is SiLU attention plus inner products of steerable features. It does not form Clebsch–Gordan tensor products. Angular cost scales as :math:`(\ell_{\max}+1)^2` per atom per layer, and :code:`lmax` is 1 through 4. It reads :code:`RandomAtomEmbedding` and the effective radial basis, and it owns the neighbor-species table used only by the first message. Each layer emits a scalar state. :code:`atom_feature` is ``[N, C, K]`` with ``feature_irreps = "{C}x0e"``. :code:`isolated_atom_feature` is the same stack on a graph with no edges. :code:`atom_steerable_feature` is ``[N, (lmax+1)²-1, C]`` in layout ``geodite_polynomial``; :math:`\ell=1` is ``(x, y, z)``. That layout is separate from :code:`atom_sphere_feature`.

The radial basis, window, residual, readout, and wall stay outside the Core. :code:`BesselRBF` uses the default flavor (``sqrt(2/c) sin(nπr/c)/r``) with ``apply_cutoff_fn: false``. Leave ``cutoff_fn`` unset on :code:`RangeSeparation`: the degree-6 polynomial envelope and the covalent attenuation live in :code:`RadialWindow`. :code:`IsolatedAtomResidual` subtracts the isolated stack. :code:`HierachicalReadout` with ``head_type: dense`` and ``use_bias: false`` is the per-layer linear sum. :code:`ScreenedZBLRepulsionEnergy` is the learnable MACE-MP-0b3 wall (envelope order 5 at the covalent-radius sum, half of each pair on each directed edge). The neighbor list stores both directions. :code:`EnergyReduce` adds ``E_zbl_a``. An isolated atom has zero network energy before :code:`AtomicAffine` or a dataset reference. DFT elemental energies belong in that transform. The default is Geodite-MP: 192 channels, 4 layers, :code:`lmax` 2, 8 heads, attention dropout 0.2, edge update ``linw_mlpa_ln``, 12 Bessel functions, 6 Å, and eV (``Hartree_in_E: 27.211386245988``, so the Coulomb prefactor is 14.3996 eV·Å). ``max_Za: 100`` embeds Z through 100. The published first-stage loss uses force weight 1; the second stage uses force weight 5 and Huber :math:`\delta=0.01`, which is not a loss type in this package. Example: :code:`enerzyme/config/geodite_layers_example.yaml` (small stack). Tests: :code:`test/model_ops/test_geodite_ops.py`, :code:`test/models/test_geodite_core.py`. Enerzymette only needs :code:`architecture: geodite` plus a resolved :code:`config.yaml`. :code:`RadialWindow`, :code:`IsolatedAtomResidual`, and :code:`ScreenedZBLRepulsionEnergy` are shared layers.

**eSCN** (:code:`architecture: escn`) is a native port of Passaro & Zitnick (2023) SO(3)→SO(2) convolutions under :code:`enerzyme/models/escn/`, backed by shared primitives in :code:`enerzyme/models/mp/equivariant/`. The Core emits scalar :code:`atom_feature` (spherical :code:`l=0`, with :code:`feature_irreps: "Cx0e"` and :code:`dim_feature_out = C`) and :code:`atom_sphere_feature` (full :code:`(lmax+1)^2` SH coefficients after message :code:`rotate_inv`; :code:`mmax` only reduces edge-frame SO(2)). Default stacks use :code:`SimpleReadout` + :code:`EnergyReduce` + :code:`Force` (energy-conserving :code:`Fa=-∇E`, so edge frames stay in the autograd graph). Opt-in :code:`SphereSampleReadout` applies the paper's S² sampling head to any atomic property fields in :code:`output_fields`; :code:`vector_output_fields: [Fa]` is the paper-style direct-force alternative. Examples: :code:`enerzyme/config/escn_layers_example.yaml`, :code:`escn_sphere_readout_example.yaml`. No fairchem dependency. Ops/block numerical parity vs vendored fairchem v1 lives in :code:`test/parity/test_escn_parity_*.py` (forward only; force conservation is covered by unit tests).

**eSEN** (:code:`architecture: esen`) is a native port of Fu et al. (2025, arXiv:2502.12147) under :code:`enerzyme/models/esen/native/`. It reuses the shared SO(2) convolution (:code:`SO2_Convolution`), SiLU :code:`GateActivation`, :code:`SO3Linear`, equivariant norms, and :class:`RadialFunction`. The radial basis stays outside the Core: :code:`GaussianRBF` with :code:`flavor: esen` (fairchem width scalar 2; MPTrj / 30M) or :code:`BesselRBF` with :code:`flavor: esen` (enveloped spherical Bessel; SPICE). The Core owns source/target edge embeddings, the polynomial envelope on messages (order 5), two SO(2) convolutions, and a spectral node FFN. It does not sample an S² grid unless :code:`mlp_type: grid` or :code:`act_type: s2`. Blocks still run when a system has no neighbors, so a message that the envelope has driven to zero matches the graph with that neighbor removed. Default stacks use :code:`SimpleReadout` (:code:`head_type: mlp`, two SiLU hidden layers) + :code:`EnergyReduce` + :code:`Force`. Do not set a maximum neighbor count. Published widths are :code:`PUBLISHED_MP_3M_CORE_PARAMS`, :code:`PUBLISHED_SPICE_6M_CORE_PARAMS`, and :code:`PUBLISHED_30M_CORE_PARAMS`. The checked-in stack is smaller. Example: :code:`enerzyme/config/esen_layers_example.yaml`. Tests: :code:`test/models/test_esen_core.py`. Enerzymette only needs :code:`architecture: esen` plus a resolved :code:`config.yaml`. This is not :code:`uma_qs`.

**EquiformerV2** (:code:`architecture: equiformer_v2`) is a native port of Liao et al. (ICLR 2024) under :code:`enerzyme/models/equiformer_v2/`. It reuses shared :code:`enerzyme/models/mp/equivariant/` (with EquiformerV2 ``mmax`` rescale / component grids / :code:`SO3_LinearV2`) and implements SO(2) equivariant graph attention + S²/gate feed-forward blocks. The Core emits the same latent contract as eSCN (:code:`atom_feature` / :code:`atom_sphere_feature`). Default production stacks use :code:`SimpleReadout` + :code:`EnergyReduce` + :code:`Force`. Opt-in :code:`EquiformerV2FeedForwardReadout` wraps the paper energy FFN on :code:`atom_sphere_feature`. All external EquiformerV2 readouts accept :code:`shallow_ensemble_size` (widen last linear → :code:`ShallowEnsembleReduce`). Distinct from Equiformer V1 (e3nn TP attention) and from paper eSCN (message SO(2) without transformer attention). Examples: :code:`enerzyme/config/equiformer_v2_layers_example.yaml`, :code:`equiformer_v2_ffn_readout_example.yaml`, :code:`equiformer_v2_shallow_ensemble_example.yaml`. Parity vs vendored upstream nets: :code:`test/parity/test_equiformer_v2_parity_*.py`.

.. warning::

   Historical Enerzyme EquFlashV2 weights can mix incompatible degrees
   in both bilinear gates. The new preset uses ``copy_major: true``.
   See :ref:`equflashv2-gate-witness` before migrating a checkpoint.

**EquFlashV2** (:code:`architecture: equflashv2` or :code:`equflash_v2`) is an Enerzyme reimplementation of Samsung Electronics' EquFlashV2 (`SamsungDS/GGNN <https://github.com/SamsungDS/GGNN>`_, CC BY-NC-SA 4.0) in :code:`enerzyme/models/presets/irreps.py`. It shares :code:`irreps.py`, the equflash Bessel flavor, and the XPLOR window with EquFlash. The reference code's cuequivariance / FlashTP kernels are not required. The Core is the channelwise Clebsch-Gordan interaction and feed-forward stack. It reads :code:`RandomAtomEmbedding` and :code:`BesselRBF` with :code:`flavor: equflash` (``(2/c) sin(nπr/c) / r``) windowed by :code:`cutoff_fn: xplor` (:code:`cuton` is the reference ``cutoff_on``). It emits flat :code:`atom_feature` with :code:`feature_irreps` (the published schedule ends at even scalars, so :code:`dim_feature_out` is the channel count). Default stacks use :code:`SimpleReadout` (``two_layer``, ``pyramidal``, ``activate_hidden: false``, ``use_bias: false``), :code:`AtomicAffine` with ``order: scale_then_shift``, :code:`EnergyReduce`, and :code:`Force`. ``conv_type: full`` and ``efficient`` share that e3nn convolution. Example: :code:`enerzyme/config/equflashv2_layers_example.yaml`. Tests: :code:`test/models/test_equflash_v2_core.py`. Enerzymette only needs :code:`architecture: equflashv2` plus a resolved :code:`config.yaml`. Periodic stress from the reference edge autograd is not a separate layer; energy-conserving forces use :code:`Force`.

**Nequix** (:code:`architecture: nequix`) is a native port of Koker and Smidt (arXiv:2508.16067) under :code:`enerzyme/models/nequix/`, following `atomicarchitects/nequix <https://github.com/atomicarchitects/nequix>`_ (MIT). The Core is the separable ``uvu`` convolution stack only: species-independent linear residual, eSEN :code:`RMSLayerNorm` (centering off), and a SiLU/tanh gate. The last block drops non-scalars. It reads :code:`OneHotAtomEmbedding` and :code:`BesselRBF` with :code:`flavor: equflash` windowed by :code:`cutoff_fn: nequip` (polynomial envelope, ``p = 6``). It emits flat even-scalar :code:`atom_feature`. Default stacks use a bias-free :code:`SimpleReadout` (``head_type: dense``), :code:`AtomicAffine` with ``order: scale_then_shift``, :code:`EnergyReduce`, and :code:`Force`. The checked-in widths are a small stack. The default neighbor normalization is the MPtrj mean; published widths and the dataset scale/shift are :code:`PUBLISHED_MP_CORE_PARAMS`, :code:`PUBLISHED_MP_SCALE`, and :code:`PUBLISHED_MP_SHIFT`. :code:`MPTRJ_ATOMIC_NUMBERS` is the 89-element vocabulary (Z = 1..94 except 84..88). Example: :code:`enerzyme/config/nequix_layers_example.yaml`. Tests: :code:`test/models/test_nequix_core.py`. Enerzymette only needs :code:`architecture: nequix` plus a resolved :code:`config.yaml`. This is separate from the external :code:`nequip` wrapper, which still calls the NequIP package. OpenEquivariance kernels and JAX checkpoints are not loaded here.

**EQNorm** (:code:`architecture: eqnorm`) is Chen, Fu, Yang, and Chen (`yzchen08/eqnorm <https://github.com/yzchen08/eqnorm>`_, MIT) under :code:`enerzyme/models/eqnorm/`. That package is not imported, and its checkpoints do not load. The Core is the dual branch. A tensor convolution writes scalars, gate channels, and higher-order irreps; an :code:`e3nn` gate updates the tensor state; a second convolution reads that state and emits even scalars. :code:`SiLU` of those scalars is added to an accumulator that starts as the species linear. The scalar convolution does not write the tensor state. The latent is that accumulator, flat :code:`atom_feature` with ``feature_irreps = "{F}x0e"``. It reads :code:`OneHotAtomEmbedding` and :code:`BesselRBF` with :code:`flavor: equflash` (``(2/c) sin(nπr/c) / r``, trainable frequencies) windowed by :code:`cutoff_fn: nequip` (polynomial envelope, ``p = 6``). The species linear stays in the Core because both branches start from it. Messages use :func:`enerzyme.models.eqnorm.interaction.eqnorm_tp_paths`, the same Clebsch–Gordan enumeration as :func:`enerzyme.models.mp.equivariant.e3nn.tp_out_irreps_with_instructions` kept in the reference creation order. :class:`~enerzyme.models.eqnorm.layernorm.EqnormRMSNorm` is the reference degree-balanced norm (centering off). It is a different formula from eSEN :class:`~enerzyme.models.mp.equivariant.e3nn.rms_norm.RMSLayerNorm`. ``normalization: constant`` divides by ``sqrt(avg_num_neighbors)`` (MPtrj uses 61.84). ``normalization: degree`` divides by the square root of the receiver degree, with an empty neighborhood kept at one. ``message_envelope: true`` multiplies the polynomial window onto the tensor-product output again. Core ``polynomial_p`` is that second window and is read only then. :func:`enerzyme.models.cutoff.nequip_envelope` stays at exponent 6, so ``polynomial_p`` stays 6 for this mode, including :code:`PUBLISHED_MAX_CORE_PARAMS`. Default stacks use :code:`SimpleReadout` (``head_type: variance_preserving``, hidden width ``F / 2``, bias-free SiLU), :code:`AtomicAffine` with ``order: scale_then_shift``, :code:`EnergyReduce`, and :code:`Force`. The checked-in widths are a small stack. Published settings are :code:`PUBLISHED_MPTRJ_CORE_PARAMS`, :code:`PUBLISHED_MAX_CORE_PARAMS`, and :code:`PUBLISHED_OMAT_CORE_PARAMS`. The reference edge-autograd stress is not a separate layer. Example: :code:`enerzyme/config/eqnorm_layers_example.yaml`. Tests: :code:`test/model_ops/test_eqnorm_ops.py`, :code:`test/models/test_eqnorm_core.py`. Enerzymette only needs :code:`architecture: eqnorm` plus a resolved :code:`config.yaml`.

**EquiformerV3** (:code:`architecture: equiformer_v3`) is a native port of Liao et al. (2026, arXiv:2604.09130) under :code:`enerzyme/models/equiformer_v3/`. It uses merged layer norm, SwiGLU-S² activations, fused SO(2) linears (:code:`SO2Linear`) and asymmetric S² grids from :code:`mp/equivariant/`. Its polynomial attention envelope lives in :code:`mp/basis/envelope.py`. The Core keeps the same :code:`atom_feature` / :code:`atom_sphere_feature` contract as eSCN/V2. Default stacks use :code:`SimpleReadout` + :code:`EnergyReduce` + :code:`Force` (DeNS / stress / direct force heads stay outside the Core). Example: :code:`enerzyme/config/equiformer_v3_layers_example.yaml`. Parity: :code:`test/parity/test_equiformer_v3_parity_*.py`. Enerzymette only needs :code:`architecture: equiformer_v3` plus a resolved :code:`config.yaml`.

**E2Former** (:code:`architecture: e2former`) is a native port of Li et al. (NeurIPS 2025 Spotlight, arXiv:2501.19216) under :code:`enerzyme/models/e2former/`, adapted from `liyy2/E2Former <https://github.com/liyy2/E2Former>`_ (MIT). The Core uses **Wigner-6j** factorization to shift expensive equivariant tensor products from edges toward nodes, with QK attention and configurable order (:code:`attn_type: first-order` default; also :code:`zero-order` / :code:`second-order`). It reuses shared :code:`so3` RMSNorm / :code:`SO3Linear`, :code:`blocks.radial_mlp.RadialFunction`, and EquiformerV2's S² :code:`FeedForwardNetwork`. Requires equal channel multiplicity across degrees (e.g. :code:`64x0e+64x1e+64x2e`). Emits the same :code:`atom_feature` / :code:`atom_sphere_feature` latent pair as eSCN/EquiformerV2. Default stacks use :code:`SimpleReadout` + :code:`EnergyReduce` + :code:`Force`. No fairchem dependency. Example: :code:`enerzyme/config/e2former_layers_example.yaml`. Tests: :code:`test/models/test_e2former_core.py`, :code:`test/models/test_e2former_wigner6j.py`, :code:`test/parity/test_e2former_parity_ops.py`. Enerzymette only needs :code:`architecture: e2former` plus a resolved :code:`config.yaml`.

**E2Former-V2** (:code:`architecture: e2former_v2`) ports Huang et al. (2026, arXiv:2601.16622) from `UBio-MolFM <https://github.com/IQuestLab/UBio-MolFM>`_ (MIT). It **reuses** :code:`E2FormerCore` with defaults in :code:`e2former/v2.py`: :code:`attn_type: so2-first-order` (EAAS / SO2 first-order TP + on-the-fly Wigner frames) and :code:`tp_type: QK_alpha+triton` (optional N×K Triton sparse QK/V; PyTorch fallback when CUDA is unavailable). Same latent contract and post-core stack as V1. Example: :code:`enerzyme/config/e2former_v2_layers_example.yaml`. Tests: :code:`test/models/test_e2former_v2_core.py`, :code:`test/models/test_e2former_so2_tp.py`, :code:`test/parity/test_e2former_parity_ops.py`. Enerzymette: :code:`architecture: e2former_v2` + resolved :code:`config.yaml`.

**E2Former-V3** implements the two schedules in Table 4 of
`Peng et al. <https://arxiv.org/abs/2611.27111>`_. Both retain all atoms and
degrees 0, 1 and 2. The two energy heads feed a single conservative force calculation.

* ``e2former_v3`` (Standard) assigns hydrogen to the low role. Both roles
  have 256 channels per degree. The schedule repeats A2H then H2A twice,
  giving four updates to high rows and two to low rows. Standard uses a
  6 Å cutoff and directional softmax with an additive 0.001 denominator term.
* ``e2former_v3_flash`` (Flash) assigns hydrogen and intact water oxygen
  to the low role. Supply the fixed ``hoh_o_mask`` even for a dry system
  (all zeros). Flash carries 256 and 32 channels per degree and repeats
  A2H, A2H, A2L twice. It uses a 5 Å cutoff, degree-wise up/down projections
  and an unnormalized softplus with both edge gates. A pure-water input
  executes only the two low-resolution updates.

Defaults follow the paper's Section 3. At
`UBio-MolFM d814d60 <https://github.com/IQuestLab/UBio-MolFM/tree/d814d60158d00b9a62c9458c1729fda7d5bf84a6/config_file/backbone_config>`_
the example Standard uses six blocks, softplus and concatenated layer
outputs, and Flash uses 5.5 Å. The native Enerzyme stacks use their own
embeddings and readouts and require training or an Enerzyme checkpoint.
See :file:`enerzyme/config/e2former_v3_layers_example.yaml` and
:file:`enerzyme/config/e2former_v3_flash_layers_example.yaml`.
See :ref:`e2former-v3-performance` for inference options.

**E2Former-LSR** (:code:`architecture: e2former_lsr`) ports Wang et al. (arXiv:2601.03774) from the `UBio-MolFM <https://github.com/IQuestLab/UBio-MolFM>`_ tag :code:`E2Former-LSR` (distinct from E2Former-V2 on :code:`main`, and from SO3LR physics priors). It reuses the short-range E2Former package, then adds atom–fragment bipartite long-range attention (:code:`cutoff_lr≈15` Å, :code:`long_layers`), mean-pool fragment irreps, and late fusion (:code:`SO3Linear(cat(h_short, x_long))`). Fragmentation defaults to online k-means (:code:`fragment_mode: kmeans`); paper-style BRICS uses :code:`fragment_mode: precomputed` with Datahub field :code:`cluster_ids` (centers are recomputed as means of current :code:`Ra` so COM frames stay consistent). Still emits :code:`atom_feature` / :code:`atom_sphere_feature`. Example: :code:`enerzyme/config/e2former_lsr_layers_example.yaml`. Tests: :code:`test/models/test_e2former_lsr_core.py`. Enerzymette only needs :code:`architecture: e2former_lsr` plus a resolved :code:`config.yaml`.

**DPA3** (:code:`architecture: dpa3`) is Zhang et al. (arXiv:2506.01686) under :code:`enerzyme/models/dpa3/`. DeePMD-kit is LGPL-3.0 and is not imported; its checkpoints do not load. The Core is the order-2 repflow stack: an atom carries a node state, a directed neighbor pair carries an edge state, and an ordered pair of edges at the same receiver (including a bond with itself) carries an angle state. Six published layers use widths 128 / 64 / 32 (:code:`PUBLISHED_CORE_PARAMS`). The checked-in stack is smaller. The initial node state is :code:`RandomAtomEmbedding` passed through SiLU (or :code:`silut`). The :code:`DPA3Radial` layer constructs the radial gates and projected edge seed. The Core selects the inner graph and constructs the vector and cosine angle features. :func:`enerzyme.models.cutoff.polynomial_transition` is the DeePMD polynomial gate; :func:`enerzyme.models.cutoff.exponential_switch` is Eq. 12. :func:`enerzyme.models.layers.symmetrize.dp_symmetrize` is the embedding-matrix contraction shared with the Deep Potential descriptor. Messages scatter with :func:`enerzyme.models.functional.reduce_edge`. The latent is invariant :code:`atom_feature` ``(N, n_dim)`` with ``feature_irreps = "{n_dim}x0e"``. :code:`SimpleReadout`, :code:`EnergyReduce`, and :code:`Force` give conservative forces. :code:`AtomicAffine` is the per-element energy bias. A dataset one-hot is a fitting input and is not concatenated inside the Core. Leave ``cutoff_fn`` unset on :code:`RangeSeparation`; ``cutoff_sr`` must be at least ``e_rcut`` (6 Å). ``e_sel`` and ``a_sel`` set the neighbor normalization :math:`N_m`, not a pad length. ``smooth_edge_update: true`` is Eq. 12. Order-3 dihedrals are outside this Core. Example: :code:`enerzyme/config/dpa3_layers_example.yaml`. Tests: :code:`test/model_ops/test_dpa3_ops.py`, :code:`test/models/test_dpa3_core.py`. Enerzymette only needs :code:`architecture: dpa3` plus a resolved :code:`config.yaml`.

During CPU force training on PyTorch 2.13, DPA3 compiles its forward and
weight backward with independent reductions at the two edge endpoints.
The default compiler otherwise drops part of the derivative. Normal
:code:`torch.compile(model)` applies the setting for this call. Explicit
full-graph CPU Inductor training requires the compiler option
:code:`{"cpp.max_horizontal_fusion_size": 1, "max_fusion_size": 1}`.
For CPU force inference, the ordinary call also sets :code:`cpp.simdlen` to
1. With both settings, the compiled model returns forces and supports further
coordinate derivatives of the energy.
The :download:`DPA3 recipe <../../../enerzyme/config/recipe_dpa3.yaml>`
expresses the angle, node and edge updates as a checked graph.
It shares the same pre-Core radial expansion.

**DPA4** (:code:`architecture: dpa4`) implements the EMFA SO(2) descriptor of Li et al. (2026, arXiv:2606.02419) under :code:`enerzyme/models/dpa4/` (:code:`interaction.py`, :code:`so2.py`). Shared SO(3) helpers (C³ envelope, Apache e3x Lebedev tables / :code:`S2LebedevProjector`, packed indexing, :code:`FocusSO2Linear`, focus gated activation, degree RMSNorm, Bessel×C³ RBF, quaternion edge frames + shared e3nn/:code:`Jd` Wigner-D via :code:`A R Aᵀ` into DPA4's Cartesian basis; flat :code:`SO3Grid` / Lebedev behind :code:`S2GridProjector`) live in :code:`enerzyme/models/mp/equivariant/`. The :code:`DPA4Radial` layer provides separate basis and envelope values, and :code:`DPA4Projection` generates the gates for each degree. The Core builds the geometric and environment seed, runs the m-truncated interactions and applies the Lebedev-grid equivariant FFN. It emits :code:`atom_feature` / :code:`atom_sphere_feature`, so the standard :code:`SimpleReadout` + :code:`EnergyReduce` + :code:`Force` stack applies. Example: :code:`enerzyme/config/dpa4_layers_example.yaml`. Tests: :code:`test/models/test_dpa4_core.py`, :code:`test/parity/test_dpa4_parity_ops.py`. Enerzymette only needs :code:`architecture: dpa4` plus a resolved :code:`config.yaml`.

.. warning::

   Historical Enerzyme DPA4 checkpoints with ``mmax < lmax`` may use an
   inverse gain that breaks rotation equivariance. New presets select
   ``inverse_rescale: degree``. Changing this setting can alter energies
   and forces. See :ref:`dpa4-gain-witness` for a one-bond test and
   :doc:`recipe_routing` for checkpoint compatibility.

**DPA4C** (:code:`architecture: dpa4c`) is Li et al. (arXiv:2608.19041) under :code:`enerzyme/models/dpa4c/`. DeePMD-kit is LGPL-3.0 and is not imported; its checkpoints do not load. The Core reads each neighbor shell once. The :code:`DPA4CRadial` layer provides shared amplitudes and optional mode profiles. The Core applies the ordered-pair scale and shift before the window, then reduces the Cartesian harmonics to degree-wise moments. Exact channel Grams, a low-rank Cartesian bispectrum, and the projected quartic become the invariant :code:`atom_feature`. The center embedding is the initial feature and is appended again after the two neighborhood masses. ``build`` rejects a ``cutoff_fn`` on :code:`RangeSeparation`; the neighbor list is a hard ball and the radial layer's C³ envelope (exponent 5) is the only smooth cutoff. Self-loops are rejected. A geometric column whose calibration RMS is at most ``1e-12`` keeps scale 1. :class:`~enerzyme.models.mp.basis.radial.BesselC3RadialBasis` is evaluated without that envelope (``apply_envelope: false``). ``dim_embedding`` must equal ``channels`` and be one of 8, 16, 32, 64, 128. ``lmax`` is 2, 3, or 4. ``radial_modes`` adds shared radial profiles without widening the invariant vector. Grades Nano, Mini, Neo, Air, and Plus are :code:`PUBLISHED_GRADES`. The energy MLP is :code:`SimpleReadout` with ``head_type: mlp`` and ``identity_residual: true``; :code:`AtomicAffine` is the elemental reference. :meth:`~enerzyme.models.dpa4c.blocks.DPA4CHead.fit_output_calibration` sets the fixed diagonal preconditioner from :meth:`~enerzyme.models.dpa4c.blocks.DescriptorCore.raw_descriptor`. The default preconditioner is the identity. Further message-passing blocks, native spin, frame charge, and the compressed CUDA kernels are not in this Core. Example: :code:`enerzyme/config/dpa4c_layers_example.yaml`. Tests: :code:`test/model_ops/test_dpa4c_ops.py`, :code:`test/models/test_dpa4c_core.py`. Enerzymette only needs :code:`architecture: dpa4c` plus a resolved :code:`config.yaml`.

**TACE** (:code:`architecture: tace`) is a native port of Xu et al. (arXiv:2509.14961; Cartesian-3j arXiv:2512.16882) under :code:`enerzyme/models/tace/` (:code:`interaction.py`), adapted from `xvzemin/tace <https://github.com/xvzemin/tace>`_ (MIT). Shared flat-Irreps helpers live in :code:`enerzyme/models/mp/equivariant/e3nn/`; radial MLPs use :code:`blocks.radial_mlp.RadialMLP`. The Core is the ACE message/product stack only (edge update + CgtpInteraction / Cartesian ICT + CgtpACE); embeddings, property heads, ZBL/LES/UIE stay outside. Switch backends with Core param :code:`tensor_basis: spherical|cartesian` (default spherical). TECE / SO2 / RRA live in the separate :code:`tece` architecture. Emits :code:`atom_feature` with :code:`feature_irreps` / :code:`dim_feature_out` for :code:`SimpleReadout`. Examples: :code:`enerzyme/config/tace_layers_example.yaml`, :code:`tace_cartesian_layers_example.yaml`. Tests: :code:`test/models/test_tace_core.py`, :code:`test/model_ops/test_tace_spherical_ops.py`, :code:`test/model_ops/test_tace_cartesian_ops.py`, :code:`test/parity/test_tace_parity_ops.py`. Enerzymette only needs :code:`architecture: tace` plus a resolved :code:`config.yaml`.

**TECE** (:code:`architecture: tece`) is a native port of Xu et al. (arXiv:2607.10664) under :code:`enerzyme/models/tece/` (:code:`interaction.py`), adapted from the same `xvzemin/tace <https://github.com/xvzemin/tace>`_ v0.2.0 SO2 path (MIT). The Core runs a tensor seed (scalar → equivariant) then uvSO2 layers with **Edge Cluster Expansion** (:code:`ComplexProductBasis`) and **Radial Rotary Attention** (complex Q·K + radial phase), followed by node-side :code:`CgtpACE` reused from TACE. Shared SO(2) primitives (:code:`WignerD`, :code:`uvSO2Linear`, :code:`SO2Gate`, :code:`LayoutTransform`) live in :code:`enerzyme/models/mp/equivariant/`. Requires :code:`Lmax == lmax`. Distinct from EFA's Euclidean RoPE. Emits :code:`atom_feature` for :code:`SimpleReadout`. Example: :code:`enerzyme/config/tece_layers_example.yaml`. Tests: :code:`test/models/test_tece_core.py`, :code:`test/model_ops/test_tece_ops.py`. Enerzymette only needs :code:`architecture: tece` plus a resolved :code:`config.yaml`.

**So3krates** (:code:`architecture: so3krates`) is a native port of Frank et al. (NeurIPS 2022) under :code:`enerzyme/models/so3krates/`, following the So3krates-torch EuclideanTransformer (fused FeatureBlock + GeometricBlock + InteractionBlock). Shared :code:`RealSphericalHarmonics` and :code:`L0Contraction` live in :code:`enerzyme/models/mp/equivariant/`. The Core emits :code:`atom_feature` (invariant stream ``x``, :code:`feature_irreps: "Fx0e"`) and :code:`atom_sphere_feature` (SPHC ``χ`` with shape ``[N, m_tot]``, **not** eSCN/EquiformerV2's ``[N, (lmax+1)^2, C]`` — :code:`SphereSampleReadout` does not apply). Default stacks use :code:`BernsteinRBF` + :code:`SimpleReadout` + :code:`EnergyReduce` + :code:`Force`. Long-range physics (ZBL / electrostatics / dispersion) belong in post-core layers, not inside the Core. Example: :code:`enerzyme/config/so3krates_layers_example.yaml`. Parity: :code:`test/parity/test_so3krates_parity_ops.py`.

**SO3LR** (:code:`architecture: so3lr`) is a So3krates **variant** (Kabylda et al., JACS 2025): the same :code:`So3kratesCore` plus charge/spin embeds and shared physics layers configured for SO3LR — :code:`ZBLRepulsionEnergy` with :code:`switch_off: 1.5`, :code:`ElectrostaticEnergy` with :code:`flavor: SO3LR` (``erf(r/σ)/r``, pretrained ``σ=4``), and :code:`TSQDODispersionEnergy` (Hirshfeld-scaled TS + vdW-QDO; **not** Grimme D3/D4). Post-core heads: :code:`SimpleReadout(Qa)` + :code:`AtomicAffine` (unit scale; element shift), :code:`HirshfeldReadout` (``ha``). Defaults match the public pretrained hyperparams (``r_max=4.5``, ``L≤4``, ``H=128``, ``T=3``, phys cutoff). Example: :code:`enerzyme/config/so3lr_layers_example.yaml`. Tests: :code:`test/models/test_so3lr.py`. Enerzymette only needs :code:`architecture: so3lr` plus a resolved :code:`config.yaml`.

**Euclidean Fast Attention (EFA)** is a linear-scaling geometry-aware nonlocal plug-in (Frank et al., arXiv:2412.08541) implemented under :code:`enerzyme/models/efa/` (PyTorch; no JAX). Three wiring modes:

1. **SpookyNet** — set Core :code:`use_efa: true` to replace geometry-free :code:`NonlocalInteraction` with :code:`EFABlock` (needs absolute :code:`Ra`). Default remains :code:`false` for checkpoint compatibility.
2. **So3krates lineage** — :code:`architecture: efa` (So3krates + EFA) and :code:`architecture: so3lr_efa` (SO3LR stack + EFA). Both reuse :code:`So3kratesCore` with :code:`era_use_in_iterations` (e.g. ``[0, 1]``). EFA updates the **invariant** stream only; SPHC stays local.
3. **Other / future Cores** — call :code:`EFABlock` or :code:`apply_efa_if_configured` on invariant ``[N, F]`` features with :code:`Ra` and :code:`batch_seg` (see developer guide). Do not feed eSCN/EquiformerV2 ``atom_sphere_feature`` layouts into L=0 EFA.

Examples: :code:`enerzyme/config/efa_layers_example.yaml`, :code:`so3lr_efa_layers_example.yaml`. Tests: :code:`test/models/test_efa.py`.

**UMA** (:code:`architecture: uma_qs`) requires the :code:`fairchem` package. The Core wraps Meta's UMA / eSCN-MD backbone as an atom descriptor under :code:`enerzyme/models/esen/` (the package also holds native eSEN; this wrapper is **not** :code:`architecture: esen` and **not** the 2023 paper eSCN). Shared layers such as :code:`SimpleReadout`, :code:`HierachicalReadout`, and :code:`SpinConservation` predict atomic or molecular charge/spin outside the Core. Pair with :code:`aselmdb` datasets that provide :code:`Q` / :code:`S` (and optionally :code:`Qa` / :code:`Sa`).

.. warning::

   **AllScAIP** (:code:`architecture: AllScAIP`) in Enerzyme is an **experimental, heavily adapted (魔改)** port of fairchem-style attention IP, not a drop-in of the upstream model.
   It is **not recommended as a primary production architecture** yet. Prefer PhysNet, SpookyNet, MACE, or UMA for real campaigns; keep AllScAIP for research / ablation only (:code:`train.yaml` FF08 stays :code:`active: false` by default). The Core emits :code:`atom_feature` only — always attach :code:`SimpleReadout` (or NSE heads) before energy/charge physics layers.

For AllScAIP training that requires rotational invariance of the energy, set
:code:`equivariant_mode: true` on the Core. This selects the equivariant
input block and disables the direction-dependent attention mask. The default
input block has a different parameter layout.
See :ref:`slot-phase-response` for the two-atom test, the corresponding
fairchem operation and the separate AlphaNet scalarization test.

.. note::

   For SpookyNet, the attention shift now uses only atoms of the same
   molecule. Older batched predictions can change with the same weights.
   See :ref:`spookynet-isolation` for an isolated check and
   :ref:`residual-response` for the Bernstein distance derivatives.

Selection guidelines
--------------------

**Baseline / tutorial**
    SchNet — minimal dependencies, charge-aware stacks available.
    PaiNN — Cartesian scalar and vector features; energy from :code:`SimpleReadout`, dipole and polarizability from the shared tensor heads.
    REANN — invariant embedded-atom densities with recursive orbital coefficients. Charges and dipoles use the shared readout; polarizability is :code:`DerivativePolarizability`.
    EquiREANN — the same density, with the neighbor's Cartesian orbital passed at each coefficient update. The latent stays invariant, so the same readout and response heads apply.
    DimeNet — directional messages with Bessel RBF; invariant node states.
    DimeNet++ — same stack with the Hadamard bottleneck when the bilinear tensor is expensive.
    GemNet-T — directional triplets at the receiver, one cutoff, conservative forces.
    GemNet-Q — the same stack plus dihedral quadruplets on a longer interaction cutoff.
    SpinConv — edge messages on a source-centered sphere, pooled around the bond. Default forces hold interpolation weights fixed. See :ref:`SpinConv interpolation <spin-projection-response>` for the differentiable option.
    M3GNet — three-body bonds at the receiver plus a gated graph convolution. The graph cutoff is longer than the three-body cutoff.
    CHGNet — the same cutoff split on an explicit bond graph. The magnetic-moment magnitude is read from the latent before the last atom convolution.

**Production QM-labeled clusters with charge and solvent**
    PhysNet or SpookyNet — long-range electrostatics, optional dispersion layers.

**Maximum accuracy on diverse geometries**
    BOTNet, MACE, NequIP, Allegro, Nequix, EQNorm, Equiformer, EquiformerV2, EquiformerV3, E2Former, E2Former-V2, E2Former-LSR, So3krates, PaiNN, EquFlash, EquFlashV2, FACTO, GRACE, or Geodite — equivariant message passing; tune cutoff and depth.
    BOTNet is the body-ordered two-body convolution from the same design space as MACE (cutoff 4 Å, polynomial envelope order 6). MACE adds the symmetric product inside each layer.
    NequIP is the E(3) tensor-product convolution (cutoff 5 Å, 4 layers, :math:`\ell_{\max}=1`, 8 Bessel functions in the default stack). Chemical embedding and the energy head stay outside the Core.
    Allegro keeps that tensor product local to each center: layers raise body order without enlarging the cutoff, which is the stack to prefer when the system is large and a growing receptive field is unnecessary.
    Nequix is the simplified stack from Koker and Smidt: one-hot species, polynomial cutoff ``p = 6``, and RMSNorm. It is a separate Core from :code:`nequip`.
    EQNorm keeps a tensor state and a scalar accumulator (cutoff 6 Å, 4 layers, :math:`\ell_{\max}=3`, 8 trainable Bessel functions in the published stack). The one-hot species, the radial window, and the energy head stay outside the Core. With ``message_envelope: true``, Core ``polynomial_p`` stays 6 so the second window matches ``cutoff_fn: nequip``.
    FACTO keeps learned scalar and tensor state on the atoms (presets ``S`` through ``XL``).
    The :download:`three-block FACTO recipe <../../../enerzyme/config/recipe_facto.yaml>`
    includes the isolated-atom reference and uses two tensor degrees.
    See :file:`test/recipe_models/test_recipe_facto.py` for the parameter mapping from
    a matching native configuration.
    GRACE is the graph atomic cluster expansion (presets ``1L`` / ``2L`` and the Finnis–Sinclair student). Chemical embedding and the energy head stay outside the Core.
    Geodite-MP is SiLU attention and inner products (192 channels, 4 layers, :code:`lmax` 2, 6 Å, eV). The Bessel basis, covalent window, isolated-atom residual, bias-free readout, and screened ZBL stay outside the Core. :code:`lmax` stops at 4.
    PaiNN keeps equivariance in Cartesian vectors (cutoff 5 Å, 3 interactions, 20 Bessel functions in the paper) and is the path for dipole and polarizability spectra.
    ViSNet adds an edge state and runtime vector rejection on that same Cartesian pair (MD17: 9 layers, 8 heads, 256 channels, ``lmax`` 2, 5 Å). The dipole heads read the ``l = 1`` slice.
    QuinNet is the earlier quintuple stack on that same edge state (aspirin example: 5 layers, 8 heads, 256 channels, ``l = 2``, 5 Å). A learned ratio mixes the six body-order channels. The dipole heads read the ``l = 1`` slice.
    LEFTNet keeps equivariance in a local Cartesian frame (4 layers, 32 radial functions, 5 Å). Local substructure encoding and the frame transition stay in the Core. The species table, the ``exp(-r)`` basis, and the energy head stay outside.
    AlphaNet adds a rotary phase and a temporal matrix-product state on that frame (3 layers, 96 Bessel functions, 16 heads in the reference config). The default frame transition is the rotationally equivariant Euclidean norm.
    EquFlash keeps equivariance in an e3nn irrep stack (cutoff 6 Å, XPLOR from 5.5 Å, 10 convolutions, lmax 3, 8 Bessel functions in the released config).
    EquFlashV2 is the channelwise Clebsch–Gordan stack on that same Bessel / XPLOR window.
    Equiformer uses SO(3) graph attention (default MD17-style stack with ``ExpNormalSmearing``
    and :code:`output_mode: feature` emitting full irreps plus :code:`feature_irreps`;
    production default is :code:`SimpleReadout` with :code:`head_type: two_layer` after 0e
    extract, optional :code:`EquiformerGraphAttentionReadout`); prefer smaller irreps /
    fewer layers for enzyme-scale clusters. EquiformerV2 uses SO(2)-reduced attention
    (default :code:`GaussianRBF` with SchNet width / no RBF envelope + :code:`atom_feature` / :code:`atom_sphere_feature`)
    and scales more easily to higher :code:`lmax` with truncated :code:`mmax`.
    EquiformerV3 adds merged LN, SwiGLU-S², and smooth-cutoff attention on the same
    latent contract (default :code:`norm_type: merge_layer_norm`,
    :code:`attn/ffn_activation: sep-merge_gates2_swiglu`, :code:`use_envelope: true`).
    So3krates uses dual-stream geometric attention
    (invariants + SPHC; default :code:`BernsteinRBF` + :code:`architecture: so3krates`).
    Charge/dipole use shared readouts outside the Core. Numerical fidelity against the
    official Equiformer MD17 path is covered by :code:`test/parity/test_equiformer_parity_*.py`
    (operator / latent / direct E·F / gradient checks — not the production SimpleReadout stack);
    EquiformerV2 ops/blocks by :code:`test/parity/test_equiformer_v2_parity_*.py`;
    EquiformerV3 ops/blocks by :code:`test/parity/test_equiformer_v3_parity_*.py`;
    E2Former Wigner-6j / SO2 TP by :code:`test/parity/test_e2former_parity_ops.py`;
    TACE spherical / Cartesian by :code:`test/parity/test_tace_parity_ops.py`;
    So3krates by :code:`test/parity/test_so3krates_parity_ops.py`.

**Active learning with force variance**
    Any architecture with :code:`ShallowEnsembleReduce` or :code:`committee_size` > 1.

**Not for production yet**
    AllScAIP — experimental Enerzyme adaptation; see warning above.

Spin and charge
---------------

Charge-aware stacks need :code:`Q` (and often :code:`ChargeConservation`). SpookyNet-style models may use :code:`ElectronicEmbedding` for :code:`charge` and :code:`spin` (:code:`S` / multiplicity). Match simulation :code:`System.charge` and :code:`multiplicity` to training data conventions.

Reference configs
-----------------

Full multi-architecture examples: :code:`enerzyme/config/train.yaml`. Enable one :code:`FF` entry at a time when starting (:code:`active: true`).

NSE and flow matching
---------------------

Neural Spin Equilibration (:code:`NSEReadout` / :code:`NeuralSpinChargeEquilibration`) lives in shared layers outside Core. Existing architectures expose :code:`output_mode: feature` so Core emits :code:`atom_feature` for modular Q/S heads.

:code:`architecture: uma_flow_qs` uses continuous-flow charge/spin generation on top of the UMA Core. Install :code:`pip install -e ".[flow]"` for :code:`torchdiffeq`, plus fairchem. Example layer stacks: :code:`enerzyme/config/uma_qs_layers_example.yaml` and :code:`enerzyme/config/uma_flow_qs_layers_example.yaml`.
