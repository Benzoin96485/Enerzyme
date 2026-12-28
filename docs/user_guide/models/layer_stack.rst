Layer Stack
===========

Enerzyme builds models as ordered **layers** rather than monolithic classes. The :code:`architecture` name selects a :code:`Core`; pre- and post-core layers handle geometry, embeddings, physics, and output reductions.

See :doc:`math/layers` for the equations behind geometry, embeddings,
radial functions, energy corrections and derivatives. The
:doc:`recipe_operators` index covers instructions inside a Core.

Registered layers
-----------------

From :code:`enerzyme/models/layers/`:

**Geometry**
    :code:`DistanceLayer`, :code:`RangeSeparationLayer`, :code:`RadiusGraphLayer`

**Cutoff / envelopes**
    Transition functions and :code:`PolynomialEnvelope` / :code:`DimeNetEnvelope` /
    :code:`C3CutoffEnvelope` in :code:`enerzyme/models/mp/basis/envelope.py` and the registered layers in :code:`enerzyme.models.layers`.

**Radial basis**
    :code:`GaussianRBFLayer` (``flavor``: PhysNet / SchNet / esen / alignn / spinconv / gemnet-oc; optional ``apply_cutoff_fn``; ``basis_width_scalar`` for spinconv; ``envelope_exponent`` for gemnet-oc), :code:`ExponentialGaussianRBFLayer`, :code:`ExponentialBernsteinRBFLayer`, :code:`BesselRBFLayer` (``flavor``: default / dimenet / painn / equflash / nequip / esen / gemnet), :code:`SphericalBesselRBFLayer` (M3GNet ``j_l`` stack, width ``max_l * num_rbf``, no envelope), :code:`BernsteinRBFLayer`, :code:`SincRBFLayer`. Cutoff key :code:`nequip` is the polynomial envelope (``p = 6``) that Nequix and EQNorm multiply onto the equflash Bessel basis. Bessel flavor :code:`nequip` is the separate mir-group basis, with that envelope already inside the layer.

    :code:`HybridExpSincRBFLayer` learns exponential and sinc channels on
    softened distances. For example, replace the Gaussian RBF entry
    in the SchNet layer list with this entry and retrain the model.

    .. code-block:: yaml

       - name: HybridExpSincRBF
         params: {r0: 0.12}

    The layer inherits ``cutoff_sr`` and ``num_rbf`` from the model.
    Use an even width of at least four. The layer applies its own C3
    envelope. The same basis operates on moving centers in :doc:`tucip`.

**Embeddings**
    :code:`RandomAtomEmbedding`, :code:`OneHotAtomEmbedding` (Nequix and EQNorm species vocabulary), :code:`NuclearEmbedding`, :code:`ElectronicEmbedding`, :code:`ChargeSpinEmbedding` (SO3LR-style), :code:`ScalarDenseEmbedding`, :code:`GatherAtomEmbedding` (optional :code:`scale_by_sqrt_count` for SO3LR)

**Core**
    Architecture-specific message passing (:code:`Core` with :code:`architecture` in Modelhub)

**Physics / post-processing**
    :code:`AtomicAffine`, :code:`ChargeConservation`, :code:`ElectrostaticEnergy` (flavors: SpookyNet / PhysNet / SO3LR), :code:`EwaldElectrostaticEnergy`, :code:`AtomicCharge2Dipole`, :code:`GrimmeD3Energy`, :code:`GrimmeD4Energy`, :code:`TSQDODispersionEnergy` (SO3LR; not Grimme), :code:`ZBLRepulsionEnergy` (optional :code:`switch_off` for SO3LR)

**Output**
    :code:`EnergyReduce`, :code:`Force`, :code:`ShallowEnsembleReduce`

**Readouts**
    :code:`SimpleReadout` — per-atom MLP over scalar features. :code:`head_type: two_layer` accepts :code:`pyramidal: true` (hidden width ``max(n_out, F // 2)``) or :code:`dim_hidden`. With equivariant Cores
    that set :code:`feature_irreps`, it extracts even-scalar (:code:`0e`) channels first,
    then applies :code:`dense` / :code:`residual_*` / :code:`two_layer` / :code:`mlp` / :code:`gated` heads.
    :code:`head_type: gated` is the M3GNet atomic head (parallel SiLU MLP times a sigmoid gate).
    :code:`head_type: mlp` is a stack of dense hidden layers plus a linear property
    head (DimeNet output blocks; :code:`num_hidden_layers`, optional :code:`use_bias_out: false`).
    Use :code:`head_type: equiformer_linear_rs` for the official Equiformer MD17 scalar
    energy MLP (:code:`LinearRS` → :code:`normalize2mom(SiLU)` → :code:`LinearRS`).
    :code:`EquiformerGraphAttentionReadout` — separate GraphAttention head over full
    irreps + graph edges (not mixed into SimpleReadout); use when you want an
    attention-style multi-field atomic scalar head.
    :code:`HirshfeldReadout` — SO3LR Hirshfeld-ratio head (``ha`` for TS–QDO).
    Partial charges use :code:`SimpleReadout(Qa)` + :code:`AtomicAffine` with
    fixed unit scale (element shift ≡ SO3LR ``Emb(Za)`` bias).
    Equiformer-series external readouts (including LinearRS / GraphAttention /
    :code:`EquiformerV2FeedForwardReadout`) accept :code:`shallow_ensemble_size`
    by widening the last linear layer.

Periodic electrostatics
-----------------------

Use ``EwaldElectrostaticEnergy`` for a cell that is periodic in all three
directions. It uses conducting boundary conditions and includes a uniform
neutralizing background when the cell carries net charge. Provide the three
lattice vectors as rows of ``cell`` and set all three ``pbc`` flags to true.

Set the neighbor search radius to cover both the model's short-range cutoff
and the Ewald real-space cutoff (``cutoff_real``). The directed neighbor list
must include periodic images, including images of the same atom.
``k_cutoff`` sets the reciprocal-space radius in inverse position units.
See :doc:`../data/datahub_reference` for the cutoff neighbor list settings.

Set ``use_fused_ewald: true`` in the layer's ``params`` to evaluate one
member of each reciprocal pair and double its contribution. The spherical
cutoff, self term and neutralizing background stay unchanged. The optional
path also shares trigonometric values across eager derivatives. Position
and cell gradients assume fixed real-space image and reciprocal mode
membership. See ``test/fixtures/validation/ewald_program.json`` for
single-layer measurements with force and stress losses.

Compiling energy and force predictions
--------------------------------------

For inference, call ``model.eval()`` and then ``torch.compile(model)``. The
compiled model evaluates the energy and computes conservative forces through
the captured operations. A pipeline with data-dependent topology can compile
in several pieces. The returned energy supports a subsequent
``out["E"].sum().backward()``.

In PyTorch 2.13, an additional external backward with ``retain_graph=True``
can reject dynamically shaped Inductor partitions after force evaluation.
Use the reusable-buffer setting around that extra backward when available.

.. code-block:: python

    from torch._functorch import config

    with config.patch(donated_buffer=False):
        grad_R, = torch.autograd.grad(out["E"].sum(), out["Ra"], retain_graph=True)

To fit forces, call ``model.train()`` before evaluating the compiled model.
Enerzyme uses a functional coordinate derivative so that gradients of the
force loss can reach the model parameters. A fully traceable pipeline also
supports ``torch.compile(model, fullgraph=True)``.

Typical charge-aware stack
--------------------------

.. code-block:: yaml

    layers:
      - name: RangeSeparation
      - name: ExponentialBernsteinRBF
      - name: NuclearEmbedding
      - name: ElectronicEmbedding
        params:
            attribute: charge
      - name: Core
        params:
            num_modules: 6
            shallow_ensemble_size: 10
      - name: AtomicAffine
      - name: ChargeConservation
      - name: ElectrostaticEnergy
        params:
            flavor: SpookyNet
            dielectric_constant: 10.0
      - name: AtomicCharge2Dipole
      - name: EnergyReduce
      - name: ShallowEnsembleReduce
        params:
            var: [E]
            train_only: true
      - name: Force
      - name: ShallowEnsembleReduce
        params:
            var: [E, Fa]
            eval_only: true

Layer ordering matters
----------------------

1. Build geometric features (range separation, RBFs)
2. Embed atoms and optional scalar features
3. Message passing (:code:`Core`)
4. Normalize atomic outputs (:code:`AtomicAffine`)
5. Enforce physics (charge conservation, electrostatics, dispersion)
6. Reduce to molecular properties (:code:`EnergyReduce`)
7. Optional ensemble statistics
8. Analytic forces via autograd (:code:`Force`)

Predicting an energy with a fixed reference
---------------------------------------------

``EnergyReduce`` accepts two optional constants. For a learned atomic
output :math:`e_i` (``Ea``), other atomic contributions :math:`u_{ki}`
(fields such as ``E_zbl_a``), and a structure :math:`b`, it returns

.. math::

   \tilde e_i = s e_i + \sum_k u_{ki},\qquad
   E_b = m + \sum_{i\in b}\tilde e_i,\qquad
   F_j = -\nabla_{R_j} E_b.

The returned ``Ea`` contains :math:`\tilde e_i`. The scale :math:`s`
(``atomic_scale``) applies only to the incoming ``Ea``. The offset
:math:`m` (``molecular_shift``) is added once per structure and output
channel. It leaves forces unchanged. A nonzero offset breaks additivity
when two independent structures are represented as one. Reserve it for
weights fitted with that convention. Use ``AtomicAffine`` for reference
energies per element.

.. code-block:: yaml

   - name: EnergyReduce
     params:
         atomic_scale: 5.807830333709717
         molecular_shift: -406737.53125
   - name: Force

These constants reproduce the published TorchMD-ET aspirin convention.
Omitting both preserves the original sum and checkpoint layout. Explicit
constants are fixed scalar buffers. With ``accumulation_precision: float64``
the reduction also evaluates the scaling and shift in double precision
before casting the result. A large offset can still hide a small residual
on the final cast. If the layer already produces the target units, leave
the assessment scale and shift at their defaults.

Shared :code:`build_params`
---------------------------

Common keys in :code:`build_params`:

- :code:`cutoff_sr`, :code:`cutoff_lr`, :code:`cutoff_fn`
- :code:`dim_embedding`, :code:`num_rbf`, :code:`max_Za`
- :code:`Hartree_in_E`, :code:`Bohr_in_R`

Layers inherit these unless :code:`params` overrides them.

Monitoring energy terms
-----------------------

Optional :code:`Trainer.Monitor` lists terms such as :code:`E_ele` (electrostatic), :code:`E_disp` (D3/D4), :code:`E_zbl` for debugging layer contributions during training.

UMA and modular readouts
------------------------

With :code:`architecture: uma_qs`, the Core returns atom-level embeddings; attach :code:`SimpleReadout` / :code:`HierachicalReadout` and optional :code:`SpinConservation` in the Modelhub :code:`layers` list rather than embedding prediction heads inside the Core.

Equivariant feature contract and Equiformer readouts
----------------------------------------------------

Equivariant Cores may emit a flat irreps tensor as :code:`atom_feature` and advertise
layout via :code:`feature_irreps` (e.g. :code:`"64x0e+32x1e"`). :code:`dim_feature_out` is the
**0e channel count** used by scalar MLP readouts. :code:`SimpleReadout` extracts those
0e channels (identity when :code:`feature_irreps` is absent). For a GraphAttention
energy/charge head, swap in :code:`EquiformerGraphAttentionReadout` (see FF09 comments
in :code:`train.yaml`).

eSCN and modular readouts
-------------------------

With :code:`architecture: escn`, the native paper eSCN Core returns :code:`atom_feature`
as spherical :code:`l=0` scalars (advertised as :code:`feature_irreps: "Cx0e"`) and
:code:`atom_sphere_feature` (full SH coefficients, shape :code:`(N, (lmax+1)^2, C)` —
not e3nn-flat; reduced :code:`mmax` applies only inside edge SO(2) messages). Default
stacks use :code:`SimpleReadout` → :code:`EnergyReduce` → :code:`Force` for
energy-conserving forces, which needs differentiable edge frames / Wigner-D in
:code:`enerzyme.models.mp.equivariant.rotation` (unlike fairchem v1, which detached frames for a
direct force head). Opt-in :code:`SphereSampleReadout` integrates
:code:`atom_sphere_feature` over fixed S² samples (Passaro & Zitnick energy-head
pattern) into any named atomic scalar fields (:code:`Ea`, :code:`Qa`, …); use
:code:`vector_output_fields: [Fa]` (and omit :code:`Force`) for the paper-style
direct vector path. See :code:`enerzyme/config/escn_sphere_readout_example.yaml`.

For a spherical field with coefficients :math:`x_{i\ell m}`, the sampled
head computes

.. math::

   z_{is} = \sum_{\ell,m} Y_{\ell m}(p_s)\,x_{i\ell m}, \qquad
   E_i = \sum_s w_s h(z_{is}), \qquad
   v_i = \sum_s w_s g(z_{is})\,p_s .

The original head uses 128 density-scaled Fibonacci points :math:`p_s`
and uniform weights. To evaluate an alternative quadrature, replace
the entire ``SphereSampleReadout`` entry in the example with

.. code-block:: yaml

   - name: SphereSampleReadout
     params:
       output_fields: [Ea, Qa]
       head_type: escn_mlp
       quadrature: lebedev
       num_sphere_samples: 110

This rule uses unit directions with separate weights and integrates
polynomials through degree 17. A SiLU head has no general finite bandwidth.
Its rotation residual can shrink considerably even when the predicted force
also shifts. Check both on held-out configurations. Keep the original rule
for old checkpoints. For a controlled experiment, copy the learned
``scalar_head`` and any ``vector_heads`` into a fresh head and retain its own
quadrature buffers. The optional vector output has no energy-gradient
guarantee. The usual ``Force`` layer differentiates the sampled scalar energy.

eSEN
----

With :code:`architecture: esen`, pre-core layers are :code:`RangeSeparation` (no neighbor cap), :code:`GaussianRBF` (``flavor: esen``, ``apply_cutoff_fn: false``) or :code:`BesselRBF` (``flavor: esen``), and :code:`RandomAtomEmbedding`. The Core returns :code:`atom_feature` (``l=0``) and :code:`atom_sphere_feature`. Energy uses :code:`SimpleReadout` (``head_type: mlp``, ``num_hidden_layers: 2``, ``use_bias_out: true``, SiLU / ``swish``) → :code:`EnergyReduce` → :code:`Force`. The message envelope and the SO(2) blocks stay inside the Core. Example: :code:`enerzyme/config/esen_layers_example.yaml`. :code:`uma_qs` is unchanged and still needs fairchem.

EquiformerV2 / EquiformerV3 and modular readouts
------------------------------------------------

With :code:`architecture: equiformer_v2`, :code:`equiformer_v3`, :code:`dpa4`,
:code:`e2former`, :code:`e2former_v2`, or :code:`e2former_lsr`, the Core returns the same latent pair as eSCN
(:code:`atom_feature` as :code:`l=0` scalars with :code:`feature_irreps: "Cx0e"`, plus
:code:`atom_sphere_feature`). Default stacks use :code:`SimpleReadout` →
:code:`EnergyReduce` → :code:`Force`. Opt-in :code:`EquiformerV2FeedForwardReadout`
applies the paper sphere FFN energy head to :code:`atom_sphere_feature` after an
**EquiformerV2** Core (it looks up :code:`SO3_grid` on that Core and is **not**
wired for :code:`EquiformerV3Core` / :code:`E2FormerCore`; use :code:`SimpleReadout`
with those for now).
With a single resolution and the default separable V2 activation, the
degree-zero output of this head is
:math:`W^{(2)}_0 \operatorname{SiLU}(W_g x_{i00} + b_g) + b^{(2)}`.
The grid branch only supplies higher degrees here. Grid operations inside
the Core require independent checks.
Shared :code:`so3` primitives provide component-normalized
grids, :code:`mmax < lmax` rotate-back rescale, and EquiformerV3 additions
(merged LN, SwiGLU-S², :code:`PolynomialEnvelope` / :code:`GraphSoftmax`).

**EquiformerV3 checkpoint compatibility.** The default ``edge_sign: 1``
uses the displacement from the target to the source image, matching the
`published periodic graph <https://github.com/atomicarchitects/equiformer_v3/blob/a7300c58df683dc99cb48027d5bfd4c887486c48/src/fairchem/core/common/utils.py#L586-L594>`__.
Earlier Enerzyme configurations reversed that vector a second time after
swapping endpoints. The sign affects predictions and is absent from the
weight tensors. For a model trained with the earlier Enerzyme default,
set ``edge_sign: -1`` in the named Core's ``params`` for either block backend.
For a standalone recipe, retain ``sphere.edge_sign: -1`` in its definition.
Keep the edge indices, image offsets and checkpoint tensors unchanged.

E2Former additionally ports Wigner-6j tensor products under
:code:`enerzyme/models/e2former/` and reuses EquiformerV2's S² FFN inside its
transformer blocks. E2Former-V2 keeps the same package and Core class, switching
defaults to SO2/EAAS attention (:code:`attn_type: so2-first-order`) with optional
Triton sparse kernels (:code:`tp_type: QK_alpha+triton`).
:code:`e2former_lsr` extends that package with fragment bipartite long-range
attention (see :doc:`architecture_catalog`).

E2Former-V3 uses ``RangeSeparation`` with ``cutoff_fn: polynomial_p5``,
an unwindowed Gaussian basis, ``RandomAtomEmbedding``, two
``ChargeSpinEmbedding`` layers and ``GatherAtomEmbedding``. The Core consumes
these vectors, the role labels and the short-range graph. The first
message step forms a cutoff-weighted average of degree-specific radial
channels times spherical harmonics. A denominator floor of 1e-8 handles
empty neighbourhoods. Subsequent blocks exchange messages across roles.

``high_sphere_feature`` and ``low_sphere_feature`` have shapes
``[N_high, 9, C_high]`` and ``[N_low, 9, C_low]``. The scalar views
``high_atom_feature`` and ``low_atom_feature`` feed the two independent
``SimpleReadout`` heads inside ``RoleReadout``. This layer restores the original
order with ``atom_restore_index`` before ``EnergyReduce`` and ``Force``.
For a shared property head, ``atom_feature`` provides the scalar rows in
input order with zero padding to the high width. No spherical padding is
needed. Physics layers can be added separately before reduction.

All external Equiformer / EquiformerV2 readouts
(:code:`SimpleReadout` including :code:`equiformer_linear_rs`,
:code:`EquiformerGraphAttentionReadout`, :code:`EquiformerV2FeedForwardReadout`)
accept :code:`shallow_ensemble_size` on the last linear head; pair with
:code:`ShallowEnsembleReduce`. Examples:
:code:`enerzyme/config/equiformer_v2_layers_example.yaml`,
:code:`equiformer_v2_ffn_readout_example.yaml`,
:code:`equiformer_v2_shallow_ensemble_example.yaml`,
:code:`equiformer_v3_layers_example.yaml`,
:code:`dpa4_layers_example.yaml`,
:code:`e2former_layers_example.yaml`,
:code:`e2former_v2_layers_example.yaml`,
:code:`e2former_lsr_layers_example.yaml`,
:code:`equiformer_shallow_ensemble_example.yaml`.

BOTNet
------

With :code:`architecture: botnet` (also :code:`body_ordered` and :code:`body-ordered`), pre-core layers are :code:`RangeSeparation`, :code:`BesselRBF` (``flavor: mace``, ``polynomial_p: 6``), and :code:`RandomAtomEmbedding`. The Bessel layer already applies the polynomial envelope, so :code:`RangeSeparation` does not need a cutoff function. The Core returns stacked equivariant :code:`atom_feature` ``[N, irreps, T]`` when ``output_mode`` is ``layers``. Energy uses :code:`BOTNetEnergyReadout` (linear on each layer, scalar MLP on the last when there are at least two interactions) → :code:`AtomicAffine` → :code:`EnergyReduce` → :code:`Force`. Set :code:`avg_num_neighbors` to the dataset mean. ``variant`` is ``agnostic``, ``element``, or ``residual_element``. Example: :code:`enerzyme/config/botnet_layers_example.yaml`. Published CLI widths are :code:`PUBLISHED_CORE_PARAMS`.

NequIP
------

With :code:`architecture: nequip`, pre-core layers are :code:`RangeSeparation`, :code:`BesselRBF` (``flavor: nequip``, polynomial order ``polynomial_p``, default 6), and :code:`RandomAtomEmbedding`. The Bessel layer already applies the polynomial envelope, so :code:`RangeSeparation` does not need a cutoff function. The Core returns scalar :code:`atom_feature`. Energy uses :code:`SimpleReadout` (bias-free linear matches the NequIP readout) → :code:`AtomicAffine` (per-element scale and shift) → :code:`EnergyReduce` → :code:`Force`. Set Core :code:`avg_num_neighbors` to the dataset mean. Optional Core :code:`preset` is ``S``, ``M``, ``L``, ``XL``, or ``paper``. Example: :code:`enerzyme/config/nequip_layers_example.yaml`.

Allegro
-------

With :code:`architecture: allegro`, pre-core layers are :code:`RangeSeparation`, :code:`BesselRBF` (``flavor: nequip``), and :code:`PairChemicalRadial`. The pair layer embeds the center species and the neighbor species separately and multiplies them by a linear map of the Bessel basis. The Core returns per-edge :code:`edge_feature`. Energy uses :code:`EdgeReadout` (``head_type: variance_preserving``, output ``Eij``) → :code:`EdgeEnergyReduce` (center-atom sum, ``sqrt(avg_num_neighbors)`` and optional ``sqrt(2)``) → :code:`AtomicAffine` → :code:`EnergyReduce` → :code:`Force`. Set :code:`avg_num_neighbors` on :code:`build_params` so the Core and the edge sum share it. Optional Core :code:`preset` is ``tutorial``. Example: :code:`enerzyme/config/allegro_layers_example.yaml`.

Fixed short-range repulsion
~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the LAMMPS metal ZBL screen used by Allegro-OAM-S 0.2, insert this
layer after ``AtomicAffine`` and before ``EnergyReduce``. It works with other
directed pair models too. Include both directions and nonzero periodic
self-images. Exclude zero-distance pairs.

.. code-block:: yaml

   - name: StandardZBLRepulsionEnergy
     params:
       flavor: lammps_metal
       cutoff_sr: 5.0
       envelope_p: 8

Use Å and eV. This flavor fixes the Coulomb constant independently of
``Bohr_in_R`` and ``Hartree_in_E``. The graph radius must cover the chosen
cutoff :math:`R` (``cutoff_sr``). To match OAM-S, set the Bessel layer's
``polynomial_p`` to 8 and use ``order: scale_then_shift`` in ``AtomicAffine``.
The learned scale applies only to the neural energy. See
:ref:`the ZBL equation <eq-layer-energy>` for the fixed coefficients.

The default ``flavor: orb`` uses the sum of covalent radii for its cutoff.

EquFlashV2
----------

With :code:`architecture: equflashv2`, pre-core layers are :code:`BesselRBF` (``flavor: equflash``, prefactor ``2/cutoff``) and :code:`RandomAtomEmbedding`. :code:`RangeSeparation` with :code:`cutoff_fn: xplor` and :code:`cuton` supplies the same radial window as EquFlash. The Core returns flat :code:`atom_feature`. Energy uses :code:`SimpleReadout` (two bias-free linears when ``activate_hidden: false`` and ``use_bias: false``) → :code:`AtomicAffine` (``order: scale_then_shift``) → :code:`EnergyReduce` → :code:`Force`. Example: :code:`enerzyme/config/equflashv2_layers_example.yaml`.

For bilinear gates spanning multiple non-scalar degrees, the preset sets
``copy_major: true`` in both Core mappings ``nonlinear_kwargs`` and
``ff_nonlinear_kwargs``. Each factor then follows its declared e3nn irrep
order under rotation and reflection. Custom Core configurations omitting
these options retain the original layout. See :ref:`equflashv2-gate-witness`
before loading historical weights.

Nequix
------

With :code:`architecture: nequix`, pre-core layers are :code:`BesselRBF` (``flavor: equflash``) and :code:`OneHotAtomEmbedding`. :code:`RangeSeparation` with :code:`cutoff_fn: nequip` multiplies the basis by the NequIP polynomial envelope (``p = 6``). The Core returns even-scalar :code:`atom_feature`. Energy uses :code:`SimpleReadout` (``head_type: dense``, ``use_bias: false``) → :code:`AtomicAffine` (``order: scale_then_shift``) → :code:`EnergyReduce` → :code:`Force`. Example: :code:`enerzyme/config/nequix_layers_example.yaml`. Published MPtrj widths are :code:`PUBLISHED_MP_CORE_PARAMS`.

EQNorm
------

With :code:`architecture: eqnorm`, pre-core layers are :code:`BesselRBF` (``flavor: equflash``, trainable frequencies) and :code:`OneHotAtomEmbedding`. :code:`RangeSeparation` with :code:`cutoff_fn: nequip` multiplies the basis by the polynomial envelope. That cutoff key is fixed at ``p = 6``. The species linear stays in the Core and starts both branches. The Core returns the scalar accumulator as even-scalar :code:`atom_feature`. Energy uses :code:`SimpleReadout` (``head_type: variance_preserving``, hidden width ``F / 2``, bias-free SiLU) → :code:`AtomicAffine` (``order: scale_then_shift``) → :code:`EnergyReduce` → :code:`Force`. ``normalization: constant`` divides each message by ``sqrt(avg_num_neighbors)`` (MPtrj uses 61.84). ``normalization: degree`` divides the aggregated message by the square root of the receiver degree. ``message_envelope: true`` multiplies the polynomial window onto the tensor-product output a second time. Core ``polynomial_p`` is that second window and is read only in this mode, so keep it at 6 to match ``cutoff_fn: nequip``. The checked-in stack is small. Published widths are :code:`PUBLISHED_MPTRJ_CORE_PARAMS`, :code:`PUBLISHED_MAX_CORE_PARAMS` (the second envelope), and :code:`PUBLISHED_OMAT_CORE_PARAMS` (degree normalization). Example: :code:`enerzyme/config/eqnorm_layers_example.yaml`.

.. _penne-stack:

PENNe and virtual charges
-------------------------

:code:`RangeSeparation` and :code:`RandomAtomEmbedding` provide the short
graph and scalar embedding. :code:`VirtualSiteEmbedding` learns the initial
core charge, polarizability and diffuse width by species. For the paper input,
map the dataset's per-atom **resonant charges** to :code:`Q_init_a` and
set :code:`require_resonant: true` on this layer. These are formal charges
averaged over allowed resonance structures for each molecular graph. Compute
them from topology before training, for example with msys. Their sum must
match :code:`Q` for each structure. The check sums in float64 and accounts
for rounding of individual float32 charges within that structure. It leaves
the supplied charges unchanged. The default accepts missing values and
uses :code:`Q/N`, or zero when both inputs are absent. This approximation
loses fragment charge information, especially in neutral ion pairs. Keep
the :code:`Qa` target separate.

The Core exposes :code:`atom_feature` (N × 64), :code:`atom_vector_feature`
(N × 3 × 8) and :code:`charge_feature` (N). :code:`VirtualSiteReadout`
returns local :code:`Ea`, :code:`Qa`, :code:`core_charge`, the charge of
each site :code:`site_charge` (N), :code:`site_offset` (N × 4 × 3),
:code:`atomic_alpha`, :code:`C6` and :code:`E_mbd_a`. The separate
:code:`Embd` sum supports direct supervision against molecular many-body
dispersion references. :code:`DrudeEnergy` adds :code:`E_ele_a` and
:code:`E_pol_a` and exposes the induced displacement :code:`drude_offset`.
:code:`SoftenedDispersionEnergy` adds :code:`E_disp_a`. :code:`EnergyReduce`
includes each atomic term once and :code:`Force` differentiates the sum.

* For isolated structures, supply both directions up to 6 Å. A full list also
  works. Each physical layer accounts for all pairs within each structure
  independently of the message list. The cost is quadratic. Use
  :code:`pair_chunk` on either layer to tune the number of pairs per tile.
* For 3D periodic systems, supply :code:`cell`, :code:`pbc` and both
  directions of the image list with Cartesian :code:`offsets`. The default
  list must cover 9 Å. In general use at least the maximum of :code:`cutoff_sr`,
  :code:`split + 1.6` (the two displacement caps) and :code:`dispersion_cutoff`.
  For the paper's water and liquid protocol, increase the dispersion cutoff
  and neighbor radius to 11 Å. The uniform tail correction contributes to
  energy only. Set :code:`density_tail: false` to omit it.
* The periodic far field uses an FFT u-series mesh with sixth-order cardinal
  B-splines. The paper used CubeS2. The zero mode is omitted. Prefer neutral
  periodic cells and check convergence by reducing :code:`mesh_spacing`
  from its default of 0.8 Å. Slab and wire boundary conditions are unsupported.
* Drude relaxation uses Anderson mixing (depth 8), a maximum site displacement
  residual of 0.0001 Å and a 64-step limit. Nonconvergence raises an error.
  Tighten :code:`scf_tol` and use float64 for numerical derivative checks.

PaiNN and Cartesian tensor heads
--------------------------------

With :code:`architecture: painn`, pre-core layers are :code:`BesselRBF` (``flavor: painn``, ``apply_cutoff_fn: false``) and :code:`RandomAtomEmbedding`. :code:`RangeSeparation` with :code:`cutoff_fn: cosine` supplies the filter window. The Core returns :code:`atom_feature` ``[N, F]`` and :code:`atom_vector_feature` ``[N, 3, F]``. Energy uses :code:`SimpleReadout` → :code:`EnergyReduce` → :code:`Force`. Dipole and polarizability are post-core layers :code:`EquivariantDipole` and :code:`EquivariantPolarizability`; they read the same latents and :code:`Ra`. Charge-only dipoles remain :code:`SimpleReadout(Qa)` + :code:`AtomicCharge2Dipole`. Center coordinates in the dataset when the tensor reference frame should be the center of mass. Examples: :code:`enerzyme/config/painn_layers_example.yaml`, :code:`painn_spectra_layers_example.yaml`.

With :code:`architecture: et` (aliases :code:`torchmd-et` and :code:`equivariant-transformer`), pre-core layers are :code:`ExpNormalSmearing` (``trainable: false``) and :code:`RandomAtomEmbedding`. :code:`RangeSeparation` with :code:`cutoff_fn: cosine` supplies the second window. The basis already contains a cosine window. ``vector_cutoff: true`` multiplies that window onto the attention values; ``false`` multiplies it onto the attention score, which is the 2022 paper. The Core returns the same Cartesian pair as PaiNN, so :code:`EquivariantDipole` and :code:`EquivariantPolarizability` apply. Energy uses :code:`SimpleReadout` (``head_type: two_layer``, ``pyramidal: true``) → :code:`EnergyReduce` → :code:`Force`. The MD17 widths are 6 layers, 8 heads, 128 channels, 32 radial functions, and 5 Å. QM9 is 8 layers, 256 channels, and 64 radial functions. Example: :code:`enerzyme/config/et_layers_example.yaml`.

With :code:`architecture: visnet` (aliases :code:`vis-net` and :code:`vis_net`), the pre-core layers are the same :code:`ExpNormalSmearing` and :code:`RandomAtomEmbedding`. :code:`cutoff_fn: cosine` is the attention-score window. The basis already contains one cosine window. ``lmax: 2`` is the MD17 setting. The Core still returns Cartesian :code:`atom_vector_feature` ``[N, 3, F]``, the ``l = 1`` slice, plus :code:`atom_l2_feature` ``[N, 5, F]``. :code:`EquivariantDipole` and :code:`EquivariantPolarizability` apply. ``lmax: 1`` omits the ``l = 2`` field. Energy uses :code:`SimpleReadout` (``head_type: two_layer``, ``pyramidal: true``) → :code:`EnergyReduce` → :code:`Force`. The MD17 widths are 9 layers, 8 heads, 256 channels, 32 radial functions, and 5 Å, with ``vertex_type: none`` and ``vecnorm_type: none``. QM9 uses 512 channels, 64 radial functions, and ``vecnorm_type: max_min``. Example: :code:`enerzyme/config/visnet_layers_example.yaml`.

With :code:`architecture: visnet_pima`, use :code:`RangeSeparation`,
:code:`ExpNormalSmearing` and :code:`RandomAtomEmbedding` before the Core.
:code:`cutoff_sr` controls ViSNet. :code:`cutoff_lr` controls PIMA on the
original :code:`idx_i`, :code:`idx_j` and :code:`vij_lr`. The Core requires
:code:`lmax: 1`. To use scalar and vector features from a preceding model,
replace the species lookup with a producer of :code:`atom_embedding`
``[N, F]`` and :code:`atom_vector_embedding` ``[N, 3, F]``, and turn off
:code:`neighbor_embedding`. Keep their coordinate dependence in the graph
when fitting forces. Missing input vectors start at zero.
Use ``pima_switch_width`` on the Core to taper the full matrix over
the last part of its radius. Zero keeps a hard cutoff. See the
:ref:`boundary checks <recipe-switch-controls>` for the trade-off.

The reusable :code:`EquivariantScalar` layer reads :code:`atom_feature` and
:code:`atom_vector_feature` of the same widths. Its first gate halves the
width and the second emits :code:`Ea`, with an optional
:code:`shallow_ensemble_size` axis. Follow it with :code:`EnergyReduce` and
:code:`Force`. Add any species reference energies separately.

Use this head after a Core that returns both degree-one and degree-two
features. This example reproduces the structure of the Microsoft ViSNet
scalar head. For TorchMD-ET omit ``include_l2``.

.. code-block:: yaml

   - name: EquivariantScalar
     params:
       include_l2: true
       keep_terminal_gate: true
   - name: EnergyReduce
   - name: Force

For each atom stack the three vector rows and, if requested, the five
degree-two rows into :math:`V`. Both blocks must have the same channel
width as the scalar :math:`s`. Each gate acts by

.. math::

   n_c &= \left\|(VW_n)_{:c}\right\|_2, \qquad
   (s',g) = \operatorname{MLP}([s,n]),\\
   V'_{:c} &= g_c (VW_v)_{:c} .

The first gate applies SiLU to :math:`s'`. The second emits the scalar
energy. Both :math:`W` maps have no bias. Rotating either angular block
preserves :math:`n`. The default drops the final vector output. Use
``keep_terminal_gate`` when importing weights that carry its projection
and gate. Their contribution :math:`0\sum_{m,c} V'_{mc}` keeps zero
derivatives connected to those parameters, which matters for optimizers
with weight decay. The switches default to false.

With :code:`architecture: freecg` (aliases :code:`free-cg` and :code:`free_cg`), the pre-core layers are the same :code:`ExpNormalSmearing` and :code:`RandomAtomEmbedding`. The preset uses the ViSNet embedding and keeps ``lmax: 2``. ``num_groups: 8`` splits the 256 channels into groups before the sparse ``1o`` / ``2e`` product. ``shuffle_scale: 1.5`` rolls channels forward by ``1.5 * F / G``. ``attention_enhancer: linear`` is the released head projection; ``max`` is the channel maximum in Eq. 8. Energy still uses :code:`SimpleReadout` (``head_type: two_layer``, ``pyramidal: true``) → :code:`EnergyReduce` → :code:`Force`. The Cartesian ``l = 1`` slice stays in :code:`atom_vector_feature`, so :code:`EquivariantDipole` and :code:`EquivariantPolarizability` apply. Example: :code:`enerzyme/config/freecg_layers_example.yaml`.

With :code:`architecture: quinnet` (aliases :code:`quin-net` and :code:`quin_net`), the pre-core layers are the same :code:`ExpNormalSmearing` (``trainable: false``) and :code:`RandomAtomEmbedding`. :code:`cutoff_fn: cosine` is the attention-score window. The basis already contains one cosine window. The angular state is fixed at ``l = 2``. The Core returns Cartesian :code:`atom_vector_feature` ``[N, 3, F]`` and :code:`atom_l2_feature` ``[N, 5, F]``. :code:`EquivariantDipole` and :code:`EquivariantPolarizability` apply. Energy uses :code:`SimpleReadout` (``head_type: two_layer``, ``pyramidal: true``) → :code:`EnergyReduce` → :code:`Force`. The aspirin example is 5 layers, 8 heads, 256 channels, 32 radial functions, and 5 Å, with ``distance_influence: both``. Example: :code:`enerzyme/config/quinnet_layers_example.yaml`.

With :code:`architecture: visnet_lsrm` (aliases :code:`visnet-lsrm`, :code:`visnet_lsr`, and :code:`visnet-lsr`), the pre-core layers are the same :code:`ExpNormalSmearing` and :code:`RandomAtomEmbedding`. The preset uses the ViSNet short-range blocks. It returns :code:`atom_feature` ``[N, 2F]`` and :code:`atom_vector_feature` ``[N, 3, 2F]`` after concatenating the short-range state with the fragment long-range state. ``cutoff_lr`` is the atom–fragment cutoff (9 Å in the MD22 script) and is not a second :code:`RangeSeparation`. ``fragment_mode: precomputed`` reads :code:`cluster_ids`. ``kmeans`` and ``spectral`` assign fragments online. Energy still uses :code:`SimpleReadout` (``head_type: two_layer``, ``pyramidal: true``) on the concatenated invariant → :code:`EnergyReduce` → :code:`Force`. Example: :code:`enerzyme/config/visnet_lsrm_layers_example.yaml`.

With :code:`architecture: tensornet2`, the pre-core layers are the same :code:`ExpNormalSmearing` and :code:`RandomAtomEmbedding` used by TensorNet. The Core returns the TensorNet latents plus ``charge_channels`` ``[N, (L+1) q]``. Every channel sums to the molecular total charge ``Q``. Energy is :code:`SimpleReadout` plus :code:`WeightedCoulombEnergy` (AIMNet-damped, weighted over charge channels), then :code:`EnergyReduce` and :code:`Force`. ``layer_weights: [1, 2, 3]`` is the default for two interaction layers. Its length must divide ``(L+1) q``; a mismatch fails when the model is built. A channel whose weights are all zero is still shifted so that it sums to ``Q``. A length-``N`` ``Q`` has to repeat the same molecular total on every atom of that molecule. ``pairs: all_to_all`` ignores periodic images. A periodic reaction field uses ``pairs: directed``, ``cutoff``, and ``reaction_field: true``. AceFF-2-OMOL adds :code:`StandardZBLRepulsionEnergy` on the short-range list. Set ``Hartree_in_E: 27.211386245988`` on those pair layers when energies are in eV. Example: :code:`enerzyme/config/tensornet2_layers_example.yaml`.

With :code:`architecture: tensornet`, pre-core layers are :code:`ExpNormalSmearing` (``trainable: false``) and :code:`RandomAtomEmbedding`. :code:`RangeSeparation` with :code:`cutoff_fn: cosine` supplies the second window. The basis already contains a cosine window, so the Core's extra multiply matches TorchMD-Net. The built-in range layer inserts missing self pairs at ``r = 0`` before the expansion. It returns ``atom_feature`` ``[N, F]``, ``atom_vector_feature`` ``[N, 3, F]`` (the skew part), and ``atom_tensor_feature`` ``[N, 3, 3, F]``. Energy uses :code:`SimpleReadout` (``head_type: two_layer``, ``pyramidal: true``) → :code:`EnergyReduce` → :code:`Force`. ``Q`` is an optional molecular total charge; the default factor is ``1 + 0.1 Q``. The rMD17 widths are 2 interactions, 128 channels, 32 radial functions, and 4.5 Å. Example: :code:`enerzyme/config/tensornet_layers_example.yaml`.

REANN
-----

With :code:`architecture: reann`, the only pre-core layers are :code:`RangeSeparation` and :code:`RandomAtomEmbedding`. The Core owns the Gaussian orbitals, the squared cosine window, and the coefficient iterations. It returns invariant :code:`atom_feature` ``[N, n_orbit]``. Energy uses :code:`SimpleReadout` (``head_type: mlp``, ``hidden_dims: [128, 128]``, ``relu_like``) → :code:`EnergyReduce` → :code:`Force`. ``num_iterations: 0`` drops the coefficient updates. ``elemental: true`` with ``atomic_numbers`` gives one update network per species. Dipoles are :code:`SimpleReadout(Qa)` and :code:`AtomicCharge2Dipole`. Polarizabilities are :code:`DerivativePolarizability`; ``variant: paper`` is Eqs. 9–11 and ``variant: repo`` is the released three-head product. ``Ra`` has to require grad. Examples: :code:`enerzyme/config/reann_layers_example.yaml`, :code:`reann_response_layers_example.yaml`.

EquiREANN
---------

With :code:`architecture: equireann`, the pre-core layers are the same :code:`RangeSeparation` and :code:`RandomAtomEmbedding`. The preset shares REANN orbital-density components. It returns the same invariant :code:`atom_feature` ``[N, n_orbit]``. Each iteration updates the orbital coefficients and adds the neighbor's aggregated Cartesian orbital, scaled by the squared cosine window, before rebuilding the density. ``num_iterations: 0`` leaves that orbital unpassed. Energy uses :code:`SimpleReadout` (``head_type: mlp``, ``hidden_dims: [32, 32]``, ``relu_like``) → :code:`EnergyReduce` → :code:`Force`. The coefficient network in the checked-in stack is ``tanh_like`` without LayerNorm. Dipoles and polarizabilities reuse the REANN response layers. ``Ra`` has to require grad for the polarizability. Example: :code:`enerzyme/config/equireann_layers_example.yaml`.

NewtonNet
---------

With :code:`architecture: newtonnet`, pre-core layers are :code:`BesselRBF` (default flavor, ``apply_cutoff_fn: false``) and :code:`RandomAtomEmbedding`. The Core multiplies the polynomial envelope, so :code:`RangeSeparation` only supplies the hard cutoff. It returns :code:`atom_feature` ``[N, F]``, :code:`atom_vector_feature` ``[N, 3, F]``, and :code:`latent_force` ``[N, 3]``. ``variant: paper`` keeps a separate displacement. ``variant: repo`` is the current THGLab interaction, and ``latent_force`` is then the channel sum of the force features. Energy uses :code:`SimpleReadout` (``head_type: mlp``, ``hidden_dims: [128, 64]``) → :code:`EnergyReduce` → :code:`Force`. The polynomial order is 9. ``layer_norm`` normalizes invariant features only. The direction loss is removed when another architecture is loaded. Dipoles and polarizabilities reuse :code:`EquivariantDipole` and :code:`EquivariantPolarizability`. The optional loss ``latent_force_cosine`` compares ``latent_force`` with ``Fa``. Example: :code:`enerzyme/config/newtonnet_layers_example.yaml`.

EquFlash
--------

With :code:`architecture: equflash`, pre-core layers are :code:`BesselRBF` (``flavor: equflash``, ``(2/c) sin(nπr/c)/r``) and :code:`RandomAtomEmbedding`. :code:`RangeSeparation` with :code:`cutoff_fn: xplor` and :code:`cuton` supplies the radial window, which :code:`BesselRBF` multiplies in when ``apply_cutoff_fn: true``. The Core returns flat irreps :code:`atom_feature` and sets :code:`feature_irreps`. The default schedule ends on even scalars, so :code:`SimpleReadout` → :code:`EnergyReduce` → :code:`Force` is the energy stack. :code:`conv_denominator` on the Core rescales each aggregated message. Example: :code:`enerzyme/config/equflash_layers_example.yaml`.

FACTO
-----

With :code:`architecture: facto`, the Core owns the elemental descriptor, the radial filters, and the interaction blocks. Pre-core :code:`RangeSeparation` should use :code:`cutoff_fn: facto` (6 Å in the paper) so the shared ZBL term sees the same smooth outer window. The Core returns :code:`atom_feature` ``(N, D, K)`` and :code:`isolated_atom_feature`. The paper energy head is :code:`FACTOEnergyReadout`; :code:`SimpleReadout` still works and reads the last block. :code:`ZBLRepulsionEnergy` is summed into :code:`Ea` by :code:`EnergyReduce` because its field name is :code:`E_zbl_a`. Set Core :code:`preset` to ``S``, ``M``, ``L``, or ``XL`` for the published widths. ``L`` and ``XL`` enable tensor transport. Example: :code:`enerzyme/config/facto_layers_example.yaml`.

CACE
----

With :code:`architecture: cace`, pre-core layers are :code:`RangeSeparation` (no ``cutoff_fn``), :code:`BesselRBF` (default flavor, ``apply_cutoff_fn: false``, trainable frequencies in the published fits), and :code:`RandomAtomEmbedding`. The Core applies the polynomial envelope of order :code:`envelope_p` and returns invariant ``atom_feature`` ``[N, F]``. :code:`CACEEnergyReadout` is a linear map plus a SiLU MLP. :code:`SimpleReadout` reads the same vector. :code:`EnergyReduce` and :code:`Force` are unchanged. Set Core :code:`preset` to ``water``, ``water-local``, ``ethanol``, ``bpa``, ``hea``, or ``custom``. ``water`` is the published liquid-water fit (embedding 3, 6 Bessel functions, 12 mixed radial channels, :math:`\ell_{\max}=3`, :math:`\nu_{\max}=3`, one ``b`` message, cutoff 5.5 Å, envelope order 6, ``avg_num_neighbors: 1``). An isolated atom has a zero descriptor; put elemental references in :code:`AtomicAffine` or the datahub. Example: :code:`enerzyme/config/cace_layers_example.yaml`.

CAMP
----

Set ``switch_width`` in the parameters of ``CAMPRadial`` to taper
the final gates after their biased projections. Zero preserves existing
checkpoints. Review the :ref:`boundary checks <recipe-switch-controls>`
before selecting a positive width.

With :code:`architecture: camp`, pre-core layers are :code:`RangeSeparation` (no ``cutoff_fn``) and :code:`RandomAtomEmbedding`. Each Core layer builds its own species-pair Chebyshev basis on ``r / cutoff`` and multiplies the polynomial envelope, so there is no :code:`BesselRBF` in the stack. The Core returns ``atom_feature`` ``[N, C, T]``. :code:`CAMPEnergyReadout` is a linear map on layers ``0 .. T-2`` and a SiLU MLP on layer ``T-1``. :code:`SimpleReadout` reads the last layer. :code:`EnergyReduce` and :code:`Force` are unchanged. Set Core :code:`preset` to ``water`` (the default), one of the Table S5 names, or ``custom``. ``water`` uses ``dim_embedding: 33``, ``max_v: 2``, 3 layers, and ``cutoff_sr: 5``. Pass ``atomic_numbers`` for the species-pair table and set ``avg_num_neighbors`` to the training-set mean. An isolated atom has a zero feature; put elemental references in :code:`AtomicAffine` or the datahub. Example: :code:`enerzyme/config/camp_layers_example.yaml`.

GRACE
-----

With :code:`architecture: grace`, pre-core layers are :code:`RangeSeparation` and :code:`RandomAtomEmbedding`. The Core does not own the embedding table. It returns invariant densities :code:`atom_feature` ``[N, n_densities]``. The foundation energy head is :code:`GRACEEnergyReadout` (linear density plus an MLP, then a per-element shift). :code:`SimpleReadout` reads the same vector. :code:`EnergyReduce` and :code:`Force` are unchanged, so forces stay :code:`Fa = -∇E`. Optional :code:`ZBLRepulsionEnergy` is added by name, as for other stacks. Set Core :code:`preset` to ``1L``, ``1L-M``, ``1L-L``, ``2L``, ``2L-M``, ``2L-L``, ``1L-latest``, ``2L-latest``, ``FS``, or ``custom``. ``FS`` is the Finnis–Sinclair readout; set :code:`dim_embedding: 64` and :code:`cutoff_sr: 7`. Example: :code:`enerzyme/config/grace_layers_example.yaml`.

Geodite
-------

With :code:`architecture: geodite`, pre-core layers are :code:`RangeSeparation` (no ``cutoff_fn``), :code:`BesselRBF` (default flavor, ``apply_cutoff_fn: false``), :code:`RadialWindow` (polynomial envelope of order 6 and covalent attenuation), and :code:`RandomAtomEmbedding`. The Core returns hierarchical :code:`atom_feature` ``[N, C, K]``, :code:`isolated_atom_feature`, and :code:`atom_steerable_feature` in the Geodite polynomial basis. Energy uses :code:`IsolatedAtomResidual` → bias-free :code:`HierachicalReadout` → :code:`ScreenedZBLRepulsionEnergy` → :code:`EnergyReduce` → :code:`Force`. Place the residual immediately after the Core so the readout sees :code:`dim_feature_out` and :code:`num_output_blocks`. The neighbor list stores both directions. Default build parameters are Geodite-MP in eV (192 channels, 12 Bessel functions, 6 Å, ``Hartree_in_E: 27.211386245988``). An empty Core parameter block selects 4 layers, :code:`lmax` 2, 8 heads, dropout 0.2, and edge update ``linw_mlpa_ln``. Example: :code:`enerzyme/config/geodite_layers_example.yaml`. The published second-stage Huber loss is not implemented; use MAE and set the force weight to 1 or 5.

DimeNet and modular readouts
----------------------------

With :code:`architecture: dimenet`, the Core is original DimeNet directional
message passing with a bilinear angular filter. Pre-core :code:`BesselRBF`
must use :code:`flavor: dimenet`. Both DimeNet presets also install a
:code:`PathRadialLayer` that expands the incoming distances once before
the Core. The angle and the path gather remain in the Core. It emits hierarchical
:code:`atom_feature` of shape :code:`(N, F, num_blocks+1)` (embedding block plus
each interaction). Default stacks use :code:`HierachicalReadout` with
:code:`head_type: mlp` (inferred :code:`num_blocks` from Core
:code:`num_output_blocks`). :code:`SimpleReadout` still works: it uses the last
block. Charge/dipole use the same readout fields plus post-core physics layers.
Example: :code:`enerzyme/config/dimenet_layers_example.yaml`.

With :code:`architecture: dimenet++` (alias :code:`dimenetpp`), the same pre-core
Bessel flavor and post-core :code:`HierachicalReadout` are used. The :func:`~enerzyme.models.presets.triplet.dimenetpp` preset uses a Hadamard interaction
and a bias-free map to :code:`out_emb_size`, which becomes
:code:`dim_feature_out`. Example:
:code:`enerzyme/config/dimenetpp_layers_example.yaml`.

With :code:`architecture: gemnet` (aliases :code:`gemnet-t` and :code:`gemnett`), pre-core layers are :code:`RangeSeparation`, :code:`BesselRBF` (``flavor: gemnet``), and :code:`RandomAtomEmbedding`. The Core is GemNet-T. Leave ``basis_cutoff`` unset when ``cutoff_sr`` equals the embedding cutoff (default 5 Å). The envelope lives inside that Bessel flavor (order ``envelope_exponent``, default 5) and is not the DimeNet envelope. The Core emits hierarchical :code:`atom_feature` ``(N, F, num_blocks+1)``. Energy uses bias-free :code:`HierachicalReadout` (``head_type: dense``) → :code:`EnergyReduce` → :code:`Force`. Example: :code:`enerzyme/config/gemnet_layers_example.yaml`.

With :code:`architecture: gemnet-q` (alias :code:`gemnetq`), the same stack uses two cutoffs. Set ``cutoff_sr`` and Core ``int_cutoff`` to 10 Å, and set both ``BesselRBF.basis_cutoff`` and Core ``emb_cutoff`` to 5 Å. ``triplets_only`` is false. Quadruplet central bonds use the longer neighbor list; messages stay on the embedding edges. Example: :code:`enerzyme/config/gemnetq_layers_example.yaml`.

With :code:`architecture: gemnet-oc` (aliases :code:`gemnetoc` and :code:`gemnet_oc`), pre-core layers are :code:`RangeSeparation`, :code:`GaussianRBF` (``flavor: gemnet-oc``, ``apply_cutoff_fn: false``), and :code:`RandomAtomEmbedding`. The Gaussian is ``u_p(r/c) exp(-½ ((r/c - μ) / Δ)²)`` with centers on ``[0, 1]`` and polynomial envelope order ``envelope_exponent`` (default 5). One basis at ``cutoff_sr`` is enough: the Core calls :meth:`GaussianRBFLayer.expansion` at each shorter interaction cutoff. ``cutoff_aint`` is the longest of those cutoffs and cannot exceed ``cutoff_sr``. ``cutoff``, ``cutoff_qint``, and ``cutoff_aeaint`` cannot exceed ``cutoff_aint``. Each graph also keeps its closest ``max_neighbors``. The embedding edges are symmetrized after that cap. Quadruplet central bonds, atom–edge edges, and atom–atom edges are not. The Core emits hierarchical :code:`atom_feature` ``(N, F, num_blocks+1)``. An isolated atom keeps a species-dependent latent. Energy uses bias-free :code:`HierachicalReadout` (``head_type: dense``) → :code:`EnergyReduce` → :code:`Force`. The OC20 base widths are the defaults (cutoff 12 Å, 4 blocks, edge width 512). Example: :code:`enerzyme/config/gemnet_oc_layers_example.yaml`.

With :code:`architecture: m3gnet`, pre-core layers are :code:`RangeSeparation`, :code:`SphericalBesselRBF`, and :code:`RandomAtomEmbedding`. The Core owns the three-body update and the gated convolution. :code:`cutoff_sr` is the neighbor list (default 5 Å). :code:`threebody_cutoff` (default 4 Å) is the polynomial envelope inside the Core and cannot exceed :code:`cutoff_sr`. Energy uses :code:`SimpleReadout` (``head_type: gated``) → :code:`EnergyReduce` → :code:`Force`. Example: :code:`enerzyme/config/m3gnet_layers_example.yaml`.

With :code:`architecture: mattersim` (aliases :code:`m3gnet-graphormer` and :code:`m3gnet_graphormer`), the same stack adds :code:`GaussianRBF` (``flavor: SchNet``, ``apply_cutoff_fn: false``, its own ``num_rbf``). The Core renames that field to ``graphormer_rbf`` and runs centrality plus cutoff-masked attention around the M3GNet blocks. ``attention_cutoff`` cannot exceed ``cutoff_sr``. The checked-in stack is small (2 attention layers, 4 heads, 16 Gaussians). The paper's 24-layer Graphormer is the same Core with those widths. Example: :code:`enerzyme/config/mattersim_layers_example.yaml`.

With :code:`architecture: dpa3`, pre-core layers are :code:`RangeSeparation` (no ``cutoff_fn``) and :code:`RandomAtomEmbedding`. ``cutoff_sr`` must be at least the Core ``e_rcut`` (default 6 Å). The Core owns the polynomial or exponential gate, the edge and angle seeds, and the repflow stack. It returns invariant :code:`atom_feature`. Energy uses :code:`SimpleReadout` → :code:`EnergyReduce` → :code:`Force`. :code:`AtomicAffine` is the elemental energy bias. Published widths are :code:`PUBLISHED_CORE_PARAMS`. Example: :code:`enerzyme/config/dpa3_layers_example.yaml`.

With :code:`architecture: dpa4c`, pre-core layers are :code:`RangeSeparation` (``build`` rejects ``cutoff_fn``) and :code:`RandomAtomEmbedding`. Self-loops are rejected. ``dim_embedding`` is the descriptor channel width and must be one of 8, 16, 32, 64, 128. The Core owns the raw Bessel or Gaussian basis, the C³ envelope, the ordered-pair radial map, and the polynomial invariants. It returns one invariant :code:`atom_feature`. Energy uses :code:`SimpleReadout` (``head_type: mlp``, ``identity_residual: true``, SiLU) → :code:`EnergyReduce` → :code:`Force`. :code:`AtomicAffine` is the elemental reference energy. Published grades are :code:`PUBLISHED_GRADES`. The checked-in stack is Nano. Example: :code:`enerzyme/config/dpa4c_layers_example.yaml`.

With :code:`architecture: chgnet`, pre-core layers are :code:`RangeSeparation`, two :code:`BesselRBF` layers (``flavor: gemnet``), and :code:`RandomAtomEmbedding`. The first Bessel basis uses :code:`cutoff_sr` (default 5 Å). The second sets ``cutoff_sr`` to ``bond_cutoff`` (default 3 Å); the Core renames that field to ``rbf_bg``. The neighbor list must contain both directions of every bond. The Core owns the undirected bond index, the angle Fourier expansion, and the atom, bond, and angle updates. It emits ``atom_feature`` and ``atom_feature_charge``. :code:`AbsoluteLinearReadout` maps the charge latent to :code:`Ma`. Energy uses :code:`SimpleReadout` (``head_type: mlp``, two hidden SiLU layers, ``use_bias_out: true``) → :code:`EnergyReduce` → :code:`Force`. Example: :code:`enerzyme/config/chgnet_layers_example.yaml`.

With :code:`architecture: alignn`, pre-core layers are :code:`RangeSeparation`, :code:`GaussianRBF` (``flavor: alignn``, ``apply_cutoff_fn: false``), and :code:`RandomAtomEmbedding`. ``cutoff_sr`` is both the neighbor list and the Gaussian support (default 8 Å). The Core owns the directed line graph, the cosine Gaussian on ``[-1, 1]``, and the edge-gated updates. ``update_order: code`` is the released layer order. Energy uses :code:`SimpleReadout` (``head_type: dense``) → :code:`EnergyReduce` → :code:`Force`. Example: :code:`enerzyme/config/alignn_layers_example.yaml`.

With :code:`architecture: spinconv`, pre-core layers are :code:`RangeSeparation`, :code:`GaussianRBF` (``flavor: spinconv``, ``apply_cutoff_fn: false``, ``basis_width_scalar`` default 3), and :code:`RandomAtomEmbedding`. ``cutoff_sr`` is the neighbor list and the Gaussian support (default 6 Å). With the default ``scale_distances: true``, the stack inserts :code:`PairGaussianRBF` before the Core. It learns a gain and offset for each ordered pair of atomic numbers. The unscaled ``rbf`` remains available for other layers. The Core selects neighbors by their physical distances and reads the corresponding scaled features. It owns the source-centered latitude–longitude grid, circular convolution and species mixture. ``atom_feature`` is ``(N, mid_hidden_channels)``. Energy uses :code:`SimpleReadout` (``head_type: dense``) → :code:`EnergyReduce` → :code:`Force`. The default keeps bilinear weights fixed as in the released gradient force path. Set ``angular_smoothing: 1.0e-4`` on the Core to include the angular derivative. See :ref:`SpinConv interpolation <spin-projection-response>` for assumptions and checkpoint implications. Example: :code:`enerzyme/config/spinconv_layers_example.yaml`.

So3krates and modular readouts
------------------------------

With :code:`architecture: so3krates`, the Core returns :code:`atom_feature` (invariant
stream ``x``, :code:`feature_irreps: "Fx0e"`) and :code:`atom_sphere_feature` (SPHC
``χ`` with shape :code:`[N, m_tot]`). This SPHC layout is **not** the eSCN /
EquiformerV2 :code:`[N, (lmax+1)^2, C]` tensor — do not attach :code:`SphereSampleReadout`.
Default stacks use :code:`BernsteinRBF` + :code:`SimpleReadout` → :code:`EnergyReduce`
→ :code:`Force`. Optional ZBL / electrostatics / dispersion are post-core layers
(same as PhysNet / SpookyNet), not part of the Core. Example:
:code:`enerzyme/config/so3krates_layers_example.yaml`.

SO3LR (So3krates + universal pairwise FF)
-----------------------------------------

:code:`architecture: so3lr` reuses :code:`So3kratesCore` and composes SO3LR-specific
layers: :code:`ChargeSpinEmbedding` + :code:`GatherAtomEmbedding(scale_by_sqrt_count=true)`,
:code:`SimpleReadout(Qa)` / :code:`AtomicAffine` / :code:`ChargeConservation` / :code:`HirshfeldReadout`,
then :code:`ZBLRepulsionEnergy(switch_off=1.5)`, :code:`ElectrostaticEnergy(flavor=SO3LR)`,
and :code:`TSQDODispersionEnergy`. Do **not** substitute Grimme D3/D4 when targeting
SO3LR dispersion. Example: :code:`enerzyme/config/so3lr_layers_example.yaml`. For
Enerzymette, set :code:`architecture: so3lr` in the resolved :code:`config.yaml`.

Euclidean Fast Attention (EFA)
------------------------------

EFA is a **Core-internal** nonlocal block (not a YAML physics layer). Shared
implementation: :code:`enerzyme/models/efa/` (:code:`EFABlock`,
:code:`apply_efa_if_configured`).

* :code:`architecture: efa` — So3krates stack with :code:`era_use_in_iterations`
  set (needs :code:`Ra` + :code:`batch_seg` in the Core). Example:
  :code:`enerzyme/config/efa_layers_example.yaml`.
* :code:`architecture: so3lr_efa` — SO3LR post-core physics with EFA on the Core.
  Example: :code:`enerzyme/config/so3lr_efa_layers_example.yaml`.
* SpookyNet — Core param :code:`use_efa: true` replaces Performer nonlocal;
  default :code:`false`.
* New Cores — declare :code:`Ra` / :code:`batch_seg` inputs, construct
  :code:`EFABlock`, add its delta to invariant :code:`atom_feature` on selected
  layers. Feed only ``[N, F]`` scalars (not eSCN/EquiformerV2 sphere layouts).

NSE readout layers
------------------

:code:`NSEReadout` / :code:`HierachicalNSEReadout` and :code:`NeuralSpinChargeEquilibration` refine atomic charge and spin after the Core. Prefer :code:`output_mode: feature` on legacy Cores (PhysNet, SpookyNet, SchNet, MACE) when stacking these heads. LEFTNet and AlphaNet always emit :code:`atom_feature`. The experimental AllScAIP Core always emits :code:`atom_feature` and likewise needs an external readout (see the AllScAIP warning in :doc:`architecture_catalog`).
