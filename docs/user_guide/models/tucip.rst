TUCIP for molecules
===================

TUCIP represents a nucleus with an anchored Gaussian and an optional set
of mobile Gaussian clouds. Local attention, electrostatic screening and
dispersion use the same evolving geometry. The default model uses one
mobile cloud per nucleus and computes conservative forces from energy.
For the equations see section 3 and Appendix A of Polat et al., *Tunable Unbound
Clouds for Interatomic Potentials* (2026). The implementation follows
`the authors' reference code <https://github.com/KurbanIntelligenceLab/TUCIP/tree/2a088b80ee6b1692becbdaee377770d931b6c274>`_.

For the YAML instructions, follow :doc:`math/cloud` from pair selection
to the covariance update. See :doc:`recipe_states` to use bounded sites
in a different architecture.

.. contents:: On this page
   :local:
   :depth: 1

Choosing the named preset
-------------------------

Use :download:`the named Modelhub example <../../../enerzyme/config/tucip_layers_example.yaml>`
for ordinary training. Leave out the execution setting for native blocks.
Set ``block_backend: recipe`` to expose the interactions to the optimizer
while keeping all parameter names and the optimizer order.

.. literalinclude:: ../../../enerzyme/config/tucip_layers_example.yaml
   :language: yaml

Use coordinates in Å and energies in eV. Input fields are ``Ra`` of
shape ``[atoms, 3]``, atomic numbers ``Za``, and for multiple molecules
a zero-based ``batch_seg`` and per-molecule counts ``N``. Molecules may
have different sizes. The model builds its own neighbor lists. It rejects
nonzero periodic cells, image offsets and PBC flags. Long-range terms
neutralize each charge channel within each molecule and evaluate all
eligible pairs, even beyond the local cutoff. There is no periodic
summation or conditioning on a net molecular charge.

* For the paper's nuclear-only comparison, use ``k_bond_splats: 0`` and
  ``d_ffn: 204`` in ``Core.params``. The ordinary six-layer model uses
  ``k_bond_splats: 1`` and ``d_ffn: 201``.
* Set ``anisotropic: false`` for spherical clouds. The options
  ``overlap_features``, ``use_edge_8shell``, ``use_4body_triple``,
  ``long_range`` and ``covalent_core`` control separate contributions.
  Some choices change parameter shapes. Rebuild with matching widths
  before loading weights.
* ``direct_forces: true`` selects the upstream auxiliary vector head and
  omits the energy-gradient layer. It requires trained direct-force weights.
  Keep the default for a conservative potential.

The three Enerzyme forms accept the same state dict at matching options
and schedule. For a bare upstream state dict use
``model.load_tucip_state_dict(weights)``. This maps embedding and readout
paths and checks all keys strictly. Training, checkpoint loading and
accelerated inference all run without installing the upstream package.
The example initializes random parameters and supplies no trained weights.

.. code-block:: python

   import torch
   from enerzyme.models.ff import build_model

   model = build_model("TUCIP", build_params={"block_backend": "recipe"}, verbose=0)
   model.eval()
   batch = {
       "Ra": torch.tensor([[0., 0., 0.], [.958, 0., 0.], [-.240, .927, 0.]],
                          requires_grad=True),
       "Za": torch.tensor([8, 1, 1]),
       "N": [3],
   }
   result = model(batch)
   print(result["E"], result["Fa"])

Editing a cloud interaction
---------------------------

Start from :download:`the complete cloud recipe <../../../enerzyme/config/recipe_tucip.yaml>`.
The earlier atom and virtual-site operations cover scalar and Cartesian
features, gathers, contractions and moving displacements. TUCIP additionally
needs a separate graph of Gaussian centers, symmetric covariance factors,
persistent scalar and polar edge memory, and a map back to each nucleus.

The schema 2 ``clouds`` option selects that graph. It inherits
``channels``, ``num_rbf`` and ``cutoff`` from the outer layer configuration.
The schedule determines depth. The compiler checks seven state ports before
allocating weights. The candidate graph and the initial centers remain
fixed throughout one evaluation.

.. list-table::
   :header-rows: 1
   :widths: 21 28 51

   * - State
     - Domain
     - Meaning
   * - ``x, v, q``
     - Cloud
     - Scalar, polar vector and symmetric traceless Cartesian moments
   * - ``mu, sigma``
     - Cloud
     - Current center and covariance. A bounded displacement is relative to ``mu0``.
   * - ``w, b``
     - Candidate cloud pair
     - Persistent scalar and polar memory for a directed pair

``CloudLiftLayer`` computes atom and initial cloud radial features before
the Core. It bounds the candidate radius by adding the maximum motion
of each mobile endpoint to the cutoff. Inside a block, ``cloud_pairs``
and ``cloud_radial`` rebuild directions and distances from the current
centers. Each interaction has its own learned exponential and sinc basis.
``gaussian_overlap`` supplies the regularized precision displacement and
shape invariants. ``cloud_moments`` and ``gaussian_shells`` add directional
features and parity-even products of triple products.

``scalar_memory`` and ``vector_memory`` update directed edges.
``anchor_attention`` keeps positive self mass even for isolated clouds.
``cloud_sum`` reduces weighted scalar, vector and quadrupole messages.
``intra_cloud``, ``move_cloud`` and ``cloud_shape`` compute the next state.
To hold centers fixed while still updating shape, change the return
binding from ``mu: center`` to ``mu: mu0`` and remove the unused
``move_cloud`` line. To share all six interaction weights, keep just
``first`` in ``blocks`` and repeat ``first`` six times in ``schedule``.
The six energy taps remain independent.

The same bounded update as in the :doc:`mobile-site example <recipe>`
can control cloud motion. Replace the ``move_cloud`` instruction with
the following line to set the retained fraction of the previous offset.

.. code-block:: yaml

   - [center, site_step, mu0, mu, movable, shift, {memory: 0.5}]

The fixed reference is ``mu0``. The radius comes from ``max_shift`` in
the cloud specification and the mask holds nuclear anchors in place.

This is a typed cloud program with its own operation set. It allows
reordering, rewiring, residual addition and scaling on the lifted graph.
The lift, per-step energy taps, Gaussian charge and dispersion readout,
and short-range nuclear repulsion remain native components. Pair energies
are split symmetrically between the owning atoms. The molecular offset
is shared equally before ``EnergyReduce`` sums ``Ea``.

To gate the polar channels using the learned covariance, replace the
first ``cloud_norm`` instruction with the following lines. This changes
the interaction and reuses the checkpoint's existing parameter shapes.

.. code-block:: yaml

   - [size, contract, sigma, {equation: 'iic->c'}]
   - [power, contract, sigma, v, v, {equation: 'ijc,ic,jc->c'}]
   - [gain, contract, size, power, {equation: 'c,c->c'}]
   - [polar, contract, gain, v, {equation: 'c,ic->ic'}]
   - [[h, vn, qn], cloud_norm, x, polar, q]

Each site gets a scalar trace and a quadratic form per polar channel.
The trace broadcasts over channels. The :ref:`index checker <recipe-indexed-contractions>`
accepts per-site scalar, polar and Cartesian moment features. It rejects
the absolute position ``mu`` and edge memory as operands here.

Measuring an optimization
-------------------------

Inspect the legal variants and calibrate the model with a representative
batch. All three cloud rewrites are opt-in. The selector can retain the
original execution when timings are inconsistent.

.. code-block:: bash

   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_tucip.yaml --variants --algebra
   OMP_NUM_THREADS=1 python -m scripts.benchmarks.architectures.bench_tucip --atoms 64 --repeats 6
   python -m scripts.benchmarks.architectures.bench_tucip --device cuda --atoms 64 --training --workspace-mib 512
   python -m scripts.benchmarks.architectures.bench_tucip --device cuda --atoms 64 --replay --repeats 12

The default interaction has three projections of the updated edge
state. ``parallel_linear`` groups projections by their actual input.
It can still group two of them if the third reads a different state. ``compact_cloud_pairs`` skips pairs outside the support of
the smooth C3 envelope. The scatter back to the full candidate list
retains inactive memory in case the pair returns. The checker disables
compaction for static clouds and dropout.

The two directional variances use the same unit vector. The
``share_outer`` candidate forms its dyad once and contracts that dyad
with each covariance. This trades two matrix-vector products for a
nine-component temporary per pair. On small V100 tests the total time
changed by about one percent. FP32 force-loss gradients were sensitive
to reduction order, including on repeats of the baseline. Compare
repeated steps and enable deterministic algorithms when diagnosing a
discrepancy. See :ref:`recipe-composite-products` for the individual
terms.

For production use the
calibration workflow in :doc:`named_models` with the actual model,
precision, training mode and batch.

For repeated evaluations of one CUDA molecule, capture a frozen snapshot
in eval mode. The evaluator accepts only positions. If a nucleus or an
initial mobile center moves by half the skin or more, the evaluator
discards the captured result and uses a fresh graph. Recreate the
snapshot after changing weights, species or reference geometry.

.. code-block:: python

   from enerzyme.models.tucip.inference import MolecularReplay

   model = model.cuda().eval()
   inputs = {key: x.cuda() if torch.is_tensor(x) else x for key, x in batch.items()}
   evaluate = MolecularReplay(model, inputs, skin=0.4, pair_skin=0.2, kernels=True)
   energy, forces = evaluate(inputs["Ra"])

``pair_skin`` requests a smaller list of cloud pairs for each block.
A shared block takes the union over all its uses. On every replay the
evaluator checks the omitted pairs at the actual centers before each
interaction. If any omitted pair enters range, it recomputes the entire
energy and forces on a fresh graph in the same call. The snapshot stays
at its original reference. Increase the margin or recapture when this
happens frequently. Omit ``pair_skin`` for the full candidate list.

Distinguish the two tests. With reference centers :math:`\mu_i^0`,
current initial centers :math:`\mu_i` and list margin :math:`s`,
the displacement test requires
:math:`\max_i\|\mu_i-\mu_i^0\|_2 < s/2`. A pair can then shorten by
less than :math:`s`. The block test checks distances again after
learned motion. An omitted pair at any block with distance below
:math:`r_c+10^{-4}` Å invalidates an otherwise reusable graph.

For the hybrid radial basis at distance :math:`d`, write

.. math::

   x=\frac{\sqrt{d^2+r_0^2}-r_0}{\sqrt{r_c^2+r_0^2}-r_0},
   \qquad
   w(x)=\begin{cases}
      (1-x)^4(1+4x+10x^2+20x^3),&0\le x<1,\\
      0,&x\ge 1.
   \end{cases}

The first three derivatives of :math:`w` vanish at support. The extra
guard distance keeps some pairs whose window is already zero. In FP32,
rounding can change either comparison. A small final force difference
alone cannot tell which comparison changed.

The ``kernels=True`` option needs Triton, FP32 CUDA inputs and weights,
and autocast disabled. Enerzyme prepares a private frozen copy, binding
the named model to its recipe if necessary. This leaves the training
model unchanged. Omit the flag for portable PyTorch replay.

The reachable kernels depend on the device language as well as the
GPU. Pair moments, Gaussian overlap, coupled Cartesian reductions and
vector memory use tuples of live tensors inside their kernels. When
``triton.language.tuple`` is absent, these operations use their ordinary
tensor expressions. Other eligible operations, including sparse
attention, remain available. We observed this fallback on Triton 3.1
and the tuple kernels on 3.7.1 on the same V100. Test energies and
forces after changing the software environment.

The radial basis, sparse attention, Cartesian messages and Gaussian
features are shared Enerzyme operators. Some local Triton kernels adapt
the authors' MIT-licensed code. Feature widths come from the model.
Both spherical and anisotropic clouds are supported. For an example
using the same radial basis with SchNet, see :doc:`layer_stack`.
The :doc:`developer guide <../../developer_guide>` shows how to use
standalone sparse graph operations.

The compiler lowers each operation with the operands in your YAML.
For example, to feed the pre-normalization state into attention, change
the ``anchor_attention`` line in the shipped recipe to

.. code-block:: yaml

   - [[attn, qk, values], anchor_attention, pairs, x, bias, env, dist]

This changes the network. Compare it against eager execution of the
edited recipe. Both attention branches can use the same kernels if
you retain the original branch under separate output names. A consumer
that swaps the endpoints of a vector update uses the ordinary update,
while eligible radial and attention operations still run their kernels.
An intermediate remains live as long as another operation reads it.
See :ref:`recipe-fixed-graph` for the same projection and sparse
operations in atom graphs.

Enerzyme still evaluates the embedding, local updates, energy taps
and physical readout. The frozen readout evaluates
long-range pairs in tiles and contracts charge channels by matrix
multiplication. The training path needs no external kernels.

For CPU force calculations, the ordinary ``torch.compile(model)`` path
uses ``aot_eager`` in FP32 and FP64 for training and inference. A direct
CPU Inductor probe on PyTorch 2.13 reproduced the energy but changed
coordinate derivatives. The model prepares discrete indices outside the
coordinate derivative and recomputes distances and weights inside it.

Measured behavior
-----------------

The paired benchmarks in :file:`test/fixtures/validation/tucip.json`
use the default six layers, perturbed lattices and random FP32 weights.
They measure energy and conservative forces. In the initial CPU tests
on one Xeon Platinum 8260 thread, pair compaction gave a 1.26× speedup
at 64 atoms. Combining both rewrites gave 1.27× for inference and
1.10× for a 24-atom step including force-loss backward. On a V100,
compaction reduced peak allocated memory by 18–21% at 64 and 216 atoms
but took about 3% longer.

The ``local_replay`` section records the earlier V100 comparison with
the upstream implementation, before the switch to local graph rewrites. To compare the two replay modes against
the eager recipe, run

.. code-block:: bash

   python -m scripts.benchmarks.architectures.bench_tucip --device cuda --atoms 216 --repeats 20 \
       --replay --kernels --compare-portable --pair-skin 0.05

For the upstream column only, add ``--upstream`` and make the linked
checkout's ``src`` directory available on ``PYTHONPATH``. This loads the
same random weights into both models. The reference uses the authors'
``prepare_for_inference()`` without additional graph capture. Both
Enerzyme replay modes capture energy and conservative forces in a CUDA
Graph. The portable mode uses PyTorch operations throughout.

.. list-table:: Energy and force latency for one molecule in milliseconds
   :header-rows: 1

   * - Atoms
     - Eager recipe
     - Portable replay
     - Fused replay
     - Upstream
   * - 64
     - 152.4–207.4
     - 55.0–55.2
     - 32.4–32.5
     - 63.2–76.5
   * - 216
     - 181.9–205.3
     - 139.5–139.8
     - 76.0–76.1
     - 78.0–84.2
   * - 384
     - 305.1–313.4
     - 241.4
     - 129.3–129.4
     - 122.6–125.0

Each cell spans the medians of three runs with two warmups and 20
alternating synchronized rounds per run. One atom moves by up to 0.04 Å.
No timed call falls back. Latencies include validity checks and exclude
one-time preparation and capture, which took 10.5–14.2 seconds with a
cold kernel cache for fused replay. The 216-atom graph had 40,610
candidate edges. Individual blocks used 28,708–29,232.

To move every atom, replace ``--pair-skin 0.05`` with
``--pair-skin 0.2 --walk-std 0.005``. This adds independent Gaussian
increments to each coordinate on each step. No timed step fell back
in two 20-step walks at each size. The larger margin increased the number
of edges in each block. At 216 atoms fused replay took 81.2 ms in both
runs, within the range of the two upstream medians (77.4–85.5 ms).
At 384 atoms fused replay took 139.0 ms and upstream took 125.3–127.8 ms.
Across the single-atom and all-atom tests, fused replay differed from
the eager recipe by at most 2.5 × 10⁻⁵ eV in energy and 3.4 × 10⁻⁵ eV/Å
per force component, including a deliberate graph expiration before timing.

A separate comparison in :file:`test/fixtures/validation/fixed_recipe.json`
uses local random weights and 15 rounds without the upstream package.
At 64, 216 and 384 atoms, the old whole-region implementation took
32.49, 76.08 and 129.26 ms. The new per-operation compiler took 32.66,
76.08 and 129.21 ms. Its main benefit here is that custom interactions
keep eligible kernels. All three timings exclude initial capture.

Choose the margin using actual trajectories and include recapture
costs in long runs. These measurements do not establish training speed
or prediction accuracy.

Test a segment outside the capture window
-----------------------------------------

Choose a short trajectory in advance. Fit the margins on one segment
and keep them fixed on the next. Count the time spent retrying expired
steps and report the one-time setup separately. For a nonperiodic NPZ
with atomic numbers ``z`` and positions ``R`` in Å, try

.. code-block:: bash

   python -m scripts.benchmarks.architectures.bench_tucip \
       --trajectory segment.npz --repeats 3 --device cuda \
       --live compact --replay --kernels --skin 2.4 --pair-skin 1.2

Inspect ``routes.replay.fallback_frames`` and ``pass_ms``. Repeat
with ``--reverse`` in a new process. Compare against the
`publisher <https://github.com/KurbanIntelligenceLab/TUCIP/tree/2a088b80ee6b1692becbdaee377770d931b6c274>`_
with ``--upstream``. The command checks energy and forces on every
frame. The measurements below also checked the actual graphs and
logged first use of Triton specializations. They used the same
initialized weights (seed 123), a V100, PyTorch 2.13 and Triton 3.7.1.
The unmodified publisher's backward failed to compile with Triton
3.1.0 in our test, so there is no old-stack GPU speed ratio.

**Rebuilding on each frame.** As a control, compare ``--live full``
(one candidate list for all six blocks) and ``--live compact``
(recheck the list in each block) with the ordinary recipe. On seven
frames per molecule, both modes ran faster than that recipe in both
orders for aspirin, Ac-Ala3-NHMe, the buckyball catcher and the
double-walled nanotube. The publisher was faster on all four.
Only the nanotube benefited from compaction relative to ``full``
(1.068× and 1.072×). HcgC passed the numerical check but differed
in active edges, so we excluded it from this timing comparison.

**Repeating versus continuing.** Each ratio divides total publisher
time by total replay time. Above one favors replay. The first timing
column uses visits two and three to the same 40 frames, starting from
either end. The second uses a separate run starting at frame 0 or
239. Each process first traverses its own 40-frame prefix, then the
same 160 unseen frames (40–199) in opposite directions. It repeats
the traversal with the timing order swapped. Both columns include
every fallback and exclude capture.

.. list-table::
   :header-rows: 1

   * - System
     - Repeat 40
     - Next 160 and repeat
     - Hits per 160, forward / reverse
   * - MD17 aspirin
     - 2.799–2.943×
     - 0.476–0.656×
     - 49 / 80
   * - MD22 Ac-Ala3-NHMe
     - 1.200–1.571×
     - 0.326–0.329×
     - 0 / 0

The two margins worked for a short replay and failed to transfer.
In the reverse peptide prefix eight frames failed only the block
test. Checking the nuclear displacement alone would miss those cases.

**A small-molecule alternative.** Use an independent window from
`sGDML <https://www.sgdml.org/#datasets>`_. On frames 1024–1263 we
captured at either end and timed 1064–1223, again in both directions.
We tried a complete list on these small molecules. Set
:math:`D=\max_{i,j}\|r_i^0-r_j^0\|_2` from the reference nuclei,
use ``skin=2*D`` and omit ``pair_skin``. Verify that the atom and
cloud lists contain all directed pairs between distinct sites,
including the six block lists. The repulsive core needs each unordered
nuclear pair only once. This choice keeps the displacement check.
The cost of measuring :math:`D` was outside the timer.

.. list-table::
   :header-rows: 1

   * - System
     - Hits with 2.4 / 1.2 Å, forward / reverse
     - Complete list, first visit
     - Complete list, second visit
   * - MD17 aspirin (21 atoms)
     - 105 / 116
     - 2.990× / 3.759×
     - 2.908× / 2.777×
   * - MD22 DHA (56 atoms)
     - 18 / 3
     - 1.536× / 1.437×
     - 1.471× / 1.435×

All four complete lists hit on all 160 frames of both visits. The
first aspirin visits included publisher JIT costs. The second visits
had no new JIT entries on either side. Ratios exclude setup. For DHA,
the complete list increased peak allocation above baseline during
capture from 443–467 to 673–705 MiB. Work and storage grow quadratically
with atom count. This experiment does not justify a dense default.

For Ac-Ala3-NHMe, both policies were excluded. The two implementations
disagreed on a pair at the guard distance in block four on frame
1066. The probed radial weights were zero. The sampled windows
never activated nuclear repulsion. A separate two-atom test moved
H–H, C–O and N–O pairs from 4.5 Å into repulsive range. The shorter
list expired and the full model recovered the repulsion in the retry.

**First use.** On the short reverse peptide traversal one publisher
call took 7,045 ms and its duplicate took 70 ms. Eight Triton entries
for compilation or loading occupied 6,971 ms. The cloud edge count
changed from 5,536 to 5,542 and the coordinate pointer changed
alignment. No such entries occurred on the later two visits. Warming up
only the starting frame can miss these costs.

**Boundary controls.** For the MD22 catcher we observed an FP32 tie
at the 5.5001 Å guard while both windows were zero. On the nanotube
and HcgC, some weights near 5.5 Å were zero in one implementation and
nonzero in another. The largest force-component change on masking
those features was :math:`6.48\times10^{-5}`, close to the
:math:`6.28\times10^{-5}` difference between unchanged repeats.
Masking does not delete an edge or its history. We retained the graph
exclusions for those comparisons.
