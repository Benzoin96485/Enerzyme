Where a continuity warning comes from
=====================================

A warning describes a path in the model you built. To attribute it to a
published method, compare the graph builder, the formula and the parameter
choices on that path. Agreement between a named Enerzyme model and its
compiled recipe only checks the last step of the port.

The order-one audit covers **111 YAML files**. Compared with
``fce42ded``, the counts for ``guarded``, ``risk`` and ``unknown``
changed from 77 / 29 / 5 to **69 / 35 / 7**. The added checks follow
live operations from each call to the selected output. The model
definitions, parameters and data are unchanged.

Six files have a newly visible mechanism that can break continuity.

* DPA3 divides by a product of lengths floored at :math:`10^{-12}`
  Å². The floor can change the slope. The subsequent cosine clamps at
  :math:`\pm1` are conservative findings too. The interval calculation
  does not use correlations such as the Cauchy–Schwarz bound on a dot
  product. None of these thresholds is a neighbor radius.
* Both E2Former V3 configurations normalize by
  :math:`\max(\sum_j w_{ij},10^{-8})`. The value agrees at the floor
  but the derivative of the denominator changes. Its location depends
  on all neighbors.
* HyFF forms a direction with :math:`\max(r,10^{-9}\,\mathrm{Å})`.
  This very short distance is a real radial surface. A deployment
  with a verified minimum separation may exclude it.
* The GRACE FS head contains
  :math:`\operatorname{sign}(x)\max(|x|,10^{-8})^m` with
  :math:`m=1/2,3/4`. The opposite limits differ by
  :math:`2(10^{-8})^m` before the final linear combination. Reachability
  and cancellation depend on the learned densities and coefficients.
* TensorNet2 can replace a weighted charge correction with a uniform
  one at zero mass. For weights approaching zero, :math:`w_i/(S+\epsilon)`
  with :math:`S=\sum_jw_j` tends to zero, while the fallback is
  :math:`1/N`. An independent lower bound on the mass would exclude it.

Two further examples need evidence. In ``alignment_attention`` the
maximizing channel can change at a tie. In ``moment_normalization`` a
ReLU input can approach zero. A derivative mismatch at the output has
not been established for either example.

**Build before making a decision.** Four raw recipes, ``channel_mixing``,
``pair_response``, ``species_feedback`` and ``weighted_paths``, leave
the radial basis unspecified. The defaults supply nonzero values at
the cutoff. This gives 69 guarded, 39 risks and three unknowns on built
pipelines. With seed 105 and CPU FP64, default :doc:`recipe_assessment`
changed from 60 passes and 51 reviews to **54 passes and 57 reviews**.
Both E2Former variants already required review. These counts concern
structure alone and include the source, gradient and applicable rewrite
checks. They contain no trajectory measurements.

XPaiNN still needs an input radius. The optional XequiNet embedding supplies
an unclamped cosine with a zero at 5 Å. For this full-list recipe try
``enerzyme assess enerzyme/config/recipe_xpainn.yaml --graph-radius 5``.
With seed 105, a carbon at the origin, H at (0, 1.25, 0) and O moving
along the first axis across the list radius, the absolute FP64 work
residuals were :math:`4.91\times10^{-5}`, :math:`2.22\times10^{-16}`
and :math:`2.46\times10^{-5}` in model units at 4.5, 5.0 and 5.5 Å.
At 5 Å the local boundary check passes. The source symmetry check still
requires review. Adding a skin to the actual list seen by this Core
moves the discontinuity to a different radius.

At ``308848c`` the counts were 68, 28 and five. EquFlashV2 was the one
port-specific warning removed by aligning the default. Three new material
configurations passed the checks. The original two material examples
remain available with their warnings. See :doc:`recipe_public_variants`
for the exact choices, checkpoint tests and finite-step results.

.. code-block:: bash

   python -m scripts.audits.contacts.audit_topology_catalog results/contacts --order 1
   python -m enerzyme.models.mp.recipe enerzyme/config/recipe_equflashv2.yaml --continuity

Filter ``topology-summary.csv`` by ``status=risk``. Use the full configuration
path as the key in ``topology-catalog.json`` and read all entries in
``checks``. The CSV gives only one example path. See :doc:`recipe_inspection`
for the mathematical conditions and trajectory tests. Reference links below
identify the code used for comparison. They establish the presence of a
mechanism, without establishing a jump for any particular trained model.
For a numerical probe near a strict cutoff, also check whether the
:ref:`input format preserves both sides <contact-input-resolution>`.

Trace the actual radial input
-----------------------------

For a new design, start at the operation that removes a row. Find the
last gate on **each** path from that row into a surviving feature. The
gate has to close at the radius of that row set. For instance, if
:math:`w_R(r)\sim c(R-r)^3` at :math:`R`, a smooth bounded factor
times :math:`w_R` vanishes with its first two derivatives there. Cutting
the list at :math:`R'<R` can leave a finite contribution
:math:`w_R(R')m(R')`. A later bias or normalization can change this
conclusion. Check where the gate occurs in the actual computation.

* CHGNet uses a separate provider for both legs of its 3 Å angle list.
  Using the 5 Å pair features to infer the angle window gives the wrong
  answer. In GemNet-Q the central edge has its own bridge list. An
  already filtered radial array also needs the correct row ordering.
  Missing provenance or different filtering keeps the check open.
* A dropout probability of zero is harmless. With positive probability,
  evaluation can discharge the dropout check when the entire model
  is in evaluation mode without hooks. During training, even deleting
  a zero row can change the masks of surviving rows at a fixed seed.
  GeoDiT-E illustrates this distinction.

As a control, move O in a C–O–H–H example through one list boundary and
measure the :doc:`work residual <recipe_inspection>`. With seeds 921, 105
and 204, both backends and two CPU software stacks, the 36 FP64 tests
of CHGNet, GemNet-Q and GeoDiT-E at 3, 10 and 6 Å respectively gave at
most :math:`4.21\times10^{-15}` in model units. Widening **only** the
CHGNet angle envelope to 4 Å gave :math:`4.74\times10^{-6}` to
:math:`8.66\times10^{-5}`. All 12 changed controls failed a
:math:`10^{-8}` limit. These numbers concern one isolated crossing per
test, with displacements of :math:`8\times10^{-8}` Å on each side.
They say nothing about collinear torsions or changes to a neighbor cap.

The 64 named defaults are a separate population from the 111 YAML
files. In evaluation mode on CPU with PyTorch 2.13, the native and
recipe backends agreed for each name. Each backend changed from
42 guarded and 22 risks to **37 guarded and 27 risks**. The five
changes are DPA3, both E2Former V3 variants, HyFF and TensorNet2.
GRACE FS is a separate configuration from the named default.

Validation on trained models
----------------------------

On 256 consecutive MD17 aspirin frames and a 501-frame NVE trajectory
from frame 64 (0.5 fs steps), the released TorchMD-ET aspirin model
with ``vector_cutoff=False`` had 80 and 121 isolated fine crossings
at 5 Å. All 201 exceeded the :math:`10^{-5}` kcal/mol work budget.
The maximum absolute work residual was 0.10698 and 0.09937 kcal/mol
respectively. Two NVE events could not be isolated at the coarser
spacing. On the 800 positions from the two isolated sets, the upstream
implementation at ``26eb794`` and both Enerzyme backends gave identical
FP64 energies. Force components differed by at most
:math:`6.40\times10^{-14}` kcal/(mol Å). The test supplied the same
directed edge order to all three implementations. It does not compare
their neighbor search algorithms. See
``scripts/benchmarks/architectures/vector.md`` for the released weights
and input data.

For the same 256 frames, three trained seeds each of two unprotected
designs (a biased projection and a changing attention denominator)
exceeded that budget. Their six windowed controls had tiny residuals
but required review. At the finest spacing 48 of 80 events did not
change the active window in FP64. Independent FP32 input checks could
not resolve the distance at 76 of 80 events. The two counts overlap.
Replaying two controls with FP64 inputs resolved all distances and
still left 48 window events open. See :ref:`assessment-contacts`.

Three comparisons where the distinction matters
------------------------------------------------

EquFlashV2
^^^^^^^^^^

The current ``recipe_equflashv2.yaml`` and the named model pass the
force check. The earlier Enerzyme port applied the XPLOR window to
the input of three biased radial projections.
A biased network can give :math:`g(0)\ne0` at 6 Å. GGNN also
`windows the input <https://github.com/SamsungDS/GGNN/blob/a25dfa4735582ade72b3e3a2dd33074c43d9fe73/GGNN/model/EquFlashV2/nn/edge_embedding.py#L164-L169>`__, but its
`full <https://github.com/SamsungDS/GGNN/blob/a25dfa4735582ade72b3e3a2dd33074c43d9fe73/GGNN/model/EquFlashV2/nn/convolution.py#L131-L161>`__ and `efficient <https://github.com/SamsungDS/GGNN/blob/a25dfa4735582ade72b3e3a2dd33074c43d9fe73/GGNN/model/EquFlashV2/nn/convolution.py#L194-L210>`__ convolutions use e3nn
``FullyConnectedNet`` with bias-free layers and an activation that vanishes at
zero. The historical ``affine_bias`` finding was specific to the earlier port.

The MD17 aspirin experiment in ``scripts/uno_real_contacts.md`` trained the
local variant and a second variant with an extra output window. Neither arm
measures the published potential. A separate replay with public OAM weights
found only rounding-scale differences in 16 fixed-geometry comparisons on Si
and LiF. Those comparisons used a weight transfer to e3nn and did not run
the authors' CUDA kernels.

An earlier control replaced just the five radial instructions in each
earlier block with ``radial_mlp`` using ``style: e3nn``. With seed 2026 the
three-atom work residual at :math:`6\pm10^{-5}` Å fell from
:math:`7.89\times10^{-2}` to :math:`4.95\times10^{-15}` (FP64, model units).
This isolated the radial choice. The current network also changes the
coupling paths and gate layout.

M3GNet
^^^^^^

``recipe_m3gnet.yaml`` follows the `MatGL default <https://github.com/materialyzeai/matgl/blob/12de876b2a4a557142bc07ffc9e9e95fe24d105b/src/matgl/models/_m3gnet.py#L55-L102>`__
(``use_smooth=False``). The `node update <https://github.com/materialyzeai/matgl/blob/12de876b2a4a557142bc07ffc9e9e95fe24d105b/src/matgl/layers/_graph_convolution.py#L493-L503>`__ projects the bond basis
without bias. Each :math:`j_\ell(z_{\ell n}r/r_c)` has a simple zero at
5 Å, so the bond contribution can vanish with nonzero slope
(``insufficient_order``). The separate 4 Å triplet window cannot change
that slope. `Chen and Ong, Methods and Fig. 1 <https://doi.org/10.1038/s43588-022-00349-3>`__
specify a smooth pair basis with two vanishing derivatives. The
`original M3GNet implementation <https://github.com/materialyzeai/m3gnet/blob/c00c1be927ea60ab9708ac55c99953a7651d6f27/m3gnet/models/_m3gnet.py#L147-L159>`__ selects ``smooth=True``.
Identify the basis and implementation version when reporting a force result.
The smooth alternative is ``recipe_m3gnet_mp.yaml``. It passes the local
test at both cutoffs.

MatterSim
^^^^^^^^^

``recipe_mattersim.yaml`` interleaves M3GNet and Graphormer blocks.
`Yang et al., supplement S1.2–S1.3 <https://arxiv.org/abs/2405.04967>`__
describe separate architectures. The `public M3GNet model <https://github.com/microsoft/mattersim/blob/65aab86a76f60bce5802f749ca99d5b0dab81a0c/src/mattersim/forcefield/m3gnet/m3gnet.py#L35-L51>`__
uses a `smooth pair basis <https://github.com/microsoft/mattersim/blob/65aab86a76f60bce5802f749ca99d5b0dab81a0c/src/mattersim/forcefield/m3gnet/modules/edge_encoding.py#L95-L168>`__. Three findings in this hybrid
need separate interpretations.

* The 5 Å ``insufficient_order`` finding comes from the local M3GNet basis.
* Equation (3) places a linear map inside the centrality sum. Enerzyme uses
  a trainable bias, so a vanishing input can still add a constant per
  neighbor (``affine_bias``). The equation leaves the bias unspecified.
* Equation (4) applies the mask after softmax. In the local cutoff graph
  a departing edge can therefore change the denominator
  (``softmax_denominator``). This depends on which keys enter the softmax.

These paths do not establish a defect in a released MatterSim checkpoint.
The two ``recipe_mattersim_v1_*`` examples use the smooth pair basis,
no centrality and no attention. Both pass the local force check.

Nineteen configurations with a matching reference mechanism
-----------------------------------------------------------

The radii and caps below describe the shipped YAML. The linked references
can use other values. A warning can occur with faithful execution of the
specified operations. Changing them would require a separate model comparison.

Neighbor selection
^^^^^^^^^^^^^^^^^^

A finite cap (``neighbor_cap``) permits two neighbors to swap membership
at equal distance **inside** a radius. Check which receiver and which
edge list reached the cap. An outer-radius scan alone misses this event.

* **E2Former** (``recipe_e2former.yaml``). The active
  `radius constructor <https://github.com/liyy2/E2Former/blob/7b60ac0a8099b91b5fd475c6420dae09931fc7bb/src/layers/blocks/ablation_blocks.py#L732-L758>`__ slices a distance-sorted array. The local
  short list has 32 slots.
* **E2Former-V2** (``recipe_e2former_v2.yaml``). The local list also holds
  32 neighbors. UBio-MolFM's `dense constructor <https://github.com/IQuestLab/UBio-MolFM/blob/d814d60158d00b9a62c9458c1729fda7d5bf84a6/src/molfm/models/e2former/module_utils.py#L3146-L3167>`__ slices when
  ``max_neighbors`` is set. An uncapped run requires its own diagnosis.
* **E2Former-LSR** (``recipe_e2former_lsr.yaml``). The
  `atom list <https://github.com/IQuestLab/UBio-MolFM/blob/22a7d5f28241e739e3d497c6466c625da9b67576/src/molfm/models/e2former/e2former.py#L2641-L2656>`__ and `atom–cluster list <https://github.com/IQuestLab/UBio-MolFM/blob/22a7d5f28241e739e3d497c6466c625da9b67576/src/molfm/models/e2former/e2former.py#L4975-L4987>`__ can change
  separately (local limits 32 and 64). Changes to cluster assignments
  are a distinct unresolved path.
* **GemNet-OC** (``recipe_gemnet_oc.yaml``). The
  `subgraph selection <https://github.com/facebookresearch/fairchem/blob/d9ea77b63c95ed75975a34fcba9d6d71e30bf361/ocpmodels/models/gemnet_oc/gemnet_oc.py#L966-L1017>`__ uses a
  `neighbor mask <https://github.com/facebookresearch/fairchem/blob/d9ea77b63c95ed75975a34fcba9d6d71e30bf361/ocpmodels/models/gemnet_oc/gemnet_oc.py#L849-L873>`__. The local main, auxiliary, pair and bridge
  limits are 30, 20, 1000 and 8. In a ten-atom control, swapping bridge
  ranks 8 and 9 at 3.2 Å gave an absolute work residual of
  :math:`4.44\times10^{-5}`. Lifting only that cap reduced it below
  :math:`10^{-12}`. No pair crossed 6 Å.
* **SpinConv** (``recipe_spinconv.yaml``). Check both
  `nearest-edge filtering <https://github.com/facebookresearch/fairchem/blob/d9ea77b63c95ed75975a34fcba9d6d71e30bf361/ocpmodels/models/spinconv.py#L428-L509>`__ (40 locally) and the
  `biased mixture output <https://github.com/facebookresearch/fairchem/blob/d9ea77b63c95ed75975a34fcba9d6d71e30bf361/ocpmodels/models/spinconv.py#L1104-L1147>`__ (``fc3``, ``affine_bias``).
  A rank switch and a 6 Å exit are different events.

Projections after a radial window
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For ``affine_bias``, trace the last multiplication by a vanishing factor.
A subsequent :math:`Wx+b` can restore a constant. A zero-initialized
trainable bias can move during fitting. The final observable also depends
on what consumes that message.

* **CAMP** (``recipe_camp.yaml``). The
  `atomic moment <https://github.com/wengroup/camp/blob/0a21e98da73de98969868ff3379efaf0b49aee46/src/camp/model/atomic_moment.py#L170-L201>`__ feeds the enveloped radial basis to a
  `path-specific MLP <https://github.com/wengroup/camp/blob/0a21e98da73de98969868ff3379efaf0b49aee46/src/camp/nn/mlp.py#L31-L47>`__ with biases. At 5 Å a four-atom control
  gave a residual of :math:`3.21\times10^{-3}`. A window after projection
  gave less than :math:`10^{-12}` with the same parameters.
* **eSCN** (``recipe_escn.yaml``). The
  `edge encoder <https://github.com/facebookresearch/fairchem/blob/977a80328f2be44649b414a9907a1d6ef2f81e95/src/fairchem/core/models/escn/escn.py#L1007-L1037>`__ combines distance and element information.
  The `SO(2) gate <https://github.com/facebookresearch/fairchem/blob/977a80328f2be44649b414a9907a1d6ef2f81e95/src/fairchem/core/models/escn/escn.py#L955-L967>`__ projects this with bias. At 6 Å a radial
  zero alone does not suppress all branches.
* **LEFTNet** (``recipe_leftnet.yaml``). The
  `message gate <https://github.com/yuanqidu/LeftNet/blob/504bf78899c21e05c772b1acaa9316c377282731/model.py#L106-L137>`__ multiplies biased radial and invariant
  projections. Both factors can be finite at 5 Å.
* **AlphaNet** (``recipe_alphanet.yaml``). The PyTorch implementation on
  ``jax_and_zbl`` has `two projections <https://github.com/zmyybc/AlphaNet/blob/621bc5f38e92e73f3c018f428841af43b778e3c8/alphanet/models/alphanet.py#L194-L207>`__ whose
  `product <https://github.com/zmyybc/AlphaNet/blob/621bc5f38e92e73f3c018f428841af43b778e3c8/alphanet/models/alphanet.py#L272-L284>`__ gates transport at 5 Å. This comparison leaves
  the local-frame behavior unresolved.
* **ViSNet** (``recipe_visnet.yaml``). The
  `vector message <https://github.com/microsoft/AI2BMD/blob/497efaa190ee6f6cbc6030710c44208a01ece52d/visnet/models/visnet_block.py#L246-L257>`__ applies ``s_proj`` after the attention window
  at 5 Å. Even when the scalar message vanishes, the vector gates can remain.
* **FreeCG** (``recipe_freecg.yaml``). The
  `vector coefficients <https://github.com/ShihaoShao-GH/FreeCG/blob/0d0626ed05e5fc7a2bd8e91afa285c8e6851b780/freecg/models/freecg_block.py#L304-L319>`__ use that same ordering at 5 Å. The
  warning arises before the grouped Clebsch–Gordan product.
* **QuinNet** (``recipe_quinnet.yaml``). In addition to ``s_proj``, the
  `geometric contractions <https://github.com/Zun-Wang/QuinNet/blob/3696e8ef23146b56030f3a987caab6d0a26569b7/src/models/quinnet.py#L308-L365>`__ use ``f_proj2`` and ``f_proj3``.
  Inspect these paths separately at 5 Å.
* **ViSNet-LSRM** (``recipe_visnet_lsrm.yaml``). The
  `short message <https://github.com/liyy2/LSR-MP/blob/31290f786e886d8879845dc44cd7575714d5b6fe/lightnp/LSRM/models/torchmdnet/models/torchmd_norm.py#L355-L378>`__ has the 4 Å vector gate. The
  `fragment graph <https://github.com/liyy2/LSR-MP/blob/31290f786e886d8879845dc44cd7575714d5b6fe/lightnp/LSRM/models/lsrm_modules.py#L223-L236>`__ adds a 9 Å boundary with a projected
  radial score and a `directional MLP <https://github.com/liyy2/LSR-MP/blob/31290f786e886d8879845dc44cd7575714d5b6fe/lightnp/LSRM/models/long_short_interact_modules.py#L283-L293>`__. Keep group labels fixed
  when testing a radial exit.
* **ViSNet-PIMA** (``recipe_visnet_pima.yaml``). In addition to the
  `local gate <https://github.com/WangGroup-AI/AI2BMD/blob/6ce79abfdf8747e674012822a0288966119bb8ff/code/ViSNet-PIMA_test_on_Chig_and_MD22/visnet/models/visnet_block.py#L504-L516>`__ at 5 Å, the field uses a
  `hard radius <https://github.com/WangGroup-AI/AI2BMD/blob/6ce79abfdf8747e674012822a0288966119bb8ff/code/ViSNet-PIMA_test_on_Chig_and_MD22/visnet/models/utils.py#L86-L203>`__ (``hard_multipole_cutoff``).
  The local example uses 15 Å, the Chignolin/MD22 release uses 100 Å.
  Keep the full field list through a local crossing. A local four-atom
  probe found a step only at the outer radius. It says nothing about a
  100 Å list that never changes.

Normalization
^^^^^^^^^^^^^

A disappearing edge can change the normalization of surviving edges,
even if its own value vanishes. For ``max_rescale_epsilon``, a logit maximum
:math:`M` subtracted before exponentiation changes a fixed denominator
addition :math:`\epsilon` into :math:`\epsilon e^M` in unshifted units.
The impact depends on the score gap and surviving mass.

* **ALIGNN** (``recipe_alignn.yaml``). The
  `atomwise gate <https://github.com/usnistgov/alignn/blob/f2366daa3413d28a825b46e34d001b5549b05a40/alignn/models/alignn_atomwise.py#L172-L188>`__ sums sigmoid weights in the denominator
  on the atom and line graphs. The `optional cutoff <https://github.com/usnistgov/alignn/blob/f2366daa3413d28a825b46e34d001b5549b05a40/alignn/models/alignn_atomwise.py#L48-L66>`__
  defaults to off. Check ``ungated_message`` and the biased line-graph
  value at 8 Å. Neighbor construction can differ across datasets.
* **Equiformer** (``recipe_equiformer.yaml``). A
  `radial offset <https://github.com/atomicarchitects/equiformer/blob/64cb7866f48b9aa156e74a9d6a2ef2663b367437/nets/radial_func.py#L9-L49>`__ and `receiver softmax <https://github.com/atomicarchitects/equiformer/blob/64cb7866f48b9aa156e74a9d6a2ef2663b367437/nets/graph_attention_transformer.py#L498-L513>`__ give distinct
  ``affine_bias`` and ``softmax_denominator`` paths at 5 Å.
* **EquiformerV2** (``recipe_equiformer_v2.yaml``). Inspect the
  `radial network <https://github.com/atomicarchitects/equiformer_v2/blob/d5ad4be729b5/nets/equiformer_v2/radial_function.py#L10-L27>`__ in the degree and value paths alongside
  the `attention denominator <https://github.com/atomicarchitects/equiformer_v2/blob/d5ad4be729b5/nets/equiformer_v2/transformer_block.py#L303-L318>`__ at 5 Å.
* **EquiformerV3** (``recipe_equiformer_v3.yaml``). The
  `envelope <https://github.com/atomicarchitects/equiformer_v3/blob/a7300c58df683dc99cb48027d5bfd4c887486c48/experimental/models/equiformer_v3/transformer_block.py#L313-L322>`__ rescales the exponential after the
  `segment maximum <https://github.com/atomicarchitects/equiformer_v3/blob/a7300c58df683dc99cb48027d5bfd4c887486c48/experimental/models/equiformer_v3/softmax.py#L56-L76>`__ is computed. The 5 Å example uses
  :math:`\epsilon=10^{-16}`. In a separate public MPTrj replay, surviving
  weights differed by less than :math:`3\times10^{-16}` in 20 fixed-geometry
  comparisons. Other window inputs still need their own contracts.
* **TECE** (``recipe_tece.yaml``). The
  `radial rotary attention <https://github.com/xvzemin/tace/blob/eb1bfa5f9c18126be3fa179573f12bd9722acaac/tace/models/spherical/tece_oam_rra.py#L563-L572>`__ uses a
  `weighted exponential <https://github.com/xvzemin/tace/blob/eb1bfa5f9c18126be3fa179573f12bd9722acaac/equivariantx/ops/torch/nn/attention.py#L7-L24>`__ with a
  `fixed denominator addition <https://github.com/xvzemin/tace/blob/eb1bfa5f9c18126be3fa179573f12bd9722acaac/tace/models/spherical/tece_oam_rra.py#L82-L89>`__. The 6 Å example shares the
  maximum-shift mechanism. The MPTrj measurement above applies only to
  EquiformerV3.

Eight local designs
-------------------

* ``recipe_allscaip.yaml`` is an experimental Enerzyme adaptation. Its
  bidirectional neighbor slots have a limit of 32 (``neighbor_cap``).

Five more are standalone teaching examples under
``enerzyme/config/recipes/``. They describe operations, with no claim about
a complete reference model.

* ``degree_normalized.yaml`` counts unit messages. The divisor changes by
  one when an edge disappears (``ungated_message``).
* ``frame_response.yaml`` averages a moment over the current neighbors.
  The count can change the local environment (``mean_degree``).
* ``slot_invariants.yaml`` selects at most 12 slots (``neighbor_cap``).
* ``equivariant_attention.yaml`` isolates the EquiformerV3-style weighted
  exponential with a fixed epsilon (``max_rescale_epsilon``).
* ``windowed_attention.yaml`` multiplies values by a window after the
  receiver softmax (``softmax_denominator``).

Two examples under :file:`example/compiler` isolate further design choices.

* :file:`exchange_unwindowed.yaml` applies a biased projection to a radial
  basis. See :doc:`recipe_paired` for a matched training experiment.
* :file:`rotation_bounds.yaml` applies a window before an SO(2) projection.
  The order-zero map can add a bias afterwards. Both the spherical product
  and the scalar SiLU product in ``s2_swiglu`` are quadratic near zero
  for inputs vanishing together. If both inputs are :math:`O(t^p)` with
  :math:`t=r_c-r`, each product is :math:`O(t^{2p})`. A bias can leave
  :math:`p=0`. Follow ``channels → nonlinear → message → accum`` in
  both calls to the tied block.

  In the second example, a C–O pair crossed 6 Å along the first axis.
  At seed 105 in FP64 the work residual was 0.08243 in model energy
  units. The force change was only :math:`2.0\times10^{-20}` in model
  force units. Both limits can have zero slope across an energy step.
  Zeroing the shared order-zero bias removed the step for these weights,
  leaving a trainable path. In a separate control an output window
  immediately before the sum reduced the residual below :math:`10^{-25}`
  with all original tensors and passed the local boundary rule. Neither
  intervention addresses the inversion check. See :doc:`recipe_grid_rules`
  for the separate quadrature argument.

How to report a result
----------------------

Record the exact configuration, reference revision, graph, cutoff or rank,
and operation path. For a measured event, add the weights, geometry,
units and displacement scale. The CAMP and GemNet-OC comparisons above
use initialized weights, seed 2026, displacements of :math:`10^{-6}` Å
on each side and each model's own energy units. Reproduce them with
``python -m scripts.audits.contacts.audit_topology_boundaries results/contacts/boundaries.json``.

A matching reference mechanism is a documented limitation of that choice.
Keep it when reproducing the reference. Investigate an unexplained mismatch
against the target implementation before changing any model. Compiler
suggestions are optional design experiments and do not change checkpoints.
