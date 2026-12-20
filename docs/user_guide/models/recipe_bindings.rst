Spherical, matrix and attention bindings
========================================

.. _recipe-so2-bindings:

Binding SO(2), descriptor and cluster interactions
--------------------------------------------------

Use the named preset to keep its initial atom projection, edge frames,
radial basis and feature head. Each interaction runs an FX graph that
reads the existing weights. The following example prints the first
interaction and the candidate rewrites for the whole stack.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import explain_rewrites
   from enerzyme.models.presets import default_params

   params, layers = default_params("equiformer_v3")
   model = build_model("equiformer_v3", layers, dict(params, block_backend="recipe"))
   print(model.blocks[0].fn.code)
   print(explain_rewrites(model, algebra=True))

The exported ``model.block_recipe["template"]`` includes the embedding
as ``seed`` and the final normalization, when present. The native
schedule counts only interactions. To train a new model from the
exported program, put the template in ``build_params.recipe`` of the
corresponding standalone example. Match the atom embedding, radial
basis, cutoff and readout widths. The standalone model owns its weights.

* eSCN keeps separate sender and receiver maps for every retained
  order. Its first update replaces the input. Later updates add a skip.
* eSEN shares endpoint features and a polynomial window between the
  degree embedding and the interactions. Choose ``gate`` or ``s2`` for the
  edge activation and ``spectral`` or ``grid`` for the atom update.
  Truncated eSEN and eSCN use a literal transpose for the inverse.
* EquiformerV2 supports gates, joint or separable S² activations and
  the grid feed-forward option. Choose degree or order radial weights,
  optional endpoint embeddings and attention renormalization. For a
  truncated order range, the inverse uses the preset's degree rescaling.
  Set attention dropout and projection dropout to zero.
* EquiformerV3 uses the preset's rescaled inverse. The binding supports
  the default ``sep-merge_gates2_swiglu`` attention and grid FFN with zero
  attention and projection dropout. You can change the head count, widths,
  grid resolutions, normalization, softcap and endpoint embedding.
  Radial weights may be indexed by degree or by order. The additive
  endpoint merge requires degree weights.

All three Equiformer generations support ``0 <= drop_path_rate < 1``.
The attention and feed-forward residuals use independent masks, with
one decision for every molecule in the batch. To export two layers
with stochastic depth and inspect the available rewrites, run

.. code-block:: bash

   python -m scripts.audit_recipe_migration equiformer_v3 \
       --core-params '{"num_layers":2,"drop_path_rate":0.2}' \
       --export-template stochastic.yaml --out comparison.json
   python -m enerzyme.models.mp.recipe stochastic.yaml --variants --algebra

In the exported YAML, change either ``graph_drop_path`` probability in
a single layer to customize one residual branch.

For these programs, choose ``1 <= lmax <= 4`` and
``0 <= mmax <= lmax``. The grid must satisfy the sampling requirements
of its activation. Under ``torch.compile``, the bound preset computes
energy and forces together. Use ``cuda_force_inference: split`` to
evaluate the CUDA derivatives separately. Empty edge lists and parent
hooks use the original interaction.

The same binding interface handles three other kinds of interaction.

* DPA4 receives projected edge features from its embedding. It keeps
  one frame per edge across the stack and splits the local channels by
  focus. Use the same random seed to compare the training frame with the
  native model. FP64 force inference keeps the internal FP32 normalization
  in a separate step. FP64 force training uses native derivatives.
* DPA4C receives the smoothed direction and radial features from the
  preceding layers. Its descriptor graph ends at the unnormalized
  invariants. The native statistics and readout stay in place.
* TACE and TECE export the actual correlation order of each
  layer. Both support average neighbor counts and learned densities.
  In TECE, set ``use_graph_softmax: false`` to use the requested
  ``scatter_norm``. TECE works in the local edge frame. TACE defaults to
  spherical harmonics. For Cartesian tensors set ``tensor_basis: cartesian``
  in ``Core.params``. Use ``e3nn_codegen: dual`` to trace generated e3nn
  kernels under Inductor.

Vector attention and matrix updates
------------------------------------

ET, ViSNet, QuinNet, FreeCG, ViSNet-LSRM and ViSNet-PiMA share a local
program for head scores, scalar aggregation and directional transport.
The embedding supplies the radial basis and the cutoff window. ET can
filter keys, values, both or neither. ViSNet keeps the selected node or
edge angle term. QuinNet binds the six learned coefficients in their
original order. FreeCG keeps the grouped product and the channel roll
separate. Set ``e3nn_codegen: dual`` to compile its generated kernels.

ViSNet-LSRM adds an atom–fragment graph and a sequence of attention
updates. The binding requires at least one long-range layer and zero
dropout. The long-range radial basis needs at least two functions. With
``lmax: 2``, the combined scalar and polar outputs have width ``2C`` while
``atom_l2_feature`` keeps the short-range width ``C``. ViSNet-PiMA shares
one differentiable field operator across the induced dipoles and the
final energy contraction. It accepts the sparse and dense backends with
or without charge interactions.

With ``vecnorm_type: max_min``, both long-range bindings keep native
autograd for FP32 force training. The bound blocks still run. Use FP64
for compiled force training with this normalization. Both inference
precisions support joint energy and force graphs. When checking CUDA
FP32 force-training gradients, use deterministic reductions for both
the original and the bound model. Repeated native runs with default
reductions can differ in the gradients of the vector gates.

TensorNet and TensorNet2 keep the tensor state across interactions.
TensorNet2 records every intermediate charge for the native readout.
The default O(3) update uses the anticommutator. With
``equivariance_group: SO(3)`` the ordered ``matrix_product`` can distinguish
a structure from its mirror image. Standalone recipes using this
operation must declare the group explicitly. When a recipe declares
``SO(3)``, ``build_recipe`` sets ``core.is_parity`` to ``False`` even if
the output has a scalar layout. For example, the signed volume in
:download:`chiral_moment.yaml <../../../enerzyme/config/recipes/chiral_moment.yaml>`
changes sign under a reflection. The flag describes the Core only.

E2Former checkpoint options
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``block_backend: recipe``, the named model keeps its embedding, head,
parameter order and checkpoint paths. Each interaction reads these parameters
directly. The exported YAML also describes the embedding and final projection
so you can edit them in a standalone recipe.

* ``e2former`` supports zero-, first- and second-order value updates.
  ``e2former_v2`` reuses one atom frame across its SO(2) blocks.
  Keep consecutive degrees, a positive neighbor cap and ``proj_drop: 0``.
  The score can use ``QK_alpha``, ``dot_alpha`` or ``dot_alpha_small``.
* ``e2former_lsr`` computes the fragment Gaussian basis once when the
  fragment graph becomes available. The long-range blocks reuse it.
  With ``fragment_mode: precomputed``, supply ``cluster_ids`` for each atom.
  Centers remain differentiable with respect to the current coordinates.
* ``e2former_v3`` and ``e2former_v3_flash`` export the actual route order,
  cycle count, widths and head sizes. Flash needs a fixed ``hoh_o_mask``.
  An empty edge set keeps the native feed-forward update. Explicitly
  padded attention kernels also retain the native implementation.

For example, export the operations for a small directional score with
one fragment block. Apply the same Core options when loading the checkpoint.

.. code-block:: bash

   python -m scripts.audit_recipe_migration e2former_lsr \
       --core-params '{"tp_type":"dot_alpha_small","long_layers":1}' \
       --export-template lsr.yaml --out comparison.json

For compiled forces, choose ``e3nn_codegen: fx`` for the Wigner blocks.
The CPU training backend for LSR is ``aot_eager``. V2 uses pointwise
concatenation for CUDA FP32 force training. The unequal-width V3 binding
uses it on CPU and CUDA for both training and inference. Ordinary
``torch.compile`` applies these options locally.

The export is a Core specification. To train an edited version, put it under
``build_params.recipe`` in the corresponding standalone configuration.
To keep the existing weights, select the named model and its recipe backend.
