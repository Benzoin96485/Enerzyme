Checkpoint compatibility and export
===================================

.. _recipe-checkpoints:

Using a recipe with an existing checkpoint
------------------------------------------

All 65 named presets can run a declarative Core on the original parameters
with their default configurations. Set
``block_backend: recipe`` in the existing ``build_params`` and keep the
preset name and layer list. A value in ``Core.params`` takes precedence.
The default is ``native``. The UMA wrappers use their own execution path.

.. code-block:: yaml

   architecture: painn
   build_params:
     dim_embedding: 128
     num_rbf: 20
     max_Za: 94
     cutoff_sr: 5.0
     cutoff_fn: cosine
     block_backend: recipe

To edit the actual template of a bound preset, export it as YAML.
Use ``--core-params`` for the same Core options you set in Modelhub.

.. code-block:: bash

   enerzyme audit migration visnet \
       --core-params '{"num_layers":2,"vertex_type":"edge"}' \
       --export-template attention.yaml --out comparison.json
   python -m enerzyme.models.mp.recipe attention.yaml --variants --algebra

The YAML contains the program and its required input fields. It excludes
the learned weights and the surrounding data and readout layers. Use the
matching Modelhub example to supply these layers for an independent
``architecture: recipe`` model. Continue to use the named preset and
``block_backend: recipe`` to load an existing checkpoint directly.

The preset still owns the embedding, readout, physical corrections,
initialization and parameter order. PaiNN projects its radial filters in
the embedding, with independent switches for filter and interaction
sharing. NewtonNet keeps the displacement and latent force in the paper
variant and the optional normalization steps in both variants. SchNet
keeps its original energy and charge head. The generated blocks can
use the same layer fusion plan as the native blocks.

Load a native state dictionary
------------------------------

With the same preset and parameters, the native and bound models can
share a checkpoint directly. This example also prints the locations of
the live parameters and the first generated interaction.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.presets import default_params

   params, layers = default_params("painn")
   native = build_model("painn", layers, params)
   params["block_backend"] = "recipe"
   bound = build_model("painn", layers, params)
   bound.load_state_dict(native.state_dict(), strict=True)
   print(bound.block_recipe["bindings"])
   print(bound.blocks[0].fn.code)

The trainer saves ``block_recipe`` in ``recipe_plan.json`` beside the
preset checkpoint. It records the checked template, actual schedule,
bound block indices, module paths and rewrites. For the So3krates family,
``block_recipe["nonlocal_blocks"]`` lists the layers with an extra
``nonlocal_fn`` graph. The local graph is available as ``fn``. Both
run within a single preset block. A hook on a parent module restores that
block's original call path. The spherical presets keep receiver tiling for
large molecular dynamics inputs. SchNet retains its specialized CUDA
molecular dynamics path. Use
``architecture: recipe`` to write a different graph with its own
parameter names. Checkpoint compatibility applies to the same preset
and options across the two block backends.

.. _recipe-bound-search:

Searching a bound preset
------------------------

All 65 default presets have candidates with algebra search enabled.
Inspect the bound model to see the operations that can actually change
on its parameter tree. For example, PaiNN supplies the windowed filters
as inputs to each interaction. Sharing an interaction reuses its selected
graph even when the filters differ.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import explain_rewrites
   from enerzyme.models.presets import default_params

   params, layers = default_params("painn")
   model = build_model("painn", build_params={**params, "block_backend": "recipe"},
                       layer_params=layers, verbose=0)
   print(explain_rewrites(model, algebra=True)["candidates"])

To compare the reference and measured variants on a small training batch,
run the following command. Substitute your target device and a representative
batch for deployment. The command saves its measurements in a new profile.
The preset's default plan stays unchanged.

.. code-block:: bash

   enerzyme calibrate --only dimenet --block-backend recipe \
       --mode train --device cpu --dtype float64 --atoms 12 --repeats 8 \
       --algebra --max-variants 12 --workspace-mib 32 --expected-calls 1000 \
       --replay --out dimenet-profile.json

DimeNet can move its learned bilinear map after the triplet sum. The
pooled outer products require additional workspace, so the search also
tries this edit on the first half of the eligible blocks. At 114 bonds
and 1,000 paths, three FP64 blocks require an estimated 26.1 MiB and
all six require 52.2 MiB. Raising ``--workspace-mib`` to 96 admits both
choices. Compare ``replay`` and ``skipped`` in the two profiles. A candidate
can pass the numerical checks and still lose on time or memory.

Options by architecture
-----------------------

For a complete configuration use :doc:`recipe_examples`. The notes here
describe settings that affect exported blocks, required embeddings and
derivatives. For SO(2), E2Former and additional attention bindings see
:doc:`recipe_bindings`.

.. contents:: Find a preset
   :local:
   :depth: 1

PhysNet, SpookyNet and xPaiNN
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

PhysNet keeps the radial basis in the embedding and binds each interaction's
filter to its own projection. Its energy and charge heads still run after
each block. Exporting a learned activation preserves the shared scale and
temperature at the start and end of an interaction. The central and
neighbor projections have their own activation parameters.

SpookyNet accepts the usual electronic embeddings and keeps the electrostatic
and dispersion layers outside the interaction. Its local branch combines
s, p and d orbital messages. The nonlocal branch can use Performer or
Euclidean fast attention (EFA). To export two layers with a smaller EFA
grid, run

.. code-block:: bash

   enerzyme audit migration spookynet \
       --core-params '{"num_modules":2,"use_efa":true,"efa_lebedev_num":50}' \
       --export-template spooky_efa.yaml --out comparison.json

With ``use_irreps: false``, the bound model uses six coefficients of a
symmetric tensor. The exported recipe contracts the equivalent full
Cartesian dyads. Keep ``Ra`` available for EFA and provide ``Q`` and ``S``
for the charge and spin embeddings.

xPaiNN takes its radial features, envelope and edge harmonics from
``XPaiNNEmbedding``. Keep the embedding's ``edge_irreps`` and the recipe's
``moments`` layout in sync when editing an export. The named preset also
preserves the XequiNet output head. Use ``norm_type: nonorm``, ``layer``
or ``batch``. During force training the batch normalization variant uses
native derivatives so each batch updates the running statistics once.

Allegro, GRACE, LEFTNet and orbital models
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Allegro keeps the pair embedding and a growing list of scalar features.
Its exported ``local`` program names every intermediate tensor product.
The preset can vary depth, parity, angular degree (0 through 5),
environment weights and path sharing. Only the final product needs
to contain even scalars alone.

GRACE supports the one- and two-layer presets and the Finnis–Sinclair
student. Each layer consumes its own slice of ``GRACERadial`` output.
The second layer couples spherical harmonics to the message from
the first layer. To inspect a model with different angular limits
in its two layers, run

.. code-block:: bash

   enerzyme audit migration grace \
       --core-params '{"preset":"2L-L"}' \
       --export-template grace_2l.yaml --out comparison.json
   python -m enerzyme.models.mp.recipe grace_2l.yaml --variants --algebra

When building this export independently, set ``num_rbf: 338`` and
replace the ``GRACERadial`` parameters with ``{preset: 2L-L}``.
The first layer uses 42 channels at five degrees and the second
uses 32 channels at four degrees. Keep the ``linear_mlp`` energy head
from the 1L example.

LEFTNet supports ``fte_scalarization: l2`` and ``fte_scalarization: frame``.
The embedding supplies the damped bond directions and the optional
node frames once. A per-structure list of atom counts in ``N`` lets
the centering operation infer its output size without a device read.

REANN shares its orbital filter across steps. EquiREANN uses a bank
per step and carries the previous orbital messages as well as the
coefficient updates. Both accept separate element networks with
``elemental: true`` and ``atomic_numbers`` in the Core parameters.
The exported ``orbital`` program includes their scalar subprograms.
For example, to examine a hydrogen, carbon and oxygen model, run

.. code-block:: bash

   enerzyme audit migration equireann \
       --core-params '{"elemental":true,"atomic_numbers":[1,6,8]}' \
       --export-template orbital.yaml --out comparison.json

With ``block_backend: recipe``, compiled inference for these five presets
can evaluate energy and forces in one graph. Use traceable tensor products
for Allegro. GRACE defaults to separate evaluation on CPU. To reduce
the peak memory of a joint CUDA run, try ``cuda_force_inference: split``
in the Core parameters and measure both memory and latency on your batch.

DPA3, AllScAIP, SpinConv and HyFF
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

DPA3 reads the bond seed, distance, two windows and protected squared
distance from ``DPA3Radial``. Its exported RepFlow program supports
multiple edge messages, optional angles, compressed angular inputs,
the three residual styles and sequential updates. For example, run

.. code-block:: bash

   enerzyme audit migration dpa3 \
       --core-params '{"nlayers":3,"sequential_update":true,"a_compress_rate":2,"n_multi_edge_message":2}' \
       --export-template repflow.yaml --out comparison.json
   python -m enerzyme.models.mp.recipe repflow.yaml --variants --algebra

When changing the radial settings, carry them into ``DPA3Radial`` in the
standalone pipeline. Its output width is ``4 + e_dim``. The angular input
at the start of each step follows the strict triplet cutoff. For
``smooth_edge_update: false``, bonds outside that cutoff use their
current state as the input to the angle-to-bond output map.

AllScAIP and SpinConv expose a separate embedding program to fusion
search. AllScAIP accepts zero or more attention blocks. Set
``equivariant_mode: true`` on the named preset to use invariant inputs
instead of laboratory-frame harmonics. SpinConv applies its symmetric
neighbor cap to the radial rows before computing the initial messages.
Keep ``PairGaussianRBF`` for species-dependent distances. For
``scale_distances: false`` use a ``GaussianRBF`` with ``flavor: spinconv``
and ``apply_cutoff_fn: false``. The energy head consumes the pooled
features after the last message.

All nine HyFF variants support binding. To run an independent export,
preserve the element order and the layer cutoffs. Set ``HyFFRadial``'s
``basis_cutoff`` to the largest layer cutoff if the neighbor list extends
farther. Use the matching ``AtomicStateEmbedding`` fields and radial family.

* Presto, Vivace and Moderato use Cartesian moments. Andante and Largo
  add a field update. Largo also reads the three values in ``graph_state``.
  Its CPU training path limits Inductor fusion for the force loss.
* Mol-Flash and Mat-Flash use ``family: flash``, ``element_embedding`` and
  three channels of ``graph_state``. Both limit CPU fusion for force
  training and inference. The
  :download:`coordination example <../../../enerzyme/config/recipes/coordination_attention.yaml>`
  uses ``coordination``, ``coordination_scale`` and ``graph_softmax`` in a
  small scalar program.
* Mol-Pro and Mat-Pro use ``family: pro`` and four channels of
  ``electronic_state``. The
  :download:`polar quadrature example <../../../enerzyme/config/recipes/polar_quadrature.yaml>`
  combines degree projections, SO(2) orders and a Lebedev product.

Run ``enerzyme certify enerzyme/config/hyff_layers_example.yaml --symmetry 'E(3)' --permutation``
from a source checkout to inspect Mol-Flash. The source check follows
each species expert to the shell that owns it. For the Pro variants
it checks the shared polar and antipodal tables, signed orders and
per-degree gates. A product of two fields of maximum degree :math:`L`
has degree at most :math:`2L`. Projection onto degree :math:`L` needs a
quadrature exact through :math:`3L`. The source result assumes the
ideal rule. Use numerical checks for the stored tables and arithmetic.

Exporting vector and Cartesian updates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following choices matter when changing a bound program or using
its template outside the named preset.

* AlphaNet and LEFTNet share local frames. AlphaNet carries the previous
  rotary angle and complex state across updates. The exported state uses
  real and imaginary channels. The optional ``l1`` scalarization depends
  on the laboratory axes. Use ``l2`` for rotation invariance.
* Geodite keeps the radial window and species-dependent isolated reference.
  The program follows the selected polynomial degrees, attention heads,
  dropout and edge update flags. Only nonterminal blocks can update bonds.
* CAMP needs one ``CAMPRadial.path_counts`` entry per layer, in path order.
  FACTO needs ``FACTORadial`` with the matching scalar width, tensor widths
  and radial count. Its final step reads the tensor state for feedback.
* PENNe uses ``VirtualSiteEmbedding`` with ``pack_charges: true`` for an
  independent recipe. Set ``PENNeRadial.layer_cutoffs`` and ``modes_per_cutoff``.
  The exported RBF width counts the modes for each distinct cutoff once.
  Moving virtual sites require new distances in every subsequent step.
  The named model keeps its tiled path for large graphs.
* GemNet, GemNet-Q and GemNet-OC share bond, triplet and output programs.
  Keep the angular basis sizes and supply the radial fields for every
  edge view. For a last-layer feature export use a single readout.
* Equiformer binds its degree embedding and attention. Its direct readouts
  stay in the named head. The template ends at the features. Use
  one invariant node attribute and ordered head irreps
  containing even scalars. EquFlashV2 supports channelwise products,
  feedforward gates and symmetric contractions.

Use ordinary ``torch.compile`` to let the bound model choose a validated
force path. CUDA FP32 force training uses ``aot_eager`` for AlphaNet and
PENNe. For Equiformer, set ``e3nn_codegen: fx`` to include the e3nn
operations in the training graph. On CPU also use ``backend="aot_eager"``.
For joint energy and charge training, the ordinary compilation wrapper
keeps independent charge parameters outside the energy derivative.

Single-thread CPU reductions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On PyTorch 2.5 and 2.6, the CPU Inductor vector store can overwrite
earlier messages sent to the same node. The same reduction occurs
when differentiating a gather. Ordinary ``torch.compile(model)``
uses the dynamic-thread option on the affected CPU path. An explicit
full-graph call needs the option on the compiler itself so that a
parameter backward compiled later sees it too.

.. code-block:: python

   runner = torch.compile(model, fullgraph=True,
                          options={"cpp.dynamic_threads": True})

This option controls kernel generation. It does not add CPU threads
or enable dynamic tensor shapes. If you already pass Inductor options,
include this setting too. Ordinary compilation falls back to native
execution when the options leave the affected reduction exposed. A
custom backend that calls Inductor must pass its own options. Other
preset restrictions still apply.

With PyTorch 2.5.1 on one thread, four messages of value one produced
one in both a forward sum and a gather backward. The guarded version
gave four. On DPA4 in FP64 with zero matrices activated, the maximum
force error fell from 5.28 to :math:`5.33\times10^{-15}`. The same
four-message probe passed on PyTorch 2.7.1 and 2.13 without the option.
The ``--activate-zero-matrices`` control below exposes the
attention path that a zero final projection would otherwise hide.

.. code-block:: bash

   OMP_NUM_THREADS=1 enerzyme audit forces dpa4 --dtype float64 \
       --mode inference --activate-zero-matrices 0.04 --match-rng

Dynamic output shapes
~~~~~~~~~~~~~~~~~~~~~

A strict cutoff selects a variable number of edges. With PyTorch 2.5.1
and an explicit ``torch.compile(model, fullgraph=True)``, enable dynamic
output shapes before importing PyTorch. For example, the following
command exercises two different neighbor counts, parameter gradients
through forces and the graph batch interface.

.. code-block:: bash

   TORCHDYNAMO_CAPTURE_DYNAMIC_OUTPUT_SHAPE_OPS=1 TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS=1 \
     python -m pytest test/compiler/test_compiled_forces.py \
       -k 'compiled_energy_force_and_parameter_gradients or compiled_force_graph_batch'

For the standard distance and range layers the 2.5 trace selects
neighbors on the current input before differentiating the energy.
Displacements, distances and windows are evaluated on the gradient
tape. This does not fix the topology across calls. The same tests
on PyTorch 2.13 require no environment overrides. This is a check of
SchNet on two software stacks. Other models can have additional
dynamic selections inside the Core.

DPA3, AllScAIP, SpinConv and Cartesian HyFF use joint energy and force
inference with Inductor for the bound defaults and the corresponding
standalone examples. Use ``cuda_force_inference: split`` in
``build_params`` to compare the two paths on a different workload.

So3krates, SO3LR and EFA
^^^^^^^^^^^^^^^^^^^^^^^^

So3krates, SO3LR, EFA and SO3LR-EFA use one local attention program.
The preset determines the number of layers, heads and spherical degrees,
the normalization and the two optional residual MLPs. Set
``era_use_in_iterations`` in ``Core.params`` to select the zero-based
layers that also run Euclidean Fast Attention. For example, ``[0, 2]``
adds it after the first and third local updates in a three-layer model.
Changing these positions changes which weights the model needs.
SO3LR and SO3LR-EFA keep their charge and spin embeddings and their
repulsion, electrostatics and dispersion layers.

CACE, M3GNet and MatterSim
^^^^^^^^^^^^^^^^^^^^^^^^^^

CACE keeps its shared shell mixer and invariant contractions. Each
message adds a set of invariant features to the readout. A local CACE
model with zero message steps uses just the initial density. M3GNet
initializes the bonds and updates the bond and atom features at each
step. When a batch contains bonds but no valid triplets, the bond MLP
still receives a zero three-body contribution. Both presets keep the
radial basis layer before the Core. Inspect ``bound.embed.fn.code`` and
``bound.block_recipe["embedding_bindings"]`` to see how the initial
features use the original modules.

For the MP release and the two MatterSim v1.0.0 configurations use
:doc:`recipe_public_variants`. Their smooth pair and angular bases are
separate layers. The original hybrid MatterSim preset alternates M3GNet
updates with Graphormer attention. Use
``num_blocks`` and ``num_attn_layers`` to set their depths independently.
Extra layers of either kind run at the end. The Gaussian expansion feeds
both the optional centrality encoder and the per-head distance biases.
Keep it in the layer list unless both ``use_centrality: false`` and
``num_attn_layers: 0`` are set. In that case remove the Gaussian layer
and keep the spherical Bessel expansion. The checkpoint guarantee covers
Enerzyme's own MatterSim preset with matching options. To inspect the
attention program, look up a block using its index in the saved plan.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.presets import default_params

   params, layers = default_params("mattersim")
   params["block_backend"] = "recipe"
   model = build_model("mattersim", layers, params)
   index = model.block_recipe["attention_blocks"][0]
   print(model.blocks[index].fn.code)
   print(model.block_recipe["radial_sources"])

With ``torch.compile`` and Inductor, CACE, M3GNet and MatterSim can compute
energy and forces together on CPU and CUDA with either block backend.
The returned energy remains differentiable. The same optimization applies
to standalone recipes that combine ``shell_mix`` and
``density_invariants`` or use a zonal triplet basis.

DimeNet and DimeNet++
^^^^^^^^^^^^^^^^^^^^^

DimeNet (``dimenet``) and DimeNet++ (``dimenet++`` or ``dimenetpp``) take
``rbf`` and ``triplet_rbf`` from the embedding stack. The bound programs
compute the initial bond, the update along each k → j → i path and the
atom features for each readout. Use ``model.block_recipe["bindings"]["update"]``
to locate the original bilinear weights or DimeNet++ bottleneck. The
readout weights remain separate at each depth. The programs support
SiLU, Swish, shifted softplus, ``relu_like``, ``tanh_like`` and linear layers
without an activation. The exported ``tempered`` instruction keeps any
learnable activation parameters on the corresponding dense layer when
bound to a checkpoint.

Ordinary ``torch.compile(model)`` uses joint energy and force inference
on both CPU and CUDA. Force training uses the following PyTorch backends
to preserve mixed derivatives. Explicit custom backends control their
own lowering.

.. list-table::
   :header-rows: 1

   * - Preset
     - CPU FP32
     - CUDA FP32
     - CPU and CUDA FP64
   * - DimeNet
     - ``aot_eager``
     - ``eager``
     - ``aot_eager``
   * - DimeNet++
     - ``aot_eager``
     - ``aot_eager``
     - ``inductor``

The ``eager`` backend captures the joint graph with Dynamo and keeps
the native backward pass. ``aot_eager`` also traces the backward pass
and executes ATen kernels. For strict full-graph tracing select the
backend explicitly and supply the required discrete topology.
For a reproducible CUDA comparison, configure ``CUBLAS_WORKSPACE_CONFIG=:4096:8``
before starting Python and enable ``torch.use_deterministic_algorithms(True)``.
The model respects the caller's determinism setting. During ordinary
force training a batch without any short-range edges uses native
autograd so that unused weights retain ``grad=None``. Dimers with an
edge and no three-atom path can still run the joint graph.

MACE, BOTNet, NequIP, EquFlash, EQNorm and Nequix
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

MACE, MACE-Polar, BOTNet, NequIP, EquFlash, EQNorm and Nequix generate
a schema 2 program for each interaction.
In ``model.block_recipe["template"]``, the state slots describe the actual
flat e3nn layouts, including parity. Each layer reads the previous layout
and writes its own. Use ``model.block_recipe["bindings"]`` to find the live
module or buffer for each learned operation. MACE's product order,
BOTNet's species-dependent weights and NequIP's gate or norm activation
follow the configured Core. The native atom embedding, radial basis and
readout remain in the preset. For MACE's ``direct`` mode, the template
describes the interaction features only. The per-layer heads stay native.

EquFlash exports the denominator of each convolution, the optional
feed-forward residual and the spherical harmonic convention. Nequix
keeps the paths separate before the second linear projection. EQNorm
exports both the equivariant feature and the running scalar sum. Its
first projection stays in the preset's embedding and is listed in
``model.block_recipe["embedding_bindings"]``. MACE-Polar shares the MACE
convolutions and passes their layer features to the original open-boundary
``PolarField`` readout. Periodic electrostatics remain unsupported by
this readout.

For an independent model, start from the corresponding example, such
as ``recipe_eqnorm.yaml``. To edit a specific preset variant, replace
the example's ``build_params.recipe`` with its exported template and
match the embedding width, radial basis, cutoff and readout. For example,
the EquFlash example uses 16 channels and the default preset uses 256.
An independent recipe creates its own parameters. Keep the preset name
and select ``block_backend: recipe`` when loading an existing checkpoint.

With traceable e3nn kernels, the seven named presets support joint
energy and force inference. EquFlash keeps its scripted default. Use
``e3nn_codegen: dual`` to trace its contractions. Set
``cuda_force_inference: split`` for separate CUDA evaluation. In the 48-atom FP32 NequIP probe on a V100, the joint
path was 1.35 times as fast and used 0.92 MiB more peak memory above
the warmed model. Check memory at your target batch size.

For MACE-Polar, ordinary ``torch.compile`` uses native derivatives for
FP32 force training on CPU and CUDA. CPU FP32 inference uses ``aot_eager``
for the joint energy and force graph so subsequent coordinate derivatives
remain accurate. Use FP64 to compile the force loss through the field
updates with Inductor. These settings also apply to an independent
recipe with the same ``PolarField`` readout.

To inspect optional algebraic rewrites, run
``explain_rewrites(model, algebra=True)``. The first scalar convolution can
sum each angular degree separately. A single scalar envelope per edge
can move before the angular expansion when the product has no other
consumer. NequIP can also group radial input projections. Calibrate with
representative graph sizes before selecting a rewrite.

.. code-block:: bash

   enerzyme calibrate --only nequip --block-backend recipe \
       --mode train --algebra --atoms 48 --reference float64 --out nequip.json

ALIGNN and CHGNet
^^^^^^^^^^^^^^^^^

ALIGNN keeps the distance Gaussian in the layer list. The embedding
expands bond angles on the directed line graph. Set ``update_order`` to
``code`` for atom updates first or ``paper`` for line updates first.
Setting ``alignn_layers: 0`` removes the angular branch. CHGNet keeps
both Bessel layers, one for each cutoff. It reuses the projected atom
and angle filters across updates and sends the atom features before
the last update to the magnetic head. Inspect ``model.block_recipe["bindings"]``
for the parameter paths of each type of update.

Both line graph presets compute energy and forces together on CPU under
Inductor. On CUDA, CHGNet uses a joint graph by default. ALIGNN defaults
to separate evaluation so it can recompute gates and reduce peak memory.
To override the CUDA default, set ``cuda_force_inference`` to ``joint``
or ``split`` in ``build_params``. These options also work with the two
standalone YAML files. They affect compiled inference only. Measure
peak memory with realistic neighbor counts before increasing the batch size.
