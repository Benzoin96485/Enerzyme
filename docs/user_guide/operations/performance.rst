Performance Tuning
==================

Guidelines for large datasets and expensive simulations.

Data loading
------------

:code:`preload: true`
    Reuse HDF5 cache across runs with identical preprocessing hash.

:code:`compressed: true`
    Share static fields across frames of the same stoichiometry.

:code:`max_memory`
    Increase HDF5 cache (GB) for random-access heavy workloads.

:code:`num_workers`
    Dataloader parallelism; increase until CPU saturates; watch memory.

:code:`data_in_memory`
    Load full training set into RAM — fast but memory-intensive.

Training
--------

:code:`batch_size`
    Largest value that fits GPU memory.

:code:`dtype: float32`
    Default for speed; :code:`float64` for numerical experiments.

:code:`neighbor_list: full` (precomputed)
    Faster epochs if memory allows; otherwise on-the-fly lists.

:code:`lightning: true`
    Select the Lightning trainer. Native multi-GPU training uses PyTorch DDP.
    See :doc:`../workflows/distributed_training` for launch and batch-size settings.

Single-device Muon
~~~~~~~~~~~~~~~~~~

For models with Muon parameter groups, enable batched updates in the training YAML:

.. code-block:: yaml

   Trainer:
     Optimizer:
       name: Muon
       batched: true

The optimizer groups equal-shaped hidden matrices on the same device and uses
foreach updates for the auxiliary Adam parameters. It reads and writes the same
optimizer state as the single-device Muon implementation. Batched bfloat16
matrix products may round differently. The default is ``batched: false``.
If a process group is initialized when Enerzyme builds the optimizer, the trainer
uses distributed Muon.

Simulation
----------

:code:`dtype: float64` vs :code:`float32`
    Optimization and NEB often need :code:`float64`; MD may use :code:`float32` if stable.

:code:`cuda: true`
    GPU inference for ML calculator; external QC still runs on its own resources.

:code:`log_interval`
    Reduce trajectory I/O frequency for long MD.

For repeated molecular ASE evaluations, each frame gets fresh coordinates and
a fresh force graph. Eligible short-range models can use a radius graph with
``neighbor_list: full``. Compatible shielded Coulomb heads compute their
long-range contribution in blocks. Grimme D3 and D4 can also compute their
coordination and dispersion terms independently of the short-range graph.
This preserves long-range contributions and the forces due to changes in
coordination and partial charges. CUDA block sizes depend on the pair workspace
and available device memory. Unbounded dispersion and Coulomb terms still
evaluate a quadratic number of pairs. Other full-pair consumers retain
explicit edges.

For ordinary shallow-ensemble MD, a final force layer followed by a reduction
to the mean can compute the force from the mean energy in one backward pass.
Uncertainty calculations keep member forces. A positive ``neighbor_list_skin``
can amortize neighbor searches across nearby frames, including periodic frames
with ``neighbor_list: cutoff``. The model still sees its physical cutoff.
For small molecules, the calculator can reuse an explicit pair list to avoid
paying for a new radius search at every step. The simulation, server and
``get_calculator`` loaders freeze compatible inference weights while retaining
coordinate gradients. Passing a model directly to ``ASECalculator`` preserves
its parameter gradient settings.

To measure the calculator on a saved trajectory with your own trained weights,
run from the repository root:

.. code-block:: bash

   PYTHONPATH=. python scripts/bench_molecular_md.py model_dir frames.extxyz --device cuda

The timer covers energy and forces, including ASE input preparation and result
collection. Trajectory reads and the initial warmup precede the timed rounds.
Paired SpookyNet timings against the unified baseline and the former MD branch,
periodic PaiNN timings and CUDA operator memory measurements are recorded in
:file:`test/fixtures/validation/unified_md_operators.json`.

The default SpookyNet, SchNet and PhysNet presets were also measured on a
nonperiodic 5,999-atom HcgC structure with their D4 or D3 heads enabled.
:file:`test/fixtures/validation/molecular_pdb_md.json` records synchronized
GPU force timings, memory peaks, agreement with the explicit CPU reference
and the ASE input graph for each registered default. A radius graph controls
the input edge count. Architectures that enumerate triplets, quadruplets or
a second internal graph can still exceed device memory.

SchNet can combine sender feature lookup, radial weighting and its cutoff
envelope on large edge tensors. PhysNet can also sum the weighted messages
directly into the receiving atoms. PaiNN combines the two gated vector
messages with their receiver sum. ViSNet, QuinNet and Geodite share a kernel
for the inner product of two projected angular features. These optional CUDA
kernels run during eager ASE energy and force evaluation with FP32 or FP64
inputs. PyTorch handles training, compilation, and unsupported layouts or
toolchains. Set ``use_fused_kernels=False`` on the calculator to use its
PyTorch path.

To compare all six models on identical synthetic molecules and weights across
two checkouts, run:

.. code-block:: bash

   python scripts/bench_md_messages.py --reference-tree /path/to/baseline \
     --device cuda --dtype float32 --output md-messages.json

The benchmark times individual energy-and-force evaluations after warmup and
checks the results on each frame. SchNet and PhysNet use short-range energy
models here. The measured configurations, including the larger scalar graphs,
are recorded in :file:`test/fixtures/validation/md_message_passing.json`.

For large CUDA graphs, EquFlash and spherical TACE evaluate radial weights
and tensor products on subsets of edges. ViSNet, FreeCG, TorchMD-ET, eSCN,
EquiformerV2, EquiformerV3 and TECE can compute all messages for a subset
of receiving atoms and recompute their edge activations when taking forces.
Each attention denominator includes the receiver's full neighborhood.
LEFTNet and AlphaNet can recompute their wide local-frame encodings and
directional gates. Dispatch uses graph size and precision. The vector and
local-frame message paths also account for device memory capacity. To compare with
the ordinary calculation on a given GPU, run :file:`scripts/bench_molecular_md.py`
on the same checkpoint and trajectory with and without ``--no-fused-kernels``.

The HcgC measurements in :file:`test/fixtures/validation/molecular_md_receiver_tiles.json`
record synchronized energy and full-force evaluations for 545 and 5,999 atoms,
the median of five timed frames after two warmups, and peak allocated GPU memory.
:file:`test/fixtures/validation/molecular_md_latest.csv` lists the latest measured
latencies for all 59 canonical presets and identifies the source of each row.
The distinct SpookyNet comparison in
:file:`test/fixtures/validation/molecular_md_spookynet_branch_replay.json`
uses one four-member checkpoint to compare the pre-optimization baseline, the
SpookyNet optimization branch, the development branch and the unified implementation
on the same GPU.

Measuring training and prediction
---------------------------------

To compare the shared batch and geometry paths against a baseline checkout,
run the following from the candidate checkout:

.. code-block:: bash

   PYTHONPATH=. python scripts/bench_shared_pipeline.py \
     --reference-tree /path/to/baseline --device cuda --dtype float32 \
     --output model-pipeline.json

The benchmark uses identical weights and a fixed batch of 16 molecules for
SchNet and PaiNN. It alternates baseline and candidate paths on one device,
checks energies, forces and participating parameter gradients, and reports
wall time for batch prediction and force-loss backward. Prediction includes
host result collection. Training includes collation, transfer, forward and
backward. The optimizer step is measured separately when evaluating Muon.
The CPU and CUDA measurements, hardware details and per-preset comparisons
are recorded in ``test/fixtures/validation/shared_performance.json``.

Neighbor list memory
--------------------

Full neighbor lists scale as :math:`O(N^2)`. For large enzyme clusters:

- Use :code:`compressed` in training data
- Avoid storing redundant frames
- Consider smaller QM fragment training sets via extract/annotate rather than full-cluster every step

When to use server mode
-----------------------

:code:`listen` amortizes model load cost over hundreds of short requests (e.g. ORCA optimization loops). For one-off batch predict, use :code:`enerzyme predict`.


Comparing CUDA hardware
-----------------------

Run the baseline and candidate on the **same physical GPU** for each GPU model you want to evaluate.
The paired benchmark uses the active Python environment, two source checkouts, one frozen weight file
and identical coordinates. The repository includes trained SchNet, PhysNet, MACE and SpookyNet
fixtures in :file:`test/fixtures/main_legacy/`.

From the candidate checkout, run the following in an allocated GPU environment. Set
``CUDA_VISIBLE_DEVICES`` to select the intended card when the allocation exposes several GPUs.

.. code-block:: bash

   python scripts/bench_cuda_pair.py \
     --baseline /path/to/baseline-checkout --candidate . \
     --main-fixture test/fixtures/main_legacy/schnet_default.pt.gz \
     --systems bulk_256 --modes infer train --precision float32 \
     --execution eager --out results/schnet-periodic-eager.json

Use ``--execution compile`` for ordinary :func:`torch.compile` or ``--precision float64`` for double
precision. For other presets, supply a pre-refactor snapshot generated by
:file:`scripts/snapshot_cores.py` via ``--snapshot``. Omitting ``--systems`` covers the molecular batch,
256-atom periodic cell and 2000-atom cluster. Use ``--order ab`` for a shorter single comparison.
The default runs baseline, candidate, candidate, baseline in fresh processes. Each process warms up
twice and reports the median latency and peak allocated memory over five repetitions.

The JSON identifies the physical GPU UUID, compute capability, memory, CUDA runtime, PyTorch and
Triton versions, source revisions and fixture hash. Timings require matching energies, forces and
every active training-weight derivative across checkouts and against each checkout's native
reference. The default threshold is 3% for each time and memory comparison. The command returns
a nonzero status if any requested cell fails. Record a separate JSON on each target GPU. A
V100 measurement establishes its result on Volta; Ampere, Ada, Hopper and Blackwell timings
require measurements on the respective devices.

The model code chooses CUDA paths using the tensors' device, dtype and training or compilation
mode. E2Former's optional Triton QK and value kernels use the PyTorch path for FP64 and
:mod:`torch.func` transforms. Check the sparse-kernel numerical tests and a model with periodic
image offsets on the target card:

.. code-block:: bash

   python -m pytest -q test/test_e2former_triton_parity.py test/test_cuda_periodic_forces.py

PENNe molecular inference
-------------------------

For repeated energy and force evaluations on a single isolated molecule,
capture the default stack once on CUDA. Use the same floating-point dtype
and device for the model and batch. The following assumes a trained model
and an Enerzyme input dictionary.

.. code-block:: python

   from enerzyme.models.penne.inference import MolecularReplay

   replay = MolecularReplay(model.eval(), batch, skin=0.5, scf_steps=4)
   energy, forces = replay(batch["Ra"])

The captured graph owns a snapshot of the weights, species and charges.
It builds buffered neighbor lists and caches the H and heavy-atom indices.
Each call recomputes distances, energy and forces. If any atom moves half
the skin from the reference point, the evaluator uses a fresh neighbor list
and eager evaluation. Recapture around the new coordinates to restore the
fast path. If the captured SCF budget is insufficient, the evaluator retries
with the model's full iteration budget. The returned tensors are detached.

Use :code:`python scripts/bench_penne.py --device cuda --replay` to compare
dense evaluation of both experts, the default routed stack and replay.
The script checks energy and force agreement before reporting replay time.
Use :code:`--train` without :code:`--replay` for force-loss backpropagation.
Routing can reduce memory while adding latency for small GPU batches.
