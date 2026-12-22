Inference with a fixed neighbor graph
=====================================

.. _recipe-fixed-graph:

Reusing a neighbor graph for force inference
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If the same atoms stay within the cutoff over many evaluations, the
compiler can reuse their sparse indices and pack frozen weights once.
Start with a standalone recipe or a named model with recipe blocks.
Load the checkpoint and select the device and precision before freezing.
This example computes energy and conservative forces on CUDA.

.. code-block:: python

   import torch
   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import freeze_recipe

   model = build_model("visnet", build_params={"block_backend": "recipe"},
                       verbose=0).cuda().eval()
   i, j = torch.where(~torch.eye(4, device="cuda", dtype=torch.bool))
   batch = dict(Ra=torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                                 [0., 0., 1.]], device="cuda", requires_grad=True),
                Za=torch.tensor([6, 1, 1, 1], device="cuda"),
                idx_i=i, idx_j=j, N=[4], batch_seg=torch.zeros_like(i[:4]))
   snapshot = freeze_recipe(model, batch, triton=True)
   print(snapshot.blocks[0].fn.fixed_ops)
   out = snapshot(dict(batch))
   print(out["E"], out["Fa"])

The snapshot owns a copy of the weights. Rebuild it after a checkpoint,
device or precision change. Keep gradients enabled for coordinates.
The default ``triton=False`` uses PyTorch and also runs on CPU. The
Triton path targets FP32 CUDA inference with a single coordinate
derivative. Use the ordinary model for training with a force loss.

The ``fixed_ops`` list shows what the compiler selected for each block.

* ``parallel_linear`` packs independent projections of the same tensor.
  For example, moving a value projection after the score calculation
  still lets it share a matrix multiply with the query and key.
* ``filtered_head_dot`` reads the two node banks and a channel filter
  directly. ET and ViSNet both use this form. The unfiltered
  ``head_dot`` and ``weighted_sum`` also apply to the standalone
  :download:`sparse attention example <../../../enerzyme/config/recipes/sparse_attention.yaml>`.
* ``sum`` reduces incoming edge values. The sparse index handles
  unsorted receivers without changing the order of the edge features.

The sparse calls compare the live endpoints with the saved indices.
A changed cutoff list uses the original sparse math for that call.
The optimized path becomes available again when the endpoints and
their order match. Checking fresh CUDA indices can synchronize the
device. The snapshot skips the layer calibration plan and raises an
error if no block exposes compatible operations. The default named
model keeps its usual execution plan.

Time both paths with the same weights and positions. The benchmark
checks energy and forces against the native model and reports extra
peak CUDA allocation above resident weights and caches.

.. code-block:: bash

   python -m scripts.benchmarks.compiler.bench_recipe_binding visnet --device cuda --sizes 216 \
       --fixed triton --warmup 3 --repeats 20

Two V100 trials in :file:`test/fixtures/validation/fixed_recipe.json`
compared a frozen recipe with its optimized copy. Each trial used
20 alternating pairs after warmup. The ratio below is the median
of paired times, ordinary divided by optimized. A ratio below 1
means the optimized path took longer. Snapshot setup and resident
allocations are excluded.

.. list-table:: Energy and force inference with random FP32 weights
   :header-rows: 1

   * - Model
     - Atoms
     - Trial 1
     - Trial 2
     - Extra peak memory saved
   * - ET
     - 64
     - 0.964
     - 0.962
     - 10.8%
   * - ET
     - 216
     - 0.978
     - 0.967
     - 11.1%
   * - ET
     - 384
     - 1.015
     - 1.017
     - 11.2%
   * - ViSNet
     - 64
     - 1.014
     - 1.003
     - 3.1%
   * - ViSNet
     - 216
     - 1.030
     - 1.029
     - 4.0%
   * - ViSNet
     - 384
     - 1.026
     - 1.029
     - 4.0%

For training, ``explain_rewrites(model, algebra=True)`` can offer
``parallel_linear`` separately on live matrix projections. Calibrate
that candidate on your own batch using :ref:`recipe-bound-search`.
This version reads the current weights on every call and preserves
which branches receive a gradient.
