Compare MD, compiled and precision settings
===========================================

Compare MD settings
-------------------

Use ``--mode md`` to run the frozen potential with MD kernels enabled.
Every selected frame contributes to label errors as before. On each
control frame the evaluator also runs the same weights, graph, device
and precision with MD kernels disabled. A kernel may fall back when the
device, data type or operation is unsupported.
The report records ``sample.kernel_dispatch`` as ``untraced``. Both settings
can execute the same fallback. A zero prediction gap can therefore occur
even when no specialized kernel ran.

.. code-block:: bash

   enerzyme assess my_model.yaml --checkpoint trained.pt --device cuda \
       --dataset heldout.npz --frames 0 5 9 --mode md --repeats 10 \
       --limit kernel_Fa=1e-4 --limit median_ms=5 --json

For a calculator with a cutoff neighbor list, also pass
``--graph-radius`` with the actual list radius. In MD mode, a radius
graph carries the same cell and periodic flags as the ASE cutoff
calculator. An isolated molecule gets a zero box with all three flags
off. This also applies to the disabled control and the independent
precision and device checks. Only ``--stress`` requests the homogeneous
strain derivative. Compare graph digests after rerunning older MD
reports that omitted the box.

For a wire or a slab, request ``--limit reimage_Fa=1e-5`` to test a
change of periodic representative at fixed edge displacements. Only
periodic lattice directions may move the atom. A frame with no periodic
direction cannot supply this evidence. Look for ``reimage_frames`` and
the chosen lattice shift in ``sample.control_maxima.reimage``. Choose
the limit in the force units of your model.

``kernel_E`` and ``kernel_Fa`` measure the largest same-device changes in
total energy and the Frobenius norm of the force difference. With ``--stress``, ``kernel_stress`` adds
the largest Frobenius norm of the stress difference. Inspect the original
frame numbers in ``sample.kernel_witnesses``. The two enabled predictions at
the original pose are each compared with the same disabled prediction.
Compare these changes to the repeat noise. ``--reference-device`` measures a separate hardware change.

With timing enabled, the output records both times for each graph.
The median of their ratios (disabled time divided by enabled time) is
``sample.timing.median_speedup``. Above one, the enabled setting was faster
in the median comparison. Below one, it was slower. The ratio includes
timing noise. Use a separate dispatch trace before attributing a change
to a particular kernel. The latency and memory budgets apply to the
enabled execution. No CUDA Graph capture or neighbor-list
construction is included. For end-to-end MD see
:doc:`../operations/receiver_execution`.

Diagnose a difference between compiler versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If changing the software stack changes the answer on the **same**
device, first load the same weights and buffers, keep the graph fixed
and compare the ordinary path. Then check individual fused operations
with an input, a cotangent and a perturbation to the cotangent or one
of the inputs. A forward check alone can miss a wrong second derivative.

For example, a smooth attention score uses

.. math::

   f(x)=\alpha x+(1-\alpha)x\sigma(x),\qquad
   f''(x)=(1-\alpha)\sigma(x)(1-\sigma(x))
              \left[2+x(1-2\sigma(x))\right].

An FP64 tensor does not guarantee FP64 coefficients. With
:math:`\alpha=0.2`, Triton 3.1 emitted the FP32 value
``0.20000000298023224`` in a binary64 instruction. An FP64
reference using the same rounded number would miss this error. The
kernel now constructs the slope and its complement separately in
the working dtype. Likewise, rounding a squared cutoff from
``10.0489`` to ``10.04889965057373`` can flip a strict comparison.
Include values on both sides of the boundary when testing a physical
term. Inspecting code generated for SM70, SM80 and SM90 caught these
differences. Only the V100 runs establish execution on hardware.

With the public EquiformerV3 MPTrj weights, change only the smooth
activation constants and repeat both implementation orders on the same
rotated Si, LiF and MgO graphs. On PyTorch 2.5.1 with Triton 3.1 the
largest scaled FP64 component discrepancy between the upstream and
recipe paths fell from :math:`1.31\times10^{-9}` to
:math:`2.12\times10^{-15}`. PyTorch 2.13 already gave errors near
:math:`2\times10^{-15}`. Both FP32 stacks stayed near
:math:`1.4\times10^{-6}`. The upstream nonfinite derivatives on
axis-aligned probes persisted. A tighter arithmetic match on smooth
inputs gives no evidence of continuity at a singular pose.

A second control uses an equivalent tensor view. For example,
``z.conj().imag`` can carry a negative sign outside the underlying storage.
A kernel reading a raw pointer must first resolve that sign. The same
applies to a restored activation or cotangent. When testing custom
saved-tensor hooks, check the whole derivative path. Ordinary indexing
outside a fused kernel can also depend on how integer tensors are
restored. Use dense, sign-resolved indices for a reference run.

Separate a structure sum from its atomic terms
----------------------------------------------

For a single structure use :math:`E=\sum_i E_i` as a control.
Recompute that sum from the same atomic energies. Compare the result
with the reported total and then with a wider calculation of the whole
model. This separates addition error from the atomic prediction error.
Enerzyme uses a dense sum when there is one known structure. All
explicit segment indices must be zero. Unspecified partitions, multiple
structures and empty rows keep their own reduction semantics. The same
rule applies to raw charge and dipole totals. The reduction keeps the
requested accumulation dtype.

We checked three initializations of a small Allegro on a 23,558-atom
periodic protein in water, repeating each three times. For each run we
kept all FP32 atomic values fixed while changing how we added them.
The table reports median absolute total energy differences from an
independent, same-weight FP64 calculation of the publisher model, in
model units.

.. list-table::
   :header-rows: 1

   * - Target
     - Scatter into one slot
     - Dense sum
   * - CPU, one thread
     - 0.001690
     - 0.000141
   * - V100
     - 0.006313
     - 0.000209

These are numerical controls on random weights. Rounding the same
atomic outputs in a different order can offset an earlier error.
For the isolated 2,489-atom protein on the V100 the median error
increased from :math:`3.66\times10^{-5}` to
:math:`7.02\times10^{-5}`, even though the largest error decreased.
Check the loss and gradients as well as the total.

Check the actual compiled callable
-----------------------------------

When wrapping the model in ``torch.compile`` yourself, compare its
forces and force-loss gradients with the unwrapped model. Keep one
geometry with nonzero forces. Check a graph break inside a coordinate
pullback even if the forward values match. ``assess`` does not apply an
extra ``torch.compile`` around the model.

For example, on CPU in FP64, a one-block Equiformer with
``backend="aot_eager"`` on PyTorch 2.5.1 reproduced the energy exactly
but gave zero forces after a graph break around species encoding. The
reference force norm was 0.62145. The largest absolute parameter
gradient difference was 1.418 for the sum of squared energies, forces,
atomic charges and molecular dipoles. Replacing just the one-hot operation
by a fixed-width scatter restored the forces exactly and reduced the
gradient difference to :math:`4.44\times10^{-15}`. On 2.13.0 both
encodings passed this particular check. The shared indicator operation
uses the fixed width for embedding, charge and frame inputs. A regression
test also requires a complete graph for an isolated pullback.

Three checks catch changes that a single energy comparison misses.

* **Start away from equilibrium.** In an FP64 CPU test with nine atoms,
  PyTorch 2.5.1 AOT eager initially returned the correct energies but
  zero forces for MatterSim, HyFF and MACE. Their maximum absolute
  reference force components were 0.01716, 0.01617 and 0.02569. Prepare
  discrete membership before differentiating distances. If custom code
  still breaks a coordinate trace, Enerzyme keeps the 2.5 pullback with
  its eager energy. Compare the first nonzero call and a later call.
* **Check which parameters receive gradients.** A batch can contain
  only self pairs after filtering. An unused neighbor weight should
  retain a ``None`` gradient. A zero tensor lets AdamW decay it.
  Use ordinary compilation when a batch may lose its final neighbor.
  Compare one optimizer step as well as the force loss.
* **Repeat with the same seed and inspect the next draw.** A last bond
  update can have no consumer but still advance the random stream before
  a node update. Enerzyme orders its native dropout masks in compiled
  force training. Inside checkpointed regions PyTorch manages random
  state during recomputation. Check dead draws and any custom dropout
  separately there.

Component budgets and aggregate errors answer different questions. For
one initialized DimeNet on the same 2.5.1 CPU stack the FP32 force loss
had matching forward outputs and a relative parameter gradient error of
:math:`3.67\times10^{-7}`. Still, 1,156 of 2,100,070 components exceeded
:math:`|\Delta g_i|/(1+|g_i|) \le 5\times10^{-4}`. Using the native
SiLU pullback in the diagnostic removed those exceedances. The bilinear
path now keeps the eager derivative schedule on that stack. The FP64
comparison still matters because the two FP32 schedules can share
large errors.

Distinguish device and coefficient errors
-------------------------------------------

On 256 held-out aspirin frames the same EquFlashV2 checkpoint gave
the following maximum force differences (kcal/mol/Å). The controls use
the Frobenius norm over the 21 atoms. Each row compares a CPU and a
V100 at the same precision and evaluates the symmetry controls on the
V100. The third repeats the experiment with regenerated coefficients.

.. list-table::
   :header-rows: 1

   * - Execution
     - CPU vs V100 at fixed pose
     - Worst symmetry control
   * - FP32
     - 6.46e-4
     - 1.08e-3
   * - Cast to FP64
     - 1.13e-12
     - 1.87e-6
   * - FP64 with six Wigner tables rebuilt
     - 1.02e-12
     - 2.54e-12

The cast made the two devices agree much more closely. The residual
rotation error required a separate coefficient check. The force MAE
remained 2.566 kcal/mol/Å to the displayed precision in all three cases.

Replay a precision policy on new frames
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use a separate set of inputs to see how well a
:doc:`saved inference policy <recipe_rotation_selection>` transfers.
This example uses untrained weights. Frame 0 screens the candidates,
frame 1 joins the rotation validation, and only frame 2 enters the
assessment.

.. code-block:: bash

   enerzyme examples water.extxyz --output water.extxyz
   enerzyme precision schnet --init-seed 105 --dtype float32 \
       --dataset water.extxyz --frames 0 --holdout-frames 1 --try-fp64-inputs \
       --tolerance E=0.001 --tolerance Fa=0.001 --output selection.json
   enerzyme assess schnet --init-seed 105 --dtype float32 \
       --dataset water.extxyz --frames 2 --precision-policy selection.json \
       --limit rotation_Fa=0.001 --require-pass --json

Use the same model, checkpoint, source dtype, device and runtime
settings in both commands. Replay verifies the saved selection and
uses evaluation mode without freezing the model. The JSON field
``precision_policy`` identifies the selection by name and digest.
For each of ``calibration`` and ``holdout``,
``sample.policy_graph_matches`` counts evaluation frames with identical
model input tensors. Version 3 adds ``sample.policy_reordered_graph_matches``
for additional frames that match after permuting directed edges together
with their image offsets. Recent selections additionally expose
``sample.policy_input_graph_matches`` for graphs that become equal only
after casting floating inputs to the selected input dtype and identifying
both signs of zero. For instance, writing FP64 coordinates to an FP32
file and reading them back may change the source bytes while leaving an
FP32 model's inputs unchanged. Mixed policies with FP64 inputs keep
those inputs wide for this check.

The first applicable match counts once per frame and split. These
checks preserve duplicate edges and every other input tensor including
charges and any cell supplied to the model. Labels and row IDs do not
enter the checks. They do not try to recognize reordered atoms,
rigid transforms or graphs with different skin edges.

Any match adds ``precision_policy_overlap`` to the review
reasons. Both splits informed the choice, so use fresh frames to
assess transfer. Zero matches alone cannot establish independence.
Version 4 requires fingerprints for the original inputs, reordered
edges and inputs at the chosen precision. Older reports remain useful
for inspection. Rerun selection before deployment.

Only the current checks and limits determine the new verdict.
``rotation_Fa`` here checks a fixed rotation. To estimate exceedance
probability on the new inputs, use ``enerzyme certify --method risk``.

In Python, pass the saved report or its path as ``precision_policy``
to ``assess``. This option measures one graph at a time on the selected
target. Use separate runs for training, frozen or MD execution, batch
checks, stress, trajectories and device comparisons. Preserve the
parameter gradient flags used during selection. A change to even one
parameter's ``requires_grad`` flag invalidates the policy. Freezing can
change which matrix multiplication runs even during evaluation. On a
three-atom FP32 GRACE-FS control, freezing the same weights changed the
force vector by :math:`3.13\times10^{-7}` in L2 norm. A policy selected
with a :math:`10^{-8}` force change budget would miss that difference.
Revalidate in the exact mode used in production.

Keep the same fusion measurements, vetoes and receiver schedule, too.
Changing the receiver tile from four edges to 1,024 on a six-atom
FP32 example changed the force by :math:`1.30\times10^{-7}` in
``first_network.yaml`` and :math:`2.36\times10^{-8}` in ``scalar.yaml``.
The weights were identical. A different order of addition is enough
to invalidate a tight numerical budget. Select precision after
choosing the execution plan.

Use the same attention backend switches during selection and replay.
Both CPU and CUDA can change the implementation of scaled dot product
attention when a backend is disabled. An older performance profile
does not record these switches. Remeasure if you overrode them.
The report checks the environment when applying the policy. Reapply
after a change, including a change made inside a context manager.

On a five-atom FP32 example in eval mode, ScalarNet used one
Flash call by default on CPU and one efficient attention call on
V100. Switching to the math implementation changed force components
by up to :math:`9.8\times10^{-8}` on both PyTorch 2.5.1 and 2.13.0.
Same-setting repeats agreed in this test. Even when a backend switch
has no effect on one shape, replay it on the deployment shapes.

Both ``compile_rotation_precision`` and ``apply_rotation_precision``
keep input fingerprints on the returned Python module. Passing that
module directly to ``assess`` reports ``precision_policy.source`` as
``attached`` and checks every retained selection. This is provenance
only. An explicit ``precision_policy`` request verifies the saved
configuration, defaults to ``eval`` and reports ``replay``.

If you select again on a returned model, save each report. Replay them
in order with ``apply_rotation_precision``, even when an earlier policy
chose ``original``. A bare ``state_dict`` carries no policy history.
Older chained selections without ``design.prior_policies`` cannot detect
a missing step. Repeat those selections before assessing transfer.
Standalone reports need no such field.
