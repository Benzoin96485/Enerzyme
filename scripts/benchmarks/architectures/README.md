# Comparing fixed potentials

Use [`enerzyme assess`](../../../docs/user_guide/models/recipe_assessment.rst) for one design. Use the scripts below when two implementations claim to compute the same function. The three default comparisons need the publisher code only in the benchmark process. The optional xPaiNN preset also uses XequiNet components at runtime.

For vector messages, [compare complete ET and ViSNet models](vector.md). This covers a released MD17 aspirin model, its original cutoff convention and the effect of an energy offset on the gradient check. For angular products, [compare published Allegro models](allegro.md).

For released molecular models, [check matched Tauri and MACE-POLAR controls](../../../docs/user_guide/workflows/simulation_tasks.rst#match-the-tauri-potential-before-comparing-kernels) before timing. Match the long-range cutoff even if the neighbor list is unchanged. The Tauri Flash control used an adapted CPU interpreter and supplies no GPU timing.

## What is compared

The energy and force benchmark takes one fixed graph, including any directed periodic image pairs. It times distances, bases, message passing, the readout and coordinate differentiation. Training adds the backward pass of $L=\operatorname{mean}(E^2)+\operatorname{mean}(F^2)$, including mixed derivatives. It excludes the optimizer. Inference freezes all parameters. Neither mode includes neighbor search, disk I/O or host transfers of input graphs.

The current eager timer clears parameter gradients once before starting
the clock. It balances each route's position and the preceding route
within each timed round using a Williams design. For `n` even, use a
multiple of `n` repeats. For `n` odd, use a multiple of `2n`. Two routes
alternate and three routes visit all six permutations. Check each
route's zero-based `sample_positions` alongside `samples_ms`. An OOM
can unbalance the remaining calls. Captured replays still run separately
so two graph pools need not fit at the same time.

The objects share the publisher's initialized weights (seed 43 except where stated), basis constants, graph, direction convention and atomwise head. Use these workloads to measure execution and numerical agreement. They do not measure generalization error. For trained comparisons see the [MatterSim ASE protocol](../../../docs/user_guide/models/recipe_public_variants.rst#independent-calculator-check) and [MD17 training and contact experiments](../../uno_real_contacts.md).

| Implementation | Configuration | Adaptation |
| --- | --- | --- |
| [TorchMD-ET](vector.md) | Six layers, width 128, eight heads. Random control or published MD17 aspirin ZIP | Shared 5 Å graph, full gated readout. The ZIP uses the original standardization and vector cutoff setting. |
| [Microsoft ViSNet](vector.md) | Nine layers, width 256, degree two | Packed vector projections and a complete readout on degree-one and degree-two features. Nonperiodic inputs only. |
| [SchNetPack 2.0.4 SchNet](https://github.com/atomistic-machine-learning/schnetpack/blob/v2.0.4/src/schnetpack/representation/schnet.py) | 128 channels, four interactions, 128 Gaussian functions | Compare the atomwise network alone. Coulomb and D3 terms would change the function. |
| [SchNetPack 2.0.4 PaiNN](https://github.com/atomistic-machine-learning/schnetpack/blob/v2.0.4/src/schnetpack/representation/painn.py) | 128 channels, three interactions, 20 Bessel functions | Copy the Bessel frequencies and map all interaction, mixing and readout tensors. |
| [Equiformer MD17](https://github.com/atomicarchitects/equiformer/blob/64cb7866f48b9aa156e74a9d6a2ef2663b367437/nets/graph_attention_transformer_md17.py) | Small two-layer model, two heads, 16 exponential basis functions | Use the direct head and the same fixed scatter normalization. Cast the exact one-hot inputs for FP64. |

All three use 5 Å. Build the common list in FP64 from the coordinates rounded to the run precision. The model still evaluates its own strict cutoff. [references.py](references.py) loads the upstream model files without their trainer entry points. The MD17 forward receives the common edge indices. In frozen mode we disable higher graph construction on its force calculation. Use ``--routes api upstream recipe`` to retain a separate control with the publisher's force setting.

The MD17 implementation has no periodic interface. On periodic data alone, the adapter adds image translations at the sender position gather. It checks the gather order and retains coordinate gradients. The small-cell control independently replicates the cell, reads only central energies and sums forces over replicas. Periodic Equiformer results therefore refer to this extension. SchNetPack receives the Cartesian shifts directly.

## Reproduce the checks

Run from the repository root. Point ``SPK`` at the SchNetPack v2.0.4 checkout and ``EQ`` at the Equiformer commit above. Use a separate interpreter with the model dependencies, including e3nn, PyG and torch_scatter for Equiformer. The reference loader bypasses only unused imports and replaces neighbor construction with the supplied graph. Unused external radial and neighbor builders raise if called.

```bash
export PYTHONPATH="$PWD:$SPK/src:$EQ:$PYTHONPATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for backend in native recipe; do
  python -m scripts.benchmarks.architectures.check_references \
      --backend "$backend" --dtype float64 --device cpu --atol 1e-10
  python -m scripts.benchmarks.architectures.check_references \
      --backend "$backend" --dtype float32 --device cuda --atol 1e-4
done
```

Repeat with the other device and precision combinations. Restrict to ``--models painn`` to use only SchNetPack. The check requires matching parameter coverage and differentiates a force-only loss separately. A constant energy bias can be disconnected from force-only training.

Use NPZ files with atomic numbers ``z``, coordinates ``R`` or ``r`` of shape `[frames, atoms, 3]` in Å and an optional single periodic row cell `[3, 3]`. For the results below we used the first 40 structures of original MD17 aspirin and MD22 buckyball catcher from [sGDML](https://www.sgdml.org/#datasets), plus the seven 545-atom HcgC structures from the validation fixture. Extract the latter with

```python
import numpy as np

with np.load("test/fixtures/validation/hcg_md_frames.npz") as d:
    np.savez("hcg.npz", z=d["Z_545"], R=d["R_545"])
```

```bash
for phase in "" "--train"; do
  python -m scripts.benchmarks.architectures.bench_references \
      aspirin.npz catcher.npz hcg.npz --device cuda --replay \
      --frames 0 1 3 --warmup 4 --repeats 14 $phase
done
```

Each line contains the graph digest, tensor dimensions, target, raw samples, incremental GPU memory and discrepancies. The order of ordinary routes reverses on alternate trials. Each replay is measured separately to release its graph pool. A GPU timing synchronizes both ends. Repeat without ``--replay`` for CPU measurements. Set the thread counts explicitly and repeat the experiment when changing target or precision.

The default comparison uses the first timed sample from each route. Add ``--check-repeats`` with at least two timed samples to check for later excursions, including in replay. Each ``repeat_checks`` record compares a later sample with that route's first result (``vs_first``) and, for other routes when available, with the fixed publisher result (``vs_upstream_first``). Copying and comparing outputs takes place after the timer and peak measurement. A publisher result recovered only after an OOM supplies the first-sample check alone. Inspect the route’s own repeat checks in that case. Checking adds synchronization between steps. Keep a separate run without checking for throughput. Compare the publisher with itself too.

## How close are the outputs?

The isolated and periodic small controls passed both absolute tolerances on CPU and GPU, including parameter gradients. On the three larger sets use the per-value test $|x-y|/(1+|y|)\le\tau$ with reference $y$. The measurements below cover nine frames for each of three networks. The sensitivities include every parameter gradient of the joint loss. A separate check uses FP64 inputs, models and operations.

| Device and precision | Threshold | Total energies outside, of 27 | Force entries outside, of 19,278 | Gradient entries outside, of 9,453,483 | Largest relative L2 gradient error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Xeon, four threads, FP32 | 1e−4 | 0 | 0 | 169 | 1.1e−6 |
| V100, FP32 | 1e−4 | 0 | 0 | 37 | 9.8e−7 |
| Xeon, four threads, FP64 | 1e−8 | 0 | 0 | 0 | 1.7e−15 |
| V100, FP64 | 1e−8 | 0 | 0 | 0 | 2.0e−15 |

Here the recipe runs without capture, and the publisher's force computation is the reference. On V100, comparing each captured computation to its own ordinary path gave 25 outlying gradient entries for the recipe and 28 upstream in FP32. Both counts fell to zero in FP64. A global norm alone misses these outliers. Inspect ``outside``, ``sign_changes_outside`` and ``worst``, including the parameter name, reference value and flat index. One CPU gradient changed sign outside tolerance in the FP32 comparison. Close agreement in FP64 supports the weight mapping. It does not establish the same training trajectory in FP32.

Agreement between two FP32 calculations can hide a shared error. We took the first MD17 aspirin frame, retained the same FP32 coordinates, graph and seed-43 weights in FP64, and used ``--train --per-atom``. The loss was $(E/N)^2+\operatorname{mean}(F^2)$. These are minima and maxima over eight FP32 evaluations of the small Equiformer. Each column counts gradient entries above $10^{-4}$ against a fixed reference.

| Target | Recipe vs publisher FP32 | Recipe with layer fusion off vs publisher FP32 | Recipe vs publisher FP64 | Publisher FP32 vs publisher FP64 |
| --- | ---: | ---: | ---: | ---: |
| Xeon, one thread | 38 | 38 | 121 | 127 |
| Xeon, four threads | 37–38 | 37–38 | 120–122 | 125–127 |
| V100 | 0 | 0 | 113–117 | 114–117 |

The two recipe paths agreed within budget on every run. The CPU discrepancy persisted with layer fusion off. On V100, both implementations agreed with each other while each disagreed with its own FP64 control. To distinguish these outcomes, keep the same first reference across all later repeats. When checking the effect of precision, cast the input tensors from that run. Rebuilding the graph from higher precision coordinates can also change which edges exist.

For a directional control run

```bash
python -m scripts.benchmarks.architectures.check_directional \
    aspirin.npz catcher.npz hcg.npz --device cuda --frames 0 1 3
```

[check_directional.py](check_directional.py) keeps the PyG 2.6.1 DimeNet++ reproduction and changes individual numerical expressions in a private copy. On HcgC frame 1 the largest scaled force difference between PyG and the recipe was 2.09e−4 in FP32. The PyG FP32 to FP64 control alone reached 2.05e−4. Widening just the spherical Bessel evaluation in the reference reduced its discrepancy against PyG FP64 to 8.36e−6. Use the unchanged reference first and keep each intervention separate.

## Which part of the speedup transfers?

Steady-state milliseconds on a 32 GiB Tesla V100, PyTorch 2.13.0, FP32. Each cell is the median of three frame medians. ``U`` is upstream, ``R`` is the recipe, and ``graph`` denotes opt-in CUDA Graph replay. Each graph is captured for the input being timed. The first two columns measure ordinary execution, and the last two control for replay on both sides.

| Step | Model | Atoms | U | R | U graph | R graph |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E + F | SchNet | 21 | 4.34 | 4.89 | 1.11 | 1.06 |
| E + F | SchNet | 148 | 4.50 | 5.04 | 1.97 | 1.76 |
| E + F | SchNet | 545 | 5.83 | 5.56 | 5.02 | 4.82 |
| E + F | PaiNN | 21 | 6.37 | 6.95 | 1.46 | 1.54 |
| E + F | PaiNN | 148 | 6.59 | 7.10 | 3.16 | 3.11 |
| E + F | PaiNN | 545 | 9.29 | 9.15 | 8.21 | 8.39 |
| E + F | Equiformer | 21 | 53.63 | 54.49 | 7.91 | 8.01 |
| E + F | Equiformer | 148 | 54.37 | 55.23 | 15.93 | 15.99 |
| E + F | Equiformer | 545 | 57.26 | 57.59 | 43.41 | 43.27 |
| Backward | SchNet | 21 | 11.33 | 11.48 | 3.00 | 3.59 |
| Backward | SchNet | 148 | 11.95 | 12.21 | 5.19 | 5.61 |
| Backward | SchNet | 545 | 15.54 | 14.78 | 13.12 | 13.41 |
| Backward | PaiNN | 21 | 16.67 | 17.02 | 3.82 | 4.48 |
| Backward | PaiNN | 148 | 17.11 | 17.37 | 8.30 | 8.74 |
| Backward | PaiNN | 545 | 25.56 | 25.42 | 21.99 | 22.99 |
| Backward | Equiformer | 21 | 145.36 | 146.78 | 22.98 | 25.32 |
| Backward | Equiformer | 148 | 149.59 | 152.22 | 46.38 | 48.81 |
| Backward | Equiformer | 545 | 157.17 | 154.37 | 126.60 | 128.55 |

[capture.py](capture.py) supplies known counts to the upstream code and materializes a scalar constant on the device. It records the same force and training work, then copies the inputs and publishes the gradients on replay. This is an experimental upstream control. The recipe also tests graph validity and model state. The ordinary recipe can be slower on small inputs. Much of the speedup over ordinary execution is also available to the captured upstream code. The training gap is largest on small graphs.

Capture includes warmup in the graph recorder and an initial replay after lazy initialization. Across these runs setup ranged from 21 to 925 ms for inference and 47 to 1,491 ms for training. The recorded training pools retained 40 to 1,974 MiB. A small incremental step allocation after capture does not represent the memory of the graph. Inspect ``capture_peak_mib``, ``retained_mib`` and ``peak_mib`` separately.

On a Xeon Platinum 8260 the ordinary PaiNN HcgC result was 536 ms upstream and 574 ms for the recipe at one thread. At four threads the corresponding times were 206 and 176 ms. Even the relative ordering changed. No number in this table selects a default policy for a different target.

## Scale to a protein in water

Use the [OpenMM DHFR benchmark](https://github.com/openmm/openmm/blob/master/examples/benchmarks/5dfr_solv-cube_equil.pdb). The coordinate generator checks its SHA-256 digest. Run it with OpenMM available in a separate environment, then use the model environment for timing. The five snapshots come from short classical MD runs, with no ML predictions in the integrator.

```bash
python -m scripts.benchmarks.architectures.dhfr_frames 5dfr_solv-cube_equil.pdb dhfr.npz
python -m scripts.benchmarks.architectures.bench_references dhfr.npz \
    --models schnet --device cuda --frames 0 2 4 --tile 131072 --warmup 2 --repeats 6
python -m scripts.benchmarks.architectures.bench_references dhfr.npz \
    --models painn equiformer --device cuda --frames 0 2 4 \
    --tile 131072 --tile 262144/0,2 --offload-reference --warmup 2 --repeats 6
```

The 23,558 atoms gave 1,194,232 to 1,194,332 directed image pairs. Each entry gives the frozen energy and force step in ms and incremental memory in MiB. Times and peaks are medians over frames. The tile size is a target and a receiver is never split. ``/0,2`` retains the first and third regions for backward.

| Model | U | R | R, 131072 | R, 262144/0,2 |
| --- | ---: | ---: | ---: | ---: |
| SchNet | 212 / 13,511 | 211 / 10,705 | 326 / 4,293 | unmeasured |
| PaiNN | OOM | OOM | 595 / 2,935 | 487 / 20,148 |
| Equiformer | OOM | OOM | 2,903 / 2,597 | 2,499 / 18,993 |

When the upstream calculation ran out of GPU memory, we checked its outputs separately with tensors saved on the host. There is no timing ratio against an out-of-memory result. The largest absolute force differences for the smaller tile were 4.8e−6, 3.7e−6 and 5.7e−5 in model units in table order. On a separate 2,489-atom protein-only graph with 104,030 pairs, the untiled steps took 20, 38 and 202 ms, with 934, 3,755 and 3,121 MiB incremental peaks. The protein-only graph and solvated box have different densities. These points illustrate resource use, without fitting a scaling exponent.

## SpookyNet with published weights

Use [OUnke/SpookyNet at d57b1fc](https://github.com/OUnke/SpookyNet/tree/d57b1fc02c4f1304a9445b2b9aa55a906818dd1b),
including its root `parameters.pth`. [The adapter](spookynet_release.py)
checks the SHA-256 digest before loading the checkpoint. Only the
upstream comparison imports the publisher package. For example, start
with [the two neutral methylene states](https://github.com/OUnke/SpookyNet/blob/d57b1fc02c4f1304a9445b2b9aa55a906818dd1b/example.py).
Here `Q` is total charge and `S` counts unpaired electrons.

```python
import numpy as np

r = np.array([[0., 0., 0.], [-.865, -.584, 0.], [.865, -.584, 0.]])
np.savez("carbene.npz", z=[6, 1, 1], R=np.stack([r, r]), Q=0, S=[0, 2])
```

```bash
export PYTHONPATH="$PWD:$SPOOKY:$PYTHONPATH"
python -m scripts.benchmarks.architectures.bench_references carbene.npz \
    --models spookynet --spookynet-release "$SPOOKY/parameters.pth" \
    --routes upstream recipe native --device cpu --dtype float64 \
    --frames 0 1 --warmup 3 --repeats 8 --check-repeats --train --per-atom
```

For a frozen E/F check omit `--train --per-atom`. The input is an
isolated molecule in Å with all ordered non-self pairs. A disagreement
between short-range masks aborts the comparison. A training graph
without short edges can give zero gradients on one side and missing
gradients on the other, which changes some optimizer updates. This
comparison accepts such graphs for frozen evaluation only.

For development without the upstream package, use
`SpookyNetRelease(path).model("recipe", dtype=torch.float64)` or
`"native"` from the adapter. The conversion sets the release's radial
weighting and units, splits the element bias into energy and charge
columns and fixes the corresponding scales to one. The inverse map
compares all 498,365 trainable scalar derivatives across 432 publisher
tensors. The D4 coefficient `_s6` stays fixed. Both models disable
stochastic module dropping. The comparison uses
$(E/N)^2 + \operatorname{mean}(F^2)$ without an optimizer step.

An old checkpoint load could leave the D4 table at its initial charge
scale. For neutral singlet methylene on CPU, rebuilding that table
reduced the FP64 absolute errors in the native energy from 9.27e−5
to 5.88e−12 eV, in force components from 4.79e−6 to 3.04e−13 eV/Å and
in loss gradients from 4.55e−4 to 2.89e−11. See the [reference
integral and derivative convention](../../../docs/user_guide/models/math/layers.rst#account-for-dispersion).

### What carries over to larger graphs?

We added a displaced charged control and five size probes at 21, 42,
148, 370 and 545 atoms. These probe execution cost outside the
checkpoint's intended chemistry. They provide no evidence for chemical
accuracy there. Across the eight inputs, frozen and training steps,
FP32 and FP64, CPU and V100 and PyTorch 2.5.1 and 2.13.0, all 128
comparisons passed the component tolerances (1e−4 or 1e−8). The
original run counted the upstream short edges. A subsequent check
confirmed identical masks for all 16 input and dtype combinations
on CPU. New runs check both masks before timing.

Each entry below gives the median of 20 ratios over the five size
probes and the number faster in both run orders. A ratio above one
favors the recipe. CPU used one thread. The two software stacks
used the same GPU family.

| Publisher time / recipe time | Frozen E/F | Force-loss backward included |
|---|---:|---:|
| CPU | 1.342 (16/20) | 1.459 (20/20) |
| V100 | 0.955 (0/20) | 0.998 (5/20) |

The three small methylene controls were slower on CPU in both modes.
The native port also wins many of the larger CPU comparisons. In a
direct recipe vs native comparison on CPU, recipe won both orders
in only 8/40 size probes. These controls measure the full integration
with the default recipe plan. No profile selection was requested. The
historical run reversed all three routes together. Recipe always
occupied the middle position. Each timed path also cleared gradients
after an untimed reset. Use the balanced timer above for new measurements.

### Separating calibration and porting effects

A follow-up on aspirin, tube and HcgC timed six paths in two balanced
cycles. It compared the publisher, the native port, the ordinary
recipe, a repeat of that recipe, a recipe with no measured rules and
a single requested optimization. The extra copies expose ordinary
timing variation and the cost of changing the baseline. The trial
used dense pair scores on a four-thread CPU or an explicit
[scaled Swish scope](../../../docs/developer_fusion.rst#pullbacks-of-scaled-swish)
on V100. All 48 cases passed the component checks in both precisions
and both modes. The ratios below concern warm steps on supplied graphs.

* On CPU compare the trial with the same empty policy. Across tube
  and HcgC the median ratio was 1.044. It exceeded the static repeat
  gap and won in both orders and both cycles in 8/8 FP64 cases and
  4/8 FP32 cases. Aspirin had no dense calls. Comparing that trial
  with the ordinary recipe would still suggest a 1.031× gain.
* On V100 compare the trial with the ordinary recipe. All 99 scaled
  activations ran on each step. Frozen and training ratios were
  1.023 and 1.022 on PyTorch 2.13, 0.997 and 1.009 on 2.5.1.
  The publisher remained faster by the frozen medians. These
  measurements exclude compilation and calibration costs.

### Can a measured choice travel with the weights?

Use the same released checkpoint with two HcgC frames (545 atoms,
296,480 directed pairs). Fit on the first, measure on the second.
Compare the ordinary recipe with the installed policy and compare the
unselected control with the forced dense score. Record the target
with the fit. Run FP32 and FP64, frozen forces and a backward pass for
`(E/N)² + mean(F²)`. The publisher supplies the numerical reference for
both poses, including 498,365 gradient components when training.
Run each setting with four threads. This tests the cost of execution
on a larger graph. These weights describe methylene.

Use separate processes for each PyTorch stack (2.13 and 2.5.1) and
CPU setting (Xeon Gold 6248, Platinum 8260, and the same 8260 with
`ATEN_CPU_CAPABILITY=avx2`, `MKL_ENABLE_INSTRUCTIONS=AVX2` and
`ONEDNN_MAX_CPU_ISA=AVX2`). Each profile includes one structure.
All 24 locally fitted policies used dense scores on the second pose.
Ordinary / auto warm medians ranged from 1.042 to 1.077 with median
1.054. Charging calibration and installation gave projected payback
at 533–920 calls. At 1,000 calls the median projected ratio was 1.016.
Splitting by which arm ran first left 23/24 above one in both orders.
These are short measurements extrapolated to repeated use of that
pose. The cost of the full CLI, including validation, can be higher.

Now reload all six profiles for each precision and mode on each
destination. Check the actual operator and the reason in a fusion
trace. On frame two, all 24 matches executed dense scores. All
120 mismatches declined with `target mismatch`, including 16 changing
only CPU model, 16 changing the instruction set and library controls
on one CPU, and 24 changing only the software stack. An expanded
trace agreed in every case. All replays passed the publisher checks.
Only the fits above measure speed. Agreement on the best operation
does not tell us how quickly it pays back in a different process.

## Ordered angular sums with GemNet-T

Use a local [TUM-DAML checkout at a0164f7](https://github.com/TUM-DAML/gemnet_pytorch/tree/a0164f74217155232d39c35f0bb2c016bd3f44da) and its PyTorch dependencies for this optional comparison. The adapter reads the upstream configuration and fitted scales. The Enerzyme recipe has no dependency on that checkout.

```bash
export GEMNET_PYTORCH_ROOT=/path/to/gemnet_pytorch
python -m pytest -q test/compatibility/test_gemnet_reference.py
python -m scripts.benchmarks.architectures.bench_references \
  aspirin.npz ala.npz catcher.npz hcg.npz --device cuda --models gemnet-t \
  --routes upstream native recipe angular_bmm --seed 1931 --dtype float64 \
  --match-basis-constants --warmup 4 --repeats 10 --check-repeats
```

Add ``--train --per-atom`` for a backward pass on $(E/N)^2+\operatorname{mean}_{ia}F_{ia}^2$.
For the original FP32 implementations, use ``--dtype float32`` and remove ``--match-basis-constants``.
All routes receive the same nonperiodic directed neighbor list. The upstream
API receives precomputed discrete indices, including the triplet and swap
tables. The local routes construct these tables inside the measured call.
Geometry and force differentiation run inside each route. The model has
four interaction blocks, a 5 Å cutoff and a conservative energy head.
We copy the initialized upstream parameters and scales, shift the Z−1
embedding rows and exchange sender and receiver columns at both concatenations.
The same permutations map gradients back. Omitting the two exchanges on the
six-atom control changes one force component by 2.23 even in FP64.

The [upstream basis](https://github.com/TUM-DAML/gemnet_pytorch/blob/a0164f74217155232d39c35f0bb2c016bd3f44da/gemnet/model/layers/basis_utils.py#L14-L81)
rounds spherical Bessel roots to FP32 before normalization. Merely converting
the networks to double retains different constants. The matched comparison
copies the radial prefactor, roots and normalizers on the local **comparison
copy only**. Both sides retain their differentiable basis implementations.
The production model is unchanged.

The following medians in ms use a 32 GiB V100, PyTorch 2.13.0, matched FP64,
one CPU thread, four warmups and ten interleaved measurements per route.
Memory is incremental peak allocation in MiB for the three columns shown.
Frozen runs compute energy and forces. Each angular run checks dispatch in
all four blocks. The forced route isolates the operator choice.

| Mode | Structure | Upstream | Native | Recipe | Angular BMM | Peak upstream / recipe / BMM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | Aspirin | 53.49 | 40.71 | 40.08 | 43.69 | 56 / 94 / 43 |
| Frozen | AcAla3 | 53.10 | 40.26 | 39.72 | 43.90 | 250 / 486 / 153 |
| Frozen | Catcher | 58.00 | 61.88 | 61.04 | 43.82 | 1219 / 2424 / 678 |
| Frozen | HcgC | 159.92 | 239.33 | 238.69 | 97.16 | 5712 / 12179 / 2983 |
| Backward | Aspirin | 180.91 | 129.29 | 128.11 | 133.58 | 193 / 308 / 187 |
| Backward | AcAla3 | 178.99 | 128.04 | 126.70 | 132.19 | 748 / 1454 / 677 |
| Backward | Catcher | 208.00 | 200.54 | 198.91 | 134.92 | 3315 / 6966 / 2879 |
| Backward | HcgC | 561.91 | OOM | OOM | 331.66 | 14903 / OOM / 12537 |

The matched angular route passed the componentwise $10^{-8}(1+|x|)$
test for energy, force and, in training, parameter gradients, including
repeated calls across all 16 V100 comparisons on PyTorch 2.13.0 and 2.5.1.
The median ratio of upstream to angular times was 1.35. The plain recipe
was faster than the angular schedule on the two small molecules. These
are fixed, initialized weights. CPU thread counts can affect the upstream
initialization. Compare routes within a run and retain the reported input
and parameter digests.

On Xeon with three threads we repeated the matched FP64 comparison on
the same four systems in both modes on both stacks. All 16 angular
comparisons passed, with lower elapsed time in all 80 paired calls and
a median upstream / angular ratio of 1.50. The five samples per control
give short-run timings on these processors.

**FP32 has a different outcome.** Across the two software stacks only
8 of 20 jointly timed angular and upstream cases passed the full first-call
and repeat checks at $10^{-4}(1+|x|)$. Four further backward cases on DHFR
ran out of memory. In one FP32 run on DHFR plus 512 waters (4,025 atoms,
8,710,684 triplets), the angular route took 370 ms using 13,627 MiB.
The ordinary recipe ran out of memory. A force discrepancy against upstream
prevents counting this as a validated FP32 speedup. A separate FP64 run
using CPU storage for saved upstream tensors confirmed force agreement
within $4.7\times10^{-11}$ on that input. Offloading supplies a correctness
control only.

For automatic dispatch see [the calibration example](../../../docs/user_guide/operations/performance.rst#measuring-angular-sums)
and [the independent nine-operation network](../../../example/compiler/angle_sum.yaml).
On that program and GemNet-T, 33 two-endpoint CPU and V100 profiles gave
197 disjoint-from-calibration replays. The policy selected the contraction
71 times. All 71 passed and had shorter median times than ordinary replay.
Of the remaining 126, 28 had numerical discrepancies even with no schedule
selected. The same structures recur across modes and software stacks.
In the FP64 frozen GemNet-T HcgC run on PyTorch 2.13.0 the selected frames
alone were 2.46 times faster at the median. Including both unselected frames
gave a ratio of 1.54 for the sums of frame medians.

## Gated messages with residual updates

Use the optional [XequiNet checkout](https://github.com/X1X1010/XequiNet/tree/23b902debc1d21b3443056d387df6b0674b26383) and its model dependencies. The external ``XPaiNN`` is instantiated first. Copy its complete state, including buffers, into the native and recipe implementations. The preset shares the publisher's embedding and other components. This checks the mapping, graph execution and derivatives using initialized tensors. It says nothing about the quality of a fitted potential. A private view of ``NegGradOut`` releases the derivative graph for the frozen ``upstream`` route. The ``api`` route preserves the publisher's flags. Both see identical shifts.

```bash
export PYTHONPATH="$PWD:$XEQ:$PYTHONPATH"
python -m scripts.benchmarks.architectures.dhfr_frames 5dfr_solv-cube_equil.pdb shells --shells
for backend in native recipe; do
  python -m scripts.benchmarks.architectures.check_references \
      --models xpainn --dtype float64 --device cpu --backend "$backend" --atol 1e-10
done
python -m scripts.benchmarks.architectures.bench_references aspirin.npz shells/dhfr0.npz \
    --models xpainn --routes api upstream native recipe --device cuda --warmup 3 --repeats 10
python -m scripts.benchmarks.architectures.bench_references dhfr.npz \
    --models xpainn --routes upstream recipe --device cuda --frames 0 2 4 \
    --train --per-atom --tile 65536 --tile 196608 --warmup 1 --repeats 4 --check-repeats
```

Here ``dhfr0.npz`` contains just the 2,489 protein atoms. The larger finite systems keep 512, 3,584 or all 7,023 waters without periodic images. The final command uses all 23,558 atoms and periodic images. The small isolated and periodic FP64 checks passed at $10^{-10}$ on both CPU and V100, including gradients of the force-only and joint losses. For the two finite inputs the frozen medians in ms were

| Atoms | Processor | Publisher API | Publisher, matched | Native | Recipe |
| ---: | --- | ---: | ---: | ---: | ---: |
| 21 | Xeon, one thread | 51.3 | 44.9 | 46.3 | 45.9 |
| 2,489 | Xeon, one thread | 10,365 | 9,487 | 8,928 | 8,819 |
| 21 | V100 | 32.0 | 28.9 | 30.3 | 30.6 |
| 2,489 | V100 | 113.0 | 112.6 | 106.1 | 106.7 |

The API choice reverses the V100 result on aspirin. A first FP32 force-loss comparison at 4,025 atoms also found six force and one gradient entries outside the budget for both native and recipe. Keep the excursion even if a new run passes.

The [receiver scheduler](../../../docs/user_guide/operations/receiver_execution.rst) can now tile ``split_widths``, ``irreps_scale`` and ``index_add_receiver`` with an initial node value. Each entry gives ms / incremental MiB on a 32 GiB V100. The two finite cases use a single frame. The last row uses medians of frame medians for time and of frame peaks for memory. The loss uses the energy per atom and all force components. OOM means no device-resident timing.

| Input | Recipe, frozen | Tile 65,536, frozen | Tile 196,608, frozen | Recipe, backward included | Tile 65,536, backward included | Tile 196,608, backward included |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,025 finite | 183 / 9,012 | 223 / 2,257 | — | 859 / 15,431 | 1,155 / 4,016 | — |
| 23,558 finite | OOM | 1,250 / 7,564 | 1,223 / 9,514 | OOM | 6,505 / 12,441 | 6,392 / 16,853 |
| 23,558 periodic | OOM | 1,437 / 8,552 | 1,405 / 10,199 | OOM | 7,514 / 13,471 | 7,378 / 17,885 |

For the complete finite box (1,029,204 edges), both tile sizes passed the FP32 comparison with the external implementation, including parameter gradients. Frozen checks used saved tensors on host and force-loss checks used managed memory for the publisher when it ran out of memory. These controls supply no performance baseline. Adding periodic images increased the edge count to about 1.19 million. In the separate force-loss comparisons, frames 0, 2 and 4 had 5, 0 and 9 outlying force components for 65,536 and 5, 0 and 7 for 196,608. Energy and parameter gradients passed. See [the fixed-graph sign diagnostic](../../../docs/user_guide/models/recipe_assessment.rst#check-for-sign-changes-on-a-fixed-graph) for repeated failures on both sides. All runs here use PyTorch 2.13. No tile size is selected globally.

## Check the same operator in different networks

For each degree the real Wigner matrix is
$D_\ell=Z_\ell(\alpha)J_\ell Z_\ell(\beta)J_\ell Z_\ell(\gamma)$.
The three $Z$ factors share their frequency and index vectors. Stacking the angles
lets one sine, cosine and pair of indexed writes produce all three factors.
The matrix product, coordinate charts and degree tables stay unchanged.

We compared sequential and stacked factors in the same loaded FP32 models
(seed 43) in A–B–B–A order with three warmups per block. The six definitions were
`attention_so2`, EquiformerV2, EquiformerV3, eSEN, eSCN and `so2_transport`.
Entries are medians of six ratios of complete step times (sequential / stacked).
Force training includes the parameter backward pass. Coordinates and edges
are already on the device.

| System | V100 frozen | V100 training | CPU frozen | CPU training |
| --- | ---: | ---: | ---: | ---: |
| Aspirin, 21 atoms | 1.06 | 1.06 | 1.02 | 1.02 |
| Catcher, 148 atoms | 1.05 | 1.05 | 1.00 | 1.00 |

CPU outputs and gradients matched exactly in these runs. On V100 the largest
absolute force component differences for the two stacked blocks were 6.0e−7
and 5.4e−7, compared with 7.2e−7 on a repeat of the sequential block.
The largest parameter gradient difference divided by one plus the absolute
reference entry was 3.77e−4, compared with 3.71e−4 on the repeat.
The largest additional peak allocation was 2.61 MiB.
These are observations on individual initializations, without a portable speed guarantee.

## Fixed-frame SO(2) and attention blocks

Use [bench_so2_blocks](bench_so2_blocks.py) to isolate the message or transformer block. The local parity fixtures pin [eSCN](../../../test/fixtures/escn_upstream), [EquiformerV2](../../../test/fixtures/equiformer_v2_upstream) and [EquiformerV3](../../../test/fixtures/equiformer_v3_upstream). Their READMEs describe the small import and loading adaptations. Run from a source checkout with the test dependencies.

```bash
python -m scripts.benchmarks.architectures.bench_so2_blocks aspirin.npz hcg.npz \
    --channels 32 --lmax 2 --mmax 2 --frame 0 --warmup 3 --repeats 8 \
    --threads 1 --device cpu --output so2.jsonl
```

Each side sees the same directed 5 Å graph, species, node tensor $X$, 16 radial features $D$, local frames and probe $P$. A separate seed reset keeps each block's parameters fixed across sizes. Parameter names and values must match before and after the run. Frames, Wigner matrices and graphs are built outside the timer. This matters because the eSCN and V2 fixtures detach rotations. These controls cannot establish coordinate-force agreement with a complete publisher model.

* `forward` returns the block output $Y=B_\theta(X,D)$.
* `vjp` also computes $(G_X,G_D)=\nabla_{X,D}\langle P,Y\rangle$.
* `mixed` differentiates $(\|Y\|_F^2+\|G_X\|_F^2+\|G_D\|_F^2)/N$ with respect to the learned parameters, including the derivatives through both feature gradients.

Timings include fresh input copies and, for the mixed loss, collecting parameter gradients. Alternate the order, compare both ends of the run pairwise and repeat each route against itself. The default component budget is $|a-b|\le10^{-4}(1+|b|)$. Inspect the four `checks` entries in the JSON lines, including `outside` counts. GPU `peak` entries give the incremental allocation in MiB beyond resident model and input tensors.

One thread on a Xeon 8260, FP32, PyTorch 2.13.0 and 2.5.1. Each entry is the median of four fixture / port time ratios on aspirin (21 atoms, 306 directed edges) and HcgC (545 atoms, 19,772 edges) across both stacks.

| Block | Forward | Feature VJP | Mixed loss |
| --- | ---: | ---: | ---: |
| eSCN | 1.362 | 1.466 | 1.308 |
| EquiformerV2 | 1.193 | 1.350 | 1.230 |
| EquiformerV3 | 1.006 | 1.070 | 1.091 |

All 36 comparisons passed. The largest absolute difference was $4.77\times10^{-7}$. The port was faster in 35, with the V3 aspirin forward run on 2.13 at 0.998×. This comparison includes implementation differences throughout the block.

With `--device cuda --repeats 12` on a V100, using the same two PyTorch versions, inputs and seeds, all 36 cases passed and all 36 port medians were lower. The median ratio across all cases was 1.302×. The maximum absolute difference was $4.77\times10^{-7}$ across the observed quantities, including repeat checks.

| Block | Forward | Feature VJP | Mixed loss |
| --- | ---: | ---: | ---: |
| eSCN | 1.480 | 1.455 | 1.335 |
| EquiformerV2 | 1.210 | 1.367 | 1.226 |
| EquiformerV3 | 1.078 | 1.203 | 1.125 |

The port allocated less peak incremental GPU memory in 28 of 36 cases. The difference ranged from −154.41 to +64.45 MiB. These fixed-frame ratios exclude graph construction, rotation derivatives and the rest of the potential. They do not predict the speed of an entire training or MD step.

**Contribution from CPU rotation changes alone.** A separate experiment kept the complete Enerzyme stack and restored the two earlier rotation routines. We compared the same 64-channel weights (seed 419), graphs and force losses in native and recipe execution. Ordered coefficient masks can use a dense row or column selection. With one resolution the fresh matrix product also makes concatenating an empty tensor unnecessary. The controls used both stacks on aspirin at $(\ell_{\max},m_{\max})=(2,2),(4,2)$ with one thread, and 2.13 on HcgC at $(2,2)$ with two threads. The V3 grid was enlarged to 10 by 10 at degree four. Across 34 cases that reached at least one change, 30 ran faster, median 1.012×, and all component checks passed. Of 26 cases without a hit, two V3 force-loss runs on HcgC exceeded the budget. Repeated calls on the same code also showed outliers there. Keep these controls separate from claims about rotation speed or accuracy.

We isolated the V3 repeat error with the same HcgC graph, 545 atoms, 19,772 directed edges, total-energy loss, PyTorch 2.13 and two Xeon threads. Starting from matching inputs, the first differing output in two reduction traces was an `index_put` into a 545 by 3 coordinate gradient. Forcing deterministic algorithms only at those writes reduced four different force arrays to one. Doing so only for scatter and index addition, or only for embedding backward, left four.

We then changed only the two coordinate reads in eager CPU `DistanceLayer` to row selection. Both native and recipe execution went from eight distinct force and parameter-gradient arrays in eight repeats to one each. Median step time changed from 11.86 to 11.79 s and 11.84 to 11.90 s, respectively. Comparing with the old, variable order still found five and four individual gradient differences above the component budget across the eight paired calls. The isolated read plus distance and force calculation cost about 13% more on a 306-edge test and 10% less on the HcgC-sized test with two threads. CPU graph capture and CUDA retain their original reads.

**Isolating the Wigner construction.** One packed rotation can reuse the
central views of $Z_L$ at all lower degrees. The [derivative guide](../../../docs/user_guide/models/recipe_derivative_paths.rst)
gives the indexing identity. We held the input edge frames, degree range
and cotangents fixed and changed only the repeated angle construction.
The operator matrix included 256 and 4,096 edges, FP32 and FP64, forward,
coordinate pullback and mixed derivatives. Degrees 0–2, 0–3, 0–4 and
2–4 provide reuse. With 0–1 only one nonconstant degree remains.

Across 48 multi-degree cases per target both halves of each run were
faster. On a four-thread Xeon 8260 the median ratios were 1.089× and
1.106× for PyTorch 2.13 and 2.5.1. On V100, after releasing the temporary
before concatenation, they were 1.129× and 1.076×. Single-degree medians
were within 0.2% of one. The largest observed component errors scaled
by $1+|\mathrm{reference}|$ were $2.29\times10^{-6}$ and
$7.82\times10^{-15}$ in FP32 and FP64. The V100 mixed derivative peak
changed by −9.53 to +0.69 MiB. The corresponding changes on six complete
MPTrj force calls per target were inside the single-degree timing range.
Report this as a local optimization.

## Test changing neighbor lists

```bash
python -m scripts.benchmarks.architectures.bench_replay aspirin.npz --frames 40 --repeats 4
python -m scripts.benchmarks.architectures.bench_replay hcg.npz --capacity 19968
python -m scripts.benchmarks.architectures.bench_replay aspirin.npz \
    --source example/compiler/attention_so2.yaml --frames 40 --capacity 420 --tolerance 1e-4
python -m scripts.benchmarks.architectures.bench_replay aspirin.npz \
    --source painn --block-backend recipe --frames 5 --capacity 420 --tolerance 1e-4
```

The default compares SchNet, PaiNN and Equiformer with their respective
upstream models. Use `--models painn` to select one matched comparison.
With `--source` you can test a compatible recipe and optional `--checkpoint`
without upstream packages. A named source keeps its execution settings
unless you explicitly request the recipe binding. Use weights compatible
with that binding. Masked replay needs a short-range graph, a receiver
reduction the compiler can isolate and a supported atomwise readout.

The tool builds the input graphs first and warms the reference routes on
frame zero. It reports construction and capture separately. Timed steps
include replay input updates, retries and returned output copies. Extra
copies for validation are outside the timer. In every traversal, compare
each energy and force component against the ordinary recipe and, when
available, directly against the publisher. With `--tolerance t`, abort if
$|y-y_{\rm ref}|/(1+|y_{\rm ref}|)>t$. Omitting the option reports the
differences without imposing a numerical limit. A nonfinite result or
an incomplete force tensor always fails.

Read `pass_ms` alongside the traversal-ordered `samples_ms`. A large
first pass can include initialization on later shapes. `fallback_frames`
lists zero-based positions per traversal. `step_peak_mib` is the maximum
extra PyTorch allocation of any timed step, separate from capture memory.
In `vs_recipe` and `vs_upstream`, `trial` and `frame` locate the largest
absolute error. The largest scaled error can occur elsewhere.

For 40 aspirin frames with 302 to 310 edges, a fixed-count graph hit 80 of 160 calls. A capacity of 352 hit all calls. The masked median was 1.16 ms for SchNet, 1.76 ms for PaiNN and 9.11 ms for Equiformer. At 19,772 to 19,790 pairs on HcgC, overallocating to 22,272 slots slowed down PaiNN. See [memory and replay](../../../docs/user_guide/operations/receiver_execution.rst) for the limits, break-even calculation, changing labels and full ASE runs.

With `--source` we also tested the first 40 MD22 buckyball catcher frames, three timed traversals and the automatically chosen capacity. These V100 FP32 measurements include input updates for the changing graph and exclude neighbor construction. All recorded a hit on each of the 120 calls. We used seeded initial weights for this test.

```bash
python -m scripts.benchmarks.architectures.bench_replay catcher.npz \
    --source enerzyme/config/recipe_esen.yaml --frames 40 --repeats 3
```

| Source | Ordinary ms | Padded replay ms | Edge capacity |
| --- | ---: | ---: | ---: |
| `example/compiler/attention_so2.yaml` | 12.82 | 4.82 | 5216 |
| `example/compiler/rotation_bounds.yaml` | 13.13 | 5.82 | 7776 |
| eSCN | 25.56 | 25.40 | 7776 |
| eSEN | 21.45 | 9.13 | 7776 |
| Equiformer V2 | 24.77 | 13.53 | 5216 |
| Equiformer V3 | 26.19 | 15.47 | 5216 |

The eSCN timing has little headroom in this setting despite perfect hit coverage. Use the [closed-loop test](../../uno_real_contacts.md) to evaluate a trained system when integration and graph construction matter.

### Moving sites in TUCIP

Use an isolated molecule with fixed atomic numbers `z` and coordinates
`R` or `r` of shape `[frames, atoms, 3]` in Å. Pass a short segment,
since each repeat traverses every frame. For the optional upstream
comparison, put the directory containing `tucip` from the
[pinned source](https://github.com/KurbanIntelligenceLab/TUCIP/tree/2a088b80ee6b1692becbdaee377770d931b6c274)
on `PYTHONPATH` and add `--upstream`. The publisher supplies the common
initialized weights in this mode. Without that flag Enerzyme initializes
the model locally. Compare the weight digests before pairing results.

```bash
python -m scripts.benchmarks.architectures.bench_tucip \
    --trajectory segment.npz --device cuda --repeats 3 \
    --live compact --replay --kernels --skin 2.4 --pair-skin 1.2
```

Repeat in a fresh process with `--reverse`. This captures at the other
end. The displacement check and omitted-pair check can each trigger a
retry on a new graph. The original snapshot remains fixed. To isolate
kernel changes on the same inputs, add `--compare-portable`. Each path
reports its own capture time and per-block candidate counts in `setup`.
Those counts describe the prepared layout. The kernel flags record
requests. For static clouds (`--k 0`), choose `--live full`.

The output checks the same components on every traversal with a limit
of $10^{-4}$. Inputs are resident on the device. Dynamic paths include
graph construction. Every fallback includes the unsuccessful replay.
The first timed traversal can contain new compilation or loading costs.
The command measures attempted execution and checks outputs. It does
not independently reconstruct every internal cloud graph. For a
publication comparison, also audit actual support and first-use costs
as in the [trajectory controls](../../../docs/user_guide/models/tucip.rst#test-a-segment-outside-the-capture-window).

**Command checks.** We replayed [MD17 aspirin](https://www.sgdml.org/#datasets)
on a V100 using PyTorch 2.5.1 / Triton 3.1.0 and PyTorch 2.13.0 / Triton
3.7.1. The 1,032 calls include a named PaiNN, a custom SO(2) attention
recipe, three publisher-matched radius models and TUCIP. For 450 calls
we checked the outputs directly against a publisher. Maximum scaled
errors were $1.05\times10^{-6}$ for energy and $7.07\times10^{-6}$ for
forces, rounded up. These include 90 calls each for SchNet, PaiNN and
Equiformer on the supplied graphs and 180 TUCIP calls on the newer stack.
The first three used reporting mode without a rejection threshold.
For the radius models that tried both replays, fixed counts hit on
114/174 calls and a capacity of 420 hit on 174/174. These are correctness
and bookkeeping checks. The three traversals share caches.

## Channel-preserving convolutions

Use the [NequIP S and M builders](https://github.com/mir-group/nequip/tree/627ea6cea84836117e20f15731ac841e176667c0) (seed 123, H/C/N/O/S) and [MACE](https://github.com/ACEsuit/mace/tree/667eee4e58d23a38ff5a75122109ec2025809649) (seed 43). All three use 5 Å and a fixed mean degree of 20. MACE uses two residual interactions, eight Bessel features, harmonics through degree two, `32x0e+32x1o` hidden features, correlation order two, 17 element slots indexed by atomic number and zero atomic offsets. The MACE comparison uses full CG products.

In the benchmark environment alone we used PyTorch 2.13.0+cu126, e3nn 0.6.0 and OpenEquivariance (OEQ) 0.8.3. Make the two upstream checkouts importable as `nequip` and `mace`. The NequIP modifier replaces every tensor product scatter. MACE uses the atomic OEQ convolution with a small adapter to split the two rows of its edge list into separate arguments. Both checks fail if the requested substitution is absent. Enerzyme uses neither backend in its own implementation.

* `upstream` runs the reference, `oeq` the publisher's optimized option and `recipe` the ordinary bound program.
* `products` contracts incoming channels with the angular table and accumulates on the receiver. `grouped` partitions those paths by padded channel and output dimensions. When every path has the same padded shape these two flags run the same kernel.
* `channels_last` permutes gathered node slots so adjacent channels have unit stride. The `segmented` schedule also accumulates adjacent edges with a common destination in registers. It works with any edge order. All schedules use the same recipe object. Inspect `forward_dispatch` for attempts, launches, reordered sites and actual segmented reductions.
* Each transfer records the map $T$ from the original parameters to the weights consumed by the recipe. Compare $J_T^\mathsf{T}\nabla_{T(\theta)}L$ with the publisher gradient. This includes radial rescaling, coupling path permutations, the embedding map and any unused output slice.

Use the first frame from the NPZ inputs above. For the static OpenMM benchmark, order intact waters by increasing distance from their oxygen to the closest protein heavy atom in the PDB coordinates. Restore PDB order at 7,023 waters. `dhfr7023` and `dhfr-box` differ only in the periodic convention. `--shells` writes a new directory from the pinned OpenMM PDB and requires only NumPy.

```bash
python -m scripts.benchmarks.architectures.dhfr_frames 5dfr_solv-cube_equil.pdb shells --shells
for phase in "" "--train"; do
  python -m scripts.benchmarks.architectures.bench_references \
      aspirin.npz hcg.npz shells/dhfr{0,1536,3584,7023,-box}.npz \
      --models nequip-s nequip-m mace --device cuda --warmup 4 --repeats 8 \
      --routes upstream recipe products grouped channels_last oeq $phase
done
```

Repeat with `--routes upstream recipe` on CPU and for FP64. Test the triclinic image convention separately by including this file.

```python
import numpy as np
np.savez("shear.npz", z=[1, 1, 6, 7, 8, 16],
         R=[[[.1, .2, .3], [5.5, .7, 1.4], [.4, 3.6, 2.4],
             [3., 2., 3.], [2., .1, 5.3], [3.5, 3.6, 1.2]]],
         cell=[[6., .2, -.8], [.4, 6.2, .2], [.5, .2, 6.]])
```

On aspirin, the triclinic cell and HcgC, all three models agreed with the ordinary publisher reference on CPU and V100 in both training and frozen evaluation. With $d(x,y)=\max_i|x_i-y_i|/(1+|y_i|)$ we used $10^{-4}$ for FP32 and $10^{-8}$ for FP64. The largest absolute FP64 differences were $5.7\times10^{-14}$ in energy, $1.1\times10^{-15}$ in forces and $1.5\times10^{-12}$ in the parameter gradient.

### V100 scaling and the choice of loss

Entries give median ms / maximum incremental MiB for eight FP32 steps after four warmups. The run used `--routes upstream recipe grouped channels_last oeq` in forward and reverse order. Weights stayed fixed throughout. The protein has 2,489 atoms and 104,030 directed edges. The periodic box has 23,558 atoms and 1,194,232 edges. OOM means that the step did not fit in this 32 GiB process. Use OEQ for the numerical comparison when the ordinary publisher path does not fit.

| Frozen energy and forces | Upstream | Recipe | Grouped | Channels last | OEQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| NequIP-S, protein | 13.4 / 745 | 14.2 / 840 | 7.8 / 376 | 7.8 / 376 | 6.8 / 360 |
| NequIP-M, protein | 196.6 / 4305 | 196.8 / 4812 | 41.9 / 1555 | 34.7 / 1585 | 34.1 / 1410 |
| MACE, protein | 37.9 / 1074 | 37.4 / 1090 | 14.3 / 479 | 13.9 / 485 | 13.8 / 448 |
| NequIP-S, box | 135.7 / 8515 | 135.6 / 9562 | 58.6 / 4234 | 58.0 / 4234 | 61.9 / 4056 |
| NequIP-M, box | OOM | OOM | 423.8 / 17390 | 345.5 / 17649 | 347.8 / 15834 |
| MACE, box | 396.7 / 12237 | 393.6 / 12419 | 130.0 / 5381 | 122.7 / 5424 | 111.8 / 5048 |

| Same inputs with loss backward | Upstream | Recipe | Grouped | Channels last | OEQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| NequIP-S, protein | 41.0 / 1757 | 43.0 / 1772 | 24.7 / 1305 | 24.7 / 1304 | 24.8 / 1288 |
| NequIP-M, protein | 630 / 10703 | 635.7 / 10722 | 126.6 / 3884 | 106.6 / 3884 | 113.6 / 3868 |
| MACE, protein | 121.2 / 2507 | 123.1 / 2521 | 47.7 / 1710 | 45.8 / 1710 | 43.0 / 1696 |
| NequIP-S, box | 422.9 / 19801 | 434.8 / 19971 | 223.9 / 14614 | 221 / 14616 | 248.4 / 14423 |
| NequIP-M, box | OOM | OOM | OOM | OOM | OOM |
| MACE, box | OOM | 1335 / 28492 | 477.8 / 19215 | 449.3 / 19218 | 401 / 19024 |

All three protein runs passed the pointwise check, including the force-loss gradient. In the periodic NequIP-S box, recipe, grouped, channels last and OEQ exceeded the ordinary publisher gradient tolerance on 44, 39, 53 and 1 entries respectively out of 613,664. For MACE on that box the first three routes exceeded the tolerance on 8, 6 and 9 entries against OEQ.

To isolate amplification by the factor $2E$ in the derivative of the first loss term, rerun training with `--per-atom`. Every route then differentiates $L=\operatorname{mean}((E/N)^2)+\operatorname{mean}(F^2)$ while the output check still compares **total** energies. Include aspirin, the triclinic cell, HcgC and the five DHFR cases. All 64 completed comparisons of recipe routes passed the pointwise $10^{-4}$ check on outputs and gradients, 57 against upstream and seven against OEQ. NequIP-M training did not fit for either full box. This experiment changes the objective and uses zero targets. Keep the original failures and check the [actual supervised loss](../../../docs/user_guide/models/recipe_devices.rst) before selecting a training schedule.

A separate comparison included `products`. For NequIP-M on the protein the single launch took 62.9 ms, grouping 41.8 ms. On 21-atom aspirin the same choices took 17.5 and 19.1 ms. [Calibrate](../../../docs/user_guide/operations/performance.rst) including scratch, startup and repeat checks on each target. No atom-count threshold from this table is compiled into a model.

### CPU receiver contractions

For a private channel-preserving product and receiver sum, `bmm` folds the neighbor and input-component indices into one matrix dimension. It reads the live coupling coefficients, packs uneven degrees, and recomputes scaled features in the pullback. See the [derivation and workspace limits](../../../docs/user_guide/operations/receiver_execution.rst#fuse-a-channel-product-and-its-receiver-sum-on-cpu). No accelerator package is needed for this route.

Use the same NequIP and MACE checkouts and copied parameters as above. For the CPU series, use the six positions in `shear.npz` with lattice rows `[[6,.5,.2],[0,6,.6],[0,0,6]]`. These runs used Xeon Platinum 8260, PyTorch 2.13.0, e3nn 0.6.0 and one OpenBLAS thread. For example,

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.benchmarks.architectures.bench_references aspirin.npz hcg.npz shear.npz \
    --models nequip-s nequip-m mace --device cpu --dtype float32 --warmup 2 --repeats 5 \
    --routes upstream recipe bmm --check-repeats
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -m scripts.benchmarks.architectures.bench_references shells/dhfr{1536,-box}.npz \
    --models nequip-s mace --device cpu --dtype float32 --warmup 1 --repeats 4 \
    --routes upstream recipe bmm --check-repeats --train --per-atom
```

Run both phases, adding or removing `--train --per-atom` together. Repeat the single-thread tests in FP64. The four-thread series also included aspirin, HcgC and `dhfr512` with all three networks. Each of the 62 settings compared energy, force and applicable parameter gradients against the publisher and ordinary recipe on the same fixed graph. No component exceeded $10^{-4}(1+|x_{\rm ref}|)$ in FP32 or $10^{-8}(1+|x_{\rm ref}|)$ in FP64, including repeat controls. The CPU schedule beat the publisher median in 52 settings. NequIP-S on aspirin and the six-atom cell was slower in the single-thread series. These are matched initialized weights, with no optimizer step or neighbor search in the timer.

Selected FP32 medians in milliseconds. Each cell gives publisher / recipe / BMM. Training includes a backward pass through the forces.

| System | Threads | Model | E + F | Training |
| --- | ---: | --- | ---: | ---: |
| HcgC, 545 atoms | 1 | NequIP-S | 273 / 250 / 225 | 710 / 706 / 653 |
| HcgC | 1 | NequIP-M | 3,937 / 3,757 / 1,613 | 11,876 / 12,244 / 4,733 |
| HcgC | 1 | MACE | 542 / 549 / 298 | 1,817 / 1,808 / 985 |
| DHFR, 4,025 atoms | 4 | NequIP-S | 869 / 836 / 607 | 2,321 / 2,360 / 1,890 |
| DHFR | 4 | NequIP-M | 11,224 / 10,982 / 4,506 | 33,582 / 33,511 / 14,240 |
| DHFR | 4 | MACE | 1,729 / 1,753 / 1,049 | 5,548 / 5,643 / 3,203 |
| Periodic box, 23,558 atoms | 4 | NequIP-S | 5,235 / 5,092 / 3,845 | 14,631 / 14,894 / 12,004 |
| Periodic box | 4 | MACE | 10,612 / 10,578 / 5,973 | 34,108 / 34,120 / 19,569 |

Measure memory in a fresh process per model, route and phase. We sampled Linux `getrusage(RUSAGE_SELF).ru_maxrss` after the first complete call, including imports and setup in the high-water mark. On the box, the three MACE peaks in MiB were 13,196 / 17,746 / 11,599 for E + F and 29,540 / 33,931 / 30,699 for training. NequIP-S training used 20,989 / 22,542 / 24,433 MiB. Faster execution can cost more host memory. Check the deployment precision, shape, thread count and budget before selecting a schedule.

For a scalar gate consumed only by a receiver sum, move the scalar onto the angular input before contraction. In 64 single-threaded CPU checks, the energies, forces and force-loss gradients passed the same component-wise tolerances. On four batches per fit and three trained weighted-path fits, the FP32 median fell from 72.02 to 69.01 ms on PyTorch 2.13 and 66.19 to 63.86 ms on 2.5. The FP64 medians fell from 96.80 to 87.54 ms and 86.54 to 77.09 ms. The initialized EqNorm control got slower on both stacks (FP32 75.95 to 84.57 ms and 74.83 to 84.14 ms). Keep the unmodified route in each calibration.

### Complete linear partitions

In dual e3nn dispatch, a complete set of disjoint slices of the input and the shared weights can use two split operations. To isolate this effect, construct the baseline with `_split_linear_partitions` returning its unchanged graph and the candidate with the normal dispatcher. Hold the contraction schedule, model state, graph and trainable parameter mask fixed. Alternate which model runs first and compare the median times. The program signature records the rewrite.

Across 34 CPU pairs the largest absolute difference between the two runs was zero for energy, force, and where requested stress and loss gradients. The 24 NequIP-S, NequIP-M and MACE comparisons on aspirin and HcgC also passed against the publishers' implementations (largest absolute difference 9.54e−6). The other ten pairs used the EquFlashV2 OAM weights on Si and LiF. The median speed ratio was 1.009× and 28 of 34 pairs favored split. Small changes at this scale can reflect timing noise. In one Si training step with eight atoms and 360 edges on one Xeon thread, `aten::slice_backward` calls fell from 3,283 to 2,536, and median time from 4,310 to 4,007 ms. Treat this as a separate ablation from the receiver contraction.

### Linear maps with multiple outputs

Within a repeated input irrep we can compute

$$[Y_1,\ldots,Y_q] = X [W_1,\ldots,W_q].$$

The compiler checks the complete e3nn program, including the placement
of the common scale factor. Each output needs one path. A changed graph,
bias, hook or unsupported precision keeps the generated forward.
For a direct test use ``grouped_irrep_linears()`` from
``enerzyme.models.mp.nn.md_kernels`` around **both** the forward and the
force-loss backward. With custom activation checkpointing ensure that
the same context covers recomputation. Only a private, frozen replay can
retain the concatenated weights. Never mutate frozen tensors through a
NumPy view, ``.data`` or a raw pointer during staging or replay. Such writes
can bypass the tensor version counter.

Add ``--grouped-linears`` to [the OAM comparison](#equflashv2-oam-and-ggnn).
It adds ``joint_linears`` or, together with ``--md-kernels``, ``md_linears``.
With ``--replay`` the latter also records ``md_linears_replay``.
This compares execution choices within Enerzyme. The upstream columns
in the release check test a different question.

Each of the six Si, LiF and MgO inputs on two PyTorch versions exercised
18 sites. Relative to the split-only control on V100, median speed ratios
were 1.050 for frozen calls and 1.077 for force-loss training. Training
showed 200 component violations across 7 of the 12 pairs. Independent
repeats also exceeded tolerance in 8 pairs. Changing the summation order
can move gradients near cancellation or even overflow for very large
adjoints. Keep this an opt-in trial and verify the loss on the actual
target. The 24 MD and 24 CUDA graph comparisons (two receiver layouts)
all passed the energy, force and stress checks, including repeats. Their
median speed ratios were 1.051 and 1.056 respectively.

We then changed the product calculation as well. For the baseline,
use ``--md-kernels --schedule channels_last`` with the split projections.
For the candidate, use ``--md-kernels --schedule polynomial --grouped-linears``.
Follow the [OAM protocol](#equflashv2-oam-and-ggnn) with the same frames
and cell repeats. The second run must execute 18 sparse polynomial
sites per call. Check the dispatch counts before comparing the times.

All twelve V100 pairs on the two PyTorch versions were faster in each
mode. Median baseline / candidate ratios were 1.080 for frozen E/F and
stress, 1.064 for backward, 1.083 for MD and 1.151 for bilateral CUDA
graph replay. Frozen, MD and replay calls passed the component checks.
Six training pairs had outliers between paths (171 entries total).
Six had differences above the limit between repeats (162 entries).
Keep the force and stress loss as a separate validation target.

### Adjacent receivers

For the follow-up, use the same eight inputs including `shear.npz` and
`--routes upstream recipe channels_last segmented oeq`. For training
use `--train --per-atom`. This run again alternated the route order and
used fixed weights. All times include energy and forces. Training also
includes loss backward. Entries are median milliseconds / peak additional
MiB. The last two columns compare identical parameters on a V100.

| Periodic DHFR box | Upstream | Channels last | Segmented | OEQ |
| --- | ---: | ---: | ---: | ---: |
| NequIP-S frozen | 135.6 / 8515 | 57.9 / 4234 | 53.5 / 4234 | 61.8 / 4056 |
| NequIP-M frozen | OOM | 349.3 / 17648 | 320.6 / 17648 | 348.0 / 15832 |
| MACE frozen | 396.3 / 12237 | 122.7 / 5424 | 113.0 / 5424 | 111.7 / 5048 |
| NequIP-S training | 422.7 / 19801 | 220.8 / 14616 | 216.7 / 14616 | 248.3 / 14423 |
| NequIP-M training | OOM | OOM | OOM | OOM |
| MACE training | OOM | 449.2 / 19218 | 439.3 / 19218 | 401.0 / 19024 |

Across all 48 combinations, segmented execution fit in 46. Use the
ordinary publisher result for 41 and OEQ for the remaining five.
The largest scaled component errors were 3.22e−6 frozen and 3.56e−6
training including gradients. Both missing cases are NequIP-M training
with 7,023 waters. At 2,489 atoms the same model took 196.4, 35.6,
33.3 and 34.4 ms frozen, respectively. For 21 atoms, NequIP-S took
7.8, 7.9, 7.9 and 6.3 ms. A small system or a different edge order
can remove the benefit. See the [order control](../../../docs/user_guide/operations/receiver_execution.rst).

### FP64 receiver products

Use an external weight for each edge and preserve the sender gather
and receiver sum. The segmented schedule reads FP64 banks and accumulates
in FP64. It falls back for unsupported layouts, deterministic reductions
or excess workspace. A scheduled benchmark requires actual dispatch.
Check the `forward_dispatch` record. Generating the plan alone does not
establish execution.

```bash
inputs=(aspirin.npz ala.npz catcher.npz hcg.npz shells/dhfr{0,1536,3584,7023,-box}.npz)
options=(--device cuda --dtype float64 --warmup 4 --repeats 8 --check-repeats)
python -m scripts.benchmarks.architectures.bench_references "${inputs[@]}" "${options[@]}" \
    --models nequip-s nequip-m mace --routes upstream oeq segmented
python -m scripts.benchmarks.architectures.bench_references "${inputs[@]:4}" "${options[@]}" \
    --models nequip-s nequip-m mace --routes upstream segmented --train --per-atom \
    --tile 65536 --tile-schedule segmented
```

Repeat the first command with `--train --per-atom`. Run each model in
its own process to isolate the publisher's global settings. Replace
`oeq` by `recipe` for comparison with ordinary recipe execution.
For a separate untimed correctness check `--offload-reference` can move
saved tensors to CPU. Large force losses can exhaust host memory too.

On a V100 with PyTorch 2.13.0, e3nn 0.6.0, NequIP 0.19.2,
MACE 0.3.15 and OpenEquivariance 0.8.3, the untiled segmented
schedule fit in 47 of 54 cases. Against the ordinary publisher it won
34/41 direct pairs in both execution orders. Against OEQ it won
28/47 by median time and 26/47 in both orders. The median OEQ time
divided by segmented time was 1.014. On PyTorch 2.5.1 the segmented
schedule won 35/41 direct pairs against the ordinary publisher.
Both software stacks used the same GPU family. Each arm retained the
same parameters, ordered graph and force-loss convention. The largest
pointwise discrepancy scaled by one plus the reference magnitude was
below 1e−8 for every available comparison.

| Frozen E/F, ms | Ordinary | OEQ | Segmented |
| --- | ---: | ---: | ---: |
| NequIP-S, 21-atom aspirin | 7.51 | 6.02 | 7.77 |
| NequIP-S, 23,558-atom isolated DHFR with water | 211.94 | 98.35 | 88.34 |
| MACE, same isolated DHFR system | 607.36 | 181.98 | 166.49 |
| NequIP-S, periodic water box | 244.86 | 112.91 | 99.67 |

The segmented forward and reverse kernels use atom counts for index
bounds. The forward also uses the edge count to terminate its loop.
The JIT now accepts different values of those bounds with the same
code while retaining pointer, layout, dtype and tile specializations.
We kept each NequIP-S, NequIP-M and MACE model loaded across eight
changing graphs in both frozen and training modes. On each V100 stack,
device cache entries across the six processes fell from 121 to 89.
Every timed step agreed with both the earlier kernel and the publisher.
Across 96 real graph cases the median warm ratios were 0.999 and 1.000
on PyTorch 2.13 and 2.5.1. Five small training regressions cleared the
repeat screen. This saves specializations with little change to warm
throughput. See the [measured startup effect on public MACE-POLAR-1
trajectories](../../../docs/user_guide/workflows/simulation_tasks.rst#can-a-short-trajectory-recover-setup).

The separate 65,536-edge tile comparison used the five largest inputs,
all three training workloads and frozen NequIP-M, giving 20 cases.
All tiled runs finished. Eight untiled segmented runs ran out of memory.
In all 12 cases that fit both ways, the untiled run was faster. On the
periodic water box NequIP-M training took 3,572 ms with a 15,276 MiB
incremental peak. CPU publisher evaluations checked ten large cases,
including all eight recovered runs. Maximum scaled discrepancies were
2.36e−15 in energy, 1.86e−15 in force and 1.64e−16 in parameter
gradients. Only paired times on the same GPU enter the speed ratios.

### Training with limited device memory

Use the static DHFR shells above with 0, 1,536, 3,584 and 7,023 waters.
For the fully hydrated system, test both isolated and periodic
coordinates. Keep the same 62.23 Å cubic cell as the benchmark in the
periodic case. Run the two commands in the respective reference
environments above.

```bash
inputs=(shells/dhfr{0,1536,3584,7023,-box}.npz)
options=(--device cuda --train --per-atom --warmup 4 --repeats 8
         --tile 65536 --tile 196608 --offload-reference)
python -m scripts.benchmarks.architectures.bench_references "${inputs[@]}" "${options[@]}" \
    --models schnet painn equiformer --routes upstream recipe
python -m scripts.benchmarks.architectures.bench_references "${inputs[@]}" "${options[@]}" \
    --models nequip-m mace nequip-s --routes oeq segmented --tile-schedule segmented
```

The [receiver schedule](../../../docs/user_guide/operations/receiver_execution.rst)
can recompute both the edge program and its first derivative. The two
right-hand columns give an edge target per tile. A graph that already fits
this target follows the ordinary path. On a V100, each column below
reports median ms / peak additional MiB for the periodic graph of
1,194,232 edges. The reference for the last three models uses OEQ.
The loss is $(E/N)^2 + \sum_{i,\alpha} F_{i\alpha}^2/(3N)$ with no optimizer
update. These synthetic losses test the mixed derivatives and scaling.

| Model | Publisher | Recipe without tiles | 65,536 | 196,608 |
| --- | ---: | ---: | ---: | ---: |
| SchNet | OOM | 612.6 / 27000 | 1287.0 / 6451 | 1196.5 / 6470 |
| PaiNN | OOM | OOM | 2302.9 / 4491 | 2222.9 / 7378 |
| Equiformer | OOM | OOM | 12850.7 / 4181 | 12280.9 / 9082 |
| NequIP-S | 248.1 / 14433 | 216.7 / 14623 | 393.4 / 2398 | 344.8 / 3133 |
| NequIP-M | OOM | OOM | 1968.2 / 7720 | 1740.7 / 9728 |
| MACE | 398.8 / 19051 | 439.8 / 19224 | 722.9 / 2374 | 664.4 / 3447 |

Across the five inputs, both tile budgets completed all 30 model and
size combinations. The publisher provided CUDA numerical controls in
28 combinations, including separate runs with saved tensors moved to
host memory. All 56 comparisons had a maximum scaled error below
$4.42\times10^{-6}$ over the energy, force components and all active
parameter gradients. Host storage is only used to check values. It
does not recover an on-device timing.

The remaining two Equiformer cases also have **same-device numerical
controls**. With 7,023 waters the standard CUDA reference ran out of
memory even with host storage on the original run. We retried the
unchanged publisher computation on the same V100 with
`torch.autograd.graph.save_on_cpu()`, a CUDA memory pool backed by
`cudaMallocManaged` and autograd multithreading disabled so backward
allocations used the same pool. Both parameter and graph digests
matched the timing run. Peak virtual allocations were 30,338 MiB
(isolated) and 35,201 MiB (periodic). Neither is a resident device
memory measurement. Both tile budgets agreed with that reference
within $2.60\times10^{-6}$ and $4.53\times10^{-5}$, respectively.
The original OOMs remain in the timing results.

Repeating the publisher comparison on CPU also exposes a limitation.
Against the CPU reference the V100 tiles differed by at most
$5.82\times10^{-5}$ on the periodic box. The isolated box exceeded
$10^{-4}$ on forces ($2.09\times10^{-4}$). Both paths on CPU still
gave up to $1.40\times10^{-4}$ for that force comparison. With just
the protein the largest CPU to V100 difference was $1.65\times10^{-4}$
on gradients, compared to $3.15\times10^{-5}$ with both paths on CPU.
The first experiment alone cannot isolate a device effect.

Retaining intermediates at selected sites trades capacity for time.
Repeat the NequIP-M command with `--tile 196608/1`,
`--tile 196608/0,3`, `--tile 196608/1,2` and `--tile 196608/0,1,3`
as additional routes. Each index refers to the region list from
`receiver_plan`. The results depend on the retained tensors, even
for the same number of regions.

| Retained | 13,241 atoms | 23,558 atoms, periodic |
| --- | ---: | ---: |
| None | 905.4 / 6790 | 1737.1 / 9730 |
| 1 | 777.2 / 11083 | 1489.9 / 19310 |
| 0 and 3 | 836.9 / 11544 | 1604.1 / 19114 |
| 1 and 2 | 649.7 / 16641 | 1241.9 / 30984 |
| 0, 1 and 3 | 708.6 / 15880 | OOM |

Choose a budget after reserving space for the actual optimizer, input
pipeline and other allocations. The largest successful plan leaves
little headroom on this device.

## Local pair features and Allegro

The [Allegro comparison](allegro.md) includes 11 inputs, three sets of
matched weights and publisher implementations with and without
cuEquivariance. It also shows how to check gradients on a large graph
when a single publisher backward exceeds memory, and where that check
depends on a model's locality.

## Capture both sides

Add `--replay` on CUDA. Start a new recording for each input, with the
same pair list and fresh copies of positions and pair data. Ordinary
measurements alternate the route order. The benchmark then measures each
recording separately to release its pool before the next one. Compare
`capture_ms`, `capture_peak_mib` and `retained_mib` separately from
the steady-state step. A single captured batch says nothing about hit
rates on a changing trajectory.

Each cell below is **upstream / Enerzyme / optimized upstream** in ms
on one V100. NequIP and MACE used `segmented` and OEQ, five warmups
and 16 measurements. Allegro used `direct` and cuEq, five warmups,
20 measurements and medians over the three seeds. All four models used
the per-atom loss for training. All replayed routes passed the same
pointwise checks against eager publisher execution on aspirin, the
triclinic cell, HcgC and the protein.

| Model | Aspirin E and F | Aspirin training | Protein E and F | Protein training |
| --- | ---: | ---: | ---: | ---: |
| NequIP-S | 1.29 / 1.45 / 1.06 | 2.81 / 3.54 / 2.33 | 12.83 / 5.95 / 5.92 | 37.37 / 21.51 / 22.34 |
| NequIP-M | 5.18 / 3.62 / 2.81 | 12.15 / 10.03 / 7.65 | 195.19 / 31.21 / 32.89 | 552.70 / 101.87 / 109.70 |
| MACE | 2.45 / 1.81 / 1.78 | 6.47 / 5.50 / 4.55 | 36.96 / 11.77 / 11.16 | 104.45 / 42.16 / 37.90 |
| Allegro | 0.97 / 1.06 / 0.79 | 2.40 / 2.98 / 2.08 | 24.45 / 13.18 / 14.25 | 72.61 / 43.01 / 47.76 |

For a separate molecular control on the first frames of aspirin, the
triclinic cell and HcgC we used SchNet, PaiNN and Equiformer. With
$E^2+\operatorname{mean}(F^2)$ on HcgC, 10 publisher replay gradients,
12 eager recipe gradients and 12 recipe replay gradients exceeded
$10^{-4}$ against eager publisher execution. All were individual
parameter entries. All nine cases passed after changing to the
per-atom energy loss in FP32, and also with the original loss in FP64
at $10^{-8}$. Check the actual targets and normalization before applying
this control to a training run.

## Periodic checkpoints and stress

First [compare the release against the publisher](../../../docs/user_guide/models/recipe_public_variants.rst) on identical snapshots. For the benchmark, use frame 50 of the three unwrapped crystal trajectories at 1 fs. Repeat the lattice along all three axes and build the fixed graph **before** timing. Each route runs a full step with energy, forces and all nine stress entries. We measured eight repetitions after three warmups, then repeated in reverse route order. Earlier runs used the same fixed graphs and allowed gradients of input leaves to accumulate between steps. The benchmark clears those gradients as well as the model gradients on training steps.

```bash
python -m scripts.benchmarks.architectures.bench_periodic mattersim-v1.0.0-1M.pth \
    flash-{Si,LiF,MgO}-1fs.npz --frames 50 --cells 1 2 --device cuda --repeats 8
```

Repeat on CPU and with `--train`. For MP supply the bundle directory in place of the checkpoint and pass `--mp-variables upstream-mp.npz` from the TensorFlow export. The `separate` route differentiates the same energy twice. The `joint` route shares a reverse pass over coordinates, cell and offsets. The loss for this stress test adds $\frac{1}{9}\sum_{ij}\sigma_{ij}^2$ to the total-energy and force loss above. These are **within-Enerzyme** speedups.

| Median separate / joint across MP and both MatterSim releases, 18 cases | Frozen | With loss backward |
| --- | ---: | ---: |
| CPU, one thread | 1.49× | 1.62× |
| V100 | 1.48× | 1.57× |

The largest absolute V100 differences were $6.11\times10^{-5}$ eV, $1.38\times10^{-6}$ eV/Å and $5.22\times10^{-8}$ eV/Å³. The CPU outputs agreed exactly. The maximum relative L2 gradient difference on V100 was $8.71\times10^{-7}$. The largest **componentwise** scaled error was 0.00182. Repeating the ordinary route alone reached 0.000414, already outside a $10^{-4}$ tolerance. Check the scale and repeat noise on the intended target.

### EquiformerV3 MPTrj

The [seven-layer checkpoint adapter](../../audits/contacts/uno_crystal_models.py)
and [pinned upstream modules](../../../test/fixtures/equiformer_v3_upstream)
share prebuilt 6 Å image lists, a deterministic transverse axis, learned
parameters and FP64 species reference energies. The measured step
recomputes edge vectors, rotations, messages, energy and derivatives.
The fixture uses the released modules with a local readout wrapper.
These timings exclude neighbor construction and the publisher's runner.

Use the [MPTrj gradient release and periodic trajectories](../../uno_real_contacts.md).
Repeat both orders on a single device and run the FP64 control on the same
frames. Each JSON line describes one energy and force task, with or without
symmetric stress. The optional cell repeat is a size control. It adds no
independent structures.

```bash
for order in ab ba; do
    args=()
    if [ "$order" = ba ]; then args+=(--reverse); fi
    python -m scripts.benchmarks.architectures.bench_mptrj mptrj_gradient.pt \
        mptrj-{Si,LiF,MgO}-1fs.npz --frames 19 81 --cells 1 2 --device cuda \
        "${args[@]}" > "mptrj-$order.jsonl"
done
python -m scripts.benchmarks.architectures.bench_mptrj mptrj_gradient.pt \
    mptrj-{Si,LiF,MgO}-1fs.npz --frames 19 81 --cells 1 2 --device cuda \
    --dtype 64 --repeats 2 > mptrj-reference.jsonl
```

The commands above use the default `--route adapter`. To evaluate
the complete named potential, add `--route native` or `--route recipe` to
**both** the timed and FP64 commands and use separate output files. Both
routes use `compile_layers` and include range selection, Gaussian expansion,
species embedding, seven interaction blocks, atomic readout and reduction.
The recipe route also lowers the interactions. The graph is still prebuilt.
Each row identifies the route, release, fixture and source parameters.
`named_tensors` additionally fingerprints the mapped parameters and all
evaluation buffers. Recipe blocks carry nonpersistent local degree indices,
so this digest can differ from native even with identical state dictionaries.

To load the same frozen network directly from the verified release, select
the device and model precision **before** calling `named`.

```python
import torch
from scripts.audits.contacts.uno_crystal_models import MPTrj, release

checkpoint = release("mptrj_gradient.pt", "mptrj")
adapter = MPTrj(checkpoint).to(device="cpu", dtype=torch.float32)
refs = checkpoint["elementrefs"]["energy"]["element_references"]
adapter.references = refs.to(device=adapter.sphere_embedding.weight.device, dtype=torch.float64)
potential = adapter.named(block_backend="recipe")
```

The release stores FP32 species energies. The named route adds each FP64
reference to its scaled atomic prediction before summation. The fixture
scales the sum of predictions and separately sums the FP64 references, so
the two orders can round differently. Avoid a subsequent blanket
`potential.float()`, which also narrows the reference table. For the
fixture's `(source, target)` row order, pass `idx_i=source`, `idx_j=target`
and negate its Cartesian source-image shifts to obtain the offsets of
Enerzyme's second endpoint. The benchmark symmetrizes the full strain
derivative for comparison with the fixture.

The default proper rotation avoids the fixture's polar mask. Add
`--pose original` or `--pose polar` to probe the original crystal axes
or align a within-cell edge exactly with the positive local axis.
`nonfinite` lists the affected components and suppresses both clocks
for that task. Check every `direct` comparison, both implementation
repeats and the separately recorded `first` outputs in both precisions
before using a time ratio. `incremental_peak_mib` measures the extra
live allocation over the warmed state. Add `retained_pose_mib` for the
pose tensors still held by the fixture between calls. Both models are
resident. Neither quantity includes the static parameters.

Each arm honors the published grid checkpointing option
(`attention_activation` ending in `_mem`). Earlier named benchmarks
removed this suffix. The new force-only command also consumes its
single derivative without retaining the graph for another backward
pass. Use the ordinary model call if another derivative is needed.

For the rotated Si, LiF and MgO inputs, each ratio is upstream time
divided by local time. Take the median of twelve FP32 steps per arm
across two fresh processes, each alternating the first implementation
with opposite starting orders. The table reports the median of those
ratios over six graphs, separately for energy + forces and for the same
request including stress. Compare within a column. Each route had its
own upstream run.

| PyTorch, 32 GiB V100 | Atoms | Adapter | Named native | Named recipe | Stress peak MiB, upstream / native / recipe |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.13.0 | 8 | 1.227 / 1.233 | 1.219 / 1.214 | 1.227 / 1.220 | 891 / 809 / 445 |
| 2.13.0 | 64 | 1.750 / 1.748 | 1.732 / 1.731 | 2.039 / 2.041 | 6448 / 5800 / 2687 |
| 2.5.1 | 8 | 1.131 / 1.128 | 1.112 / 1.110 | 1.123 / 1.122 | 891 / 809 / 445 |
| 2.5.1 | 64 | 1.774 / 1.773 | 1.758 / 1.759 | 2.089 / 2.095 | 6448 / 5800 / 2687 |

The last column gives the largest incremental allocation plus retained
pose over six stress graphs. Upstream is taken from the recipe pair.
The two upstream peaks agree to within 1 MiB on these named runs.
The recipe uses the shared
degree-gated rotation at 19 local by 25 full components on eligible
edges. To isolate this one change, we enabled and disabled that kernel in
the same recipe process on the 6,336-edge LiF input. With checkpointing
and the single force derivative fixed, enabling it reduced incremental
peak from 5,593 to 2,634 MiB. The median of eight paired time ratios
was 1.087 on 2.13.0 and 1.100 on 2.5.1. Each toggle won eight comparisons.
At 792 edges the ratios were 0.998 and 1.014. Peak memory and elapsed
time can respond differently to the same change.

A separate ablation explains why checking the consumer of a fused
activation matters. In the frozen, unpacked recipe the S² grid could
leave gaps between signed pairs for the next SO(2) projection. With
6,336 edges a batch of two-row products erased the grid saving.
Making the signed pairs contiguous lets one matrix multiplication
consume all edges. The table gives the range of median ratios over
both V100 stacks with and without stress. Each case has 12 trials
with matched weights and a repeated control. The last column is the
change in incremental peak for the larger graph.

| local comparison, before / after | 362 and 792 edges | 6,336 edges | MiB |
| --- | ---: | ---: | ---: |
| Enable grid with original views | 1.103–1.122 | 0.913–0.915 | −55.34 |
| Compact both projection inputs, grid on | 0.985–1.000 | 1.922–1.946 | +1.55 |
| Enable grid with compact inputs | 1.107–1.119 | 1.094–1.100 | −53.98 |
| Also pack weights when eligible | 0.999–1.008 | 1.030–1.032 | +59.09 |

These are conditional changes within the local recipe. Do not multiply
them by the upstream ratios. Input layout and weight packing have
separate guards. To avoid moving rows on small unpacked CUDA products
we now check both the number of row pairs and the estimated work per
pair. The [layout tests](../../../docs/developer_fusion.rst) include
small regressions within the variation of repeated controls.

With the older layout, the same named recipe on the 64-atom inputs
gave ratios of 1.264–1.304 against the publisher. The updated layout
raised them to 2.039–2.095. The 8-atom ratios barely changed. On CPU,
the same dense row transformation also helps the smaller inputs.
The measurements below used four threads and their own upstream runs.

| PyTorch, Xeon Platinum 8260, four threads | Atoms | Adapter | Named native | Named recipe |
| --- | ---: | ---: | ---: | ---: |
| 2.13.0 | 8 | 1.372 / 1.366 | 1.385 / 1.377 | 1.458 / 1.449 |
| 2.13.0 | 64 | 1.442 / 1.448 | 1.458 / 1.462 | 1.530 / 1.529 |
| 2.5.1 | 8 | 1.377 / 1.369 | 1.349 / 1.349 | 1.418 / 1.454 |
| 2.5.1 | 64 | 1.411 / 1.423 | 1.386 / 1.391 | 1.471 / 1.476 |

All 48 rotated FP32 comparisons per route and device favored the port
under both starting orders and both launch positions. The largest direct
scaled component difference was below $2.60\times10^{-6}$. Including
allowances for repeat drift, the comparisons to FP64 stayed below
$8.53\times10^{-6}$. These are two software stacks on one GPU family
and one CPU family. Remeasure on the intended target.

The single-cell FP64 probes on frame 19 give a different result. Both
stacks produced finite upstream forces on the original axes with the
coordinate cancellation for self images. Upstream strain derivatives
were nonfinite in all six such cases. For the deliberately aligned bond
both upstream tasks were nonfinite in all twelve cases. The port gave
finite values on these probes. Keep the failing cases in the numerical
report and exclude both arms from the timing comparison. An independent
energy difference and approaches from both sides of a frame switch are
necessary to interpret a finite derivative. See the
[contact audit](../../uno_real_contacts.md).

### EquFlashV2 OAM and GGNN

Use the GGNN checkout and CUDA prerequisites in the [release comparison](../../../docs/user_guide/models/recipe_public_variants.rst). The following run used PyTorch 2.5.1, cuEquivariance 0.6.0 and a V100. GGNN reports symmetric strain derivatives so both sides use $(\sigma+\sigma^\mathsf{T})/2$.

```bash
python -m scripts.benchmarks.architectures.bench_periodic equflashv2-oam.pt \
    flash-{Si,LiF,MgO}-1fs.npz --frames 50 --cells 1 2 --device cuda --repeats 8 \
    --ggnn /path/to/GGNN --md-kernels --schedule channels_last \
    --ggnn-compiled --replay --ggnn-replay
```

`--ggnn-compiled` invokes the publisher's symbolic trace and full-graph compiler. The two replay columns capture the warmed MD and compiled GGNN steps in CUDA graphs. For `--ggnn-replay` the adapter moves the static species table to CUDA before tracing and stages only scalar FP32 ones lifted onto the CPU by the trace. Unexpected constants raise an error. This avoids a host copy that breaks capture. Omit `--ggnn-replay` to run the original unstaged paths. Shared 6 Å graphs have fixed dimensions. Replay copies step inputs and returns independent outputs. The GGNN replay here has no guard for changes in atom or edge counts.

| Median ms | Edges | Joint | MD | GGNN cuEq | GGNN compiled | MD replay | GGNN compiled replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Si 8 | 360 | 346.4 | 122.3 | 219.5 | 115.5 | 27.4 | 11.9 |
| Si 64 | 2880 | 442.0 | 122.3 | 219.2 | 117.2 | 67.1 | 27.1 |
| LiF 8 | 802 | 325.9 | 117.1 | 209.2 | 113.2 | 30.9 | 13.6 |
| LiF 64 | 6416 | 815.5 | 117.5 | 210.5 | 116.7 | 95.2 | 41.5 |
| MgO 8 | 736 | 326.8 | 117.0 | 208.9 | 113.4 | 30.4 | 13.4 |
| MgO 64 | 5888 | 755.7 | 117.4 | 210.5 | 116.2 | 90.8 | 39.3 |

MD used the channel-preserving kernel at 28 sites and reordered ten. The first 8-atom Si call took 16.8 s with MD and 322 s for the compiled publisher route in that process. Median additional capture costs were 9.6 and 2.2 s. Replay reduced dispatch costs for both sides and revealed a remaining 2.3× median time ratio against compiled GGNN replay. On LiF 64 the respective capture peaks above the live allocation were 1,629 and 1,407 MiB. The persistent graph pools explain the near-zero **additional** allocations during replay. Report capture peaks separately from step peaks. Reserved-memory changes can be negative when the allocator releases its cache.

Against the same separate Enerzyme reference, MD replay differed by at most $3.82\times10^{-6}$ eV, $7.46\times10^{-7}$ eV/Å and $5.97\times10^{-8}$ eV/Å³. Compiled GGNN replay differed by at most $3.06\times10^{-5}$, $3.18\times10^{-6}$ and $4.48\times10^{-8}$ in those units. These are comparisons to a common fixed-graph reference. The direct publisher controls above also check the original uncompiled computation.

Repeating all six systems with `--schedule segmented` reduced the median
MD replay / compiled GGNN replay time ratio to 2.23. LiF with 64 atoms
took 89.11 and 41.45 ms, respectively. Against the same separate
reference the largest absolute differences across the six inputs were
$3.82\times10^{-6}$, $7.16\times10^{-7}$ and $4.48\times10^{-8}$ for
MD replay and $3.06\times10^{-5}$, $3.43\times10^{-6}$ and
$5.03\times10^{-8}$ for compiled GGNN replay. The optimized publisher
path retains a substantial advantage on this checkpoint.

#### Paired comparison with grouped projections

Keep the two compiled routes distinct. ``md_linears`` uses the Enerzyme
algebra and MD kernels. ``compiled`` uses the publisher's trace and
compiler. Compare their ordinary calls first. Then replay both CUDA
graphs to isolate the remaining device cost.

```bash
python -m scripts.benchmarks.architectures.bench_periodic equflashv2-oam.pt \
    flash-{Si,LiF,MgO}-1fs.npz --frames 50 92 --cells 1 2 --device cuda --repeats 12 \
    --ggnn /path/to/GGNN --ggnn-compiled --ggnn-replay --replay \
    --md-kernels --schedule polynomial_segmented --grouped-linears
```

The report identifies each prepared graph by its tensor digest and
compares the last result **in each sweep** directly with the corresponding
publisher result under ``against``. This supplements the comparisons
against the separate derivative reference. Keep the two sweep orders
paired before aggregating ratios. A capture miss or a missing route
cannot be counted as a win.

With the public OAM weights, frozen FP32 energy, force and symmetric
stress on a 32 GiB V100, PyTorch 2.5.1 and cuEquivariance 0.6.0, the
median speed ratio was **2.035×** against ordinary GGNN and **1.126×**
against compiled GGNN. Both comparisons favored Enerzyme on all 12
graphs in both orders. With bilateral replay compiled GGNN won on all
12 and the ratio was **0.643×**. Each ratio divides GGNN time by
Enerzyme time on a single graph before taking the median.

| Route | 8 atoms, ms | 64 atoms, ms | Extra peak at 8 / 64 atoms, MiB |
| --- | ---: | ---: | ---: |
| GGNN | 208.98 | 209.90 | 171 / 1260 |
| GGNN compiled | 114.21 | 116.50 | 174 / 1291 |
| Enerzyme | 102.43 | 103.08 | 218 / 1356 |
| GGNN compiled replay | 13.88 | 44.49 | 186 / 1294 |
| Enerzyme replay | 24.25 | 55.90 | 414 / 1561 |

Each size has six graphs. Step times exclude construction, compilation
and capture. The first compiled GGNN call took 347 s in this process.
Peak increases for replay are measured during capture, when the retained
graph allocates its buffers. A subsequent step used at most a few
additional KiB over the live graph. Comparing that increment with an
ordinary step peak would omit the persistent allocations.

For bilateral replay, maxima of $|x-x_\mathrm{GGNN}|/(1+|x_\mathrm{GGNN}|)$
were $3.53\times10^{-7}$ for total energy, $3.11\times10^{-6}$ for force
components and $6.10\times10^{-8}$ for stress components (rounded up).
The largest absolute total energy difference was $1.221\times10^{-4}$ eV.
All 120 direct comparisons across the routes passed the scaled $10^{-4}$
limit. This check covers fixed graphs and frozen weights. It does not test
the publisher's training gradients or a changing neighbor list.

One component of the schedule keeps channel and path indices on separate
axes throughout a product and its adjoint. On ordered LiF with 64 atoms
this reduced OAM replay from 71.95 to 58.34 ms with PyTorch 2.5.1. On the
same GPU with PyTorch 2.13.0 the corresponding pair was 56.66 and 56.57 ms.
Across 58 paired runs covering two stacks, six programs, frozen evaluation
and force-loss training, all direct checks passed. The median effect was
small away from the older stack. The result depends on how the compiler
maps the operand ranks to memory. It is not a universal speed multiplier.

#### Cumulative ablation for fixed periodic graphs

Append ``--frozen-rms --frozen-sh --frozen-layouts`` to the grouped
command. The optional operators are described in
[the replay guide](../../../docs/user_guide/operations/performance.rst#try-three-optional-kernels-during-frozen-cuda-replay).
Retain the intermediate routes. The report checks both the forward and
input VJP counters **during capture**, in addition to the warmups.
In the OAM test, they were 20/19, 1/1 and 45/45 respectively. The 45
layout changes include the 18 previously grouped maps. They do not
represent 45 additional matrix products. In the last Enerzyme route,
19 groups of compatible matrices share a batched product in each
direction. A batch can contain different angular degrees. Only the
shorter row ranges are padded, and the inverse map discards padding.

On the same two sizes and six frames per size a new process measured
the following medians. Capture peaks are increases over the live
allocations immediately before each setup. Each column has its own
median. Use the per-graph pairs for speed ratios.

| Replay path in this run | 8 atoms, ms | 64 atoms, ms | Capture peak, MiB (8 / 64) |
| --- | ---: | ---: | ---: |
| Grouped projections | 24.19 | 55.77 | 413 / 1553 |
| Add weighted RMS | 20.22 | 51.11 | 401 / 1532 |
| Add real spherical harmonics | 19.90 | 50.68 | 402 / 1531 |
| Add projection layouts and batched products | 15.45 | 46.03 | 402 / 1529 |
| GGNN compiled replay | 13.44 | 39.30 | 179 / 1290 |

Each stage won all 12 pairs in both orders. Median ratios against the
preceding Enerzyme route were 1.158, 1.011 and 1.209. The directly
measured grouped-to-final ratio was **1.423** (1.566 at 8 atoms and
1.212 at 64). The ratio of total times was 1.320. The median
GGNN-to-final ratio was **0.858**, with GGNN ahead on all 12 graphs.
Its advantage remains in both step time and peak allocation. The
Enerzyme route also takes a private snapshot of the model. Median
setup times were 9.42 s and 2.44 s for final and GGNN replay after
the common warmup and compilation. Capture order was fixed. Timings
exclude construction and those setup costs.

All 204 direct comparisons across the 12 routes passed. For the final
route against compiled GGNN replay, the largest scaled differences in
energy, force and stress were below $3.20\times10^{-7}$,
$3.05\times10^{-6}$ and $5.02\times10^{-8}$ respectively. These are
differences between two FP32 implementations. Check each separately
against a wider reference when comparing numerical accuracy.

The small harmonic increment merits a separate repeat before deploying.
In a separate layout control, **both** arms kept two multi-output
groups in compact EquFlashV2. Changing the five projection layouts gave
ratios from 1.089 to 1.106 across the two sizes and PyTorch 2.5.1 and
2.13.0 on V100. Each direction exceeded the deviation in its matching
identical-code control. Both stacks used the same GPU generation.

### EquFlashV2 on CPU

The same receiver program applies to the published OAM weights. With the same 6 Å graph, use

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.benchmarks.architectures.bench_periodic \
    equflashv2-oam.pt flash-{Si,LiF,MgO}-1fs.npz --frames 50 --cells 1 2 \
    --device cpu --schedule bmm --warmup 1 --repeats 2
```

Check the `bmm` and `joint` entries. Add `--train` with `--cells 1` to include the gradient of the sum of squared total energy, mean squared forces and mean squared symmetric stress. The focused experiment timed only these two routes in alternating order after one warmup. It used four paired steps per case, six with four threads. All ten intended sites ran per call. On one Xeon 8260 thread with PyTorch 2.13 and e3nn 0.5.6, joint / BMM median time ratios ranged from 3.32 to 3.91 on the three eight-atom cells and 4.51 to 5.18 on their 64-atom repeats for inference. Eight-atom training ratios were 4.07 to 5.29. A second PyTorch stack (2.5.1) and four-thread tests also saw improvements. Every tested output and training gradient met the FP32 component budget. Against the GGNN CPU reference with the naive polynomial backend at frames 0, 50 and 100 of each trajectory, maximum differences for BMM were $3.82\times10^{-6}$ eV, $2.21\times10^{-6}$ eV/Å and $4.10\times10^{-8}$ eV/Å³.

We separately calibrated the full stress derivative with `calibrate_layers`, `stress=True`, `algebra=True`, `max_variants=1`, five paired repeats, a 2 GiB workspace ceiling and a horizon of 200 calls. Among even frames 0 through 48 we used one graph at each extreme edge count, or just one for constant counts. Frames 51, 63, 75, 87 and 99 had no role in selection. All 15 fresh poses selected the schedule and passed four alternating pairs against the ordinary path. Median speedups were 3.31× for Si inference (2.13, one thread), 3.78× for MgO inference (2.5.1, one thread), and 3.81× including force and stress backward for LiF (2.13, four threads). The largest estimated workspace at a LiF training site was 381 MiB, above the default 32 MiB. The speed ratios here compare two Enerzyme paths. The independent GPU comparison with compiled GGNN still shows a gap.

#### Grouping row-weighted paths

Change `--schedule bmm` to `--schedule grouped` to include the grouped path alongside BMM. The comparison with BMM isolates grouping terms that share a right input. The OAM model executed 18 such sites in addition to the ten receiver contractions. In an initial CPU comparison of 20 cases across the two PyTorch versions, one or four threads, eight or 64 atoms and both modes, 19 were faster. The median incremental ratio was 1.047×. After the CPU coordinate-read change, a second run saw a median of 1.052× with all 20 timings lower and the same exceptions to the gradient budget. With both choices available to calibration the Si and MgO inference profiles selected grouping. LiF training kept BMM. Against ordinary execution the respective median ratios on the 15 fresh poses were 3.55×, 3.95× and 3.92×. Every pose passed.

One larger case exposes a limitation. On frame 50 of the 64-atom LiF repeat, two of 44,891,072 gradient entries exceeded the $10^{-4}$ component budget between the FP32 schedules on each stack. A separate PyTorch 2.13 comparison against the ordinary FP64 calculation found 477 violations for plain FP32, 353 for BMM and 324 for grouping. With all three paths in FP64 the largest scaled differences from plain were $1.92\times 10^{-13}$ and $4.50\times 10^{-13}$. Changing the training objective to energy per atom (`--train --per-atom`) removed the violations on this input. Preserve the original objective when judging a schedule for deployment.

### Receiver tiles with periodic stress

Measure the same joint derivative and segmented product schedule at
different working-set sizes. Run once as shown and once without
`--train`. Repeat with `--cells 3` for MgO and Si at frame 50 and LiF
at frames 0 and 100. Each budget smaller than the directed edge count
gets a separate measurement. The untiled case is always attempted.

```bash
python -m scripts.benchmarks.architectures.bench_periodic equflashv2-oam.pt \
    flash-LiF-1fs.npz --frames 50 --cells 2 3 4 --device cuda \
    --schedule segmented --tile 4096 16384 --warmup 2 --repeats 6 --train
```

The fixed-graph step returns total energy, forces and symmetric stress.
Training also differentiates $(E/N)^2+\mathrm{mean}(F^2)+\mathrm{mean}(\sigma^2)$
to keep the energy term comparable across cell sizes. These are synthetic
targets for checking derivatives. No optimizer update, MD kernels, graph
replay or host offload is timed. Order reverses on alternate repeats.
Entries are median ms / peak allocated MiB above the live tensors, for
LiF frame 50 on a V100 in FP32.

| Atoms | Edges | Step | Untiled | 16,384 | 4,096 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 64 | 6,416 | Forward | 117 / 1,430 | fits | 168 / 326 |
| 216 | 21,654 | Forward | 211 / 4,771 | 258 / 1,239 | 316 / 617 |
| 512 | 51,328 | Forward | 462 / 11,962 | 576 / 2,426 | 691 / 1,824 |
| 64 | 6,416 | With backward | 315 / 3,562 | fits | 455 / 1,315 |
| 216 | 21,654 | With backward | 686 / 11,894 | 922 / 4,659 | 1,059 / 3,411 |
| 512 | 51,328 | With backward | 1,542 / 30,613 | 2,116 / 11,251 | 2,474 / 10,000 |

Across seven inputs the 4,096-edge schedule used a median 14% of
the untiled peak in evaluation and 31% in training, with median time
ratios of 1.50 and 1.54. The first timed result of each route was
checked against its own next call and, for each tile budget, against
the first untiled result. All 24 tile comparisons were within
$1.3\times10^{-6}$ pointwise scaled error, including 44,891,272
parameter derivatives per training comparison. This tests a memory
tradeoff within the port. The separate GGNN replay comparison above
addresses speed against the publisher.
