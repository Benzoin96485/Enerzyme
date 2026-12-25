# Comparing fixed potentials

Use [`enerzyme assess`](../../../docs/user_guide/models/recipe_assessment.rst) for one design. Use the scripts below when two implementations claim to compute the same function. No upstream package is imported by the Enerzyme runtime.

## What is compared

The energy and force benchmark takes one fixed graph, including any directed periodic image pairs. It times distances, bases, message passing, the readout and coordinate differentiation. Training adds the backward pass of $L=\operatorname{mean}(E^2)+\operatorname{mean}(F^2)$, including mixed derivatives. It excludes the optimizer. Inference freezes all parameters. Neither mode includes neighbor search, disk I/O or host transfers of input graphs.

The objects share the publisher's initialized weights (seed 43 except where stated), basis constants, graph, direction convention and atomwise head. Use these workloads to measure execution and numerical agreement. They do not measure generalization error. For trained comparisons see the [MatterSim ASE protocol](../../../docs/user_guide/models/recipe_public_variants.rst#independent-calculator-check) and [MD17 training and contact experiments](../../uno_real_contacts.md).

| Implementation | Configuration | Adaptation |
| --- | --- | --- |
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

Each line contains the graph digest, tensor dimensions, target, raw samples, incremental GPU memory and discrepancies. The order of routes reverses on alternate trials. A GPU timing synchronizes both ends. Repeat without ``--replay`` for CPU measurements. Set the thread counts explicitly and repeat the experiment when changing target or precision.

## How close are the outputs?

The isolated and periodic small controls passed both absolute tolerances on CPU and GPU, including parameter gradients. On the three larger sets use the per-value test $|x-y|/(1+|y|)\le\tau$ with reference $y$. The measurements below cover nine frames for each of three networks. The sensitivities include every parameter gradient of the joint loss. A separate check uses FP64 inputs, models and operations.

| Device and precision | Threshold | Total energies outside, of 27 | Force entries outside, of 19,278 | Gradient entries outside, of 9,453,483 | Largest relative L2 gradient error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Xeon, four threads, FP32 | 1e−4 | 0 | 0 | 169 | 1.1e−6 |
| V100, FP32 | 1e−4 | 0 | 0 | 37 | 9.8e−7 |
| Xeon, four threads, FP64 | 1e−8 | 0 | 0 | 0 | 1.7e−15 |
| V100, FP64 | 1e−8 | 0 | 0 | 0 | 2.0e−15 |

Here the recipe runs without capture, and the publisher's force computation is the reference. On V100, comparing each captured computation to its own ordinary path gave 25 outlying gradient entries for the recipe and 28 upstream in FP32. Both counts fell to zero in FP64. A global norm alone misses these outliers. Inspect ``outside``, ``sign_changes_outside`` and ``worst``, including the parameter name, reference value and flat index. One CPU gradient changed sign outside tolerance in the FP32 comparison. Close agreement in FP64 supports the weight mapping. It does not establish the same training trajectory in FP32.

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

## Test changing neighbor lists

```bash
python -m scripts.benchmarks.architectures.bench_replay aspirin.npz --frames 40 --repeats 4
python -m scripts.benchmarks.architectures.bench_replay hcg.npz --capacity 19968
python -m scripts.benchmarks.architectures.bench_replay aspirin.npz \
    --source example/compiler/attention_so2.yaml --frames 40 --capacity 420
```

With ``--source`` the tool accepts an independent definition and optional ``--checkpoint`` without upstream model packages. Inputs are already on the GPU. The timed path includes retries and output copies. Graph construction and capture are reported separately. For 40 aspirin frames with 302 to 310 edges, a fixed-count graph hit 80 of 160 calls. A capacity of 352 hit all calls. The masked median was 1.16 ms for SchNet, 1.76 ms for PaiNN and 9.11 ms for Equiformer. At 19,772 to 19,790 pairs on HcgC, overallocating to 22,272 slots slowed down PaiNN. See [memory and replay](../../../docs/user_guide/operations/receiver_execution.rst) for the limits, break-even calculation, changing labels and full ASE runs.

## Channel-preserving convolutions

Use the [NequIP S and M builders](https://github.com/mir-group/nequip/tree/627ea6cea84836117e20f15731ac841e176667c0) (seed 123, H/C/N/O/S) and [MACE](https://github.com/ACEsuit/mace/tree/667eee4e58d23a38ff5a75122109ec2025809649) (seed 43). All three use 5 Å and a fixed mean degree of 20. MACE uses two residual interactions, eight Bessel features, harmonics through degree two, `32x0e+32x1o` hidden features, correlation order two, 17 element slots indexed by atomic number and zero atomic offsets. The MACE comparison uses full CG products.

In the benchmark environment alone we used PyTorch 2.13.0+cu126, e3nn 0.6.0 and OpenEquivariance (OEQ) 0.8.3. Make the two upstream checkouts importable as `nequip` and `mace`. The NequIP modifier replaces every tensor product scatter. MACE uses the atomic OEQ convolution with a small adapter to split the two rows of its edge list into separate arguments. Both checks fail if the requested substitution is absent. Enerzyme uses neither backend in its own implementation.

* `upstream` runs the reference, `oeq` the publisher's optimized option and `recipe` the ordinary bound program.
* `products` contracts incoming channels with the angular table and accumulates on the receiver. `grouped` partitions those paths by padded channel and output dimensions. When every path has the same padded shape these two flags run the same kernel.
* `channels_last` permutes gathered node slots so adjacent channels have unit stride. All three schedules use the same recipe object. Inspect `forward_dispatch` for attempts, launches and the number of sites that reordered data.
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

### One V100 scaling run

The following entries are median ms / maximum incremental MiB for eight FP32 steps with order reversed between repetitions. All weights were fixed during measurement. The protein alone has 2,489 atoms and 104,030 directed edges. The periodic box has 23,558 atoms and 1,194,232 edges. OOM means that path could not run inside this 32 GiB process. Where the ordinary publisher path did not fit, the report gives differences against OEQ if available.

| Frozen energy and forces | Upstream | Recipe | Products | Grouped | OEQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| NequIP-S, protein | 13.4 / 745 | 14.1 / 840 | 7.7 / 376 | 7.9 / 376 | 6.9 / 360 |
| NequIP-M, protein | 196 / 4305 | 196 / 4812 | 62.9 / 1555 | 41.8 / 1555 | 34.0 / 1410 |
| MACE, protein | 38.0 / 1074 | 37.4 / 1090 | 15.9 / 479 | 14.6 / 479 | 13.9 / 448 |
| NequIP-S, box | 136 / 8515 | 136 / 9561 | 58.6 / 4232 | 58.6 / 4232 | 61.9 / 4055 |
| NequIP-M, box | OOM | OOM | 671 / 17390 | 422 / 17390 | 343 / 15834 |
| MACE, box | 396 / 12239 | 393 / 12418 | 150 / 5380 | 132 / 5380 | 112 / 5047 |

| Same inputs with loss backward | Upstream | Recipe | Products | Grouped | OEQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| NequIP-S, protein | 40.9 / 1756 | 42.7 / 1773 | 24.6 / 1302 | 24.7 / 1302 | 24.8 / 1288 |
| NequIP-M, protein | 630 / 10706 | 635 / 10719 | 203 / 3886 | 131 / 3886 | 113 / 3866 |
| MACE, protein | 121 / 2507 | 123 / 2521 | 54.4 / 1710 | 48.7 / 1710 | 43.2 / 1696 |
| NequIP-S, box | 423 / 19799 | 434 / 19969 | 225 / 14609 | 224 / 14609 | 248 / 14422 |
| NequIP-M, box | OOM | OOM | OOM | OOM | OOM |
| MACE, box | OOM | 1334 / 28492 | 555 / 19215 | 485 / 19215 | 401 / 19024 |

All three protein examples passed the pointwise check including the force-loss gradient. The solvent series shows why a larger training graph needs its own test. In the periodic NequIP-S box, the ordinary recipe, products, grouped and OEQ exceeded the publisher gradient limit on 53, 50, 36 and 5 entries respectively out of 613,664. The grouped gradient had relative L2 error $1.3\times10^{-6}$ and a worst scaled error of $6.5\times10^{-4}$. For MACE on that box, comparing to OEQ gave 10, 9 and 7 gradient entries outside the same limit for the three recipe routes. The loss here squares the total energy of the entire box. Inspect the actual supervised loss before extrapolating. These are diagnostic timings and do not authorize deploying a schedule that misses the requested limit.

On 21-atom aspirin, grouping NequIP-M took 19.1 ms against 17.5 ms with the single launch schedule. The ranking reversed on the protein. For deployment, [calibrate the schedule](../../../docs/user_guide/operations/performance.rst) including scratch, startup and repeat checks on each target. No atom-count threshold from this table is compiled into a model.
