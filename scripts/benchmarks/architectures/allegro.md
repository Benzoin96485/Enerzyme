# Allegro and shared channel products

Use [Allegro 0.7.1](https://github.com/mir-group/allegro/blob/02f145608071676951eb6570b13f657c749e3eda/allegro/model/allegro_models.py)
with [NequIP 0.12.1](https://github.com/mir-group/nequip/tree/60eae375988b07a35b0840eff7db42de076c9a73)
in a separate benchmark environment. The V100 comparison below used
PyTorch 2.5.1, e3nn 0.5.5 and cuEquivariance 0.6.0 including the CUDA 12
operators. The `cueq` route requires every publisher product to be a
`CuEquivarianceContracter` with an active polynomial. A profiler check of a
training step saw `cuequivariance_ops::tensor_product_uniform_1d_jit` and its backward.

[The adapter](nequip_reference.py) builds a two-layer `AllegroEnergyModel`
with parity, maximum degree one, 32 tensor features, readout width 64 and
`TwoBodyBesselScalarEmbed`. It uses H/C/N/O/S, cutoff 5 Å, neighbor
normalization 20 and identity energy scales. We transferred the same
randomly initialized weights, including the separate center and neighbor
tables. A publisher map $x\mapsto x(\alpha W)$ becomes a PyTorch linear
weight $(\alpha W)^\mathsf T$. The basis projection also divides out the
radial prefactor. We check the allowed triples of irreps, transpose the
shared product weights into path order and differentiate the transfer
back to the 62,528 active publisher coefficients.

```bash
for seed in 123 456 789; do
  python -m scripts.benchmarks.architectures.bench_references \
    aspirin.npz hcg.npz protein.npz solvated.npz periodic.npz \
    --models allegro --seed "$seed" --device cuda --warmup 4 --repeats 8 \
    --routes upstream recipe products direct cueq --train --per-atom
done
```

Omit `--train --per-atom` for energy and forces. For CPU checks use
`--routes upstream recipe products` and repeat with `--dtype float64`.
`products` evaluates the usual joint contraction. `direct` uses the
[short polynomial schedule](../../../docs/user_guide/models/recipe_irreps.rst)
for both products. The benchmark requires actual dispatch. See the
[unseen inputs](../../../docs/user_guide/operations/receiver_execution.rst)
for selection by the compiler on other models.

Use the [same OpenMM inputs and water order](README.md#channel-preserving-convolutions) for scaling.
Each cell gives the median across seeds of median milliseconds and of
incremental peak MiB. The objective is $(E/N)^2+\|F\|^2/(3N)$. A single
step excludes the neighbor builder, optimizer, first use and transfers.
The box uses the same coordinates as the last isolated system.

| E and F, atoms / edges | Publisher | Recipe | Products | Direct | Publisher cuEq |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aspirin, 21 / 306 | 6.0 / 4 | 9.3 / 3 | 8.5 / 3 | 7.9 / 2 | 7.7 / 2 |
| HcgC, 545 / 19772 | 6.4 / 280 | 13.6 / 198 | 8.5 / 175 | 8.0 / 141 | 7.7 / 141 |
| Protein, 2489 / 104030 | 24.9 / 1461 | 54.1 / 1028 | 18.8 / 901 | 14.6 / 724 | 14.7 / 725 |
| 7097 / 325818 | 74.7 / 4573 | 163.1 / 3220 | 52.0 / 2822 | 39.7 / 2267 | 43.0 / 2270 |
| 13241 / 606104 | 137.6 / 8507 | 299.8 / 5990 | 94.3 / 5250 | 71.7 / 4218 | 78.7 / 4222 |
| 23558 / 1029204 | 232.9 / 14446 | 508.6 / 10171 | 158.6 / 8915 | 120.4 / 7163 | 132.9 / 7171 |
| Box, 23558 / 1194232 | 272.5 / 16760 | 590.1 / 11801 | 184.9 / 10343 | 139.9 / 8307 | 156.6 / 8316 |

| Including force-loss backward | Publisher | Recipe | Products | Direct | Publisher cuEq |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aspirin | 15.7 / 12 | 23.9 / 7 | 21.4 / 7 | 20.7 / 6 | 19.5 / 6 |
| HcgC | 19.4 / 848 | 37.1 / 475 | 22.0 / 450 | 21.4 / 385 | 20.0 / 373 |
| Protein | 75.9 / 4113 | 162.1 / 2462 | 58.0 / 2335 | 47.4 / 1996 | 51.2 / 1932 |
| 7097 | 230.0 / 12714 | 494.4 / 7705 | 168.9 / 7307 | 137.3 / 6244 | 154.4 / 6040 |
| 13241 | 424.2 / 23499 | 914.6 / 14330 | 309.7 / 13590 | 251.7 / 11613 | 283.4 / 11235 |
| 23558 | OOM | 1547.4 / 24361 | 522.0 / 23104 | 424.2 / 19748 | 479.4 / 19105 |
| Box | OOM | 1798.6 / 28265 | 608.7 / 26809 | 494.4 / 22899 | 557.6 / 22158 |

Ordinary publisher execution led on aspirin and HcgC. As an intermediate
workload we concatenated the first two, three and four HcgC frames, shifting
each new copy by 100 Å along the first axis. These disconnected components
form one graph for timing only. At 39,544 edges the three E and F times
were 10.6, 8.1 and 7.9 ms for the publisher, direct and cuEq. Even the
winner among the two accelerated schedules changes with workload. On
PyTorch 2.13.0 with e3nn 0.5.6, seed 123, the direct box times were 136.4
and 472.3 ms. Both runs used V100s. A software change alone warrants
recalibration. The full box training run used about 741 MiB more with
direct than with cuEq on the first software stack. See [both sides under CUDA Graph replay](README.md#capture-both-sides) for a control of launch overhead.

## Higher angular degrees on CPU

Set the same maximum degree in both implementations. Use the CPU
`grouped` route to test a row-independent contraction at both sites.
The command fails if even one product used a different route. For
example, with the same source revisions as above, PyTorch 2.13 and
e3nn 0.6.0, run

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.benchmarks.architectures.bench_references \
    aspirin.npz --models allegro --device cpu --allegro-lmax 3 --seed 123 \
    --routes upstream recipe grouped --train --warmup 2 --repeats 8 --check-repeats
```

Use both degrees, with and without `--train`. On aspirin we repeated
the one-thread run in FP64. For FP32 aspirin and MD22 Ac-Ala3-NHMe
with four threads we used `--per-atom` in training. For FP32 HcgC
we used four timed calls, one thread at degree two and two threads
at degree three, also training with `--per-atom`. All use frame 0,
a fixed graph and the seed above. Compare within rows.

| System and training loss | Degree | Threads | Publisher ms | Ordinary ms | Grouped ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aspirin, total energy and forces | 2 | 1 | 127.9 | 84.7 | 60.8 |
| Aspirin, total energy and forces | 3 | 1 | 417.9 | 186.2 | 105.0 |
| HcgC, energy per atom and forces | 2 | 1 | 8,641 | 4,588 | 3,932 |
| HcgC, energy per atom and forces | 3 | 2 | 13,899 | 5,687 | 3,608 |

The CPU optimization builds one angular coefficient tensor per
channel from the current weights and coupling tables. It also works
for shared weights in a GRACE tower. See the
[contraction and selection controls](../../../docs/user_guide/operations/receiver_execution.rst).
Across 20 settings, the median ratio of publisher to grouped time
was 2.22×, compared with 1.44× for ordinary to grouped. The grouped
route beat the publisher in 19 cases and the ordinary path in all
20. On four threads for degree-two aspirin inference, the publisher
took 16.48 ms and the grouped route took 17.50 ms. All energy, force
and parameter gradient component checks against both controls and
the same-route repeat checks passed at $10^{-4}$ for FP32 and
$10^{-8}$ for FP64.

For memory we used fresh one-thread processes, both models loaded,
two calls per process, and recorded the Linux peak resident set.
On the 545-atom, 19,772-edge graph, degree-three FP32 training
peaked at 22.30 GiB for the publisher, 3.50 GiB for ordinary execution
and 4.16 GiB for the grouped route. This includes interpreter and
library memory. The explicit schedule bypasses the default workspace
ceiling. For deployment prefer calibration with a measured memory
budget. These timings do not predict GPU performance.

## Which gradients agree?

On CPU we compared both recipe routes with the publisher at seed 123
on aspirin, the triclinic cell and HcgC. The maximum scaled error over
energy, forces and parameter gradients was $3.94\times10^{-15}$ in
FP64 and $2.00\times10^{-6}$ or less in FP32.

Across the eleven inputs per seed including the triclinic cell, direct
passed all 60 completed FP32 checks against ordinary publisher execution
and all 66 against cuEq. The maximum scaled gradient difference was
$8.88\times10^{-8}$ against ordinary execution where it fit and
$8.80\times10^{-5}$ against cuEq. The largest cuEq difference occurred
on a graph too large for ordinary backward.

We therefore ran the publisher in FP64 outside timing on aspirin, the
protein and both 23,558-atom graphs. Copy the actual FP32 parameters and
buffers into a double model. Widen the same graph, coordinates and image
translations. With this local pair representation and zero type shifts,
a center depends only on its own complete neighborhood. Partition the
directed pairs by **center**, keep all positions, and sum each partial
energy $E_b$ and force $F_b$ before forming the loss. In a second pass
accumulate

$$
\nabla_\theta L
 =\sum_b\left[\frac{2E}{N^2}\nabla_\theta E_b
       +\frac{2}{3N}(\partial_\theta F_b)^\mathsf T F\right].
$$

This procedure needs separate justification for messages between centers
or repeated constant offsets. Blocks of 16 centers on aspirin and 384 on
the protein agreed with ordinary FP64. Blocks of 384 and 509 on the
larger systems agreed as well. The largest scaled discrepancy over the
twelve controls was $2.74\times10^{-15}$. In three FP32 evaluations per
case, maximum scaled gradient errors against this reference were
$1.15\times10^{-6}$ for direct and $8.80\times10^{-5}$ for cuEq.
For the latter, element 10 of `model.allegro.tps.1.weights` at seed 123
on the periodic box had an absolute error of about $1.03\times10^{-4}$.
The scaled test and an absolute $10^{-4}$ test give different decisions here.

On the second software stack (PyTorch 2.13.0), seed 123, we repeated
the four systems and three evaluation passes with the same FP64 check.
The direct route had maximum scaled errors of $2.46\times10^{-7}$ in
energy, $5.45\times10^{-6}$ in force and $1.28\times10^{-6}$ in the
loss gradient. The same V100 family ran both stacks.

## Sparse polynomial and receiver reductions on GPU

The higher-degree comparison keeps the same two-layer model and 32
tensor channels, with equal trainable tensors at a given seed and
degree. It tests two independent compiler choices.

* `polynomial` groups nonzero coefficients by the written component of
  $z_k=\sum_{ijp} C_{ijkp} x_i y_j w_p$. The same relation supplies
  three choices of output for the adjoint and the products needed for a
  force loss. The weights may also vary by row.
* `moments` replaces a private weighted lift and receiver sum by
  $M_i=Y_{\mathcal N(i)}^\top W_{\mathcal N(i)}$ within each degree.
  `polynomial_moments` requests both. An intermediate used elsewhere
  cannot be removed. A large maximum degree can make padding expensive.
  See the [selection criteria](../../../docs/user_guide/operations/performance.rst).

```bash
python -m scripts.benchmarks.architectures.bench_references \
    aspirin.npz ala.npz catcher.npz hcg.npz dhfr0.npz dhfr512.npz \
    --models allegro --allegro-lmax 3 --device cuda --seed 123 \
    --routes upstream recipe polynomial moments polynomial_moments cueq \
    --warmup 3 --repeats 8 --check-repeats --train --per-atom
```

Repeat with degree 2 and without `--train --per-atom`. The training
objective is $(E/N)^2+\operatorname{mean}(F^2)$. Graph construction,
parameter mapping and the optimizer are outside the timer. These V100
runs use FP32. Compare the median time within each matched cell including
backward for training, then take the median of the ratios. The PyTorch
2.5.1 / e3nn 0.5.5 environment includes the cuEq 0.6.0 JIT.
The PyTorch 2.13.0 / e3nn 0.6.0 environment omits `cueq`.

| Control divided by candidate | Degree and size controls | Candidate faster | Median |
| --- | --- | ---: | ---: |
| Recipe / both | 2, 3 × six inputs × two modes × two stacks | 48/48 | 2.506 |
| Publisher / both | same, 12 publisher OOMs | 16/36 | 0.925 |
| cuEq / both | 2.5.1 only | 8/24 | 0.948 |
| Polynomial / both | both stacks | 19/48 | 0.941 |
| cuEq / both | larger series below | 16/24 | 1.130 |
| cuEq graph / polynomial graph | bilateral capture below | 1/16 | 0.883 |

The larger series (seed 6091, 2.5.1) runs
`cueq polynomial polynomial_moments` on aspirin, HcgC, DHFR with 512, 1,536 and 3,584
waters, and the complete 7,023-water system with and without periodic
images. For the graph series use seed 456 on aspirin, Catcher, HcgC
and DHFR with 512 waters, with `--routes upstream recipe polynomial cueq
--replay`. The captured polynomial path beat the captured recipe in 16/16
and the unoptimized publisher graph in 12/12 jointly timed cases. Four
publisher captures were skipped after an eager OOM. Over all three
series, 446 timed rows passed the first and repeated component checks
($10^{-4}(1+|x|)$) against the available controls. There were 26 OOMs.
All timing ratios exclude OOMs. The best schedule changes with size
and execution mode.

| 2.5.1, seed 6091 | Degree | cuEq | Polynomial | Both |
| --- | ---: | ---: | ---: | ---: |
| Periodic DHFR, E/F | 2 | 226.0 / 13,790 | 222.5 / 12,319 | 188.8 / 13,358 |
| Periodic DHFR, E/F | 3 | 340.6 / 22,112 | 355.0 / 17,752 | 283.0 / 19,500 |
| DHFR + 3,584 waters, backward | 2 | 398.4 / 17,040 | 406.4 / 16,236 | 342.8 / 16,452 |
| DHFR + 3,584 waters, backward | 3 | 572.2 / 25,111 | 655.6 / 22,834 | 515.9 / 22,890 |

Cells give milliseconds and peak additional allocated MiB.
All three full paths ran out of memory in training on the periodic
23,558-atom, 1,194,232-edge graph.

## Train one complete neighborhood at a time

```bash
python -m scripts.benchmarks.architectures.bench_references \
    hcg.npz dhfr512.npz dhfr3584.npz dhfr7023.npz dhfr.npz \
    --models allegro --allegro-lmax 3 --device cuda --seed 6091 \
    --routes cueq polynomial --local-edges 265000 --local-edges 500000 \
    --tile-schedule polynomial --train --per-atom --offload-reference \
    --warmup 2 --repeats 5 --check-repeats
```

`dhfr7023` is finite. `dhfr` includes the periodic cell and shifts.
[Local energy recomputation](../../../docs/user_guide/operations/receiver_execution.rst)
is available only after checking every receiver's dependencies.
It sums **all** force contributions before differentiating the loss.
Keeping all tile activations for backward would defeat the memory
saving. Any CPU-backed publisher run serves as a numerical control
only. Edge payloads, model weights, coordinates and outer adjoints stay
on GPU in the tiled run.

| Training graph | Degree | cuEq | Polynomial | Tile 265k | Tile 500k |
| --- | ---: | ---: | ---: | ---: | ---: |
| DHFR + 3,584 waters | 2 | 398 / 17,040 | 407 / 16,236 | 554 / 6,955 | 547 / 13,053 |
| DHFR + 3,584 waters | 3 | 553 / 25,112 | 657 / 22,836 | 878 / 9,862 | 867 / 18,495 |
| DHFR + 7,023 waters, finite | 2 | OOM | 688 / 27,591 | 924 / 7,012 | 918 / 13,097 |
| DHFR + 7,023 waters, finite | 3 | OOM | OOM | 1,473 / 9,950 | 1,470 / 18,579 |
| Same, periodic | 2 | OOM | OOM | 1,073 / 7,028 | 1,058 / 13,117 |
| Same, periodic | 3 | OOM | OOM | 1,714 / 9,963 | 1,698 / 18,589 |

Each cell again reports milliseconds / MiB. Use full execution when it
fits and measure a tile budget if it does not. A receiver with more
neighbors than the requested budget must still fit on its own.

### Investigate a disagreement with the control

On degree 3, seed 6091, one gradient component exceeded the limit on
both 23,558-atom graphs, at both tile sizes. Keep that failure in the
pair comparison. No such exception appeared in the degree-2 runs or
in the ten further cases at seed 17017 using 265,000 edges. The
latter use HcgC, DHFR with zero, 512 and 3,584 waters, and the periodic
water box. A repeat check alone would miss the systematic difference.

For a separate diagnostic, take the same directed edges, widen the FP32
positions, parameters and buffers, and evaluate the unoptimized publisher
in FP64 on complete receiver groups of up to 5,500 edges. The first pass
sums atomic energies and coordinate derivatives. Replay each group with
the resulting common loss derivatives. Check this independent procedure
against whole-graph FP64 on Catcher using groups of up to 2,400 edges
($10^{-8}$ scaled limit). Regenerating basis constants in FP64 instead
led to the same conclusion. For the periodic system the derivative at
flattened index 447 of `model.allegro.tps.0.weights` was

| Evaluation | Gradient |
| --- | ---: |
| Publisher FP64, widened buffers | 0.630323054 |
| Publisher FP64, regenerated constants | 0.630322985 |
| Publisher FP32, small groups | 0.630323172 |
| cuEq FP32, whole graph with saved tensors on CPU | 0.629934609 |
| cuEq FP32, 128,000-edge groups with saved tensors on CPU | 0.630304575 |
| cuEq FP32, same groups on GPU | 0.630304694 |
| Enerzyme FP32, 265,000-edge groups | 0.630323172 |

Only the full cuEq call missed the component limit against FP64.
The matched offload check narrows this discrepancy to the large
calculation. It does not identify a particular instruction or imply
that the error persists for other weights.

## Published Allegro-OAM checkpoints

The [release reader](allegro_release.py) imports the numerical storages of
two MIR Group releases under CC BY 4.0. The S and L comparisons use their
own NequIP versions in separate processes, with Allegro 0.7.1. The
Enerzyme path in the [loading example](../../../docs/user_guide/models/recipe_public_variants.rst)
needs only the pinned archive and the usual Enerzyme environment. An
archive must match its full SHA-256 hash and storage layout. None of
the Python, pickle or configuration inside it is executed. The comparison
builds a fresh publisher model from the published settings and replaces
its weights. The original packaged application, neighbor construction
and weight loading are outside the timer.

| Release | NequIP | Updates | Maximum degree | Cutoff | Active publisher parameters |
| --- | --- | ---: | ---: | ---: | ---: |
| [OAM-S 0.2](https://zenodo.org/records/23472045) | 0.15.0 | 3 | 2 | 5 Å | 1,396,940 |
| [OAM-L 0.1](https://zenodo.org/records/16980200) | 0.14.0 | 4 | 3 | 7 Å | 9,723,084 |

Use the original L archive. A later package has the same name but
different contents. Both models use 89 species. The two atomic-number
tables on the Enerzyme side add 3,072 inactive coefficients. The
gradient comparison applies the adjoint of the complete transfer,
including the radial prefactor, path ordering and transposed linear
weights. The per-species affine transform precedes the additional
ZBL energy on S. Positions, image offsets, Bessel frequencies and
atomic scales and shifts stay in FP64 with a FP32 message stack.

### Reproduce the paired measurement

For each periodic trajectory save one snapshot in the input convention
used by the benchmark. The comparison used frame 50 of the 1 fs Si,
LiF and MgO runs described in the [contact study](../../uno_real_contacts.md).
Each original cell contains eight atoms. The following example
constructs the S and L inputs for the three common cell sizes.

```python
from pathlib import Path
import numpy as np
from scripts.audits.contacts.check_crystal_releases import _frames

for name in ("Si", "LiF", "MgO"):
    _, atoms = next(iter(_frames([Path(f"flash-{name}-1fs.npz")], [50])))
    for n in (1, 2, 4):
        a = atoms.repeat((n, n, n))
        np.savez(f"{name}-{n}.npz", z=a.numbers, R=a.positions[None], cell=a.cell.array)
```

Run this example in Bash. Replace the archive for L. Remove ``--train
--per-atom`` for frozen force inference. The training loss is
$\mathcal L=(E/N)^2+\sum_{i,\alpha}F_{i\alpha}^2/(3N)$.

```bash
python -m scripts.benchmarks.architectures.bench_references \
  {Si,LiF,MgO}-{1,2,4}.npz --frames 0 --models allegro --device cuda \
  --allegro-release Allegro-OAM-S-0.2.nequip.zip \
  --routes upstream recipe cueq polynomial polynomial_moments \
  --warmup 3 --repeats 7 --check-repeats --train --per-atom
```

Use ``--replay`` with ``upstream recipe cueq polynomial`` on the two
smaller sizes, three warmups and five repeats to compare CUDA Graphs.
For the memory test use ``--routes cueq polynomial --offload-reference
--tile-schedule polynomial``, two warmups, five repeats and the following
extra arguments. Include the additional eightfold cell when preparing S.
A reference with activations on the CPU supplies only numerical evidence.

| Model | LiF and MgO cells per axis | Options |
| --- | --- | --- |
| S | 4, 8 | ``--local-edges 70000 --local-edges 130000`` |
| L | 2, 4 | ``--local-edges 22000 --local-edges 45000`` |

### What transferred to fitted models?

The table reports a Tesla V100 32 GB rerun including the species check.
Each comparison divides the median control time by the median candidate
time on one matched input, then takes the median of the eligible ratios.
An eligible pair must meet the component limit on the recorded E, F
and loss-gradient controls and repeats. The limit is
$|x-x_0|/(1+|x_0|)\le 10^{-4}$. OOMs and missing timings stay in the
planned counts. Each of two models has three structures in each of two
modes, at three sizes for eager execution and two for replay.
Peak allocated memory is relative to the control on each case. The
eager column uses the increment over live tensors. Replay uses the
peak during capture.

| PyTorch | Candidate vs control | Faster / eligible / planned | Median speed | Median peak fraction |
| --- | --- | ---: | ---: | ---: |
| 2.5.1 | polynomial vs upstream | 21 / 28 / 36 | 2.61× | 15.2% |
| 2.13.0 | polynomial vs upstream | 21 / 28 / 36 | 2.57× | 15.2% |
| 2.5.1 | polynomial vs cuEq 0.6.0 | 7 / 34 / 36 | 0.94× | 88.5% |
| 2.5.1 | polynomial vs upstream, both captured | 22 / 22 / 24 | 3.26× | 18.4% |
| 2.5.1 | polynomial vs cuEq, both captured | 0 / 24 / 24 | 0.89× | 97.1% |

The cuEq comparison used the publisher's Uniform1d JIT. The second
software stack had no cuEq control. The receiver moment combination
beat polynomial alone in 12/34 and 8/28 matched cases respectively.
These results support keeping both choices open to calibration.
Two software stacks on a V100 do not establish portability to other
accelerator families.

### Add the weighted lift at the embedding and the message layers

For harmonic components $Y_{e\ell m}$ and channel weights $b_{e\ell u}$,
write $L_{eu\ell m}=b_{e\ell u}Y_{e\ell m}$ directly in the channel layout.
Each weight derivative sums over $m$. Each input derivative sums over
$u$. The same operation handles the first pair embedding and the
subsequent environments. This changes neither the angular basis nor
the degree truncation.

Repeat the command above with `{Si,LiF,MgO}-{1,2}.npz`,
`--routes upstream recipe cueq polynomial polynomial_lift` and
`--warmup 3 --repeats 10 --check-repeats --replay`. Use FP32 weights
and preserve the release reader's FP64 geometry. Omit `cueq` on the
second stack. Repeat for frozen forces and force-loss training, with
both S and L. This forces each route, independent of the automatic
choice. Check the lift count and absence of a fallback, including
during graph capture. Count a comparison only when **both** routes
pass their checks with an external reference.

| PyTorch | Control for `polynomial_lift` | Ordinary calls | Both captured |
| --- | --- | ---: | ---: |
| 2.5.1 | Same polynomial contractions without this lift | 1.074× (24/24) | 1.097× (24/24) |
| 2.5.1 | Publisher, ordinary backend | 2.020× (16/22) | 3.638× (22/22) |
| 2.5.1 | Publisher, cuEq 0.6.0 | 1.057× (22/24) | 0.975× (9/24) |
| 2.13.0 | Same polynomial contractions without this lift | 1.072× (22/22) | 1.106× (21/22) |
| 2.13.0 | Publisher, ordinary backend | 1.869× (15/22) | 3.505× (22/22) |

Each cell gives the median control/candidate ratio and the number
faster out of all eligible cases on a V100. Each row planned 24 cases.
The ordinary backend ran out of memory for 64-atom LiF and MgO with
L in training, so we skipped those two captures. On PyTorch 2.5.1,
cuEq still supplied an external check. On 2.13 the two internal paths
agreed but lacked that check. The only eligible loss to polynomial
alone was L training on eight Si atoms with replay (0.994× on 2.13).

Against cuEq the median relative peak increment was 86.3% in ordinary
calls. The median relative capture peak was 96.0%. Relative to polynomial
alone, all four median peak ratios were 100%. The timing advantage over
cuEq in ordinary calls did not survive bilateral capture. For a deployment
decision, [test the actual policy on separate frames](../../../docs/user_guide/operations/performance.rst).

### Does changing the edge count require a new kernel?

For an edge-local weighted angular projection, each row produces
$L(B,W)_{\ell c m}=B_{\ell m}W_{c\ell}$. The number of edges bounds
the row index. It need not specialize either direction of this map
or a polynomial row. Keep the indexed center count, channels and path
layout separate. On each V100 software stack the four fresh processes
for S/L and frozen/training used 100 device kernel entries before the
change and 64 after. The first change in edge divisibility accounted
for all 36 saved entries. Of 40 graph and mode pairs, 34 qualified
numerically. One was faster beyond the repeat noise. Warm allocation
peaks were unchanged. The benefit here is reuse across sizes.

For a force loss, the gradient of the incoming cotangent is
$L(p,W)+L(B,q)$, with $p,q$ the two cotangents of the first gradients.
The terminal unbatched VJP can write this sum once when both are
present. We compared that write with the original two products
and addition on identical operands and also timed whole steps with
an unchanged repeat. Both software stacks used public L on Si,
S on LiF and an independent initialized `indexed_channels` on LiF
for the 64-atom test. With the per-atom loss all six cases cleared
the same-code and order checks. Their median speed ratio was 1.011×,
with no consistent peak saving. At 8 and 64 atoms across both
objectives, 10 of 24 cleared those checks, 8 were inconclusive and 6
failed numerically. All six failures used total energy. On that loss
28 of 72 same-code gradient comparisons also failed. See the
[reduction controls](../../../docs/user_guide/models/recipe_devices.rst)
before interpreting differences as evidence against a particular rewrite.

### Test the selected training graph on different poses

We used two independent recipes and both releases on the same Si and
LiF trajectories as the [periodic benchmarks](README.md#equflashv2-oam-and-ggnn).
Each fit used the low and high edge counts from ten calibration frames,
followed by veto frames 34 and 35. We reserved 40, 44, 48 and 50 for
testing. Each step differentiated through the forces with zero labels,
$L=(E/N)^2+\|F\|_F^2/(3N)$. We checked both paths against promoted
weights and the same stored constants at every test pose. Model weights
were FP32. The released models retained FP64 input geometry.

| Program | Si / LiF atoms | Tests using the lift | Ordinary / automatic on 2.5.1 | On 2.13 |
| --- | ---: | ---: | ---: | ---: |
| [Indexed](../../../example/compiler/indexed_channels.yaml) | 8 / 64 | 16 of 16 | 1.99× | 1.84× |
| [Two-hop](../../../example/compiler/two_hop_channels.yaml) | 8 / 64 | 0 of 16 | 1.20× | 1.25× |
| Released S | 8 / 64 | 16 of 16 | 1.81× | 2.02× |
| Released L | 8 / 8 | 16 of 16 | 2.70× | 2.53× |

All 64 held-out steps met the component limit of $10^{-4}$ and used
the selected graph on a fresh call after reload. Timing columns give
the median of eight per-pose ratios on each V100 stack. Each ratio uses
six steps per arm and excludes calibration. The ordinary arm disables
automatic selection, so the ratio includes other contractions as well.
The two-hop control sped up without any lift. Use the forced comparison
above to isolate that operation. This trial measures execution with zero
targets. Fitted accuracy and gradients under other objectives require
separate checks.

### Does deterministic mode make the gradients reliable?

Keep the same trajectories and split, add L on Si at 64 atoms, and
use $L=E^2+\|F\|_F^2/(3N)$ on one structure. Removing the division of the
energy by $N$ changes the energy gradient by a factor of $N^2$. Fit each
policy separately with 512 MiB of workspace, up to 16 candidates, and
a horizon of 3,000 calls. Use ``CUBLAS_WORKSPACE_CONFIG=:4096:8``, toggle
deterministic algorithms and leave the component threshold at $10^{-4}$.
Pooling the two V100 stacks gives 18 cases for each mode and workload.

| Mode and step | Four-frame check | Both arms also meet FP64 limit on frame 50 | Selected on test calls | Median speedup including setup |
| --- | ---: | ---: | ---: | ---: |
| Ordinary E+F | 18/18 | 18/18 | 72/72 | 1.37× |
| Deterministic E+F | 18/18 | 18/18 | 56/72 | 1.36× |
| Ordinary training | 11/18 | 8/11 | 36/44 | 1.44× |
| Deterministic training | 17/18 | 10/17 | 48/68 | 1.37× |

The FP64 spot check, dispatch counts and timing summaries include
only policies that passed all four comparisons at working precision.
Each timing uses four equally frequent frames, six repeats per arm,
and adds fitting, veto and independent test costs to the automatic
arm once per 3,000 calls. The FP64 spot check is separate. With both
modes available, deterministic automatic execution took a median of
1.29× as long for E+F and 1.25× for training. All 300 recorded choices
declined on a switch of deterministic mode.

The remaining deterministic failure was reproducible on 2.5.1.
On Si frame 40, L with 64 atoms and ``channel_products`` deviated from
the control by $1.029\times10^{-4}$ in a parameter gradient.
Removing the weighted lift options left this result unchanged.
In ten other training checks that passed at working precision,
both arms exceeded the FP64 limit on frame 50. Six of those ten
had no selected rewrite. Retain the extra reference and test the
loss used in the intended calculation.

### Project a shared endpoint on CPU

For a fixed interaction, each edge $e$ reads an angular vector
$Y_{\nu(e)}$ from a center. If paths share their weights across edges,
form the projected coefficients $B$ before the gather,

$$
B_{v,u,a,c}=\sum_b Y_{v,u,b}\,W_{u,a,b,c},
\qquad Z_{e,u,c}=\sum_a X_{e,u,a}B_{\nu(e),u,a,c}.
$$

Here $u$ indexes channels. The live weights and angular tables give
$W$. The `packed_cg` control contracts at every edge. `indexed_cg`
reuses $B$ for a center or a block of its edges. A scalar output needs
only a dot product. See the [padding, memory and replay rules](../../../docs/user_guide/operations/receiver_execution.rst#project-a-shared-environment-once).
The [standalone recipe](../../../example/compiler/indexed_channels.yaml)
uses this identity on opposite endpoints, without an Allegro binding.

In the cell preparation example above use frames 19 and 81 instead of
50, stack their positions into the same `R` array and keep the same
cell. Run S on one and two repeats per axis, L on one. For instance,

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m scripts.benchmarks.architectures.bench_references \
  {Si,LiF,MgO}-{1,2}.npz --frames 0 1 --models allegro --device cpu \
  --allegro-release Allegro-OAM-S-0.2.nequip.zip \
  --routes upstream recipe packed_cg indexed_cg \
  --warmup 1 --repeats 4 --check-repeats --train --per-atom
```

The training loss and precision match the published-checkpoint example
above. Repeat without `--train --per-atom` for frozen weights. On a Xeon
Platinum 8260, we used one and four threads on each PyTorch stack. Each
entry spans the four medians across thread and software settings. Each
median covers six matched graphs. A ratio above one favors `indexed_cg`.

| Release | Atoms | Mode | vs publisher | vs ordinary recipe | vs packed |
| --- | ---: | --- | ---: | ---: | ---: |
| S | 8 | train | 2.63–4.47× | 1.84–2.33× | 1.50–1.89× |
| S | 8 | frozen | 1.80–4.38× | 1.70–2.32× | 1.36–1.78× |
| S | 64 | train | 3.79–4.97× | 2.25–2.51× | 1.88–2.09× |
| S | 64 | frozen | 3.75–5.15× | 2.10–2.58× | 1.79–2.20× |
| L | 8 | train | 5.65–6.38× | 2.32–2.45× | 1.73–1.82× |
| L | 8 | frozen | 5.44–6.94× | 2.37–2.67× | 1.52–1.86× |

All 144 indexed medians were lower than each of the three controls.
All four routes met the componentwise limits against the same publisher
reference and on repeats. Across those measurements, the maximum scaled
loss-gradient error was $1.44\times10^{-5}$ or less. The two compiler
schedules have a common reference here. Their timings are paired, but
their direct gradient difference was not recorded. The timings exclude
neighbor search and fitting a policy. These forced schedules measure
the opportunity on fixed inputs. A policy must still recover its cost on
the actual distribution of degrees.

### Which reference is limiting?

Rounding only the geometry protocol to FP32 can spoil agreement before
a new schedule runs. On 156 matched inputs per stack (all 101 S LiF
frames, eleven frames on each remaining series) 113 exceeded the
component limit under the FP32 geometry diagnostic. The mixed protocol
passed all 156 on each stack. FP64 controls and separate cutoff-window
interventions also passed. The diagnostic changes the experiment. It
is excluded from the timing table.

In the extra S training test at 4,096 atoms, comparing either tile size
to cuEq flagged eight LiF components and six MgO components. The worst
index was 660 of the second and first product weights respectively.
In a perfectly repeated cell, $E/N$, the force pattern and the chosen
loss gradient have single-cell references. We checked translated
neighborhoods and direct FP64 sums at 8 and 64 atoms before extrapolating
that identity to larger repetitions. The tiled results passed this
independent check. Explicitly expanding the shared publisher weights
to per-edge rows also removed the cuEq discrepancies. This changes the
generated code and reduction order. It localizes sensitivity to that
execution path without identifying a particular instruction. These
outliers remain excluded from performance claims.
