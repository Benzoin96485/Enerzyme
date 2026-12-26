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
