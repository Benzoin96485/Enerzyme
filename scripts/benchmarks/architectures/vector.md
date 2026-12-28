# TorchMD-ET and Microsoft ViSNet on a shared graph

These controls compare the time and numerical effect of a fixed implementation
choice on a complete model. Use an isolated process with the publisher sources
on `PYTHONPATH`. We used
[TorchMD-Net at 26eb794](https://github.com/torchmd/torchmd-net/tree/26eb794b8ec5e574e1c739574807444ebd6c25a3)
and [Microsoft AI2BMD at 497efaa](https://github.com/microsoft/AI2BMD/tree/497efaa190ee6f6cbc6030710c44208a01ece52d/visnet)
with PyG 2.6.1 and torch-scatter 2.1.2.
The optional imports are confined to these benchmarks.

From the Enerzyme checkout, point `FRAME` at an NPZ with integer `z` and
positions `R` or `r` in Å, shaped `[frames, atoms, 3]`. For an initial
numerical check use a small molecule with no isolated atoms.

```bash
export PYTHONPATH="$PWD:$TORCHMD_ROOT:$AI2BMD_ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.benchmarks.architectures.bench_references "$FRAME" \
    --models et visnet --routes upstream native recipe \
    --train --per-atom --warmup 1 --repeats 2 --check-repeats
```

For explicit controls on a CUDA host, run the two models separately.

```bash
python -m scripts.benchmarks.architectures.bench_references "$FRAME" \
    --device cuda --models et --routes upstream recipe transport projected_transport --check-repeats
python -m scripts.benchmarks.architectures.bench_references "$FRAME" \
    --device cuda --models visnet --routes upstream recipe transport \
    rejection transport_rejection projected_transport_rejection --check-repeats
```

Each command emits one JSON object per model and frame. Default evaluation
freezes weights and computes E and F with a direct forward. The recipe
retains the energy graph until that call returns. A single-use MD
readout can release activations earlier. Add `--train` to include backpropagation
through F. Training squares total E by default. With `--per-atom` the loss is
`mean((E/N)^2) + mean(F^2)`, using zero targets and no optimizer step.

## What matches

The initialization controls use seed 123 and FP32 publisher weights cast to
the requested precision. Both use the publisher's two gated blocks. In a
named Enerzyme stack, replace `SimpleReadout` with `EquivariantScalar`,
set `keep_terminal_gate: true` and, for ViSNet, `include_l2: true`.
This preserves the final vector branch with its zero cotangent. Gradients
of each packed projection are split back into publisher order. ET uses six layers of width 128, 32 fixed RBFs, 95 species rows and
the vector cutoff. ViSNet uses nine layers of width 256, degree two,
`vertex_type="none"` and 100 species rows. These tests measure implementation
parity and cost. They do not measure predictive accuracy.

The discrete input is the same uncapped 5 Å graph in receiver, sender and
image-offset order. `edges` excludes the implicit `self_edges`, one per atom.
Microsoft's radius lookup receives this graph. ET's compiled neighbor search
is replaced by differentiable geometry on these edges. Graph construction
stays outside the timer. Geometry, readout and derivatives stay inside,
including the upstream ET batch-size read on CUDA. ET accepts a fully periodic
fixed cell without self images. Both references assume equal endpoint indices
identify zero-displacement self loops. Microsoft ViSNet accepts isolated
molecules only. An atom without neighbors gives nonfinite upstream force-loss
derivatives even when its E and F are finite, so exclude such training frames.

## Published TorchMD-ET aspirin weights

Download the [published ZIP](https://pub.htmd.org/et-md17.zip) listed in
[TorchMD-Net's examples](https://github.com/torchmd/torchmd-net/blob/26eb794b8ec5e574e1c739574807444ebd6c25a3/examples/README.md#loading-checkpoints).
Use the original MD17 aspirin NPZ with `z`, `R`, `E` in kcal/mol and
`F` in kcal/(mol Å). The reader checks the archive and checkpoint SHA-256
digests before using PyTorch's restricted weights reader. No Lightning
installation is needed. The checkpoint name says epoch 2139. Its test
score comes from an earlier evaluation and should not be treated as the
force MAE of this checkpoint.

```bash
for fmt in float64 float32; do
    python -m scripts.benchmarks.architectures.bench_references "$ASPIRIN" \
        --models et --et-release "$ZIP" --routes upstream native recipe \
        --train --dtype "$fmt" --frames 0 39 --check-repeats \
        --warmup 2 --repeats 6 > "et-$fmt.jsonl"
done
python -m scripts.benchmarks.architectures.bench_references "$ASPIRIN" \
    --models et --et-release "$ZIP" --routes upstream native recipe \
    --train --dtype float32 --center-energy --frames 0 39 \
    --check-repeats --repeats 6 > et-centered.jsonl
```

The release uses 100 embedding rows without the neighbor embedding. The
benchmark transfers all 105 parameter tensors (1,289,986 entries). The
publisher's wrapper computes the forces. Both implementations scale
atomic contributions before summing and shift the molecular energy once.

$$
E_b = m+\sum_{i\in b} s\,e_i,\qquad
s=5.807830333709717,\quad m=-406737.53125.
$$

Use the standard [energy reduction](../../../docs/user_guide/models/layer_stack.rst)
with `atomic_scale` and `molecular_shift`. For `--center-energy` use the
same scale and set the shift to zero. All 105 trainable tensors remain
in the same order and neither constant is an optimizer variable.

The [training step](https://github.com/torchmd/torchmd-net/blob/5230294661b2dabb04131e4d69c1bf41507b8038/torchmdnet/module.py#L52-L119)
mixes a detached history into the energy loss. For the current parameter
gradient use

$$
L_{\rm step}
=(0.2\cdot 0.05)\operatorname{mean}\!\left[(E-E^*)^2\right]
 +0.8\operatorname{mean}\!\left[(F-F^*)^2\right].
$$

Here each mean is taken over **squared** residuals. The scalar excludes
the constant contribution from past steps. The code rounds positions
and labels to FP32 first, even for the FP64 control. `--center-energy`
removes the same $m$ from the predictor and from the rounded label before
the loss. This preserves the mathematical residual. In FP32 the spacing
near $m$ is 0.03125 kcal/mol.

### Keeping the geometry and label convention fixed

For the released checkpoint, both the native and recipe adapters request
`distance_reduction="vector_norm"` and `cutoff_fn="cosine_multiply_first"`.
Other presets retain their defaults. The [two arithmetic orders](../../../docs/user_guide/models/math/layers.rst)
evaluate the same smooth length $d=\sqrt{v^\mathsf Tv+3\epsilon^2}$
and cosine window. For $u=\|v\|_2$ and $d\ge 10^{-6}$ evaluate
$u+3\epsilon^2/(u+d)$ so the leading term uses a three-component norm.
Near contact use a single regularized norm. The fixed-graph benchmark
rejects coincident atoms and edges whose membership differs at 5 Å.

Compare the same 14 deterministic batches (eight single frames, four
batches of eight and two of 32) on PyTorch 2.5.1 and 2.13. Each FP64
cross-implementation test passed at $10^{-8}$ with either energy
convention. In FP32 both implementations agreed on energies and forces
at $10^{-4}$. The table counts batches exceeding $10^{-4}$ on any
parameter gradient component, using $|g-g_{\rm ref}|/(1+|g_{\rm ref}|)$.
Each cell covers the same 14 batches on two software stacks. The first
two columns compare with the FP32 publisher before and after changing
arithmetic. The last two use each implementation's own FP64 result.

| Device and energy | Original order | Aligned order | Publisher vs own FP64 | Aligned vs own FP64 |
| --- | ---: | ---: | ---: | ---: |
| CPU absolute | 13 | 0 | 28 | 28 |
| CPU centered | 12 | 0 | 16 | 16 |
| V100 absolute | 0 | 0 | 28 | 28 |
| V100 centered | 0 | 0 | 20 | 20 |

The largest aligned FP32 gradient errors against the publisher were
$4.41\times10^{-5}$ or smaller on CPU and $6.44\times10^{-5}$ or
smaller on V100. A first attempt took the norm of $(\epsilon,\epsilon,
\epsilon,v_x,v_y,v_z)$. It passed both CPU stacks but failed 6/14 batches
for **each** energy origin on V100 under 2.5.1. Padding can change the
summation tree. Use these results only for the specified deterministic
graph and precision. Recheck after changes to training or execution.

This is one reason to check both implementations against a wider
reference. On the V100, at the worst component of every absolute-energy
gradient comparison, the largest contribution came from the rounded
energy residual. After centering, the force residual dominated at the
new worst component. Moving the energy origin alone cannot remove it.
These are checks of a single step with the published weights. They
cannot determine the outcome of retraining.

### A cutoff risk shared by both implementations

For this checkpoint the [upstream compatibility default](https://github.com/torchmd/torchmd-net/blob/26eb794b8ec5e574e1c739574807444ebd6c25a3/torchmdnet/models/model.py#L42-L43)
sets `vector_cutoff=False`. The cosine window multiplies the scalar
attention score. The two vector gates bypass it. With a biased radial
projection these gates can remain nonzero as a pair leaves the list.
The named ET default follows the example configuration with
`vector_cutoff=True`. Preserve the checkpoint setting for comparison.

We followed the first isolated entry and exit in MD17 aspirin frames
0–255 and two previously flagged steps in a 500-step NVE run. At each
5 Å crossing $x$, recompute both directed graphs at $x\pm\epsilon d$,
where $d$ is the step displacement. Decrease $\epsilon$ from $10^{-3}$
to $10^{-8}$. Remove the smooth work through

$$
J_E=E_+-E_-+\epsilon(F_++F_-)\cdot d.
$$

At the finest scale the MD17 force gaps were 0.0935 and 0.1020 kcal/(mol Å).
The two selected NVE events reached $|J_E|=0.09421$ kcal/mol and a maximum
force component gap of 0.16889 kcal/(mol Å), respectively. Across all 48
positions the FP64 publisher and port agreed exactly on energy, and their
largest force difference was below $6.4\times10^{-14}$ kcal/(mol Å) on the two CPU stacks.
Enabling the window on both sides reduced all four finest force gaps below
$4.53\times10^{-7}$ kcal/(mol Å). That intervention changes the predictor.
These four events do not estimate the jump frequency on a new trajectory.

## Interpreting a trial

`native` uses the original named blocks. `recipe` uses the named recipe and
the standard layer plan. `transport` requests `cuda_transport_sum` and
`rejection` requests `cuda_rejection_inner`. Only ViSNet has both sites.
`transport_rejection` requests both in one plan. To add a shared projection
of the radial basis, use `projected_transport` for ET or
`projected_transport_rejection` for ViSNet. Compare the corresponding
unprojected and projected arms on identical inputs. The reported workspace
bound includes packed parameters, projected outputs and local scratch.
Inspect measured peak allocations separately. These CUDA trials require
a selected, completed recipe event at each step. The trace and its Python
overhead are included. `forward_dispatch` reports the selected operations and
sites. It does not count individual GPU kernels or backward launches.
A forced trial never produces a deployment profile.

Inspect each route's `vs_upstream` E, Fa and dL entries and the
`repeat_checks`. Each uses a pointwise limit against the corresponding first
sample. `--per-atom` changes the loss only. E comparisons still use total
energy. Exclude OOM, unpaired and above-limit samples from speed claims.
The time is a warmed median and peak memory is incremental allocation during
a step. Other route models share the process. Neither metric includes the
cost of discovering the optimization.

## What a calibrated step saved

The following V100 PCIe 32 GB comparison starts with seed-123 parameters
mapped between implementations. The FP32 training step differentiates
$(E/N)^2+\operatorname{mean}(F^2)$ through all parameters on a fixed
graph. It uses zero targets. These results measure execution. For a test
of fitted weights and label conventions use the aspirin release above.

Each cell gives **ms / MiB** for one warmed step, taking the median of
three held-out frame medians. Memory is the extra allocated peak.
Static keeps eligible configured projections with no measured rewrite.
Automatic runs a reloaded policy with a 32 MiB workspace allowance.
The last column compares with the original configured plan in a separate
replay. It includes fitting, vetoes and independent testing, assuming a
uniform mix of the three frames.

| PyTorch | Model | Atoms | Publisher | Static | Automatic | Calls to repay |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2.5.1 | ET | 21 | 80.19 / 73 | 67.56 / 73 | 67.41 / 73 | no hit |
| 2.13 | ET | 21 | 49.11 / 73 | 43.50 / 73 | 43.56 / 73 | no hit |
| 2.5.1 | ET | 148 | 81.80 / 1042 | 76.83 / 992 | 71.65 / 993 | 3645 |
| 2.13 | ET | 148 | 49.95 / 1042 | 45.78 / 992 | 45.76 / 992 | no hit |
| 2.5.1 | ET | 545 | 109.86 / 4403 | 97.07 / 4190 | 84.61 / 3749 | 1932 |
| 2.13 | ET | 545 | 99.61 / 4403 | 93.45 / 4190 | 77.89 / 3749 | 1482 |
| 2.5.1 | ViSNet | 21 | 159.57 / 497 | 155.41 / 426 | 155.37 / 426 | no hit |
| 2.13 | ViSNet | 21 | 101.66 / 497 | 97.66 / 426 | 98.61 / 426 | no hit |
| 2.5.1 | ViSNet | 148 | 232.02 / 7216 | 199.66 / 6138 | 154.54 / 4729 | 1648 |
| 2.13 | ViSNet | 148 | 228.82 / 7216 | 193.54 / 6138 | 111.56 / 3726 | 849 |
| 2.5.1 | ViSNet | 545 | 842.75 / 30201 | 705.24 / 25659 | 366.64 / 15608 | 580 |
| 2.13 | ViSNet | 545 | 837.35 / 30209 | 699.87 / 25667 | 351.14 / 15616 | 552 |

The systems are aspirin, the MD22 buckyball catcher and HcgC. Over both
models, both stacks and all three sizes, 6/12 training profiles and 5/12
frozen E/F profiles repaid their cost at 3,000 calls. Rerun calibration
on the actual device, objective and frame mix.

A second check on HcgC illustrates why changing the objective matters.
The [command-line example](../../../docs/user_guide/operations/performance.rst#measure-vector-messages-on-your-graph)
uses default initialization and targets. Both training profiles failed
independent tests with no active rewrite. Even a control compared with
itself crossed the pointwise tolerance. On one test the failing entry
was `post_sequence.0.head.0.weight[462]`, despite a relative gradient L2
error below $3.4\times10^{-7}$. Keep the failed profiles blocked.

### Is adding a radial projection worth it?

First fix the other operations. ET uses the vector transport sum. ViSNet
also uses the edge rejection inner product. On the same seed-123 inputs
as above, compare each against adding a radial projection. For one shared
edge basis $R$ and independent first-layer weights, the combined result
is $[Y_1,\ldots,Y_g]=R[W_1^\top,\ldots,W_g^\top]+[b_1,\ldots,b_g]$.
Each block still uses its own output slice.

Two separate 512 MiB fits cover three systems, training and frozen
inference, and three later frames each. The 36 observations per row
include both runs on the same 18 poses and requests. Count a win only
when host and CUDA event times agree in both order cycles beyond the
variation of a repeated control. Ratios divide the time without the
projection by time with it.

| Model | PyTorch | Median ratio | Wins | Unresolved | Losses |
| --- | --- | ---: | ---: | ---: | ---: |
| ET | 2.5.1 | 1.104 | 36 | 0 | 0 |
| ET | 2.13 | 1.025 | 31 | 5 | 0 |
| ViSNet | 2.5.1 | 0.998 | 0 | 22 | 14 |
| ViSNet | 2.13 | 0.995 | 0 | 23 | 13 |

**What gets deployed?** Fit at two counts of directed edges including
self edges. Time three frames inside this range after two other frames
can veto a choice. The automatic path can keep the vector contraction
when the projection is unavailable. All three runs below recovered
setup within 3,000 calls on the *same* 11 of 24 workloads. The other
13 did not. Each setup includes fit, veto and test. The ratios are
medians of configured time over automatic time, including fallbacks.

| Projection reuse | Budget | Any hit / 72 | Projection / 72 | Warm | With setup at 3,000 calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact row count | 512 MiB | 42 | 0 | 1.067 | 0.943 |
| Between measured counts | 512 MiB | 45 | 21 | 1.101 | 0.955 |
| Between measured counts | 32 MiB | 42 | 6 | 1.069 | 0.964 |

The 32 MiB limit excluded the forced projection in 36 cases before
dispatch. All 180 executed additions passed the original numerical
checks. The budget constrains the workspace estimate and extra peak
relative to the calibration reference. Also measure the whole step
against the alternative you would deploy. On frozen ET at 545 atoms,
the change in allocated peak against transport alone reached 415 MiB
for a 249 MiB workspace estimate.

The automatic path chose the projection on 18 ET frames and all 18
won the incremental comparison. Of nine ViSNet selections, five lost
and four were inconclusive. Two candidates can both beat the fallback
even if the more expensive edit adds nothing.

We then fixed this check before changing the weights and frames. For
a selected plan, look for a second eligible plan on a strict subset of
its sites with one fewer operation and less workspace. Compare their
median wall times at the two fitted edge counts, in both the fit and
confirmation rounds. Flag the addition if it ties or loses any round.

We initialized both published models with seed 612, transferred the
weights and tested three new frames each of the 148-atom catcher and
370-atom nanotube. We kept the two stacks, frozen and training requests,
512 MiB and the same two-clock controls. All 48 comparisons passed the
numerical checks. The forced projection won all 24 ET comparisons,
lost 15 of 24 on ViSNet and was inconclusive on the other nine.

| Automatic projection | Selected | Eligible smaller plan | Flagged | Slower among flagged |
| --- | ---: | ---: | ---: | ---: |
| ET | 18 | 9 | 0 | — |
| ViSNet | 9 | 9 | 6 | 6 |

One ViSNet plan won all four rounds and still lost on one test frame.
Three frames share each calibration, so six flagged frames cover only
two fitted plans. Inspect `independent_test.added_operations` in a
calibration report. It recommends a comparison without replacing the
measured selection or attributing a saving to a plan that never ran.

### Check payback on four new frames

Try the named model with a built-in initialization. This example uses
Enerzyme alone. From an empty directory, save the MD22 buckyball catcher
coordinates as `catcher.npz` with float32 `R` in Å and integer `z`. The
frame numbers are zero-based. Keep the fit, veto, calibration test and
deployment sets separate.

```bash
set -euo pipefail
# Run from a clean folder containing the MD22 catcher coordinates R and atomic numbers z.
model=visnet
data=catcher.npz
split=(--frame 10 --edge-frame 32 --holdout 14 25 --test-frames 17 26 31)
test_frames=(7 18 27 35)
context=(--block-backend recipe --dataset "$data" --graph-radius 5 --mode frozen --device cuda --dtype float32)
python -m enerzyme.diagnostics.calibration --only "$model" "${context[@]}" \
    "${split[@]}" --algebra --max-variants 4 --workspace-mib 512 \
    --expected-calls 3000 --repeats 6 --out profile.json
observe_profile() {
    python -m enerzyme assess "$model" "${context[@]}" --init-seed 241 \
        --frames "${test_frames[@]}" --repeats 7 "$@"
}
observe_profile --output original.json
observe_profile --fusion-profile profile.json --baseline original.json --output deployed.json
```

In `deployed.json`, check `comparison.timing.selected_warmups` and
`comparison.timing.calibration_payback`. If the original and installed
times are $a$ and $b$ ms (means of four frame medians) and the full
calibration took $C$ seconds, the projected ratio over $H$ calls is
$a/(b+1000C/H)$. The first profitable call is
$\lfloor 1000C/(a-b)\rfloor+1$ for an active plan with $a>b$.
The charge includes model preparation, fit, veto and the calibration
test. It excludes interpreter startup and fresh deployment warmup.

We ran the three commands in separate processes sharing a fresh cache
per row on a V100. Use `model=et` for ET. For MD22's double-walled
nanotube substitute frames 14 and 39 for the endpoints, 17 and 29 for
veto, 20, 28 and 36 for the calibration test and 15, 21, 30 and 37 for
deployment. Both models used seed 241. Changing the horizon can change
the choice.

| PyTorch | Model | Input | Selected / 4 | Warm ratio | First profitable call | Ratio at 3,000 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 2.13 | ViSNet | catcher | 4 | 1.769 | 1,053 | 1.393 |
| 2.13 | ViSNet | tube | 4 | 2.137 | 663 | 1.708 |
| 2.13 | ET | catcher | 0 | 0.978 | — | — |
| 2.13 | ET | tube | 4 | 1.202 | 3,031 | 0.998 |
| 2.5.1 | ViSNet | catcher | 4 | 1.249 | 2,840 | 1.011 |
| 2.5.1 | ViSNet | tube | 4 | 2.048 | 763 | 1.617 |
| 2.5.1 | ET | catcher | 4 | 1.067 | 10,273 | 0.867 |
| 2.5.1 | ET | tube | 4 | 1.085 | 7,725 | 0.890 |

Each row is one run in a fixed order. Treat near-ties as uncertain. ET
on the 2.13 catcher stayed on the fallback. All eight installed reports
returned `review`. A runtime policy leaves static execution claims open,
and ViSNet also has a cutoff warning about affine bias. Veto and
calibration-test discrepancies were at most $1.80\times 10^{-6}$ under
$|\Delta|/(1+|\mathrm{reference}|)$. The later assessments compare timing
and diagnostic summaries. Direct elementwise validation on those four
frames and a test of predictive accuracy would require separate evidence.

### Why the order of first calls matters

In 14 paired calibrations with both nested alternatives admitted, changing
which candidate ran first changed ten decisions. All ten favored the
later candidate. Inspect `startup_alternative` in the selected plan for
a strict reversal between the warm and charged rankings at equal priority.
It leaves dispatch unchanged. In the CLI runs above, two ViSNet plans
showed this warning. Their extra radial projection lost to the smaller
plan in all four fit rounds despite the overall improvement over the
original model.

In a separate balanced test of the 48 affected frame comparisons, using
the warm winner helped 33 times, hurt once and was unresolved 14 times.
The median paired ratio was 1.0066. ET on the nanotube needed an extra
307 MiB for a ratio of 1.018. Check the memory cost before changing a plan.

Before changing edge specialization and restoring endpoint checks,
we also launched each graph alone in a fresh process. With an empty
cache, the median absolute difference between first-call premiums was
24 ms for 16 pairs with the same Triton binaries. In four ET catcher
pairs where one plan compiled six binaries and the other compiled none,
it reached 4.25 s. Include several graph sizes in a cold deployment test.
A later step can trigger another compilation even after the first finishes.

### Changing the graph after the first call

To isolate recompilation, hold the selected graph and initialized weights
(seed 241) fixed. Use one V100 process and a private empty kernel cache
per arm, with endpoint assertions active. For each of four cyclic starts,
run four cycles of the same four MD22 frames with positions, indices
and species on device. Alternate the arm that runs first. Compare frozen
FP32 energy and forces. Subtract the median of the three later calls on
the second geometry from its first time. This isolates an **extra delay
on call two**, not the cost of an ordinary step.

| System and frames | Model and PyTorch | Previous second-call excess | Variable edge count | New binaries on call two |
| --- | --- | ---: | ---: | ---: |
| Catcher 7, 18, 27, 35 | ET 2.5.1 | 898.16 ms | 1.38 ms | 3 → 0 |
| Same catcher | ViSNet 2.13.0 | 789.32 ms | 1.76 ms | 3 → 0 |
| Tube 15, 21, 30, 37 | ET 2.13.0 | 1.63 ms | 1.93 ms | 0 → 0 |
| Same tube | ViSNet 2.13.0 | 1.12 ms | 0.96 ms | 0 → 0 |
| Same tube | ViSNet 2.5.1 | 1.30 ms | 3.54 ms | 0 → 0 |

The catcher alternated between counts divisible by 16 and other counts
(4,784, 4,792, 4,832 and 4,846 directed edges). No tube count was
divisible by 16. All 40 deployments passed the scaled check at
$10^{-4}$. None retried an allocation. This experiment held the profiles
fixed for attribution. Recalibrate for a new deployment.

The change applies to FP32 gated vector transport with more than one
edge. Keep node counts, layouts, alignment and the singleton case
specialized. Removing the same specialization for FP64 penalized three
mixed-derivative controls. Of 440 warmed checks, 240 exercised the new
dispatch. Six favored the new version, five favored the original and 229
were unresolved. The evidence supports avoiding a cold compilation.
It gives no general steady-state speedup.

### Does the projection transfer to CPU?

We used the same mapped initialization (seed 123) on one Xeon Platinum
8260 thread with FP32, PyTorch 2.5.1 and 2.13.0. Use aspirin frame 23,
catcher frame 23 and HcgC frame 3 (21, 148 and 545 atoms). Compare
transport with and without packing the radial projections. Keep the
transport rewrite and the node projection setting fixed. Use a 512 MiB
budget for these forced alternatives. Frozen calls return energy and
forces. Training adds a backward through squared energy per atom and
mean squared forces with zero labels.

| Added to transport | Model | Frozen ratio | Training ratio |
| --- | --- | ---: | ---: |
| Radial packing | ET | 0.872–0.983 | 1.203–1.223 |
| Radial packing | ViSNet | 0.990–1.004 | 0.997–1.013 |
| Radial packing with node packing already enabled | ET | 0.867–0.976 | 1.201–1.225 |
| Radial packing with node packing already enabled | ViSNet | 0.969–1.002 | 1.001–1.010 |

The ranges cover two 12-row timing cycles on aspirin and one each on
catcher and HcgC per stack. A ratio above one favors adding the
projection. All 24 numerical controls passed
against upstream, including all 110 ET or 207 ViSNet parameter tensors
when training. Against the publisher, the fully packed ViSNet training
step ran at 1.299–1.374×. Adding the radial projection alone gave no
clear win on ViSNet after accounting for repeat noise on both stacks.
For ET the incremental gain in training reversed in frozen inference.
The configured CPU plan can already pack small graphs. Check that
baseline separately before estimating deployment savings.

### When assessment runs out of memory before training

The combined backward can fit while the separate energy and force
gradient checks exceed the device budget. The latter share a forward
pass. Release saved tensors on the last outstanding derivative. Compare
the [per-term check](../../../docs/user_guide/models/recipe_training_probe.rst)
and the training step separately.

Here are peak MiB allocated above entry on HcgC frame 3, after resetting
the PyTorch memory counters for each call. The two stacks used a 32 GB
V100, FP32, initialized recipe weights (seed 241) and zero labels. Ranges
span PyTorch 2.5.1 and 2.13.0, each with both total and per-atom squared
energy residuals added to mean squared force error. All four combinations
finished the revised check twice.

| Model | Combined backward | Keep graph after both terms | Release on last term |
| --- | ---: | ---: | ---: |
| ET | 4,124 | 5,525 | 4,232 |
| ViSNet | 25,077–25,081 | OOM in 4/4 | 25,554–25,559 |

These are diagnostic peaks. Releasing the graph leaves the measured
training step unchanged. See the [ordering and objective controls](../../../docs/user_guide/models/recipe_devices.rst#does-exact-repetition-settle-an-order-discrepancy)
before interpreting an otherwise successful run as a numerical pass.

## When a faster kernel changes the step

For the [sparse kernels](../../../docs/developer_fusion.rst#measure-sparse-kernels-inside-a-force-step),
compare against the same code with device assertions. Use a repeated
baseline, check the actual dispatch and compare energy, forces and all
active parameter gradients before reporting time. These runs used V100,
FP32 and PyTorch/Triton 2.5.1/3.1.0 and 2.13.0/3.7.1.

**Attention.** Build the unmodified `sparse_attention` and
`indexed_attention` recipes (seed 18831) on DHFR with 0, 1,536 and
7,023 waters. Use the nonperiodic coordinates and directed 5 Å graphs.
Time the ordinary frozen force step and the backward of the squared
energy per atom and force loss against zero. For the frozen case also
time `RadiusGraphReplay` on a fixed graph. Exclude capture, include
the public update and replay call. Enumerate all orders of baseline,
identical repeat and candidate, then reverse the sequence. A gain should
exceed repeat noise with both clocks and in both halves.

The two smaller indexed graphs stayed below the dispatch threshold.
On the largest graph (23,558 atoms, 1,029,204 edges), all twelve
model/stack/workload comparisons favored the shared endpoint lookup
and combined checks. Baseline time divided by candidate time ranged
from 1.0035 to 1.0099. Ordinary peak increments were unchanged.
The two software environments produced the same edge sets in different
orders, so comparisons are paired within each environment.

**SO(2).** A mixed derivative reduces over channels. An earlier
implementation selected two independent 32-column products in 96 of
192 timings. We withdrew that result after a cancellation test.
In 16 constructed cases the separate products lost the entire
$2^{-13}$ residual in a rotation gradient. The automatic path took
that branch in nine of the cases. The revised kernel passes the
accumulator from the first half to the second before the atomic add.
The forced narrow, forced wide and automatic paths all recovered the
residual. See the [derivation](../../../docs/developer_fusion.rst#measure-sparse-kernels-inside-a-force-step)
and the [launch and gradient test](../../../test/compiler/test_radial_rotation.py).

Use the compiled 64-column entry's local storage to decide when to
split it. We checked 12 fresh layouts, two graph sizes, one or two
endpoints and first or later layers per stack. Of 96 V100 operator
comparisons on each stack, the rule selected six on Triton 3.7.1
and 88 on 3.1.0. The median paired wall-time ratios among these
selections were 1.096× and 1.297×. Every selection cleared the
repeated-control threshold on both CUDA events and synchronized
wall time. Among the other 98, eight favored the control by less
than 1% in paired wall time and 90 were unresolved.

We also built the kernels offline for SM70, SM80 and SM90a. Across
864 comparisons of unsplit entries, register use, stack, static and
dynamic shared memory, local allocation and instruction counts agreed
with the original wide control. Some instruction bytes differed.
For the paired path, 180 of 336 wide builds had a stack frame of at
least 256 bytes per thread. All 180 used less stack in the paired build.
Compiler stack reports and runtime local allocations are different
observations. These builds give no timing evidence on other devices.

Run `so2_transport` and `equivariant_attention` at width 64 with
fixed synthetic force labels on the MD22 catcher and nanotube.
Compare a full forward and backward at initialization over 16
balanced timing rounds. We repeated frame 0 on a second V100 with
the model, system and software order reversed and added frames 1 and
6. In the two nanotube cases on PyTorch 2.5.1, wall ratios ranged
from 1.0037× to 1.0087×. Each beat duplicate-run noise in three of
four comparisons. None of the eight configurations met the requirement
of four consistent wins or losses. Peak increments were unchanged.
These runs do not measure prediction accuracy.
