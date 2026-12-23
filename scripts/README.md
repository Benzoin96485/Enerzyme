# Source checkout utilities

For a model or checkpoint, start with the installed commands. The [user guide](../docs/user_guide/models/recipe_certification.rst) explains how to choose a check and read its result.

| Goal | Command |
| --- | --- |
| Start from a packaged example | `enerzyme examples --match schnet` |
| Inspect the symmetry of a named model | `enerzyme certify schnet --gradient-consistency` |
| Find the largest errors in saved results | `enerzyme audit reports trace.jsonl` |
| Estimate rotation risk or try local precision changes | `enerzyme certify --help` and `enerzyme precision --help` |
| Time or profile energy and forces | `enerzyme benchmark --help` |
| Time a trained ASE calculator on saved geometries | `enerzyme benchmark-ase --help` |
| Compare fusion strategies or isolate numerical errors | `enerzyme calibrate --help` and `enerzyme diagnose --help` |
| Inspect presets, kernels and compiler rules | `enerzyme audit --help` |
| Import existing TeraChem labels | `enerzyme collect-terachem --help` |
| Convert publisher weights and compare trajectories | `enerzyme pretrained --help` |
| Compare rotations on one molecule across implementations | [`enerzyme pretrained rotations --help`](../docs/getting_started/pretrained_md.rst#check-rotations-before-a-long-simulation) |

The following directories contain controlled experiments, upstream comparisons and maintenance tools. Run module commands from the repository root. Some publisher checks require a separate installation of the upstream package or an explicit path to a pinned source. Inspect the module's instructions before running it.

| Directory | Contents |
| --- | --- |
| [audits](audits/) | Minimal reproductions for particular implementations and a fixed roundoff comparison |
| [rotation_orbit](rotation_orbit/README.md) | Reproducible inputs, trained ethanol example and controlled changes of grids, masks and tables |
| [benchmarks/architectures](benchmarks/architectures/) | Architecture-specific comparisons of complete models and submodules |
| [benchmarks/operators](benchmarks/operators/) | Projections, bases, order-wise products, gates and attention |
| [benchmarks/physics](benchmarks/physics/) | Dispersion, electrostatics, polarization, ZBL and periodic meshes |
| [benchmarks/compiler](benchmarks/compiler/) | Paired checkouts, archived performance gates, graph rewrites and fixed profiler workloads |
| [benchmarks/dynamics](benchmarks/dynamics/) | Molecular dynamics, public potentials and shared HcgC geometries |
| [benchmarks/training](benchmarks/training/) | Synchronized single and multi-process training |
| [fixtures](fixtures/) | Regenerate snapshots on a specified historical checkout |

## Examples

```bash
python -m scripts.audits.spin_projection
python -m scripts.audits.check_equiformer_v2_grid
python -m scripts.audits.switches camp --seed 105
python -m scripts.benchmarks.compiler.bench_cores --only schnet --systems tiny --device cpu --out tiny.json
python -m scripts.benchmarks.operators.bench_so2_program --help
python -m scripts.benchmarks.operators.bench_scatter_sum --device cpu --cycles 3
```

The [V2 comparison](../docs/user_guide/models/recipe_checkpoint_audit.rst) uses the pinned upstream fixture and the development dependencies. It works offline with one channel. Add `--ethanol ethanol.pt v2.pt` to compare two trained blocks.

For your own pair of implementations use [`enerzyme.diagnostics.benchmark_pair`](../docs/user_guide/operations/performance.rst). It checks outputs from both warmups, then alternates the timing order. Include derivatives in the returned tensors to compare those too.

A paired checkout benchmark must import models from the selected checkout. Run the driver by file path, giving it an explicit `--model-tree`. For example, from the driver checkout use `python scripts/benchmarks/compiler/bench_cores.py --model-tree ../Enerzyme-base --only schnet --systems tiny --out base.json`. Use fresh output paths for each run. The driver can resume incomplete results.

Historical measurements under `test/fixtures` retain their original command strings and revisions. For new runs, look up the same file name under the directories above. The former shared `core_harness` and profiler helpers are in `enerzyme.diagnostics`. Use `enerzyme audit layers` for inventory and plans, `enerzyme audit mesh` for the periodic calibration control, and `enerzyme audit e3nn` for the contraction checks.
