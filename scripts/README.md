# Source checkout utilities

Start with the installed commands. The [design assessment guide](../docs/user_guide/models/recipe_assessment.rst) shows how to interpret a verdict and its limits. See [matched upstream benchmarks](benchmarks/architectures/README.md) for fixed-graph timings, training, periodic images and memory measurements.

| Goal | Command |
| --- | --- |
| Start from a packaged example | `enerzyme examples --match schnet` |
| Check any fixed recipe against application budgets | `enerzyme assess --help` |
| Reproduce a paired training experiment | [MD17 exchange recipes](uno_real_contacts.md#新架构的匹配对照) |
| Inspect the symmetry of a named model | `enerzyme certify schnet --gradient-consistency` |
| Find the largest errors in saved results | `enerzyme audit reports trace.jsonl` |
| Check for conflicting rotation and change limits | `enerzyme precision --check-budgets --help` |
| Estimate rotation risk or try local precision changes | `enerzyme certify --method risk --help` and `enerzyme precision --help` |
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
| [audits](audits/) | Reproduce numerical issues, including [periodic image summation order](audits/contacts/check_image_order.py) |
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

## Updating an older command

Historical measurements under `test/fixtures` retain their original commands and revisions. Most benchmark files kept their name in one of the directories above. Use the following replacements for the retired top-level scripts. Append `--help` to see the current arguments.

| Former file under `scripts/` | Installed entry point |
| --- | --- |
| `audits/audit_recipe_roundoff.py` | [`enerzyme certify <source> --method roundoff`](../docs/user_guide/models/recipe_numerics.rst) on a chosen graph or `enerzyme audit roundoff` on synthetic inputs |
| `audit_coverage.py`, `audit_recipe_migration.py`, `audit_recipe_search.py` | `enerzyme audit coverage`, `enerzyme audit migration`, `enerzyme audit search` |
| `check_compiled_forces.py`, `check_e3nn_dispatch.py` | `enerzyme audit forces`, `enerzyme audit e3nn` |
| `calibrate_periodic_mesh.py`, `calibrate_layers.py` | `enerzyme audit mesh`, `enerzyme calibrate` |
| `diagnose_numerics.py` | `enerzyme diagnose` |
| `profile_equivariant.py` | `enerzyme benchmark` with `--device cuda --breakdown stages` |
| `bench_molecular_md.py` | `enerzyme benchmark-ase` |
| `convert_public_md_weights.py` | `enerzyme pretrained convert` |
| `check_pretrained_md.py` | `enerzyme pretrained record` and `enerzyme pretrained compare` |
| `picklizer.py` | `enerzyme collect-terachem` |

For Python imports, use `enerzyme.diagnostics.harness` for the former `core_harness` helpers and `enerzyme.diagnostics.profiling` for the device profiler. The public-potential YAML files are packaged too. For example, `enerzyme examples pretrained_md/mace.yaml --output mace.yaml` copies one to a new file.
