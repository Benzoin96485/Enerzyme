# Running the tests

Run from the checkout root with Enerzyme and pytest available. The test suites share helpers through package-relative imports. No additional `PYTHONPATH` entries are needed.

```bash
python -m pytest -q test/compiler/test_diagnostics.py test/certification/test_certification.py
python -m pytest -q test/recipes test/bindings
python -m pytest --collect-only -q test
python -m pytest -q test
```

The complete suite includes compiler builds and optional hardware and upstream checks. For offline high-precision enclosures install `python -m pip install -e '.[certification]'`. Use `-rs` to see why a case skipped. A missing GPU, optional program, published checkpoint or local historical snapshot can limit the comparisons available.

| Directory | What it checks |
| --- | --- |
| `data`, `training`, `dynamics` | Data import, transforms, training and simulation |
| `models`, `model_ops` | Native models and their individual components |
| `operators`, `physics` | Shared operators, embeddings, electrostatics and physical priors |
| `recipes`, `recipe_models` | Language features and independent programs for each model family |
| `bindings` | Named model execution through the recipe backend |
| `certification` | Representation rules, derivative contracts, rotation bounds, statistical estimates, precision policies and arithmetic checks |
| `compiler` | Rewrites, dispatch, compilation, calibration and command-line integration |
| `parity`, `compatibility` | Independent numerical references and historical checkpoints |
| `helpers`, `fixtures` | Shared test builders, reference implementations, data and archived measurements |

When updating a local test command, use `git ls-files 'test/**/test_name.py'` with the original filename. The shared Equiformer fixture builder moved to `test/helpers`. The historical parity tests live in `test/compatibility` and the sphere readout tests in `test/operators`. For the old scatter timing experiment run `python -m scripts.benchmarks.operators.bench_scatter_sum --help`.

## Repeat legacy optimizer checks

The tracked checkpoints retain the original Muon trajectory for one variant per architecture. For a new test on every variant, use a separate checkout of the legacy source. Run these commands from the current checkout. Set `MAIN_TREE` to the absolute path of the legacy checkout. The comparison here used `b05ea1abb732ffab1cd0d93e284f24bdb9004c4d`.

```bash
driver="$PWD/scripts/fixtures/make_main_fixtures.py"
reference="$(mktemp -d)"
(cd "$MAIN_TREE" && PYTHONHASHSEED=0 PYTHONPATH="$PWD" python "$driver" --out "$reference" --all-muon)
ENERZYME_MAIN_FIXTURES="$reference" PYTHONHASHSEED=1 python -m pytest -q test/compatibility/test_main_checkpoint_compat.py
```

These test fixtures contain pickled optimizer states. Only use trusted files you generated or verified. The generator seeds Python, NumPy, PyTorch and the separate molecular geometry generator. Keep the source hash seed fixed because the legacy model sums embeddings in set iteration order. Each saved trajectory records the seeds and library versions. The fresh comparison leaves the archived files unchanged.

To find a moved test, use `git ls-files 'test/*/test_spookynet.py'` or search by test function with `python -m pytest test -k test_name`. Original benchmark metadata under `fixtures` records paths as of the measured revision. See the [source tools](../scripts/README.md) for current driver locations.
