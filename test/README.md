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

To find a moved test, use `git ls-files 'test/*/test_spookynet.py'` or search by test function with `python -m pytest test -k test_name`. Original benchmark metadata under `fixtures` records paths as of the measured revision. See the [source tools](../scripts/README.md) for current driver locations.
