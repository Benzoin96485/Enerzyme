# Enerzyme documentation

## Find a starting point

| Goal | Guide |
| --- | --- |
| Install the package | [Installation and optional dependencies](getting_started/installation.rst) |
| Evaluate a proposed network | [Source rules, labels, contacts and timing](user_guide/models/recipe_assessment.rst) |
| Try a check on CPU | [Compare forces on three water structures](user_guide/models/recipe_certification.rst) |
| Compare published and converted weights on the same poses | [MACE-POLAR and SO3LR-Tauri](getting_started/pretrained_md.rst#check-rotations-before-a-long-simulation) |
| Configure a known architecture | [Named models and compiler options](user_guide/models/named_models.rst) |
| Write a network in YAML | [First recipe](user_guide/models/recipe_tutorial.rst) and [operator equations](user_guide/models/recipe_operators.rst) |
| Choose the level of numerical evidence | [FP32 estimates and bounds](user_guide/models/recipe_trace.rst) |
| Pick a policy for a checkpoint | [Separate rotation, prediction and arithmetic budgets](user_guide/models/recipe_rotation_selection.rst) and [apply the policy](getting_started/prediction.rst) |
| Time a model or compare two kernels | [Performance tools](user_guide/operations/performance.rst) |

## Build locally

Run these commands at the repository root in an environment with Enerzyme and its dependencies. Sphinx imports the Python modules to generate the API reference.

```bash
python -m pip install sphinx pydata-sphinx-theme sphinx-design sphinx-copybutton
python -m sphinx -b html docs docs/_build/html
```

Open `docs/_build/html/index.html`. For a clean check after changing the navigation, equations or API, rebuild the environment and treat warnings as errors.

```bash
python -m sphinx -E -W --keep-going -b html docs docs/_build/html
```

The [Read the Docs environment](requirements.yaml) also specifies a PyTorch build and matching torch-scatter wheel. A local environment needs a matching pair for its own platform. The optional `certification` extra runs the interval examples. See [the installation guide](getting_started/installation.rst) for setup.

## Maintain the guides

- [index.rst](index.rst) links the [first-run tutorials](getting_started.rst), [user guide](user_guide.rst), [API](api.rst) and [developer guide](developer_guide.rst). Add each new page to the appropriate `toctree`. Use `:doc:` for links to pages and `:ref:` for named sections.
- [api.rst](api.rst) lists the main Python entry points. Recursive summaries use [the templates](_templates/autosummary/). Sphinx writes generated pages under `docs/autosummary/`. Edit the docstrings or templates to change them.
- For a new example, specify inputs, units and expected results. Run the commands from a clean directory when the example targets an installed package. Mark any example that needs a source checkout, external weights or hardware. Check the corresponding [tests](../test/README.md).
