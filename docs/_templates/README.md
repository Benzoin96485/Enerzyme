# API templates

Sphinx looks here using `templates_path` in [conf.py](../conf.py). The [module template](autosummary/module.rst) links functions, classes and nested modules. The [class template](autosummary/class.rst) controls class pages. These files are separate from CSS and images under `docs/_static/`.

After changing a template, [rebuild the documentation](../README.md#build-locally) and inspect a regenerated page in `docs/_build/html/autosummary/`.
