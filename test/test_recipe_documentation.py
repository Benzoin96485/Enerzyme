"""Keep the public recipe vocabulary, equations and runnable examples together."""

import json
import re
from functools import lru_cache
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/user_guide/models"
CONFIG = ROOT / "enerzyme/config"


def _schema_names(definition):
    for variant in definition["oneOf"]:
        operation = variant["prefixItems"][1]
        if "const" in operation:
            yield operation["const"]
        else:
            yield from operation["enum"]


def _equations():
    sections = {}
    for chapter in (GUIDE / "math").glob("*.rst"):
        text = chapter.read_text()
        parts = re.split(r"(?m)^\.\. _eq-([\w-]+):\s*$", text)
        for key, body in zip(parts[1::2], parts[2::2]):
            assert key not in sections, (chapter, key)
            assert re.search(r"(?m)^\.\. math::\n\n   \S", body), (chapter, key)
            sections[key] = body
    return sections


def _instructions(data):
    if isinstance(data, dict):
        for key, value in data.items():
            if key in ("ops", "sequence") and isinstance(value, list):
                yield from value
            yield from _instructions(value)
    elif isinstance(data, list):
        for value in data:
            yield from _instructions(value)


@lru_cache(maxsize=None)
def _example_rows(path):
    return list(_instructions(yaml.safe_load(path.read_text())))


def test_example_catalog_lists_each_complete_model_once():
    catalog = (GUIDE / "recipe_examples.rst").read_text()
    examples = re.findall(r"/config/(recipe_[\w+-]+\.yaml)>", catalog)
    # recipe_layers_example is the generic stack used by architecture: recipe.
    shipped = {p.name for p in CONFIG.glob("recipe_*.yaml")} - {"recipe_layers_example.yaml"}
    assert sorted(examples) == sorted(shipped)


def test_operator_index_covers_both_schemas_and_links_real_examples():
    schema = json.loads((CONFIG / "recipes/recipe.schema.json").read_text())["$defs"]
    base = set(_schema_names(schema["instruction"]))
    public = base.union(_schema_names(schema["extended"]))
    equations = _equations()
    index = (GUIDE / "recipe_operators.rst").read_text()
    rows = re.findall(
        r"^   \* - :ref:`(\w+) <eq-([\w-]+)>`( :sup:`1`)?\n"
        r"     - ``(.+)``\n"
        r"     - :download:`([^`]+) <([^>]+)>`$",
        index,
        re.MULTILINE,
    )
    assert [row[0] for row in rows] == sorted(public)
    for name, key, version, example, title, source in rows:
        assert bool(version) == (name in base), name
        assert f"``{name}``" in equations[key].strip().split("\n\n")[1], (name, key)
        path = (GUIDE / source).resolve()
        assert path.name == title and CONFIG in path.parents, source
        instruction = yaml.safe_load(example)
        assert instruction[1] == name and instruction in _example_rows(path), (name, source)
