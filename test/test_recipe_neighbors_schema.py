"""JSON Schema for padded neighborhoods and spherical recipe operations."""

import json
from pathlib import Path

import pytest
import yaml

CONFIG = Path(__file__).resolve().parents[1] / "enerzyme/config"


@pytest.fixture(scope="module")
def schema():
    jsonschema = pytest.importorskip("jsonschema")
    document = json.loads((CONFIG / "recipes/recipe.schema.json").read_text())
    jsonschema.Draft202012Validator.check_schema(document)
    return jsonschema.Draft202012Validator(document)


@pytest.mark.parametrize(
    "name", ["e2former", "e2former_lsr", "e2former_v2", "visnet_lsrm", "equiformer_v2", "equiformer_v3"]
)
def test_neighborhood_recipes(schema, name):
    config = yaml.safe_load((CONFIG / f"recipe_{name}.yaml").read_text())
    params = config["Modelhub"]["internal_FFs"]["FF01"]["build_params"]
    schema.validate(
        dict(
            params["recipe"],
            channels=params["dim_embedding"],
            num_rbf=params["num_rbf"],
            cutoff=params["cutoff_sr"],
        )
    )


def _spec(**options):
    return dict(
        schema=2,
        channels=4,
        num_rbf=8,
        cutoff=5.0,
        edge_convention="receiver_i",
        vectors=False,
        blocks={"step": dict(ops=[], returns=["x"])},
        schedule=["step"],
        **options,
    )


def test_neighborhood_limits(schema):
    for options in ({}, {"max_neighbors": 0}, {"max_neighbors": True}, {"max_neighbors": 2, "k": 2}):
        assert not schema.is_valid(_spec(neighbors=options))
    assert not schema.is_valid(dict(_spec(neighbors={"max_neighbors": 4}), schema=1))


def test_fragment_topology_and_state_domains(schema):
    legacy = dict(mode="spectral", center="atomic_number", cutoff=12, min_nodes=5, seed=0)
    groups = dict(legacy, mode="precomputed", center="geometric")
    bounded = dict(groups, max_neighbors=6, exclude_self=False)
    for invalid in (
        dict(groups, max_neighbors=6),
        dict(groups, exclude_self=True),
        dict(bounded, max_neighbors=-1),
        dict(bounded, mode="spectral"),
        dict(bounded, center="atomic_number"),
        dict(bounded, exclude_self=1),
    ):
        assert not schema.is_valid(_spec(fragments=invalid))

    def state(domain, irrep="0e"):
        return {"saved": dict(domain=domain, irrep=irrep, width="C")}

    schema.validate(_spec(fragments=legacy, state=state("fragment_edge")))
    schema.validate(_spec(fragments=bounded, state=state("fragment_neighbor")))
    schema.validate(_spec(neighbors={"max_neighbors": 2}, state=state("neighbor")))
    assert not schema.is_valid(_spec(fragments=bounded, state=state("fragment_edge")))
    assert not schema.is_valid(_spec(fragments=legacy, state=state("fragment_neighbor")))
    assert not schema.is_valid(_spec(fragments=bounded, state=state("neighbor")))
    assert not schema.is_valid(_spec(state=state("node", "sphere")))
    sphere = dict(lmax=2, mmax=1, edge_sign=1)
    assert not schema.is_valid(_spec(sphere=sphere, state=state("edge", "sphere")))


@pytest.mark.parametrize(
    "instruction",
    [
        ["species", {"endpoint": "fragment", "elements": 10, "width": "C"}],
        ["gaussian_grid", "distance", {"width": 1, "cutoff": 10}],
        ["gaussian_grid", "distance", {"width": 2, "cutoff": 0}],
        ["distance_divide", "x", "distance", 0],
        ["neighbor_harmonics", "vector", 2],
        ["neighbor_softmax", "logits"],
        ["neighbor_value_sum", "values", "weights"],
        ["axial_product", "features"],
        ["path_mix", "paths", 0],
        ["so3_linear", "s", {"width": "C", "scalar_gain": -1}],
        ["s2_grid", "s", {"normalization": "component", "rescale_by_mmax": 1}],
        ["sphere_norm", "s", "batch_norm"],
        ["degree_bilinear", "s", "0C"],
        ["replace_scalar", "s"],
        ["wigner_sum", "dst", "src", "s", "weights", "index", {"order": 5, "width": "C"}],
        ["wigner_sum", "dst", "src", "s", "weights", "index", {"order": 1}],
        ["wigner_sum", "dst", "src", "s", "weights", {"order": 1, "width": 4}],
    ],
)
def test_invalid_instructions(schema, instruction):
    spec = _spec(neighbors={"max_neighbors": 3}, sphere={"lmax": 2, "mmax": 2, "edge_sign": 1})
    spec["blocks"]["step"]["ops"] = [["result", *instruction]]
    assert not schema.is_valid(spec)
