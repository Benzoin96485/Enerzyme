"""Canonical numerical coefficients are opt-in and keep learned tensors intact."""

import json

import pytest
import torch

from enerzyme.certification import load_model
from enerzyme.models.mp.equivariant.s2.grid import SO3Grid
from enerzyme.models.mp.precision_tables import rebuild_precision_tables
from enerzyme.models.mp.recipe import analyze_symmetry


@pytest.mark.parametrize("name,expected", [
    ("equiformer", {"wigner"}),
    ("tece", {"wigner"}),
    ("mace_polar", {"wigner", "symmetric"}),
    ("equiformer_v3", {"spherical"}),
    ("equiformer_v2", {"spherical"}),
])
def test_rebuild_after_widening_is_idempotent_and_keeps_source_contracts(name, expected):
    with torch.random.fork_rng(devices=[]):
        source = load_model(name, init_seed=105, dtype=torch.double)
        before = {k: t.clone() for k, t in source.named_buffers()}
        rng = torch.get_rng_state()
        precise, evidence = rebuild_precision_tables(source)
        assert torch.equal(rng, torch.get_rng_state())
        assert json.loads(json.dumps(evidence, allow_nan=False)) == evidence
        assert not evidence["unmatched"]
        assert {c["kind"] for c in evidence["changes"]} == expected
        assert all(torch.equal(t, before[k]) for k, t in source.named_buffers())
        for k, p in source.named_parameters():
            assert torch.equal(p, precise.get_parameter(k))
            assert p is not precise.get_parameter(k)
        assert not rebuild_precision_tables(precise)[1]["changes"]
        a, b = map(analyze_symmetry, (source, precise))
        assert b["outputs"]["E"]["checks"] == a["outputs"]["E"]["checks"]


def test_precise_pass_does_not_repair_an_edited_checkpoint_or_certify_it():
    source = load_model("equiformer_v3", init_seed=105, dtype=torch.double)
    name = next(k for k, t in source.named_buffers() if k.endswith("to_grid_mat"))
    layer = source.get_buffer(name)
    layer[0, 0] += .0625
    result, record = rebuild_precision_tables(source)
    assert name in record["unmatched"]
    assert torch.equal(result.get_buffer(name), layer)
    assert "Noncanonical spherical table" in analyze_symmetry(result)["unsupported"]


def test_custom_spherical_grid_keeps_layout_and_constants_without_global_dtype_change():
    grid = SO3Grid(3, 2, use_m_primary=True, resolution_list=[10, 9], table_dtype=torch.float32)
    reference = SO3Grid(3, 2, use_m_primary=True, resolution_list=[10, 9], table_dtype=torch.float64)
    result, record = rebuild_precision_tables(grid)
    assert len(record["changes"]) == 2 and not record["unmatched"]
    for name in ("to_grid_mat", "from_grid_mat"):
        assert grid.get_buffer(name).dtype == torch.float32
        assert torch.equal(result.get_buffer(name), reference.get_buffer(name))
