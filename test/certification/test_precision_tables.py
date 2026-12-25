"""Canonical numerical coefficients are opt-in and keep learned tensors intact."""

import json
from pathlib import Path

import pytest
import torch

from enerzyme.certification import load_model
from enerzyme.models.mp.equivariant.s2.grid import SO3Grid
from enerzyme.models.mp.precision_tables import rebuild_precision_tables
from enerzyme.models.mp.recipe import analyze_symmetry


def test_inline_depthwise_product_keeps_live_coefficients_on_copy_and_promotion():
    from enerzyme.certification.inputs import model_digest
    from enerzyme.models.mp.calibration import _copy_model
    from enerzyme.models.mp.recipe.precision_report import _promoted

    path = Path(__file__).resolve().parents[2] / "enerzyme/config/recipe_equiformer.yaml"
    model = load_model(path, init_seed=105, dtype=torch.float32).requires_grad_(False)
    replica = _copy_model(model)
    assert model_digest(model) == model_digest(replica)
    assert model.state_dict().keys() == replica.state_dict().keys()
    wide, _ = _promoted(model)

    def product(net):
        return net.blocks[0].fn.op_dw.tp

    tp = product(wide)
    gen = torch.Generator().manual_seed(71)
    x, y, w = (torch.randn(3, dim, dtype=torch.float64, generator=gen)
               for dim in (tp.irreps_in1.dim, tp.irreps_in2.dim, tp.weight_numel))
    original = tp(x, y, w)
    for name, value in tp.named_buffers():
        if "_w3j_" in name:
            value.zero_()
    # A constant folded into a private copy of the graph ignores later
    # checkpoint assignments. The live operand must actually change.
    assert not torch.equal(tp(x, y, w), original)
    assert model_digest(model) == model_digest(replica)


@pytest.mark.parametrize("name,expected", [
    ("equiformer", {"wigner"}),
    ("e2former", {"spherical", "wigner"}),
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


@pytest.mark.parametrize("name,kind", [("efa", "lebedev"), ("grace", "wigner")])
def test_policy_separates_storage_exact_promotion_from_automatic_rebuild(name, kind):
    from enerzyme.models.mp.rotation_precision import _candidates

    source = load_model(name, init_seed=105, dtype=torch.float32)
    policies = {key: (net, meta) for key, net, meta in _candidates(source, 0, True)}
    high, plain = policies["fp64"]
    rebuilt, policy = policies["fp64_tables"]
    assert plain == {} and high is not rebuilt
    precise, record = rebuild_precision_tables(source)
    assert record == policy["tables"]
    assert kind in {t["kind"] for t in record["changes"]}
    changes = {t["table"] for t in record["changes"]}
    for key, tensor in source.named_buffers():
        old = tensor.double() if tensor.is_floating_point() else tensor
        assert torch.equal(high.get_buffer(key), old)
        assert torch.equal(rebuilt.get_buffer(key), precise.get_buffer(key))
        assert torch.equal(precise.get_buffer(key), old) == (key not in changes)


def test_custom_efa_tables_survive_widening_and_are_reported_as_unmatched():
    from enerzyme.models.mp.nonlocal_.attention import EuclideanAttentionAggregate

    module = EuclideanAttentionAggregate(4, lebedev_num=146)
    module._grid_w[0] *= 1.01
    expected = module._grid_w.double()
    precise, record = rebuild_precision_tables(module)
    assert precise.training and precise._grid_u.dtype == torch.float64
    assert torch.equal(precise._grid_w, expected)
    assert record["unmatched"] == ["_grid_w"]
    assert [t["table"] for t in record["changes"]] == ["_grid_u"]
    assert torch.equal(module.double()._grid_w, expected)
    assert torch.equal(precise._grid_u, module._grid_u)


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_lebedev_order_follows_the_named_projection(backend):
    from enerzyme.diagnostics.audit.orbits import _model

    original = _model("dpa4", backend, torch.double, core_params={"ffn_grid_precision": 17})
    wide, info = rebuild_precision_tables(original)
    assert any(row["kind"] == "lebedev" for row in info["changes"])
    assert not rebuild_precision_tables(wide)[1]["changes"]
    for model in (original, wide):
        report = analyze_symmetry(model)
        assert report["outputs"]["Fa"]["checks"]["rotation"] == "unknown"
        assert {v["exact_through"] for v in report["spherical_quadrature"].values()} == {17}
    assert wide.blocks[0].module.ffns[0].grid_proj.grid_size == 110
    wide.blocks[0].module.ffns[0].grid_proj.to_grid_mat[0, 0] += .25
    assert "Noncanonical spherical table" in analyze_symmetry(wide)["unsupported"]


@pytest.mark.parametrize("name", ["dimenetpp", "gemnet", "m3gnet"])
def test_known_bessel_pair_after_widening_and_custom_roots(name):
    model = load_model(name, init_seed=83).float().double()
    source = next(m for m in model.modules() if hasattr(m, "zeros") and hasattr(m, "normalizer"))
    initial = source.zeros.clone()
    precise, report = rebuild_precision_tables(model)
    changed = {k["table"].split(".")[-1] for k in report["changes"] if k["kind"] == "bessel"}
    assert changed == {"zeros", "normalizer"}
    torch.testing.assert_close(source.zeros, initial, rtol=0., atol=0.)
    assert not rebuild_precision_tables(precise)[1]["changes"]
    source.zeros[0, 0] += 1
    checked, record = rebuild_precision_tables(model)
    kept = next(m for m in checked.modules() if hasattr(m, "zeros") and hasattr(m, "normalizer"))
    assert any(k.endswith("zeros") for k in record["unmatched"])
    for key in ("zeros", "normalizer"):
        torch.testing.assert_close(getattr(kept, key), getattr(source, key), rtol=0., atol=0.)
