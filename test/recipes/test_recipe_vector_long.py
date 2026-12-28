"""Native and exported long-range vector programs, including empty fragment graphs."""

import inspect
import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from ..helpers.recipe_line import binding_pair, schema
from ..helpers.recipe_polynomial import batch_for, check_graph, evaluate, exported_attention


def _pair(name, **options):
    return binding_pair(
        name, build_params=dict(dim_embedding=16, num_rbf=6), **{"num_layers": 2, "num_heads": 4, **options}
    )


def _batch(mode):
    data = batch_for("mixed")
    if mode == "precomputed":
        data["cluster_ids"] = torch.tensor([0, 1, 1, 2, 2, 2, 1, 0, 1, 0])
    return data


def _compare(native, model, pairs, data, *, vectors=True):
    expected = evaluate(native, data, vectors=vectors)
    for enabled in (False, True):
        compile_layers(model, enabled=enabled)
        actual = evaluate(model, data, vectors=vectors)
        if "atom_l2_feature" in expected:
            assert actual["atom_l2_feature"].is_contiguous()
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close([p.grad for p, _ in pairs], [q.grad for _, q in pairs], atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize(
    "name,options",
    [
        ("visnet_lsrm", {}),
        ("visnet_lsrm", dict(lmax=2, num_heads=2, long_layers=1)),
        (
            "visnet_lsrm",
            dict(
                fragment_mode="precomputed",
                center="geometric",
                trainable_vecnorm=True,
                trainable_rbf_lr=False,
                long_layers=1,
                vecnorm_type="rms",
            ),
        ),
        ("visnet_pima", {}),
        ("visnet_pima", dict(ind_num_layers=0, pima_backend="sparse", vecnorm_type="none")),
        ("visnet_pima", dict(ind_num_layers=2, pima_backend="sparse", pima_charge_charge=True)),
        (
            "visnet_pima",
            dict(
                ind_num_layers=1,
                pima_backend="dense",
                pima_charge_charge=True,
                vecnorm_type="rms",
                trainable_vecnorm=True,
            ),
        ),
    ],
)
def test_long_range_export(name, options):
    native, bound = _pair(name, **options)
    spec = json.loads(json.dumps(bound.block_recipe["template"]))
    schema(name)[0].validate(spec)
    _, programs = check_recipe(spec)
    assert len(programs) == len(native.blocks) + 1
    if options.get("lmax") == 2:
        # Five coefficients alone do not imply the e3nn basis.
        spec["state"]["quadrupole"]["irrep"] = "2e"
        with pytest.raises(ValueError, match="return quadrupole requires"):
            check_recipe(spec)
    for block in bound.blocks[native.num_layers :]:
        assert isinstance(block.fn, torch.fx.GraphModule) and not block.fn.state_dict()
    batch = _batch(options.get("fragment_mode"))
    # Only PIMA declares an optional input vector. The standalone fragment
    # program must ignore it exactly like the original graph.
    batch["atom_vector_embedding"] = torch.randn(
        len(batch["Za"]), native.angular_dim, 16, generator=torch.Generator().manual_seed(78), dtype=torch.double
    )
    if name == "visnet_pima":
        # Move one atom outside the short range while retaining a field interaction.
        with torch.no_grad():
            batch["Ra"][0, 0] += 9
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    _compare(native, bound, pairs, batch)
    _compare(native, *exported_attention(native, bound), batch)


@pytest.mark.parametrize(
    "name,options",
    [
        ("visnet_lsrm", {}),
        ("visnet_lsrm", dict(lmax=2, long_layers=1, vertex_type="edge")),
        ("visnet_pima", {}),
        ("visnet_pima", dict(pima_charge_charge=True, pima_backend="sparse", ind_num_layers=2)),
    ],
)
def test_fullgraph(name, options):
    native, model = _pair(name, **options)
    check_graph([(model, list(zip(native.parameters(), model.parameters(), strict=True)))])


@pytest.mark.parametrize("name", ["visnet_lsrm", "visnet_pima"])
@pytest.mark.parametrize("norm", ["none", "rms", "max_min"])
def test_native_derivatives_are_limited_to_sensitive_force_losses(name, norm):
    from enerzyme.models.layers.compiled_grad import requires_native_force_training

    native, bound = _pair(name, vecnorm_type=norm)
    data = {"Ra": torch.ones(2, 3, dtype=torch.float32)}
    assert not requires_native_force_training(native.train(), data)
    assert requires_native_force_training(bound.train(), data) == (norm == "max_min")
    assert not requires_native_force_training(bound, {"Ra": data["Ra"].double()})
    assert not requires_native_force_training(bound.eval(), data)


@pytest.mark.parametrize("name", ["visnet_lsrm", "visnet_pima"])
def test_long_range_module_hooks_and_replaced_parameters(name):
    native, model = _pair(name)
    model.load_state_dict(native.state_dict(), strict=True, assign=True)
    last = model.blocks[-1]
    owner = last.module if name == "visnet_lsrm" else last.integration
    inputs = _batch(None)
    calls = []
    with last.fn.register_forward_hook(lambda *_: calls.append("recipe")):
        with owner.register_forward_hook(lambda *_: calls.append("native")):
            evaluate(model, inputs)
        evaluate(model, inputs)
    assert calls == ["native", "recipe"]
    _compare(native, model, list(zip(native.parameters(), model.parameters(), strict=True)), inputs, vectors=False)


def test_no_fragment_contacts_preserve_missing_gradients():
    from enerzyme.diagnostics.harness import make_batch, random_molecules

    native, model = _pair("visnet_lsrm", fragment_mode="precomputed", cutoff_lr=1e-7)
    data = make_batch(random_molecules(108, [5]))
    data["cluster_ids"] = torch.zeros(5, dtype=torch.long)
    pairs = list(zip(native.parameters(), model.parameters(), strict=True))
    _compare(native, model, pairs, data)
    assert model.blocks[-1].module.q_proj.weight.grad is None
    assert model.blocks[native.num_layers].long_rbf.means.grad is None


def test_bound_fragment_inference_prepares_discrete_contacts():
    from enerzyme.models.layers.compiled_grad import _prepare_radius_graph
    from enerzyme.models.mp.nonlocal_.fragment_graph import FragmentTopology

    native, model = _pair("visnet_lsrm", fragment_mode="precomputed")
    batch = _batch("precomputed")
    # Only the bound preset requests a joint coordinate VJP at inference.
    assert _prepare_radius_graph(native.eval(), batch)[1] is None
    _, topology = _prepare_radius_graph(model.eval(), batch)
    if hasattr(topology, "root"):
        assert topology.root["lsrm_fragment_count"] == int(topology.root[FragmentTopology.force_cache_key].ids.max()) + 1
        topology = topology.root[FragmentTopology.force_cache_key]
    assert isinstance(topology, FragmentTopology)
    assert topology.ids.numel() == len(batch["Za"]) and topology.edges.numel()


@pytest.mark.parametrize("options", [{}, {"pima_switch_width": 2.0}])
def test_polarization_reuses_one_field_operator(monkeypatch, options):
    from enerzyme.models.mp.nonlocal_ import pima

    native, model = _pair(
        "visnet_pima", ind_num_layers=3, pima_backend="sparse", pima_charge_charge=True, **options
    )
    data = _batch(None)
    expected = evaluate(native, data, vectors=True)
    prepare = pima.prepare_multipoles
    calls = []

    def count(*args, **kwargs):
        call = inspect.signature(prepare).bind(*args, **kwargs)
        call.apply_defaults()
        calls.append(tuple(call.arguments[k] for k in ("charges", "backend", "switch_width")))
        return prepare(*args, **kwargs)

    monkeypatch.setattr(pima, "prepare_multipoles", count)
    actual = evaluate(model, data, vectors=True)
    assert calls == [(True, "sparse", options.get("pima_switch_width", 0.0))]
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("options", [dict(long_layers=0), dict(dropout=0.2)])
def test_unsupported_fragment_configurations(options):
    with pytest.raises(ValueError, match="ViSNet-LSRM recipe"):
        _pair("visnet_lsrm", **options)
