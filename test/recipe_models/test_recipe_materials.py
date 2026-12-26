"""M3GNet and MatterSim compiled from the same three-body instructions."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch
import yaml

from enerzyme.models.ff import build_model
from enerzyme.models.mp.fusion import FusionPolicy, compile_layers, explain_layers
from enerzyme.models.mp.fusion_cost import FORMAT, trace_fusions
from enerzyme.models.mp.ops.scatter import affine_scatter_sum
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.models.mp.recipe.lower import affine_sums
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules


def _config(name):
    path = Path(__file__).resolve().parents[2] / "enerzyme/config" / f"recipe_{name}.yaml"
    return YamlHandler(path).read_yaml().Modelhub.internal_FFs.FF01


def _standalone(name):
    params = _config(name).build_params
    return dict(params.recipe, channels=params.dim_embedding, num_rbf=params.num_rbf, cutoff=params.cutoff_sr)


@pytest.mark.parametrize("name", ["m3gnet", "mattersim", "dimenetpp", "m3gnet_mp", "mattersim_v1_1m", "mattersim_v1_5m"])
def test_triplet_schema(name):
    jsonschema = pytest.importorskip("jsonschema")
    path = Path(__file__).resolve().parents[2] / "enerzyme/config/recipes/recipe.schema.json"
    jsonschema.validate(_standalone(name), json.loads(path.read_text()))


def test_geometry_validation():
    spec = _standalone("mattersim")
    for change, reason in [
        (dict(triplets=dict(kind="path", cutoff=3)), "invalid triplet options"),
        (dict(triplets=dict(kind="receiver", cutoff=7)), "invalid triplet cutoff"),
        (dict(triplets=dict(kind="path", basis=spec["triplets"]["basis"])), "invalid spherical_bessel"),
        (dict(radial_inputs=spec["radial_inputs"] * 2), "unique radial input"),
        (dict(radial_inputs=[dict(name="angular", width=1)]), "unique radial input"),
        (dict(output_state="bond"), "scalar node state"),
        (dict(output_state="equi", state={"equi": dict(domain="node", irrep="0e", width=1)}), "reserved"),
    ]:
        with pytest.raises(ValueError, match=reason):
            check_recipe(dict(spec, **change))
    for op, reason in [
        (["bad", "scale", "x", float("inf")], "finite scalar"),
        (["bad", "edge_residual", "bond", "bond"], "matching node features"),
        (["bad", "gated_mlp", "x", dict(widths=[], bias=True, activate_last=True)], "output width"),
    ]:
        invalid = deepcopy(spec)
        invalid["blocks"]["init"]["ops"].insert(0, op)
        with pytest.raises(ValueError, match=reason):
            check_recipe(invalid)


def test_zonal_source_is_typed_and_independent_of_the_pair_width():
    spec = _standalone("m3gnet_mp")
    for name, width in (("other", 9), ("zonal_rbf", 3)):
        with pytest.raises(ValueError, match="zonal radial input"):
            check_recipe(dict(spec, radial_inputs=[dict(name=name, width=width)]))
    ff = _config("m3gnet_mp")
    ff.layers[2].setdefault("params", {})["max_l"] = 2
    with pytest.raises(ValueError, match="zonal_rbf SphericalBesselRBF"):
        build_model(ff.architecture, ff.layers, ff.build_params, verbose=0)


def test_geometry_layers(tmp_path, monkeypatch, capsys):
    from enerzyme.models.mp.recipe.__main__ import main

    path = tmp_path / "receiver.json"
    path.write_text(json.dumps(_standalone("mattersim")))
    monkeypatch.setattr("sys.argv", ["recipe", str(path), "--modelhub"])
    main()
    entry = yaml.safe_load(capsys.readouterr().out)["Modelhub"]["internal_FFs"]["FF01"]
    layers, params = entry["layers"], entry["build_params"]
    model = build("recipe", layers, params).double()
    assert torch.isfinite(forward(model, _batch("batch"), torch.float64)["Fa"]).all()
    with pytest.raises(ValueError, match="one expansion"):
        build("recipe", layers[:2] + layers[3:], params)
    layers[1]["params"]["max_l"] += 1
    with pytest.raises(ValueError, match="matching primary"):
        build("recipe", layers, params)
    layers[1]["params"]["max_l"] -= 1
    layers[2]["params"]["num_rbf"] += 1
    with pytest.raises(ValueError, match="incompatible width"):
        build("recipe", layers, params)


def test_secondary_radial_input_accepts_projected_filters():
    ff = _config("mattersim")
    layers = list(ff.layers)
    layers[2] = dict(name="FACTORadial", params=dict(
        scalar_dim=8, tensor_channels=[4, 4], num_radial=6, r_short=1.0,
    ))
    model = build("recipe", layers, ff.build_params).double()
    out = forward(model, _batch("batch"), torch.float64, train=True)
    assert out["recipe_gaussian"].shape == (len(out["idx_i_sr"]), 16)
    assert out["edge_envelope_weight"].shape == out["Dij_sr"].shape
    out["Fa"].square().sum().backward()
    assert model.pre_sequence[3].filters.scalar_filter.weight.grad.abs().max() > 0


def test_unused_triplet_inputs_are_not_evaluated(monkeypatch):
    from enerzyme.models.mp.recipe import geometry

    ff = _config("mattersim")
    spec = ff.build_params.recipe
    spec["schedule"] = ["init", "attention1"]
    spec["blocks"] = {name: spec["blocks"][name] for name in spec["schedule"]}
    model = build("recipe", ff.layers, ff.build_params).double()
    assert not model.requires.topology
    monkeypatch.setattr(geometry, "triplet_indices", lambda *args: pytest.fail("unused triplets"))
    assert torch.isfinite(forward(model, _batch("batch"), torch.float64)["Fa"]).all()


def test_affine_reduction_respects_other_uses():
    spec = _standalone("mattersim")
    init = spec["blocks"]["init"]
    for kind in ("sum_receiver", "sum_sender"):
        next(op for op in init["ops"] if op[0] == "pooled")[1] = kind
        assert affine_sums(check_recipe(spec)[1]["init"]) == {"centrality": kind}
    init["ops"].append(["again", "add", "bonds", "centrality"])
    init["returns"]["bond"] = "again"
    assert not affine_sums(check_recipe(spec)[1]["init"])


def test_compiled_affine_reduction_and_bias(monkeypatch):
    from torch._dynamo import config

    # Use the same guard policy as compiled_grad.compiled_coordinate_vjp.
    if hasattr(config, "skip_nnmodule_hook_guards"):
        monkeypatch.setattr(config, "skip_nnmodule_hook_guards", False)
    layer = torch.nn.Linear(3, 5).double()
    x = torch.randn(4, 3, dtype=torch.double, requires_grad=True)
    index = torch.tensor([0, 1, 0, 0])
    graphs = []

    def record(gm, inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(affine_scatter_sum, backend=record, fullgraph=True)
    expected = affine_scatter_sum(layer, x, index, 3)
    actual = compiled(layer, x, index, 3)
    torch.testing.assert_close(actual, expected)
    assert sum(n.target is torch.cat for n in graphs[0].graph.nodes) == 2
    for value in (actual, expected):
        assert torch.count_nonzero(value[2]) == 0
        (db,) = torch.autograd.grad(value.sum(), layer.bias)
        torch.testing.assert_close(db, torch.full_like(db, 4.0))
    empty = compiled(layer, x[:0], index[:0], 3)
    assert not empty.requires_grad and not torch.count_nonzero(empty)
    with layer.register_forward_hook(lambda _, args, out: out + 0.5):
        torch.testing.assert_close(compiled(layer, x, index, 3), affine_scatter_sum(layer, x, index, 3))


@pytest.mark.parametrize("architecture", ["recipe", "mattersim"])
def test_late_centrality_hook_on_compiled_force_training(architecture):
    from enerzyme.models.layers.compiled_grad import _requires_native_vjp

    if architecture == "recipe":
        ff = _config("mattersim")
        model = build("recipe", ff.layers, ff.build_params).double()
        layer = model.blocks[0].fn.op_centrality
    else:
        model = build("mattersim").double()
        layer = model.embed.centrality.linear
    compiled = torch.compile(model, backend="eager")
    batch = _batch("batch")
    target = torch.cos(batch["Ra"].detach())

    def check():
        expected = _evaluate(model, batch, target)
        gradients = {name: p.grad for name, p in model.named_parameters()}
        actual = _evaluate(compiled, batch, target)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close({name: p.grad for name, p in model.named_parameters()}, gradients)
        return actual["E"]

    assert not _requires_native_vjp(model)
    original = check()
    with layer.register_forward_hook(lambda _, args, out: 1.5 * out):
        assert _requires_native_vjp(model)
        assert not torch.allclose(check(), original)
    assert not _requires_native_vjp(model)
    torch.testing.assert_close(check(), original)


def _match(native, recipe):
    """Match all independent parameters, including both branches of each gate."""
    pairs = []
    for source, target in (
        (native.pre_sequence, recipe.pre_sequence),
        (native.post_sequence, recipe.post_sequence),
    ):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(key)) for key, p in source.named_parameters())
    aliases = {
        "edge_embed": "edge_embed.0",
        "centrality": "centrality.linear",
        "coeff": "atom_to_basis",
        "node_projection": "node_weight",
        "hidden": "ffn.0",
        "ffn": "ffn.2",
    }
    modules = [native.embed, *(native.blocks[i] for i in native.schedule)]
    for block, source in zip(recipe.recipe_plan["blocks"].values(), modules, strict=True):
        for name, path in block["parameters"].items():
            operation, key = name.split(".", 1)
            p = source.get_parameter(aliases.get(operation, operation) + "." + key)
            q = recipe.get_parameter(path)
            with torch.no_grad():
                q.copy_(p)
            pairs.append((p, q))
    assert len(pairs) == len(list(native.parameters()))
    assert set(native.parameters()) == {p for p, _ in pairs}
    assert set(recipe.parameters()) == {q for _, q in pairs}
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return request.param


@pytest.fixture(scope="module", params=["m3gnet", "mattersim"])
def models(request, device):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(63)
        name = request.param
        native = build(name).double().to(device)
        variants = []
        for optimize in (False, True):
            ff = _config(name)
            params = dict(ff.build_params, optimize=optimize)
            recipe = build_model(ff.architecture, ff.layers, params, verbose=0).double().to(device)
            variants.append((recipe, _match(native, recipe)))
        return native, variants


def _batch(case):
    if case == "images":
        # Two images of the same neighbor. One additional bond lies outside
        # the three-body cutoff, but still contributes to the radial message.
        return dict(
            Ra=torch.tensor([[0.0, 0, 0], [1.4, 0.3, 0], [0.0, 4.4, 0.1]], dtype=torch.double),
            Za=torch.tensor([1, 6, 8]),
            idx_i=torch.tensor([0, 1, 0, 1, 0, 2]),
            idx_j=torch.tensor([1, 0, 1, 0, 2, 0]),
            offsets=torch.tensor(
                [[0, 0, 0], [0, 0, 0], [-3, 0, 0], [3, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=torch.double
            ),
            batch_seg=torch.zeros(3, dtype=torch.long),
            N=[3],
        )
    sizes = {"batch": [6, 4], "pairs": [2, 2], "empty": [1]}[case]
    return make_batch(random_molecules(31, sizes))


def _evaluate(model, batch, target):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.float64, train=True)
    (out["E"].square().mean() + (out["Fa"] - target).square().mean()).backward()
    return {key: out[key].detach() for key in ("Ea", "E", "Fa")}


@pytest.mark.parametrize("case", ["batch", "images", "pairs", "empty"])
def test_material_recipe_parity(models, case, device):
    native, variants = models
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in _batch(case).items()}
    target = torch.cos(batch["Ra"].detach())
    expected = _evaluate(native, batch, target)
    assert (native.blocks[0].atom_to_basis.weight.grad is None) == (case in ("empty", "pairs"))
    for model, pairs in variants:
        actual = _evaluate(model, batch, target)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        for p, q in pairs:
            assert (p.grad is None) == (q.grad is None)
            if p.grad is not None:
                torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


def test_material_recipe_search(models, device):
    native, variants = models
    model = deepcopy(variants[1][0])
    plan = explain_layers(model)
    assert len(plan["projections"]) == (2 if native.architecture == "mattersim" else 1)
    assert len(plan["projections"][0]) == 6
    if native.architecture == "mattersim":
        assert "recipe_gaussian" in model.requires.fields
        assert plan["projection_fields"] == ("rbf", "recipe_gaussian")
        assert len(plan["projections"][1]) == 2
        assert all(plan["layers"][p]["basis"] == "recipe_gaussian" for p in plan["projections"][1])
        assert model.recipe_plan["blocks"]["init"]["affine_sums"] == {"centrality": "sum_receiver"}
        assert model.recipe_plan["blocks"]["attention1"]["rewrites"] == [
            "sparse_head_dot score",
            "sparse_weighted_sum pooled",
        ]
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in _batch("images").items()}
    expected = _evaluate(model, batch, batch["Ra"])
    gradients = {name: p.grad for name, p in model.named_parameters()}
    for policy in (None, FusionPolicy()):
        compile_layers(model, policy=policy)
        with trace_fusions() as events:
            actual = _evaluate(model, batch, batch["Ra"])
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close({name: p.grad for name, p in model.named_parameters()}, gradients)
    # Exercise borrowed FX code with all groups enabled, including the second basis.
    winner = next(e for e in events if "radial_projection" in e["workload"]["operations"])
    profile = dict(
        format=FORMAT,
        records=[dict(winner, verified=True, plain_ms=[2] * 3, candidate_ms=[1] * 3, first_ms=1)],
    )
    compile_layers(model, policy=FusionPolicy(profile))
    with trace_fusions() as events:
        actual = _evaluate(model, batch, batch["Ra"])
    assert [e["workload"] for e in events if e["selected"]] == [winner["workload"]]
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close({name: p.grad for name, p in model.named_parameters()}, gradients)


@pytest.mark.parametrize("name", ["m3gnet_mp", "mattersim_v1_1m", "mattersim_v1_5m"])
def test_released_material_graphs(name):
    from scripts.audits.contacts.audit_public_variants import build as released
    from enerzyme.models.mp.recipe import analyze_symmetry, explain_continuity, require_gradient_consistency, require_symmetry

    native = released(name).double()
    bound = released(name, bound=True).double()
    bound.load_state_dict(native.state_dict(), strict=True)
    ff = _config(name)
    recipe = build_model(ff.architecture, ff.layers, ff.build_params, verbose=0).double()
    pairs = _match(native, recipe)
    for model in (native, bound, recipe):
        assert explain_continuity(model)["status"] == "guarded"
        contract = analyze_symmetry(model)
        require_symmetry(contract, "E(3)", "permutation")
        require_gradient_consistency(contract)
    for case in ("images", "empty"):
        batch = _batch(case)
        target = torch.cos(batch["Ra"].detach())
        ref = _evaluate(native, batch, target)
        for model in (bound, recipe):
            actual = _evaluate(model, batch, target)
            torch.testing.assert_close(actual, ref, atol=1e-10, rtol=1e-10)
        for p, q in pairs:
            torch.testing.assert_close(p.grad, q.grad, atol=1e-10, rtol=1e-10)
