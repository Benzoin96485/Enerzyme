"""Independent exports, borrowed parameters and derivatives at several nonuniform boundaries."""

import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe
from ..helpers.recipe_line import CONFIG, binding_pair, check_values, images, schema
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline
from ..compiler.test_recipe_algebra import profile


def _export(bound, configure=None):
    name = bound.block_recipe["preset"]
    spec = json.loads(json.dumps(bound.block_recipe["template"]))
    check_recipe(spec)
    schema(name)[0].validate(spec)
    layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    params.update(recipe=spec, dim_embedding=spec["channels"], num_rbf=spec["num_rbf"], cutoff_sr=spec["cutoff"])
    if configure:
        configure({layer["name"]: layer for layer in layers})
    return build("recipe", layers, params).double()


def _paired(native, bound):
    assert all(isinstance(b.fn, torch.fx.GraphModule) and not b.fn.state_dict() for b in bound.blocks)
    bound.load_state_dict(native.state_dict(), strict=True, assign=True)
    return list(zip(native.parameters(), bound.parameters(), strict=True))


def _verify(native, variants, batch, evaluate):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(38)
        expected = evaluate(native, batch)
        for model, pairs in variants:
            torch.random.default_generator.manual_seed(38)
            actual = evaluate(model, batch)
            torch.testing.assert_close(actual, expected, atol=1.e-9, rtol=1.e-9)
            torch.testing.assert_close([q.grad for _, q in pairs], [p.grad for p, _ in pairs],
                                       atol=1.e-9, rtol=1.e-9)


@pytest.mark.parametrize("mode,smoothing", [("l1", 0.), ("l2", 0.), ("l2", .07)])
def test_alphanet_temporal_state(mode, smoothing):
    from ..recipe_models.test_recipe_alphanet import _batch, _evaluate, _gradients, _match

    native, bound = binding_pair(
        "alphanet", build_params=dict(dim_embedding=12, num_rbf=5), num_layers=2, head=2,
        main_chi1=4, mp_chi1=3, chi2=2, hidden_channels_chi=10, reduce_mode="mean",
        has_norm_before_flag=False, has_norm_after_flag=True, fte_scalarization=mode, eps=1.e-5,
        projection_smoothing=smoothing,
    )
    assert bound._force_training_backends == {("cuda", torch.float32): "aot_eager"}
    borrowed = _paired(native, bound)
    recipe = _export(bound)
    assert recipe.is_parity == (mode == "l2")
    assert recipe.blocks[0].fn.op_pair.projection_smoothing == smoothing
    pairs = _match(native, recipe)
    for isolated in (False, True):
        batch = _batch("cpu", isolated)
        _verify(native, [(bound, borrowed)], batch, _evaluate)
        expected = _evaluate(native, batch)
        torch.testing.assert_close(_evaluate(recipe, batch), expected, atol=1.e-9, rtol=1.e-9)
        torch.testing.assert_close(*_gradients(native, recipe, pairs), atol=1.e-9, rtol=1.e-9)
    assert native.blocks[-1].message.scale2.weight.grad is None


def _geodite_parameters(native, bound, recipe):
    pairs = []

    def copy(a, b):
        b.load_state_dict(a.state_dict(), strict=True)
        pairs.extend((p, b.get_parameter(k)) for k, p in a.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    for label, path in bound.block_recipe["embedding_bindings"].items():
        copy(native.embed.get_submodule(path), getattr(recipe.blocks[0].fn, "op_" + label))
    for block, paths, other in zip(native.blocks, bound.block_recipe["bindings"].values(), recipe.blocks, strict=True):
        for label, path in paths.items():
            if path != "message":  # Functional attention and dropout have no trainable state.
                copy(block.get_submodule(path), getattr(other.fn, "op_" + label))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@pytest.mark.parametrize("degree, updates, dropout", [
    (1, True, 1.), (2, "linw_mlpa_ln", 0.2), (3, "norej_linwa_mlp_postln_gatedt", 0.), (4, False, 0.),
])
def test_geodite_edge_programs(degree, updates, dropout):
    from ..recipe_models.test_recipe_geodite import _evaluate

    native, bound = binding_pair(
        "geodite", build_params=dict(dim_embedding=12, num_rbf=7), num_layers=3, num_heads=3,
        edge_updates=updates, lmax=degree, evec_dim=6 if degree == 3 else None, emlp_dim=9,
        edge_norm="layer", epsilon=2.e-5, attn_dropout=dropout,
    )
    pairs = _paired(native, bound)
    recipe = _export(bound)
    variants = [(bound, pairs), (recipe, _geodite_parameters(native, bound, recipe))]
    for batch in (images(), make_batch(random_molecules(7, [1]))):
        _verify(native, variants, batch, _evaluate)


@pytest.mark.parametrize("rank, depth", [(0, 1), (2, 3), (3, 2)])
def test_camp_rank_paths(rank, depth):
    from ..recipe_models.test_recipe_camp import _batch, _evaluate, _match

    native, bound = binding_pair(
        "camp", build_params=dict(dim_embedding=4, max_Za=8), preset="custom", max_v=rank, num_layers=depth,
        max_chebyshev_degree=3, atomic_numbers=[1, 6, 7, 8], avg_num_neighbors=3.5,
    )
    pairs = _paired(native, bound)

    def configure(layers):
        layers["CAMPRadial"]["params"]["path_counts"] = [b.radial_width // 4 for b in native.blocks]

    recipe = _export(bound, configure)
    variants = [(bound, pairs), (recipe, _match(native, recipe))]
    for case in ("asymmetric", "isolated"):
        _verify(native, variants, _batch(case, "cpu"), _evaluate)


@pytest.mark.parametrize("channels, transport", [([4], False), ([8, 4], True), ([5, 4, 3, 2, 2, 1], True)])
def test_facto_degree_and_isolated_features(channels, transport):
    from ..recipe_models.test_recipe_facto import _evaluate, _match

    native, bound = binding_pair(
        "facto", preset="custom", num_blocks=3, tensor_channels=channels, tensor_transport=transport,
        residual_scale=0.2, rms_epsilon=3.e-6,
    )
    pairs = _paired(native, bound)

    def configure(layers):
        layers["FACTORadial"]["params"]["tensor_channels"] = channels

    recipe = _export(bound, configure)
    variants = [(bound, pairs), (recipe, _match(native, recipe))]
    for batch in (images(), make_batch(random_molecules(7, [1]))):
        _verify(native, variants, batch, _evaluate)


def _sites(model, data):
    model.zero_grad(set_to_none=True)
    result = forward(model, data, torch.double, train=True)
    (result["E"].sum() + .01 * result["Fa"].square().sum()).backward()
    return {k: result[k].detach() for k in ("E", "Fa", "Qa", "charge_feature", "site_offset", "atom_vector_feature")}


@pytest.mark.parametrize("cutoffs, routed, hidden, chunk", [
    ((6., 4.), True, [20, 16], 0), ((6., 6.), False, [], 0), ((4., 6., 5.), True, [9], 0),
    ((6., 4.), True, [20, 16], 2),
])
def test_penne_moving_sites(cutoffs, routed, hidden, chunk):
    from ..models.test_penne import _inputs

    native, bound = binding_pair(
        "penne", build_params=dict(dim_embedding=12, vector_channels=3, num_sites=2, num_rbf=5),
        layer_cutoffs=cutoffs, route_experts=routed, message_hidden=hidden, dim_interaction=8, chunk_size=chunk,
    )
    pairs = _paired(native, bound)

    def configure(layers):
        layers["PENNeRadial"]["params"]["layer_cutoffs"] = list(cutoffs)
        layers["VirtualSiteReadout"]["params"]["readout_hidden"] = [256, 128]

    recipe = _export(bound, configure)
    recipe.pre_sequence.load_state_dict(native.pre_sequence.state_dict(), strict=True)
    recipe.post_sequence.load_state_dict(native.post_sequence.state_dict(), strict=True)
    matched = list(zip(native.pre_sequence.parameters(), recipe.pre_sequence.parameters(), strict=True))
    matched.extend(zip(native.post_sequence.parameters(), recipe.post_sequence.parameters(), strict=True))
    for block, other, paths in zip(native.blocks, recipe.blocks[1:], bound.block_recipe["bindings"].values(), strict=True):
        for label, path in paths.items():
            if path == "modes":
                continue
            source, target = block.get_submodule(path), getattr(other.fn, "op_" + label)
            target.load_state_dict(source.state_dict(), strict=True)
            matched.extend(zip(source.parameters(), target.parameters(), strict=True))
    assert {p for p, _ in matched} == set(native.parameters())
    assert {q for _, q in matched} == set(recipe.parameters())
    calls = []
    with bound.blocks[0].fn.register_forward_hook(lambda *_: calls.append(1)):
        _verify(native, [(bound, pairs), (recipe, matched)], _inputs(), _sites)
    assert len(calls) == int(not chunk)
    empty = _inputs()
    empty.update(idx_i=empty["idx_i"][:0], idx_j=empty["idx_j"][:0])
    _verify(native, [(bound, pairs), (recipe, matched)], empty, _sites)


@pytest.mark.parametrize("routed", [False, True])
def test_penne_tiled_fullgraph(routed):
    from ..models.test_penne import _inputs

    # Twelve edges span two tiles. A shorter radius in block two leaves just one.
    native, bound = binding_pair(
        "penne", build_params=dict(dim_embedding=8, num_rbf=4, vector_channels=3),
        layer_cutoffs=[6., 4.], message_hidden=[7], route_experts=routed, chunk_size=8,
    )
    try:
        torch.compiler.reset()
        check_values(native, [(bound, _paired(native, bound))], _inputs(), compiled=True)
    finally:
        torch.compiler.reset()


def _small(name):
    if name == "camp":
        return binding_pair(name, build_params=dict(dim_embedding=4), preset="custom", max_v=3, num_layers=2)
    if name == "facto":
        return binding_pair(name, preset="custom", num_blocks=3, tensor_transport=True)
    if name == "alphanet":
        return binding_pair(name, build_params=dict(dim_embedding=12, num_rbf=5), num_layers=2, head=2,
                            main_chi1=4, mp_chi1=3, chi2=2, hidden_channels_chi=10, has_dropout_flag=False)
    if name == "geodite":
        return binding_pair(name, build_params=dict(dim_embedding=12, num_rbf=7), num_layers=2,
                            num_heads=3, attn_dropout=0.)
    return binding_pair(name, build_params=dict(dim_embedding=8, num_rbf=4, vector_channels=3),
                        layer_cutoffs=[6., 4.], message_hidden=[7])


@pytest.mark.parametrize("name, path", [
    ("alphanet", "message"), ("camp", "atomic"), ("facto", "attention"),
    ("geodite", "message"), ("penne", "experts.0"),
])
def test_borrowed_hook_and_fullgraph(name, path):
    from ..models.test_penne import _inputs

    native, bound = _small(name)
    batch = _inputs() if name == "penne" else make_batch(random_molecules(12, [5, 3]))
    pairs = _paired(native, bound)
    with torch.no_grad():
        next(native.blocks[0].parameters()).add_(.002)
    bound.load_state_dict(native.state_dict(), strict=True)
    block = bound.blocks[0]
    seen = []
    with block.fn.register_forward_hook(lambda *_: seen.append("recipe")):
        with block.get_submodule(path).register_forward_hook(lambda *_: seen.append("native")):
            forward(bound, batch, torch.double, train=True)
        forward(bound, batch, torch.double, train=True)
    assert seen == ["native", "recipe"]
    try:
        torch.compiler.reset()
        check_values(native, [(bound, pairs)], batch, compiled=True)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("name, kind", [
    ("camp", "dyad_sum"), ("geodite", "transport_sum"), ("alphanet", "scaled_transport_sum"),
])
def test_preset_schedule_replay(name, kind):
    from ..helpers.recipe_line import evaluate

    native, bound = _small(name)
    pairs = _paired(native, bound)
    batch = make_batch(random_molecules(28, [5, 3]))
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    with trace_fusions() as rows:
        _verify(native, [(bound, pairs)], batch, evaluate)
    event = next(row for row in rows if kind in row["workload"].get("operations", ()))
    compile_layers(bound, policy=FusionPolicy(profile(event)))
    with trace_fusions() as rows:
        _verify(native, [(bound, pairs)], batch, evaluate)
    assert any(row["selected"] and row["workload"] == event["workload"] for row in rows)


def test_penne_incidence_replay_and_charge_conservation():
    from ..models.test_penne import _inputs
    from enerzyme.models.mp.recipe import explain_rewrites

    native, bound = _small("penne")
    assert bound._force_training_backends == {("cuda", torch.float32): "aot_eager"}
    pairs = _paired(native, bound)
    batch = _inputs()
    assert not explain_rewrites(bound)["candidates"]
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    with trace_fusions() as rows:
        _verify(native, [(bound, pairs)], batch, _sites)
    event = next(r for r in rows if r["workload"].get("operations") == ["incidence_sum"] * 2)
    compile_layers(bound, policy=FusionPolicy(profile(event)))
    with trace_fusions() as rows:
        _verify(native, [(bound, pairs)], batch, _sites)
    assert any(row["selected"] and row["workload"] == event["workload"] for row in rows)
    for keep in (batch["idx_i"] < batch["idx_j"], batch["idx_i"] < 0):
        data = dict(batch, idx_i=batch["idx_i"][keep], idx_j=batch["idx_j"][keep])
        charge = _sites(bound, data)["charge_feature"]
        for molecule, total in enumerate(data["Q"]):
            torch.testing.assert_close(charge[data["batch_seg"] == molecule].sum(), total.to(charge))


def test_incidence_rewrite_requires_private_sums_of_the_same_edge_field():
    from enerzyme.models.mp.recipe import explain_rewrites
    from enerzyme.models.mp.recipe.lower import _incidence_sum

    _, bound = _small("penne")
    template = bound.block_recipe["template"]
    for body in list(template["blocks"].values())[1:]:
        terms = {op[0]: op for op in body["ops"] if isinstance(op[0], str)}
        terms["outgoing"][2] = "rho"
    assert not explain_rewrites(bound, algebra=True)["candidates"]
    for body in list(template["blocks"].values())[1:]:
        terms = {op[0]: op for op in body["ops"] if isinstance(op[0], str)}
        terms["outgoing"][2] = "transfer"
        terms["next_q"][2] = "incoming"
    assert not explain_rewrites(bound, algebra=True)["candidates"]

    values = torch.randn(5, 3, dtype=torch.double, requires_grad=True)
    i, j = torch.tensor([0, 0, 1, 2, 1]), torch.tensor([2, 2, 0, 2, 3])
    delta = _incidence_sum(values, i, j, 5)
    assert delta.shape == (5, 3)
    torch.testing.assert_close(delta.sum(0), torch.zeros_like(delta[0]))
    torch.testing.assert_close(delta, -_incidence_sum(values, j, i, 5))
    assert torch.autograd.gradgradcheck(lambda x: _incidence_sum(x, i, j, 5).square().sum(), values)
    assert not _incidence_sum(values[:0], i[:0], j[:0], 5).requires_grad
