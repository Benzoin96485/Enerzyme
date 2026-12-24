"""RepFlow binding, custom angle updates and independently executable exports."""

from copy import deepcopy
import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites
from ..helpers.recipe_line import CONFIG, binding_pair, check_values, evaluate, images, schema
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline


def _pair(**options):
    params = dict(nlayers=3, e_dim=8, a_dim=6, axis_neuron=4)
    params.update(options)
    return binding_pair("dpa3", build_params=dict(dim_embedding=12), **params)


def _export(native, bound, options):
    info = bound.block_recipe
    spec = json.loads(json.dumps(info["template"]))
    schema("dpa3")[0].validate(spec)
    check_recipe(spec)
    layers, params = recipe_pipeline(CONFIG / "recipe_dpa3.yaml")
    params.update(recipe=spec, dim_embedding=native.n_dim, num_rbf=native.num_rbf, cutoff_sr=spec["cutoff"])
    layer = next(layer for layer in layers if layer["name"] == "DPA3Radial")
    layer["params"] = dict(e_dim=native.e_dim, **{
        k: v for k, v in options.items() if k in native.pre_sequence[native._direct_inputs["rbf"]].defaults
    })
    model = build("recipe", layers, params).double()
    pairs = []

    def copy(left, right):
        if isinstance(left, torch.nn.Parameter):
            with torch.no_grad():
                right.weight.copy_(left)
            pairs.append((left, right.weight))
        else:
            right.load_state_dict(left.state_dict(), strict=True)
            pairs.extend((p, right.get_parameter(k)) for k, p in left.named_parameters())

    copy(native.pre_sequence, model.pre_sequence)
    copy(native.post_sequence, model.post_sequence)
    if native.embed.update_angle:
        copy(native.embed.angle_embed, model.blocks[0].fn.op_angle_embed)
    for block, other, paths in zip(native.blocks, model.blocks[1:], info["bindings"].values(), strict=True):
        for key, path in paths.items():
            target = getattr(other.fn, "op_" + key)
            if "_residual." in path:
                copy(block.get_parameter(path), target)
            else:
                copy(block.get_submodule(path), target)
    assert {q for _, q in pairs} == set(model.parameters())
    # The preset allocates unused residual weights for res_avg and res_incr.
    unused = set(native.parameters()) - {p for p, _ in pairs}
    assert all("_residual." in k for k, p in native.named_parameters() if p in unused)
    return model, pairs


def _native_pairs(native, bound):
    return bound, list(zip(native.parameters(), bound.parameters(), strict=True))


@pytest.mark.parametrize("options", [
    {},
    dict(nlayers=1, axis_neuron=8, activation="tanh"),
    dict(n_multi_edge_message=3, update_residual_init="norm", update_residual=0.18, activation="silut:2.5"),
    dict(sequential_update=True, smooth_edge_update=False, a_compress_rate=2, a_dim=8),
    dict(a_compress_rate=1, a_compress_use_split=True, update_style="res_incr", activation="ssp"),
    dict(update_style="res_avg", dynamic_normalize=True, sel_reduce_factor=3.0, activation="relu"),
    dict(update_angle=False, update_style="res_avg", activation="abs", n_multi_edge_message=2),
    dict(activation="sigmoid", edge_init_use_dist=True, fix_stat_std=0.32, env_protection=0.1, switch="exponential"),
    dict(activation="silut", a_rcut=2.6, a_rcut_smth=2.2, smooth_edge_update=False),
])
def test_custom_updates_and_export(options):
    native, bound = _pair(**options)
    assert all(isinstance(b.fn, torch.fx.GraphModule) and not b.fn.state_dict() for b in bound.blocks)
    independent = _export(native, bound, options)
    variants = [_native_pairs(native, bound), independent]
    data = make_batch(random_molecules(119, [5, 2, 1], density=0.05))
    check_values(native, variants, data)
    if not options:
        assert native.blocks[0].module.angle_self.weight.grad.norm() > 0
    check_values(native, variants, images())


@pytest.mark.parametrize("options", [{}, dict(sequential_update=True, a_compress_rate=1), dict(update_angle=False)])
def test_all_ports_fullgraph_hooks_and_empty_edges(options):
    native, bound = _pair(**options)
    with torch.no_grad():
        native.blocks[0].module.node_residual[0].fill_(0.63)
    bound.load_state_dict(deepcopy(native.state_dict()), strict=True, assign=True)
    variants = [_native_pairs(native, bound)]
    batch = make_batch(random_molecules(20, [5, 3, 1]))
    check_values(native, variants, batch, compiled=True)
    observed = []
    with bound.blocks[0].module.register_forward_hook(lambda *_: observed.append(True)):
        check_values(native, variants, batch)
    assert len(observed) == 2
    for distance in (4.0, 4.25, 6.5):
        pair = make_batch(random_molecules(65, [2]))
        pair["Ra"] = pair["Ra"].new_tensor([[0, 0, 0], [distance, 0, 0]])
        check_values(native, variants, pair)


def test_triplet_layout_and_measured_rewrite():
    native, bound = _pair(e_rcut=4.5, e_rcut_smth=3.8, a_rcut=2.0, a_rcut_smth=1.6)
    base = make_batch(random_molecules(100, [5, 2], density=0.05))
    expected = evaluate(native, base)
    report = explain_rewrites(bound, algebra=True)
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    assert bound.layer_plan.recipe_search.describe() == report
    with trace_fusions() as events:
        evaluate(bound, base)
    choice = next(r for r in events if "triplet_projection" in r["workload"].get("operations", ()))
    i, j = base["idx_i"], base["idx_j"]
    dist = (base["Ra"][i] - base["Ra"][j]).norm(dim=-1)
    counts = i[dist < 2.0].bincount()
    layout = [int((dist < 4.5).sum()), int(counts.square().sum())]
    assert choice["workload"]["layout"] == [layout] * 3
    record = dict(choice, verified=True, plain_ms=[3.] * 3, candidate_ms=[1.] * 3, first_ms=1.)
    compile_layers(bound, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as events:
        result = evaluate(bound, base)
    assert any(r["selected"] and r["workload"] == choice["workload"] for r in events)
    torch.testing.assert_close(result, expected, atol=1.e-10, rtol=1.e-10)
    torch.testing.assert_close([p.grad for p in bound.parameters()], [p.grad for p in native.parameters()],
                               atol=1.e-9, rtol=1.e-9)


@pytest.mark.parametrize("line,reason", [
    (["bad", "silut", "x", 0], "positive threshold"),
    (["bad", "abs", "h"], "scalar features"),
    (["bad", "channel_scale", "gate", {"std": -0.1}], "positive normal std"),
    (["bad", "where_lt", "gate", "bond", "x", 0.1], "matching scalar fields"),
])
def test_reject_bad_operands(line, reason):
    _, spec = schema("dpa3")
    spec["blocks"]["layer0"]["ops"].append(line)
    with pytest.raises(ValueError, match=reason):
        check_recipe(spec)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_triplet_projection_gradgrad_and_hook_fallback(empty, bias):
    from enerzyme.models.mp.nn.gather_projection import triplet_projection

    incoming = torch.tensor([1, 2, 2, 1, 0])
    outgoing = torch.tensor([1, 1, 0, 2, 0])
    if empty:
        incoming, outgoing = incoming[:0], outgoing[:0]
    center, edge, local = [
        torch.randn(shape, dtype=torch.double, requires_grad=True)
        for shape in ((3, 4), (3, 3), (len(incoming), 2))
    ]
    layer = torch.nn.Linear(12, 5, bias=bias, dtype=torch.double)
    columns, rows = (local, center, edge, edge), (None, outgoing, incoming, outgoing)
    target = torch.cat([local, center[outgoing], edge[incoming], edge[outgoing]], -1)

    def derivatives(value):
        fields = (center, edge, local, *layer.parameters())
        grad = torch.autograd.grad(value.sin().sum(), fields, create_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in grad), fields)
        return value, grad, second

    torch.testing.assert_close(derivatives(triplet_projection(layer, columns, rows)), derivatives(layer(target)),
                               atol=1.e-12, rtol=1.e-12)
    calls = []
    with layer.register_forward_pre_hook(lambda _, args: calls.append(args[0])):
        triplet_projection(layer, columns, rows)
    torch.testing.assert_close(calls, [target])


def test_threshold_equality_and_unused_branch_gradient():
    from enerzyme.models.mp.recipe import build_recipe

    spec = dict(schema=2, channels=2, num_rbf=1, cutoff=4., vectors=False, edge_convention="receiver_i",
                blocks={"step": dict(ops=[
                    [["gate", "tail"], "split_widths", "x", [1, 1]],
                    ["negative", "scale", "x", -1.0],
                    ["result", "where_lt", "gate", "negative", "x", 0.],
                ], returns={"x": "result"})}, schedule=["step"])
    model = build_recipe(spec)
    x = torch.tensor([[-1., 4.], [0., 3.], [1., -3.]], requires_grad=True)
    nodes = torch.empty(0, dtype=torch.long)
    result = model(dict(atom_embedding=x, rbf=x.new_empty(0, 1), idx_i_sr=nodes, idx_j_sr=nodes))["atom_feature"]
    signs = x.new_tensor([-1., 1., 1.])[:, None]
    torch.testing.assert_close(result, x * signs)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), x)[0], signs.expand_as(x))
