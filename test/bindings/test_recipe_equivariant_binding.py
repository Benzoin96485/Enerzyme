"""Native Equiformer and EquFlashV2 weights, exported flat irrep programs and replay."""

from copy import deepcopy
import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites
from enerzyme.models.presets import default_params
from ..helpers.recipe_basis import assert_basis_search
from ..helpers.recipe_line import CONFIG, binding_pair, evaluate, images, schema
from enerzyme.diagnostics.harness import build, recipe_pipeline
from ..recipe_models.test_recipe_equflashv2 import _batch

NAMES = ("equiformer", "equflashv2")


def _pair(name, **options):
    params = dict(e3nn_codegen="fx")
    if options:
        params.update(num_rbf=7)
        if name == "equflashv2":
            params.update(dim_embedding=8)
    native, bound = binding_pair(name, build_params=params, **options)
    # Make stale parameter references visible after strict assign=True loading.
    with torch.no_grad():
        layer = native.blocks[0]
        projection = layer.interaction.conv.radial.net[0] if name == "equflashv2" else layer.radial_projection()
        projection.weight.mul_(1.2)
    bound.load_state_dict(deepcopy(native.state_dict()), strict=True, assign=True)
    assert all(isinstance(b.fn, torch.fx.GraphModule) and not b.fn.state_dict() for b in bound.blocks)
    return native, bound


@torch.no_grad()
def _match(native, recipe, info):
    mapped = {}

    def parameter(p, q):
        assert p.requires_grad == q.requires_grad
        q.copy_(p.view_as(q))
        mapped[p] = q

    def copy(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        mapped.update((p, dst.get_parameter(name)) for name, p in src.named_parameters())

    def transfer(src, fn, bindings):
        for name, path in bindings.items():
            if name == "offset":
                parameter(src.get_parameter(path), fn.op_weights.bias)
            elif name == "score":
                parameter(src.get_parameter(path), fn.op_score.weight)
            elif name == "conv":
                parameter(src.get_parameter(path), fn.op_conv.denominator)
            elif ".products." in path:
                parameter(src.get_submodule(path).weight, fn.get_submodule("op_" + name + "_coeff").weight)
            else:
                m = src.get_submodule(path)
                dst = fn.get_submodule("op_" + name)
                if name == "weights" and "offset" in bindings:
                    parameter(m.weight, dst.weight)
                elif name == "fctp_1":
                    copy(m.tp, dst.tp)
                    copy(m.bias, dst.bias)
                elif list(m.parameters()):
                    copy(m, dst)
                else:
                    assert not list(dst.parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    blocks = list(recipe.blocks)
    if "embedding_program" in info:
        transfer(native.embed, blocks.pop(0).fn, info["embedding_bindings"])
        transfer(native.head, blocks[-1].fn, info["head_bindings"])
    for block, dst, paths in zip(native.blocks, blocks, info["bindings"].values(), strict=True):
        transfer(block, dst.fn, paths)
    assert set(mapped) == set(native.parameters())
    assert set(mapped.values()) == set(recipe.parameters())
    return list(mapped.items())


def _check(native, bound, batch, *, compiled=False, export=None):
    variants = [(bound, list(zip(native.parameters(), bound.parameters(), strict=True)))]
    if export is not None:
        variants.append(export)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(914)
        expected = evaluate(native, batch)
        for model, pairs in variants:
            torch.random.default_generator.manual_seed(914)
            actual = evaluate(model, batch, compiled=compiled)
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad.view_as(p), p.grad, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize(
    "name,options",
    [
        ("equiformer", {}),
        (
            "equiformer",
            dict(num_layers=1, fc_neurons=[12], nonlinear_message=False, alpha_drop=0.1, rescale_degree=True),
        ),
        (
            "equiformer",
            dict(
                num_heads=3,
                irreps_head="5x0e+2x1e",
                irreps_pre_attn="8x0e+3x1e",
                irreps_mlp_mid="9x0e+2x1e",
                fc_neurons=[],
                avg_degree=3.5,
                rescale_degree=True,
            ),
        ),
        ("equiformer", dict(irreps_head="8x0e", irreps_mlp_mid="5x0e", irreps_pre_attn="3x0e", irreps_sh="1x0e")),
        ("equiformer", dict(irreps_feature="6x0e+4x1e", num_layers=1, proj_drop=0.2, out_drop=0.1)),
        ("equiformer", dict(proj_drop=0.1, alpha_drop=0.05, out_drop=0.15)),
        ("equiformer", dict(drop_path_rate=0.4, alpha_drop=0.1, proj_drop=0.15)),
        ("equflashv2", {}),
        (
            "equflashv2",
            dict(
                num_layers=3,
                lmax=1,
                nonlinear_kwargs={"copy_major": True},
                ff_nonlinear_kwargs={"copy_major": True},
                train_denominator=True,
                denominator=2.5,
                sc_type="linear",
                ff_sc_type="linear",
                radial_hidden=[11],
            ),
        ),
        (
            "equflashv2",
            dict(num_layers=1, lmax=0, radial_hidden=[], feedforward_type="identity", after_nonlinear="identity"),
        ),
        ("equflashv2", dict(nonlinear_type="gate", ff_nonlinear_type="gate", is_parity=False)),
        ("equflashv2", dict(nonlinear_type="symmetric_contraction", ff_nonlinear_type="symmetric_contraction")),
        ("equflashv2", dict(interaction_type="nequip", sc_type="linear", normalize_sph=False)),
        ("equflashv2", dict(irreps_manual=["8x0e", "8x0e+8x2e", "8x0e+8x1o"], nonlinear_scale=2.0)),
    ],
)
def test_dynamic_irreps_export(name, options):
    native, bound = _pair(name, **options)
    info = json.loads(json.dumps(bound.block_recipe))
    spec = info["template"]
    schema(name)[0].validate(spec)
    check_recipe(spec)
    layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    params.update(dim_embedding=spec["channels"], num_rbf=spec["num_rbf"], recipe=spec)
    recipe = build("recipe", layers, params).double()
    assert native.feature_spec == recipe.feature_spec
    pairs = _match(native, recipe, info)
    for data in (images(), _batch("asymmetric", "cpu"), _batch("isolated", "cpu")):
        _check(native, compile_layers(bound), data, export=(compile_layers(recipe), pairs))


@pytest.mark.parametrize("layout", ["8x0e", "8x0e+4x1o"])
def test_embedding_layout_can_differ_from_head(layout):
    params, layers = default_params("equiformer")
    for layer in layers:
        if layer["name"] in ("EquiformerNodeEmbedding", "Core"):
            layer["params"]["irreps_node_embedding"] = layout
        if layer["name"] == "Core":
            layer["params"].update(irreps_sh="1x0e+1x1o", irreps_head="4x0e+2x1o", irreps_mlp_mid=layout)
    native = build("equiformer", layers, params).double()
    bound = build("equiformer", layers, dict(params, block_backend="recipe")).double()
    bound.load_state_dict(native.state_dict(), strict=True)
    info = bound.block_recipe
    spec = info["template"]
    for layer in layers:
        if layer["name"] == "Core":
            layer["params"] = {}
    recipe = build("recipe", layers, dict(params, dim_embedding=spec["channels"], recipe=spec)).double()
    pairs = _match(native, recipe, info)
    calls = []
    with bound.blocks[0].fn.register_forward_hook(lambda *_: calls.append("bound")):
        _check(native, bound, _batch("batch", "cpu"), export=(recipe, pairs))
    assert calls == ["bound"]


@pytest.mark.parametrize("gate", ["bilinear_gate", "symmetric_contraction"])
def test_channel_trial_on_dynamic_and_shared_node_weights(gate):
    native, bound = _pair("equflashv2", num_layers=2, lmax=1, nonlinear_type=gate, ff_nonlinear_type=gate)
    batch = _batch("batch", "cpu")
    policy = FusionPolicy(algebra=True, max_variants=1)
    compile_layers(bound, policy=policy)
    with trace_fusions() as events:
        evaluate(bound, batch)
    row, = (r for r in events if r["workload"].get("operations") == ["channel_products"])
    policy._trial = row["workload"]
    with trace_fusions() as trial:
        _check(native, bound, batch)
    site, = (r for r in trial if r["workload"] == row["workload"])
    assert site["selected"] and site["backend_workspace_bytes"] > 0


@pytest.mark.parametrize("name", NAMES)
def test_equivariant_replay_and_hooks(name):
    native, bound = _pair(name)
    batch = _batch("batch", "cpu")
    # Keep individual reduction sites reachable alongside the grouped
    # attention, radial and multi-output projection schedules.
    search = dict(algebra=True, max_variants=32, search_strategy="coverage")
    compile_layers(bound, policy=FusionPolicy(**search))
    lowered = bound.layer_plan.recipe_search.describe()
    if name == "equflashv2":
        # CPU schedules are added after the source rewrite inspection.
        assert lowered["candidates"].pop(0)["operations"] == ["bmm_channel_products"]
        grouped = lowered["candidates"].pop(0)
        assert grouped["operations"] == ["grouped_channel_products"]
        assert any(".channel_product" in site for site in grouped["sites"])
        assert any(".product_sum" in site for site in grouped["sites"])
    assert_basis_search(lowered, explain_rewrites(bound, **search), range(3) if name == "equiformer" else (),
                        limit=search["max_variants"])
    with trace_fusions() as events:
        evaluate(bound, batch)
    operation = "irreps_weighted_sum" if name == "equiformer" else "scalar_tp_sum"
    candidates = [[operation]]
    if name == "equiformer":
        candidates.append([operation, "radial_projection"])
    else:
        candidates.extend([["bmm_channel_products"], ["grouped_channel_products"]])
    for expected in candidates:
        row = next(r for r in events if sorted(r["workload"].get("operations", [])) == sorted(expected))
        record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
        compile_layers(bound, policy=FusionPolicy(dict(format=FORMAT, records=[record], **search)))
        with trace_fusions() as replay:
            _check(native, bound, batch)
        assert any(r["selected"] and r["workload"] == row["workload"] for r in replay)
    compile_layers(bound, enabled=False)
    stages = [(bound.blocks[0], "module.ga" if name == "equiformer" else "interaction.conv")]
    if name == "equiformer":
        stages.append((bound.embed, "degree"))
    for stage, path in stages:
        called = []
        with stage.fn.register_forward_hook(lambda *_: called.append("graph")):
            with stage.get_submodule(path).register_forward_hook(lambda *_: called.append("native")):
                _check(native, bound, batch)
            _check(native, bound, batch)
        assert called == ["native", "graph"]


@pytest.mark.parametrize("name", NAMES)
def test_equivariant_force_graph(name):
    native, bound = _pair(name)
    torch.compiler.reset()
    try:
        _check(native, bound, _batch("asymmetric", "cpu"), compiled=True)
    finally:
        torch.compiler.reset()


def test_irreps_degree_scale_rejects_per_component_gates():
    _, bound = _pair("equiformer", rescale_degree=True)
    spec = bound.block_recipe["template"]
    program = check_recipe(spec)[1]["layer0"]
    assert program.ports["scaled"] == program.ports["pooled"]
    ops = spec["blocks"]["layer0"]["ops"]
    scale = next(line for line in ops if line[0] == "scaled")
    ops.insert(ops.index(scale), ["bad", "repeat_channels", "degree", program.ports["pooled"].width])
    scale[3] = "bad"
    with pytest.raises(ValueError, match="irreps_scale needs one scalar"):
        check_recipe(spec)


@pytest.mark.parametrize("attention", [False, True])
def test_direct_head_remains_native(attention):
    params, layers = default_params("equiformer")
    params.update(e3nn_codegen="fx")
    layers = [
        s
        for s in layers
        if s["name"] not in ("SimpleReadout", "AtomicAffine", "ChargeConservation", "AtomicCharge2Dipole")
    ]
    core = next(s["params"] for s in layers if s["name"] == "Core")
    core.update(output_mode="direct", use_attn_head=attention, num_layers=1)
    native = build("equiformer", layers, params).double()
    bound = build("equiformer", layers, dict(params, block_backend="recipe")).double()
    bound.load_state_dict(native.state_dict(), strict=True)
    assert list(dict(bound.named_parameters())) == list(dict(native.named_parameters()))
    assert list(bound.head.readout.state_dict()) == list(native.head.readout.state_dict())
    assert bound.block_recipe["template"].get("output_mode", "feature") == "feature"
    _check(native, compile_layers(bound), _batch("asymmetric", "cpu"))


def test_invalid_graph_drop_path_is_explicit():
    with pytest.raises(ValueError, match="graph_drop_path"):
        _pair("equiformer", drop_path_rate=1.0)


@pytest.mark.parametrize(
    "mode,layout,expected",
    [
        ("uvu", "1x0e+1x2e", (0, 2)),
        ("uvu", "1x2e+1x0e", {"degrees": (2, 0), "order": (1, 0)}),
        ("uuu", "1x0e+1x2e", None),
    ],
)
def test_scalar_moments_preserve_channelwise_weight_order(mode, layout, expected):
    from enerzyme.models.mp.recipe.rules import matches

    # One scalar channel makes both path modes legal. Radial weights
    # are still stored in harmonic order, even when outputs are reversed.
    ops = [
        ["src", "sender", "x"],
        ["sh", "irreps_harmonics", 2],
        ["message", "irreps_channelwise", "src", "sh", "rbf", dict(out=layout, mode=mode)],
        ["pooled", "sum_receiver", "message"],
    ]
    spec = dict(
        schema=2,
        vectors=False,
        edge_convention="receiver_i",
        channels=1,
        num_rbf=2,
        cutoff=5.0,
        state=dict(out=dict(domain="node", irreps=layout)),
        output_state="out",
        blocks=dict(step=dict(ops=ops, returns=dict(x="x", out="pooled"))),
        schedule=["step"],
    )
    program = check_recipe(spec)[1]["step"]
    assert not any(rule.name == "scalar_tp_sum" for rule, _ in matches(program, True))
    found = [edit for rule, edit in matches(program, True, algebra=True) if rule.name == "scalar_tp_sum"]
    assert [e.replacement.literal for e in found] == ([] if expected is None else [expected])


def test_fx_charges_only_get_gradients_with_supervision():
    from enerzyme.models.layers.compiled_grad import _independent_charge_affine
    from enerzyme.diagnostics.harness import forward

    native, bound = _pair("equiformer", num_layers=1, fc_neurons=[8], nonlinear_message=False)
    native.train()
    bound.train()
    assert _independent_charge_affine(bound) == 1
    affine = bound.post_sequence[1]
    with affine.register_forward_hook(lambda *_: None):
        assert _independent_charge_affine(bound) is None
    dipole = bound.post_sequence[3]
    dipole._name_mapping["M2"] = "Eauxa"
    assert _independent_charge_affine(bound) is None
    dipole._name_mapping["M2"] = "M2"
    with torch.no_grad():
        native.post_sequence[1].scales["Qa"].fill_(1.3)
        native.post_sequence[1].shifts["Qa"].normal_(std=0.5)
    bound.load_state_dict(native.state_dict())
    batch = _batch("batch", "cpu")

    def run(model, runner, charges):
        model.zero_grad(set_to_none=True)
        out = forward(runner, batch, torch.double, train=True)
        loss = out["E"].square().sum() + out["Fa"].square().sum()
        if charges:
            loss = loss + out["Qa"].square().sum() + out["M2"].square().sum()
        loss.backward()
        for table in (model.post_sequence[1].shifts, model.post_sequence[1].scales):
            assert (table["Qa"].grad is not None) == charges
        return {k: out[k].detach() for k in ("E", "Fa", "Ea", "Qa", "Q", "M2")}

    torch.compiler.reset()
    try:
        compiled = torch.compile(bound, backend="aot_eager")
        for charges in (False, True):
            ref = run(native, native, charges)
            actual = run(bound, compiled, charges)
            torch.testing.assert_close(actual, ref, atol=1e-9, rtol=1e-9)
            for p, q in zip(native.parameters(), bound.parameters(), strict=True):
                torch.testing.assert_close(q.grad, p.grad, atol=1e-9, rtol=1e-9)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("name", ["equiformer", "equiformer_v2", "equiformer_v3"])
def test_graph_drop_path_in_coordinate_vjp(name):
    from .test_recipe_so2_binding import _pair as sphere_pair

    options = dict(num_layers=1, drop_path_rate=0.45)
    if name == "equiformer":
        native, bound = _pair(name, fc_neurons=[8], **options)
    else:
        native, bound = sphere_pair(name, **options)
    batch = _batch("batch", "cpu")
    batch["N"] = [*batch["N"], 0]
    for key in ("Q", "S"):
        if key in batch:
            batch[key] = torch.cat([batch[key], torch.zeros_like(batch[key][:1])])
    try:
        torch.compiler.reset()
        _check(native, bound, batch, compiled=True)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("layout", ["bmm", "grouped"])
def test_cpu_channel_policy_does_not_mix_unverified_sites(layout):
    from enerzyme.diagnostics.harness import make_batch, random_molecules

    _, bound = _pair("equflashv2")
    # Both 6 Å graphs have 12 receivers and 72 directed edges. Unequal
    # receiver degrees change only the live packing at the guard.
    ring = make_batch(random_molecules(108, [12]))
    angle = 2 * torch.pi * torch.arange(12, dtype=torch.double) / 12
    ring["Ra"] = 3.9 * torch.stack((angle.cos(), angle.sin(), .05 * (3 * angle).sin()), 1)
    pos = torch.randn(12, 3, dtype=torch.double, generator=torch.Generator().manual_seed(92))
    distances = torch.pdist(pos).sort().values
    uneven = dict(ring, Ra=pos * (12 / (distances[35] + distances[36])))
    search = dict(algebra=True, max_variants=2)
    policy = FusionPolicy(**search)
    compile_layers(bound, policy=policy)
    with trace_fusions() as choices:
        evaluate(bound, ring)
    expected = evaluate(bound, uneven)
    gradients = [p.grad for p in bound.parameters()]
    choice, = (row for row in choices if row["workload"].get("operations") == [f"{layout}_channel_products"])
    policy._trial = choice["workload"]
    with trace_fusions() as trial:
        evaluate(bound, ring)
    accepted, = (r for r in trial if r["workload"] == choice["workload"])
    assert accepted["selected"]
    limit = accepted["backend_workspace_bytes"]
    record = dict(accepted, verified=True, plain_ms=[2.] * 3, candidate_ms=[1.] * 3, first_ms=1.)
    profile = dict(format=FORMAT, records=[record], **search)
    compile_layers(bound, policy=FusionPolicy(profile, workspace_bytes=limit))

    with trace_fusions() as replay:
        actual = evaluate(bound, uneven)
    row, = (r for r in replay if r["workload"] == choice["workload"])
    assert not row["selected"] and row["reason"] == "backend declined"
    assert row["backend_workspace_bytes"] > limit
    torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
    torch.testing.assert_close([p.grad for p in bound.parameters()], gradients, rtol=0., atol=0.)
