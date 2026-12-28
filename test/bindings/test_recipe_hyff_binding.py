"""HyFF schedules, frame transport and conditional updates on the native parameters."""

from dataclasses import replace
import json

import pytest
import torch

from enerzyme.models.hyff import VARIANTS, build_params
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites, load_recipe
from ..helpers.recipe_line import binding_pair, check_values, evaluate, images, schema
from enerzyme.diagnostics.harness import build, recipe_pipeline
from ..models.test_hyff_core import sample
from ..compiler.test_recipe_algebra import profile
from ..recipe_models.test_recipe_hyff import RECIPE, _batch, _compare, _evaluate


def _params(preset):
    return dict(build_params(preset), dim_embedding=11, max_Za=12, num_rbf=7,
                tensor_channels=4, edge_channels=3, mlp_hidden=9, radial_hidden=15, ffn_channels=6)


def _pair(preset="presto", **options):
    native, bound = binding_pair("hyff", build_params=dict(_params(preset), **options))
    assert all(isinstance(b.fn, torch.fx.GraphModule) and not b.fn.state_dict() for b in bound.blocks)
    with torch.no_grad():
        for block in native.blocks:
            if hasattr(block, "cross_gain"):
                block.cross_gain[1].fill_(0.18)
    bound.load_state_dict(native.state_dict(), strict=True, assign=True)
    return native, bound


@torch.no_grad()
def _export(native, bound):
    spec = json.loads(json.dumps(bound.block_recipe["template"]))
    schema("hyff")[0].validate(spec)
    layers, params = recipe_pipeline(RECIPE)
    family = VARIANTS[native.preset].family
    defaults = build_params(native.preset)
    params.update({key: defaults[key] for key in ("chemical_width", "include_totals", "readout_hidden")
                   if key in defaults})
    params.update(recipe=spec, dim_embedding=spec["channels"], num_rbf=spec["num_rbf"],
                  cutoff_sr=spec["cutoff"], max_Za=native.max_Za)
    next(layer for layer in layers if layer["name"] == "HyFFRadial")["params"].update(
        basis_cutoff=max(native.layer_cutoffs), family=family
    )
    exported = build("recipe", layers, params).double()
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, (target.get_parameter(name),)) for name, p in source.named_parameters())

    copy(native.pre_sequence, exported.pre_sequence)
    copy(native.post_sequence, exported.post_sequence)
    if family == "flash":
        copy(native.embed.chem, exported.blocks[0].fn.op_chem)
    for i, (block, paths) in enumerate(zip(native.blocks, bound.block_recipe["bindings"].values(), strict=True)):
        fn = exported.blocks[0 if family == "flash" else i].fn
        gains = {}
        for name, path in paths.items():
            if path == "degree":
                continue  # Deterministic expansion indices live in the native block.
            dst = getattr(fn, "op_" + name)
            if path == "cross_gain":
                gains[name[-1]] = dst.weight
            elif path in ("output_gate", "exponent", "bias"):
                param = block.get_parameter(path)
                dst.weight.copy_(param)
                pairs.append((param, (dst.weight,)))
            else:
                copy(block.get_submodule(path), dst)
        if gains:
            rows = gains["v"], gains["t"]
            for gain, row in zip(rows, block.cross_gain, strict=True):
                gain.copy_(row)
            pairs.append((block.cross_gain, rows))
    assert set(native.parameters()) == {p for p, _ in pairs}
    assert set(exported.parameters()) == {q for _, group in pairs for q in group}
    return exported, pairs


@pytest.mark.parametrize("preset, options", [
    ("presto", {}),
    ("vivace", dict(tensor_channels=3, layer_cutoffs=[3.0, 3.0, 4.0])),
    ("moderato", dict(edge_channels=1, prune_edges=False)),
])
def test_cartesian_layers_and_export(preset, options):
    native, bound = _pair(preset, **options)
    exported, pairs = _export(native, bound)
    taps = list(zip(native.parameters(), bound.parameters(), strict=True))
    for batch in (_batch("batch"), _batch("asymmetric"), _batch("isolated"), images()):
        check_values(native, [(bound, taps)], batch)
        _compare(_evaluate(native, batch), _evaluate(exported, batch), pairs)


def test_compact_expert_order_in_export(monkeypatch):
    from enerzyme.models.layers import compiled_grad

    native, bound = _pair("moderato", atomic_numbers=[8, 6, 1])
    exported, pairs = _export(native, bound)
    batch = sample()
    check_values(native, [(bound, list(zip(native.parameters(), bound.parameters(), strict=True)))], batch)
    # Older coordinate VJPs need both the expert order and the root graph
    # selections. Keeping just one forces a new nonzero() inside the VJP.
    with monkeypatch.context() as local:
        local.setattr(compiled_grad, "_SEPARATE_NONZERO", True)
        _, prepared = compiled_grad._prepare_radius_graph(exported, batch)
        assert prepared.root["element_groups"].keys == ("1", "6", "8")
        assert {("edge_indices", r, True) for r in (3.5, 6.)} <= prepared.root.keys()

        def rescale(module, args):
            state, graph = args
            return state, replace(graph, dist=graph.dist * 2)

        with exported.blocks[0].register_forward_pre_hook(rescale):
            expected = compiled_grad.native_forces(exported, batch)
            actual = compiled_grad.compiled_coordinate_vjp(exported, batch, backend="eager")
            for field in ("E", "Fa"):
                torch.testing.assert_close(actual[field], expected[field])
    _compare(_evaluate(native, batch), _evaluate(exported, batch), pairs)
    try:
        torch.compiler.reset()
        _compare(evaluate(native, batch), evaluate(exported, batch, compiled=True), pairs)
    finally:
        torch.compiler.reset()
    batch["Za"][0] = 4
    for model in (native, bound, exported):
        with pytest.raises(ValueError, match="atomic_numbers|atomic number"):
            _evaluate(model, batch)


def test_stf_fullgraph_and_projection_hooks():
    native, bound = _pair("vivace", edge_channels=4)
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    batch = sample()
    try:
        torch.compiler.reset()
        check_values(native, [(bound, pairs)], batch, compiled=True)
    finally:
        torch.compiler.reset()
    seen = []
    with bound.blocks[0].sender.register_forward_hook(lambda *args: seen.append("sender")), \
            bound.blocks[1].t_in.register_forward_hook(lambda *args: seen.append("identity")):
        check_values(native, [(bound, pairs)], batch)
    assert seen == ["sender", "identity"] * 2


@pytest.mark.parametrize("preset, operations", [
    ("presto", ["gated_concat"] * 2),
    ("largo", ["gated_concat"] * 5),
    ("mat-flash", ["gated_concat"] * 2),
    ("mol-pro", ["zonal_inverse"] + ["rotated_sum"] * 5),
])
def test_hyff_replay(preset, operations):
    native, bound = _pair(preset)
    report = explain_rewrites(bound, algebra=True)
    assert any(c["operations"] == operations for c in report["candidates"])
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    batch = sample()
    expected = evaluate(native, batch)
    with trace_fusions() as rows:
        evaluate(bound, batch)
    selected = next(row for row in rows if row["workload"].get("operations") == operations)
    compile_layers(bound, policy=FusionPolicy(profile(selected)))
    with trace_fusions() as rows:
        actual = evaluate(bound, batch)
    assert any(row["selected"] and row["workload"] == selected["workload"] for row in rows)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close([p.grad for p in bound.parameters()], [p.grad for p in native.parameters()],
                               atol=1e-9, rtol=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="HyFF FixedGraph captures CUDA kernels")
def test_fixed_graph_cuda():
    from enerzyme.models.hyff.inference import FixedGraph

    native, bound = _pair("vivace", atomic_numbers=[8, 6, 1])
    native.cuda().eval()
    bound.cuda().eval()
    batch = sample("cuda")
    replay = FixedGraph(bound, batch)
    # Reuse the graph close to the reference, then exceed its skin.
    for factor in (1.0, 0.96, 1.8, 0.6):
        coords = batch["Ra"] * factor
        energy, forces = replay(coords)
        reference = native(dict(batch, Ra=coords))
        torch.testing.assert_close(energy, reference["E"])
        torch.testing.assert_close(forces, reference["Fa"])


@pytest.mark.parametrize("preset", ["andante", "largo", "mol-flash", "mat-flash", "mol-pro", "mat-pro"])
def test_frame_flash_and_pro_exports(preset):
    native, bound = _pair(preset)
    guarded = ("cpp.max_horizontal_fusion_size", "max_fusion_size")
    flash = preset.endswith("-flash")
    assert getattr(bound, "_cpu_force_training_option", None) == (guarded if flash or preset == "largo" else None)
    assert getattr(bound, "_cpu_force_inference_option", None) == (guarded if flash else None)
    exported, pairs = _export(native, bound)
    taps = list(zip(native.parameters(), bound.parameters(), strict=True))
    for batch in (_batch("batch"), _batch("asymmetric"), _batch("isolated"), images()):
        check_values(native, [(bound, taps)], batch)
        _compare(_evaluate(native, batch), _evaluate(exported, batch), pairs)


@pytest.mark.parametrize("preset, options, target", [
    ("largo", dict(prune_edges=False, tensor_channels=3), "efm"),
    ("mol-flash", dict(prune_edges=False, atomic_numbers=[8, 6, 1]), "attention"),
    ("mat-pro", dict(lmax=2, mmax=1), "transverse.0"),
])
def test_frame_flash_and_pro_fullgraph(preset, options, target):
    native, bound = _pair(preset, **options)
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    batch = sample()
    try:
        torch.compiler.reset()
        check_values(native, [(bound, pairs)], batch, compiled=True)
    finally:
        torch.compiler.reset()
    seen = []
    block = bound.blocks[1]
    with block.get_submodule(target).register_forward_hook(lambda *args: seen.append("hook")), \
            block.fn.register_forward_pre_hook(lambda *args: seen.append("fx")):
        check_values(native, [(bound, pairs)], batch)
    assert seen == ["hook"] * 2
    with block.fn.register_forward_pre_hook(lambda *args: seen.append("fx")):
        check_values(native, [(bound, pairs)], batch)
    assert seen[-2:] == ["fx"] * 2


@pytest.mark.parametrize("lmax, mmax", [(0, 0), (5, 0), (5, 5)])
def test_pro_order_limits(lmax, mmax):
    native, bound = _pair("mol-pro", lmax=lmax, mmax=mmax)
    taps = list(zip(native.parameters(), bound.parameters(), strict=True))
    check_values(native, [(bound, taps)], sample())


@pytest.mark.parametrize("example", ["coordination_attention", "polar_quadrature"])
def test_conditioning_and_polar_examples(example):
    from ..recipes.test_recipe import HERE, full_model

    spec = load_recipe(HERE / (example + ".yaml"))
    plain, optimized = (full_model(spec, optimize).double() for optimize in (False, True))
    optimized.load_state_dict(plain.state_dict(), strict=True)
    taps = list(zip(plain.parameters(), optimized.parameters(), strict=True))
    check_values(plain, [(optimized, taps)], sample())


@pytest.mark.parametrize("operation, reason", [
    (["graph_softmax", "rbf"], "scalar node"),
    (["graph_drop_path", "rbf", 0.1], "node features"),
    (["graph_drop_path", "x", 1.0], "probability"),
    (["asinh", "direction"], "scalar features"),
    (["coordination", "x", 20], "coordination number"),
    (["coordination_scale", "count", {"width": "C", "reference": 0}], "positive reference"),
    (["channel_bias", "s"], "scalar features"),
    (["degree_projection", "s", {"width": 8, "eps": -0.1}], "positive scale"),
    (["lebedev_product", "s", "x"], "matching scalar shift"),
    (["layer_norm", "x", {"share": "count"}], "earlier layer_norm"),
    (["species_mlp", "x", "rbf", {"width": 8, "hidden": 8, "max_Za": 12}], "conditioned species_mlp"),
])
def test_invalid_conditioning_and_polar_inputs(operation, reason):
    from ..recipes.test_recipe import HERE

    spec = load_recipe(HERE / "polar_quadrature.yaml")
    ops = spec["blocks"]["transport"]["ops"]
    ops[:0] = [["count", "sum_receiver", "window"], ["bad", *operation]]
    with pytest.raises(ValueError, match=reason):
        check_recipe(spec)
