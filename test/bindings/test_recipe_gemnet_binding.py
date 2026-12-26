"""Exact native weights and independent programs for the three GemNet interaction graphs."""

from contextlib import ExitStack
import json

import pytest
import torch

from enerzyme.models.gemnet.layers import VarianceScale
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites
from enerzyme.models.presets import default_params
from ..helpers.recipe_line import CONFIG, binding_pair, images, schema
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline
from ..compiler.test_recipe_algebra import profile
from ..recipe_models.test_recipe_gemnet import _evaluate, _gradients
from ..recipe_models.test_recipe_gemnet_q import _long_bridge


NAMES = ("gemnet", "gemnet-q", "gemnet-oc")


def _pair(name, **options):
    params = dict(dim_embedding=10, num_rbf=5)
    settings = dict(num_blocks=2, num_spherical=3, emb_size_edge=12, emb_size_rbf=7, emb_size_cbf=4, num_atom=2,
                    num_before_skip=1, num_after_skip=0, num_concat=2)
    if name == "gemnet-oc":
        settings.update(emb_size_trip_in=6, emb_size_trip_out=9, emb_size_quad_in=4, emb_size_quad_out=5,
                        emb_size_sbf=8, emb_size_aint_in=4, emb_size_aint_out=7, num_atom_emb_layers=1,
                        num_output_afteratom=1, max_neighbors=3, max_neighbors_aeaint=2,
                        max_neighbors_qint=1, max_neighbors_aint=4)
    else:
        settings.update(emb_size_trip=6, emb_size_bil_trip=9, emb_size_quad=4, emb_size_bil_quad=5, emb_size_sbf=8)
    native, bound = binding_pair(name, build_params=params, **{**settings, **options})
    assert all(isinstance(b.fn, torch.fx.GraphModule) and not b.fn.state_dict() for b in bound.blocks)
    with torch.no_grad():
        for layer in native.modules():
            if isinstance(layer, VarianceScale):
                layer.scale.uniform_(0.8, 1.2)
    bound.load_state_dict(native.state_dict(), strict=True, assign=True)
    return native, bound


def _export(native, bound):
    info = bound.block_recipe
    name = info["preset"].replace("-", "_")
    spec = json.loads(json.dumps(info["template"]))
    check_recipe(spec)
    layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    params.update(recipe=spec, dim_embedding=spec["channels"], num_rbf=spec["num_rbf"], cutoff_sr=spec["cutoff"])
    if spec["output_mode"] == "feature":
        next(layer for layer in layers if layer["name"] == "HierachicalReadout")["name"] = "SimpleReadout"
    if name == "gemnet_oc":
        for index, field in enumerate(spec.get("radial_inputs", ()), start=2):
            view = next(v for v in spec["edge_views"].values() if v.get("radial") == field["name"])
            layers.insert(index, dict(name="GaussianRBF", params=dict(layers[1]["params"], cutoff_sr=view["cutoff"])))
    else:
        for layer in layers:
            if layer["name"] == "SphericalBesselRadial":
                layer["params"]["num_spherical"] = spec["angle_views"]["triplet"]["degrees"]
    other = build("recipe", layers, params).double()
    assert native.feature_spec == other.feature_spec
    pairs = []

    def copy(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        pairs.extend((p, dst.get_parameter(key)) for key, p in src.named_parameters())

    copy(native.pre_sequence[2], other.pre_sequence[2])
    copy(native.pre_sequence[3], other.pre_sequence[-1])
    copy(native.post_sequence, other.post_sequence)
    for i, (tag, program) in enumerate(zip(spec["schedule"], other.blocks, strict=True)):
        owner = native.embed if not i else native.blocks[i - 1]
        bindings = info["embedding_bindings"] if not i else info["bindings"][tag]
        for label, path in bindings.items():
            copy(owner.get_submodule(path), getattr(program.fn, "op_" + label))
        for key, path in info["head_bindings"].items():
            source, label = key.split(".")
            if source == tag:
                copy(native.head.get_submodule(path), getattr(program.fn, "op_" + label))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(other.parameters())
    return other, pairs


def _compare(native, bound, batch, pairs=None, compiled=False):
    expected = _evaluate(native, batch)
    actual = _evaluate(bound, batch, compiled=compiled)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    _gradients(pairs if pairs is not None else zip(native.parameters(), bound.parameters(), strict=True))


@pytest.mark.parametrize("name,options", [
    ("gemnet", dict(num_blocks=3, num_atom=0, num_before_skip=0)),
    ("gemnet-q", dict(num_spherical=1)),
    ("gemnet-q", dict(num_after_skip=2, num_concat=0)),
    ("gemnet-oc", {}),
    ("gemnet-oc", dict(symmetric_neighbors=True)),
    ("gemnet-oc", dict(cutoff=5., cutoff_aeaint=6., cutoff_qint=5., cutoff_aint=8.)),
    ("gemnet-oc", dict(quad_interaction=False, atom_interaction=False, atom_edge_interaction=False,
                       edge_atom_interaction=False, num_atom_emb_layers=0, num_output_afteratom=0)),
    ("gemnet-oc", dict(atom_edge_interaction=False, atom_interaction=False, num_output_afteratom=2)),
    ("gemnet-oc", dict(edge_atom_interaction=False, quad_interaction=False)),
])
def test_full_gemnet_exports(name, options):
    native, bound = _pair(name, **options)
    standalone, pairs = _export(native, bound)
    batches = [make_batch(random_molecules(136, [6, 4, 1])), images(),
               make_batch(random_molecules(23, [2])), make_batch(random_molecules(23, [1]))]
    if name == "gemnet-q":
        batches.append(_long_bridge())
    for batch in batches:
        _compare(native, bound, batch)
        _compare(native, standalone, batch, pairs)


def test_gemnet_oc_symmetric_cap_and_stale_sources():
    from dataclasses import replace
    from enerzyme.models.mp.recipe import analyze_symmetry, require_symmetry

    native, bound = _pair("gemnet-oc", symmetric_neighbors=True)
    standalone, pairs = _export(native, bound)
    batch = make_batch(random_molecules(136, [7]))
    order = torch.arange(6, -1, -1)
    inverse = order.argsort()
    flipped = dict(batch, Za=batch["Za"][order], Ra=batch["Ra"].detach()[order],
                   idx_i=inverse[batch["idx_i"]], idx_j=inverse[batch["idx_j"]])
    for model in (native, bound, standalone):
        require_symmetry(analyze_symmetry(model), "E(3)", "permutation")
        a, b = _evaluate(model, batch), _evaluate(model, flipped)
        assert a["Fa"].norm() > 0
        torch.testing.assert_close(a["E"], b["E"], rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(a["Fa"][order], b["Fa"], rtol=1e-10, atol=1e-10)
    try:
        torch.compiler.reset()
        _compare(native, bound, batch, compiled=True)
        _compare(native, standalone, batch, pairs, compiled=True)
    finally:
        torch.compiler.reset()
    standalone.recipe_spec["edge_views"]["main"]["limit_mode"] = "include_ties"
    bound.embed.graph_request = replace(bound.embed.graph_request, symmetric_neighbors=False)
    for model in (standalone, bound):
        with pytest.raises(ValueError, match="edge views|graph request"):
            require_symmetry(analyze_symmetry(model), "permutation")


def test_gemnet_oc_absent_auxiliary_gradient():
    native, bound = _pair("gemnet-oc", cutoff_aeaint=0.05)
    standalone, pairs = _export(native, bound)
    batch = make_batch(random_molecules(136, [6, 4, 1]))
    _compare(native, bound, batch)
    _compare(native, standalone, batch, pairs)
    assert native.blocks[0].interaction.atom_edge.up_ca.linear.weight.grad is None
    # A disjoint graph cannot guard this residual merely by having node indices.
    spec = json.loads(json.dumps(bound.block_recipe["template"]))
    op = next(row for row in spec["blocks"]["layer0"]["ops"] if row[0] == "with_a2e")
    op[-1] = "pair_sender"
    with pytest.raises(ValueError, match="row_residual"):
        check_recipe(spec)


def test_gemnet_q_order_weights_on_the_bridge():
    native, bound = _pair("gemnet-q")
    standalone, pairs = _export(native, bound)
    try:
        torch.compiler.reset()
        _compare(native, standalone, _long_bridge(), pairs, compiled=True)
    finally:
        torch.compiler.reset()
    spec = json.loads(json.dumps(bound.block_recipe["template"]))
    op = next(row for row in spec["blocks"]["seed"]["ops"] if row[1] == "head_mul")
    assert op[2:] == ["quad_zonal", "central_rows"]
    # The angular width agrees but the row axes (triplets vs torsions) differ.
    op[2] = "triplet_angular"
    with pytest.raises(ValueError, match="head_mul"):
        check_recipe(spec)


def test_gemnet_oc_tiled_inference(monkeypatch):
    from enerzyme.models.gemnet import stages_oc

    native, bound = _pair("gemnet-oc")
    batch = images()
    expected = forward(native, batch, torch.float64)
    tiles = []
    make_tiles = stages_oc.OCTriplets

    def record(*args):
        tiles.append(make_tiles(*args))
        return tiles[-1]

    # Force the streamed geometry on CPU. Packed MD objects are consumed
    # by the native kernels and must never be unpacked as dense FX inputs.
    monkeypatch.setattr("enerzyme.models.mp.core.md_cuda_enabled", lambda _: True)
    monkeypatch.setattr(stages_oc, "_tile_indices", lambda _: True)
    monkeypatch.setattr(stages_oc, "_use_md_batched_sums", lambda *_: True)
    monkeypatch.setattr(stages_oc, "OCTriplets", record)
    actual = forward(bound, batch, torch.float64)
    assert len(tiles) == 3
    for key in ("atom_feature", "E", "Fa"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("name", NAMES)
def test_gemnet_export_last_tap(name):
    params, layers = default_params(name)
    params.update(dim_embedding=8, num_rbf=4)
    next(layer for layer in layers if layer["name"] == "Core")["params"].update(
        num_blocks=1, emb_size_edge=12, num_spherical=2, output_mode="last")
    next(layer for layer in layers if layer["name"] == "HierachicalReadout")["name"] = "SimpleReadout"
    native = build(name, layers, params).double()
    bound = build(name, layers, dict(params, block_backend="recipe")).double()
    bound.load_state_dict(native.state_dict(), strict=True)
    standalone, pairs = _export(native, bound)
    schema(name.replace("-", "_"))[0].validate(bound.block_recipe["template"])
    batch = make_batch(random_molecules(36, [4, 1]))
    _compare(native, bound, batch)
    _compare(native, standalone, batch, pairs)
    early = next(native.head.readouts[0].parameters()).grad
    assert early is not None and not torch.count_nonzero(early)


@pytest.mark.parametrize("name", NAMES)
def test_gemnet_compiled_and_live_taps(name):
    native, bound = _pair(name)
    batch = make_batch(random_molecules(133, [5, 3, 1]))
    try:
        torch.compiler.reset()
        _compare(native, bound, batch, compiled=True)
    finally:
        torch.compiler.reset()
    calls = []
    with ExitStack() as stack:
        stack.enter_context(bound.embed.edge_emb.register_forward_hook(lambda *args: calls.append("seed")))
        stack.enter_context(bound.head.readouts[1].register_forward_hook(lambda *args: calls.append("head")))
        for b in bound.blocks:
            stack.enter_context(b.fn.register_forward_hook(lambda *args: calls.append("fx")))
        _compare(native, bound, batch)
        assert calls == ["seed", "fx", "fx", "head"]
        with bound.blocks[0].interaction.trip.register_forward_hook(lambda *args: calls.append("trip")):
            _compare(native, bound, batch)
        assert calls[4:] == ["seed", "trip", "fx", "head"]


@pytest.mark.parametrize("name", NAMES)
def test_gemnet_endpoint_replay(name):
    native, bound = _pair(name)
    batch = make_batch(random_molecules(131, [6, 3, 1], density=0.025))
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    # Angle matrices are a lowering schedule, separate from the source rewrites.
    lowered = bound.layer_plan.recipe_search.describe()
    angles = lowered["candidates"].pop(0)
    assert angles["operations"] == ["angular_bmm"] and len(angles["sites"]) == 2
    assert lowered == explain_rewrites(bound, algebra=True)
    with trace_fusions() as events:
        _compare(native, bound, batch)
    record = next(e for e in events if e["workload"].get("operations") == ["endpoint_concat"] * 2)
    compile_layers(bound, policy=FusionPolicy(profile(record)))
    rows = []
    candidate = next(c for c in bound.layer_plan.recipe_search.candidates
                     if c.key["graph_id"] == record["workload"]["graph_id"])
    with candidate.blocks[0].fn.register_forward_hook(lambda _, args, out: rows.append(len(out[1]))):
        with trace_fusions() as events:
            _compare(native, bound, batch)
    assert any(e["selected"] and e["workload"] == record["workload"] for e in events)
    assert rows == [record["workload"]["layout"][0][0]]
    standalone, pairs = _export(native, bound)
    compile_layers(standalone, policy=FusionPolicy(algebra=True))
    with trace_fusions() as events:
        _compare(native, standalone, batch, pairs)
    exported = next(e for e in events if e["workload"].get("operations") == ["endpoint_concat"] * 3)
    assert exported["workload"]["layout"][1:] == record["workload"]["layout"]
