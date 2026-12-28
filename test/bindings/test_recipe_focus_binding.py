"""Live focus and Cartesian descriptor bindings, including editable exports."""

from copy import deepcopy
import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import explain_rewrites
from ..helpers.recipe_line import CONFIG, binding_pair, schema
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline
from ..recipe_models.test_recipe_dpa4 import _activate


def _pair(name, **options):
    params = {}
    if name == "dpa4c":
        params["dim_embedding"] = options.get("channels", 8)
    else:
        params["dim_embedding"] = 10
        options = dict(dict(channels=8, ffn_neurons=12, mixing_layers=2), **options)
    native, bound = binding_pair(name, build_params=params, **options)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(822)
        _activate(native)
    bound.load_state_dict(native.state_dict(), strict=True, assign=True)
    assert all(isinstance(b.fn, torch.fx.GraphModule) and not b.fn.state_dict() for b in bound.blocks)
    return native, bound


def _batch():
    batch = make_batch(random_molecules(17, [5, 3, 1]))
    keep = batch["idx_i"] > batch["idx_j"]
    for key in ("idx_i", "idx_j"):
        batch[key] = batch[key][keep]
    return batch


def _step(model, data, train=True):
    # DPA4 samples a common axial roll in its embedding during training.
    torch.manual_seed(934)
    model.zero_grad(set_to_none=True)
    values = forward(model, data, torch.double, train=train)
    if train:
        (values["E"].square().mean() + (values["Fa"] - data["Ra"].cos()).square().mean()).backward()
    return {
        k: values[k].detach() for k in ("E", "Ea", "Fa", "rbf", "atom_feature", "atom_sphere_feature") if k in values
    }


def _check(native, model, data, pairs=None):
    if pairs is None:
        pairs = list(zip(native.parameters(), model.parameters(), strict=True))
    expected = _step(native, data)
    actual = _step(model, data)
    torch.testing.assert_close(actual, expected, rtol=1.0e-9, atol=1.0e-9)
    torch.testing.assert_close([p.grad for p, q in pairs], [q.grad for p, q in pairs], rtol=1.0e-9, atol=1.0e-9)


def _standalone(native, bound):
    info = json.loads(json.dumps(bound.block_recipe))
    name, spec = info["preset"], info["template"]
    validator, _ = schema(name)
    validator.validate(spec)
    layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    params.update(dim_embedding=native.dim_embedding, num_rbf=native.num_rbf, recipe=spec)
    if name == "dpa4":
        next(layer for layer in layers if layer["name"] == "DPA4Projection")["params"].update(
            lmax=native.lmax, channels=native.channels
        )
    else:
        next(layer for layer in layers if layer["name"] == "DPA4CRadial")["params"].update(
            radial_modes=native.radial_modes
        )
    model = build("recipe", layers, params).double()
    if name == "dpa4c":
        model.blocks[0].fn.op_calibrated.load_state_dict(native.head.state_dict(), strict=True)
    pairs = []
    with torch.no_grad():
        for path, dst in model.named_parameters():
            if path.startswith("blocks."):
                _, index, _, label, tail = path.split(".", 4)
                op = label.removeprefix("op_")
                block = spec["schedule"][int(index)]
                if block == "seed":
                    path = "embed." + info["embedding_bindings"][op] + "." + tail
                elif block == "output":
                    path = "head." + info["head_bindings"][op] + "." + tail
                else:
                    number = int(index) - (1 if name == "dpa4" else 0)
                    path = f"blocks.{number}." + info["bindings"][block][op]
                    if op != "alpha":
                        path += "." + tail
            src = native.get_parameter(path)
            dst.copy_(src)
            pairs.append((src, dst))
    assert {p for p, _ in pairs} == set(native.parameters())
    return model, pairs


@pytest.mark.parametrize(
    "name,options",
    [
        ("dpa4", dict(ffn_grid_mode="product")),
        ("dpa4", dict(n_focus=2, focus_dim=5, n_atten_head=3, radial_so2_rank=2, ffn_blocks=2, lmax=3, mmax=2)),
        (
            "dpa4",
            dict(
                n_blocks=1,
                n_focus=2,
                ffn_so3_grid=False,
                glu_activation=False,
                n_atten_head=0,
                use_env_seed=False,
                radial_so2_mode="none",
                sandwich_norm=[True, False, False, True],
            ),
        ),
        ("dpa4", dict(mmax=0, mixing_layers=0, ffn_blocks=0, radial_so2_mode="degree", use_fused_edges=True)),
        ("dpa4c", dict(channels=32, lmax=3, radial_modes=2)),
        ("dpa4c", dict(lmax=4)),
    ],
)
def test_bound_and_exported(name, options):
    native, model = _pair(name, **options)
    data = _batch()
    if name == "dpa4c":
        native.fit_output_calibration(_step(native, data, False)["atom_feature"])
        model.load_state_dict(native.state_dict(), strict=True)
    standalone, pairs = _standalone(native, model)
    _check(native, model, data)
    _check(native, standalone, data, pairs)
    torch.testing.assert_close(_step(model, data, False), _step(native, data, False))


def test_product_grid_is_explicit_and_uses_dual_tables():
    from enerzyme.models.mp.recipe import analyze_rewrites, analyze_symmetry, require_rewrites

    legacy, _ = _pair("dpa4")
    native, bound = _pair("dpa4", ffn_grid_mode="product")
    require_rewrites(analyze_rewrites(bound))
    for model in (native, bound):
        report = analyze_symmetry(model.eval(), bound_spherical_products=True)
        sites = list(report["spherical_quadrature"].values())
        assert len(sites) == 2
        for site in sites:
            assert site["integrand_band"] == 6 <= site["exact_through"]
            assert "rotation" in site["exact_actions"]
            assert site["product_bound"]["unit_value_bound"] > 0
    with pytest.raises(RuntimeError, match="grid_proj"):
        native.load_state_dict(legacy.state_dict(), strict=True)
    with pytest.raises(ValueError, match="ffn_grid_mode"):
        _pair("dpa4", ffn_grid_mode="unknown")
    with pytest.raises(ValueError, match="Lebedev"):
        _pair("dpa4", ffn_grid_mode="product", ffn_so3_grid=False)


@pytest.mark.parametrize("mode", ["none", "degree_channel"])
def test_live_degree_map_and_compact_radial_input(mode):
    native, model = _pair("dpa4", radial_so2_mode=mode)
    conv = native.blocks[0].module.so2_conv
    conv.degree_index_m.copy_(conv.degree_index_m.flip(0))
    model.load_state_dict(deepcopy(native.state_dict()), assign=True, strict=True)
    shapes = []
    with model.blocks[0].fn.register_forward_pre_hook(
        lambda _, args, kwargs: shapes.append(kwargs["extra"][1].shape), with_kwargs=True
    ):
        _check(native, model, _batch())
    assert [shape[1:] for shape in shapes] == [(conv.lmax + 1, native.channels)]


def test_live_invariant_buffers_and_direction():
    native, model = _pair("dpa4c", radial_modes=2)
    readout = native.blocks[0].readout
    gram = readout.gram_index[: readout.gram_offsets[1]]
    gram.copy_(gram.flip(0))
    readout.probe_scale.mul_(0.7)
    model.load_state_dict(deepcopy(native.state_dict()), assign=True, strict=True)
    _check(native, model, _batch())
    # A caller can supply an already smoothed (non-unit) edge direction.
    atoms = torch.randn(3, native.dim_embedding, dtype=torch.double)
    i, j = torch.tensor([0, 0, 2]), torch.tensor([1, 2, 0])
    direction = torch.randn(3, 3, dtype=torch.double) * 0.3
    rbf = torch.randn(3, native.dim_embedding + 2, dtype=torch.double)
    inputs = (direction, rbf, torch.rand(3, dtype=torch.double))
    expected = native.blocks[0].raw_descriptor(atoms, i, j, *inputs)
    torch.testing.assert_close(model.blocks[0].raw_descriptor(atoms, i, j, *inputs), expected)
    with pytest.raises(ValueError, match="self-loops"):
        model.blocks[0].raw_descriptor(atoms, i, i, *inputs)


@pytest.mark.parametrize("name", ["dpa4", "dpa4c"])
def test_bound_hooks_and_empty_edges(name):
    native, model = _pair(name)
    _check(native, model, make_batch(random_molecules(27, [1])))
    block = model.blocks[0]
    parent = block.module.so2_conv if name == "dpa4" else block.readout
    calls = []
    with block.fn.register_forward_hook(lambda *_: calls.append("fx")):
        with parent.register_forward_hook(lambda *_: calls.append("parent")):
            _step(model, _batch())
        _step(model, _batch())
    assert calls == ["parent", "fx"]
    _check(native, deepcopy(model), _batch())


@pytest.mark.parametrize("name,operation", [("dpa4", "rotated_sum"), ("dpa4c", "packed_moment_sum")])
def test_bound_search_and_replay(name, operation):
    native, model = _pair(name)
    data = _batch()
    report = explain_rewrites(model, algebra=True)
    compile_layers(model, policy=FusionPolicy(algebra=True))
    assert model.layer_plan.recipe_search.describe() == report
    if name == "dpa4":
        assert model.layer_plan.boundary_projection
        assert all("radial_projection" not in c["operations"] for c in report["candidates"])
    with trace_fusions() as events:
        _step(model, data)
    rows = [next(r for r in events if operation in r["workload"].get("operations", []))]
    if name == "dpa4":
        # The radial prefix is available before these interactions and calibrated separately.
        (boundary,) = [r for r in events if r["workload"]["rule"] == "radial_projection"]
        rows.append(boundary)
    records = [dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0) for row in rows]
    compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, records=records, algebra=True)))
    with trace_fusions() as events:
        _check(native, model, data)
    for row in rows:
        assert sum(r["selected"] and r["workload"] == row["workload"] for r in events) == 1


@pytest.mark.parametrize("name", ["dpa4", "dpa4c"])
def test_bound_fullgraph(name):
    native, bound = _pair(name)
    torch.compiler.reset()
    try:
        # The live radius selection returns a data-dependent number of rows.
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
            _check(native, torch.compile(bound, backend="eager", fullgraph=True), _batch())
    finally:
        torch.compiler.reset()
