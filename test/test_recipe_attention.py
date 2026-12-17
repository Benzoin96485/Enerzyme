"""End-to-end contracts for sparse and spherical recipe programs."""

import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.equiformer_v3.recipe import RecipeAttention
from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import build_recipe, check_recipe, load_recipe

HERE = Path(__file__).resolve().parents[1] / "enerzyme/config/recipes"


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(461)
        yield


def fields():
    z = torch.tensor([1, 6, 8, 1, 7, 9, 1])
    seg = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    i, j = torch.where((seg[:, None] == seg) & ~torch.eye(len(seg), dtype=torch.bool))
    return dict(Ra=2 * torch.rand(len(z), 3, dtype=torch.double), Za=z, batch_seg=seg, idx_i=i, idx_j=j, N=[4, 3])


def run(model, data, target):
    model.zero_grad(set_to_none=True)
    out = model(dict(data, Ra=data["Ra"].detach().clone().requires_grad_()))
    (out["E"].square().mean() + (out["Fa"] - target).square().mean()).backward()
    return out["E"], out["Fa"]


def close(a, b, tol=2e-10):
    torch.testing.assert_close(a, b, rtol=tol, atol=tol)


@pytest.mark.parametrize("optimize", [False, True])
def test_replace_native_attention(optimize):
    native = build_model("equiformer_v3", verbose=0).double()
    converted = build_model("equiformer_v3", verbose=0).double()
    converted.load_state_dict(native.state_dict(), strict=True)
    data = fields()
    target = torch.randn_like(data["Ra"])
    results = []
    for left, right in zip(native.blocks, converted.blocks, strict=True):
        right.module.ga = RecipeAttention(left.module.ga, optimize=optimize)
        pair = []
        for layer in (left.module.ga, right.module.ga):
            layer.register_forward_hook(lambda _, args, output, store=pair: store.append(output.detach()))
        results.append(pair)
    close(run(native, data, target), run(converted, data, target))
    for a, b in results:
        assert a.shape == (7, 9, 64)
        assert a[:, 1:].norm() > 0
        close(a, b)
    expected = dict(native.named_parameters())
    for name, parameter in converted.named_parameters():
        if ".ga." in name:
            prefix, key = name.split(".ga.")
            name = prefix + ".ga." + RecipeAttention.native_name(key)
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        reference = expected.pop(name)
        close(parameter.grad, reference.grad)
    assert not expected


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("cartesian", [False, True])
def test_native_fusion_with_original_checkpoint(device, cartesian):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from enerzyme.models.equiformer_v3.defaults import DEFAULT_BUILD_PARAMS

    dtype = torch.float32 if device == "cuda" else torch.float64
    baseline = build_model("equiformer_v3", verbose=0)
    config = dict(DEFAULT_BUILD_PARAMS, use_fused_edges=True, use_cartesian=cartesian)
    candidate = build_model("equiformer_v3", build_params=config, verbose=0)
    candidate.load_state_dict(baseline.state_dict(), strict=True)
    assert all(b.module.ga.fuse_edges for b in candidate.blocks)
    assert (candidate.embed.rotation.cartesian is not None) == cartesian
    assert list(dict(baseline.named_parameters())) == list(dict(candidate.named_parameters()))
    n = 32 if device == "cuda" else 7
    i, j = torch.where(~torch.eye(n, dtype=torch.bool, device=device))
    data = dict(
        Ra=torch.rand(n, 3, dtype=dtype, device=device) * 2,
        Za=torch.randint(1, 9, (n,), device=device),
        batch_seg=torch.zeros(n, device=device, dtype=torch.long),
        idx_i=i,
        idx_j=j,
        N=[n],
    )
    target = torch.randn_like(data["Ra"])
    results = []
    for model in (baseline, candidate):
        model.to(device=device, dtype=dtype)
        results.append((*run(model, data, target), *(p.grad for p in model.parameters())))
    close(*results, tol=2e-4 if device == "cuda" else 2e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("architecture", ["equiformer_v2", "equiformer_v3"])
def test_fused_receiver_tile_recomputation(architecture, monkeypatch):
    from functools import partial
    from importlib import import_module
    from enerzyme.models.mp.message import receiver_tiles as md

    defaults = import_module(f"enerzyme.models.{architecture}.defaults")
    config = dict(defaults.DEFAULT_BUILD_PARAMS, use_fused_edges=True)
    model = build_model(architecture, build_params=config, verbose=0).cuda().eval().requires_grad_(False)
    n = 48
    coords = torch.rand(n, 3, device="cuda") * 2
    i, j = torch.where(~torch.eye(n, device="cuda", dtype=torch.bool))
    order = torch.randperm(i.numel(), device="cuda")
    data = dict(
        Za=torch.randint(1, 9, (n,), device="cuda"),
        idx_i=i[order],
        idx_j=j[order],
        N=[n],
        batch_seg=torch.zeros(n, device="cuda", dtype=torch.long),
    )

    def evaluate():
        out = model(dict(data, Ra=coords.clone().requires_grad_()))
        return out["E"].detach(), out["Fa"].detach()

    expected = evaluate()
    # Two full tiles above both CUDA thresholds and one short fallback tile.
    interaction = import_module(f"enerzyme.models.{architecture}.interaction")
    monkeypatch.setattr(interaction, "use_receiver_tiles", lambda *args: True)
    tiled = partial(md.receiver_tiles, edge_limit=1024)
    monkeypatch.setattr(md, "receiver_tiles", tiled)
    if hasattr(interaction, "receiver_tiles"):
        monkeypatch.setattr(interaction, "receiver_tiles", tiled)
    close(evaluate(), expected, tol=2e-5)


@pytest.mark.parametrize("mmax,shared", [(2, False), (1, False), (1, True), (0, True)])
def test_native_v2_fusion(mmax, shared):
    from copy import deepcopy
    from enerzyme.models.equiformer_v2.defaults import DEFAULT_BUILD_PARAMS, DEFAULT_LAYER_PARAMS

    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    core = next(layer["params"] for layer in layers if layer["name"] == "Core")
    core.update(mmax=mmax, use_m_share_rad=shared)
    models = [
        build_model(
            "equiformer_v2",
            build_params=dict(DEFAULT_BUILD_PARAMS, use_fused_edges=enable),
            layer_params=deepcopy(layers),
            verbose=0,
        ).double()
        for enable in (False, True)
    ]
    models[1].load_state_dict(models[0].state_dict(), strict=True)
    assert all(b.module.ga.fuse_edges for b in models[1].blocks)
    data = fields()
    target = torch.randn_like(data["Ra"])
    results = [(*run(model, data, target), *(p.grad for p in model.parameters())) for model in models]
    close(*results)


def full_model(spec, optimize):
    return build_model(
        "recipe",
        build_params={
            "recipe": spec,
            "dim_embedding": spec["channels"],
            "num_rbf": spec["num_rbf"],
            "max_Za": 94,
            "cutoff_sr": spec["cutoff"],
            "optimize": optimize,
        },
        verbose=0,
    ).double()


@pytest.mark.parametrize(
    "recipe", ["equivariant_attention", "so2_transport", "sparse_attention", "focus_attention", "windowed_attention"]
)
def test_standalone(recipe):
    spec = load_recipe(HERE / (recipe + ".yaml"))
    spec["channels"] = 8
    if recipe == "equivariant_attention":
        spec["schedule"] *= 2
    model, fast = (full_model(spec, opt) for opt in (False, True))
    fast.load_state_dict(model.state_dict(), strict=True)
    assert json.loads(json.dumps(fast.recipe_plan))["schema"] == 2
    block = fast.recipe_plan["blocks"][spec["schedule"][0]]
    assert block["cache_radial"] and block["rewrites"]
    if recipe == "sparse_attention":
        assert block["rewrites"] == ["sparse_head_dot score", "sparse_weighted_sum update"]
    data = fields()
    target = torch.randn_like(data["Ra"])
    rot = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double)).Q
    rot[:, 0] *= rot.det().sign()
    # Compare stochastic blocks with the same masks across lowerings and rotations.
    with torch.random.fork_rng(devices=[]):
        e, f = run(model, data, target)
    with torch.random.fork_rng(devices=[]):
        close((e, f), run(fast, data, target))
    assert f.abs().max() > 1.0e-8
    for name, p in model.named_parameters():
        close(p.grad, fast.get_parameter(name).grad)
    # The grid buffers in the default model are initialized in single precision.
    er, fr = run(fast, dict(data, Ra=data["Ra"] @ rot + 1), target)
    close((e, f @ rot), (er, fr), tol=2e-6)
    empty = dict(data, idx_i=data["idx_i"][:0], idx_j=data["idx_j"][:0])
    _, fe = run(fast, empty, target)
    close(fe, torch.zeros_like(f))


@pytest.mark.parametrize(
    "line,reason",
    [
        (["illegal", "sum_receiver", "local"], "rotate_inv"),
        (["illegal", "rotate_inv", "pair"], "edge-local"),
        (["illegal", "rotate", "s"], "needs edges"),
        (["illegal", "so2_linear", "local", {"width": 8, "extra": [8]}], "output names"),
        (["illegal", "degree", "s", 3], "degree"),
        (["illegal", "degree_gate", "src", "alpha"], "scalar gates"),
        (["illegal", "head_dot", "alpha", "gates", 4], "matching"),
        (["illegal", "head_score", "alpha", 3], "divide"),
        (["illegal", "head_mul", "gates", "so2_linear_2"], "H\\*D"),
        (["illegal", "attention", "alpha", "window", {"eps": 1e-16, "normalization": "logits"}], "normalization"),
        (["illegal", "s2_swiglu", "so2_linear_1", "alpha", [8, 8]], "scalar channels"),
        (["illegal", "s2_swiglu", "so2_linear_1", "gates", [8, 2]], "latitude"),
        (["illegal", "dot", "pair", "alpha"], "matching non-scalar irreps"),
        (["illegal", "couple", "pair", "pair", 0], "single irrep"),
        (["illegal", "species", {"endpoint": "center", "elements": 95, "width": "C"}], "endpoint"),
    ],
)
def test_bad_operand(line, reason):
    spec = load_recipe(HERE / "equivariant_attention.yaml")
    spec["blocks"]["message"]["ops"].append(line)
    with pytest.raises(ValueError, match=reason):
        check_recipe(spec)


def test_v1_is_strict_and_v2_checks_options():
    spec = load_recipe(HERE / "equivariant_attention.yaml")
    with pytest.raises(ValueError, match="unknown recipe fields"):
        check_recipe(dict(spec, schema=1))
    with pytest.raises(ValueError, match="mmax"):
        check_recipe(dict(spec, sphere=dict(spec["sphere"], mmax=3)))
    with pytest.raises(ValueError, match="exponent"):
        check_recipe(dict(spec, window_exponent=True))
    with pytest.raises(ValueError, match="unknown operation"):
        check_recipe(dict(load_recipe(HERE / "sparse_attention.yaml"), schema=1))


def test_fusion_does_not_change_observed_values():
    spec = load_recipe(HERE / "equivariant_attention.yaml")
    spec["blocks"]["message"]["ops"].extend(
        [
            ["second", "rotate_inv", "weighted"],
            ["other", "sum_sender", "second"],
            ["observed", "add", "other", "proj"],
        ]
    )
    spec["blocks"]["message"]["returns"]["s"] = "observed"
    assert build_recipe(spec).recipe_plan["blocks"]["message"]["rewrites"] == [
        "gather_degree_rotate local", "activation_head_score alpha_dot", "species_projection rad_func"
    ]
    spec = load_recipe(HERE / "sparse_attention.yaml")
    spec["blocks"]["attention"]["ops"].extend(
        [
            ["other", "sum_sender", "q"],
            ["observed", "add", "out", "other"],
        ]
    )
    spec["blocks"]["attention"]["returns"] = ["observed"]
    assert build_recipe(spec).recipe_plan["blocks"]["attention"]["rewrites"] == ["sparse_weighted_sum update"]


@pytest.mark.parametrize("activation", ["smooth_leaky_relu", "silu"])
def test_score_keeps_hooks_and_other_consumers(activation):
    spec = load_recipe(HERE / "equivariant_attention.yaml")
    spec["channels"] = 8
    block = spec["blocks"]["message"]
    next(line for line in block["ops"] if line[0] == "activated")[1] = activation
    model = full_model(spec, True)
    assert "activation_head_score alpha_dot" in model.recipe_plan["blocks"]["message"]["rewrites"]
    fn = model.blocks[0].fn
    batch = fields()
    target = torch.randn_like(batch["Ra"])
    reference = run(model, batch, target)
    grads = [p.grad for p in model.parameters()]
    for op in (fn.op_activated, fn.op_alpha_dot):
        calls = []
        with op.register_forward_hook(lambda mod, args, output: calls.append(output.shape)):
            close(reference, run(model, batch, target))
        assert len(calls) == 1
        close(grads, [p.grad for p in model.parameters()])
    weights = next(line for line in block["ops"] if line[0] == "weights")
    idx = block["ops"].index(weights)
    block["ops"][idx:idx] = [
        ["also", "head_score", "activated", 4],
        ["combined", "add", "alpha_dot", "also"],
    ]
    weights[2] = "combined"
    rewrites = build_recipe(spec).recipe_plan["blocks"]["message"]["rewrites"]
    assert not any(op.startswith("activation_head_score") for op in rewrites)


@pytest.mark.parametrize(
    "normalization",
    [
        {"normalization": "softplus"},
        {"normalization": "softmax", "null_mass": 1e-3, "eps": 1e-16},
    ],
)
def test_independent_attention_normalizations(normalization):
    spec = load_recipe(HERE / "sparse_attention.yaml")
    for line in spec["blocks"]["attention"]["ops"]:
        if line[1] == "attention":
            line[-1] = normalization
    data = fields()
    e, f = run(full_model(spec, True), data, torch.zeros_like(data["Ra"]))
    assert torch.isfinite(e).all() and torch.isfinite(f).all()


def test_focus_reduction_matches_native():
    from enerzyme.models.mp.aggregate import EnvelopeGated
    from enerzyme.models.mp.ops.attention import weighted_sum

    core = build_recipe(load_recipe(HERE / "focus_attention.yaml")).double()
    alpha = core.blocks[0].fn.op_alpha
    assert alpha.z_bias.shape == (2, 4)
    values = torch.randn(23, 7, 2, 5, dtype=torch.double, requires_grad=True)
    logits = torch.randn(23, 2, 4, dtype=torch.double, requires_grad=True)
    cutoff = torch.rand(23, 1, dtype=torch.double, requires_grad=True)
    receiver = torch.randint(5, (23,))
    expected = EnvelopeGated()(values, logits, cutoff, receiver, 6, alpha.z_bias)
    weight = alpha(logits.flatten(1), cutoff, receiver, 6)
    actual = weighted_sum(weight, values.flatten(2), receiver, 6).reshape_as(expected)
    close(actual, expected)
    args = values, logits, alpha.z_bias, cutoff
    close(torch.autograd.grad(actual.sum(), args), torch.autograd.grad(expected.sum(), args))


def test_subgraph_frame_selection_and_compilation():
    from enerzyme.models.mp.equivariant.rotation import init_edge_rot_mat

    spec = load_recipe(HERE / "so2_transport.yaml")
    spec["blocks"]["transport"]["cutoff"] = 1.5
    core = build_recipe(spec).double()
    data = fields()
    i, j, pos = data["idx_i"], data["idx_j"], data["Ra"]
    vec = pos[j] - pos[i]
    frame = init_edge_rot_mat(vec)
    inputs = dict(
        idx_i_sr=i,
        idx_j_sr=j,
        vij_sr=vec,
        Dij_sr=vec.norm(dim=1),
        rbf=torch.randn(len(i), spec["num_rbf"], dtype=torch.double),
        atom_embedding=torch.randn(len(pos), spec["channels"], dtype=torch.double),
    )
    expected = core.get_output(**inputs)
    actual = core.get_output(**inputs, edge_rot_mat=frame)
    close(actual, expected)
    assert actual["atom_sphere_feature"].shape == (len(pos), 16, 32)
    # Compile only the fixed instruction stream, keeping neighbor selection outside.
    block = core.blocks[0]
    block.fn = torch.compile(block.fn, backend="eager", fullgraph=True)
    close(core.get_output(**inputs), expected)


def test_layout_shapes_and_requests_are_in_the_plan():
    spec = load_recipe(HERE / "so2_transport.yaml")
    state, programs = check_recipe(spec)
    assert state["s"].shape == (16, 32)
    assert programs["transport"].ports["local"].shape == (10, 32)
    core = build_recipe(spec)
    assert core.recipe_plan["requires"]["rotations"][0] == {
        "lmax": 3,
        "mmax": 1,
        "backend": "fused",
        "edge_sign": 1,
        "frame_field": "edge_rot_mat",
    }
    assert core.embed.rotation is core.requires.rotations[0].backend
    assert "embed.rotation.wigner_inv_rescale" in core.state_dict()
    spec["blocks"]["transport"]["ops"][5][-1]["extra"] = ["C", "C"]
    with pytest.raises(ValueError, match="output names"):
        check_recipe(spec)


def test_v3_bridge_rejects_an_incompatible_layer():
    model = build_model("equiformer_v3", verbose=0)
    layer = model.blocks[0].module.ga
    layer.eps = 1e-6
    with pytest.raises(ValueError, match="default"):
        RecipeAttention(layer)


@pytest.mark.parametrize(
    "by_degree,mmax,indices",
    [
        (True, 2, [0, 1, 1, 1, 2, 2, 2, 2, 2]),
        (False, 1, [0, 1, 2, 3, 4, 3, 4]),
        (False, 0, [0, 1, 2]),
    ],
)
def test_radial_expansion_with_empty_neighborhoods(by_degree, mmax, indices):
    from enerzyme.models.mp.nn.radial_mlp import RadialFunctionExpand

    layer = RadialFunctionExpand(
        [8, 4 * (max(indices) + 1)], lmax=2, mmax=mmax, use_rad_l_parametrization=by_degree
    )
    for edges in (7, 0):
        x = torch.randn(edges, 8)
        actual = layer(x)
        expected = layer.net(x).unflatten(-1, (max(indices) + 1, 4))[:, indices]
        close(actual, expected)
        close(layer(x, compact=True).index_select(1, layer.expand_index), expected)
