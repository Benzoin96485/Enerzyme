"""Numerical, symmetry and training contracts for native declarative Cores."""

import copy
import json
from pathlib import Path

import pytest
import torch
import yaml

from enerzyme.models.presets.scalar import schnet
from enerzyme.models.presets.cartesian_vector import painn
from enerzyme.models.mp.recipe import build_recipe, load_recipe
from enerzyme.models.ff import build_model
from enerzyme.utils.config_handler import YamlHandler

HERE = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipes"


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(56)
        yield


def full_model(spec, optimize):
    params = dict(
        dim_embedding=spec["channels"],
        num_rbf=spec["num_rbf"],
        cutoff_sr=spec["cutoff"],
        max_Za=94,
        recipe=spec,
        optimize=optimize,
    )
    return build_model("recipe", build_params=params, verbose=0)


def assert_equal(x, y):
    torch.testing.assert_close(x, y, atol=1e-10, rtol=1e-10)


def assert_gradients(pairs):
    count = 0
    for a, b in pairs:
        assert (a.grad is None) == (b.grad is None)
        if a.grad is not None:
            assert_equal(a.grad, b.grad)
            count += 1
    assert count


def _native_block_paths(vectors, index):
    # Only the parity tests need to know the original checkpoint layout.
    if vectors:
        return {
            "hidden": f"blocks.{index}.message.interatomic_context_net.0",
            "h": f"blocks.{index}.message.interatomic_context_net.1",
            "mixed": f"blocks.{index}.update.mu_channel_mix",
            "context": f"blocks.{index}.update.intraatomic_context_net.0",
            "coeff": f"blocks.{index}.update.intraatomic_context_net.1",
        }
    return {
        "w0": f"blocks.{index}.message.filter.0",
        "w2": f"blocks.{index}.message.filter.2",
        "h": f"blocks.{index}.message.pre",
        "s1": f"blocks.{index}.update.net.0",
        "delta": f"blocks.{index}.update.net.2",
    }


@pytest.mark.parametrize("file", ["scalar.yaml", "vector.yaml"])
def test_native_parity(file):
    spec = load_recipe(HERE / file)
    c, r, rc = spec["channels"], spec["num_rbf"], spec["cutoff"]
    compiled = build_recipe(spec).double()
    keys = _native_block_paths(spec["vectors"], 0)
    if spec["vectors"]:
        native = painn(c, r, rc, num_interactions=2, shared_filters=True, shared_interactions=True)
        keys["radial"] = "embed.filter_net"
    else:
        native = schnet(
            hidden_channels=c,
            dim_embedding=c,
            num_interactions=1,
            num_rbf=r,
            cutoff_sr=rc,
            output_mode="feature",
        )
    native.double()
    mapped = []
    for key, path in keys.items():
        a = native.get_submodule(path)
        path = next(iter(compiled.recipe_plan["blocks"].values()))["parameters"][key + ".weight"]
        b = compiled.get_submodule(path.rsplit(".", 1)[0])
        b.load_state_dict(a.state_dict(), strict=True)
        mapped.extend(zip(a.parameters(), b.parameters(), strict=True))
    assert len(mapped) == len(list(native.parameters())) == len(list(compiled.parameters()))
    coords = torch.rand(6, 3, dtype=torch.float64) * 2
    x = torch.randn(6, c, dtype=torch.float64)
    i = torch.tensor([0, 0, 1, 2, 3, 4, 1, 0])
    j = torch.tensor([1, 2, 3, 4, 0, 2, 0, 1])
    offsets = torch.zeros(len(i), 3, dtype=torch.float64)
    offsets[-1, 0] = 1.5
    head = torch.randn(c, dtype=torch.float64)
    target = torch.randn_like(coords)

    def run(core):
        pos = coords.clone().requires_grad_(True)
        v = pos[j] + offsets - pos[i]
        d = v.norm(dim=-1)
        basis = torch.exp(-((d[:, None] - torch.linspace(0, rc, r, dtype=d.dtype)) ** 2))
        feats = core.get_output(atom_embedding=x, idx_i_sr=i, idx_j_sr=j, vij_sr=v, Dij_sr=d, rbf=basis)
        e = (feats["atom_feature"] @ head).sum()
        f = -torch.autograd.grad(e, pos, create_graph=True)[0]
        (f - target).square().mean().backward()
        return dict(feats, E=e, Fa=f)

    a, b = run(native), run(compiled)
    assert set(a) == set(b)
    for k in a:
        assert_equal(a[k], b[k])
    assert_gradients(mapped)


@pytest.mark.parametrize("name", ["schnet", "painn"])
def test_default_recipe_parity(name):
    """Exercise the whole default stack, including the force-loss backward."""
    from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules

    ff = YamlHandler(HERE.parent / f"recipe_{name}.yaml").read_yaml().Modelhub.internal_FFs.FF01
    native = build(name).double()
    recipe = build_model(ff.architecture, ff.layers, ff.build_params, verbose=0).double()
    assert recipe.schedule == native.schedule == list(range(len(native.blocks)))
    mapped = []

    def match(source, target, part=None):
        for key, param in target.named_parameters():
            original = source.get_parameter(key)
            # The default PaiNN embed projects all steps in a single affine map.
            rows = ... if part is None else slice(part * len(param), (part + 1) * len(param))
            with torch.no_grad():
                param.copy_(original[rows])
            mapped.append((original, param, rows))

    for i, block in enumerate(recipe.recipe_plan["blocks"].values()):
        paths = _native_block_paths(name == "painn", i)
        if name == "painn":
            paths["radial"] = "embed.filter_net"
        for key, path in paths.items():
            module = block["parameters"][key + ".weight"].rsplit(".", 1)[0]
            match(native.get_submodule(path), recipe.get_submodule(module), i if key == "radial" else None)
    post = list(recipe.post_sequence)
    if name == "schnet":
        readout = post.pop(0).head
        match(native.head.readout[0], readout[0])
        match(native.head.readout[2], readout[1])
    for a, b in zip([*native.pre_sequence, *native.post_sequence], [*recipe.pre_sequence, *post], strict=True):
        assert type(a) is type(b)
        b.load_state_dict(a.state_dict(), strict=True)
        mapped.extend((p, q, ...) for p, q in zip(a.parameters(), b.parameters(), strict=True))
    assert {p for p, _, _ in mapped} == set(native.parameters())
    assert {q for _, q, _ in mapped} == set(recipe.parameters())
    batch = make_batch(random_molecules(19, [6, 4]))
    target = torch.randn_like(batch["Ra"])

    def evaluate(model):
        out = forward(model, batch, torch.float64, train=True)
        (out["E"].square().mean() + (out["Fa"] - target).square().mean()).backward()
        fields = ("E", "Fa", "Ea") + (("Qa", "M2", "E_ele_a", "E_disp_a") if name == "schnet" else ())
        return {key: out[key] for key in fields}

    assert_equal(evaluate(native), evaluate(recipe))
    for p, q, rows in mapped:
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            assert_equal(p.grad[rows], q.grad)


@pytest.mark.parametrize("file", [
    "hybrid.yaml", "angular.yaml", "vector.yaml", "scalar.yaml", "moment_normalization.yaml", "species_feedback.yaml",
    "pair_response.yaml", "mobile_sites.yaml",
])
def test_full_model(file):
    spec = load_recipe(HERE / file)
    a = full_model(spec, False).double()
    b = full_model(spec, True).double()
    b.load_state_dict(a.state_dict(), strict=True)
    if file == "hybrid.yaml":
        assert b.schedule == [0, 0, 1]
        assert b.recipe_plan["blocks"]["local"]["rewrites"] == ["project before sender context", "transport_sum dv"]
        assert b.recipe_plan["requires"]["unit"]
        assert a.recipe_plan["blocks"]["local"]["rewrites"] == []
    pos = torch.rand(6, 3, dtype=torch.float64) * 1.8
    z = torch.tensor([1, 8, 1, 6, 7, 1])
    seg = torch.tensor([0, 0, 0, 0, 1, 1])
    i, j = torch.where((seg[:, None] == seg) & ~torch.eye(len(seg), dtype=torch.bool))

    def run(model, coords, src=i, dst=j):
        out = model(
            dict(
                Ra=coords.detach().clone().requires_grad_(),
                Za=z,
                idx_i=src,
                idx_j=dst,
                batch_seg=seg,
                N=[4, 2],
            )
        )
        return out["E"], out["Fa"]

    ea, fa = run(a.train(), pos)
    eb, fb = run(b.train(), pos)
    assert_equal(ea, eb)
    assert_equal(fa, fb)
    target = torch.randn_like(fa)
    for f in (fa, fb):
        (f - target).square().mean().backward()
    assert_gradients((p, b.get_parameter(k)) for k, p in a.named_parameters())
    b.eval()
    if file == "moment_normalization.yaml":
        # The batch norm now uses its saved statistics for symmetry and finite differences.
        eb, fb = run(b, pos)
    R = torch.linalg.qr(torch.randn(3, 3, dtype=pos.dtype)).Q
    R[:, 0] *= R.det().sign()
    for T in (R, -R):
        e, f = run(b, pos @ T + 3)
        assert_equal(eb, e)
        assert_equal(fb @ T, f)
    e, f = run(b, pos + seg[:, None] * 10.0)
    assert_equal(eb, e)
    assert_equal(fb, f)
    e, f = run(b, pos, i.flip(0), j.flip(0))
    assert_equal(eb, e)
    assert_equal(fb, f)
    _, f = run(b, pos, i[:0], j[:0])
    assert_equal(f, torch.zeros_like(f))
    h = 1.0e-5
    dp = torch.zeros_like(pos)
    dp[1, 2] = h
    fd = -(run(b, pos + dp)[0] - run(b, pos - dp)[0]).sum() / (2 * h)
    torch.testing.assert_close(fd, fb[1, 2], rtol=1.0e-6, atol=1.0e-8)
    assert fb.norm() > 1.0e-7
    assert all(torch.isfinite(p.grad).all() for p in b.parameters() if p.grad is not None)


def _batch(n=5, device="cpu"):
    i, j = torch.where(~torch.eye(n, dtype=torch.bool, device=device))
    return dict(
        Ra=torch.rand(n, 3, dtype=torch.float64, device=device, requires_grad=True),
        Za=torch.arange(n, device=device) % 8 + 1,
        idx_i=i,
        idx_j=j,
        batch_seg=torch.zeros(n, dtype=torch.long, device=device),
        N=[n],
    )


def test_local_cutoffs_prepare_only_discrete_rows_per_geometry(monkeypatch):
    from enerzyme.models.layers import compiled_grad
    from enerzyme.models.mp.graph import EdgeSelectionRequest

    config = YamlHandler(HERE.parent / "recipe_layers_example.yaml").read_yaml()
    params = config.Modelhub.internal_FFs.FF01.build_params
    params.recipe.blocks.far.cutoff = 4.0  # Two near calls share the 3.0 selection.
    model = build_model("recipe", build_params=params, verbose=0).double().train()
    monkeypatch.setattr(compiled_grad, "_SEPARATE_NONZERO", True)
    requests = compiled_grad._vjp_requests(model)
    assert requests == (EdgeSelectionRequest(3.), EdgeSelectionRequest(4.))
    data = _batch(3)
    for end in (4., 2.5, 6.):
        with torch.no_grad():
            data["Ra"].zero_()
            data["Ra"][:, 0] = torch.tensor([0., 1., end])
        edges, topology = compiled_grad._prepare_radius_graph(model, data)
        distance = (data["Ra"][data["idx_i"]] - data["Ra"][data["idx_j"]]).norm(dim=-1)[edges]
        for r in requests:
            rows = topology.root[r.force_cache_key]
            torch.testing.assert_close(rows, torch.where(distance < r.cutoff)[0])


def test_modelhub_roundtrip_and_subgraphs(tmp_path):
    config = YamlHandler(HERE.parent / "recipe_layers_example.yaml").read_yaml()
    ff = config.Modelhub.internal_FFs.FF01
    model = build_model(ff.architecture, build_params=ff.build_params, verbose=0).double()
    assert model.dim_feature_out == 96
    assert model.schedule == [0, 0, 1]
    assert model.blocks[0].cutoff == 3.0 and model.blocks[1].cutoff is None
    data = _batch()
    with torch.no_grad():
        data["Ra"][-1] += torch.tensor([3.65, 0, 0])
    original = model(data)
    saved = YamlHandler(tmp_path / "sorted.yaml")
    saved.write_yaml(config)
    rebuilt = build_model(
        "recipe_v1", build_params=saved.read_yaml().Modelhub.internal_FFs.FF01.build_params, verbose=0
    ).double()
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    assert list(dict(rebuilt.named_parameters())) == list(dict(model.named_parameters()))
    assert json.dumps(model.recipe_plan, sort_keys=True) == json.dumps(rebuilt.recipe_plan, sort_keys=True)
    torch.testing.assert_close(rebuilt(data)["Fa"], original["Fa"])
    with pytest.raises(ValueError, match="disagrees"):
        build_model("recipe", build_params=dict(ff.build_params, recipe=dict(ff.build_params.recipe, channels=17)))


def test_reuse_stops_at_next_forward_and_preserves_parameter_order():
    spec = load_recipe(HERE / "hybrid.yaml")
    first, second = _batch(7), _batch(4)
    reference = full_model(spec, False).double()
    optimized = full_model(spec, True).double()
    optimized.load_state_dict(reference.state_dict(), strict=True)
    assert list(dict(reference.named_parameters())) == list(dict(optimized.named_parameters()))
    for model, expected in ((reference, [42, 42, 12, 12]), (optimized, [42, 12])):
        calls = []
        model.blocks[0].radial.register_forward_hook(lambda mod, args, output: calls.append(args[0].shape[0]))
        for data in (first, second):
            model(data)
        assert calls == expected
    assert optimized.recipe_plan["blocks"]["local"]["cache_radial"]


def test_readout_modes_and_independent_parameters():
    spec = load_recipe(HERE / "scalar.yaml")
    spec["blocks"]["other"] = copy.deepcopy(spec["blocks"]["filter"])
    spec["schedule"] = ["filter", "other", "filter"]
    data = _batch()
    models = [
        full_model(dict(spec, output_mode=mode), True).double() for mode in ("layers", "feature", "sum", "concat")
    ]
    taps = []
    for model in models:
        model.blocks.load_state_dict(models[0].blocks.state_dict())
        model.pre_sequence.load_state_dict(models[0].pre_sequence.state_dict())
        model.head.register_forward_hook(lambda mod, args, out: taps.append(out["atom_feature"]))
        assert model(data)["E"].isfinite().all()
    assert models[0].num_output_blocks == 3
    assert models[0].blocks[0] is not models[0].blocks[1]
    layers, feature, total, concat = taps
    assert_equal(layers[..., -1], feature)
    assert_equal(layers.sum(-1), total)
    assert_equal(layers.transpose(1, 2).flatten(1), concat)


def test_no_transport_fusion_when_branch_is_observed():
    spec = load_recipe(HERE / "hybrid.yaml")
    block = spec["blocks"]["local"]
    block["ops"].append(["observed", "sum_sender", "mv"])
    block["ops"].append(["v_final", "add", "observed", "v_next"])
    block["returns"][1] = "v_final"
    model = build_recipe(spec)
    assert model.recipe_plan["blocks"]["local"]["rewrites"] == ["project before sender context"]


@pytest.mark.parametrize(
    "line,reason",
    [
        (["y", "add", "x", "rbf"], "node and edge"),
        (["y", "linear", "v", "C"], "bias requires 0e"),
        (["y", "silu", "v"], "needs 0e"),
        (["y", "sum_receiver", "x"], "needs edge"),
        (["y", "dot", "x", "v"], "matching non-scalar"),
        (["y", "python", "x"], "unknown operation"),
        (["y", "linear", "missing", "C"], "undefined input"),
        (["v", "linear", "x", "C"], "duplicate"),
        (["v.weight", "linear", "x", "C"], "invalid"),
        ([["a", "a"], "split", "x"], "duplicate split"),
        (["y", "linear", "x", True], "invalid channel"),
        (["y", "norm", "v", -1], "positive"),
        (["y", "couple", "v", "v", 3], "invalid coupling"),
        (["y", "add", "v"], "wrong operand count"),
        (["y", "mean_receiver", []], "undefined input"),
    ],
)
def test_wrong_types_and_symbols(line, reason):
    spec = load_recipe(HERE / "hybrid.yaml")
    spec["channels"] = spec["num_rbf"]  # shape equality cannot hide a domain error
    spec["blocks"]["local"]["ops"].insert(0, line)
    with pytest.raises(ValueError, match=r"blocks\.local.*ops\[0\].*" + reason):
        build_recipe(spec)


def test_reject_odd_energy_mixed_graphs_and_duplicate_keys(tmp_path):
    spec = load_recipe(HERE / "angular.yaml")
    with pytest.raises(ValueError, match="subgraphs"):
        spec["blocks"]["exchange"]["cutoff"] = 2.0
        build_recipe(spec)
    spec = load_recipe(HERE / "hybrid.yaml")
    block = spec["blocks"]["couple"]
    block["ops"].extend([["axial", "couple", "u", "v", 1], ["pseudo", "couple", "axial", "v", 0]])
    block["returns"][0] = "pseudo"
    with pytest.raises(ValueError, match="0o"):
        build_recipe(spec)
    p = tmp_path / "bad.yaml"
    p.write_text("schema: 1\nschema: 2")
    with pytest.raises(ValueError, match="duplicate"):
        load_recipe(p)
    p.write_text("x: !!python/object/new:tuple []")
    with pytest.raises(yaml.YAMLError):
        load_recipe(p)


def test_json_scientific_notation_round_trip(tmp_path):
    path = tmp_path / "numeric.json"
    path.write_text('{"small": 1e-12, "large": -2.5E3, "quoted": "1e-12"}')
    assert load_recipe(path) == {"small": 1e-12, "large": -2500.0, "quoted": "1e-12"}
    path.write_text('{"eps": 1e-12, "eps": 1e-15}')
    with pytest.raises(ValueError, match="duplicate"):
        load_recipe(path)


def test_json_schema_and_cli(monkeypatch, capsys):
    from enerzyme.models.mp.recipe.__main__ import main

    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((HERE / "recipe.schema.json").read_text())
    for path in HERE.glob("*.yaml"):
        jsonschema.validate(load_recipe(path), schema)
    path = str(HERE / "angular.yaml")
    monkeypatch.setattr("sys.argv", ["recipe", path])
    main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["plan"]["blocks"]["exchange"]["program"]["ports"]["response"]["irrep"] == "1o"
    monkeypatch.setattr("sys.argv", ["recipe", path, "--modelhub", "--reference"])
    main()
    entry = yaml.safe_load(capsys.readouterr().out)["Modelhub"]["internal_FFs"]["FF01"]
    model = build_model(entry["architecture"], build_params=entry["build_params"], verbose=0)
    assert not model.recipe_plan["optimize"]
    assert model.recipe_spec == plan["recipe"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA gated transport in the compiled recipe")
def test_md_kernel_in_optimized_recipe(monkeypatch):
    pytest.importorskip("triton")
    from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
    from enerzyme.models.mp.ops import gated_vector

    spec = dict(load_recipe(HERE / "hybrid.yaml"), channels=32)
    eager, fast = [full_model(spec, opt).double().cuda().eval().requires_grad_(False) for opt in (False, True)]
    fast.load_state_dict(eager.state_dict())
    calls = []
    backend = gated_vector._cuda_backend()

    def record(*args):
        result = backend(*args)
        assert result is not None
        calls.append(args[0].shape)
        return result

    monkeypatch.setattr(gated_vector, "_cuda_backend", lambda: record)
    data = _batch(48, device="cuda")
    original = eager(data)
    with md_inference_kernels():
        actual = fast(data)
    for key in ("E", "Fa"):
        torch.testing.assert_close(actual[key], original[key], atol=1e-8, rtol=1e-8)
    assert calls == [(48, 3, 32)] * 2


def test_projection_across_triplets_keeps_checkpoint_keys():
    spec = load_recipe(HERE / "scalar.yaml")
    spec["schedule"] *= 2
    spec["blocks"]["filter"] = {
        "ops": [
            ["r", "linear", "rbf", "C"],
            ["triplet", "incoming", "r"],
            ["projected", "linear", "triplet", "C"],
            ["logits", "sum_triplets", "projected"],
            ["attention", "softmax_receiver", "logits"],
            ["x_i", "receiver", "x"],
            ["value", "linear", "x_i", "C"],
            ["message", "mul", "attention", "value"],
            ["filtered", "mul", "window", "message"],
            ["out", "mean_receiver", "filtered"],
        ],
        "returns": ["out"],
    }
    a, b = [full_model(spec, opt).double() for opt in (False, True)]
    assert b.recipe_plan["blocks"]["filter"]["rewrites"] == [
        "project before incoming projected",
        "project before receiver value",
    ]
    b.load_state_dict(a.state_dict(), strict=True)
    assert list(dict(a.named_parameters())) == list(dict(b.named_parameters()))
    data = _batch()
    expected, actual = a(data), b(data)
    for k in ("E", "Fa"):
        assert_equal(expected[k], actual[k])
    for out in (expected, actual):
        out["Fa"].square().sum().backward()
    assert_gradients((param, b.get_parameter(key)) for key, param in a.named_parameters())


@pytest.mark.parametrize("version", [1, 2])
def test_training_writes_plan_and_loadable_checkpoint(tmp_path, monkeypatch, capsys, version):
    from enerzyme.models.mp.recipe.__main__ import main
    from enerzyme.train import FFTrain
    from enerzyme.tasks.trainer import _load_state_dict

    monkeypatch.chdir(HERE.parents[2] / "example/L3-COMT-aselmdb-smoke")
    config = Path("config/train_otf_batch_recipe.yaml")
    if version == 2:
        source = yaml.safe_load(config.read_text())
        monkeypatch.setattr("sys.argv", ["recipe", str(HERE / "equivariant_attention.yaml"), "--modelhub"])
        main()
        source.update(yaml.safe_load(capsys.readouterr().out))
        config = tmp_path / "attention.yaml"
        config.write_text(yaml.safe_dump(source))
    training = FFTrain(str(config), str(tmp_path))
    training.train_all()
    folder = tmp_path / "FF01-recipe"
    saved = json.loads((folder / "recipe_plan.json").read_text())
    assert saved["plan"]["schema"] == version
    assert saved["plan"]["schedule"] == ([0, 0, 1] if version == 1 else [0])
    assert saved["recipe"]["channels"] == (32 if version == 1 else 64)
    params = YamlHandler(tmp_path / "config.yaml").read_yaml().Modelhub.internal_FFs.FF01.build_params
    data = _batch()
    models = []
    for opt in (True, False):
        model = build_model("recipe", build_params=dict(params, optimize=opt), verbose=0).double().eval()
        _load_state_dict(model, torch.device("cpu"), folder / "model_best.pth", inference=True)
        models.append(model)
    for key in ("E", "Fa"):
        assert_equal(models[0](data)[key], models[1](data)[key])


def test_axial_linear_matches_vector_projections():
    spec = load_recipe(HERE / "vector.yaml")
    spec["blocks"] = {
        "axial": {
            "ops": [
                ["v_j", "sender", "v"],
                ["filtered", "axial_linear", "v_j", "C"],
                ["out", "sum_receiver", "filtered"],
            ],
            "returns": ["x", "out"],
        }
    }
    spec["schedule"] = ["axial"]
    core = build_recipe(spec).double()
    layer = core.blocks[0].fn.op_filtered
    vec = torch.randn(24, 3, dtype=torch.float64, requires_grad=True)
    x = torch.randn(24, 3, spec["channels"], dtype=vec.dtype)
    idx = torch.arange(len(x))
    ctx = core.context(dict(atom_embedding=x[:, 0], idx_i_sr=idx, idx_j_sr=idx, vij_sr=vec))
    unit = ctx.unit().unsqueeze(-1)
    parallel = unit * (unit * x).sum(1, keepdim=True)
    expected = parallel @ layer.weight[0] + (x - parallel) @ layer.weight[1]
    actual = layer(x, ctx.edge_rotation(1).wigner)
    assert_equal(actual, expected)
    for source in (vec, layer.weight):
        grads = [torch.autograd.grad(t.square().sum(), source, retain_graph=True)[0] for t in (actual, expected)]
        assert_equal(*grads)
