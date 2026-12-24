"""Full local-frame pipeline parity, including the optional learned frame reduction."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from enerzyme.models.leftnet import DEFAULT_LAYER_PARAMS
from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.recipe import build_recipe, check_recipe, load_recipe
from enerzyme.utils.config_handler import YamlHandler
from ..helpers.recipe_frames import copy_frame_layers
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules


CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_leftnet.yaml"


@pytest.fixture(scope="module", params=[("cpu", "l2"), ("cpu", "frame"), ("cuda", "l2"), ("cuda", "frame")])
def models(request):
    device, mode = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    layers[3]["params"]["fte_scalarization"] = mode
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(108)
        ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
        if mode == "frame":
            # Test width expressions on a second model size.
            ff.build_params.update(dim_embedding=16, num_rbf=6)
            for block in ff.build_params.recipe.blocks.values():
                for op in block["ops"]:
                    if op[0] == "length":
                        op[1:] = ["frame_reduce", "a", "node_frame"]
        params = {k: v for k, v in ff.build_params.items() if k != "recipe"}
        native = build("leftnet", layers, params).double().to(device)
        variants = []
        for optimize in (False, True):
            params = dict(ff.build_params, optimize=optimize)
            recipe = build(ff.architecture, ff.layers, params).double().to(device)
            pairs = copy_frame_layers(native, recipe)
            assert {p for p, _ in pairs} == set(native.parameters())
            assert {q for _, q in pairs} == set(recipe.parameters())
            assert [len(g) for g in explain_layers(recipe)["projections"]] == ([5] if optimize else [])
            variants.append((recipe, pairs))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(case, device):
    mols = random_molecules(17, [1] if case == "isolated" else [5, 4, 1], density=0.14)
    if case == "sparse":
        for mol in mols:
            mol["Ra"] *= 2.5
    if case == "mirror":
        for i, mol in enumerate(mols):
            mol["Ra"][:, 0] *= -1
            mol["Ra"] += 2 * i
    batch = make_batch(mols)
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.float64, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("atom_feature", "atom_vector_feature", "rbf", "Ea", "E", "Fa")}


@pytest.mark.parametrize("case", ["batch", "mirror", "sparse", "isolated"])
def test_leftnet_recipe(models, case):
    native, variants = models
    device = next(native.parameters()).device
    batch = _batch(case, device)
    expected = _evaluate(native, batch)
    if case == "isolated":
        assert native.embed.radial.net[0].weight.grad is None
        assert not expected["rbf"].numel() and not expected["Fa"].count_nonzero()
    else:
        assert expected["Fa"].norm() > 0 and expected["atom_vector_feature"].norm() > 0
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            actual = _evaluate(recipe, batch)
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


def _spec():
    params = load_recipe(CONFIG)["Modelhub"]["internal_FFs"]["FF01"]["build_params"]
    return dict(params["recipe"], channels=128, num_rbf=32, cutoff=5.0)


def test_frame_response_and_cross_molecule_guard():
    spec = load_recipe(CONFIG.parent / "recipes/frame_response.yaml")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(53)
        core = build_recipe(spec).double()
        embedding = torch.randn(7, 32, dtype=torch.double)
        pos = torch.randn(7, 3, dtype=torch.double, requires_grad=True)
        batch = torch.tensor([0, 0, 0, 0, 1, 1, 1])
        i = torch.tensor([0, 0, 1, 1, 2, 2, 4, 5])
        j = torch.tensor([1, 2, 0, 3, 0, 3, 5, 6])
        rbf = torch.rand(i.shape[0], 16, dtype=torch.double)

    def run(coords, senders):
        vectors = coords[senders] - coords[i]
        return core.get_output(
            atom_embedding=embedding,
            Ra=coords,
            batch_seg=batch,
            rbf=rbf,
            idx_i_sr=i,
            idx_j_sr=senders,
            vij_sr=vectors,
            Dij_sr=vectors.norm(dim=-1),
        )["atom_feature"]

    assert core.recipe_plan["blocks"]["response"]["cache_radial"]
    output = run(pos, j)
    reflected = run(-pos + batch[:, None] * 4.0, j)
    torch.testing.assert_close(output, reflected)
    gradient = torch.autograd.grad(output.square().sum(), pos, create_graph=True)[0]
    assert gradient.isfinite().all() and gradient.norm() > 0
    gradient.square().sum().backward()
    assert all(p.grad.isfinite().all() and p.grad.norm() > 0 for p in core.parameters())
    j = j.clone()
    j[0] = 4
    with pytest.raises(ValueError, match="inside one molecule"):
        run(pos, j)


@pytest.mark.parametrize(
    "field, value",
    [
        ("local_frame", {"center": "molecule", "eps": 0}),
        ("local_frame", {"center": "global", "eps": 1e-10}),
        ("output_features", {"atom_feature": "weights"}),
        ("output_features", {"edge_feature": "weights"}),
        ("output_features", {"hidden_feature": "undefined"}),
    ],
)
def test_frame_options(field, value):
    with pytest.raises(ValueError, match=field):
        check_recipe({**_spec(), field: value})


@pytest.mark.parametrize(
    "op, pattern",
    [
        (["bad", "linear_no_bias", "edge_frame", "C"], "local frame"),
        (["bad", "scale", "node_frame", 2], "local frame"),
        (["bad", "frame_reduce", "v", "edge_frame"], "node frame"),
        (["bad", "frame_reduce", "v", "node_frame", {"projection_smoothing": -1.}], "projection_smoothing"),
        (["bad", "frame_reduce", "v", "node_frame", {"proj_smoothing": .2}], "projection_smoothing"),
        (["bad", "frame_pair", "v", "edge_frame",
          {"order": "sender_receiver", "normalize": False, "projection_smoothing": True}], "projection_smoothing"),
        (["bad", "frame_pair", "v", "node_frame", {}], "edge frame"),
        (["bad", "frame_pair", "v", "edge_frame", {"order": "sender_receiver", "normalize": 1}], "normalize"),
        (["bad", "layer_norm", "x", {"affine": 0}], "affine"),
    ],
)
def test_frame_type_errors(op, pattern):
    spec = _spec()
    spec["blocks"]["environment"]["ops"].insert(0, op)
    with pytest.raises(ValueError, match=pattern):
        check_recipe(spec)
