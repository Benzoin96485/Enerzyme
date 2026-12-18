"""Match the full EquiformerV3, including its degree seed and gated S² feed-forward paths."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from enerzyme.models.equiformer_v3.recipe import RecipeAttention
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.utils.config_handler import YamlHandler
from scripts.core_harness import build, forward, make_batch, random_molecules

CONFIG = Path(__file__).resolve().parents[1] / "enerzyme" / "config" / "recipe_equiformer_v3.yaml"


def _native_name(name):
    if not name.startswith("blocks."):
        return name
    _, index, local = name.split(".", 2)
    op, key = local.removeprefix("fn.op_").split(".", 1)
    if index == "0":
        prefix = "embed" if op == "projection" else "embed.degree"
        return f"{prefix}.{op}.{key}"
    if op == "norm":
        return f"head.norm.{key}"
    block = f"blocks.{int(index) - 1}.module"
    if op in ("norm_1", "norm_2"):
        return f"{block}.{op}.{key}"
    ffn = {
        "up": "so3_linear_1",
        "scalar_mlp": "scalar_mlp.0.linear",
        "gate": "grid_mlp.gating_linear",
        "grid_linear_1": "grid_mlp.grid_linear_1",
        "grid_linear_2": "grid_mlp.grid_linear_2",
        "down": "so3_linear_2",
    }
    if op in ffn:
        return f"{block}.ffn.{ffn[op]}.{key}"
    return f"{block}.ga.{RecipeAttention.native_name(local)}"


@torch.no_grad()
def _match(native, recipe):
    state = native.state_dict()
    mapping = {key: _native_name(key) for key in recipe.state_dict()}
    # The two fixed S² transforms live in separate, nonpersistent recipe buffers.
    for i, block in enumerate(recipe.blocks[1:]):
        for op, key in ((block.fn.op_grid, "to_grid_mat"), (block.fn.op_coefficients, "from_grid_mat")):
            torch.testing.assert_close(op.matrix, state.pop(f"blocks.{i}.module.ffn.so3_grid.{key}"))
    assert set(mapping.values()) == set(state)
    recipe.load_state_dict({k: state[v] for k, v in mapping.items()}, strict=True)
    pairs = [(native.get_parameter(mapping[k]), param) for k, param in recipe.named_parameters()]
    assert {p for p, _ in pairs} == set(native.parameters())
    assert len(pairs) == len(set(native.parameters()))
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(83)
        native = build("equiformer_v3").double().to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
            params = dict(ff.build_params, optimize=optimize)
            recipe = build(ff.architecture, ff.layers, params).double().to(device)
            assert recipe.feature_spec == native.feature_spec
            blocks = recipe.recipe_plan["blocks"]
            assert ("zonal_inverse global_value" in blocks["seed"]["rewrites"]) == optimize
            for block in ("first", "final"):
                assert ("rotated_sum aggregate" in blocks[block]["rewrites"]) == optimize
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


@pytest.mark.parametrize("optimize", [False, True])
def test_merge_initialization_only_scales_the_three_intended_weights(optimize):
    ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
        scaled = build("recipe", ff.layers, dict(ff.build_params, optimize=optimize))
        for block in ff.build_params.recipe.blocks.values():
            for item in block.ops:
                for op in item.get("sequence", []) if isinstance(item, dict) else [item]:
                    if isinstance(op[-1], dict):
                        for key in ("scalar_gain", "output_gain"):
                            if key in op[-1]:
                                op[-1][key] = 1
        torch.random.default_generator.manual_seed(73)
        plain = build("recipe", ff.layers, dict(ff.build_params, optimize=optimize))
    with torch.no_grad():
        for block in plain.blocks[1:]:
            block.fn.op_rad_func.net[-1].weight.div_(2**0.5)
            block.fn.op_so2_linear_2.fc_m0.weight[: ff.build_params.dim_embedding].div_(2**0.5)
            block.fn.op_down.weight[0].div_(2**0.5)
    torch.testing.assert_close(scaled.state_dict(), plain.state_dict())


def _batch(case, device):
    mols = random_molecules(108, [1] if case == "isolated" else [5, 4, 1])
    if case == "sparse":
        for mol in mols:
            mol["Ra"] *= 2
    batch = make_batch(mols)
    if case == "asymmetric":
        keep = batch["idx_i"] < batch["idx_j"]
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][keep]
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {
        k: out[k].detach()
        for k in ("atom_embedding", "rbf", "atom_sphere_feature", "atom_feature", "Ea", "E", "Fa")
    }


def _assert_match(expected, actual, pairs):
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    for p, q in pairs:
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("case", ["batch", "sparse", "isolated", "asymmetric"])
def test_recipe_equiformer_v3(models, case):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    expected = _evaluate(native, batch)
    sphere = expected["atom_sphere_feature"]
    assert sphere.shape == (len(batch["Ra"]), 9, 64)
    torch.testing.assert_close(expected["atom_feature"], sphere[:, 0])
    if case == "isolated":
        assert not expected["rbf"].numel() and not expected["Fa"].count_nonzero()
    else:
        assert expected["Fa"].norm() > 0 and sphere[:, 1:].norm() > 0
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            _assert_match(expected, _evaluate(recipe, batch), pairs)


@pytest.mark.parametrize("mmax", [0, 1])
def test_equiformer_v3_truncated_orders(models, mmax):
    """The seed stays zonal and the FFN keeps all degrees when attention drops orders."""
    from enerzyme.models.equiformer_v3.defaults import DEFAULT_LAYER_PARAMS

    device = next(models[0].parameters()).device
    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    next(layer for layer in layers if layer["name"] == "Core")["params"]["mmax"] = mmax
    ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
    ff.build_params.recipe.sphere.mmax = mmax
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(107)
        native = build("equiformer_v3", layers).double().to(device)
        recipe = build(ff.architecture, ff.layers, ff.build_params).double().to(device)
        pairs = _match(native, recipe)
    batch = _batch("asymmetric", device)
    expected = _evaluate(native, batch)
    assert expected["atom_sphere_feature"][:, 4:].norm() > 0
    _assert_match(expected, _evaluate(recipe, batch), pairs)


def test_equiformer_v3_external_fields(models):
    """Isolate angular and envelope derivatives by holding the distance expansion fixed."""
    from enerzyme.models.mp.equivariant.rotation import init_edge_rot_mat

    native, variants = models
    data = forward(native, _batch("asymmetric", next(native.parameters()).device), torch.double)
    inputs = {k: data[k].detach() for k in ("Za", "idx_i_sr", "idx_j_sr", "Dij_sr", "atom_embedding", "rbf")}
    vec = data["vij_sr"].detach().requires_grad_()
    window = torch.linspace(0.1, 0.9, len(vec), device=vec.device, dtype=vec.dtype).view(-1, 1).requires_grad_()
    block = native.blocks[-1].module
    weights = [
        native.embed.degree.rad_func.net[0].weight,
        block.ga.alpha_dot,
        block.ffn.scalar_mlp[0].linear.weight,
        block.ffn.grid_mlp.gating_linear.weight,
    ]

    def response(model, params, explicit):
        # The explicit frame deliberately reverses the implicit direction.
        frame = init_edge_rot_mat(-vec) if explicit else None
        out = model.get_output(
            **inputs, vij_sr=vec if explicit else -vec, edge_rot_mat=frame, edge_envelope_weight=window
        )
        high = out["atom_sphere_feature"][:, 1:]
        dv, dw = torch.autograd.grad(high.sum(), (vec, window), create_graph=True)
        mixed = torch.autograd.grad(dv.square().mean() + dw.square().mean(), params)
        return high, dv, dw, *mixed

    expected = response(native, weights, False)
    assert all(t.norm() > 0 for t in expected)
    for recipe, pairs in variants:
        mapped = dict(pairs)
        actual = response(recipe, [mapped[p] for p in weights], True)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
