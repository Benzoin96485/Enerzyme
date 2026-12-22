"""Compare the two eSCN SO(2) branches and S² updates with the native model."""

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules


CONFIG = Path(__file__).resolve().parents[1] / "enerzyme" / "config" / "recipe_escn.yaml"


@torch.no_grad()
def _match(native, recipe):
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(key)) for key, p in source.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    copy(native.embed.sphere_proj, recipe.blocks[0].fn.op_seed)
    for block, target in zip(native.blocks, recipe.blocks[1:], strict=True):
        layer, fn = block.module, target.fn
        message = layer.message_block
        edge = message.edge_block
        copy(edge.fc1_dist, fn.op_dist)
        copy(edge.source_embedding, fn.op_source)
        copy(edge.target_embedding, fn.op_target)
        copy(edge.fc1_edge_attr, fn.op_edge_proj)
        for key, branch in (("src", message.so2_block_source), ("dst", message.so2_block_target)):
            for name in ("fc1_dist0", "fc1_m0", "fc2_m0"):
                copy(getattr(branch, name), getattr(fn, f"op_{key}_{name}"))
            for order, conv in enumerate(branch.so2_conv, 1):
                for name in ("fc1_dist", "fc1_r", "fc2_r", "fc1_i", "fc2_i"):
                    copy(getattr(conv, name), getattr(fn, f"op_{key}_m{order}_{name}"))
        for name in ("fc1_sphere", "fc2_sphere", "fc3_sphere"):
            copy(getattr(layer, name), getattr(fn, "op_" + name))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(24)
        native = build("escn").double().to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
            params = dict(ff.build_params, optimize=optimize)
            recipe = build(ff.architecture, ff.layers, params).double().to(device)
            assert recipe.schedule == [0, 1, 2]
            assert [len(g) for g in explain_layers(recipe)["projections"]] == ([2] if optimize else [])
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(case, device):
    mols = random_molecules(108, [1] if case == "isolated" else [5, 4, 1])
    if case == "sparse":
        for mol in mols:
            mol["Ra"] *= 2
    batch = make_batch(mols)
    if case == "asymmetric":
        # A bidirectional neighbor list can conceal a swapped sender and receiver.
        keep = batch["idx_i"] < batch["idx_j"]
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][keep]
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    force_error = (out["Fa"] - batch["Ra"].cos()).square().mean()
    (out["E"].square().mean() + force_error).backward()
    return {
        k: out[k].detach()
        for k in ("atom_embedding", "rbf", "atom_feature", "atom_sphere_feature", "Ea", "E", "Fa")
    }


def _assert_match(expected, actual, pairs):
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    for p, q in pairs:
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("case", ["batch", "sparse", "isolated", "asymmetric"])
def test_escn_recipe(models, case):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    expected = _evaluate(native, batch)
    sphere = expected["atom_sphere_feature"]
    assert sphere.shape == (len(batch["Ra"]), 9, 64)
    torch.testing.assert_close(expected["atom_feature"], sphere[:, 0])
    if case == "isolated":
        assert not expected["rbf"].numel() and not expected["Fa"].count_nonzero()
        for block in native.blocks:
            grad = block.module.message_block.edge_block.fc1_dist.weight.grad
            assert grad is not None and not grad.count_nonzero()
    else:
        assert expected["Fa"].norm() > 0 and sphere[:, 1:].norm() > 0
        for layer in native.blocks:
            assert layer.module.message_block.edge_block.fc1_dist.weight.grad.norm() > 0
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            _assert_match(expected, _evaluate(recipe, batch), pairs)


def test_escn_truncated_orders(models):
    """Drop m=2 on edges. The inverse stays unscaled and recovers the full node sphere."""
    from enerzyme.models.escn.defaults import DEFAULT_LAYER_PARAMS
    from enerzyme.models.mp.recipe import load_recipe

    device = next(models[0].parameters()).device
    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    next(layer for layer in layers if layer["name"] == "Core")["params"]["mmax"] = 1
    ff = load_recipe(CONFIG)["Modelhub"]["internal_FFs"]["FF01"]
    spec = ff["build_params"]["recipe"]
    spec["sphere"]["mmax"] = 1
    # Editing the anchored sequence changes both independent layers.
    interaction = spec["blocks"]["first"]["ops"][0]
    assert interaction is spec["blocks"]["residual"]["ops"][0]
    ops = []
    for output, kind, *args in interaction["sequence"]:
        if kind == "so2_split":
            output = output[:2]
        elif kind == "so2_merge":
            args = args[:2]
        elif "_m2_" in (output[0] if isinstance(output, list) else output):
            continue
        ops.append([output, kind, *args])
    interaction["sequence"] = ops

    batch = _batch("asymmetric", device)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        native = build("escn", layers).double().to(device)
        recipe = build("recipe", ff["layers"], ff["build_params"]).double().to(device)
        pairs = _match(native, recipe)
    expected = _evaluate(native, batch)
    assert expected["atom_sphere_feature"][:, 4:].norm() > 0
    _assert_match(expected, _evaluate(recipe, batch), pairs)


def test_escn_sphere_states(models):
    """Check both layer boundaries before the residual and scalar projection can obscure an error."""
    native, variants = models
    batch = _batch("asymmetric", next(native.parameters()).device)

    def capture(model, modules):
        values = []

        def record(module, args, state):
            sphere = state.equi.embedding if state.equi is not None else state.aux["s"]
            values.append(sphere.detach())

        with ExitStack() as hooks:
            for module in modules:
                hooks.enter_context(module.register_forward_hook(record))
            forward(model, batch, torch.double)
        return values

    states = capture(native, [native.embed, *native.blocks])
    assert len(states) == 3 and not states[0][:, 1:].count_nonzero()
    assert all(s[:, 1:].norm() > 0 for s in states[1:])
    for recipe, _ in variants:
        torch.testing.assert_close(capture(recipe, recipe.blocks), states, atol=1e-10, rtol=1e-10)


def test_escn_rotation(models):
    _, variants = models
    recipe = variants[-1][0]
    batch = _batch("batch", next(recipe.parameters()).device)
    rotation = batch["Ra"].new_tensor([[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
    direct = forward(recipe, batch, torch.double)
    rotated = forward(recipe, {**batch, "Ra": batch["Ra"] @ rotation}, torch.double)
    torch.testing.assert_close(rotated["E"], direct["E"], atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(rotated["Fa"], direct["Fa"] @ rotation, atol=1e-8, rtol=1e-8)


def test_escn_angular_derivatives(models):
    """Hold the radial basis fixed to isolate the gradient through the edge frames."""
    from enerzyme.models.mp.equivariant.rotation import init_edge_rot_mat

    native, variants = models
    batch = _batch("asymmetric", next(native.parameters()).device)
    data = forward(native, batch, torch.double)
    inputs = {k: data[k].detach() for k in ("Za", "idx_i_sr", "idx_j_sr", "Dij_sr", "atom_embedding", "rbf")}
    vec = data["vij_sr"].detach().requires_grad_()

    # Only the second layer sees anisotropic inputs. Its complex paths
    # have very small gradients if tested through scalar energies alone.
    message = native.blocks[1].module.message_block
    weights = [
        projection.weight
        for branch in (message.so2_block_source, message.so2_block_target)
        for conv in branch.so2_conv
        for projection in (conv.fc2_r, conv.fc2_i)
    ]

    def angular(model, parameters, explicit):
        # The explicit frame deliberately reverses the implicit bond direction.
        if explicit:
            out = model.get_output(**inputs, vij_sr=vec, edge_rot_mat=init_edge_rot_mat(-vec))
        else:
            out = model.get_output(**inputs, vij_sr=-vec)
        high = out["atom_sphere_feature"][:, 1:]
        return high, torch.autograd.grad(high.sum(), (vec, *parameters))

    expected = angular(native, weights, False)
    assert all(g.norm() > 0 for g in expected[1])
    for recipe, pairs in variants:
        mapping = dict(pairs)
        for explicit in (False, True):
            actual = angular(recipe, [mapping[p] for p in weights], explicit)
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-9)


def test_escn_grid_and_projection_replay(models):
    """Use synthetic timings to exercise a joint plan regardless of device speed."""
    native, variants = models
    recipe, pairs = variants[-1]
    batch = _batch("batch", next(native.parameters()).device)
    expected = _evaluate(native, batch)
    compile_layers(recipe, policy=FusionPolicy(algebra=True, max_variants=64))
    with trace_fusions() as events:
        _evaluate(recipe, batch)
    joint = next(
        e
        for e in events
        if e["workload"].get("operations", []).count("grid_after_concat") == 2
        and "radial_projection" in e["workload"]["operations"]
    )
    record = dict(joint, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    profile = dict(format=FORMAT, records=[record], max_variants=64, algebra=True)
    compile_layers(recipe, policy=FusionPolicy(profile))
    with trace_fusions() as replay:
        actual = _evaluate(recipe, batch)
    compile_layers(recipe, enabled=False)
    assert [e["workload"] for e in replay if e["selected"]] == [joint["workload"]]
    _assert_match(expected, actual, pairs)
