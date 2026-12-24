"""Original DimeNet with a learned bilinear angular filter and seven output taps."""

from copy import deepcopy

import pytest
import torch

from ..helpers.recipe_line import CONFIG, check_values, evaluate, images, models, schema
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline


def _map(native, recipe, copy):
    for readout, program in zip(native.head.readouts, recipe.blocks, strict=True):
        copy(readout.dense_rbf, program.fn.op_read_rbf)
    seed = recipe.blocks[0].fn
    copy(native.embed.embedding.dense_rbf, seed.op_dense_rbf)
    copy(native.embed.embedding.dense, seed.op_dense)
    for block, program in zip(native.blocks, recipe.blocks[1:], strict=True):
        layer, fn = block.interaction, program.fn
        for name in ("dense_rbf", "dense_sbf", "dense_ji", "dense_kj", "final_before_skip"):
            copy(getattr(layer, name), getattr(fn, "op_" + name))
        copy(layer.W, fn.op_paths.weight)
        for residual, first, second in (
            (layer.layers_before_skip[0], fn.op_before1, fn.op_before2),
            (layer.layers_after_skip[0], fn.op_after1, fn.op_after2),
            (layer.layers_after_skip[1], fn.op_after3, fn.op_after4),
        ):
            copy(residual.dense1, first)
            copy(residual.dense2, second)


def _models():
    return models("dimenet", _map)


def test_dimenet_recipe():
    native, variants = _models()
    for sizes in ([5, 3, 1], [2], [1]):
        batch = make_batch(random_molecules(23, sizes))
        out = check_values(native, variants, batch)
        assert out["atom_feature"].shape == (sum(sizes), 128, 7)
        assert out["triplet_rbf"].shape == (out["rbf"].shape[0], 7, 6)
        for block in native.blocks:
            grad = block.interaction.W.grad
            if max(sizes) > 2:
                assert grad.norm() > 0
            else:
                assert grad is None
    check_values(native, variants, images())


def test_dimenet_recipe_compiles():
    native, variants = _models()
    check_values(native, variants[1:], make_batch(random_molecules(23, [5, 3, 1])), compiled=True)


def test_bilinear_sum_replay():
    _, variants = _models()
    model = variants[1][0]
    assert all("bilinear_sum" not in c["operations"] for c in explain_rewrites(model)["candidates"])
    for sizes in ([5, 3, 1], [2], [1]):
        batch = make_batch(random_molecules(23, sizes))
        compile_layers(model, policy=FusionPolicy(algebra=True))
        with trace_fusions() as events:
            expected = evaluate(model, batch)
        grads = [p.grad for p in model.parameters()]
        row = next(r for r in events if r["workload"]["operations"] == ["bilinear_sum"] * 6)
        layout = row["workload"]["layout"]
        assert row["workspace_bytes"] == sum(e + t for e, t in layout[1:]) * 8 * 128 * batch["Ra"].element_size()
        record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
        compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
        with trace_fusions() as trace:
            actual = evaluate(model, batch)
        assert any(r["selected"] and r["workload"] == row["workload"] for r in trace)
        torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
        torch.testing.assert_close([p.grad for p in model.parameters()], grads, atol=1.e-9, rtol=1.e-9)


@pytest.mark.parametrize("architecture", ["dimenet", "dimenet++"])
@pytest.mark.parametrize("recipe", [False, True])
def test_path_radial_provider(architecture, recipe):
    if recipe:
        name = architecture.replace("++", "pp")
        model = build("recipe", *recipe_pipeline(CONFIG / f"recipe_{name}.yaml"))
        old_path = "embed.geometry.spherical"
    else:
        model = build(architecture)
        old_path = "embed.basis"
    model = model.double()
    provider_index = model._direct_inputs["triplet_rbf"]
    prefix = f"pre_sequence.{provider_index}.basis"
    state = model.state_dict()
    assert not any(k.startswith(old_path + ".") for k in state)
    old = {name.replace(prefix, old_path): value for name, value in state.items()}
    assert old_path + ".zeros" in old
    restored = deepcopy(model)
    restored.load_state_dict(old, strict=True)
    provider = restored.pre_sequence[provider_index]
    assert (restored.embed.geometry.spherical if recipe else restored.embed.basis) is provider.basis
    batch = make_batch(random_molecules(23, [4, 2]))
    fields = restored.pre_sequence(batch)
    direct = {k: fields[k] for k in ("atom_embedding", "rbf", "Dij_sr", "vij_sr", "idx_i_sr", "idx_j_sr")}
    rows = fields["triplet_rbf"]
    assert rows.shape == (len(fields["rbf"]), 7, 6)
    torch.testing.assert_close(rows, provider.basis.radial(fields["Dij_sr"]))
    calls = []
    with provider.register_forward_hook(lambda *args: calls.append(1)):
        expected = restored.get_output(**direct)
        supplied = restored.get_output(**direct, triplet_rbf=rows)
        changed = restored.get_output(**direct, triplet_rbf=torch.zeros_like(rows))
    assert len(calls) == 1
    torch.testing.assert_close(expected, supplied)
    assert not torch.equal(expected["atom_feature"], changed["atom_feature"])
    with pytest.raises(ValueError, match="triplet_rbf"):
        restored.get_output(**direct, triplet_rbf=rows.flatten(1))
    if not recipe:
        expected = evaluate(restored, batch)
        gradients = [p.grad for p in restored.parameters()]
        actual = evaluate(restored, batch, compiled=True)
        torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
        torch.testing.assert_close([p.grad for p in restored.parameters()], gradients, atol=1.e-9, rtol=1.e-9)


def test_dimenet_recipe_schema():
    validator, spec = schema("dimenet")
    ops = spec["blocks"]["layer0"]["ops"]
    bilinear = next(op for op in ops if op[1] == "bilinear")
    bilinear[-1] = 0
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="width"):
        check_recipe(spec)
    bilinear[-1], bilinear[3] = "C", "bond"
    with pytest.raises(ValueError, match="bilinear"):
        check_recipe(spec)
