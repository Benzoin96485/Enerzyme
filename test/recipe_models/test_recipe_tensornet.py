"""Mixed matrix parity, molecular charge and pre-basis self pairs."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config"


def _match(native, recipe):
    pairs = []

    def copy(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        pairs.extend((p, dst.get_parameter(name)) for name, p in src.named_parameters())

    def charges(head, fn):
        if head is not None:
            copy(head.norm, fn.op_charge_norm)
            copy(head.mlp[0], fn.op_charge_in)
            copy(head.mlp[2], fn.op_charge_hidden)
            copy(head.mlp[4], fn.op_charge_out)

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    emb, fn = native.embed.embedding, recipe.blocks[0].fn
    copy(emb.pair_mix, fn.op_pair_mix)
    copy(emb.init_norm, fn.op_init_norm)
    copy(emb.linears_scalar[0], fn.op_gate_hidden)
    copy(emb.linears_scalar[1], fn.op_gate_out)
    for k, component in enumerate("ias"):
        copy(getattr(emb, f"distance_proj{k + 1}"), getattr(fn, "op_radial_" + component))
        copy(emb.linears_tensor[k], getattr(fn, "op_proj_" + component))
    charges(native.embed.charge_head, fn)
    for block, stage in zip(native.blocks, list(recipe.blocks)[1:-1], strict=True):
        fn = stage.fn
        for k, component in enumerate("ias"):
            copy(block.interaction.linears_tensor[k], getattr(fn, "op_proj_" + component))
            copy(block.interaction.linears_tensor[k + 3], getattr(fn, "op_out_" + component))
        for k, part in enumerate(("in", "hidden", "out")):
            copy(block.interaction.linears_scalar[k], getattr(fn, "op_edge_" + part))
        charges(block.charge_head, fn)
    copy(native.head.out_norm, recipe.blocks[-1].fn.op_out_norm)
    copy(native.head.out_linear, recipe.blocks[-1].fn.op_out_linear)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


def _models(name):
    _, defaults, native_layers = deepcopy(get_ff_core(name))
    defaults.update(dim_embedding=12, num_rbf=8)
    if name == "tensornet2":
        defaults.update(q_dim=3)
    layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(227)
        native = build(name, native_layers, defaults).double()
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch():
    mols = random_molecules(107, [5, 4, 1], density=0.12)
    for m, q in zip(mols, (1.0, -1.0, 0.0), strict=True):
        m["Q"] = q
    return make_batch(mols)


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    fields = ["rbf", "atom_vector_feature", "atom_tensor_feature", "atom_feature", "Ea", "E", "Fa"]
    if "charge_channels" in out:
        fields.extend(("charge_channels", "E_coul_a"))
    return {k: out[k].detach() for k in fields}


@pytest.mark.parametrize("name", ["tensornet", "tensornet2"])
def test_native_matrix_program(name):
    native, variants = _models(name)
    for case in ("charged", "asymmetric", "isolated"):
        batch = _batch()
        if case == "asymmetric":
            keep = batch["idx_i"] < batch["idx_j"]
            for key in ("idx_i", "idx_j"):
                batch[key] = batch[key][keep]
            batch.pop("Q", None)
        elif case == "isolated":
            batch = make_batch(random_molecules(17, [1]))
        expected = _evaluate(native, batch)
        assert expected["rbf"].shape == (len(batch["idx_i"]) + len(batch["Za"]), 8)
        assert expected["atom_tensor_feature"].shape == (len(batch["Za"]), 3, 3, 12)
        if name == "tensornet2":
            assert expected["charge_channels"].shape == (len(batch["Za"]), 9)
        for recipe, pairs in variants:
            for enabled in (False, True):
                compile_layers(recipe, enabled=enabled)
                torch.testing.assert_close(_evaluate(recipe, batch), expected, atol=1e-10, rtol=1e-10)
                for p, q in pairs:
                    assert (p.grad is None) == (q.grad is None)
                    if p.grad is not None:
                        torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("name", ["tensornet", "tensornet2"])
def test_matrix_schema(name):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((CONFIG / "recipes" / "recipe.schema.json").read_text())
    _, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    spec = dict(params["recipe"], channels=12, num_rbf=8, cutoff=4.5)
    jsonschema.Draft202012Validator(schema).validate(spec)
    spec["output_features"]["charge_channels"] = "tensor"
    with pytest.raises(ValueError, match="charge_channels"):
        check_recipe(spec)
    del spec["output_features"]["charge_channels"]
    seed = spec["blocks"]["seed"]["ops"]
    pack = next(op for op in seed if op[0] == "initial")
    pack[-1] = "moment"
    with pytest.raises(ValueError, match="matching scalar, polar and STF"):
        check_recipe(spec)


def test_charge_channel_weights_checked_at_build():
    layers, params = recipe_pipeline(CONFIG / "recipe_tensornet2.yaml")
    coulomb = next(layer for layer in layers if layer["name"] == "WeightedCoulombEnergy")
    coulomb["params"]["layer_weights"] = [1.0, 2.0]
    with pytest.raises(ValueError, match="does not divide 9 charge channels"):
        build("recipe", layers, params)


def test_self_pairs_precede_radial_expansion(monkeypatch):
    native, _ = _models("tensornet")
    # Atom 0 has an explicit loop, atom 1 sees an image of itself and atom 2 is isolated.
    ranges = native.pre_sequence[1]
    pos = torch.zeros(3, 3)
    ii = torch.tensor([0, 1, 1])
    jj = torch.tensor([0, 1, 2])
    vec = torch.tensor([[0., 0., 0.], [1., 0., 0.], [5., 0., 0.]])
    dist = vec.norm(dim=-1)
    fields = ranges.get_output(dist, ii, jj, vec, Ra=pos)
    assert fields["idx_i_sr"].tolist() == [0, 1, 1, 2]
    assert fields["idx_added_self_sr"].tolist() == [1, 2]
    lengths_only = ranges.get_output(dist, ii, jj, Ra=pos)
    assert lengths_only["idx_added_self_sr"].tolist() == [1, 2]
    assert fields["Dij_sr"].tolist() == [0., 1., 0., 0.]
    assert torch.equal(fields["vij_sr"][2:], torch.zeros(2, 3))
    assert torch.equal(fields["cutoff_values_sr"][2:], torch.ones(2))
    native.include_self = False
    assert ranges.get_output(dist, ii, jj, vec)["idx_i_sr"].tolist() == [0, 1]
    native.include_self = True
    # No second expansion in the Core when the pre-stack has supplied self pairs.
    monkeypatch.setattr(native.embed, "_augment_self", lambda *args: pytest.fail("second basis expansion"))
    _evaluate(native, _batch())


@pytest.mark.parametrize("name,count", [("tensornet", 5), ("tensornet2", 3)])
def test_only_static_native_filters_share_a_projection(name, count):
    from enerzyme.models.mp.fusion import explain_layers
    from ..helpers.recipe_forces import fullgraph_forces

    model, _ = _models(name)
    batch = _batch()
    assert [len(group) for group in explain_layers(model)["projections"]] == [count]
    compile_layers(model, enabled=False)
    expected = _evaluate(model, batch)
    gradients = [p.grad for p in model.parameters()]
    compile_layers(model)
    torch.testing.assert_close(_evaluate(model, batch), expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close([p.grad for p in model.parameters()], gradients, atol=1e-9, rtol=1e-9)
    try:
        torch.compiler.reset()
        out = fullgraph_forces(model, batch)
        for key in ("E", "Fa"):
            torch.testing.assert_close(out[key], expected[key], atol=1e-10, rtol=1e-10)
    finally:
        torch.compiler.reset()
