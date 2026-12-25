"""Contracts for residual programs, typed embedding inputs and direct readouts."""

import json
from pathlib import Path

import pytest
import torch
import yaml

from enerzyme.models.mp.recipe import build_recipe, check_recipe, load_recipe
from enerzyme.diagnostics.audit.forces import _activate_zero_matrices
from enerzyme.diagnostics.harness import build, forward


CONFIG = Path(__file__).resolve().parents[2] / "enerzyme/config"


@pytest.mark.parametrize(
    "name",
    [
        "physnet",
        "spookynet",
        "leftnet",
        "alphanet",
        "nequip",
        "newtonnet",
        "newtonnet_repo",
        "equiformer",
        "escn",
        "equflashv2",
        "tece",
        "visnet_lsrm",
    ],
)
def test_pipeline_recipe_schema(name):
    jsonschema = pytest.importorskip("jsonschema")
    config = load_recipe(CONFIG / f"recipe_{name}.yaml")
    params = config["Modelhub"]["internal_FFs"]["FF01"]["build_params"]
    spec = dict(
        params["recipe"], channels=params["dim_embedding"], num_rbf=params["num_rbf"], cutoff=params["cutoff_sr"]
    )
    jsonschema.validate(spec, json.loads((CONFIG / "recipes/recipe.schema.json").read_text()))
    check_recipe(spec)


def test_sequence_shares_source_but_preserves_independent_weights_and_plan():
    from enerzyme.models.mp.fusion_cost import program_signature

    ops = [["radial", "linear", "rbf", "C"], ["delta", "sum_receiver", "radial"]]
    group = {"sequence": ops}
    spec = dict(
        schema=2,
        channels=3,
        num_rbf=4,
        cutoff=5.0,
        vectors=False,
        edge_convention="receiver_i",
        blocks={
            "first": dict(ops=[group], returns=["delta"]),
            "second": dict(ops=[group, ["out", "add", "x", "delta"]], returns=["out"]),
        },
        schedule=["first", "second", "second"],
    )
    grouped = build_recipe(spec)
    assert grouped.schedule == [0, 1, 1]
    weights = [dict(block.named_parameters()) for block in grouped.blocks]
    assert weights[0]["fn.op_radial.weight"] is not weights[1]["radial.op_radial.weight"]
    for block in spec["blocks"].values():
        block["ops"][:1] = ops
    flat = build_recipe(spec)
    assert program_signature(flat) == program_signature(grouped)
    flat.load_state_dict(grouped.state_dict(), strict=True)
    assert grouped.recipe_spec["blocks"]["first"]["ops"] == [group]


@pytest.mark.parametrize(
    "version, item, error",
    [
        (1, {"sequence": [["a", "silu", "x"]]}, "expected .*operation"),
        (2, {"sequence": []}, "nonempty"),
        (2, {"sequence": [["a", "silu", "x"]], "extra": 7}, "instruction sequence"),
        (2, {"sequence": [{"sequence": [["a", "silu", "x"]]}]}, r"sequence\[0\].*expected"),
        (2, {"sequence": [["a", "silu", "x"], ["a", "silu", "a"]]}, r"sequence\[1\].*duplicate"),
    ],
)
def test_invalid_sequence(version, item, error):
    spec = load_recipe(CONFIG / "recipes/scalar.yaml")
    spec["schema"] = version
    next(iter(spec["blocks"].values()))["ops"].insert(0, item)
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(431)
        yield


def _spec(ops, returns=None, **options):
    return dict(
        schema=2,
        channels=4,
        num_rbf=3,
        cutoff=3.0,
        vectors=False,
        edge_convention="receiver_i",
        blocks=dict(step=dict(ops=ops, returns=returns or ["next_x"])),
        schedule=["step"],
        **options,
    )


def _fields(x):
    empty = torch.empty(0, dtype=torch.long)
    return dict(atom_embedding=x, idx_i_sr=empty, idx_j_sr=empty, Dij_sr=x.new_empty(0), rbf=x.new_empty(0, 3))


def test_zero_depth_and_shared_tempered_activation():
    identity = ["pass_x", "residual_stack", "x", {"depth": 0, "activation": "swish"}]
    first = ["first", "tempered", "pass_x", {"kind": "swish", "params": {"learnable": True}}]
    second = ["next_x", "tempered", "first", {"share": "first"}]
    model = build_recipe(_spec([identity, first, second])).double()
    x = torch.randn(3, 4, dtype=torch.double)
    act = model.blocks[0].fn.op_first
    actual = model.get_output(**_fields(x))["atom_feature"]
    torch.testing.assert_close(actual, act(act(x)))
    assert len(list(model.parameters())) == 2
    with pytest.raises(ValueError, match="earlier tempered"):
        check_recipe(_spec([identity, [*second[:2], "pass_x", {"share": "pass_x"}]]))
    with pytest.raises(ValueError, match="same width"):
        check_recipe(_spec([identity, first, ["wide", "linear", "first", 7], [*second[:2], "wide", second[-1]]]))


def test_electronic_modelhub_no_double_readout(monkeypatch, capsys):
    from enerzyme.models.mp.recipe.__main__ import main

    path = CONFIG / "recipes/electronic.yaml"
    monkeypatch.setattr("sys.argv", ["recipe", str(path), "--modelhub"])
    main()
    entry = yaml.safe_load(capsys.readouterr().out)["Modelhub"]["internal_FFs"]["FF01"]
    layers = entry["layers"]
    assert [m["params"]["attribute"] for m in layers if m["name"] == "ElectronicEmbedding"] == ["charge", "spin"]
    assert not any(m["name"] == "SimpleReadout" for m in layers)
    model = build("recipe", layers, entry["build_params"]).double()
    implicit = build("recipe", build_params=entry["build_params"]).double()
    implicit.load_state_dict(model.state_dict(), strict=True)
    assert list(map(type, implicit.pre_sequence)) == list(map(type, model.pre_sequence))
    assert list(map(type, implicit.post_sequence)) == list(map(type, model.post_sequence))
    assert model.schedule == [0, 0]
    # Both electronic embeddings would otherwise be exactly zero.
    activated = _activate_zero_matrices(model, 0.08)
    assert len(activated) >= 2
    i, j = torch.where(~torch.eye(3, dtype=torch.bool))
    batch = dict(
        Ra=torch.randn(3, 3, dtype=torch.double),
        Za=torch.tensor([1, 6, 8]),
        Q=torch.tensor([1.0]),
        S=torch.tensor([2.0]),
        idx_i=i,
        idx_j=j,
        N=[3],
        batch_seg=torch.zeros(3, dtype=torch.long),
    )
    result = forward(model, batch, torch.double, train=True)
    assert result["Fa"].norm() > 0
    loss = result["E"].square().sum() + result["Fa"].square().sum()
    for grad in torch.autograd.grad(loss, (result["charge_embedding"], result["spin_embedding"])):
        assert torch.isfinite(grad).all() and grad.norm() > 0


def test_node_inputs_are_fixed_on_shared_subgraphs():
    spec = _spec(
        [
            ["combined", "add", "x", "atom_embedding"],
            ["next_x", "add", "combined", "charge_embedding"],
        ],
        embedding_inputs={"atom_embedding": "C", "charge_embedding": 4},
    )
    spec["blocks"]["step"]["cutoff"] = 1.5
    spec["schedule"] *= 2
    core = build_recipe(spec)
    x, q = torch.randn(5, 4), torch.randn(5, 4, requires_grad=True)
    fields = _fields(x)
    out = core.get_output(**fields, charge_embedding=q)["atom_feature"]
    torch.testing.assert_close(out, 3 * x + 2 * q)
    torch.testing.assert_close(torch.autograd.grad(out.sum(), q)[0], 2 * torch.ones_like(q))
    for invalid in (None, q[:, :1], q[:2]):
        with pytest.raises(ValueError, match="charge_embedding must have shape"):
            core.get_output(**fields, charge_embedding=invalid)


@pytest.mark.parametrize("mode", ["final", "sum_taps", "per_block"])
def test_shared_block_has_independent_per_step_readouts(mode):
    spec = _spec([["next_x", "scale", "x", 2]], readout=dict(mode=mode, type="linear", fields=["Ea", "Qa"]))
    spec["schedule"] *= 3
    model = build_recipe(spec)
    x = torch.randn(6, 4)
    out = model.get_output(**_fields(x))
    if mode == "per_block":
        assert len(model.blocks) == 1 and len(model.head.readouts) == 3
        assert len({id(m.weight) for m in model.head.readouts}) == 3
        expected = sum(head(factor * x) for head, factor in zip(model.head.readouts, [2, 4, 8]))
    else:
        expected = model.head.readout((14 if mode == "sum_taps" else 8) * x)
    torch.testing.assert_close(torch.stack([out["Ea"], out["Qa"]], -1), expected)


def test_molecular_performer_interleaved_batch_and_checkpoint():
    spec = _spec(
        [
            ["q", "linear_no_bias", "x", 3],
            ["k", "linear_no_bias", "x", 3],
            ["next_x", "performer", "q", "k", "x", 7],
        ]
    )
    import numpy as np

    rng = np.random.get_state()
    try:
        core = build_recipe(spec).double()
        copy = build_recipe(spec, optimize=False).double()
    finally:
        np.random.set_state(rng)
    copy.load_state_dict(core.state_dict(), strict=True)
    assert core.blocks[0].fn.op_next_x.omega.shape == (3, 7)
    batch = torch.tensor([0, 1, 0, 1, 1])
    x = torch.randn(5, 4, dtype=torch.double, requires_grad=True)
    fields = _fields(x)
    y = core.get_output(**fields, batch_seg=batch, N=[2, 3])["atom_feature"]
    other = copy.get_output(**fields, batch_seg=batch)["atom_feature"]
    torch.testing.assert_close(y, other)
    dx = torch.autograd.grad(y[batch == 0].square().sum(), x)[0]
    assert dx[batch == 0].norm() > 0
    assert not torch.count_nonzero(dx[batch == 1])


@pytest.mark.parametrize(
    ("op", "reason"),
    [
        (["next_x", "unit_harmonics", 5], "degree"),
        (["next_x", "residual_stack", "x", {"depth": -1, "activation": "swish"}], "depth"),
        (["next_x", "residual_stack", "x", {"depth": True, "activation": "swish"}], "depth"),
        (["next_x", "residual_mlp", "x", {"depth": 1, "activation": "bad"}], "activation"),
        (["next_x", "residual_mlp", "x", {"depth": 1, "activation": "swish", "dropout": 1}], "dropout"),
        (["next_x", "residual_mlp", "direction", {}], "scalar"),
        (["next_x", "residual_stack", "x", {"depth": 1, "activation": "swish", "output_init": "zero"}], "options"),
        (["next_x", "residual_stack", "x", dict(depth=1, activation="swish", learnable=True,
                                                 activation_params={})], "either"),
        (["next_x", "residual_mlp", "x", dict(depth=1, activation="silu", learnable=True)], "parameters"),
        (["next_x", "residual_mlp", "x", dict(depth=1, activation="swish",
                                               activation_params={"dim_feature": 8})], "channel-wise"),
        (["next_x", "performer", "x", "rbf", "x", "C"], "matching"),
        (["next_x", "performer", "x", "x", "x", 0], "width"),
    ],
)
def test_invalid_residual_op(op, reason):
    with pytest.raises(ValueError, match=reason):
        check_recipe(_spec([op]))


@pytest.mark.parametrize(
    ("invalid", "reason"),
    [
        ({"mode": "sum_taps", "nh_loss": True}, "nh_loss"),
        ({"mode": "per_block", "l2_penalty": True}, "l2_penalty"),
        ({"fields": ["Ea", "Ea"]}, "fields"),
        ({"fields": ["nh_loss"]}, "fields"),
        ({"activation": "swish"}, "linear"),
        ({"ensemble_size": False}, "ensemble_size"),
        ({"type": "residual_mlp"}, "depth"),
    ],
)
def test_invalid_readout(invalid, reason):
    options = dict(mode="final", type="linear", fields=["Ea"])
    with pytest.raises(ValueError, match=reason):
        check_recipe(_spec([], ["x"], readout={**options, **invalid}))


def test_embedding_input_validation():
    for inputs in ({"Ra": 3}, {"atom_embedding": 5}, {"a_embedding": 0}, ["spin_embedding"]):
        with pytest.raises(ValueError):
            check_recipe(_spec([], ["x"], embedding_inputs=inputs))
    with pytest.raises(ValueError, match="output_mode"):
        check_recipe(_spec([], ["x"], output_mode="sum", readout=dict(type="linear", mode="final", fields=["Ea"])))


def test_diagnostic_switch_only_changes_trainable_zero_matrices():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    model[0].requires_grad_(False)
    with torch.no_grad():
        for layer in model[:2]:
            layer.weight.zero_()
            layer.bias.zero_()
    original = model[2].weight.detach().clone()
    rng = torch.random.get_rng_state()
    assert _activate_zero_matrices(model, 0.1) == ["1.weight"]
    assert torch.equal(rng, torch.random.get_rng_state())
    assert torch.equal(original, model[2].weight) and torch.count_nonzero(model[1].weight)
    assert not torch.count_nonzero(model[0].weight) and not torch.count_nonzero(model[1].bias)
    assert _activate_zero_matrices(model, 0.1) == []
