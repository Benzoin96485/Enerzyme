"""A typed rotation program must follow dataflow, live weights and the block schedule."""

from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import check_recipe, compile_rotation_bounds, load_recipe
from enerzyme.models.mp.recipe.ir import modelhub_entry

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "enerzyme/config/recipe_equiformer_v3.yaml"
TIED = ROOT / "example/compiler/rotation_bounds.yaml"


def build(path=V3, edit=None):
    entry = modelhub_entry(load_recipe(path))
    params = entry["build_params"]
    params.update(dim_embedding=4, num_rbf=4)
    if edit:
        edit(params["recipe"])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        return build_model("recipe", entry["layers"], params, verbose=0).double().eval()


def rename(spec):
    replacements = dict(first="step", final="last", so2_linear_1="packed", grid="samples",
                        alpha_dot="dots", scalar_mlp="hidden", proj="channel_map", residual="skip")

    def visit(value):
        if isinstance(value, list):
            return [visit(v) for v in value]
        if isinstance(value, dict):
            return {visit(k): visit(v) for k, v in value.items()}
        return replacements.get(value, value)

    spec.update(visit(spec))


@pytest.mark.parametrize("edit", [None, rename])
def test_plan_covers_source_exactly_once(edit):
    model = build(edit=edit)
    state, programs = check_recipe(model.recipe_spec)
    rng = torch.get_rng_state()
    plan = compile_rotation_bounds(model)
    assert torch.equal(rng, torch.get_rng_state())
    assert plan.state == tuple(state)
    assert plan.schedule == (0, 1, 2)
    for block, (name, source) in zip(plan.blocks, programs.items(), strict=True):
        assert (block.name, block.returns) == (name, source.returns)
        assert sorted(k for step in block.steps for k in step.sources) == sorted(op.name for op in source.ops)
        seen = {*state, "window", "rbf"}
        for step in block.steps:
            assert seen.issuperset(step.inputs)
            seen.update(step.root.outputs)
        assert seen.issuperset(block.returns)
    rules = [s.rule for b in plan.blocks for s in b.steps]
    assert len(rules) == 59
    for joint in ("normalized_scores", "graph_attention", "gated_grid"):
        assert rules.count(joint) == 2
    if edit:
        assert plan.blocks[1].name == "step"
        score = next(s for s in plan.blocks[1].steps if s.rule == "normalized_scores")
        assert score.operands["projection"].name == "packed" and score.root.name == "dots"


def test_reject_shared_internal_slot():
    def export(spec):
        body = spec["blocks"]["first"]
        body["ops"] += [["tap", "degree", "coefficients", 0], ["read_tap", "linear", "tap", "C"]]
        body["returns"]["x"] = "read_tap"

    with pytest.raises(ValueError, match="coefficients escapes"):
        compile_rotation_bounds(build(edit=export))


def test_reject_unreviewed_gate_and_stale_binding():
    def change(spec):
        body = spec["blocks"]["first"]
        for group in body["ops"]:
            if isinstance(group, dict):
                for line in group["sequence"]:
                    if line[1] == "sigmoid":
                        line[1] = "silu"

    with pytest.raises(ValueError, match="Expected sigmoid"):
        compile_rotation_bounds(build(edit=change))
    model = build(TIED)
    model.schedule.pop()
    with pytest.raises(ValueError, match="IR preservation"):
        compile_rotation_bounds(model)


def test_reject_masked_chart_before_orbit_execution():
    model = build()
    model.embed.rotation.use_rotation_mask = True
    with pytest.raises(ValueError, match="unmasked Wigner chart"):
        compile_rotation_bounds(model)


def seed_attention(spec):
    for block in spec["blocks"].values():
        for group in block["ops"]:
            if isinstance(group, dict):
                for op in group["sequence"]:
                    if op[:2] == ["aggregate", "sum_receiver"]:
                        op[1] = "index_add_receiver"
                        op.append("s")


@pytest.mark.parametrize("sign", [-1, 1])
def test_check_all_coordinate_entries_and_pairwise_radii(sign):
    _check_coordinate_entries(build(edit=lambda spec: spec["sphere"].update(edge_sign=sign)))


def test_attention_bound_keeps_initial_node_features():
    model = build(edit=seed_attention)
    plan = compile_rotation_bounds(model)
    steps = [s for b in plan.blocks for s in b.steps if s.rule == "graph_attention"]
    assert len(steps) == 2
    for step in steps:
        assert step.root.kind == "index_add_receiver"
        assert step.inputs[-1] == step.root.inputs[1] == "s"
    _check_coordinate_entries(model)


def _check_coordinate_entries(model):
    ctx = pytest.importorskip("flint").ctx
    from enerzyme.certification._orbit.compiled import evaluate
    from enerzyme.certification._orbit.proof import radii
    from scripts.rotation_orbit.__main__ import example, probe

    data = example("image")
    # Compare the interpreter with the actual model at the input to each
    # residual normalization. Exercise every Cartesian basis direction.
    first, last = (b.fn for b in model.blocks[1:])
    sites = (first.op_norm_1, first.op_norm_2, last.op_norm_1, last.op_norm_2, last.op_norm)
    captures = []
    handles = [s.register_forward_pre_hook(lambda _, args: captures.append(args[0])) for s in sites]

    def residuals(x):
        captures.clear()
        model(dict(data, Ra=x))
        return torch.stack(captures)

    x = data["Ra"]
    try:
        derivatives = []
        for direction in torch.eye(x.numel(), dtype=x.dtype):
            values, dv = torch.autograd.functional.jvp(residuals, x, direction.view_as(x))
            derivatives.append(dv)
    finally:
        for handle in handles:
            handle.remove()
    jac = torch.stack(derivatives, dim=1)
    checked = []

    def record(call, name, step, key, rows):
        if step.rule == "add":
            i = len(checked)
            actual = torch.stack([torch.as_tensor(row.v.astype(float)) for row in rows])
            dactual = torch.stack([torch.as_tensor(row.j.astype(float)) for row in rows], dim=1)
            torch.testing.assert_close(actual, values[i], rtol=1e-11, atol=1e-12)
            torch.testing.assert_close(dactual, jac[i], rtol=1e-11, atol=1e-12)
            checked.append((call, name, key))

    with ctx.workprec(160):
        result = evaluate(model, data, record)
        center = float(result.v[0]), -torch.tensor(result.j.astype(float).reshape(x.shape))
        report = {"energy": radii([result])}
    assert len(checked) == len(sites)
    sampled = probe(model, data, center, 3)
    assert sampled["max_energy"] <= report["energy"]["value"]
    assert sampled["max_force"] <= report["energy"]["jacobian"]


def test_interpreter_uses_renamed_owners_and_live_epsilon():
    ctx = pytest.importorskip("flint").ctx
    from enerzyme.certification._orbit.proof import compiled_reference
    from scripts.rotation_orbit.__main__ import example, probe

    def modify(spec):
        rename(spec)
        for group in spec["blocks"]["step"]["ops"]:
            if isinstance(group, dict):
                for line in group["sequence"]:
                    if line[1] == "attention":
                        line[-1]["eps"] = .125

    model, report, data = build(edit=modify), {}, example("image")
    with torch.no_grad():
        model.blocks[1].fn.op_up.bias.fill_(.05)
        model.blocks[1].fn.op_down.bias.fill_(-.1)
    response = {}
    with ctx.workprec(160):
        center = compiled_reference(model, data, report, response=response)
    probe(model, data, center, 2)
    assert report["1.step.dots"]["rule"] == "normalized_scores"
    assert response["status"] == "smooth_branch" and response["heads"] > 0
    assert response["executed_rotation"] == report["energy"]["jacobian"]
    # One incoming edge per atom. Differentiate the actual forward energy
    # independently of both the model pullback and the interval interpreter.
    h = 1e-5
    force = torch.empty_like(data["Ra"])
    for j, direction in enumerate(torch.eye(force.numel(), dtype=force.dtype)):
        shift = h * direction.view_as(force)
        plus, minus = (model(dict(data, Ra=(data["Ra"] + d).requires_grad_()))["E"].item()
                       for d in (shift, -shift))
        force.view(-1)[j] = (minus - plus)/(2*h)
    lower, upper = response["base_force_gap"]
    assert 0 < lower <= upper
    assert upper <= response["uniform_force_gap"]
    assert (force - center[1]).norm().item() == pytest.approx(upper, rel=5e-6, abs=1e-9)


def test_recipe_probe_filters_candidates_at_its_own_cutoff():
    ctx = pytest.importorskip("flint").ctx
    from scripts.rotation_orbit.__main__ import build_recipe_model, check, example

    doc = load_recipe(TIED)
    doc["Modelhub"]["internal_FFs"]["FF01"]["build_params"]["cutoff_sr"] = 1.4
    model = build_recipe_model(doc)
    # Six of the twelve candidate rows are inside this recipe's range.
    with ctx.workprec(160):
        result = check(model, example("molecule"), 2)
    assert result["probe"]["max_force"] <= result["bounds"]["energy"]["jacobian"]


def test_tied_calls_read_embedding_and_refresh_loaded_weights():
    ctx = pytest.importorskip("flint").ctx
    from enerzyme.certification._orbit.proof import compiled_reference
    from scripts.rotation_orbit.__main__ import example, probe

    model, data = build(TIED), example("molecule")
    assert compile_rotation_bounds(model).schedule == (0, 0)
    assert model.blocks[0].radial is not None
    energies = []
    for scale in (1., 1.2):
        with torch.no_grad():
            model.blocks[0].radial.op_filter_rows.weight.mul_(scale)
        report = {}
        with ctx.workprec(160):
            center = compiled_reference(model, data, report)
        result = probe(model, data, center, 4)
        assert 0 < result["max_energy"] <= report["energy"]["value"]
        assert 0 < result["max_force"] <= report["energy"]["jacobian"]
        assert report["0.mix.mix_out"] != report["1.mix.mix_out"]
        energies.append(center[0])
    assert abs(energies[0] - energies[1]) > 1e-6


def test_reject_bad_chart_external_fields_and_unsupported_inputs(monkeypatch):
    ctx = pytest.importorskip("flint").ctx
    from scripts.rotation_orbit.__main__ import example
    from enerzyme.certification._orbit.compiled import evaluate

    model, data = build(TIED), example("image")
    with ctx.workprec(160):
        with pytest.raises(ValueError, match="external"):
            evaluate(model, dict(data, edge_rot_mat=torch.eye(3)))
        with monkeypatch.context() as patch:
            # The orbit interpreter assumes an unscaled sum.
            patch.setattr(model.post_sequence[-2], "atomic_scale", torch.tensor(2., dtype=torch.double))
            with pytest.raises(ValueError, match="plain atom sum"):
                evaluate(model, data)
        with monkeypatch.context() as patch:
            from enerzyme.certification._orbit.inputs import Graph

            patch.setitem(model.recipe_spec["sphere"], "edge_sign", 1)
            with pytest.raises(ValueError, match="edge sign"):
                Graph(model, data)
        with pytest.raises(ValueError, match="Self edges"):
            evaluate(model, dict(data, idx_j=data["idx_i"]))
        with pytest.raises(ValueError, match="interior"):
            evaluate(model, dict(data, Ra=data["Ra"] * 30))
        with monkeypatch.context() as patch:
            rotation = model.embed.rotation
            patch.setattr(rotation, "use_rotation_mask", True)
            with pytest.raises(ValueError, match="Wigner"):
                evaluate(model, data)
        layer = model.blocks[0].fn.op_modulated
        monkeypatch.setattr(layer, "expand_index", layer.expand_index.roll(1))
        with pytest.raises(ValueError, match="degree layout"):
            evaluate(model, data)
