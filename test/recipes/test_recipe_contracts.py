"""Per-instruction audit witnesses and adversarial edits of the typed IR."""

from dataclasses import replace
import json

import pytest
import torch

from enerzyme.models.mp.recipe import analyze_symmetry, build_recipe, load_recipe, require_symmetry
from enerzyme.models.mp.recipe.ir import _instructions
from enerzyme.models.mp.recipe.contracts import grammar_operations
from enerzyme.models.mp.recipe.preservation import verify_rewrite
from enerzyme.diagnostics.audit.contracts import CONFIG, audit, programs, vocabulary


def test_every_instruction_has_a_local_contract_record():
    paths = []
    summary, cases = audit(spherical_paths=paths)
    assert {r["operation"] for r in summary} == vocabulary()
    assert set().union(*grammar_operations().values()) == vocabulary()
    assert all(r["inline_rows"] + r["standalone_rows"] and r["cases"] for r in summary)
    assert sum(r["cases"] for r in summary) == len(cases)
    assert all(r["ad_unknown"] == 0 and r["ad_reviewed"] + r["ad_conditional"] == r["cases"]
               for r in summary)
    assert {r["operation"] for r in summary if r["ad_conditional"]} == {
        "attention", "softmax_receiver", "spin_convolution"
    }
    for row in cases:
        contracts = json.loads(row["contracts"])
        assert len(contracts) == len(json.loads(row["outputs"]))
        for item in contracts:
            assert item["rule"] or item["reason"]
            assert item["derivative"] == "reviewed" or item["derivative_reason"]
    norms = [json.loads(r["contracts"])[0] for r in cases if r["operation"] == "irreps_norm"]
    assert {r["rotation"] for r in norms} == {"certified", "violated"}
    assert {r["derivative"] for r in norms} == {"reviewed"}
    mapped = set()
    for path in paths:
        slots, numbers = json.loads(path["values"]), json.loads(path["cases"])
        assert len(numbers) == len(slots) and slots[-1] == path["projection"]
        assert cases[numbers[-1] - 1]["operation"] in ("s2_project", "s2_swiglu", "lebedev_product")
        mapped.update(numbers)
    unresolved = {i for i, row in enumerate(cases, 1)
                  if any("Finite spherical sampling" in item["reason"] for item in json.loads(row["contracts"]))}
    assert unresolved and unresolved <= mapped
    assert len({p["projection"] for p in paths if p["file"] == "recipe_e2former_lsr.yaml"}) == 6


def test_one_unlicensed_literal_change_per_public_instruction():
    # A structural negative control. Even the spelling of an instruction
    # can be lost in normalization, so enumerate from the source documents.
    seen = set()
    for path, spec, blocks in programs():
        if path.stem == "recipe_xpainn":
            continue
        for name, program in blocks.items():
            lines = _instructions(spec["blocks"][name]["ops"], spec["schema"])
            for i, ((position, line), op) in enumerate(zip(lines, program.ops, strict=True)):
                if line[1] in seen:
                    continue
                ops = program.ops.copy()
                ops[i] = replace(op, literal={"unlicensed": True})
                result = verify_rewrite(program, replace(program, ops=ops))
                assert result["status"] == "unknown", (path, name, position, result)
                seen.add(line[1])
    assert seen == vocabulary()


def _moment(kind, layout, shift):
    returns = dict(x="out", moments="moments") if kind == "irreps_norm" else dict(x="x", moments="out")
    op = ["out", kind, "moments", dict(component_shift=shift, offset=0.2)]
    return dict(schema=2, channels=1, num_rbf=4, cutoff=5.0, edge_convention="receiver_i", vectors=False,
                state=dict(moments=dict(domain="node", irreps=layout)),
                blocks=dict(norm=dict(ops=[op], returns=returns)), schedule=["norm"])


def _run_moment(spec, x):
    fn = build_recipe(spec).blocks[0].fn.double()
    inputs = {node.target: None for node in fn.graph.nodes if node.op == "placeholder"}
    inputs.update(x=x[:, :1], extra=(x,))
    return fn(**inputs)


@pytest.mark.parametrize("kind", ["irreps_norm", "irreps_shifted_layer_norm"])
@pytest.mark.parametrize("layout,broken", [
    ("1x0e", set()), ("1x0o", {"inversion"}), ("1x1e", {"rotation"}), ("1x1o", {"rotation", "inversion"}),
])
def test_pre_norm_shift_distinguishes_rotation_and_parity(kind, layout, broken):
    report = analyze_symmetry(_moment(kind, layout, 1e-12))
    node = report["values"]["0.norm.out"]
    assert {a for a, status in node["checks"].items() if status == "violated"} == broken
    assert set(node["checks"].values()) <= {"certified", "violated"}
    require_symmetry(analyze_symmetry(_moment(kind, layout, 0)), "E(3)", "permutation")


@pytest.mark.parametrize("kind", ["irreps_norm", "irreps_shifted_layer_norm"])
def test_shift_witness_on_lowered_program(kind):
    # Half-turn about z takes the first vector to the second.
    x = torch.tensor([[1., 0., 0.], [-1., 0., 0.]], dtype=torch.float64)
    for shift in (0, 0.25):
        scalar, vector = _run_moment(_moment(kind, "1x1o", shift), x)
        residual = scalar[0] - scalar[1] if kind == "irreps_norm" else vector[0] + vector[1]
        assert (residual.abs().max().item() > 0.1) == bool(shift)


def test_tiny_pre_norm_shift_can_leave_a_unit_gradient_at_zero():
    spec = _moment("irreps_norm", "1x1o", 1e-12)
    x = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
    value, _ = _run_moment(spec, torch.cat((x, -x)))
    defect = value[0] - value[1]
    assert defect.item() == 0
    # Each length is differentiable here because the shifted input is nonzero.
    derivative, = torch.autograd.grad(defect.sum(), x)
    assert derivative.norm().item() == pytest.approx(2.0)


def test_broadcast_gate_is_shared_across_magnetic_components():
    spec = _moment("irreps_shifted_layer_norm", "1x1o+1x2e", 0)
    spec["blocks"]["norm"]["ops"] = [["out", "irreps_scale", "moments", "x"]]
    require_symmetry(analyze_symmetry(spec), "E(3)", "permutation")
    x = torch.arange(16, dtype=torch.float64).reshape(2, 8)
    _, weighted = _run_moment(spec, x)
    torch.testing.assert_close(weighted, x * x[:, :1])


def test_external_recipe_does_not_need_native_modules_for_inspection():
    doc = load_recipe(CONFIG / "recipe_xpainn.yaml")
    report = analyze_symmetry(doc)
    with pytest.raises(ValueError, match="component_shift"):
        require_symmetry(report, "rotation")
    require_symmetry(analyze_symmetry(load_recipe(CONFIG / "recipes/moment_normalization.yaml")),
                     "E(3)", "permutation")


@pytest.mark.parametrize("higher,broken", [
    ("1x1o", set()), ("1x1o+1x1e", {"inversion"}), ("1x1e+1x2e", {"rotation"}),
    ("1x1o+1x2e", {"rotation", "inversion"}),
])
def test_legacy_split_checks_both_factors_independently(higher, broken):
    options = dict(out=f"1x0e+{higher}", copy_major=False)
    split = [["act", "gate", "left", "right"], "irreps_bilinear_split", "mid", options]
    spec = dict(schema=2, channels=1, num_rbf=4, cutoff=5.0, edge_convention="receiver_i", vectors=False,
                state=dict(mid=dict(domain="node", irreps=f"2x0e+{higher}+{higher}")),
                blocks=dict(demo=dict(ops=[split], returns=dict(x="act", mid="mid"))), schedule=["demo"])
    values = analyze_symmetry(spec)["values"]
    for key in ("act", "gate", "left", "right"):
        node = values[f"0.demo.{key}"]
        failed = {a for a, status in node["checks"].items() if status == "violated"}
        assert failed == (broken if key in ("left", "right") else set())
        if failed:
            assert f"in the {key} factor" in node["issue"]["reason"]
    options["copy_major"] = True
    assert all("issue" not in v for v in analyze_symmetry(spec)["values"].values())


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_legacy_named_layout_is_a_counterexample_with_a_consistent_gradient(backend):
    from enerzyme.models.ff import build_model
    from enerzyme.models.mp.recipe import require_gradient_consistency
    from enerzyme.models.presets import default_params

    params, layers = default_params("equflashv2")
    params["block_backend"] = backend
    current = build_model("equflashv2", build_params=params, verbose=0)
    require_symmetry(analyze_symmetry(current), "E(3)", "permutation")
    core = next(layer["params"] for layer in layers if layer["name"] == "Core")
    for key in ("nonlinear_kwargs", "ff_nonlinear_kwargs"):
        del core[key]
    model = build_model("equflashv2", layers, params, verbose=0)
    with pytest.warns(UserWarning, match="uses copy_major=False"):
        current.load_state_dict(model.state_dict(), strict=True)
    with pytest.warns(UserWarning, match="no layout metadata"):
        current.load_state_dict(dict(model.state_dict()), strict=True)
    with pytest.warns(UserWarning, match="uses copy_major=True"):
        model.load_state_dict(current.state_dict(), strict=True)
    report = analyze_symmetry(model)
    require_gradient_consistency(report)
    with pytest.raises(ValueError, match="rotation violated.*copy_major"):
        require_symmetry(report, "rotation")
    require_symmetry(analyze_symmetry(load_recipe(CONFIG / "recipe_equflashv2.yaml")), "E(3)", "permutation")


def test_edge_and_node_frame_obligations_reach_the_output():
    from .test_recipe import full_model

    spec = load_recipe(CONFIG / "recipes/frame_response.yaml")
    for source in (spec, full_model(spec, True)):
        report = analyze_symmetry(source)
        require_symmetry(report, "translation", "permutation")
        with pytest.raises(ValueError, match="conditional.*centroid"):
            require_symmetry(report, "rotation")
    angular = analyze_symmetry(load_recipe(CONFIG / "recipes/angular.yaml"))
    with pytest.raises(ValueError, match="conditional.*quaternion"):
        require_symmetry(angular, "rotation")


def test_graph_masks_require_correspondence_only_when_active():
    from .test_recipe import full_model

    spec = load_recipe(CONFIG / "recipes/coordination_attention.yaml")
    require_symmetry(analyze_symmetry(spec), "E(3)", "permutation")
    for block in spec["blocks"].values():
        for line in block["ops"]:
            if line[1] == "graph_drop_path":
                line[-1] = 0.25
    model = full_model(spec, True)
    with pytest.raises(ValueError, match="conditional.*graph mask"):
        require_symmetry(analyze_symmetry(model.train()), "permutation")
    require_symmetry(analyze_symmetry(model.eval()), "E(3)", "permutation")


@pytest.mark.parametrize("kind", ["irreps_norm", "irreps_shifted_layer_norm"])
def test_smooth_copy_lengths_are_radial_including_zero(kind):
    spec = _moment(kind, "1x1o", 0)
    options = spec["blocks"]["norm"]["ops"][0][-1]
    rho = .03125
    options.update(smoothing=rho, offset=-rho if kind == "irreps_norm" else 0.)
    require_symmetry(analyze_symmetry(spec), "E(3)", "permutation")
    x = torch.tensor([[0., 0., 0.], [0., -1., 2.]], dtype=torch.float64, requires_grad=True)
    values, scaled = _run_moment(spec, x)
    length = (x.square().sum(-1, keepdim=True) + rho ** 2).sqrt() - rho
    if kind == "irreps_norm":
        actual, expected = values, length
    else:
        actual, expected = scaled, x / (x.square().sum(-1, keepdim=True) + rho ** 2).sqrt()

    def derivatives(y):
        grad, = torch.autograd.grad(y.sum(), x, create_graph=True)
        hess, = torch.autograd.grad(grad.sum(), x)
        return y, grad, hess

    torch.testing.assert_close(derivatives(actual), derivatives(expected), rtol=1e-12, atol=1e-12)
    options.update(component_shift=1e-12)
    # The shifted normalization only returns moments to the next block.
    # This one-step example does not consume them in its scalar readout.
    assert analyze_symmetry(spec)["values"]["0.norm.out"]["checks"]["rotation"] == "violated"
    for invalid in (0, -1, 1e-30, 1e30, float("inf"), True):
        options.update(smoothing=invalid)
        with pytest.raises(ValueError, match="smoothing"):
            build_recipe(spec)
