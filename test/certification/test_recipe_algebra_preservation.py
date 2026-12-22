"""Mutate actual typed candidates, live FX and layer plans independently."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from enerzyme.models.mp.fusion import plan_layers
from enerzyme.models.mp.nn.radial_projection import project_radial_group
from enerzyme.models.mp.recipe import analyze_rewrites, check_recipe, load_recipe, require_rewrites, verify_rewrite
from enerzyme.models.mp.recipe.preservation import verify_alternative
from enerzyme.models.mp.recipe.search import enumerate_rewrites, search_inputs
from enerzyme.models.mp.recipe.symmetry import _source
from enerzyme.diagnostics.audit.contracts import CONFIG
from .test_model_symmetry import _model


@pytest.mark.parametrize("name,expected", [
    ("botnet", "scalar_tp_sum project_uvw project_uvu factor_uvu reduce_product"),
    ("mace", "irreps_symmetric_indexed"),
    ("equiformer", "prune_irreps_sum"),
    ("escn", "grid_after_concat"),
    ("dimenet", "bilinear_sum"),
    ("dpa3", "triplet_projection"),
    ("dpa4c", "packed_moment_sum"),
    ("e2former_v2", "neighbor_qk paired_neighbor_sum"),
    ("cace", "density_sum gated_density_product"),
    ("camp", "dyad_sum"),
    ("reann", "symmetric_powers power_density"),
    ("penne", "incidence_sum"),
    ("spinconv", "factor_species_gates spin_fft"),
    ("m3gnet", "windowed_triplet_sum"),
    ("painn", "addcmul_transport_sum"),
])
def test_typed_witnesses_and_corruptions(name, expected):
    spec = _source(load_recipe(CONFIG / f"recipe_{name}.yaml"), "FF01")
    _, programs = check_recipe(spec)
    _, variants, _ = enumerate_rewrites(programs, fuse_edges=True, projections=False, algebra=True, max_variants=128)
    pending = set(expected.split())
    for alternative in variants:
        for key, target in alternative.blocks.items():
            src = programs[key]
            proof = verify_rewrite(src, target)
            require_rewrites(proof)
            for step in proof["steps"]:
                law = step["law"]
                if law not in pending:
                    continue
                pending.remove(law)
                index, op = next((i, o) for i, o in enumerate(target.ops) if list(o.outputs) == step["outputs"])
                if law in ("project_uvu", "project_uvw", "factor_uvu", "reduce_product"):
                    bad = replace(op, literal=dict(op.literal, groups=op.literal["groups"][:-1]))
                elif law == "symmetric_powers":
                    ports = target.ports.copy()
                    ports[op.name] = src.ports[op.name]
                    assert verify_rewrite(src, replace(target, ports=ports))["status"] == "unknown"
                    bad = replace(op, literal=op.literal + 1)
                elif law == "prune_irreps_sum":
                    bad = replace(op, literal=tuple(not flag for flag in op.literal))
                elif law == "grid_after_concat":
                    bad = replace(op, literal=dict(op.literal, projector="missing"))
                elif law == "incidence_sum":
                    other = "sum_receiver" if op.literal == "sum_sender" else "sum_sender"
                    bad = replace(op, literal=other)
                elif law == "triplet_projection":
                    routes = ["incoming" if r == "outgoing" else r for r in op.literal["gathers"]]
                    bad = replace(op, literal=dict(op.literal, gathers=routes))
                elif law in ("paired_neighbor_sum", "packed_moment_sum"):
                    bad = replace(op, inputs=(op.inputs[1], op.inputs[0], *op.inputs[2:]))
                elif len(op.inputs) > 1:
                    bad = replace(op, inputs=op.inputs[::-1])
                else:
                    bad = replace(op, literal=None)
                assert bad != op
                changed = target.ops.copy()
                changed[index] = bad
                result = verify_rewrite(src, replace(target, ops=changed))
                assert result["status"] == "unknown", (law, result)
        if not pending:
            break
    assert not pending


@pytest.mark.parametrize("backend", ["recipe", "inline"])
def test_stale_fx_graph_and_executable_are_separate_checks(backend):
    core = _model("schnet", backend)
    proof = analyze_rewrites(core)
    require_rewrites(proof)
    assert all(block["fx"]["nodes"] > 1 for block in proof["blocks"].values())
    block = core.blocks[0]
    fn = block.fn
    result = next(n for n in fn.graph.nodes if n.op == "output")
    original = result.args
    result.args = ((next(n for n in fn.graph.nodes if n.op == "placeholder"),),)
    # No recompile. The previous generated code and saved IR still agree.
    assert analyze_rewrites(core)["status"] == "unknown"
    fn.recompile()
    result.args = original
    assert analyze_rewrites(core)["status"] == "unknown"
    fn.recompile()
    require_rewrites(analyze_rewrites(core))


@pytest.mark.parametrize("name,backend", [
    ("schnet", "inline"), ("mattersim", "inline"), ("dimenet", "recipe"), ("et", "recipe"),
])
def test_cross_layer_readers_and_slots(name, backend, monkeypatch):
    core = _model(name, backend)
    layers = plan_layers(core)
    _, programs, fuse = search_inputs(core)
    ref, _, _ = enumerate_rewrites(programs, fuse_edges=fuse, projections=True, max_variants=1)

    def proof(plan=layers):
        return verify_alternative(ref, ref.group(), core=core, layers=plan)

    result = proof()
    require_rewrites(result)
    assert len(result["projection_groups"]) == len(layers.projections)
    paths, *rest = layers.projections
    assert proof(replace(layers, projections=(paths[::-1], *rest)))["status"] == "unknown"
    assert proof(replace(layers, projection_fields=("wrong", *layers.projection_fields[1:])))["status"] == "unknown"
    layer = core.get_submodule(paths[0])
    with layer.register_forward_hook(lambda *args: None):
        assert proof()["status"] == "unknown"
    if backend == "inline":
        first = next(b for b in core.blocks if b.fn_inputs)
        monkeypatch.setattr(first, "fn_inputs", {k: "other" for k in first.fn_inputs})
        assert proof()["status"] == "unknown"
    if len(programs) > 1:
        reordered = replace(ref, blocks=dict(reversed(list(programs.items()))))
        assert verify_alternative(ref, reordered)["status"] == "unknown"


def test_stacked_bias_pullback_and_unused_branch():
    x = torch.randn(7, 4, dtype=torch.double, requires_grad=True)
    weights = tuple(x.new_empty(n, 4).normal_().requires_grad_() for n in (2, 5, 3))
    biases = tuple(x.new_empty(n).normal_().requires_grad_() for n in (2, 5, 3))
    original = tuple(F.linear(x, w, b) for w, b in zip(weights, biases))
    packed = project_radial_group(x, weights, biases=biases)
    torch.testing.assert_close(packed, original)

    def responses(values):
        loss = values[0].sin().sum() + values[2].square().sum()
        first = torch.autograd.grad(loss, (x, *weights, *biases), create_graph=True, allow_unused=True)
        assert first[2] is first[5] is None
        second = torch.autograd.grad(first[0].square().sum(), (x, *weights, *biases), allow_unused=True)
        return first, second

    torch.testing.assert_close(responses(packed), responses(original))


def test_repeated_block_radial_cache_and_state_ports(monkeypatch):
    from enerzyme.models.mp.recipe import build_recipe

    model = build_recipe(load_recipe(CONFIG / "recipes/angular.yaml"))
    block, = model.blocks
    proof = analyze_rewrites(model)
    require_rewrites(proof)
    fx = proof["blocks"]["exchange"]["fx"]
    assert fx["extra"][-1] == fx["radial"]["returns"][-1]
    with monkeypatch.context() as patch:
        patch.setattr(block, "cache_key", ("recipe_radial", "unrelated"))
        assert analyze_rewrites(model)["status"] == "unknown"
    monkeypatch.setattr(block, "extra", block.extra[::-1])
    assert analyze_rewrites(model)["status"] == "unknown"


def test_pre_core_prefix_uses_the_same_field():
    core = _model("dpa4", "recipe")
    layers = plan_layers(core)
    assert layers.boundary_projection
    proof = analyze_rewrites(core, layers=layers)
    require_rewrites(proof)
    assert proof["layer_transfers"]["prefix"]["owners"] == list(layers.projections[0])
    wrong = replace(layers, projections=(layers.projections[0][::-1],))
    assert analyze_rewrites(core, layers=wrong)["status"] == "unknown"
    core.pre_sequence[-1].reset_field_name(rbf="other")
    assert analyze_rewrites(core, layers=layers)["status"] == "unknown"


def test_window_and_pair_transfers_cannot_be_retargeted():
    core = _model("so3lr", "recipe")
    layers = plan_layers(core)
    proof = analyze_rewrites(core, layers=layers)
    require_rewrites(proof)
    transfers = proof["layer_transfers"]
    assert transfers["window"]["consumers"] and transfers["pairs"]
    wrong = replace(layers, window_source=0)
    assert analyze_rewrites(core, layers=wrong)["status"] == "unknown"
    wrong = replace(layers, pair_spans=())
    assert analyze_rewrites(core, layers=wrong)["status"] == "unknown"
    end = layers.pair_spans[0][1]
    core.post_sequence[end].reset_field_name(idx_i="idx_j")
    assert analyze_rewrites(core, layers=layers)["status"] == "unknown"


def test_frozen_source_keeps_its_response_contract():
    from enerzyme.models.mp.recipe import build_recipe

    model = build_recipe(load_recipe(CONFIG / "recipes/order_attention.yaml"))
    proof = analyze_rewrites(model)
    require_rewrites(proof)
    frozen = [record for b in proof["blocks"].values() for record in b["reverse"]["frozen"]]
    assert {entry["kind"] for entry in frozen} == {"detached_max"}
