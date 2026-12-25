"""Complete-receiver cuts must keep the live weights, endpoint roles and pullbacks."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from enerzyme.certification import load_model, molecular_graph
from enerzyme.diagnostics.harness import force_step
from enerzyme.models.mp.calibration import _copy_model
from enerzyme.models.mp.fusion import FusionPolicy, compile_layers
from enerzyme.models.mp.nn.radial_projection import WindowedSlice
from enerzyme.models.mp.recipe import analyze_rewrites
from enerzyme.models.mp.recipe.receivers import Layout, Region


RECIPES = Path(__file__).resolve().parents[2] / "enerzyme/config/recipes"
SPHERES = ["example/compiler/attention_so2.yaml", "example/compiler/rotation_bounds.yaml",
           "so2_transport.yaml", "so2_bottleneck.yaml", "enerzyme/config/recipe_equiformer_v2.yaml",
           "enerzyme/config/recipe_equiformer_v3.yaml", "enerzyme/config/recipe_escn.yaml",
           "enerzyme/config/recipe_esen.yaml"]


def graph():
    data = molecular_graph(dict(Ra=[[0., .01, .3], [.6, .1, 0.], [1.1, .8, .2], [-1.4, 1., .1], [2.2, .5, -.7]],
                                Za=[6, 1, 8, 6, 1]))
    # Mix receiving rows, leave an isolated atom, change image offsets.
    order = torch.randperm(len(data["idx_i"]), generator=torch.Generator().manual_seed(812))
    order = order[(data["idx_i"][order] != 0) & (data["idx_j"][order] != 0)]
    for k in ("idx_i", "idx_j", "offsets"):
        data[k] = data[k][order]
    data["offsets"][::3, 1] = .42
    return data


def build(name):
    if name.endswith(".yaml"):
        return load_model((RECIPES.parents[2] if "/" in name else RECIPES) / name, init_seed=43, dtype=torch.float64)
    return load_model(name, init_seed=43, dtype=torch.float64, block_backend="recipe")


def train_step(model, data):
    torch.manual_seed(9)
    offsets = data["offsets"].detach().requires_grad_()
    e, f = force_step(model.train(), dict(data, offsets=offsets))
    return dict(E=e, Fa=f, offsets=offsets.grad, **{k: p.grad for k, p in model.named_parameters()})


@pytest.mark.parametrize("name", [
    "schnet", "painn", "equiformer", "equflashv2", "windowed_attention.yaml", "coordination_attention.yaml",
    "vector.yaml", "sparse_attention.yaml", "species_filter.yaml", "hybrid.yaml", *SPHERES,
])
def test_receiver_replay_and_higher_derivatives(name, monkeypatch):
    model = build(name)
    data = graph()
    reference = train_step(model, data)
    owners = {k: id(p) for k, p in model.named_parameters()}
    keys = tuple(model.state_dict())
    compile_layers(model, policy=FusionPolicy(receiver_tile_edges=4, retain_regions=[0]))
    proof = analyze_rewrites(model, layers=model.layer_plan)
    assert proof["status"] == "certified", proof
    assert proof["layer_transfers"]["receivers"]["edges"] == 4
    visits, run = [], Region.run

    def record(self, layout, *args, **kwargs):
        visits.append(layout.sizes)
        return run(self, layout, *args, **kwargs)

    monkeypatch.setattr(Region, "run", record)
    actual = train_step(model, data)
    active = proof["layer_transfers"]["receivers"]["regions"]
    expected = sum(f"blocks.{i}" in active for i in model.schedule) + ("embed" in active)
    assert len(visits) >= expected > 0 and all(len(x) > 1 for x in visits)
    torch.testing.assert_close(actual, reference, rtol=2e-10, atol=2e-10)
    assert keys == tuple(model.state_dict()) and owners == {k: id(p) for k, p in model.named_parameters()}


def test_deferred_bank_is_per_tile_per_region_and_per_invocation(monkeypatch):
    model = build("painn")
    data = graph()
    compile_layers(model, policy=FusionPolicy(receiver_tile_edges=3))
    model = _copy_model(model)
    seen, materialize = [], WindowedSlice.materialize

    def check(self):
        seen.append(self.rbf.shape[0])
        return materialize(self)

    monkeypatch.setattr(WindowedSlice, "materialize", check)
    actual = train_step(model, data)
    assert max(seen) <= 3
    seen.clear()
    hooked = []
    handle = model.embed.filter_net.register_forward_hook(lambda module, args, out: hooked.append(out.shape[0]))
    torch.testing.assert_close(train_step(model, data), actual)
    assert not seen and hooked == [len(data["idx_i"])]
    handle.remove()
    with torch.no_grad():
        model.embed.filter_net.weight.add_(.1)
    changed = train_step(model, data)
    assert seen and not torch.equal(actual["Fa"], changed["Fa"])
    compile_layers(model, enabled=False)
    torch.testing.assert_close(train_step(model, data), changed)


def test_untrusted_receiver_slots_and_code_are_checked():
    model = compile_layers(build("sparse_attention.yaml"), policy=FusionPolicy(receiver_tile_edges=2))
    plan = model.layer_plan.receiver_plan
    ((path, region),) = plan.regions
    for edit in (dict(roles=region.roles[::-1]), dict(body=region.before), dict(extra=1024)):
        plan.regions = ((path, replace(region, **edit)),)
        assert analyze_rewrites(model, layers=model.layer_plan)["status"] == "unknown"


def test_unsplittable_neighborhood_and_invalid_schedules():
    order = torch.tensor([1, 1, 1, 1, 2, 2])
    layout = Layout(order, 4, 2)
    assert layout.perm is None and layout.sizes == (0, 4, 2)
    assert torch.equal(torch.cat(layout.split(order)), order)
    for options in (dict(receiver_tile_edges=True), dict(receiver_tile_edges=0), dict(retain_regions=[0]),
                    dict(receiver_tile_edges=8, max_variants=2), dict(receiver_tile_edges=8, retain_regions=[1, 1])):
        with pytest.raises(ValueError):
            FusionPolicy(**options)
    with pytest.raises(ValueError, match="Receiver tiling"):
        compile_layers(build("angular.yaml"), policy=FusionPolicy(receiver_tile_edges=4))
    with pytest.raises(ValueError, match="retained"):
        compile_layers(build("scalar.yaml"), policy=FusionPolicy(receiver_tile_edges=8, retain_regions=[1]))


@pytest.mark.parametrize("name", ["painn", "sparse_attention.yaml", "coordination_attention.yaml",
                                  "windowed_attention.yaml", "vector.yaml", "hybrid.yaml", *SPHERES])
def test_masked_receivers_do_not_change_softmax_or_gradients(name):
    from enerzyme.models.mp.recipe.receivers import MaskedReceivers

    data, model = graph(), build(name)
    reference = train_step(model, data)
    model.eval()
    schedule = MaskedReceivers(model)
    # Interleave repeated copies of a valid row with the real input list.
    ids = torch.arange(len(data["idx_i"])).repeat_interleave(2)
    active = ids.new_ones(len(ids), dtype=torch.bool)
    active[1::2] = False
    ids[~active] = 0
    padded = dict(data, **{k: data[k][ids] for k in ("idx_i", "idx_j", "offsets")})
    schedule.active = active
    compile_layers(model)
    model.layer_plan = replace(model.layer_plan, receiver_plan=schedule)
    actual = train_step(model, padded)
    assert schedule.calls == schedule.expected
    offsets = actual.pop("offsets")
    torch.testing.assert_close(offsets[active], reference.pop("offsets"))
    assert torch.count_nonzero(offsets[~active]) == 0
    torch.testing.assert_close(actual, reference, rtol=1.e-10, atol=1.e-10)


def test_masked_schedule_rejects_remapped_edges_and_physical_pairs():
    from enerzyme.models.mp.recipe.receivers import MaskedReceivers

    m = build("painn")
    m.post_sequence[0].reset_field_name(atom_feature="rbf")
    with pytest.raises(ValueError, match="field flow"):
        MaskedReceivers(m)
    with pytest.raises(ValueError, match="readout"):
        MaskedReceivers(build("schnet"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
@pytest.mark.parametrize("capacity", [None, 16])
@pytest.mark.parametrize("name", ["painn", "sparse_attention.yaml", "windowed_attention.yaml", *SPHERES])
def test_radius_graph_capture_guards_and_new_images(name, capacity):
    from enerzyme.models.mp.replay import RadiusGraphReplay

    model = compile_layers(build(name).float().cuda().eval())
    data = {k: ((v.float() if v.is_floating_point() else v).cuda() if torch.is_tensor(v) else v)
            for k, v in graph().items()}
    replay = RadiusGraphReplay(model, data, edge_capacity=capacity)

    def check(batch, *, hit):
        prev = (replay.hits, replay.misses)
        value = replay(batch["Ra"], batch["idx_i"], batch["idx_j"], batch["offsets"])
        torch.testing.assert_close(value, force_step(model, batch), rtol=2e-4, atol=2e-5)
        assert (replay.hits, replay.misses) == (prev[0] + hit, prev[1] + (not hit))
        return value

    variable = capacity is not None
    first = check(data, hit=True)
    snapshot = [x.clone() for x in first]
    check(dict(data, offsets=data["offsets"] * .6, idx_i=data["idx_i"].flip(0),
               idx_j=data["idx_j"].flip(0)), hit=True)
    changed = data["offsets"].clone()
    changed[0] = 10.
    check(dict(data, offsets=changed), hit=variable)
    for count in (3, 21):
        order = torch.arange(count, device="cuda") % len(data["idx_i"])
        view = dict(data, **{k: data[k][order] for k in ("idx_i", "idx_j", "offsets")})
        check(view, hit=variable and count == 3)
    check(dict(data, Ra=data["Ra"] * 20), hit=False)
    check(data, hit=True)
    torch.testing.assert_close(list(first), snapshot, rtol=0, atol=0)
    with pytest.raises(ValueError, match="image"):
        replay(data["Ra"], data["idx_i"], data["idx_j"])
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    actual = replay(data["Ra"], data["idx_i"], data["idx_j"], data["offsets"])
    torch.testing.assert_close(list(actual), snapshot, rtol=2e-4, atol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
@pytest.mark.parametrize("name", ["painn", "sparse_attention.yaml", "equflashv2", "vector.yaml", *SPHERES[:2], *SPHERES[-2:]])
def test_force_loss_replay_updates_match_and_preserve_gradient_ownership(name):
    from enerzyme.models.mp.replay import ForceLossReplay

    net = compile_layers(build(name).cuda().train())
    one = graph()
    data = {k: torch.cat((x, x + (5 if k in ("idx_i", "idx_j") else 0))).cuda()
            for k, x in one.items() if torch.is_tensor(x)}
    data.update(N=[5, 5], batch_seg=torch.arange(2, device="cuda").repeat_interleave(5))
    step = ForceLossReplay(net, data, edge_capacity=26, energy_weight=.2)
    opt = [torch.optim.SGD(m.parameters(), lr=1.e-4, momentum=.9) for m in (net, step.model)]
    generator = torch.Generator().manual_seed(233)
    for j, count in enumerate((24, 18, 32, 24)):
        edge = torch.arange(count, device="cuda") % 24
        inputs = dict(data, **{k: data[k][edge] for k in ("idx_i", "idx_j", "offsets")})
        xyz = inputs["Ra"] = (data["Ra"] * (1 + .02 * j)).requires_grad_()
        inputs["offsets"][j] += 10. * j
        y = torch.randn(2, generator=generator).double().cuda()
        dy = torch.randn(xyz.shape, generator=generator).double().cuda()
        net.zero_grad(set_to_none=True)
        out = net(dict(inputs))
        loss = .2 * (out["E"] - y).square().mean() + (out["Fa"] - dy).square().mean()
        loss.backward()
        actual = step(xyz, inputs["idx_i"], inputs["idx_j"], y, dy, inputs["offsets"])
        torch.testing.assert_close(actual, (loss, out["E"], out["Fa"]), rtol=2.e-9, atol=1.e-9)
        for p, q in zip(net.parameters(), step.model.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, rtol=1.e-8, atol=1.e-9)
        for optimizer in opt:
            torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.)
            optimizer.step()
        if j == 0:
            saved = next(p.grad for p in step.model.parameters() if p.grad is not None)
            copy = saved.clone()
        torch.testing.assert_close(saved, copy, rtol=0., atol=0.)
    torch.testing.assert_close(dict(net.named_parameters()), dict(step.model.named_parameters()))
    assert step.hits == 3 and step.misses == 1
    with pytest.raises(ValueError, match="label"):
        step(xyz, inputs["idx_i"], inputs["idx_j"], y[:1], dy, inputs["offsets"])
    def reject_change():
        with pytest.raises(ValueError, match="training"):
            step(xyz, inputs["idx_i"], inputs["idx_j"], y, dy, inputs["offsets"])

    step.model.pre_sequence[1].eval()
    reject_change()
    step.model.train()
    hook = step.model.register_forward_hook(lambda *args: None)
    reject_change()
    hook.remove()
    step.model.register_buffer("extra", y)
    reject_change()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_training_replay_refuses_stochastic_step():
    from enerzyme.models.mp.replay import ForceLossReplay

    net = build("windowed_attention.yaml").cuda().train()
    data = {k: v.cuda() if torch.is_tensor(v) else v for k, v in graph().items()}
    state = torch.cuda.get_rng_state()
    with pytest.raises(ValueError, match="random"):
        ForceLossReplay(net, data, edge_capacity=16)
    assert torch.equal(torch.cuda.get_rng_state(), state)


@pytest.mark.parametrize("tiled", [False, True])
def test_static_contracts_transfer_only_through_a_checked_plan(tiled):
    from enerzyme import assess, certify

    policies = dict(policy=FusionPolicy(receiver_tile_edges=4)) if tiled else {}
    model = compile_layers(build("painn").eval(), **policies)
    plan = model.layer_plan
    assert certify(model).status == "unsupported"
    report = assess(model)
    assert report["status"] == "pass", report
    assert ("receivers" in report["contracts"]["rewrites"]["layer_transfers"]) == tiled
    assert model.layer_plan is plan
    # Retain the old fields but replace one of the executable methods.
    if tiled:
        object.__setattr__(plan.receiver_plan.regions[0][1].body, "tile", lambda *_: {})
    else:
        object.__setattr__(plan, "core_inputs", lambda *_: {})
    assert assess(model)["status"] == "review"


def test_static_layer_proof_does_not_explain_dynamic_dispatch():
    from enerzyme import assess

    model = compile_layers(build("painn").eval(), policy=FusionPolicy())
    report = assess(model)
    assert report["status"] == "review" and "unsupported" in report
    assert "layer_transfers" not in report["contracts"]["rewrites"]
