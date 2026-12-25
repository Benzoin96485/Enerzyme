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
        return load_model(RECIPES / name, init_seed=43, dtype=torch.float64)
    return load_model(name, init_seed=43, dtype=torch.float64, block_backend="recipe")


def train_step(model, data):
    torch.manual_seed(9)
    offsets = data["offsets"].detach().requires_grad_()
    e, f = force_step(model.train(), dict(data, offsets=offsets))
    return dict(E=e, Fa=f, offsets=offsets.grad, **{k: p.grad for k, p in model.named_parameters()})


@pytest.mark.parametrize("name", [
    "schnet", "painn", "equiformer", "equflashv2", "windowed_attention.yaml", "coordination_attention.yaml",
    "vector.yaml", "sparse_attention.yaml", "species_filter.yaml",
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
    assert len(visits) >= len(model.schedule) and all(len(x) > 1 for x in visits)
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
    for name in ("angular.yaml", "hybrid.yaml"):
        with pytest.raises(ValueError, match="Receiver tiling"):
            compile_layers(build(name), policy=FusionPolicy(receiver_tile_edges=4))
    with pytest.raises(ValueError, match="retained"):
        compile_layers(build("scalar.yaml"), policy=FusionPolicy(receiver_tile_edges=8, retain_regions=[1]))


@pytest.mark.parametrize("name", ["painn", "sparse_attention.yaml", "coordination_attention.yaml",
                                  "windowed_attention.yaml", "vector.yaml"])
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
@pytest.mark.parametrize("name", ["painn", "sparse_attention.yaml", "windowed_attention.yaml"])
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
