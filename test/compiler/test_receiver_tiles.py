"""Complete-receiver cuts must keep the live weights, endpoint roles and pullbacks."""

from contextlib import nullcontext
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
BOUND_SPHERES = ("escn", "equiformer_v2", "equiformer_v3", "esen")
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
    if name == "shared_factor":
        # The optimizer factors the first weighted sum. Its receiver
        # table is also read by the second sum at global sender indices.
        ops = [
            ["r", "linear", "rbf", "C"], ["w", "mul", "r", "window"],
            ["xi", "receiver", "x"], ["xm", "mul", "w", "xi"], ["a", "sum_receiver", "xm"],
            ["xj", "sender", "x"], ["ym", "mul", "w", "xj"], ["b", "sum_receiver", "ym"],
            ["out", "add", "a", "b"],
        ]
        spec = dict(schema=1, channels=8, num_rbf=6, cutoff=5., edge_convention="receiver_i", vectors=False,
                    blocks=dict(pair=dict(ops=ops, returns=["out"])), schedule=["pair"])
        return load_model(spec, init_seed=13, dtype=torch.float64)
    if name.endswith(".yaml"):
        return load_model((RECIPES.parents[2] if "/" in name else RECIPES) / name, init_seed=43, dtype=torch.float64)
    return load_model(name, init_seed=43, dtype=torch.float64, block_backend="recipe")


def test_fixed_slots_keep_order_and_detect_short_range_overflow():
    from enerzyme.models.mp.replay import _compact_rows

    # Cover empty lists, gaps, long inactive tails and overflows.
    for width in range(1, 7):
        for mask in range(1 << width):
            active = torch.tensor([bool(mask & (1 << j)) for j in range(width)])
            ids = active.nonzero().flatten()
            for cap in range(1, width + 1):
                rows, present, valid = _compact_rows(active, torch.arange(cap))
                assert bool(valid) == (0 < len(ids) <= cap)
                assert len(rows) == cap and bool(((0 <= rows) & (rows < width)).all())
                assert torch.equal(present, torch.arange(cap) < len(ids))
                assert torch.equal(rows[present], ids[:cap])
                if len(ids):
                    assert active[rows].all()  # inactive slots also borrow legal geometry


def test_radial_capture_selects_only_the_validated_snapshot():
    from enerzyme.models.layers.geometry import _CAPTURE_ROWS
    from enerzyme.models.mp.precision_core import _radial_prefix

    original = build("allegro")
    snapshot = _copy_model(original)
    for model in (original, snapshot):
        model._precision_radial = True
    rows = torch.tensor([1, 3])
    data = graph()
    data["Ra"].requires_grad_()
    ranges = snapshot.pre_sequence[1]
    token = _CAPTURE_ROWS.set((ranges, lambda distance: rows))
    try:
        assert _radial_prefix(snapshot)
        assert "_edge_indices" not in vars(ranges)
        assert torch.equal(snapshot(dict(data))["idx_i_sr"], data["idx_i"][rows])
        assert torch.equal(original(dict(data))["idx_i_sr"], data["idx_i"])
        with ranges.register_forward_hook(lambda *_: None), pytest.raises(ValueError, match="changed"):
            snapshot(dict(data))
    finally:
        _CAPTURE_ROWS.reset(token)
    assert torch.equal(snapshot(dict(data))["idx_i_sr"], data["idx_i"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_replay_radial_prefix_uses_current_mask_and_keeps_eager_retry():
    from enerzyme.models.mp.replay import RadiusGraphReplay

    model = build("allegro").float().cuda().eval()
    model.pre_sequence[2].double()
    model._precision_radial = True
    compile_layers(model)
    data = {k: (v.float() if v.is_floating_point() else v).cuda() if torch.is_tensor(v) else v
            for k, v in graph().items()}
    replay = RadiusGraphReplay(model, data)
    for factor in (1., 3., .9):
        x = data["Ra"] * factor
        pred = replay(x, data["idx_i"], data["idx_j"], data["offsets"])
        torch.testing.assert_close(pred, force_step(model, dict(data, Ra=x)), rtol=2e-4, atol=2e-5)
    assert (replay.hits, replay.misses) == (2, 1)


def train_step(model, data):
    torch.manual_seed(9)
    offsets = data["offsets"].detach().requires_grad_()
    e, f = force_step(model.train(), dict(data, offsets=offsets))
    return dict(E=e, Fa=f, offsets=offsets.grad, **{k: p.grad for k, p in model.named_parameters()})


@pytest.mark.parametrize("name", [
    "nequip", "mace", "botnet", "cluster_correlation.yaml", "moment_normalization.yaml",
    "schnet", "painn", "equiformer", "equflashv2", "windowed_attention.yaml", "coordination_attention.yaml",
    "vector.yaml", "sparse_attention.yaml", "species_filter.yaml", "hybrid.yaml", "shared_factor", *SPHERES, *BOUND_SPHERES,
])
@pytest.mark.parametrize("retain", [(), (0,)])
def test_receiver_replay_and_higher_derivatives(name, retain, monkeypatch):
    model = build(name)
    data = graph()
    reference = train_step(model, data)
    owners = {k: id(p) for k, p in model.named_parameters()}
    keys = tuple(model.state_dict())
    compile_layers(model, policy=FusionPolicy(receiver_tile_edges=4, retain_regions=retain))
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


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="requires CUDA")
@pytest.mark.parametrize("name", ["nequip", "mace", "cluster_correlation.yaml"])
def test_checkpoint_keeps_channel_schedule_across_the_force_loss(name):
    pytest.importorskip("triton")
    from enerzyme.models.mp.nn.md_kernels import channel_product_kernels, md_inference_kernels

    net = build(name).float().cuda().train()
    data = {k: (v.to(device="cuda", dtype=torch.float32 if v.is_floating_point() else v.dtype)
                if torch.is_tensor(v) else v) for k, v in graph().items()}

    def step(schedule):
        net.zero_grad(set_to_none=True)
        policy = nullcontext() if schedule else md_inference_kernels(False)
        with channel_product_kernels("segmented") as counts, policy:
            out = net(dict(data, Ra=data["Ra"].detach().requires_grad_()))
        visits = counts["attempts"]
        # The two passes may be in different scopes. Recompute using
        # the exact forward choices, including the explicit opt-out.
        with channel_product_kernels("joint") as other, md_inference_kernels(False) if schedule else nullcontext():
            (out["E"].square().mean() + out["Fa"].square().mean()).backward()
        assert other["executed"] == 0
        return dict(E=out["E"], Fa=out["Fa"], **{k: p.grad for k, p in net.named_parameters()}), visits, counts

    reference = step(False)[0]
    compile_layers(net, policy=FusionPolicy(receiver_tile_edges=4))
    plain, calls, counts = step(False)
    assert counts["segmented"] == 0 and counts["attempts"] > calls
    torch.testing.assert_close(plain, reference, atol=3.e-4, rtol=3.e-4)
    actual, calls, counts = step(True)
    assert counts["segmented"] > 0 and counts["attempts"] > calls
    torch.testing.assert_close(actual, reference, atol=3.e-4, rtol=3.e-4)


@pytest.mark.parametrize("with_hooks", [False, True])
def test_tile_vjp_reuses_parameter_leaves_and_drops_unused_branches(with_hooks):
    from enerzyme.models.mp.nn.recompute import tile_checkpoint

    torch.manual_seed(17)
    net = torch.nn.Linear(4, 4).double().train()
    net.unused = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
    x = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)

    def tile(data):
        a, b, c = data["extra"]
        return data["owner"](a * b + c).sin(), a.cos()

    def evaluate(recompute):
        # A parameter also computed the input. Repeated operands must
        # receive distinct local partials before their gradients add.
        y = net(x)
        call = tile_checkpoint(tile, net) if recompute else tile
        value, _ = call(dict(owner=net, extra=(y, y, x)))
        v = value.square().mean()
        first = torch.autograd.grad(v, x, create_graph=True)[0]
        second = torch.autograd.grad(first.square().sum(), (x, *net.parameters()),
                                     create_graph=True, allow_unused=True)
        assert second[-1] is None
        third = torch.autograd.grad(sum(t.sin().sum() for t in second[:-1]), (x, net.weight, net.bias))
        return value, first, second, third

    calls = []
    if with_hooks:
        net.weight.register_hook(lambda g: calls.append(g.detach().clone()))
    expected = evaluate(False)
    original = calls.copy()
    calls.clear()
    actual = evaluate(True)
    torch.testing.assert_close(actual, expected, rtol=1.e-11, atol=1.e-11)
    torch.testing.assert_close(calls, original)


@pytest.mark.parametrize("name", ["nequip", "cluster_correlation.yaml", "moment_normalization.yaml"])
def test_frozen_receiver_checkpoint_matches_ordinary_energy_and_forces(name):
    net = build(name).eval().requires_grad_(False)
    graph_data = graph()

    def step():
        out = net(dict(graph_data, Ra=graph_data["Ra"].detach().requires_grad_()))
        return out["E"], out["Fa"]

    expected = step()
    compile_layers(net, policy=FusionPolicy(receiver_tile_edges=4))
    torch.testing.assert_close(step(), expected, rtol=2.e-10, atol=2.e-10)


def test_tile_vjp_rejects_rebound_parameter_and_restores_precision():
    from enerzyme.models.mp.nn.recompute import tile_checkpoint

    net = torch.nn.Linear(3, 2)
    x = torch.randn(2, 3, requires_grad=True)
    visited = []

    def tile(data):
        visited.append(torch.is_autocast_enabled("cpu"))
        return (data["owner"](data["x"]).cos(),)

    call = tile_checkpoint(tile, net)
    y, = call(dict(owner=net, x=x))
    with torch.autocast("cpu"):
        torch.autograd.grad(y.sum(), x)
    assert len(visited) == 2 and not any(visited)
    y, = call(dict(owner=net, x=x))
    net.weight = torch.nn.Parameter(net.weight.detach().clone())
    with pytest.raises(RuntimeError, match="parameters changed"):
        torch.autograd.grad(y.sum(), x)


def test_tile_vjp_does_not_retain_expanded_edge_activations():
    import weakref

    from enerzyme.models.mp.nn.recompute import tile_checkpoint

    net = torch.nn.Sequential(torch.nn.Linear(2, 41), torch.nn.SiLU(), torch.nn.Linear(41, 3)).double()
    x = torch.randn(11, 2, dtype=torch.float64, requires_grad=True)
    saved = []

    def pack(t):
        packed = t.detach()
        saved.append((tuple(t.shape), weakref.ref(packed)))
        return packed

    def forward(data):
        return (data["owner"](data["rbf"]),)

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        y, = tile_checkpoint(forward, net)(dict(owner=net, rbf=x))
        dx, = torch.autograd.grad(y.sum(), x, create_graph=True)
    # A local VJP can save expanded rows while it executes. No such
    # storage may survive until the force loss starts its backward.
    live = [shape for shape, value in saved if value() is not None]
    assert (11, 2) in live and (11, 41) not in live
    dw, = torch.autograd.grad(dx.square().sum(), net[0].weight)
    ref, = torch.autograd.grad(net(x).sum(), x, create_graph=True)
    expected, = torch.autograd.grad(ref.square().sum(), net[0].weight)
    torch.testing.assert_close(dw, expected)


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


@pytest.mark.parametrize("retain", [False, True])
def test_seeded_receiver_uses_local_residual_global_senders_and_empty_rows(retain):
    from enerzyme.models.mp.dataflow import Op
    from enerzyme.models.mp.recipe.ir import Port, Program
    from enerzyme.models.mp.recipe.receivers import _region

    node, edge = Port("node", "0e", 1), Port("edge", "0e", 1)
    program = Program(
        dict(x=node, send=edge, updated=node, total=node),
        [Op(("send",), "sender", ("x",)),
         Op(("updated",), "index_add_receiver", ("send", "x")),
         Op(("total",), "sum_receiver", ("send",))],
        ("updated", "total"), None,
    )
    region = _region(program, (), None)
    owner = torch.nn.Module()
    # Unsorted rows. The first tile contains only isolated atom zero.
    # Receiver one must see (1e8 - 1e8) + 1, not 1e8 + (-1e8 + 1).
    i = torch.tensor([2, 1, 1, 2])
    j = torch.tensor([0, 3, 4, 1])
    layout = Layout(i, 5, 1)
    assert layout.sizes[0] == 0
    x = torch.tensor([[7.], [1.e8], [3.], [-1.e8], [1.]], requires_grad=True)
    updated, total = region.run(layout, retain, owner, x=x, i=i, j=j, n=len(x))
    reference = x.index_add(0, i, x[j])
    assert reference[1].item() == 1.
    torch.testing.assert_close(updated, reference, atol=0, rtol=0)
    torch.testing.assert_close(total, torch.zeros_like(x).index_add(0, i, x[j]), atol=0, rtol=0)
    # The padded row is an extra receiver, never an additional sender.
    redirected = i.clone()
    redirected[0] = len(x)
    masked, _ = region.masked(redirected, i, len(x), owner, x=x, i=i, j=j, n=len(x))
    torch.testing.assert_close(masked, x.index_add(0, i[1:], x[j[1:]]), rtol=0, atol=0)

    def derivatives(y):
        g, = torch.autograd.grad(y.square().sum(), x, create_graph=True)
        return g, torch.autograd.grad(g.sum(), x)[0]

    torch.testing.assert_close(derivatives(updated), derivatives(reference))


def test_seeded_receiver_binding_preserves_full_force_loss():
    pytest.importorskip("xequinet.nn.model")
    model = build("xpainn")
    data = graph()
    expected = train_step(model, data)
    compile_layers(model, policy=FusionPolicy(receiver_tile_edges=2))
    plan = model.layer_plan
    assert analyze_rewrites(model, layers=plan)["status"] == "certified"
    torch.testing.assert_close(train_step(model, data), expected, rtol=2e-10, atol=2e-10)
    path, region = plan.receiver_plan.regions[0]
    changed = replace(region, initial=(None,) * len(region.initial))
    plan.receiver_plan.regions = ((path, changed), *plan.receiver_plan.regions[1:])
    assert analyze_rewrites(model, layers=plan)["status"] == "unknown"


def test_receiver_balance_keeps_neighborhoods_and_rejects_bad_cuts():
    # Same 3 unsplit tiles and the same stable edge order, with no tiny tail.
    i = torch.arange(20).repeat(3)
    assert Layout(i, 20, 24).sizes == (24, 24, 12)
    balanced = Layout(i, 20, 24, balance=True)
    assert balanced.sizes == (21, 21, 18)
    rows = torch.cat([row + a for row, (a, _) in zip(balanced.i, balanced.ranges, strict=True)])
    assert torch.equal(rows, i.sort().values)
    assert torch.equal(torch.cat(balanced.split(torch.arange(len(i)))), torch.argsort(i, stable=True))
    # Quantiles that cross an oversized neighborhood cannot split or grow it.
    i = torch.tensor([1, 1, 1, 1, 2, 2])
    assert Layout(i, 4, 2, balance=True).sizes == (0, 4, 2)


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


@pytest.mark.parametrize("name", ["cluster_correlation.yaml", "moment_normalization.yaml",
                                  "example/compiler/two_hop_channels.yaml", "painn", "sparse_attention.yaml", "coordination_attention.yaml",
                                  "windowed_attention.yaml", "vector.yaml", "hybrid.yaml", "shared_factor", *SPHERES, *BOUND_SPHERES])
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


def test_receiver_schedule_rejects_replaced_edge_primitive():
    from enerzyme.models.mp.recipe.continuity import explain_continuity
    from enerzyme.models.mp.recipe.symmetry import analyze_symmetry
    from enerzyme.models.mp.recipe.receivers import MaskedReceivers, ReceiverPlan

    model = _copy_model(build("scalar.yaml").float().train())
    assert "unsupported" not in analyze_symmetry(model)
    assert explain_continuity(model)["status"] == "guarded"
    MaskedReceivers(model)
    # The generated FX call still has identical operands and source
    # code, but this replacement now couples different receiver groups.
    model.blocks[0].fn.op_w1 = torch.nn.Softmax(dim=0)
    assert "module structure" in analyze_symmetry(model)["unsupported"]
    assert explain_continuity(model)["status"] == "unknown"
    assert analyze_rewrites(model)["status"] == "unknown"
    with pytest.raises(ValueError, match="recipe module structure"):
        MaskedReceivers(model)
    with pytest.raises(ValueError, match="recipe module structure"):
        ReceiverPlan(model, 4, ())


@pytest.mark.parametrize("name", ["scalar.yaml", "painn"])
def test_receiver_tiles_check_the_live_primitive(name):
    model = build(name)
    policy = FusionPolicy(receiver_tile_edges=2)
    compile_layers(model, policy=policy)
    if name == "scalar.yaml":
        model.blocks[0].fn.op_w1 = torch.nn.Softmax(dim=0)
    else:
        model.embed.filter_net = torch.nn.Sequential(model.embed.filter_net, torch.nn.Softmax(dim=0))
    for action in (lambda: train_step(model, graph()), lambda: compile_layers(model, policy=policy)):
        with pytest.raises(ValueError, match="module structure|changed after construction"):
            action()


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
@pytest.mark.parametrize("name", ["painn", "cluster_correlation.yaml", "sparse_attention.yaml",
                                  "windowed_attention.yaml", *SPHERES])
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
@pytest.mark.parametrize("name", ["painn", "sparse_attention.yaml", "equflashv2", "vector.yaml",
                                  "example/compiler/two_hop_channels.yaml", *SPHERES[:2], *SPHERES[-2:]])
def test_force_loss_replay_updates_match_and_preserve_gradient_ownership(name):
    from enerzyme.models.mp.replay import ForceLossReplay

    net = compile_layers(build(name).cuda().train())
    one = graph()
    data = {k: torch.cat((x, x + (5 if k in ("idx_i", "idx_j") else 0))).cuda()
            for k, x in one.items() if torch.is_tensor(x)}
    data.update(N=[5, 5], batch_seg=torch.arange(2, device="cuda").repeat_interleave(5))
    # Exercise both kinds of misses and optimizer updates across them.
    compact = name in ("painn", "sparse_attention.yaml", "equflashv2")
    step = ForceLossReplay(net, data, edge_capacity=26, active_capacity=24 if compact else None, energy_weight=.2)
    opt = [torch.optim.SGD(m.parameters(), lr=1.e-4, momentum=.9) for m in (net, step.model)]
    generator = torch.Generator().manual_seed(233)
    sizes = (24, 18, 32, 26, 24) if compact else (24, 18, 32, 24)
    for j, count in enumerate(sizes):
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
    assert step.hits == 3 and step.misses == 1 + compact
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


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="CUDA graph capture")
@pytest.mark.parametrize("name", ["allegro", "example/compiler/two_hop_channels.yaml"])
def test_fixed_force_loss_replay_rechecks_pairs_and_publishes_fresh_gradients(name):
    from enerzyme.models.mp.nn.md_kernels import channel_product_kernels
    from enerzyme.models.mp.replay import ForceLossReplay

    pytest.importorskip("triton")
    net = compile_layers(build(name).float().cuda().train())
    data = {k: v.to("cuda", torch.float32 if v.is_floating_point() else v.dtype) if torch.is_tensor(v) else v
            for k, v in graph().items()}
    with channel_product_kernels("direct") as counts:
        step = ForceLossReplay(net, data, energy_weight=.2)
        assert counts["executed"] > 0 and counts["launches"] > 0
        for j in range(4):
            # New pairs of the same length can hit. A cutoff crossing
            # or changed count requires fresh evaluation, then a hit again.
            start = 1 if j == 2 else 0
            b = {**data, **{k: data[k].roll(j, 0)[start:] for k in ("idx_i", "idx_j", "offsets")}}
            x = b["Ra"] = (data["Ra"] * (1. - .02 * j)).requires_grad_()
            if j == 1:
                b["offsets"][0] += 10.
            y, dy = x.new_full((1,), .3 + .1 * j), .03 * x.detach()
            out = net(b)
            loss = .2 * (out["E"] - y).square().mean() + (out["Fa"] - dy).square().mean()
            expected = torch.autograd.grad(loss, tuple(net.parameters()), allow_unused=True)
            actual = step(x, b["idx_i"], b["idx_j"], y, dy, b["offsets"])
            grads = tuple(p.grad for p in step.model.parameters())
            torch.testing.assert_close((actual, grads), ((loss, out["E"], out["Fa"]), expected),
                                       rtol=1.e-4, atol=1.e-4)
            with torch.no_grad():
                for model, values in ((net, expected), (step.model, grads)):
                    for p, grad in zip(model.parameters(), values, strict=True):
                        if grad is not None:
                            p.add_(grad, alpha=-1.e-5)
    assert (step.hits, step.misses) == (2, 2)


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
