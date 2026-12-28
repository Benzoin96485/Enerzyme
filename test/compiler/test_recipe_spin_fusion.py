"""Algebraic replay for endpoint gates and full periodic spin kernels."""

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy
from enerzyme.models.mp.nn.pair import SpeciesMixture, factor_species_gates
from enerzyme.models.mp.recipe import explain_rewrites
from enerzyme.models.spinconv.interaction import ProjectedSpinConvolution, spin_fft
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline
from .test_recipe_algebra import profile, step
from ..helpers.recipe_basis import assert_basis_search
from ..recipe_models.test_recipe_spinconv import CONFIG, _models


def _select(net, event, workspace_bytes=128 << 20):
    compile_layers(net, policy=FusionPolicy(profile(event), workspace_bytes=workspace_bytes))
    search = net.layer_plan.recipe_search
    return next(c for c in search.candidates if c.key["graph_id"] == event["workload"]["graph_id"])


def _events(trace):
    return [e for e in trace if e["workload"]["rule"] == "recipe_contractions"]


@pytest.mark.parametrize("empty", [False, True])
def test_spin_plan_replays_on_selected_graph(empty):
    native, variants = _models(cap=1)
    net, pairs = variants[-1]
    data = make_batch(random_molecules(107, [1] if empty else [5, 4, 1], density=0.12))
    if not empty:
        data["offsets"] = torch.zeros(len(data["idx_i"]), 3, dtype=torch.double)
        data["offsets"][0, 0] = 0.23
    assert not explain_rewrites(net)["candidates"]
    source = explain_rewrites(net, algebra=True)
    candidates = source["candidates"]
    assert sorted((c["operations"].count("factor_species_gates"), c["operations"].count("spin_fft"))
                  for c in candidates) == [(0, 3), (7, 0), (7, 3)]

    reference, _ = step(native, data)
    params = dict(net.named_parameters())
    compile_layers(net, policy=FusionPolicy(algebra=True))
    _, trace = step(net, data)
    events = _events(trace)
    plan = net.layer_plan.recipe_search.describe()
    assert_basis_search(plan, source, blocks=[0])
    # The radial projections require at least one live row.
    graphs = (source if empty else plan)["candidates"]
    assert [e["workload"]["graph_id"] for e in events] == [c["graph_id"] for c in graphs]
    assert not any(e["selected"] for e in events)
    for event in events:
        workload = event["workload"]
        edges = workload["layout"][0][0]
        assert edges == 0 if empty else 0 < edges < len(data["idx_i"])
        assert workload["layout"] == [[edges, 0]] * len(net.blocks)
        assert event["workspace_bytes"] > 0
        execution = _select(net, event)
        # Instrument the borrowed graph. With a cap it must still be used on
        # the selected subgraph, even though the plan lives in its parent.
        rows = []
        with execution.blocks[1].fn.register_forward_hook(lambda _, args, out: rows.append(args[1].shape[0])):
            actual, trace = step(net, data)
        assert rows == [edges]
        assert [e["workload"] for e in trace if e["selected"]] == [workload]
        torch.testing.assert_close(actual[:2], reference[:2], rtol=1e-9, atol=1e-10)
        for p, q in pairs:
            torch.testing.assert_close(q.grad, p.grad, rtol=1e-9, atol=1e-10)
        assert dict(net.named_parameters()) == params

    both = next(e for e in events if len(set(e["workload"]["operations"])) == 2)
    _select(net, both, workspace_bytes=1)
    assert not any(e["selected"] for e in _events(step(net, data)[1]))
    if not empty:
        _select(net, both)
        calls = []
        with net.blocks[1].fn.op_spin.conv.register_forward_hook(lambda *args: calls.append(True)):
            assert not any(e["selected"] for e in _events(step(net, data)[1]))
        assert calls == [True]


def test_species_gates_outside_spin_grid():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        net = build("recipe", *recipe_pipeline(CONFIG / "recipes/degree_normalized.yaml")).double()
        for mixture in net.modules():
            if isinstance(mixture, SpeciesMixture):
                with torch.no_grad():
                    mixture.source.weight.uniform_(-0.8, 0.8)
                    mixture.target.weight.uniform_(-0.8, 0.8)
    data = make_batch(random_molecules(107, [5, 4, 1], density=0.12))
    compile_layers(net, policy=FusionPolicy(algebra=True))
    reference, trace = step(net, data)
    ops = {"factor_species_gates", "gather_weighted_sum"}
    event = next(e for e in _events(trace) if set(e["workload"]["operations"]) == ops)
    _select(net, event)
    actual, trace = step(net, data)
    assert [e["workload"] for e in trace if e["selected"]] == [event["workload"]]
    torch.testing.assert_close(actual, reference, rtol=1e-9, atol=1e-10)


def test_factored_gates_preserve_hooks_and_unused_parameters():
    layer = SpeciesMixture(6, 4, 3)
    inputs = torch.randn(3, 6)
    source, target = torch.tensor([1, 0, 1, 0]), torch.tensor([2, 2, 0, 1])
    assert not factor_species_gates(layer, inputs, source[:0], target[:0]).requires_grad
    called = []
    with layer.logits.register_forward_pre_hook(lambda _, args: called.append(args[0].shape)):
        factor_species_gates(layer, inputs, source, target)
    assert called == [(4, 8)]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("length", [5, 6])
def test_spin_fft_periodic_derivatives(length, device, monkeypatch):
    from enerzyme.models.spinconv import interaction

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(993)
        layer = ProjectedSpinConvolution(4, 8, 3, length, 2).double().to(device)
        x = torch.randn(5, 4, dtype=torch.double).to(device).requires_grad_()
        w = torch.randn(4, 21, dtype=torch.double).to(device).requires_grad_()
        projection = (torch.randint(5 * 3 * length, w.shape).to(device), w, torch.randint(5, (21,)).to(device))

    def derivatives(out):
        inputs = (x, w, *layer.parameters())
        dx, dw = torch.autograd.grad(out.sin().sum(), (x, w), create_graph=True)
        grads = torch.autograd.grad(dx.square().sum() + dw.square().sum(), inputs)
        return out, dx, dw, grads

    calls = []
    pool = interaction.longitude_pool

    def observe(spin, grid):
        calls.append(grid.shape)
        return pool(spin, grid)

    monkeypatch.setattr(interaction, "longitude_pool", observe)
    expected = derivatives(layer(x, projection))
    actual = derivatives(spin_fft(layer, x, projection))
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    hooks = []
    with layer.act.register_forward_pre_hook(lambda _, args: hooks.append(args[0].shape[-1])):
        spin_fft(layer, x, projection)
    assert hooks == [length + int(length % 2 == 0)]
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "medium")
    spin_fft(layer.float(), x.float(), (projection[0], w.float(), projection[2]))
    assert calls == [(5, 4, 3, length)]
