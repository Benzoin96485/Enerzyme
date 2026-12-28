"""Move linear work from repeated edge/slot rows back to nodes."""

from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.nn.gather_projection import gather_concat_projection
from enerzyme.models.mp.recipe import build_recipe, explain_rewrites
from enerzyme.diagnostics.audit.forces import _activate_zero_matrices
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline


RULE = "gather_concat_projection"
CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config"


@pytest.fixture(autouse=True)
def _seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        yield


def _step(net, data):
    net.zero_grad(set_to_none=True)
    with trace_fusions() as rows:
        out = net(dict(data, Ra=data["Ra"].clone().requires_grad_()))
        (out["E"].square().mean() + (out["Fa"] - data["Ra"].cos()).square().mean()).backward()
    results = {k: out[k].detach() for k in ("E", "Fa", "atom_feature")}
    return (results, {k: p.grad for k, p in net.named_parameters()}), [r for r in rows if r["selected"]], rows


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(("name", "site"), [
    ("allscaip", "seed.mix"),
    ("tensornet", "seed.pair_mix"),
    ("tensornet2", "seed.pair_mix"),
    # The pair sum still needs both unprojected rows here.
    ("dpa4c", "moments.pre"),
    ("radial_modes", "filter.logits"),
])
def test_measured_replay_preserves_forces_and_training(name, site, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    path = "recipes/radial_modes.yaml" if name == "radial_modes" else f"recipe_{name}.yaml"
    layers, params = recipe_pipeline(CONFIG / path)
    net = build("recipe", layers, params).double()
    if name == "allscaip":
        assert _activate_zero_matrices(net, 0.03)
    net.to(device)
    mols = random_molecules(418, [5, 4, 1])
    mols[0]["Q"], mols[1]["S"] = 1.0, 2.0
    data = {k: v.to(device) if torch.is_tensor(v) else v for k, v in make_batch(mols).items()}
    assert all(RULE not in c["operations"] for c in explain_rewrites(net)["candidates"])
    # Leave room for the two lowered CPU basis schedules as well as
    # the individual seed rewrite, following the all-sites candidate.
    limit = 10 if name == "tensornet2" and device == "cpu" else 8
    compile_layers(net, policy=FusionPolicy(algebra=True, max_variants=limit))
    expected, selected, rows = _step(net, data)
    assert not selected
    sites = [f"{site}:{RULE}"]
    if name == "dpa4c":
        sites.append("moments.sum1:packed_moment_sum")
    event = next(r for r in rows if r["workload"].get("sites") == sites)
    synthetic = dict(event, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    profile = dict(format=FORMAT, records=[synthetic], algebra=True, max_variants=limit)
    policy = FusionPolicy(profile)
    compile_layers(net, policy=policy)
    actual, selected, _ = _step(net, data)
    assert [r["workload"] for r in selected] == [event["workload"]]
    torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-9)
    if name == "allscaip":
        layer = net.blocks[0].fn.op_mix
        assert torch.count_nonzero(layer.weight.grad)
        assert event["workload"]["slot_shape"] == [10, 5]
        assert event["workspace_bytes"] == (10 + 10 * 5) * layer.out_features * 8
        changed = dict(event["workload"], slot_shape=[10, 6])
        assert not policy.decide(event["target"], changed, event["workspace_bytes"])[0]
        seen = []
        with layer.register_forward_pre_hook(lambda m, args: seen.append(args[0].shape)):
            hooked, selected, _ = _step(net, data)
        assert not selected and seen == [(10, 5, layer.in_features)]
        torch.testing.assert_close(hooked, expected)
        compile_layers(net, policy=FusionPolicy(profile, workspace_bytes=1))
        assert not _step(net, data)[1]


def test_concat_must_be_private_and_edge_fusion_enabled():
    def matches(net):
        return any(RULE in c["operations"] for c in explain_rewrites(net, algebra=True)["candidates"])

    layers, params = recipe_pipeline(CONFIG / "recipe_allscaip.yaml")
    spec = build("recipe", layers, params).recipe_spec
    assert not matches(build_recipe(spec, fuse_edges=False))
    ops = spec["blocks"]["seed"]["ops"]
    ops[-2:-1] = [
        ["again", "linear_no_bias", "pair", "C"],
        ["combined", "add", "mix", "again"],
        ["activated", "silu", "combined"],
    ]
    assert not matches(build_recipe(spec))


@pytest.mark.parametrize(("layout", "bias"), [("both", False), ("right", True), ("slots", True), ("empty", False)])
def test_unequal_widths_repeated_rows_and_gradgrad(layout, bias):
    i = torch.tensor([1, 1, 0, 2])
    j = torch.tensor([0, 2, 1, 1])
    if layout == "right":
        i = None
    elif layout == "slots":
        i, j = i.view(2, 2), None
    elif layout == "empty":
        i, j = i[:0], j[:0]
    shape = (j if i is None else i).shape

    def operand(rows, width):
        size = (*shape, width) if rows is None else (3, width)
        return torch.randn(size, dtype=torch.double, requires_grad=True)

    left, right = operand(i, 3), operand(j, 5)
    layer = torch.nn.Linear(8, 7, bias=bias, dtype=torch.double)
    variables = (left, right, *layer.parameters())

    def derivatives(out):
        first = torch.autograd.grad(out.sin().sum(), variables, create_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in first), variables)
        return out, first, second

    pair = torch.cat((left if i is None else left[i], right if j is None else right[j]), -1)
    expected = derivatives(layer(pair))
    actual = derivatives(gather_concat_projection(layer, left, right, i, j))
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    seen = []
    with layer.register_forward_pre_hook(lambda m, args: seen.append(args[0])):
        gather_concat_projection(layer, left, right, i, j)
    torch.testing.assert_close(seen, [pair])
